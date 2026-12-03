"""TensorRT batch-one segmentation services for decoded 256 × 1600 RGB strips."""

import numpy as np
import torch
from torch.nn import functional as F


class Unit:
    def __init__(self, engine, shape, persistent):
        self.ctx = engine.create_execution_context()
        self.y = torch.empty((1, 1, *shape[2:]), device="cuda", dtype=torch.float16)
        self.x = (
            torch.empty(shape, device="cuda", dtype=torch.float16)
            if persistent
            else None
        )
        if not self.ctx.set_tensor_address("logits", self.y.data_ptr()):
            raise RuntimeError("Could not bind TensorRT logits")
        if persistent:
            if not self.ctx.set_tensor_address("image", self.x.data_ptr()):
                raise RuntimeError("Could not bind persistent TensorRT input")

    def __call__(self, x):
        x = x.contiguous()
        if self.x is None:
            if not self.ctx.set_tensor_address("image", x.data_ptr()):
                raise RuntimeError("Could not bind TensorRT input")
        else:
            self.x.copy_(x)
        if not self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT enqueue failed")
        return self.y


class Service:
    def __init__(self, engines, mode, method, cfg):
        self.mode = mode
        self.method = method
        self.cfg = cfg
        self.stream = (
            torch.cuda.default_stream() if mode == "default" else torch.cuda.Stream()
        )
        self.persistent = mode in ("persistent", "graph")
        self.inside_logit = float(
            np.log(
                cfg["context"].get("inside", 0.5)
                / (1 - cfg["context"].get("inside", 0.5))
            )
        )
        self.width = cfg["context"]["width"]
        self.units = {}
        needed = (
            ["whole"]
            if method == "whole"
            else ["coarse"] + ([method] if method in ("residual", "context") else [])
        )
        for key in needed:
            engine, shape = engines[key]
            self.units[key] = Unit(engine, shape, self.persistent)
        self.raw = torch.zeros((256, 1600, 3), device="cuda", dtype=torch.uint8)
        self.out = torch.empty((256, 1600), pin_memory=True, dtype=torch.bool)
        self.mean, self.std = (
            torch.tensor([0.485, 0.456, 0.406], device="cuda").view(3, 1, 1),
            torch.tensor([0.229, 0.224, 0.225], device="cuda").view(3, 1, 1),
        )
        starts = list(range(0, 1600 - self.width + 1, 160))
        if starts[-1] != 1600 - self.width:
            starts.append(1600 - self.width)
        self.starts = torch.tensor(starts, device="cuda")
        self.cols = torch.arange(1600, device="cuda")
        self.tile_masks = (
            self.cols[None, :]
            >= torch.tensor(range(0, 1281, 256), device="cuda")[:, None]
        ) & (
            self.cols[None, :]
            < (torch.tensor(range(0, 1281, 256), device="cuda")[:, None] + 320)
        )
        torch.cuda.synchronize()
        with torch.cuda.stream(self.stream):
            self.prefix = self.first
            self.suffix = self.second
            for _ in range(3):
                self.first()
                if self.adaptive:
                    self.second()
            if mode == "graph":
                self.prefix = self.capture(self.first)
                if self.adaptive:
                    self.suffix = self.capture(self.second)
        self.stream.synchronize()

    @property
    def adaptive(self):
        return self.method in ("residual", "context")

    def capture(self, fn):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self.stream):
            fn()
        return graph.replay

    def first(self):
        x = self.raw.permute(2, 0, 1)[None].float() / 255.0
        self.gray = x[:, :1]
        self.x = (x - self.mean) / self.std
        if self.method == "whole":
            self.mask = (
                self.units["whole"](self.x.half()).float().sigmoid()[0, 0]
                >= self.cfg["whole"]
            )
            return
        low = F.interpolate(
            self.x,
            size=(128, 800),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        self.p = F.interpolate(
            self.units["coarse"](low.half()).float().sigmoid(),
            size=(256, 1600),
            mode="bilinear",
            align_corners=False,
        )
        threshold = (
            self.cfg["coarse"]
            if self.method == "coarse"
            else (
                self.cfg["correction"]
                if self.method == "residual"
                else self.cfg["context"]["fallback"]
            )
        )
        self.mask = self.p[0, 0] >= threshold
        if self.adaptive:
            self.select = self.p.unfold(-1, 320, 256).amax((0, 1, 2, 4)) >= 0.1
            self.positive = self.select.any()

    def second(self):
        if self.method == "residual":
            cov = (self.select[:, None] & self.tile_masks).any(0)
            delta = (
                self.units["residual"](torch.cat((self.gray, self.p), 1).half())
                .float()
                .sigmoid()
            )
            self.refined = (
                torch.where(cov, delta, self.p)[0, 0] >= self.cfg["correction"]
            )
        else:
            # Device-side box selection and gathering retain a static graph shape.
            w = self.width
            mass = F.pad(self.p.sum(2).cumsum(-1), (1, 0))
            start = self.starts[
                (
                    mass.index_select(-1, self.starts + w)
                    - mass.index_select(-1, self.starts)
                )
                .argmax()
                .reshape(1)
            ]
            inp = self.x.index_select(-1, self.cols[:w] + start)
            fine = self.units["context"](inp.half()).float()
            alpha = self.cfg["context"]["alpha"]
            inside = (self.cols >= start) & (self.cols < start + w)
            full = fine.index_select(-1, (self.cols - start).clamp(0, w - 1))
            self.refined = torch.where(
                inside,
                (
                    (1 - alpha) * torch.logit(self.p.clamp(0.00001, 0.99999))
                    + alpha * full
                )
                >= self.inside_logit,
                self.mask,
            )[0, 0]

    def __call__(self, im):
        with torch.cuda.stream(self.stream):
            if self.persistent:
                self.raw.copy_(im, non_blocking=True)
            else:
                self.raw = im.cuda(non_blocking=True)
            self.prefix()
            result = self.mask
            if self.adaptive and self.positive.item():
                self.suffix()
                result = self.refined
            if self.persistent:
                self.out.copy_(result, non_blocking=True)
                self.stream.synchronize()
                return self.out
            return result.cpu()


class SpanService(Service):
    def second(self):
        mass = self.p.sum(2).flatten().cumsum(0)
        qs = self.cfg["context"]["tail"]
        left = torch.searchsorted(mass, (mass[-1] * qs).reshape(1))
        right = torch.searchsorted(mass, (mass[-1] * (1 - qs)).reshape(1))
        width = (right - left + 1 + 160).clamp(self.width, 1600)
        start = torch.minimum(((left + right - width) // 2).clamp(min=0), 1600 - width)

        # Half-pixel linear resampling on x with edge replication. Static engine bindings.
        def sample(x, idx):
            idx = idx.clamp(0, x.shape[-1] - 1)
            j = idx.long()
            return torch.lerp(
                x.index_select(-1, j),
                x.index_select(-1, (j + 1).clamp(max=x.shape[-1] - 1)),
                idx - j,
            )

        inp = sample(
            self.x, start + (self.cols[: self.width] + 0.5) * width / self.width - 0.5
        )
        z = self.units["context"](inp.half()).float()
        restored = sample(z, (self.cols - start + 0.5) * self.width / width - 0.5)
        self.inside = (self.cols >= start) & (self.cols < start + width)
        self.prob = restored[0, 0].sigmoid()
        self.refined = torch.where(
            self.inside, self.prob >= self.cfg["context"]["inside"], self.mask
        )
        self.extent = width


class Scaled(Service):
    def first(self):
        x = self.raw.permute(2, 0, 1)[None].float() / 255
        x = (x - self.mean) / self.std
        x = F.interpolate(
            x,
            self.units["whole"].x.shape[-2:],
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        z = self.units["whole"](x.half()).float().sigmoid()
        self.mask = (
            F.interpolate(z, (256, 1600), mode="bilinear", align_corners=False)[0, 0]
            >= self.cfg["whole"]
        )
