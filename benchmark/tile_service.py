"""Replay static per-location TensorRT crop graphs with one host routing synchronization."""

import torch
from service import Service, Unit


class TileService:
    def __init__(self, engines, cfg, cap):
        self.base = Service(engines, "persistent", "coarse", dict(cfg, coarse=0.5))
        self.cap = cap
        self.unit = Unit(*engines["tile"], True)
        self.bits = 2 ** torch.arange(6, device="cuda")
        self.total = torch.zeros_like(self.base.p)
        self.visits = torch.zeros((1, 1, 1, 1600), device="cuda")
        torch.cuda.synchronize()
        with torch.cuda.stream(self.base.stream):
            self.first()
            self.tile(0)
            self.finish()
            self.prefix = self.base.capture(self.first)
            self.tiles = [
                self.base.capture(lambda s=s: self.tile(s)) for s in range(0, 1281, 256)
            ]
            self.final = self.base.capture(self.finish)

    def first(self):
        self.base.first()
        windows = self.base.p.unfold(-1, 320, 256)
        flags = windows.amax((0, 1, 2, 4)) >= 0.1
        if self.cap < 6:
            score = windows.mean((0, 1, 2, 4)).masked_fill(~flags, -1)
            top = score.topk(self.cap).indices
            flags = flags & torch.zeros_like(flags).scatter_(0, top, True)
        self.code = (self.bits * flags).sum()
        self.total.zero_()
        self.visits.zero_()

    def tile(self, start):
        sl = slice(start, start + 320)
        pred = self.unit(self.base.x[..., sl].half()).float().sigmoid()
        self.total[..., sl].add_(pred)
        self.visits[..., sl].add_(1.0)

    def finish(self):
        self.refined = torch.where(
            self.visits > 0, self.total >= 0.5 * self.visits, self.base.p >= 0.5
        )[0, 0]

    def __call__(self, im):
        b = self.base
        with torch.cuda.stream(b.stream):
            b.raw.copy_(im, non_blocking=True)
            self.prefix()
            code = self.code.item()
            if code:
                for j, replay in enumerate(self.tiles):
                    if code & (1 << j):
                        replay()
                self.final()
            b.out.copy_(self.refined if code else b.mask, non_blocking=True)
            b.stream.synchronize()
        return b.out
