"""Replay the fixed-shape TensorRT comparisons for 256 × 1600 steel strips."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
import tensorrt as trt
import torch

from service import Scaled, Service, SpanService
from tile_service import TileService

RECORDS = Path(__file__).resolve().parent / "records"
SHAPES = {
    "whole160": (160, 992),
    "whole192": (192, 1216),
    "repair192": (192, 1216),
    "repair256": (256, 1600),
    "context": (256, 640),
    "whole": (256, 1600),
    "coarse": (128, 800),
    "tile": (256, 320),
}
THRESHOLDS = {"whole160": 0.1, "whole192": 0.05, "repair192": 0.5, "repair256": 0.5}
CFG = {
    "coarse": 0.025,
    "whole": 0.025,
    "context": {"width": 640, "alpha": 1.0, "fallback": 0.025, "inside": 0.5},
}


def build_smoke_plans(folder, logger):
    """Build tiny FP16 engines that exercise routing without trained weights."""
    builder = trt.Builder(logger)
    for name, (height, width) in SHAPES.items():
        network = builder.create_network(0)
        image = network.add_input("image", trt.float16, (1, 3, height, width))
        red = network.add_slice(image, (0, 0, 0, 0), (1, 1, height, width), (1, 1, 1, 1))
        bias = network.add_constant((1, 1, 1, 1), np.ones((1, 1, 1, 1), dtype=np.float16))
        logits = network.add_elementwise(
            red.get_output(0), bias.get_output(0), trt.ElementWiseOperation.SUB
        ).get_output(0)
        logits.name = "logits"
        network.mark_output(logits)
        plan = builder.build_serialized_network(network, builder.create_builder_config())
        if plan is None:
            raise RuntimeError(f"Could not build the smoke engine for {name}")
        (folder / f"{name}_fp16_smoke.plan").write_bytes(bytes(plan))


def load_engines(runtime, plan_dirs):
    engines = {}
    for name, (height, width) in SHAPES.items():
        shape = (1, 3, height, width)
        paths = {p.resolve() for folder in plan_dirs for p in folder.glob(f"{name}_fp16_*.plan")}
        if len(paths) != 1:
            raise ValueError(f"Expected one {name}_fp16_*.plan across --plans; found {len(paths)}")
        engine = runtime.deserialize_cuda_engine(paths.pop().read_bytes())
        if engine is None:
            raise RuntimeError(f"TensorRT could not deserialize the {name} engine")
        for tensor, expected in (("image", shape), ("logits", (1, 1, height, width))):
            shape_matches = tuple(engine.get_tensor_shape(tensor)) == expected
            dtype_matches = engine.get_tensor_dtype(tensor) == trt.float16
            if not (shape_matches and dtype_matches):
                raise ValueError(f"{name}: expected FP16 tensor {tensor} with shape {expected}")
        engines[name] = (engine, shape)
    return engines


def make_services(engines):
    services = {}
    for name, threshold in THRESHOLDS.items():
        implementation = Service if name == "repair256" else Scaled
        services[name] = implementation(
            {"whole": engines[name]}, "graph", "whole", dict(CFG, whole=threshold)
        )
    for name in ("context", "whole", "coarse"):
        services[name] = Service(engines, "graph", name, CFG)
    span_cfg = dict(CFG, context=dict(CFG["context"], tail=0.2))
    services["span"] = SpanService(engines, "graph", "context", span_cfg)
    for cap in (2, 6):
        services[f"tile{cap}"] = TileService(engines, CFG, cap)
    return services


def load_strips(folder, id_file):
    if folder is None:
        gray = np.zeros((4, 256, 1600), dtype=np.uint8)
        gray[1, 40:90, 320:620] = 240
        gray[2, 140:230, 1050:1300] = 220
        gray[3, 65:95, 510:1000] = 255
        return gray, gray > 0, [f"synthetic-{i}" for i in range(len(gray))]

    gray = np.load(folder / "gray.npy", mmap_mode="r", allow_pickle=False)
    truth = np.load(folder / "truth.npy", mmap_mode="r", allow_pickle=False)
    with id_file.open(newline="") as f:
        names = [row["ImageId"] for row in csv.DictReader(f)]
    if (
        not names
        or len(set(names)) != len(names)
        or gray.shape != (len(names), 256, 1600)
        or gray.dtype != np.uint8
        or truth.shape != gray.shape
        or truth.dtype not in (np.dtype(bool), np.dtype(np.uint8))
    ):
        raise ValueError("Expected aligned uint8 grayscale strips, binary masks, and unique ImageId rows")
    return gray, truth, names


@torch.inference_mode()
def run(args, services, gray, truth, names, out):
    rng = np.random.default_rng(605)
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["repeat", "mode", "ImageId", "method", "ms", "tp", "fp", "fn"])
    if args.profile:
        torch.cuda.cudart().cudaProfilerStart()
    try:
        for repeat in range(args.repeats):
            warmup = list(range(min(16, len(names))))
            for k, i in enumerate(warmup + list(rng.permutation(len(names)))):
                rgb = torch.tensor(gray[i]).unsqueeze(-1).expand(-1, -1, 3)
                im = rgb.contiguous().pin_memory()
                y = truth[i].astype(bool)
                for name in rng.permutation(list(services)):
                    start = perf_counter_ns()
                    mask = services[name](im)
                    ms = (perf_counter_ns() - start) * 1e-6
                    if k >= len(warmup):
                        p = mask.numpy()
                        writer.writerow([
                            repeat, "graph", names[i], name, ms,
                            int((p & y).sum()), int((p & ~y).sum()), int((~p & y).sum()),
                        ])
    finally:
        if args.profile:
            torch.cuda.cudart().cudaProfilerStop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="Build disposable engines and use synthetic strips")
    mode.add_argument("--inputs", type=Path, help="Directory containing gray.npy and truth.npy")
    parser.add_argument("--plans", type=Path, nargs="+", help="Directories containing the trusted FP16 plans")
    parser.add_argument("--ids", type=Path, default=RECORDS / "rep_ids.csv")
    parser.add_argument("--output", type=Path, required=True, help="New CSV path")
    parser.add_argument("--repeats", type=int, help="Default: 3 replay repeats or 1 smoke repeat")
    parser.add_argument("--profile", action="store_true", help="Enable Nsight CUDA profiler capture boundaries")
    args = parser.parse_args()
    if args.repeats is None:
        args.repeats = 1 if args.smoke else 3
    if args.repeats < 1 or (args.inputs and not args.plans) or (args.smoke and args.plans):
        parser.error("Use a positive repeat count; --inputs requires --plans; --smoke builds its own plans")
    if not torch.cuda.is_available():
        parser.error("A CUDA-capable GPU and a CUDA-enabled PyTorch build are required")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    gray, truth, names = load_strips(args.inputs, args.ids)
    logger = trt.Logger(trt.Logger.WARNING)
    with TemporaryDirectory(prefix="steel-benchmark-") as tmp, torch.inference_mode():
        if args.smoke:
            plan_dirs = [Path(tmp)]
            build_smoke_plans(plan_dirs[0], logger)
        else:
            plan_dirs = args.plans
        runtime = trt.Runtime(logger)
        engines = load_engines(runtime, plan_dirs)
        services = make_services(engines)
        with args.output.open("x", newline="") as out:
            run(args, services, gray, truth, names, out)


if __name__ == "__main__":
    main()
