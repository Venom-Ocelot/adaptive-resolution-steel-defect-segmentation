"""Compute archived Dice and request latency quantiles on a CPU."""

import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path
from statistics import quantiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv_file",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parent / "records" / "scale_hardware.csv.gz",
    )
    path = parser.parse_args().csv_file
    by_method = defaultdict(dict)
    latencies = defaultdict(list)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as f:
        for row in csv.DictReader(f):
            method, image = row["method"], row["ImageId"]
            counts = tuple(int(row[key]) for key in ("tp", "fp", "fn"))
            if by_method[method].setdefault(image, counts) != counts:
                raise ValueError(f"Mask counts changed between repeats: {method}, {image}")
            latencies[method].append(float(row["ms"]))
    print("method          strips  dice_%    p50_ms  p95_ms  p99_ms")
    percentiles = {
        name: quantiles(samples, n=100, method="inclusive") if len(samples) > 1 else samples * 99
        for name, samples in latencies.items()
    }
    for method in sorted(latencies, key=lambda name: percentiles[name][94]):
        tp, fp, fn = map(sum, zip(*by_method[method].values()))
        dice = 100 * 2 * tp / max(1, 2 * tp + fp + fn)
        p50, p95, p99 = (percentiles[method][i - 1] for i in (50, 95, 99))
        print(f"{method:14} {len(by_method[method]):7} {dice:7.2f} {p50:9.3f} {p95:7.3f} {p99:7.3f}")


if __name__ == "__main__":
    main()
