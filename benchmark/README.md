# TensorRT benchmark for adaptive steel segmentation

This directory contains the batch-one TensorRT dispatch code and archived measurements behind the graduate team’s RTX 4070 result. The runtime uses Python, PyTorch CUDA operations, and TensorRT. The graph-captured path uses persistent engine bindings, a coarse inference graph, and an optional refinement graph. A host-visible routing decision determines whether to replay the second graph.

The runtime classes come from the team’s `steel-refinement-v2` milestone (`bc8a643`). The replay launcher loads the frozen engines and thresholds directly so running a benchmark does not retrain or recalibrate the models.

## Inspect the original measurements

| Policy | Pooled pixel Dice | p50 request latency | p95 request latency |
| --- | ---: | ---: | ---: |
| Coarse only (128 × 800) | 67.40% | 0.634 ms | 0.644 ms |
| Whole image resized to 192 × 1216 | 72.16% | 1.230 ms | 1.245 ms |
| One 256 × 640 refinement window | 73.16% | 1.484 ms | 1.507 ms |
| Whole image at native resolution | 72.76% | 1.914 ms | 1.930 ms |
| All eligible 256 × 320 tiles | 73.83% | 1.233 ms | 3.354 ms |

The team interleaved ten policies on the same 384 validation strips, with three measured repeats per strip and policy. The warm timing starts with a decoded RGB strip in pinned host memory and ends with a synchronized binary mask in host memory. It includes transfers, normalization, model execution, routing, and mask reconstruction. It excludes JPEG decoding, allocation of the input host buffer, engine building, and warm-up.

The fixed window reduced p95 by **0.423 ms (22%)** against full resolution (paired 95% interval: 0.422–0.426 ms lower). The paired Dice difference was **+0.39 percentage points** (−2.71 to +3.33). The 192 × 1216 control offers a lower-latency operating point. All accuracy figures are from historical validation data.

- [Per-request latency and mask counts](records/scale_hardware.csv.gz) · 11,520 records.
- [All ten policies](records/frontier.csv) and [paired bootstrap contrasts](records/frontier_contrasts.csv).
- [Archived Nsight CUDA API counts](records/dispatch_trace.csv) for the separate 32-request dispatch experiment. The default-stream contextual path recorded 1,661 CUDA runtime kernel launches. The captured path recorded 57 graph launches, covering 32 prefixes and 25 refinement suffixes.

Recompute the table from the archived records with Python 3.12. This command uses the standard library and runs without a GPU:

```bash
python benchmark/summarize.py
```

## Run a local GPU smoke check

Use Python 3.12 with CUDA-enabled PyTorch, NumPy, and TensorRT 11. The recorded environment was Ubuntu with an RTX 4070 and NVIDIA driver 580.178.04, PyTorch 2.14.1+cu130, CUDA 13.0, cuDNN 9.24, and TensorRT 11.4.0.106 in the Python environment. On a multi-GPU machine, select a device with `CUDA_VISIBLE_DEVICES`.

```bash
python benchmark/run.py --smoke --output smoke.csv
python benchmark/summarize.py smoke.csv
```

The smoke check builds tiny FP16 TensorRT engines in a temporary directory and exercises all ten policies on four synthetic inputs, including empty and routed strips. Smoke scores and timings do not measure the trained U-Nets.

## Replay with trained engines

The archived trained weights, serialized TensorRT plans, and dataset caches are held separately. Use the eight trusted FP16 plans for the experiment. Each plan has a static `image` input of shape `(1, 3, H, W)` and `logits` output of shape `(1, 1, H, W)`. The launcher validates tensor names, shapes, and types. The table shows the original study directories and engine dimensions.

| Directory | Plan filename prefix and input dimensions |
| --- | --- |
| `runs/study/clean_deploy` | `coarse_fp16_` 128 × 800, `whole_fp16_` 256 × 1600 |
| `runs/refinement/window_engine` | `context_fp16_` 256 × 640 |
| `runs/refinement/scale_engines` | `whole160_fp16_` 160 × 992, `whole192_fp16_` 192 × 1216, `repair192_fp16_` 192 × 1216, `repair256_fp16_` 256 × 1600, `tile_fp16_` 256 × 320 |

Prepare `gray.npy` (uint8 decoded grayscale) and `truth.npy` (binary foreground union across classes) as aligned arrays of shape `(N, 256, 1600)`. The launcher replicates the grayscale channel to produce RGB. Use the [archived strip order](records/rep_ids.csv) for the original cohort, or pass `--ids path/to/ids.csv` with an `ImageId` column for another cohort.

```bash
python benchmark/run.py \
  --inputs runs/refinement/rep \
  --plans runs/study/clean_deploy runs/refinement/window_engine runs/refinement/scale_engines \
  --output replay.csv
python benchmark/summarize.py replay.csv
```

Use `nsys profile --trace=cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop` before the Python invocation and add `--profile` to the Python command to capture the request loop. Use a fresh output filename for the trace run and measure latency separately on the unprofiled run.
