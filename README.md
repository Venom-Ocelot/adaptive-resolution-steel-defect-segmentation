# Adaptive-resolution steel defect segmentation

A graduate team project on selective high-resolution segmentation for the [Severstal Steel Defect Detection dataset](https://www.kaggle.com/competitions/severstal-steel-defect-detection/data). A coarse model locates candidate defects on a steel strip, and a second model refines selected regions at native resolution. The project asks when that extra computation improves the mask and what it costs in inference time.

**Team:** Marcelo Cavazos, Marcos Flores, and Bonna Akter · CSCI 6379, University of Texas Rio Grande Valley

## Start here

- [TensorRT benchmark](benchmark/) for the dispatch code, GPU smoke check, and archived timings.
- [PyTorch notebook](main.ipynb) for data loading, model training, inference, and evaluation.
- [Saved whole-image comparison](results/whole_image_comparison.csv) for metrics by threshold.
- [Routing coverage](results/coverage.csv) and [comparison with exhaustive tiling](results/comparison.csv) for the original crop selection experiment.

## How the public notebook works

1. A ResNet-18 U-Net scans a downsampled **128 × 800** strip. The notebook merges the dataset’s defect classes into one binary foreground mask.
2. The coarse probability map determines which of six overlapping **256 × 320** windows to send to a ResNet-34 U-Net.
3. The pipeline averages fine predictions where selected windows overlap and retains coarse predictions outside those windows.
4. A separately trained ResNet-34 U-Net that processes each full **256 × 1600** strip serves as the whole-image baseline.

## Results

### Public PyTorch experiment

The recorded run used 10,054 training strips and 2,514 validation strips. The table uses a mask threshold of 0.5 for both models.

| Metric | Whole-image U-Net | Selective refinement |
| --- | ---: | ---: |
| Pixel Dice | 69.20% | 77.04% |
| Pixel precision | 81.36% | 77.56% |
| Pixel recall | 60.21% | 76.53% |
| Inference time per image, batch size 2 | 5.13 ms | 7.00 ms |

The selective pipeline refined 27.3% of the image area and covered 98.1% of the ground-truth defect pixels. Timing covers model execution and crop stitching after warm-up. Data loading, normalization, transfers, and returning masks to the CPU are outside the timing boundary. Checkpoint and threshold selection used validation data.

### Follow-up TensorRT benchmark

The team’s final course report evaluated a later policy that runs at most one **640-column** refinement window. On 384 validation strips, warm batch-one TensorRT FP16 requests on an RTX 4070 reached **1.507 ms p95** and **73.16% Dice**, compared with **1.930 ms p95** and **72.76% Dice** for the full-resolution baseline. Timing starts with a decoded strip in pinned host memory and ends with a synchronized mask in host memory, including transfers, routing, and reconstruction.

The benchmark directory includes the full ten-policy comparison, per-request records, and Nsight API counts. The synthetic smoke check runs without the dataset. Replaying the trained-model benchmark requires the archived engine plans and input cache.

## Run the public notebook

The notebook was developed on Python 3.12. Start from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt jupyterlab
python -m jupyterlab main.ipynb
```

Download the competition data from Kaggle and place the training files in the paths below. The notebook uses the directory spelling `Sevestral`.

```text
steel-defects/
└── Sevestral/
    ├── train.csv
    └── train_images/
```

Select the environment’s Python kernel and run the notebook from top to bottom. It selects CUDA when PyTorch detects a GPU. Training writes checkpoints and CSV histories to `runs/two_stage/`. The recorded run warm-started the coarse model from `lowres_best.pth`; a fresh run starts from an ImageNet-initialized encoder and can produce different scores. The saved CSVs are viewable without running training.
