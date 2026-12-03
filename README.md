# DDB-DETRv2

**Detail-Density-Balanced Real-Time Detection Transformer for Tiny-Object Perception in UAV-Assisted Communication Systems**

Qizheng Liu and Chunyan Wang  
School of Software, Liaoning Technical University, China  
Contact: shaonian276@gmail.com

[Overview](#overview) · [Results](#results-reported-in-the-manuscript) · [Installation](#installation) · [Datasets](#datasets-and-configuration) · [Training](#training-and-evaluation) · [Implementation status](#implementation-status)

## Overview

DDB-DETRv2 studies tiny-object perception in crowded aerial images and complex backgrounds. Building on RT-DETRv2 with a PResNet-34 backbone, the manuscript combines three modules before the hybrid encoder:

| Module | Design described in the manuscript |
| --- | --- |
| **DCEM — Detail-Context Enhancement Module** | Combines depthwise local-detail extraction and dilated context through concatenation and pointwise projection. |
| **DGFQ — Density-Guided Frequency Query Enhancement** | Uses a learned density response to reweight FFT-derived high-frequency features. |
| **BSR — Background-Suppressed Recalibration** | Combines background attenuation and foreground enhancement. |

Each projected feature level follows **DCEM → DGFQ → BSR**, followed by the hybrid encoder, query selection, and decoder. Detection uses class and bounding-box predictions with the RT-DETRv2 set-prediction objective; no separate density annotations are required by the manuscript design.

The intended application is a visual front end for UAV-assisted communication, including event-triggered reporting and object-level information selection. Experiments measure **detection accuracy**, not wireless throughput, transmission latency, energy savings, or radio-layer performance.

## Implementation status

This repository contains the source copied from [DDB-DETR](https://github.com/shaonian276-web/DDB-DETR) at commit [`be50219`](https://github.com/shaonian276-web/DDB-DETR/commit/be50219e11752ebce72c6810210426c0115a8a9e). The imported source is preserved unchanged. The manuscript and the current implementation have the following differences:

| Component | Manuscript | Imported implementation |
| --- | --- | --- |
| DCEM | ReLU, concatenation and pointwise fusion; no SE or residual addition | SiLU, additional pointwise layers, SE attention and residual addition |
| DGFQ | FFT-derived feature multiplied directly by density | Spatial residual `x - avg_pool2d(x)`, weighting by `1 + density`, concatenation and trainable residual scale; no FFT |
| BSR | Complementary channel mask plus spatial foreground weight, followed by 3×3 fusion | Foreground/background convolution branches, channel gate, concatenation, and trainable additive/subtractive residual scales |

See [`hybrid_encoder.py`](rtdetrv2_pytorch/src/zoo/rtdetr/hybrid_encoder.py) for the actual definitions and forward paths. **The tables below are manuscript-reported results, not independently reproduced scores from this imported snapshot.** Exact reproduction requires aligning the implementation and experimental settings with the manuscript and providing matching checkpoints. Configuration filenames alone do not establish an ablation: the current encoder instantiates and applies all three modules.

## Results reported in the manuscript

### VisDrone validation set

Metrics are COCO-style AP in percentage points. Both models below use PResNet-34.

| Model | AP | AP50 | AP75 | APs | APm | APl |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RT-DETRv2 | 28.1 | 48.1 | 28.2 | 19.4 | 39.6 | 53.5 |
| **DDB-DETRv2** | **31.2** | **50.2** | **30.4** | **21.5** | **42.6** | **57.4** |
| Gain | +3.1 | +2.1 | +2.2 | +2.1 | +3.0 | +3.9 |

### Ablation on VisDrone

| Modules | AP | AP50 | AP75 | APs | APm | APl |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 28.1 | 48.1 | 28.2 | 19.4 | 39.6 | 53.5 |
| DCEM | 28.8 | 48.3 | 29.0 | 19.6 | 39.8 | 54.2 |
| DGFQ | 28.6 | 48.2 | 28.8 | 19.3 | 39.9 | 53.8 |
| BSR | 29.1 | 48.7 | 29.1 | 19.7 | 40.1 | 54.2 |
| DCEM + DGFQ | 29.8 | 49.8 | 30.2 | 20.8 | 41.1 | 56.5 |
| DCEM + BSR | 29.3 | 48.8 | 29.3 | 19.9 | 40.5 | 54.3 |
| DGFQ + BSR | 30.1 | 49.7 | 30.1 | 20.9 | 41.8 | 56.7 |
| **All three** | **31.2** | **50.2** | **30.4** | **21.5** | **42.6** | **57.4** |

### Cross-domain evaluation

| Dataset | Model | AP | AP50 | AP75 | APs | APm | APl |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SARD | RT-DETRv2 | 52.3 | 84.5 | 55.7 | 37.7 | 58.6 | 74.8 |
| SARD | DDB-DETRv2 | **53.7** | **85.7** | **56.3** | **38.3** | **59.4** | **75.7** |
| VisAlgae2023 | RT-DETRv2 | 69.50 | 94.5 | 87.5 | 38.8 | 72.5 | 84.5 |
| VisAlgae2023 | DDB-DETRv2 | **71.31** | **96.4** | **89.1** | **39.3** | **73.5** | **85.5** |

No measured FPS or deployment latency is supplied here. Runtime depends on hardware, input resolution and deployment settings.

## Installation

```bash
git clone https://github.com/shaonian276-web/DDB-DETRv2.git
cd DDB-DETRv2/rtdetrv2_pytorch
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The shell examples target Linux. On Windows, activate the environment with `.venv\Scripts\Activate.ps1`. The repository declares `torch>=2.0.1` and `torchvision>=0.15.2`; install a mutually compatible PyTorch/torchvision pair for your CUDA environment. Other declared dependencies include faster-coco-eval, PyYAML, tensorboard, scipy, pycocotools, onnx and onnxruntime-gpu. This import has not been validated through a complete training run.

Run the following commands from **`rtdetrv2_pytorch/`**.

## Datasets and configuration

Use images and COCO-format detection JSON annotations. COCO boxes are `[x, y, width, height]` in pixels. Ensure category IDs agree with the class count and dataset mapping.

| Dataset | Included dataset configuration |
| --- | --- |
| VisDrone | `configs/dataset/detection.yml` |
| SARD / search and rescue | `configs/dataset/search_rescue_detection.yml` |
| VisAlgae2023 | `configs/dataset/visalage_detection.yml` |

Dataset configurations contain machine-specific paths. Edit **both** training and validation `img_folder` and `ann_file`, plus `num_classes` and `remap_mscoco_category`, before running. VisDrone is configured with 10 classes and `remap_mscoco_category: False`. Obtain datasets separately under their respective terms; dataset images are not supplied here.

For the imported full model, start with:

```text
configs/rtdetrv2/rtdetrv2_r34vd_120e_coco_dcem_dgfq_bsr.yml
```

This file includes `configs/dataset/detection.yml`, sets backbone depth 34, hidden dimension 256, four decoder layers, and 120 epochs. Inspect its `__include__` chain for optimizer, transforms, resolution and batch-size settings. Change output paths as needed. The similarly named `_vis.yml` file actually includes **VisAlgae** settings; do not infer its dataset from the suffix.

## Training and evaluation

### Train on one GPU

```bash
torchrun --standalone --nproc_per_node=1 tools/train.py \
  -c configs/rtdetrv2/rtdetrv2_r34vd_120e_coco_dcem_dgfq_bsr.yml \
  --use-amp --seed=0
```

For distributed training, increase `--nproc_per_node` and ensure the total batch size is divisible by the number of processes. Use `-t path/to/pretrained.pth` to initialize from compatible weights, or `-r path/to/checkpoint.pth` to resume; these options are mutually exclusive. Check missing and mismatched keys when changing model structure or class counts.

### Evaluate

```bash
python tools/train.py \
  -c configs/rtdetrv2/rtdetrv2_r34vd_120e_coco_dcem_dgfq_bsr.yml \
  -r path/to/checkpoint.pth --test-only
```

Replace the checkpoint placeholder with an existing file and use the exact configuration associated with that checkpoint. This README does not provide a verified pretrained checkpoint download.

### Inference and export

The source includes `references/deploy/rtdetrv2_torch.py` for PyTorch inference and deployment utilities for ONNX Runtime and TensorRT. Inspect the supported arguments before running:

```bash
python references/deploy/rtdetrv2_torch.py --help
```

Use a matching model configuration, checkpoint and input image. Export tools are under `tools/`; consult [`tools/README.md`](rtdetrv2_pytorch/tools/README.md).

## Repository layout

```text
DDB-DETRv2/
├── README.md
└── rtdetrv2_pytorch/
    ├── configs/          # Dataset, model and training configuration
    ├── src/              # Model, data, loss and solver implementation
    ├── tools/            # Training and export entry points
    ├── references/       # Deployment examples
    └── requirements.txt
```

## Manuscript and acknowledgments

**DDB-DETRv2: Detail-Density-Balanced Real-Time Detection Transformer for Tiny-Object Perception in UAV-Assisted Communication Systems**, Qizheng Liu and Chunyan Wang. Publication venue, year and DOI are not specified here because they were not supplied with the manuscript metadata.

This work builds on [RT-DETR / RT-DETRv2](https://github.com/lyuwenyu/RT-DETR). We thank the original authors and the VisDrone, SARD and VisAlgae2023 dataset contributors. Existing copyright notices in the imported source are retained; consult applicable upstream licensing terms before redistribution or reuse.
