# DDB-DETRv2

**Detail-Density-Balanced Real-Time Detection Transformer for Tiny-Object Perception in UAV-Assisted Communication Systems**

Qizheng Liu and Chunyan Wang  
School of Software, Liaoning Technical University, China  
Contact: shaonian276@gmail.com

[Overview](#overview) · [Installation](#installation) · [Datasets](#datasets) · [Configuration](#configuration) · [Training](#training) · [Evaluation](#evaluation) · [Inference](#inference) · [Results](#results-reported-in-the-manuscript)

## Overview

DDB-DETRv2 studies tiny-object perception in crowded aerial images and complex backgrounds. Building on RT-DETRv2 with a PResNet-34 backbone, the manuscript combines three modules before the hybrid encoder:

| Module | Design described in the manuscript |
| --- | --- |
| **DCEM — Detail-Context Enhancement Module** | Combines depthwise local-detail extraction and dilated context through concatenation and pointwise projection. |
| **DGFQ — Density-Guided Frequency Query Enhancement** | Uses a learned density response to reweight FFT-derived high-frequency features. |
| **BSR — Background-Suppressed Recalibration** | Combines background attenuation and foreground enhancement. |

Each projected feature level follows **DCEM → DGFQ → BSR**, followed by the hybrid encoder, query selection, and decoder. Detection uses class and bounding-box predictions with the RT-DETRv2 set-prediction objective; no separate density annotations are required by the manuscript design.

The intended application is a visual front end for UAV-assisted communication, including event-triggered reporting and object-level information selection. Experiments measure **detection accuracy**, not wireless throughput, transmission latency, energy savings, or radio-layer performance.

## Installation

### Recommended environment

| Component | Recommendation |
| :--- | :--- |
| Operating system | Ubuntu 20.04 or 22.04 |
| GPU | At least one NVIDIA GPU; 12 GB or more VRAM recommended |
| NVIDIA driver | A driver compatible with the selected CUDA runtime; 525.60.13 or newer for CUDA 12.1 on Linux |
| CUDA runtime | 11.8 or 12.1 |
| Python | 3.10 recommended |
| PyTorch / torchvision | Use a matched pair below |

| PyTorch | torchvision |
| :--- | :--- |
| 2.0 | 0.15 |
| 2.1 | 0.16 |
| 2.2 | 0.17 |
| 2.4 | 0.19 |

GPU memory requirements depend on resolution, batch size, and model size. Python 3.8–3.10 may be used where supported by the selected dependency versions. The CUDA version displayed by nvidia-smi indicates driver capability; a local CUDA toolkit does not need to match the runtime bundled with prebuilt PyTorch wheels.

### 1. Create a Conda environment

~~~bash
conda create -n rtdetrv2 python=3.10 -y
conda activate rtdetrv2
~~~

### 2. Install PyTorch

Choose **one** combination compatible with your NVIDIA driver.

**CUDA 11.8:**

~~~bash
python -m pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118
~~~

**CUDA 12.1:**

~~~bash
python -m pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cu121
~~~

Verify GPU access:

~~~bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
~~~

The availability check must print **True** before GPU training.

### 3. Download the source

For **DDB-DETRv2**, clone this repository:

~~~bash
git clone https://github.com/shaonian276-web/DDB-DETRv2.git
cd DDB-DETRv2/rtdetrv2_pytorch
~~~

For the original RT-DETRv2 implementation, clone the upstream repository separately:

~~~bash
git clone https://github.com/lyuwenyu/RT-DETR.git
cd RT-DETR/rtdetrv2_pytorch
~~~

Run all remaining commands from the selected repository's **rtdetrv2_pytorch** directory.

### 4. Install dependencies

~~~bash
python -m pip install -r requirements.txt
~~~

If needed, use the Tsinghua PyPI mirror for this step:

~~~bash
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
~~~

Optional visualization and analysis utilities:

~~~bash
python -m pip install "numpy==1.26.4" "opencv-python<4.12" matplotlib tqdm pandas seaborn
python -m pip check
~~~

The NumPy pin is intended for the Python 3.10 environment above. The OpenCV constraint avoids releases requiring NumPy 2. Keep the selected torch/torchvision pair consistent after installation.

The dependency set may include torch, torchvision, faster-coco-eval, PyYAML, tensorboard, scipy, pycocotools, NumPy, OpenCV, matplotlib, tqdm, and pandas. ONNX export and deployment may additionally require onnx and onnxruntime-gpu; choose versions compatible with your deployment environment. Refer to **requirements.txt** for project-specific requirements.

### 5. Check the directory structure

~~~bash
ls
~~~

The RT-DETRv2 layout typically includes:

~~~text
rtdetrv2_pytorch/
├── configs/
├── src/
├── tools/
├── references/
├── requirements.txt

~~~

The training entry point is **tools/train.py**.

## Datasets

### Official downloads

The manuscript evaluates **VisDrone, SARD and VisAlgae2023**. Download images and annotations separately from the resources below.

| Dataset | Download links | Official documentation |
| :--- | :--- | :--- |
| **VisDrone2019-DET** | [Training set (Google Drive)](https://drive.google.com/file/d/1a2oHjcEcwXP8oUF95qiwrqzACb2YlUhn/view?usp=sharing) · [Validation set (Google Drive)](https://drive.google.com/file/d/1bxK5zgLn0_L8x276eKkuYA_FzwCIjb59/view?usp=sharing) · [Baidu Netdisk and test-set downloads](https://github.com/VisDrone/VisDrone-Dataset#task-1-object-detection-in-images) | [VisDrone official repository](https://github.com/VisDrone/VisDrone-Dataset) |
| **SARD — Search and Rescue Image Dataset for Person Detection** | [Official dataset download page (IEEE DataPort / DOI)](https://doi.org/10.21227/ahxm-k331) | [Dataset announcement by the research team](https://raass.uniri.hr/?p=646) |
| **VisAlgae2023** | [Google Drive](https://drive.google.com/file/d/1NT4hrlDKd-3OTBBk37l0g0eYfF1K7gje/view?usp=sharing) · [Baidu Netdisk](https://pan.baidu.com/s/1S3g1KRw1PeZ329bfhjK3qA), extraction code: **tb3r** | [VisAlgae2023 official repository](https://github.com/juntaoJianggavin/Visalgae2023) |

Follow each dataset's access, usage and citation requirements. SARD is linked through its official DOI landing page; complete any access steps shown by IEEE DataPort. Download links are taken from the official project resources; dataset archives have not been downloaded or repackaged here.

### COCO format

RT-DETRv2 uses COCO-style detection annotations. A convenient layout is:

~~~text
dataset/
├── train2017/
│   ├── image_001.jpg
│   └── ...
├── val2017/
│   ├── image_002.jpg
│   └── ...
└── annotations/
    ├── instances_train.json
    └── instances_val.json
~~~

Convert YOLO annotations to COCO JSON before training. Ensure filenames, image IDs, category IDs, and bounding boxes match the images. COCO boxes use [x, y, width, height] in pixels.

## Configuration

Use the included PResNet-34 configuration for the full model:

~~~text
configs/rtdetrv2/rtdetrv2_r34vd_120e_coco_dcem_dgfq_bsr.yml
~~~

This configuration includes `configs/dataset/detection.yml`, uses a PResNet-34 backbone, hidden dimension 256, four decoder layers and 120 epochs. Use the same configuration for training, evaluation and inference.

| Dataset | Dataset configuration |
| :--- | :--- |
| VisDrone | `configs/dataset/detection.yml` |
| SARD | `configs/dataset/search_rescue_detection.yml` |
| VisAlgae2023 | `configs/dataset/visalage_detection.yml` |

Select the appropriate dataset configuration in the model file's `__include__` list. Replace the machine-specific training and validation `img_folder` and `ann_file` paths with your local paths. The model configuration ending in `_vis.yml` includes VisAlgae settings.

Set the number of classes in the effective configuration, for example:

~~~yaml
num_classes: 10  # Replace with your dataset's class count.
~~~

Follow the top-level configuration's **__include__** entries to locate the dataset and dataloader settings. Image folders and annotation paths may be defined in an included dataset configuration rather than directly in **configs/rtdetrv2/include/dataloader.yml**. Update both training and validation paths.

For custom datasets, review **remap_mscoco_category** and disable COCO-specific category mapping when it does not match your labels. Also review batch size, worker count, output directory, and training schedule. Reduce batch size if GPU memory is insufficient; for distributed training, ensure the total batch size is divisible by the GPU count.

## Training

### Single GPU

~~~bash
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 tools/train.py \
  -c configs/rtdetrv2/rtdetrv2_r34vd_120e_coco_dcem_dgfq_bsr.yml \
  --use-amp \
  --seed=0
~~~

### Multiple GPUs

Example using four GPUs:

~~~bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --master_port=9909 --nproc_per_node=4 tools/train.py \
  -c configs/rtdetrv2/rtdetrv2_r34vd_120e_coco_dcem_dgfq_bsr.yml \
  --use-amp \
  --seed=0
~~~

Choose an available master port when running concurrent jobs.

### Background training

~~~bash
CUDA_VISIBLE_DEVICES=0 nohup torchrun --nproc_per_node=1 tools/train.py \
  -c configs/rtdetrv2/rtdetrv2_r34vd_120e_coco_dcem_dgfq_bsr.yml \
  --use-amp \
  --seed=0 > train.log 2>&1 &
~~~

Monitor the log:

~~~bash
tail -f train.log
~~~

### Fine-tune pretrained weights

Use **-t** to initialize a new training run from compatible pretrained weights:

~~~bash
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 tools/train.py \
  -c configs/rtdetrv2/rtdetrv2_r34vd_120e_coco_dcem_dgfq_bsr.yml \
  -t path/to/pretrained.pth \
  --use-amp \
  --seed=0
~~~

Replace the checkpoint placeholder with an actual file. Inspect the loading log for missing or mismatched parameters when changing the backbone, modules, or class count. Fine-tuning (**-t**) and resuming an interrupted run (**-r**) serve different purposes.

## Evaluation

Evaluate a checkpoint using its matching model configuration and validation annotations:

~~~bash
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 tools/train.py \
  -c configs/rtdetrv2/rtdetrv2_r34vd_120e_coco_dcem_dgfq_bsr.yml \
  -r path/to/checkpoint.pth \
  --test-only
~~~

## Inference

For checkouts containing **references/deploy/rtdetrv2_torch.py**, run single-image inference with:

~~~bash
python references/deploy/rtdetrv2_torch.py \
  -c configs/rtdetrv2/rtdetrv2_r34vd_120e_coco_dcem_dgfq_bsr.yml \
  -r path/to/checkpoint.pth \
  --im-file path/to/image.jpg \
  --device cuda:0
~~~

Confirm the supported arguments in your checkout:

~~~bash
python references/deploy/rtdetrv2_torch.py --help
~~~

Replace all example paths and use the configuration that matches your checkpoint.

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

## Acknowledgments

This project builds on [RT-DETR / RT-DETRv2](https://github.com/lyuwenyu/RT-DETR). We thank the original authors and the VisDrone, SARD and VisAlgae2023 dataset maintainers for their work. Existing copyright notices in the source are retained.
