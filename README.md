# Real-ESRGAN — Medical X-Ray Super-Resolution

> A customized fork of [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) extended with a **Medical Imaging Project** that fine-tunes the model on chest X-ray data for 4× super-resolution enhancement.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Repository Structure](#repository-structure)
3. [Medical Imaging Project](#medical-imaging-project)
   - [Web App (Flask)](#web-app-flask)
   - [Utility Scripts](#utility-scripts)
   - [Dataset](#dataset)
4. [Core Real-ESRGAN Library](#core-real-esrgan-library)
5. [Installation](#installation)
6. [Usage](#usage)
   - [Run the Web App](#run-the-web-app)
   - [Batch Enhance Images](#batch-enhance-images)
   - [Evaluate Noise Robustness](#evaluate-noise-robustness)
   - [Plot PSNR / SSIM Bar Graphs](#plot-psnr--ssim-bar-graphs)
7. [Training & Fine-Tuning](#training--fine-tuning)
8. [Model Weights](#model-weights)
9. [Evaluation Metrics](#evaluation-metrics)
10. [Dependencies](#dependencies)
11. [License](#license)

---

## Project Overview

This repository extends the original Real-ESRGAN framework with a **medical imaging pipeline** specifically designed for chest X-ray enhancement. The key additions are:

| Component | Description |
|-----------|-------------|
| `Medical_Imaging_Project/` | Flask web app for uploading and enhancing X-ray images |
| `enhance.py` | Standalone script to enhance a single X-ray with PSNR/SSIM evaluation |
| `noise.py` | Noise robustness evaluation across different Gaussian noise levels |
| `graph.py` | Bar graph generator for comparing before/after PSNR and SSIM |
| `dataset/` | Low-resolution and high-resolution chest X-ray pairs (1 000+ images) |
| `weights/Medical_ESRGAN.pth` | Fine-tuned model checkpoint (~64 MB) |

---

## Repository Structure

```
Real-ESRGAN/
├── Medical_Imaging_Project/          # Flask web application
│   ├── app.py                        # Main Flask app entry point
│   ├── templates/
│   │   ├── index.html                # Upload form
│   │   └── result.html               # Enhancement result page
│   ├── static/css/                   # Stylesheet assets
│   ├── uploads/                      # Runtime: uploaded images (auto-created)
│   ├── enhanced/                     # Runtime: enhanced outputs (auto-created)
│   └── weights/
│       └── Medical_ESRGAN.pth        # Fine-tuned model weights
│
├── realesrgan/                       # Core library (installable Python package)
│   ├── __init__.py
│   ├── utils.py                      # RealESRGANer inference class
│   ├── train.py                      # Training entry point
│   ├── version.py
│   ├── archs/
│   │   ├── discriminator_arch.py     # VGG-style discriminator
│   │   └── srvgg_arch.py             # Compact SRVGGNet architecture
│   ├── data/
│   │   ├── realesrgan_dataset.py     # Unpaired degradation dataset
│   │   └── realesrgan_paired_dataset.py  # Paired HR/LR dataset
│   └── models/
│       ├── realesrgan_model.py       # Full GAN training model
│       └── realesrnet_model.py       # Simplified SRNet training model
│
├── dataset/
│   ├── Low_Resolution_XRays/         # 1 392 low-res chest X-ray PNGs
│   ├── High_Resolution_XRays/        # 1 392 high-res chest X-ray PNGs
│   └── Enhanced_XRays/               # Output directory for enhanced results
│
├── weights/
│   ├── Medical_ESRGAN.pth            # Fine-tuned medical checkpoint
│   └── README.md                     # Instructions for downloading weights
│
├── options/                          # YAML training configuration files
│   ├── train_realesrgan_x4plus.yml
│   ├── train_realesrgan_x2plus.yml
│   ├── train_realesrnet_x4plus.yml
│   ├── train_realesrnet_x2plus.yml
│   ├── finetune_realesrgan_x4plus.yml
│   └── finetune_realesrgan_x4plus_pairdata.yml
│
├── scripts/                          # Data preparation utilities
│   ├── extract_subimages.py          # Crop images into sub-patches
│   ├── generate_meta_info.py         # Generate meta-info text files
│   ├── generate_meta_info_pairdata.py
│   ├── generate_multiscale_DF2K.py   # Multi-scale DF2K dataset generation
│   └── pytorch2onnx.py               # Export model to ONNX format
│
├── tests/                            # Unit tests
│   ├── test_dataset.py
│   ├── test_discriminator_arch.py
│   ├── test_model.py
│   └── test_utils.py
│
├── docs/                             # Extended documentation
│   ├── Training.md / Training_CN.md
│   ├── FAQ.md
│   ├── CONTRIBUTING.md
│   ├── model_zoo.md
│   ├── anime_model.md
│   ├── anime_video_model.md
│   ├── anime_comparisons.md / _CN.md
│   ├── feedback.md
│   └── ncnn_conversion.md
│
├── inputs/                           # Sample test images for inference
├── output/                           # Inference results directory
├── assets/                           # Logo and teaser images
│
├── enhance.py                        # Single-image enhancement + metrics
├── graph.py                          # PSNR/SSIM bar graph plotter
├── noise.py                          # Noise robustness evaluation
├── inference_realesrgan.py           # Original inference script (images)
├── inference_realesrgan_video.py     # Original inference script (video)
├── cog_predict.py                    # Replicate/Cog prediction interface
├── requirements.txt
├── setup.py
├── setup.cfg
├── MANIFEST.in
├── VERSION                           # 0.3.0
├── LICENSE
├── CODE_OF_CONDUCT.md
└── README.md                         # This file
```

---

## Medical Imaging Project

### Web App (Flask)

`Medical_Imaging_Project/app.py` provides a minimal web interface for real-time X-ray enhancement.

**Pipeline per request:**

```
Upload X-ray (grayscale PNG/JPG)
   ↓
Preprocess  →  GRAY → BGR conversion
   ↓
Real-ESRGAN enhance  →  4× upscale (outscale=4)
   ↓
Postprocess  →  BGR → GRAY, resize to 1024×1024
   ↓
Compute PSNR & SSIM
   ↓
Return enhanced image + metrics in result page
```

**Routes:**

| Route | Method | Description |
|-------|---------|-------------|
| `/` | GET / POST | Upload form; POST triggers enhancement |
| `/download/<filename>` | GET | Download enhanced image |

### Utility Scripts

| Script | Purpose |
|--------|---------|
| `enhance.py` | Enhance a single X-ray; applies adaptive gamma correction, bilateral denoising, unsharp masking; prints PSNR & SSIM |
| `noise.py` | Load model, inject Gaussian noise at levels σ ∈ {5,10,15,20,25,30}, enhance each, plot Noise Level vs PSNR/SSIM |
| `graph.py` | Load paired low-res / enhanced images, compute PSNR (before & after) and SSIM, plot bar graph |

### Dataset

```
dataset/
├── Low_Resolution_XRays/   # 1 392 files  (avg ~28 KB each, ~256×256)
├── High_Resolution_XRays/  # 1 392 files  (avg ~400 KB each, ~1024×1024)
└── Enhanced_XRays/         # Output folder (initially empty)
```

Images follow the NIH Chest X-Ray naming convention: `XXXXXXXX_NNN.png`.

---

## Core Real-ESRGAN Library

The `realesrgan/` package is an installable Python module built on [BasicSR](https://github.com/XPixelGroup/BasicSR).

### Key Classes

| Class / File | Description |
|-------------|-------------|
| `RealESRGANer` (`utils.py`) | Inference wrapper: loads model, handles tiling, pre/post-pad, half-precision |
| `RealESRGANModel` (`models/realesrgan_model.py`) | Full GAN training: generator + discriminator + perceptual loss |
| `RealESRNetModel` (`models/realesrnet_model.py`) | Simplified regression-only training |
| `RealESRGANDataset` (`data/realesrgan_dataset.py`) | Unpaired dataset with on-the-fly blind degradation synthesis |
| `RealESRGANPairedDataset` (`data/realesrgan_paired_dataset.py`) | Paired HR/LR dataset for fine-tuning |
| `VGGStyleDiscriminator` (`archs/discriminator_arch.py`) | U-Net discriminator |
| `SRVGGNetCompact` (`archs/srvgg_arch.py`) | Lightweight architecture for anime/compact models |

---

## Installation

```bash
# Clone the repository
git clone https://github.com/xinntao/Real-ESRGAN
cd Real-ESRGAN

# Install dependencies
pip install -r requirements.txt

# Install the package in editable mode
pip install -e .

# Additional dependency for the medical web app
pip install flask scikit-image
```

---

## Usage

### Run the Web App

```bash
cd Medical_Imaging_Project
python app.py
```

Open `http://127.0.0.1:5000` in your browser. Upload a grayscale chest X-ray image; the app will display the enhanced result along with PSNR and SSIM scores.

> **Note:** The model file `weights/Medical_ESRGAN.pth` must be present inside `Medical_Imaging_Project/weights/`.

### Batch Enhance Images

```bash
# Enhance all images in inputs/ and save to output/
python inference_realesrgan.py \
    -n RealESRGAN_x4plus \
    -i inputs \
    -o output \
    --outscale 4
```

### Evaluate Noise Robustness

```bash
python noise.py
# Outputs: output/enhanced_noise_<level>.png for each σ
#          output/Noise_vs_Metrics.png — line plot
```

### Plot PSNR / SSIM Bar Graphs

```bash
python graph.py
# Reads paired images from Medical_Imaging_Project/uploads/ and enhanced/
# Displays a bar chart comparing PSNR before/after and SSIM
```

### Single Image Enhancement with Metrics

```bash
python enhance.py
# Edit MODEL_PATH, INPUT_PATH, OUTPUT_PATH at the top of the file
# Prints PSNR and SSIM after enhancement
```

---

## Training & Fine-Tuning

See [`docs/Training.md`](docs/Training.md) for detailed instructions. YAML config files are in `options/`.

```bash
# Train from scratch (x4 upscaling)
python realesrgan/train.py -opt options/train_realesrgan_x4plus.yml

# Fine-tune on paired medical data
python realesrgan/train.py -opt options/finetune_realesrgan_x4plus_pairdata.yml
```

Data preparation scripts are in `scripts/`:

```bash
# Crop images into 480×480 sub-patches
python scripts/extract_subimages.py

# Generate meta-info files
python scripts/generate_meta_info.py
```

---

## Model Weights

| Weight File | Location | Size | Description |
|-------------|----------|------|-------------|
| `Medical_ESRGAN.pth` | `weights/` and `Medical_Imaging_Project/weights/` | ~64 MB | Fine-tuned on chest X-ray pairs (4× scale) |

Download pretrained general-purpose models from the [model zoo](docs/model_zoo.md) and place them in the `weights/` folder.

---

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **PSNR** | Peak Signal-to-Noise Ratio (dB) — higher is better |
| **SSIM** | Structural Similarity Index — closer to 1.0 is better |

Calculated using `scikit-image` (`skimage.metrics`).

---

## Dependencies

```
basicsr>=1.4.2
facexlib>=0.2.5
gfpgan>=1.3.5
numpy
opencv-python
Pillow
torch>=1.7
torchvision
tqdm
flask          # for Medical_Imaging_Project web app
scikit-image   # for PSNR/SSIM computation
matplotlib     # for noise.py and graph.py plots
```

---

## License

This project is released under the **BSD-3-Clause License**. See [LICENSE](LICENSE) for details.

Original Real-ESRGAN by [Xintao Wang](https://github.com/xinntao).  
Medical imaging extension added as a university/research project on X-ray super-resolution.
#   R e a l - E S R G A N  
 