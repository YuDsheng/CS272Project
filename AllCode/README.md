# Enhanced Visual Localization System

This project implements a robust visual localization system featuring two state-of-the-art approaches for 6-DOF camera pose estimation: **Enhanced PoseNet** (direct regression) and **Scene Coordinate (SC) Network** (indirect matching via PnP). It includes a comprehensive 3D visualization suite to analyze trajectories and errors.

## 1. Project Overview

The repository provides two main pipelines:

* **Enhanced PoseNet**: An end-to-end regression network utilizing ResNet backbones, attention mechanisms (CBAM/Coord), multi-scale feature fusion (FPN/Adaptive), and continuous 6D rotation representations.
* **Scene Coordinate (SC) Network**: Predicts 3D scene coordinates for every pixel, followed by a robust PnP solver to estimate the pose.
* **3D Visualization**: A specialized tool built on Open3D to visualize 3D scene meshes, Ground Truth (GT) trajectories, and predicted camera frustums with error-coded heatmaps.

---

## 2. Environment Setup

We recommend using **Anaconda** or **Miniconda** to manage dependencies.

### 2.1 Create Conda Environment

```bash
# Create and activate a new environment
conda create -n dl_venv python=3.9
conda activate dl_venv

```

### 2.2 Install Core Dependencies

The system requires specific versions of numerical and image processing libraries:

```bash
# Core numerical and logging libraries
pip install "numpy>=1.12,<2" "PyYAML>=6.0" "scipy>=1.9.0" "tensorboard>=2.10.0" tqdm

# Image processing
pip install "Pillow>=9.0.0" opencv-python==4.6.0.66

# 3D Processing & Visualization
pip install "open3d>=0.16.0" "trimesh>=3.15.0" "pygltflib>=1.15.0"

```

### 2.3 Install PyTorch

Choose the version compatible with your hardware (CUDA 11.8+ recommended):

```bash
# Example for CUDA 11.8
pip install torch>=2.0.0 torchvision>=0.15.0 --index-url https://download.pytorch.org/whl/cu118

```

---

## 3. Data Preparation

The system is optimized for the **7-Scenes Dataset**. Organize your data as follows:

```text
./datasets/7scenes/
├── chess/
│   ├── seq-01/
│   ├── seq-02/
│   └── ...
├── fire/
├── heads/
├── office/
├── pumpkin/
├── redkitchen/
└── stairs/

```

---

## 4. Usage Guide

### 4.1 Training Enhanced PoseNet

To train the direct regression model on a specific scene (e.g., `chess`):

```bash
python train.py \
    --dataset 7scenes \
    --data_root ./datasets/7scenes \
    --scene chess \
    --backbone resnet34 \
    --attention cbam \
    --rotation_type 6d \
    --batch_size 32 \
    --epochs 200

```

* **Backbone**: Supports `resnet18` up to `resnet152`.
* **Attention**: Choose between `cbam`, `coord`, or `none`.

### 4.2 Training Scene Coordinate (SC) Network

To train the SC network which predicts 3D points:

```bash
python train_sc.py \
    --data_root ./datasets/7scenes \
    --scene chess \
    --backbone resnet34 \
    --batch_size 8 \
    --epochs 100

```

### 4.3 Evaluation

Evaluate a trained model to obtain median error metrics:

```bash
python test.py \
    --data_root ./datasets/7scenes \
    --scene chess \
    --save_dir ./checkpoints/7scenes/chess/resnet34_cbam_6d_fpn

```

---

## 5. 3D Visualization

The `eval_3d_viz_main.py` script offers several modes to inspect results:

* **Standard Comparison**: Compare Predicted vs. GT poses side-by-side.
```bash
python eval_3d_viz_main.py --scene chess --auto-model

```


* **Error Heatmap**: Color the camera frustums based on position (`pos`) or rotation (`deg`) error.
```bash
python eval_3d_viz_main.py --scene chess --auto-model --error-color pos

```


* **Error Lines**: Draw lines connecting GT and Predictions to visualize displacement.
```bash
python eval_3d_viz_main.py --scene chess --auto-model --show-error

```



---

## 6. Project Structure

```text
.
├── models/            # Architecture definitions (PoseNet, SC-Net)
├── data_loader/       # Dataset handlers for 7-Scenes
├── utils/             # Trainers, PnP solvers, and loss functions
├── eval_3d_viz/       # Internal visualization package
├── dmap23d.py         # TSDF-based 3D reconstruction script
├── run_ablations.py   # Batch script for ablation studies
└── eval_3d_viz_main.py # Visualization entry point

```