# 3D Scene Reconstruction: COLMAP, NeRFacto, and Gaussian Splatting

A comprehensive comparison of state-of-the-art 3D reconstruction techniques including COLMAP (Structure-from-Motion), NeRFacto (Neural Radiance Fields), and 3D Gaussian Splatting on the NeRF Synthetic Lego dataset.

## 📋 Project Overview

This project implements and evaluates three different approaches to 3D scene reconstruction:

1. **COLMAP**: Classical Structure-from-Motion for sparse 3D reconstruction
2. **NeRFacto**: Neural Radiance Field implementation from Nerfstudio
3. **3D Gaussian Splatting**: Real-time radiance field rendering using 3D Gaussians

Our experiments demonstrate that Gaussian Splatting achieves superior reconstruction quality (PSNR: 28.45 dB, SSIM: 0.912) compared to NeRFacto (PSNR: 26.73 dB, SSIM: 0.887) while offering 2-3x faster training and real-time rendering capabilities.

## 📊 Results Summary

### Quantitative Comparison

| Method | PSNR (dB) | SSIM | Training Time | Rendering Speed |
|--------|-----------|------|---------------|-----------------|
| NeRFacto | 26.73 | 0.887 | 45-60 min | 1-2 FPS |
| **Gaussian Splatting** | **28.45** | **0.912** | **15-20 min** | **60+ FPS** |

### COLMAP Reconstruction
- **3D Points**: 13,495
- **Bounding Box Volume**: 92,836.25 cubic units
- **Dataset**: NeRF Synthetic Lego (construction vehicle)

## 🗂️ Repository Structure

```
.
├── 3d_recon_colmap_nerf/
│   ├── 01_run_colmap.py              # COLMAP sparse reconstruction
│   ├── 02_colmap_to_nerf.py          # Convert COLMAP to NeRF format
│   ├── 03_train_nerfacto.py          # NeRFacto training script
│   ├── 04_render_test.py             # Render test views
│   ├── 06_evaluate.py                # Evaluation metrics (PSNR, SSIM)
│   ├── 07_visualize.py               # Visualization tools
│
├── Gaussian_Splatting_IVP_Proj.ipynb # Complete Gaussian Splatting pipeline
│
├── data/
│   └── lego/                         # NeRF Synthetic Lego dataset
│       ├── train/                    # Training images (69 images)
│       ├── val/                      # Validation images (18 images)
│       ├── test/                     # Test images (18 images)
│       ├── transforms_train.json     # Camera poses for training
│       ├── transforms_val.json       # Camera poses for validation
│       └── transforms_test.json      # Camera poses for testing
│
└── README.md                      
```

## 🚀 Getting Started

### Prerequisites

```bash
# Python 3.8+
python --version

# CUDA-capable GPU (recommended)
nvidia-smi
```

### Installation

#### 1. COLMAP Setup

```bash
# Install COLMAP
sudo apt-get install colmap

# Or build from source: https://colmap.github.io/install.html
```

#### 2. Nerfstudio (for NeRFacto)

```bash
# Create conda environment
conda create -n nerfstudio python=3.8
conda activate nerfstudio

# Install nerfstudio
pip install nerfstudio

# Verify installation
ns-train --help
```

#### 3. Gaussian Splatting

```bash
# Clone the original Gaussian Splatting repository
git clone https://github.com/graphdeco-inria/gaussian-splatting --recursive

# Install dependencies
cd gaussian-splatting
pip install -r requirements.txt

# Install submodules
pip install submodules/diff-gaussian-rasterization
pip install submodules/simple-knn
```

## 📖 Usage

### Dataset Preparation

The project uses the **NeRF Synthetic Lego dataset**, which contains multi-view images of a LEGO construction vehicle.

```bash
# Download the dataset
# The dataset should be organized as:
# data/lego/
#   ├── train/ (69 images)
#   ├── val/ (18 images)
#   ├── test/ (18 images)
#   └── transforms_*.json
```

### Pipeline Execution

#### Step 1: COLMAP Reconstruction

```bash
cd 3d_recon_colmap_nerf
python 01_run_colmap.py --data_dir ../data/lego
```

This generates:
- Sparse point cloud (13,495 points)
- Camera poses and intrinsics
- Feature matches and triangulation

#### Step 2: Convert to NeRF Format

```bash
python 02_colmap_to_nerf.py --colmap_dir ./output/colmap --output_dir ./output/nerf
```

#### Step 3: Train NeRFacto

```bash
python 03_train_nerfacto.py \
    --data ./output/nerf \
    --output_dir ./output/nerfacto \
    --max_num_iterations 30000
```

Training takes approximately 45-60 minutes on a single GPU.

#### Step 4: Render and Evaluate NeRFacto

```bash
# Render test views
python 04_render_test.py --model_path ./output/nerfacto/model.ckpt

# Evaluate metrics
python 06_evaluate.py --rendered_dir ./output/renders --gt_dir ../data/lego/test
```

Expected output:
- PSNR: ~26.73 dB
- SSIM: ~0.887

#### Step 5: Visualize Results

```bash
python 07_visualize.py --colmap_dir ./output/colmap
```

### Gaussian Splatting Pipeline

The Gaussian Splatting implementation is provided as a Jupyter notebook for easier experimentation.

```bash
# Launch Jupyter
jupyter notebook Gaussian_Splatting_IVP_Proj.ipynb
```

The notebook includes:
1. Data loading and preprocessing
2. COLMAP initialization
3. Gaussian primitive optimization (3,000 iterations)
4. Rendering and evaluation
5. Visualization of results

Expected results:
- PSNR: ~28.45 dB
- SSIM: ~0.912
- Training time: 15-20 minutes

## 📈 Evaluation Metrics

### PSNR (Peak Signal-to-Noise Ratio)
Measures pixel-wise reconstruction quality. Higher is better.
- **NeRFacto**: 26.73 dB
- **Gaussian Splatting**: 28.45 dB ✓

### SSIM (Structural Similarity Index)
Measures perceptual similarity considering luminance, contrast, and structure.
- **NeRFacto**: 0.887
- **Gaussian Splatting**: 0.912 ✓

## 🎯 Key Features

### COLMAP Pipeline
- ✅ Feature extraction with SIFT
- ✅ Exhaustive feature matching
- ✅ Incremental Structure-from-Motion
- ✅ Bundle adjustment optimization
- ✅ Sparse point cloud generation (13,495 points)

### NeRFacto Implementation
- ✅ Multi-resolution hash encoding
- ✅ Proposal network for efficient sampling
- ✅ Appearance embeddings
- ✅ Total variation regularization
- ✅ 30,000 training iterations

### Gaussian Splatting
- ✅ 3D Gaussian primitive representation
- ✅ Adaptive density control
- ✅ Spherical harmonic colors
- ✅ Real-time rendering (60+ FPS)
- ✅ Superior reconstruction quality

## 📊 Detailed Results

### Visual Quality Comparison

The project includes comprehensive visual comparisons:
- Ground truth vs. NeRFacto renderings
- Ground truth vs. Gaussian Splatting renderings (5 viewpoints)
- COLMAP sparse reconstruction visualization

Gaussian Splatting demonstrates:
- ✓ Sharper fine details (LEGO studs, edges)
- ✓ Better color reproduction
- ✓ Cleaner object boundaries
- ✓ More accurate view-dependent effects

### Training Efficiency

| Metric | NeRFacto | Gaussian Splatting | Improvement |
|--------|----------|-------------------|-------------|
| Iterations | 30,000 | 3,000 | 10x fewer |
| Time | 45-60 min | 15-20 min | 2-3x faster |
| GPU Memory | ~8 GB | ~6 GB | 25% less |

### Rendering Performance

- **NeRFacto**: 1-2 FPS (requires neural network queries)
- **Gaussian Splatting**: 60+ FPS (rasterization-based)
- **Speedup**: 30-60x faster rendering

## 🔬 Technical Details

### Dataset Split
- **Training**: 69 images (65%)
- **Validation**: 18 images (17%)
- **Test**: 18 images (18%)

### Hardware Used
- GPU: NVIDIA RTX 3090 / A100 (recommended)
- RAM: 32 GB minimum
- Storage: 50 GB for full pipeline

### Software Versions
- Python: 3.8+
- PyTorch: 1.13+
- CUDA: 11.7+
- Nerfstudio: 0.3.0+
- COLMAP: 3.8+

---

**Course**: Image and Video Processing  
**Institution**: New York University  
**Semester**: Fall 2024
