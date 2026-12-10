<div align="center">
  <h1 align="center">DiffSSC: Semantic LiDAR Scan Completion using Denoising Diffusion Probabilistic Models</h1>

  <p align="center">
    <a href="https://helincao618.github.io/">Helin Cao</a> and <a href=https://www.ais.uni-bonn.de/behnke/ target=_blank rel=noopener>Sven Behnke</a>
      <br>
      University of Bonn and Lamarr Institute, Bonn, Germany
    <br />
    <strong>IROS 2025</strong>
    <br />
    <a href="https://arxiv.org/abs/2409.18092">Arxiv</a> | <a href="https://sites.google.com/view/diffssc">Project page</a>
    <br />
  </p>
</div>

# Teaser

<img src="./teaser/diffssc.gif"  />

# Table of Content
- [Preparing](#preparing)
  - [Setup](#setup)  
  - [Datasets](#datasets)
- [Running](#running)
  - [Training](#training)
  - [Evaluation](#evaluation)
  - [Inference](#inference)
  - [Visualization](#visualization)
- [Citation](#citation)
- [License and Acknowledgement](#license-and-acknowledgement)

# Preparing

## Setup

We recommend you to use [anaconda](https://www.anaconda.com/) to manage dependencies. You may need to change the torch and cuda version according to your computer. Install an [spconv](https://github.com/traveller59/spconv) build that matches that CUDA version (`spconv-cu128` below is for CUDA 12.8).

1. Create conda environment:
```
conda create --name diffssc python=3.10
conda activate diffssc
```

2. Please install [PyTorch](https://pytorch.org/) (2.x):
```
conda install pytorch torchvision torchaudio pytorch-cuda=12.8 -c pytorch -c nvidia
```

3. Install the additional dependencies:
```
cd DiffSSC/
pip install -r requirements.txt
pip install spconv-cu128
```

## Datasets

1. Download the SemanticKITTI odometry scans (velodyne, labels, calibration, poses) and the **Semantic Scene Completion dataset v1.1** (voxel labels and invalid masks) from the [SemanticKITTI website](http://www.semantic-kitti.org/dataset.html#download). Point `SEMKITTI_ROOT` at the folder that contains `sequences/`:

    ```
    └── $SEMKITTI_ROOT/
      └── sequences
        ├── 00
        | ├── labels
        | ├── velodyne
        | ├── voxels
        | ├── calib.txt
        | └── poses.txt
        ├── 01
        ...
    ```

2. Build the aggregated maps and the per-scan training samples. Cylinder3D probabilities for the conditional scan are produced by the pretrained model in `torch-pointcloud`. Cached files go to `$DIFFSSC_CACHE` (default `~/.cache/diffssc`).

```
export SEMKITTI_ROOT=/path/to/semantic_kitti/dataset
export PYTHONPATH=.
python scripts/build_maps.py
python scripts/build_samples.py
```

# Running

Run every command from the repository root with `PYTHONPATH=.`.

## Training

Train the diffusion model, then the refinement network. Checkpoints are written into the `--out` directory (`last.pt`, and one file per epoch for the diffusion model).

```
python scripts/train_diffusion.py --out runs/diffusion
python scripts/train_refine.py --out runs/refine
```

## Inference

```
python scripts/infer.py \
  --ckpt runs/diffusion/last.pt \
  --refine_ckpt runs/refine/last.pt \
  --sampler ve --eta 0 --guidance 1 --point_eps_scale 0.5 \
  --out results/pred
```

## Evaluation

Generate the panoramic voxel ground truth, then score a prediction directory. `--key` is `diff`, `refine`, `input` or `target`.

```
python scripts/gen_ssc_gt.py --seq 08
python scripts/evaluate.py --pred results/pred --key refine
```

## Visualization

```
python scripts/visualize.py \
  --ckpt runs/diffusion/last.pt \
  --refine_ckpt runs/refine/last.pt \
  --out results/vis
```

# Citation
If you find this work or code useful, please cite our paper and give this repo a star :)
```
@inproceedings{cao2025diffssc,
  title = {{DiffSSC}: Semantic {LiDAR} Scan Completion using Denoising Diffusion Probabilistic Models},
  author = {Cao, Helin and Behnke, Sven},
  booktitle = {IEEE/RSJ Int. Conf. on Intelligent Robots and Systems (IROS)},
  year = {2025},
}
```

# License and Acknowledgement
DiffSSC is released under the [MIT license](./LICENSE). Our code follows several awesome repositories. We appreciate them for making their codes available to public.
- [LiDiff](https://github.com/PRBonn/LiDiff)
- [DVIS](https://github.com/SirWyver/dvis)
- [LMSCNet](https://github.com/astra-vision/LMSCNet)
- [SemanticKitti](https://github.com/PRBonn/semantic-kitti-api)
- [Cylinder3D](https://github.com/xinge008/Cylinder3D)
