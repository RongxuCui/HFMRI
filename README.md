# HFMRI

3D Gaussian rendering for thick orthogonal slices. Each pixel samples the Gaussians on the slice mid-plane. The projection is orthographic, using the pixel spacing and slice thickness, and densities are summed per pixel.

Run every command from the repository root. `-s` is the scene directory and `-m` is the output directory.

## Setup

Tested on Linux with Python 3.9, PyTorch 1.12.1, and CUDA 11.6. You need an NVIDIA GPU and a CUDA Toolkit 11.6 install that provides `nvcc`. The `cudatoolkit` package from conda is only the runtime and is not enough to compile the extension.

```sh
git clone https://github.com/RongxuCui/HFMRI.git
cd HFMRI
export CUDA_HOME=/usr/local/cuda-11.6   # directory that contains nvcc
export PATH="$CUDA_HOME/bin:$PATH"

conda env create --file environment.yml
conda activate hfmri
```

`environment.yml` builds `hfmri/submodules/xray-gaussian-rasterization-voxelization`. If that step fails, check that `nvcc` is on `PATH`, then run this from the repository root:

```sh
pip install -e hfmri/submodules/xray-gaussian-rasterization-voxelization --no-build-isolation
```

## Make a scene you can run

If you do not have data yet, this script writes a 64×64 demo scene. Paths inside the slices are relative to the repository root, so start training from that same directory.

```sh
python - << 'PY'
import json, os, pickle
import numpy as np
from plyfile import PlyData, PlyElement

scene = "data/demo"
os.makedirs(scene, exist_ok=True)
h = w = 64
yy, xx = np.mgrid[0:h, 0:w]
density = np.exp(-((yy - 32) ** 2 + (xx - 32) ** 2) / 80).astype(np.float32)
mask = np.ones((h, w), np.float32)
payload = {
    "density": density,
    "rotation": np.array([1, 0, 0, 0, 1, 0], np.float32),
    "position": np.zeros(3, np.float32),
    "pixel_spacing": np.array([1.0, 1.0], np.float32),
    "thickness": np.float32(5.0),
    "window_center": np.float32(0.5),
    "window_width": np.float32(1.0),
    "mask": mask,
}
paths = []
for i in range(4):
    path = os.path.join(scene, f"{i:03d}.pkl")
    with open(path, "wb") as f:
        pickle.dump(payload, f)
    paths.append(path)
with open(os.path.join(scene, "dataset.json"), "w") as f:
    json.dump({
        "ids": paths,
        "total_count": len(paths),
        "max_density": float(density.max()),
        "train_ids": paths[:3],
        "test_ids": paths[3:],
    }, f, indent=2)

rng = np.random.default_rng(0)
n = 2000
xyz = np.stack([
    rng.uniform(-0.03, 0.03, n),
    rng.uniform(-0.03, 0.03, n),
    rng.normal(0.0, 0.001, n),
], 1).astype(np.float32)
dens = rng.uniform(0.05, 0.5, (n, 1)).astype(np.float32)
dtype = [("x", "f4"), ("y", "f4"), ("z", "f4"), ("density", "f4")]
elements = np.empty(n, dtype=dtype)
elements[:] = list(map(tuple, np.concatenate([xyz, dens], 1)))
PlyData([PlyElement.describe(elements, "vertex")]).write(os.path.join(scene, "points3d.ply"))
print("wrote", scene)
PY
```

Run 200 iterations first to check the install and the data:

```sh
python train.py -s data/demo -m output/demo --iterations 200
python test.py -m output/demo --skip_render_train
```

Training writes `cfg_args`, TensorBoard logs, and `point_cloud/iteration_*/point_cloud.pickle` under `output/demo/`. Testing reads that same `-m` directory. `--iteration -1`, the default, loads the latest saved model. Rendered images go to `output/demo/test/iter_*/render_test/`, and metrics go to `results.json` beside that folder.

View the training curves:

```sh
tensorboard --logdir output/demo
```

For a full run, drop `--iterations 200`. The default is 30,000 iterations, with checkpoints of the Gaussians saved at step 7,000 and at the end.

## Your own data

A scene directory needs `dataset.json` and `points3d.ply`. Example `dataset.json`:

```json
{
  "ids": ["data/case/000.pkl", "data/case/001.pkl"],
  "total_count": 2,
  "max_density": 1.0,
  "train_ids": ["data/case/000.pkl"],
  "test_ids": ["data/case/001.pkl"]
}
```

Strings in `train_ids` and `test_ids` must match `ids` exactly. Those paths are opened from the working directory where you launch Python, not from the scene directory.

Each pickle needs these fields:

| Field | Meaning |
| --- | --- |
| `density` | 2D slice, shape `(H, W)` |
| `rotation` | Length 6. The first 3 values are the row direction, the next 3 are the column direction |
| `position` | Slice center, in millimeters |
| `pixel_spacing` | Two spacings, in millimeters, for width and height |
| `thickness` | Slice thickness, in millimeters |
| `window_center`, `window_width` | Display window, used when test images are saved |
| `mask` | Same shape as `density`. Multiplied onto the rendering at test time |

Density is divided by `max_density`. Geometry is converted from millimeters to meters in the loader. `points3d.ply` must sit in the scene directory. Its vertices need the properties `x`, `y`, `z`, and `density`, with coordinates in meters.

## Common options

```sh
python train.py -s data/demo -m output/run1 \
  --iterations 30000 \
  --lambda_dssim 0.25 \
  --lambda_tv 0.2 \
  --lambda_tv_z 0.0 \
  --test_iterations 5000 10000 30000 \
  --save_iterations 7000 30000
```

When `--lambda_tv_z` is greater than 0, the camera is shifted by `delta_z` (default 0.5 mm) along the detector normal and that rendering is compared with the original image by L1. By default only the Gaussian model is saved. To resume after a stop, write a checkpoint during training and start from it:

```sh
python train.py -s data/demo -m output/run1 --checkpoint_iterations 7000
python train.py -s data/demo -m output/run1 --start_checkpoint output/run1/ckpt/chkpnt7000.pth
```

Render the test slices only:

```sh
python test.py -m output/run1 --skip_render_train
```

## Acknowledgement

The rasterizer and training scaffold are based on R2-Gaussian (Zha et al., *Rectifying Radiative Gaussian Splatting for Tomographic Reconstruction*, NeurIPS 2024, https://arxiv.org/abs/2405.20693). This repository changes that pipeline to orthographic thick-slice rendering. The underlying Gaussian implementation comes from 3D Gaussian Splatting. See `LICENSE.md`. That license allows non-commercial research and evaluation use only.


## SwinIR denoising

This branch adds grayscale SwinIR denoising on rendered slices. `main` does not include it.

```sh
pip install timm requests
mkdir -p third_party/SwinIR/model_zoo/swinir
wget -O third_party/SwinIR/model_zoo/swinir/004_grayDN_DFWB_s128w8_SwinIR-M_noise15.pth \
  https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/004_grayDN_DFWB_s128w8_SwinIR-M_noise15.pth

python test.py -m output/demo --skip_render_train --denoise
```

`--denoise` loads a 1-channel denoising SwinIR and runs it on the rendered image before metrics are computed. The checkpoint above is the official noise-15 grayscale model. Weights are not stored in git; download them with the command above. SwinIR itself is the code of Jingyun Liang et al., https://github.com/JingyunLiang/SwinIR.
