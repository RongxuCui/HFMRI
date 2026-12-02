# HFMRI

厚层正交切片上的三维高斯渲染。每个像素在切片中平面采样三维高斯，用像素间距和层厚做正交投影，再把密度沿像素累加。

下面的命令都在仓库根目录执行。`-s` 是场景目录，`-m` 是输出目录。

## 环境

已在 Linux、Python 3.9、PyTorch 1.12.1、CUDA 11.6 上跑通。需要一块 NVIDIA GPU，以及带 `nvcc` 的 CUDA Toolkit 11.6（conda 里的 `cudatoolkit` 只有运行库，编译扩展时不够）。

```sh
git clone https://github.com/RongxuCui/HFMRI.git
cd HFMRI
export CUDA_HOME=/usr/local/cuda-11.6   # 改成你的 nvcc 所在目录
export PATH="$CUDA_HOME/bin:$PATH"

conda env create --file environment.yml
conda activate hfmri
```

`environment.yml` 会编译 `hfmri/submodules/xray-gaussian-rasterization-voxelization`。如果这一步失败，先确认 `nvcc` 可用，再在仓库根目录单独执行：

```sh
pip install -e hfmri/submodules/xray-gaussian-rasterization-voxelization --no-build-isolation
```

## 准备一个能跑的场景

没有现成数据时，用下面的脚本生成一个 64×64 的演示场景。切片里的路径是相对仓库根目录的，所以训练也要从这里启动。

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

然后先跑 200 步，确认安装和数据都通：

```sh
python train.py -s data/demo -m output/demo --iterations 200
python test.py -m output/demo --skip_render_train
```

训练会在 `output/demo/` 写下 `cfg_args`、TensorBoard 日志，以及 `point_cloud/iteration_*/point_cloud.pickle`。测试读取同一个 `-m` 目录，默认 `--iteration -1`，也就是最新一次保存。渲染图在 `output/demo/test/iter_*/render_test/`，指标在同级的 `results.json`。

看训练曲线：

```sh
tensorboard --logdir output/demo
```

正式训练去掉 `--iterations 200` 即可，默认 30000 步，并在 7000 步和最后一步保存模型。

## 自己的数据

场景目录里要有 `dataset.json` 和 `points3d.ply`。`dataset.json` 的例子：

```json
{
  "ids": ["data/case/000.pkl", "data/case/001.pkl"],
  "total_count": 2,
  "max_density": 1.0,
  "train_ids": ["data/case/000.pkl"],
  "test_ids": ["data/case/001.pkl"]
}
```

`train_ids` 和 `test_ids` 必须和 `ids` 里的字符串完全一致。这些路径按你启动 Python 时的工作目录打开，不是相对场景目录。

每个 pickle 需要这些字段：

| 字段 | 含义 |
| --- | --- |
| `density` | 二维切片，形状 `(H, W)` |
| `rotation` | 长度 6。前 3 个数是行方向，后 3 个数是列方向 |
| `position` | 切片中心，单位毫米 |
| `pixel_spacing` | 两个像素间距，单位毫米，对应宽和高 |
| `thickness` | 层厚，单位毫米 |
| `window_center`、`window_width` | 显示窗位、窗宽，测试存图时使用 |
| `mask` | 与 `density` 同形状，测试时乘在渲染结果上 |

密度会除以 `max_density`。几何在代码里从毫米换成米。`points3d.ply` 的顶点必须有 `x`、`y`、`z`、`density` 四个属性，坐标单位是米，放在场景目录下。

## 常用参数

```sh
python train.py -s data/demo -m output/run1 \
  --iterations 30000 \
  --lambda_dssim 0.25 \
  --lambda_tv 0.2 \
  --lambda_tv_z 0.0 \
  --test_iterations 5000 10000 30000 \
  --save_iterations 7000 30000
```

`--lambda_tv_z` 大于 0 时，会沿探测器法向平移 `delta_z`（默认 0.5 mm）再渲染一次，和原图做 L1。默认只保存高斯模型。需要中断后续训时，先让训练写出 checkpoint，再用它接着跑：

```sh
python train.py -s data/demo -m output/run1 --checkpoint_iterations 7000
python train.py -s data/demo -m output/run1 --start_checkpoint output/run1/ckpt/chkpnt7000.pth
```

只渲染测试切片：

```sh
python test.py -m output/run1 --skip_render_train
```

## 借鉴

光栅化和训练脚手架借鉴了 R2-Gaussian（Zha et al., *Rectifying Radiative Gaussian Splatting for Tomographic Reconstruction*, NeurIPS 2024, https://arxiv.org/abs/2405.20693）。这里改成了正交厚层切片渲染。底层高斯实现来自 3D Gaussian Splatting，许可见 `LICENSE.md`。该许可限制为非商业的研究与评估用途。
