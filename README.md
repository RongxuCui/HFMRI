# HFMRI

厚层正交切片上的三维高斯渲染。每个像素在切片中平面采样三维高斯，用像素间距和层厚做正交投影，再把密度沿像素累加。

## 安装

```sh
conda env create --file environment.yml
conda activate hfmri
pip install -e hfmri/submodules/xray-gaussian-rasterization-voxelization --no-build-isolation
```

需要 Linux、支持 CUDA 的 GPU，以及和 `environment.yml` 匹配的 CUDA 工具链。

## 数据

一个场景目录包含 `dataset.json`、`points3d.ply`，以及 `dataset.json` 里列出的切片 pickle。

`dataset.json`：

```json
{
  "ids": ["slices/000.pkl", "slices/001.pkl"],
  "total_count": 2,
  "max_density": 1.0,
  "train_ids": ["slices/000.pkl"],
  "test_ids": ["slices/001.pkl"]
}
```

`ids` 是全部切片。`train_ids` 和 `test_ids` 用和 `ids` 相同的路径字符串区分训练和测试。每个 pickle 至少包含：

- `density`：二维切片
- `rotation`：长度 6，前三个数是行方向，后三个数是列方向
- `position`：切片中心，单位毫米
- `pixel_spacing`：像素间距，单位毫米
- `thickness`：层厚，单位毫米
- `window_center`、`window_width`
- `mask`：与切片同形状的有效区域

`points3d.ply` 提供初始化高斯的 `x/y/z` 和 `density`。坐标用米。

## 训练和测试

```sh
python train.py -s /path/to/scene -m output/run1
python test.py -m output/run1 --skip_render_train
```

`-s` 是场景目录，`-m` 是输出目录。测试前先完成训练，`--iteration -1` 会读取最新的 checkpoint。

## 借鉴

光栅化和训练脚手架借鉴了 R2-Gaussian（Zha et al., *Rectifying Radiative Gaussian Splatting for Tomographic Reconstruction*, NeurIPS 2024, https://arxiv.org/abs/2405.20693）。这里改成了正交厚层切片渲染。底层高斯实现来自 3D Gaussian Splatting，许可见 `LICENSE.md`。
