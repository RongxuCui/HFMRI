# HFMRI rasterizer

Differentiable orthographic rasterizer and voxelizer used by HFMRI.

Each Gaussian is evaluated on the slice mid-plane. The screen Jacobian is diagonal, with pixel spacing on x/y and slice thickness on z. `opacity` in the CUDA code stores density. The implementation is adapted from [diff-gaussian-rasterization](https://github.com/graphdeco-inria/diff-gaussian-rasterization).
