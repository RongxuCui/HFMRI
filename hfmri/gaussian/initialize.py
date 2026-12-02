import os
import sys
import os.path as osp
import numpy as np

sys.path.append("./")
from hfmri.gaussian.gaussian_model import GaussianModel
from hfmri.arguments import ModelParams
from hfmri.utils.graphics_utils import fetchPly
from hfmri.utils.system_utils import searchForMaxIteration


def initialize_gaussian(gaussians: GaussianModel, args: ModelParams, loaded_iter=None):
    if loaded_iter:
        if loaded_iter == -1:
            loaded_iter = searchForMaxIteration(
                osp.join(args.model_path, "point_cloud")
            )
        ply_path = os.path.join(
            args.model_path,
            "point_cloud",
            "iteration_" + str(loaded_iter),
            "point_cloud.pickle",  # Pickle rather than ply
        )
        assert osp.exists(ply_path), f"Cannot find {ply_path} for loading."
        gaussians.load_ply(ply_path)
        print("Loading trained model at iteration {}".format(loaded_iter))
    else:
        ply_path = os.path.join(args.source_path, "points3d.ply")
        if not osp.exists(ply_path):
            raise FileNotFoundError(f"Cannot find initialization point cloud: {ply_path}")
        pcd = fetchPly(ply_path)
        xyz = np.asarray(pcd.points)
        density = np.asarray(pcd.density)
        gaussians.create_from_pcd(xyz, density, 1.0)

    return loaded_iter
