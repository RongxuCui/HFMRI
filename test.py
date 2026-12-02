#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import os.path as osp
import sys
import torch
from tqdm import tqdm, trange
import torchvision
import time
import numpy as np
import concurrent.futures
import yaml
from argparse import ArgumentParser
from random import randint
import cv2
import json
from third_party.SwinIR.main_test_swinir import set_model, denoise_rendering

# import SimpleITK as sitk

sys.path.append("./")
from hfmri.arguments import (
    ModelParams,
    PipelineParams,
    get_combined_args,
)
from hfmri.dataset import Scene
from hfmri.gaussian import GaussianModel, render, query, initialize_gaussian
from hfmri.utils.general_utils import safe_state, t2a
from hfmri.utils.image_utils import metric_vol, metric_proj, psnr
from hfmri.utils.loss_utils import ssim


def testing(
    dataset: ModelParams,
    pipeline: PipelineParams,
    iteration: int,
    skip_render_train: bool,
    skip_render_test: bool,
    skip_recon: bool,
    denoise: bool,
):
    # Set up dataset
    scene = Scene(
        dataset,
        shuffle=False,
    )

    # Set up Gaussians
    gaussians = GaussianModel(None)  # scale_bound will be loaded later
    loaded_iter = initialize_gaussian(gaussians, dataset, iteration)
    scene.gaussians = gaussians

    save_path = osp.join(
        dataset.model_path,
        "test",
        "iter_{}".format(loaded_iter),
    )

    # Evaluate projection train
    if not skip_render_train:
        render_set(save_path, "render_train", scene.getTrainCameras(), gaussians, pipeline, scene.max_density, denoise)
    # Evaluate projection test
    if not skip_render_test:
        render_set(save_path, "render_test", scene.getTestCameras(), gaussians, pipeline, scene.max_density, denoise)



def render_set(model_path, name, views, gaussians, pipeline, max_density, denoise):
    if denoise:
        render_path = os.path.join(model_path, name, "renders_denoised")
    else:
        render_path = os.path.join(model_path, name, "renders")
    # depth_path = os.path.join(model_path, name, "ours_{}".format(iteration), "depth")
    gts_path = os.path.join(model_path, name, "gt")

    os.makedirs(render_path, exist_ok=True)
    os.makedirs(gts_path, exist_ok=True)
    # os.makedirs(depth_path, exist_ok=True)

    renders = []
    gts = []
    image_names = []
    ssims = []
    psnrs = []
    fpss = []
    gs_nums = gaussians.get_xyz.shape[0]
    full_dict = {}
    per_view_dict = {}
    if denoise:
        model = set_model(args.denoise_model_path).to("cuda")
    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        t0 = time.time()
        results = render(view, gaussians, pipeline)
        mask = torch.from_numpy(view.valid_mask).to(results["render"].device)
        
        rendering = results["render"] * mask
        if denoise:
            rendering = denoise_rendering(rendering.unsqueeze(0), model).squeeze(0)
        torch.cuda.synchronize()
        t1 = time.time()
        
        # depth = results["depth"]
        # min_val = depth.min()
        # max_val = depth.max()
        # depth = (depth - min_val) / (max_val - min_val) * 255
        gt = view.original_image[0:3, :, :]
        img_name = view.image_name
        gts.append(gt)
        fpss.append(1 / (t1 - t0)) 
        renders.append(rendering)
        image_names.append(img_name)
        
    
    for idx in tqdm(range(len(renders)), desc="Metric evaluation progress"):
        ssims.append(ssim(renders[idx], gts[idx]))
        psnrs.append(psnr(renders[idx], gts[idx]))
        # print(renders[idx].shape, gts[idx].shape)
        view = views[idx]
        ww, wc = view.WW / max_density, view.WC / max_density
        min_val = wc - ww / 2
        # np.save(os.path.join(render_path, '{0:05d}'.format(idx) + ".npy"), renders[idx].cpu().numpy())
        # np.save(os.path.join(gts_path, '{0:05d}'.format(idx) + ".npy"), gts[idx].cpu().numpy())
        rendering = ((renders[idx] - min_val) / ww).clamp(0, 1)
        gt = ((gts[idx] - min_val) / ww).clamp(0, 1)
        
        torchvision.utils.save_image(rendering, os.path.join(render_path, '{0:05d}'.format(idx) + ".png"))
        torchvision.utils.save_image(gt, os.path.join(gts_path, '{0:05d}'.format(idx) + ".png"))

    full_dict.update({"SSIM": torch.tensor(ssims).mean().item(),
                      "PSNR": torch.tensor(psnrs).mean().item(),
                      "FPS": np.mean(fpss),
                      "NUM": gs_nums,
                    })
    per_view_dict.update({"SSIM": {name: ssim for ssim, name in zip(torch.tensor(ssims).tolist(), image_names)},
                          "PSNR": {name: psnr for psnr, name in zip(torch.tensor(psnrs).tolist(), image_names)},
                        })
    if denoise:
        with open(model_path + "/denoised_results.json", 'w') as fp:
            json.dump(full_dict, fp, indent=True)
        with open(model_path + "/denoised_per_view.json", 'w') as fp:
            json.dump(per_view_dict, fp, indent=True)
    else:
        with open(model_path + "/results.json", 'w') as fp:
            json.dump(full_dict, fp, indent=True)
        with open(model_path + "/per_view.json", 'w') as fp:
            json.dump(per_view_dict, fp, indent=True)

    print("  SSIM : {:>12.7f}".format(torch.tensor(ssims).mean(), ".5"))
    print("  PSNR : {:>12.7f}".format(torch.tensor(psnrs).mean(), ".5"))
    print("  FPS : {:>12.7f}".format(np.mean(fpss), ".5"))
    print("")


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)

    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_render_train", action="store_true", default=False)
    parser.add_argument("--skip_render_test", action="store_true", default=False)
    parser.add_argument("--skip_recon", action="store_true", default=False)
    parser.add_argument("--denoise", action="store_true", default=False)
    parser.add_argument('--task', type=str, default='color_dn', help='classical_sr, lightweight_sr, real_sr, '
                                                                     'gray_dn, color_dn, jpeg_car, color_jpeg_car')
    parser.add_argument('--noise', type=int, default=15, help='noise level: 15, 25, 50')
    parser.add_argument('--jpeg', type=int, default=40, help='scale factor: 10, 20, 30, 40')
    parser.add_argument('--training_patch_size', type=int, default=128, help='patch size used in training SwinIR. '
                                       'Just used to differentiate two different settings in Table 2 of the paper. '
                                       'Images are NOT tested patch by patch.')
    parser.add_argument('--large_model', action='store_true', help='use large model, only provided for real image sr')
    parser.add_argument('--denoise_model_path', type=str,
                        default='third_party/SwinIR/model_zoo/swinir/004_grayDN_DFWB_s128w8_SwinIR-M_noise15.pth')
    parser.add_argument('--folder_lq', type=str, default=None, help='input low-quality test image folder')
    parser.add_argument('--folder_gt', type=str, default=None, help='input ground-truth test image folder')
    parser.add_argument('--tile', type=int, default=None, help='Tile size, None for no tile during testing (testing as a whole)')
    parser.add_argument('--tile_overlap', type=int, default=32, help='Overlapping of different tiles')
    args = get_combined_args(parser)

    safe_state(args.quiet)

    with torch.no_grad():
        testing(
            model.extract(args),
            pipeline.extract(args),
            args.iteration,
            args.skip_render_train,
            args.skip_render_test,
            args.skip_recon,
            args.denoise,
        )
