import os
import sys
from typing import NamedTuple
import numpy as np
import json
import torch
import pickle

# Distance from the slice center back to the detector plane, in meters.
DETECTOR_GAP_M = 0.2


class CameraInfo(NamedTuple):
    uid: int
    R: np.array
    T: np.array
    T_z: np.array
    image_path: str
    image_name: str
    image: np.array
    width: int
    height: int
    WW: int
    WC: int
    pixel_spacing: np.array
    thickness: np.array
    valid_mask: np.array
    scanner_cfg: dict


class SceneInfo(NamedTuple):
    train_cameras: list
    test_cameras: list
    vol: torch.tensor
    scanner_cfg: dict
    scene_scale: float
    max_density: float


def readDicomCameras(image_folder, mask_scal, delta_z=0.0005):
    cam_infos = []
    with open(f'{image_folder}/dataset.json', 'r') as f:
        dataset_json = json.load(f)

    all_data = dataset_json['ids']
    imgs_num = dataset_json['total_count']
    max_density = dataset_json['max_density']
    for id, data_path in enumerate(all_data):

        sys.stdout.write('\r')
        sys.stdout.write("Reading camera {}/{}".format(id + 1, imgs_num))
        sys.stdout.flush()
        with open(data_path, 'rb') as f:
            loaded_data = pickle.load(f)
        image = loaded_data['density']
        # if data_path in dataset_json['train_ids']:
        # image[image <= mask_scal * max_density] = 0.0
        O = loaded_data['rotation'].reshape(2, 3)
        r = O[0]
        c = O[1]
        n = -np.cross(r, c)
        R = np.column_stack((r, c, n)) # C2W
        T2 = loaded_data['position'] / 1000.0 # C2W Pos
        image_name = os.path.basename(data_path).split(".")[0]
        height = image.shape[0]
        width = image.shape[1]
        pixel_spacing = loaded_data['pixel_spacing'] / 1000.0
        thickness = loaded_data['thickness'] / 1000.0
        delta_x = (width - 1) / 2 * pixel_spacing[0]
        delta_y = (height - 1) / 2 * pixel_spacing[1]
        T = - np.transpose(R) @ (T2 + delta_x * r + delta_y * c - (DETECTOR_GAP_M + thickness / 2) * n) #  W2C Pos
        T_z = - np.transpose(R) @ (T2 + delta_x * r + delta_y * c - (DETECTOR_GAP_M + thickness / 2 - delta_z) * n) #  W2C Pos
        wc, ww = loaded_data['window_center'], loaded_data['window_width']
        valid_mask = loaded_data['mask']
        
        cam_info = CameraInfo(uid=id, R=R, T=T, T_z=T_z, image_path=data_path, image = image / max_density,
                                image_name=image_name, pixel_spacing=pixel_spacing,
                                thickness=thickness, width=width, height=height, valid_mask=valid_mask,
                                WW=ww, WC=wc, scanner_cfg=None)
        cam_infos.append(cam_info)

    sys.stdout.write('\n')
    return cam_infos, max_density

def readDicomSceneInfo(path, eval, mask_scal, delta_z=0.0005):
    with open(f'{path}/dataset.json', 'r') as f:
        dataset_json = json.load(f)
    val_id = dataset_json['test_ids']
    train_id = dataset_json['train_ids']

    cam_infos, max_density = readDicomCameras(path, mask_scal, delta_z)
    if eval:
        train_cam_infos = [c for idx, c in enumerate(cam_infos) if c.image_path in train_id]
        test_cam_infos = [c for idx, c in enumerate(cam_infos) if c.image_path in val_id]
    else:
        train_cam_infos = cam_infos
        test_cam_infos = []

    scene_info = SceneInfo(
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           scanner_cfg=None,
                           vol=None,
                           scene_scale=None, 
                           max_density=max_density)
    return scene_info

sceneLoadTypeCallbacks = {
    "Dicom": readDicomSceneInfo,
}
