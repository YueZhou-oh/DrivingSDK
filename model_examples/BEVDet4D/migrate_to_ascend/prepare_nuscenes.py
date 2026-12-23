# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Copyright (c) OpenMMLab. All rights reserved.
"""Prepare nuScenes metadata without modifying BEVDet's hard-coded converter."""

from __future__ import annotations

import argparse
import importlib.util
import os
import pickle
import sys

import numpy as np
from nuscenes import NuScenes
from nuscenes.utils.data_classes import Box
from pyquaternion import Quaternion

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE_DIR = os.environ.get("BEVDET4D_SOURCE_DIR", os.path.join(ROOT, "BEVDet"))
if SOURCE_DIR not in sys.path:
    sys.path.insert(0, SOURCE_DIR)


def _load_nuscenes_converter():
    """Load BEVDet's converter without relying on the top-level ``tools`` name.

    Some prebuilt environments install an unrelated ``tools`` package.  Since
    upstream BEVDet's ``tools`` directory is a namespace package, that regular
    package wins import resolution even when BEVDet is first on ``sys.path``.
    Loading the pinned converter by path keeps the upstream checkout untouched
    and makes data preparation independent of ambient packages.
    """
    converter_path = os.path.join(SOURCE_DIR, "tools", "data_converter", "nuscenes_converter.py")
    spec = importlib.util.spec_from_file_location("bevdet_nuscenes_converter", converter_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load BEVDet nuScenes converter from {converter_path}")
    module = importlib.util.module_from_spec(spec)

    # The pinned BEVDet source caps mmcv at 1.7.0, while existing DrivingSDK
    # environments may provide the API-compatible 1.7.2 build.  Mirror the
    # narrow import-time shim used by train.py/test.py.
    import mmcv

    mmcv_version = mmcv.__version__
    mmcv.__version__ = "1.7.0"
    try:
        spec.loader.exec_module(module)
    finally:
        mmcv.__version__ = mmcv_version
    return module


nuscenes_converter = _load_nuscenes_converter()

CLASSES = [
    "car",
    "truck",
    "construction_vehicle",
    "bus",
    "trailer",
    "barrier",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "traffic_cone",
]

CATEGORY_MAP = {
    "human.pedestrian.adult": "pedestrian",
    "human.pedestrian.child": "pedestrian",
    "human.pedestrian.wheelchair": "ignore",
    "human.pedestrian.stroller": "ignore",
    "human.pedestrian.personal_mobility": "ignore",
    "human.pedestrian.police_officer": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "animal": "ignore",
    "vehicle.car": "car",
    "vehicle.motorcycle": "motorcycle",
    "vehicle.bicycle": "bicycle",
    "vehicle.bus.bendy": "bus",
    "vehicle.bus.rigid": "bus",
    "vehicle.truck": "truck",
    "vehicle.construction": "construction_vehicle",
    "vehicle.emergency.ambulance": "ignore",
    "vehicle.emergency.police": "ignore",
    "vehicle.trailer": "trailer",
    "movable_object.barrier": "barrier",
    "movable_object.trafficcone": "traffic_cone",
    "movable_object.pushable_pullable": "ignore",
    "movable_object.debris": "ignore",
    "static_object.bicycle_rack": "ignore",
}


def _ground_truth(info):
    rotation = info["cams"]["CAM_FRONT"]["ego2global_rotation"]
    translation = info["cams"]["CAM_FRONT"]["ego2global_translation"]
    transform = -np.asarray(translation)
    quaternion = Quaternion(rotation).inverse
    boxes = []
    labels = []
    for annotation in info["ann_infos"]:
        category = CATEGORY_MAP[annotation["category_name"]]
        if category not in CLASSES or annotation["num_lidar_pts"] + annotation["num_radar_pts"] <= 0:
            continue
        box = Box(
            annotation["translation"],
            annotation["size"],
            Quaternion(annotation["rotation"]),
            velocity=annotation["velocity"],
        )
        box.translate(transform)
        box.rotate(quaternion)
        boxes.append(
            np.concatenate(
                [
                    np.asarray(box.center),
                    np.asarray(box.wlh)[[1, 0, 2]],
                    np.asarray([box.orientation.yaw_pitch_roll[0]]),
                    np.asarray(box.velocity[:2]),
                ]
            )
        )
        labels.append(CLASSES.index(category))
    return boxes, labels


def _add_annotations(root_path: str, prefix: str, version: str) -> None:
    nuscenes = NuScenes(version=version, dataroot=root_path)
    for split in ("train", "val"):
        info_path = os.path.join(root_path, f"{prefix}_infos_{split}.pkl")
        with open(info_path, "rb") as file:
            # The file is generated locally by create_nuscenes_infos above.
            dataset = pickle.load(file)  # nosec B301
        for index, info in enumerate(dataset["infos"]):
            if index % 10 == 0:
                print(f"{split}: {index}/{len(dataset['infos'])}")
            sample = nuscenes.get("sample", info["token"])
            annotations = []
            for token in sample["anns"]:
                annotation = nuscenes.get("sample_annotation", token)
                velocity = nuscenes.box_velocity(annotation["token"])
                annotation["velocity"] = np.zeros(3) if np.any(np.isnan(velocity)) else velocity
                annotations.append(annotation)
            info["ann_infos"] = annotations
            info["ann_infos"] = _ground_truth(info)
            info["scene_token"] = sample["scene_token"]
        with open(info_path, "wb") as file:
            pickle.dump(dataset, file)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root-path", default=os.path.join(SOURCE_DIR, "data", "nuscenes"))
    parser.add_argument("--version", default="v1.0-trainval", choices=["v1.0-trainval", "v1.0-mini"])
    parser.add_argument("--prefix", default="bevdetv3-nuscenes")
    args = parser.parse_args()

    root_path = os.path.abspath(args.root_path)
    previous_directory = os.getcwd()
    try:
        # The upstream converter strips its current working directory from
        # sensor paths. Run it from BEVDet so the generated paths start with
        # data/nuscenes regardless of where this wrapper was launched.
        os.chdir(SOURCE_DIR)
        nuscenes_converter.create_nuscenes_infos(
            root_path,
            args.prefix,
            version=args.version,
            max_sweeps=10,
        )
    finally:
        os.chdir(previous_directory)
    _add_annotations(root_path, args.prefix, args.version)


if __name__ == "__main__":
    main()
