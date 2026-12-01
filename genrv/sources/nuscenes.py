"""nuScenes 변환기(nuscenes-devkit 사용).

키프레임(2Hz)만이 아니라 sweep(약 12Hz) 영상까지 써서 목표 fps 로 솎는다. 기준 카메라는 CAM_FRONT 이고,
다른 카메라는 기준 시각에 가장 가까운 프레임을 붙인다. 차량 좌표는 x 앞, y 왼쪽, z 위(FLU)이다.

opts: version("v1.0-trainval"), splits_from_devkit(True 면 공식 train/val 장면 구분 사용)
"""
from __future__ import annotations

import os
from typing import Iterator

import numpy as np

from ..clipfmt import Clip, make_T, nearest, pick_clip_indices, prepare_image, quat_wxyz_to_R, relative_poses, scale_K, split_of
from . import Cfg

CAMS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK_RIGHT", "CAM_BACK"]

_NUSC = {}


def _nusc(root: str, version: str):
    k = (root, version)
    if k not in _NUSC:
        from nuscenes.nuscenes import NuScenes  # pip install nuscenes-devkit

        _NUSC[k] = NuScenes(version=version, dataroot=root, verbose=False)
    return _NUSC[k]


def list_units(root: str, opts: dict) -> list[tuple[str, str, str]]:
    version = opts.get("version", "v1.0-trainval")
    nusc = _nusc(root, version)
    return [(root, version, s["token"]) for s in nusc.scene]


def _official_split(version: str, name: str) -> str | None:
    try:
        from nuscenes.utils.splits import create_splits_scenes

        sp = create_splits_scenes()
    except Exception:
        return None
    if "mini" in version:
        return "val" if name in sp.get("mini_val", []) else "train"
    return "val" if name in sp.get("val", []) else "train"


def _channel_frames(nusc, first_sd_token: str):
    sds = []
    tok = first_sd_token
    while tok:
        sd = nusc.get("sample_data", tok)
        sds.append(sd)
        tok = sd["next"]
    return sds


def clips(unit, cfg: Cfg) -> Iterator[Clip]:
    root, version, scene_token = unit
    nusc = _nusc(root, version)
    scene = nusc.get("scene", scene_token)
    name = scene["name"]
    split = None
    if cfg.opts.get("splits_from_devkit", True):
        split = _official_split(version, name)
    split = split or split_of(name, cfg.val_pct)

    cams = cfg.cameras or CAMS
    first = nusc.get("sample", scene["first_sample_token"])
    per_cam = {}
    for cam in cams:
        sds = _channel_frames(nusc, first["data"][cam])
        per_cam[cam] = sds
    ref = per_cam[cams[0]]
    ref_t = np.array([sd["timestamp"] for sd in ref], dtype=np.int64) * 1000  # us -> ns
    cam_t = {c: np.array([sd["timestamp"] for sd in per_cam[c]], dtype=np.int64) * 1000 for c in cams}

    calib = {}
    for cam in cams:
        cs = nusc.get("calibrated_sensor", per_cam[cam][0]["calibrated_sensor_token"])
        calib[cam] = cs

    for c, idx in enumerate(pick_clip_indices(ref_t, cfg.fps, cfg.frames, cfg.stride)):
        t_ref = ref_t[idx]
        frames, K, c2e = {}, {}, {}
        ok = True
        for cam in cams:
            j = nearest(t_ref, cam_t[cam])
            if np.max(np.abs(cam_t[cam][j] - t_ref)) > 0.5e9 / cfg.fps:
                ok = False
                break
            imgs = []
            src_hw = None
            for jj in j:
                with open(os.path.join(root, per_cam[cam][int(jj)]["filename"]), "rb") as f:
                    data, src_hw = prepare_image(f.read(), cfg.size, cfg.quality)
                imgs.append(data)
            frames[cam] = imgs
            cs = calib[cam]
            K[cam] = scale_K(cs["camera_intrinsic"], src_hw, cfg.size)
            c2e[cam] = make_T(quat_wxyz_to_R(cs["rotation"]), cs["translation"]).tolist()
        if not ok:
            continue
        world = []
        for jj in idx:
            ep = nusc.get("ego_pose", ref[int(jj)]["ego_pose_token"])
            world.append(make_T(quat_wxyz_to_R(ep["rotation"]), ep["translation"]))
        yield Clip(
            dataset="nuscenes",
            scene=name,
            t_ns=[int(t) for t in t_ref],
            cameras=[c.lower() for c in cams],
            frames={c.lower(): frames[c] for c in cams},
            size=cfg.size,
            fps=cfg.fps,
            K={c.lower(): K[c] for c in cams},
            cam_to_ego={c.lower(): c2e[c] for c in cams},
            ego_poses=relative_poses(world),
            ego_frame="flu",
            extra={"location": nusc.get("log", scene["log_token"]).get("location")},
            split=split,
            start_index=c,
        )
