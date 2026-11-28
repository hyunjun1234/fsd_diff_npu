"""Argoverse 2 Sensor 변환기.

폴더 구조(av2 사용자 안내 기준): <split>/<log_id>/sensors/cameras/<camera>/<timestamp_ns>.jpg,
<log_id>/calibration/intrinsics.feather, egovehicle_SE3_sensor.feather, <log_id>/city_SE3_egovehicle.feather.
feather 열 이름(sensor_name, fx_px, fy_px, cx_px, cy_px, height_px, width_px, qw, qx, qy, qz, tx_m, ty_m, tz_m,
timestamp_ns)은 av2 API 기준이며 확인 필요. pandas 와 pyarrow 가 필요하다.
차량 좌표는 x 앞, y 왼쪽, z 위(FLU)이다. 카메라 좌표는 OpenCV 규칙과 같다고 보고 그대로 쓴다(확인 필요).

전방 가운데 카메라(ring_front_center)는 세로 영상(1550x2048)이라 가로 출력으로 자르면 위아래가 많이 잘린다.
"""
from __future__ import annotations

import os
from typing import Iterator

import numpy as np

from ..clipfmt import Clip, make_T, nearest, pick_clip_indices, prepare_image, quat_wxyz_to_R, relative_poses, scale_K, split_of
from . import Cfg

CAMS = [
    "ring_front_center",
    "ring_front_left",
    "ring_front_right",
    "ring_side_left",
    "ring_side_right",
    "ring_rear_left",
    "ring_rear_right",
]


def list_units(root: str, opts: dict) -> list[str]:
    out = []
    for dirpath, dirs, _ in os.walk(root):
        if "sensors" in dirs and os.path.isdir(os.path.join(dirpath, "sensors", "cameras")):
            out.append(dirpath)
            dirs[:] = []  # 로그 아래로는 더 내려가지 않는다
    return sorted(out)


def _read_feather(path: str):
    import pandas as pd

    return pd.read_feather(path)


def clips(log_dir: str, cfg: Cfg) -> Iterator[Clip]:
    log_id = os.path.basename(os.path.normpath(log_dir))
    parent = os.path.basename(os.path.dirname(os.path.normpath(log_dir))).lower()
    split = {"train": "train", "val": "val", "test": "val"}.get(parent) or split_of(log_id, cfg.val_pct)

    cams = cfg.cameras or CAMS
    cam_root = os.path.join(log_dir, "sensors", "cameras")
    files, cam_t = {}, {}
    for cam in cams:
        d = os.path.join(cam_root, cam)
        names = sorted(n for n in os.listdir(d) if n.endswith(".jpg"))
        files[cam] = [os.path.join(d, n) for n in names]
        cam_t[cam] = np.array([int(os.path.splitext(n)[0]) for n in names], dtype=np.int64)

    intr = _read_feather(os.path.join(log_dir, "calibration", "intrinsics.feather")).set_index("sensor_name")
    extr = _read_feather(os.path.join(log_dir, "calibration", "egovehicle_SE3_sensor.feather")).set_index("sensor_name")
    poses = _read_feather(os.path.join(log_dir, "city_SE3_egovehicle.feather")).sort_values("timestamp_ns")
    pose_t = poses["timestamp_ns"].to_numpy(np.int64)

    K_src, c2e = {}, {}
    for cam in cams:
        r = intr.loc[cam]
        K_src[cam] = [[float(r.fx_px), 0, float(r.cx_px)], [0, float(r.fy_px), float(r.cy_px)], [0, 0, 1]]
        e = extr.loc[cam]
        c2e[cam] = make_T(quat_wxyz_to_R([e.qw, e.qx, e.qy, e.qz]), [e.tx_m, e.ty_m, e.tz_m]).tolist()

    ref_t = cam_t[cams[0]]
    for c, idx in enumerate(pick_clip_indices(ref_t, cfg.fps, cfg.frames, cfg.stride)):
        t_ref = ref_t[idx]
        frames, K = {}, {}
        ok = True
        for cam in cams:
            j = nearest(t_ref, cam_t[cam])
            if np.max(np.abs(cam_t[cam][j] - t_ref)) > 0.5e9 / cfg.fps:
                ok = False
                break
            imgs, src_hw = [], None
            for jj in j:
                with open(files[cam][int(jj)], "rb") as f:
                    data, src_hw = prepare_image(f.read(), cfg.size, cfg.quality)
                imgs.append(data)
            frames[cam] = imgs
            K[cam] = scale_K(K_src[cam], src_hw, cfg.size)
        if not ok:
            continue
        pj = nearest(t_ref, pose_t)
        world = []
        for k in pj:
            p = poses.iloc[int(k)]
            world.append(make_T(quat_wxyz_to_R([p.qw, p.qx, p.qy, p.qz]), [p.tx_m, p.ty_m, p.tz_m]))
        yield Clip(
            dataset="av2",
            scene=log_id,
            t_ns=[int(t) for t in t_ref],
            cameras=list(cams),
            frames=frames,
            size=cfg.size,
            fps=cfg.fps,
            K=K,
            cam_to_ego={c_: c2e[c_] for c_ in cams},
            ego_poses=relative_poses(world),
            ego_frame="flu",
            split=split,
            start_index=c,
        )
