"""Waymo Open Dataset v2(Perception) 변환기.

v2 는 구성 요소별 parquet 파일입니다. 이 변환기는 camera_image/<segment>.parquet 와
camera_calibration/<segment>.parquet 두 가지만 읽습니다. pyarrow 가 필요합니다.

열 이름은 v2 형식 문서의 이름을 따랐고 확인 필요입니다. 맞지 않으면 실행할 때 실제 열 목록을 보여 주고 멈춥니다.
- camera_image: key.segment_context_name, key.frame_timestamp_micros, key.camera_name,
  [CameraImageComponent].image, [CameraImageComponent].pose.transform(차량 -> 세계, 16개 값, 행 우선)
- camera_calibration: key.camera_name, [CameraCalibrationComponent].intrinsic.f_u, .f_v, .c_u, .c_v,
  [CameraCalibrationComponent].extrinsic.transform(카메라 -> 차량, 16개 값), .width, .height

Waymo 카메라 좌표는 x 앞, y 왼쪽, z 위이므로 OpenCV 규칙으로 바꿔 cam_to_ego 를 만듭니다. 차량 좌표는 FLU 입니다.
"""
from __future__ import annotations

import os
from typing import Iterator

import numpy as np

from ..clipfmt import R_FLU_FROM_CV, Clip, make_T, nearest, pick_clip_indices, prepare_image, relative_poses, scale_K, split_of
from . import Cfg

CAM_NAMES = {1: "front", 2: "front_left", 3: "front_right", 4: "side_left", 5: "side_right"}

IMG = "[CameraImageComponent]"
CAL = "[CameraCalibrationComponent]"


def list_units(root: str, opts: dict) -> list[str]:
    d = os.path.join(root, "camera_image")
    if not os.path.isdir(d):
        raise FileNotFoundError(f"{d} 가 없습니다. --root 는 camera_image, camera_calibration 폴더가 있는 곳이어야 합니다")
    return sorted(os.path.join(d, n) for n in os.listdir(d) if n.endswith(".parquet"))


def _col(table, name: str):
    if name not in table.column_names:
        raise KeyError(f"열 {name!r} 이 없습니다. 실제 열: {table.column_names}")
    return table.column(name).to_pylist()


def clips(img_path: str, cfg: Cfg) -> Iterator[Clip]:
    import pyarrow.parquet as pq

    seg = os.path.splitext(os.path.basename(img_path))[0]
    root = os.path.dirname(os.path.dirname(img_path))
    parent = os.path.basename(os.path.normpath(root)).lower()
    split = {"training": "train", "train": "train", "validation": "val", "val": "val"}.get(parent) or split_of(seg, cfg.val_pct)

    cal = pq.read_table(os.path.join(root, "camera_calibration", seg + ".parquet"))
    cal_cam = _col(cal, "key.camera_name")
    fu, fv = _col(cal, f"{CAL}.intrinsic.f_u"), _col(cal, f"{CAL}.intrinsic.f_v")
    cu, cv = _col(cal, f"{CAL}.intrinsic.c_u"), _col(cal, f"{CAL}.intrinsic.c_v")
    ext = _col(cal, f"{CAL}.extrinsic.transform")
    K_src, c2e = {}, {}
    for i, cid in enumerate(cal_cam):
        name = CAM_NAMES.get(int(cid))
        if name is None:
            continue
        K_src[name] = [[fu[i], 0, cu[i]], [0, fv[i], cv[i]], [0, 0, 1]]
        T = np.asarray(ext[i], dtype=np.float64).reshape(4, 4)  # waymo 카메라 -> 차량
        c2e[name] = (T @ make_T(R_FLU_FROM_CV, [0, 0, 0])).tolist()  # OpenCV 카메라 -> 차량

    tab = pq.read_table(img_path)
    ts = np.asarray(_col(tab, "key.frame_timestamp_micros"), dtype=np.int64) * 1000
    cam = np.asarray(_col(tab, "key.camera_name"), dtype=np.int64)
    imgs = tab.column(f"{IMG}.image")
    pose = _col(tab, f"{IMG}.pose.transform")

    cams = cfg.cameras or [CAM_NAMES[k] for k in sorted(CAM_NAMES)]
    rows = {}
    for name in cams:
        cid = [k for k, v in CAM_NAMES.items() if v == name][0]
        r = np.where(cam == cid)[0]
        r = r[np.argsort(ts[r])]
        rows[name] = r
    ref = rows[cams[0]]
    ref_t = ts[ref]
    for c, idx in enumerate(pick_clip_indices(ref_t, cfg.fps, cfg.frames, cfg.stride)):
        t_ref = ref_t[idx]
        frames, K = {}, {}
        ok = True
        for name in cams:
            r = rows[name]
            j = nearest(t_ref, ts[r])
            if np.max(np.abs(ts[r][j] - t_ref)) > 0.5e9 / cfg.fps:
                ok = False
                break
            out, src_hw = [], None
            for jj in j:
                data, src_hw = prepare_image(imgs[int(r[int(jj)])].as_py(), cfg.size, cfg.quality)
                out.append(data)
            frames[name] = out
            K[name] = scale_K(K_src[name], src_hw, cfg.size)
        if not ok:
            continue
        world = [np.asarray(pose[int(ref[int(jj)])], dtype=np.float64).reshape(4, 4) for jj in idx]
        yield Clip(
            dataset="waymo",
            scene=seg,
            t_ns=[int(t) for t in t_ref],
            cameras=list(cams),
            frames=frames,
            size=cfg.size,
            fps=cfg.fps,
            K=K,
            cam_to_ego={n: c2e[n] for n in cams},
            ego_poses=relative_poses(world),
            ego_frame="flu",
            split=split,
            start_index=c,
        )
