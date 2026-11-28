"""comma2k19 변환기.

폴더 구조(저장소 README 기준): Chunk_N/<route>/<segment>/video.hevc 와 global_pose/frame_times,
frame_positions, frame_orientations. 세 파일은 확장자 없는 numpy 파일이다.

- frame_positions 는 ECEF 위치(m), frame_orientations 는 ECEF 기준 기기 자세 쿼터니언(w, x, y, z)로 읽는다.
  쿼터니언 방향(ecef_from_device 인지)은 확인 필요이며, 상대 자세만 쓰므로 방향이 반대여도 회전 방향만 뒤집힌다.
- 기기 좌표는 x 앞, y 오른쪽, z 아래(FRD)이다.
- 카메라 내부값은 openpilot 의 EON 카메라 값(초점 910px, 1164x874)을 기본으로 쓴다(확인 필요). opts 로 바꿀 수 있다.

opts: focal(기본 910), src_w(1164), src_h(874), video_name("video.hevc")
"""
from __future__ import annotations

import os
from typing import Iterator

import cv2
import numpy as np

from ..clipfmt import (
    R_FRD_FROM_CV,
    Clip,
    encode_jpeg,
    make_T,
    pick_clip_indices,
    quat_wxyz_to_R,
    relative_poses,
    resize_cover,
    scale_K,
    split_of,
)
from . import Cfg


def list_units(root: str, opts: dict) -> list[str]:
    name = opts.get("video_name", "video.hevc")
    out = []
    for dirpath, _, names in os.walk(root):
        if name in names and os.path.isdir(os.path.join(dirpath, "global_pose")):
            out.append(dirpath)
    return sorted(out)


def _load(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        return np.load(f, allow_pickle=False)


def clips(seg_dir: str, cfg: Cfg) -> Iterator[Clip]:
    opts = cfg.opts
    gp = os.path.join(seg_dir, "global_pose")
    times = _load(os.path.join(gp, "frame_times"))  # 초
    pos = _load(os.path.join(gp, "frame_positions"))
    ori = _load(os.path.join(gp, "frame_orientations"))
    n = min(len(times), len(pos), len(ori))
    t_ns = (np.asarray(times[:n], dtype=np.float64) * 1e9).astype(np.int64)

    # 장면 이름: route|segment 를 안전한 이름으로
    parts = os.path.normpath(seg_dir).split(os.sep)
    scene = "_".join(parts[-2:])
    split = split_of(parts[-2], cfg.val_pct)  # 같은 route 의 segment 는 같은 쪽으로

    src_hw = (int(opts.get("src_h", 874)), int(opts.get("src_w", 1164)))
    f = float(opts.get("focal", 910.0))
    K_src = [[f, 0, src_hw[1] / 2], [0, f, src_hw[0] / 2], [0, 0, 1]]
    K = scale_K(K_src, src_hw, cfg.size)
    cam_to_ego = make_T(R_FRD_FROM_CV, [0, 0, 0]).tolist()

    sel = pick_clip_indices(t_ns, cfg.fps, cfg.frames, cfg.stride)
    if not sel:
        return
    want: dict[int, list[int]] = {}
    for c, idx in enumerate(sel):
        for i in idx:
            want.setdefault(int(i), []).append(c)
    last = max(want)

    cap = cv2.VideoCapture(os.path.join(seg_dir, opts.get("video_name", "video.hevc")))
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없습니다: {seg_dir}")
    got: dict[int, bytes] = {}
    i = 0
    try:
        while i <= last:
            if not cap.grab():
                break
            if i in want:
                ok, img = cap.retrieve()
                if ok and img is not None:
                    got[i] = encode_jpeg(resize_cover(img, cfg.size), cfg.quality)
            i += 1
    finally:
        cap.release()

    for c, idx in enumerate(sel):
        if not all(int(j) in got for j in idx):
            continue
        world = [make_T(quat_wxyz_to_R(ori[j]), pos[j]) for j in idx]
        yield Clip(
            dataset="comma2k19",
            scene=scene,
            t_ns=[int(t_ns[j]) for j in idx],
            cameras=["front"],
            frames={"front": [got[int(j)] for j in idx]},
            size=cfg.size,
            fps=cfg.fps,
            K={"front": K},
            cam_to_ego={"front": cam_to_ego},
            ego_poses=relative_poses(world),
            ego_frame="frd",
            split=split,
            start_index=c,
        )
