"""자체 주행 녹화(scripts/record_drive.py 출력) 변환기.

out/drives/<회차>/seg_XXXX/<카메라>.mjpeg 와 .csv 를 읽어 카메라 사이 시각을 맞춘 뒤(realityview.mjpeg.synced_refs)
목표 fps 로 솎습니다. 카메라 보정값은 아직 넣지 않습니다(K, cam_to_ego 는 None). 보정이 끝나면 opts["calib_yaml"]
로 넣는 기능을 더할 예정입니다.

opts: cams(쉼표로 구분한 카메라 이름. 없으면 첫 세그먼트의 .mjpeg 이름 전부)
"""
from __future__ import annotations

import os
from typing import Iterator

import numpy as np

from ..clipfmt import Clip, pick_clip_indices, prepare_image, sanitize, split_of
from . import Cfg


def list_units(root: str, opts: dict) -> list[str]:
    """root 가 회차 폴더 하나이거나, 회차 폴더들을 담은 폴더(out/drives)일 수 있다."""
    def is_drive(d):
        return any(n.startswith("seg_") for n in os.listdir(d))

    if is_drive(root):
        return [root]
    return sorted(os.path.join(root, d) for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)) and is_drive(os.path.join(root, d)))


def _cams(drive: str, cfg: Cfg) -> list[str]:
    if cfg.cameras:
        return list(cfg.cameras)
    if cfg.opts.get("cams"):
        return [c.strip() for c in str(cfg.opts["cams"]).split(",") if c.strip()]
    seg = sorted(d for d in os.listdir(drive) if d.startswith("seg_"))[0]
    return sorted(os.path.splitext(n)[0] for n in os.listdir(os.path.join(drive, seg)) if n.endswith(".mjpeg"))


def _read(ref) -> bytes:
    with open(ref.path, "rb") as f:
        f.seek(ref.offset)
        return f.read(ref.size)


def clips(drive: str, cfg: Cfg) -> Iterator[Clip]:
    from realityview.mjpeg import synced_refs

    cams = _cams(drive, cfg)
    refs, _ = synced_refs(drive, cams)
    t_ref = np.array([r.sensor_ns for r in refs[0]], dtype=np.int64)
    name = os.path.basename(os.path.normpath(drive))
    split = split_of(name, cfg.val_pct)
    tol = 0.5e9 / cfg.fps
    for c, idx in enumerate(pick_clip_indices(t_ref, cfg.fps, cfg.frames, cfg.stride)):
        frames = {}
        ok = True
        for k, cam in enumerate(cams):
            sel = [refs[k][int(j)] for j in idx]
            if max(abs(r.sensor_ns - int(t_ref[j])) for r, j in zip(sel, idx)) > tol:
                ok = False
                break
            frames[sanitize(cam)] = [prepare_image(_read(r), cfg.size, cfg.quality)[0] for r in sel]
        if not ok:
            continue
        yield Clip(
            dataset="own",
            scene=name,
            t_ns=[int(t_ref[j]) for j in idx],
            cameras=[sanitize(c) for c in cams],
            frames=frames,
            size=cfg.size,
            fps=cfg.fps,
            split=split,
            start_index=c,
        )
