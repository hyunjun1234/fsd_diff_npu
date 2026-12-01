"""일반 영상 파일(OpenDV-YouTube 원본 영상, 블랙박스 영상 등) 변환기.

OpenDV 공식 절차는 영상을 프레임 이미지로 모두 풀어 약 25TB를 쓰지만, 여기서는 내려받은 영상 파일을 바로 읽어
목표 fps 로 솎아 샤드에 넣는다. 카메라 보정과 차량 자세는 없으므로 K, cam_to_ego, ego_poses 는 None 이다.

opts
    meta_json   OpenDV 의 meta/OpenDV-YouTube.json(meta_preprocess.py 출력). 있으면 영상별 앞뒤 버릴 구간과
                train/val 구분을 거기서 읽는다. 키 이름(videoid, start_discard, end_discard, split)은 확인 필요라서,
                없으면 아래 기본값을 쓴다.
    discard_start, discard_end   앞뒤로 버릴 초(기본 0)
    dataset     샤드에 적을 데이터셋 이름(기본 "opendv")
"""
from __future__ import annotations

import json
import os
from typing import Iterator

import cv2

from ..clipfmt import Clip, encode_jpeg, resize_cover, split_of
from . import Cfg

VIDEO_EXTS = (".mp4", ".webm", ".mkv", ".mov", ".avi", ".hevc", ".h264")


def _load_meta(path: str | None) -> dict:
    if not path:
        return {}
    with open(path) as f:
        data = json.load(f)
    items = data if isinstance(data, list) else data.get("videos", [])
    out = {}
    for it in items:
        vid = it.get("videoid") or it.get("video_id") or it.get("id")
        if vid:
            out[str(vid)] = it
    return out


def list_units(root: str, opts: dict) -> list[str]:
    files = []
    for dirpath, _, names in os.walk(root):
        for n in names:
            if n.lower().endswith(VIDEO_EXTS):
                files.append(os.path.join(dirpath, n))
    return sorted(files)


def clips(path: str, cfg: Cfg) -> Iterator[Clip]:
    opts = cfg.opts
    dataset = opts.get("dataset", "opendv")
    vid = os.path.splitext(os.path.basename(path))[0]
    meta = _load_meta(opts.get("meta_json")).get(vid, {})
    d0 = float(meta.get("start_discard", opts.get("discard_start", 0)) or 0)
    d1 = float(meta.get("end_discard", opts.get("discard_end", 0)) or 0)
    split = meta.get("split")
    split = {"train": "train", "val": "val", "validation": "val"}.get(str(split).lower(), None) or split_of(vid, cfg.val_pct)

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없습니다: {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if src_fps <= 1:
        src_fps = float(opts.get("assume_fps", 30.0))  # .hevc 같은 날 스트림은 fps 를 모를 때가 있다
    dur = n_total / src_fps if n_total > 0 else None
    t_end = (dur - d1) if dur else None

    period = 1.0 / cfg.fps
    next_t = d0
    buf: list[bytes] = []
    buf_t: list[int] = []
    k = 0
    i = 0
    stride = cfg.stride or cfg.frames
    try:
        while True:
            ok = cap.grab()
            if not ok:
                break
            t = i / src_fps
            i += 1
            if t + 0.5 / src_fps < next_t:
                continue
            if t_end is not None and t > t_end:
                break
            ok, img = cap.retrieve()
            if not ok or img is None:
                break
            next_t += period
            buf.append(encode_jpeg(resize_cover(img, cfg.size), cfg.quality))
            buf_t.append(int(round(t * 1e9)))
            if len(buf) == cfg.frames:
                yield Clip(
                    dataset=dataset,
                    scene=vid,
                    t_ns=list(buf_t),
                    cameras=["front"],
                    frames={"front": list(buf)},
                    size=cfg.size,
                    fps=cfg.fps,
                    extra={"src_fps": src_fps, "file": os.path.basename(path)},
                    split=split,
                    start_index=k,
                )
                k += 1
                drop = min(stride, cfg.frames)
                buf, buf_t = buf[drop:], buf_t[drop:]
                if stride > cfg.frames:  # 클립 사이를 건너뛴다
                    next_t += (stride - cfg.frames) * period
    finally:
        cap.release()


def probe(path: str) -> dict:
    cap = cv2.VideoCapture(path)
    out = {"fps": cap.get(cv2.CAP_PROP_FPS), "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)}
    cap.release()
    return out

