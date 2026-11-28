"""샤드가 제대로 만들어졌는지 확인하고 미리보기 그림을 만든다.

    python3 -m genrv.check_shards "out/genrv/shards/nuscenes/train-*.tar" --preview out/genrv/preview_nuscenes.jpg

샤드마다 클립 수, 카메라 구성, 빠진 프레임, 자세 행렬 모양을 확인하고, 앞쪽 클립 몇 개를 카메라 x 시간 격자로 붙여
미리보기 JPEG 하나로 저장한다. 미리보기로 좌우가 바뀌거나 잘린 카메라가 없는지 사람이 한 번 봅니다.
"""
from __future__ import annotations

import argparse
import glob
import sys

import numpy as np

from .clipfmt import decode_jpeg, read_shard


def check_sample(meta: dict, imgs: dict) -> list[str]:
    errs = []
    T = len(meta["t_ns"])
    for cam in meta["cameras"]:
        for t in range(T):
            if (cam, t) not in imgs:
                errs.append(f"{meta['key']}: {cam} {t}번째 프레임 없음")
    if meta.get("ego_poses") is not None:
        P = np.asarray(meta["ego_poses"])
        if P.shape != (T, 4, 4):
            errs.append(f"{meta['key']}: ego_poses 모양 {P.shape}")
        elif not np.allclose(P[0], np.eye(4), atol=1e-6):
            errs.append(f"{meta['key']}: 첫 자세가 단위행렬이 아님")
    for name in ("K", "cam_to_ego"):
        v = meta.get(name)
        if v is not None and set(v) != set(meta["cameras"]):
            errs.append(f"{meta['key']}: {name} 의 카메라 목록이 다름")
    if np.any(np.diff(meta["t_ns"]) <= 0):
        errs.append(f"{meta['key']}: 시각이 늘지 않음")
    return errs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pattern", help="샤드 glob 패턴(따옴표로 감싸기)")
    ap.add_argument("--preview", default=None, help="미리보기 JPEG 경로")
    ap.add_argument("--preview-clips", type=int, default=3)
    ap.add_argument("--max-shards", type=int, default=None)
    a = ap.parse_args(argv)

    paths = sorted(glob.glob(a.pattern))[: a.max_shards]
    if not paths:
        print(f"{a.pattern} 에 맞는 샤드가 없습니다", file=sys.stderr)
        return 1
    n, errs, rows = 0, [], []
    seen = set()
    for p in paths:
        for meta, imgs in read_shard(p):
            n += 1
            if meta["key"] in seen:
                errs.append(f"키 중복: {meta['key']}")
            seen.add(meta["key"])
            errs += check_sample(meta, imgs)
            if a.preview and len(rows) < a.preview_clips * len(meta["cameras"]):
                T = len(meta["t_ns"])
                for cam in meta["cameras"]:
                    rows.append(np.concatenate([decode_jpeg(imgs[(cam, t)]) for t in range(0, T, max(1, T // 4))], axis=1))
    print(f"샤드 {len(paths)}개, 클립 {n}개, 문제 {len(errs)}건")
    for e in errs[:20]:
        print("  " + e)
    if a.preview and rows:
        import cv2

        w = max(r.shape[1] for r in rows)
        rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows]
        sheet = np.concatenate(rows, axis=0)
        scale = min(1.0, 4096 / sheet.shape[0])
        if scale < 1:
            sheet = cv2.resize(sheet, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.imwrite(a.preview, sheet)
        print(f"미리보기: {a.preview}")
    return 0 if not errs else 2


if __name__ == "__main__":
    sys.exit(main())
