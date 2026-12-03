#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

# 저장소 루트를 import 경로에 넣는다(realityview 를 쓰려고)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

# 파이 NPU(Hailo-8 HEF, DX-M1 .dxnn)로 이미지 폴더를 돌려 프레임 이름별 YOLO 예측 txt 를 남긴다.
# INT8 하락폭 측정용이다. 서버에서 FP32(best.pt)로 같은 시험 세트를 돌린 결과와
# training/evaluate.py 가 같은 지표(mAP50, mAP50-95, 재현율)로 비교한다.
#
# 예) 파이 저장소 폴더에서 (.venv 켠 상태. NPU 를 잡으므로 timeout 과 --max-frames 를 꼭 붙인다)
#   timeout 20 python3 scripts/dump_npu_preds.py --backend hailo --model models/yolov8s_h8.hef \
#       --images out/training/test_set/images --out out/measure/preds/r000_hailo --max-frames 200 --max-seconds 15
#   timeout 20 python3 scripts/dump_npu_preds.py --backend dxm1 --model models/dxnn/yolov8-s_640x640_ppu.dxnn \
#       --images out/training/test_set/images --out out/measure/preds/r000_dxm1 --max-frames 200 --max-seconds 15
#
# 결과: --out 폴더에 <프레임 이름>.txt (한 줄에 '클래스 cx cy w h 점수', 0~1 정규화, 클래스는 COCO 번호)
#       물체가 없는 프레임도 빈 txt 를 남긴다(파일이 없으면 평가에서 "빠진 프레임"으로 센다).
#       같은 폴더의 meta.json 에 백엔드, 모델, 문턱값, 처리한 장수, 프레임당 시간을 적는다.
#
# 문턱값 기본은 서버 FP32 평가(training/evaluate.py, conf 0.001, NMS IoU 0.7, 최대 300개)와 맞춘다.
#   - DX-M1: CPU NMS 라 그대로 맞출 수 있다(PPU 모델은 장치 문턱이 0.001 이라 같은 값).
#   - Hailo: yolov8s_h8.hef 는 NMS 가 HEF 안에 들어 있어(점수 0.2, IoU 0.7) 0.2 아래 상자는 나오지 않는다.
#     실행 중에 이 문턱을 낮출 수 있는지는 확인 필요다. 그래서 비교할 때 evaluate.py --score-floor 로
#     모든 모델에 같은 하한을 주고, 재현율(점수 0.4)을 주로 본다.

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


# ---------------------------------------------------------------------------
# 이미지 목록
# ---------------------------------------------------------------------------
def list_images(specs: list[str]) -> list[str]:
    """폴더, 파일, 글롭 패턴을 받아 이미지 경로 목록(이름순)으로. 같은 프레임 이름이 둘이면 오류."""
    paths: list[str] = []
    for s in specs:
        if os.path.isdir(s):
            paths += [os.path.join(s, f) for f in sorted(os.listdir(s)) if f.lower().endswith(IMAGE_EXTS)]
        elif any(ch in s for ch in "*?["):
            paths += sorted(p for p in glob.glob(s) if p.lower().endswith(IMAGE_EXTS))
        elif os.path.isfile(s):
            paths.append(s)
        else:
            raise FileNotFoundError(f"이미지 폴더나 파일이 없습니다: {s}")
    seen: dict[str, str] = {}
    for p in paths:
        fid = frame_id(p)
        if fid in seen:
            # 예측 txt 이름이 프레임 이름이라 겹치면 하나가 덮어써진다
            raise ValueError(f"프레임 이름이 겹칩니다: {seen[fid]} 와 {p}")
        seen[fid] = p
    return paths


def frame_id(path: str) -> str:
    """파일 이름에서 확장자를 뺀 것. 시험 세트 이미지 이름(프레임 이름)과 같다."""
    return os.path.splitext(os.path.basename(path))[0]


# ---------------------------------------------------------------------------
# 예측 txt 쓰기 (training.common.write_yolo 와 같은 형식)
# ---------------------------------------------------------------------------
def detections_to_lines(dets, w: int, h: int) -> list[str]:
    """Detection 목록을 YOLO 줄로. 백엔드에 labels={번호: '번호'}를 주므로 label 이 곧 COCO 번호 문자열이다.

    좌표는 원본 영상 픽셀(백엔드가 레터박스를 되돌린 값)이라 영상 밖으로 나간 부분을 자르고 0~1로 나눈다.
    """
    lines = []
    for d in dets:
        x1, y1, x2, y2 = d.box
        x1, x2 = max(0.0, min(x1, w)), max(0.0, min(x2, w))
        y1, y2 = max(0.0, min(y1, h)), max(0.0, min(y2, h))
        if x2 <= x1 or y2 <= y1:
            continue  # 영상 밖에만 있던 상자
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        lines.append(f"{int(d.label)} {cx:.6f} {cy:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f} {d.score:.5f}")
    return lines


def dump_predictions(backend, images: list[str], out_dir: str, max_frames: int = 0, max_seconds: float = 0.0) -> dict:
    """이미지를 한 장씩 백엔드에 넣어 txt 를 남긴다. 백엔드는 infer([영상]) -> [FrameResult] 만 있으면 된다.

    영상 크기가 서로 다를 수 있어(카메라마다 다름) 한 장씩 넣는다. 처리 시간 제한(max_seconds)이 지나면
    남은 이미지는 건너뛰고 meta 의 done 에 실제 처리한 수를 적는다.
    """
    os.makedirs(out_dir, exist_ok=True)
    todo = images[:max_frames] if max_frames > 0 else list(images)
    t_start = time.perf_counter()
    times, n_boxes, done = [], 0, 0
    for p in todo:
        if max_seconds > 0 and time.perf_counter() - t_start > max_seconds:
            break
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"이미지를 읽지 못했습니다: {p}")
        h, w = img.shape[:2]
        t0 = time.perf_counter()
        res = backend.infer([img])[0]
        times.append((time.perf_counter() - t0) * 1000.0)
        lines = detections_to_lines(res.detections, w, h)
        n_boxes += len(lines)
        with open(os.path.join(out_dir, frame_id(p) + ".txt"), "w", encoding="utf-8") as f:
            f.write("".join(line + "\n" for line in lines))  # 상자가 없으면 빈 파일
        done += 1
    return {
        "images": len(images),
        "planned": len(todo),
        "done": done,
        "boxes": n_boxes,
        "infer_ms_mean": round(float(np.mean(times)), 2) if times else None,
        "infer_ms_first": round(times[0], 2) if times else None,  # 첫 장은 장치 준비가 섞여 느릴 수 있다
        "elapsed_s": round(time.perf_counter() - t_start, 2),
    }


# ---------------------------------------------------------------------------
# 백엔드 만들기
# ---------------------------------------------------------------------------
def id_labels() -> dict:
    """COCO 80 클래스 전부를 남기되 이름 대신 번호 문자열을 label 로 쓰게 한다(txt 에 번호를 바로 적으려고).

    평가(training/evaluate.py)가 남길 클래스를 고르므로 여기서는 거르지 않는다.
    """
    return {i: str(i) for i in range(80)}


def make_backend(kind: str, model: str, score_thr: float, iou_thr: float, max_det: int):
    from realityview.detectors import DXM1Backend, HailoBackend

    if kind == "hailo":
        # NMS 가 HEF 안에 있어 iou_thr, max_det 은 HEF 설정을 따른다(바꿀 수 없음)
        return HailoBackend(model, None, score_thr=score_thr, labels=id_labels())
    if kind == "dxm1":
        # PPU 모델과 원시 출력 모델 모두 같은 클래스. engine.is_ppu() 로 해석 경로를 고른다
        return DXM1Backend(model, None, score_thr=score_thr, iou_thr=iou_thr, labels=id_labels(), max_det=max_det)
    raise ValueError(f"--backend 는 hailo 나 dxm1: {kind}")


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="파이 NPU 로 이미지 폴더의 YOLO 예측 txt 를 남김(INT8 하락폭 측정용)")
    ap.add_argument("--backend", required=True, choices=("hailo", "dxm1"))
    ap.add_argument("--model", required=True, help="HEF(hailo) 또는 .dxnn(dxm1) 경로")
    ap.add_argument("--images", required=True, nargs="+", help="이미지 폴더, 파일, 글롭(여러 개 가능)")
    ap.add_argument("--out", required=True, help="예측 txt 폴더. 예: out/measure/preds/r000_hailo")
    ap.add_argument("--score-thr", type=float, default=0.001, help="남길 최저 점수. 기본 0.001(서버 FP32 평가와 같음)")
    ap.add_argument("--iou-thr", type=float, default=0.7, help="DX-M1 CPU NMS IoU. 기본 0.7(Ultralytics 평가와 같음)")
    ap.add_argument("--max-det", type=int, default=300, help="DX-M1 영상당 최대 상자 수. 기본 300")
    ap.add_argument("--max-frames", type=int, default=0, help="처리할 최대 장수. 0이면 전부")
    ap.add_argument("--max-seconds", type=float, default=0.0, help="이 시간(초)이 지나면 남은 장을 건너뜀. 0이면 제한 없음")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    images = list_images(args.images)
    if not images:
        print("이미지가 없습니다", file=sys.stderr)
        return 2
    t0 = time.perf_counter()
    be = make_backend(args.backend, args.model, args.score_thr, args.iou_thr, args.max_det)
    load_s = time.perf_counter() - t0
    try:
        info = dump_predictions(be, images, args.out, args.max_frames, args.max_seconds)
        is_ppu = getattr(getattr(be, "det", None), "is_ppu", None)
    finally:
        be.close()
    meta = {
        "backend": args.backend, "model": args.model, "is_ppu": is_ppu,
        "score_thr": args.score_thr, "iou_thr": args.iou_thr if args.backend == "dxm1" else "HEF 내장",
        "max_det": args.max_det if args.backend == "dxm1" else "HEF 내장",
        "load_s": round(load_s, 2), **info,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False))
    print(f"결과: {args.out}/<프레임 이름>.txt, meta.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
