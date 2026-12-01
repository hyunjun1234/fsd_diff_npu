#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.common import (  # noqa: E402
    REPO_ROOT,
    RoundPaths,
    load_config,
    read_csv,
    resolve_path,
    update_meta,
    write_json,
)

# 회차 best.pt 를 ONNX 로 내보내고 Hailo-8(HEF), DX-M1(dxnn)로 바꾸는 명령을 만든다.
# 기본은 --dry-run 이라 보정 이미지 폴더와 DX-COM 설정 json 만 만들고 명령은 화면과 파일에 적기만 한다.
# 실제 실행은 학습 서버(x86_64, Hailo DFC 와 DX-COM 이 설치된 곳)에서 --run 으로 한다.
#
# 예) python3 -m training.export_npu --config training/configs/round.yaml          # 명령만 출력
#     python3 -m training.export_npu --config training/configs/round.yaml --run    # 서버에서 실행
#
# 결과: out/training/datasets/<회차>/calib/*.jpg (보정 이미지, 학습 프레임에서 장면별로 고름)
#       out/training/datasets/<회차>/export/dxcom_<모델>_<회차>.json, commands.sh
#       models/yolov8s_<회차>.onnx, .hef, .dxnn, .sha256 (--run 일 때)
#
# 이름 규칙: models/<model_stem>_<회차>.<확장자> (예: yolov8s_r001.hef). 파이는 설정에서 회차를 골라 쓴다.


# ---------------------------------------------------------------------------
# 보정 이미지: 이번 회차 학습 프레임에서 장면별로 고르게 (시험 세트는 이미 빠진 목록)
# ---------------------------------------------------------------------------
def prepare_calib(cfg: dict, n: int) -> tuple[str, int]:
    from training.select_frames import balanced_pick, load_lock
    from training.train_det import filter_test_leak, known_frame_times

    paths = RoundPaths(cfg)
    own_txt = os.path.join(paths.rd, "own_train.txt")
    if not os.path.exists(own_txt):
        raise FileNotFoundError(f"{own_txt} 가 없습니다. train_det 를 먼저 돌리세요.")
    own = [x.strip() for x in open(own_txt, encoding="utf-8") if x.strip()]
    own, _ = filter_test_leak(own, load_lock(paths), known_frame_times(cfg))
    own_ids = {os.path.splitext(os.path.basename(p))[0] for p in own}
    rows = [r for r in read_csv(paths.frames_csv) if r["frame_id"] in own_ids]
    picked = balanced_pick(rows, n, key="scene")
    out = os.path.join(paths.rd, "calib")
    if os.path.isdir(out):
        shutil.rmtree(out)  # out/training 아래 회차 폴더 안의 보정 사본만 지운다
    os.makedirs(out)
    for r in picked:
        shutil.copyfile(os.path.join(paths.images, r["frame_id"] + ".jpg"), os.path.join(out, r["frame_id"] + ".jpg"))
    return out, len(picked)


# ---------------------------------------------------------------------------
# DX-COM 설정 json
# ---------------------------------------------------------------------------
def dxcom_config(cfg: dict, calib_dir: str) -> dict:
    """DX-COM 입력 설정. DEEPX 예제(dx-all-suite 문서의 YOLO 예제)를 따랐으며 키 이름은 설치한 DX-COM 판에서 확인 필요.

    전처리는 Ultralytics 와 같게 맞춘다: 640 레터박스(회색 114), BGR 을 RGB 로, 0~1 로 나누기, HWC 를 CHW 로.
    PPU(장치 후처리)는 기본으로 넣지 않는다. 그러면 출력이 (1, 84, 8400) 하나가 되고, 파이의
    DXM1 검출기는 engine.is_ppu() 가 거짓일 때 이 원시 출력을 decode_yolo_raw 로 푼다(파이에서 확인 필요).
    """
    e = cfg["export"]
    sz = int(e["imgsz"])
    conf = {
        "inputs": {"images": [1, 3, sz, sz]},
        "calibration_num": int(e["dx_calib_n"]),
        "calibration_method": "ema",
        "default_loader": {
            "dataset_path": calib_dir,
            "file_extensions": ["jpeg", "jpg", "png", "JPEG"],
            "preprocessings": [
                {"resize": {"mode": "pad", "size": sz, "pad_location": "edge", "pad_value": [114, 114, 114]}},
                {"convertColor": {"form": "BGR2RGB"}},
                {"div": {"x": 255}},
                {"transpose": {"axis": [2, 0, 1]}},
                {"expandDim": {"axis": 0}},
            ],
        },
    }
    if e.get("dx_ppu"):
        # PPU 항목 형식은 DEEPX 예제에서 복사해 export.dx_ppu_json 파일로 준다(확인 필요)
        import json

        p = resolve_path(e.get("dx_ppu_json"))
        if not p or not os.path.exists(p):
            raise FileNotFoundError("dx_ppu: true 이면 export.dx_ppu_json 에 PPU 항목 json 파일을 주세요.")
        with open(p, encoding="utf-8") as f:
            conf["ppu"] = json.load(f)
    return conf


# ---------------------------------------------------------------------------
# 명령 만들기
# ---------------------------------------------------------------------------
def rel(p: str) -> str:
    """저장소 안 경로는 상대 경로로 적어 명령을 짧게."""
    r = os.path.relpath(p, REPO_ROOT)
    return r if not r.startswith("..") else p


def build_commands(cfg: dict, calib_dir: str, dx_json: str) -> list:
    """(설명, 명령) 목록. 명령은 저장소 맨 위 폴더에서 실행한다고 본다."""
    paths = RoundPaths(cfg)
    e = cfg["export"]
    rnd = cfg["round"]
    best = rel(paths.best_pt())
    onnx = rel(paths.npu_file("onnx"))
    hef = rel(paths.npu_file("hef"))
    dxnn = rel(paths.npu_file("dxnn"))
    best_onnx = os.path.splitext(best)[0] + ".onnx"
    dx_out = rel(os.path.join(paths.models, f"dx_{rnd}"))
    q = shlex.quote
    cmds = [
        ("ONNX 내보내기(Ultralytics, opset 11 은 Hailo 재학습 안내를 따름, 확인 필요)",
         f"yolo export model={q(best)} format=onnx imgsz={int(e['imgsz'])} opset={int(e['opset'])} simplify=True"
         f" && mv {q(best_onnx)} {q(onnx)}"),
        ("Hailo-8 HEF(Model Zoo v2.x 브랜치와 DFC 3.x 가상환경에서. 80 클래스 그대로라 zoo 의 yolov8s 설정 사용, 확인 필요)",
         f"hailomz compile {q(e['hailo_zoo_name'])} --ckpt {q(onnx)} --hw-arch {q(e['hailo_arch'])}"
         f" --calib-path {q(rel(calib_dir))} --classes 80 && mv {q(e['hailo_zoo_name'])}.hef {q(hef)}"),
        ("DX-M1 dxnn(DX-COM, x86_64. 옵션 이름 확인 필요)",
         f"mkdir -p {q(dx_out)} && dxcom -m {q(onnx)} -c {q(rel(dx_json))} -o {q(dx_out)}"
         f" && mv {q(dx_out)}/{q(os.path.splitext(os.path.basename(onnx))[0])}.dxnn {q(dxnn)}"),
        ("체크섬 기록",
         f"sha256sum {q(onnx)} {q(hef)} {q(dxnn)} > {q(os.path.splitext(onnx)[0])}.sha256"),
        ("파이로 보내기(대상 주소는 자리표시자. 파이의 models/ 에 회차 이름 그대로 쌓임)",
         f"rsync -av --progress {q(hef)} {q(dxnn)} {q(os.path.splitext(onnx)[0])}.sha256 {e['pi_target']}"),
    ]
    return cmds


# ---------------------------------------------------------------------------
# 파이에서 할 일: 체크섬 확인, 섀도 비교, 기본 회차 바꾸기, 되돌리기
# ---------------------------------------------------------------------------
# 이 명령들은 서버가 아니라 파이 저장소 폴더(.venv 켠 상태)에서 사람이 실행한다. 그래서 --run 으로 실행하지 않고
# commands.sh 와 화면에 주석으로만 적는다. 회차 번호는 realityview/model_rounds.py 의 이름 규칙
# (models/<det_name>_rNNN.<hef|dxnn>)으로 찾으므로 rsync 로 models/ 에 넣기만 하면 된다.
PI_CONFIG = "configs/two_cam_current.yaml"
PI_REPLAY = "out/rec/room_100"


def round_number(name: str) -> int:
    """'r001' -> 1"""
    return int(str(name).lstrip("r"))


def pi_steps(cfg: dict, config: str = PI_CONFIG, replay: str = PI_REPLAY) -> list:
    """(설명, 명령) 목록. 섀도 비교는 15초(Hailo 60초, DX-M1 30초 발열 규칙 안)."""
    e = cfg["export"]
    new, prev = round_number(cfg["round"]), round_number(cfg["prev_round"])
    sha = f"models/{e['model_stem']}_{cfg['round']}.sha256"
    tag = cfg["round"]
    q = shlex.quote
    shadow = (f"timeout -s INT -k 10 40 python3 scripts/run_demo.py --config {q(config)} --backend {{b}} --shadow"
              f" --det-round {prev} --shadow-round {new} --replay {q(replay)} --headless --duration 15"
              f" --shadow-csv out/measure/shadow_{tag}_{{b}}.csv --health-csv out/measure/shadow_{tag}_{{b}}_health.csv"
              f" --health-interval 10 --hailo-stop-temp 95")
    return [
        ("받은 파일 확인(onnx 는 보내지 않으므로 없는 파일은 건너뜀)", f"sha256sum -c --ignore-missing {q(sha)}"),
        ("섀도 비교 1: Hailo 는 직전 회차, DX-M1 은 새 회차(실행 전후 python3 scripts/dx_temp.py 로 온도 기록)",
         shadow.format(b="hailo")),
        ("섀도 비교 2: DX-M1 은 직전 회차, Hailo 는 새 회차", shadow.format(b="dxm1")),
        ("기본 회차를 새 회차로(설정 models.det_model_round, shadow_model_round 를 바꿈)",
         f"sed -i -e 's/^\\(  det_model_round:\\) *[0-9][0-9]*/\\1 {new}/'"
         f" -e 's/^\\(  shadow_model_round:\\) *[0-9][0-9]*/\\1 {prev}/' {q(config)}"),
        ("되돌리기(직전 회차로)",
         f"sed -i -e 's/^\\(  det_model_round:\\) *[0-9][0-9]*/\\1 {prev}/'"
         f" -e 's/^\\(  shadow_model_round:\\) *[0-9][0-9]*/\\1 {prev}/' {q(config)}"),
    ]


def write_pi_block(f, steps: list) -> None:
    """commands.sh 끝에 파이에서 할 일을 주석으로 붙인다(서버에서 bash 로 돌려도 실행되지 않게)."""
    f.write("\n# ---- 아래는 파이 저장소 폴더에서 .venv 를 켜고 사람이 실행합니다(서버에서 실행하지 않음) ----\n")
    for desc, c in steps:
        f.write(f"# {desc}\n#   {c}\n")


def has_placeholder(cmd: str) -> bool:
    return "<PI_" in cmd


def export_round(cfg: dict, run: bool = False, prepare_calib_files: bool = True) -> dict:
    paths = RoundPaths(cfg)
    e = cfg["export"]
    out = os.path.join(paths.rd, "export")
    os.makedirs(out, exist_ok=True)
    calib_dir, n_calib = os.path.join(paths.rd, "calib"), 0
    if prepare_calib_files:
        calib_dir, n_calib = prepare_calib(cfg, int(e["calib_n"]))
    dx_json = os.path.join(out, f"dxcom_{e['model_stem']}_{cfg['round']}.json")
    write_json(dx_json, dxcom_config(cfg, calib_dir))
    cmds = build_commands(cfg, calib_dir, dx_json)
    sh = os.path.join(out, "commands.sh")
    with open(sh, "w", encoding="utf-8") as f:
        f.write("#!/usr/bin/env bash\n# 저장소 맨 위 폴더에서 실행합니다. 단계마다 필요한 가상환경을 켜고 한 줄씩 실행해도 됩니다.\n")
        f.write("# Ultralytics 의 format=\"deepx\" 내보내기는 설치된 8.4.19 의 exporter 에 없어 쓰지 않았습니다(확인 필요).\n")
        f.write("set -euo pipefail\n")
        for desc, c in cmds:
            if has_placeholder(c):
                # <PI_HOST> 같은 자리표시자가 남은 줄은 셸이 < 를 입력 넘기기로 읽으므로 주석으로 둔다
                f.write(f"\n# {desc}\n# 설정 export.pi_target 의 주소를 바꾼 뒤 실행합니다.\n# {c}\n")
            else:
                f.write(f"\n# {desc}\n{c}\n")
        write_pi_block(f, pi_steps(cfg))
    os.chmod(sh, 0o755)
    ran = []
    if run:
        for desc, c in cmds:
            if has_placeholder(c):
                print(f"건너뜀(주소 자리표시자): {desc}")
                continue
            print(f"실행: {desc}\n  {c}")
            subprocess.run(c, shell=True, check=True, cwd=REPO_ROOT)
            ran.append(desc)
    info = {"calib_dir": calib_dir, "calib_images": n_calib, "dx_json": dx_json, "commands": sh,
            "dry_run": not run, "ran": ran,
            "files": {k: paths.npu_file(k) for k in ("onnx", "hef", "dxnn")}}
    update_meta(paths, "export", info)
    info["cmds"] = cmds
    info["pi_steps"] = pi_steps(cfg)
    return info


# ---------------------------------------------------------------------------
# 세그 모델(BiSeNetV2 도로 2 클래스) 변환: ONNX, Hailo DFC 직접(모델 스크립트 alls), DX-COM
# ---------------------------------------------------------------------------
# 파이는 세그 입력을 레터박스 없이 단순 리사이즈한 uint8 RGB 로 넣는다(HailoBackend, DXM1Backend._prepare_seg).
# mmsegmentation 은 정규화(평균, 표준편차)를 모델 밖 data_preprocessor 에서 하므로 ONNX 입력은 정규화된 float 다.
# 그래서 두 변환 모두 정규화를 모델 안에 넣는다(Hailo 는 alls 의 normalization, DX-COM 은 전처리 목록).
# 보정 이미지도 같은 방식(단순 리사이즈, RGB)으로 만든다. 검출의 레터박스 회색 114 를 쓰면 안 된다.
# 출력은 (1, 2, H, W) 로짓(0 도로, 1 그 밖)이고, 파이는 채널 축 argmax 뒤 road_classes=[0] 으로 도로를 고른다.
# DFC 와 DX-COM 의 옵션, 설정 키 이름은 설치한 판에서 확인 필요다.
SEG_MEAN = [123.675, 116.28, 103.53]  # mmseg Cityscapes 설정의 RGB 평균(0~255)
SEG_STD = [58.395, 57.12, 57.375]


def seg_files(cfg: dict) -> dict:
    """세그 변환 결과 이름: models/<seg_stem>_<회차>.onnx, .har, .hef, .dxnn, .sha256"""
    paths = RoundPaths(cfg)
    stem = f"{cfg['export']['seg_stem']}_{cfg['round']}"
    f = {k: os.path.join(paths.models, f"{stem}.{k}") for k in ("onnx", "hef", "dxnn", "sha256")}
    f["work"] = os.path.join(paths.models, cfg["round"], "seg_export")  # har 같은 중간 파일
    f["stem"] = stem
    return f


def prepare_seg_calib(cfg: dict) -> tuple[str, str, int]:
    """세그 학습 이미지(seg/img_dir/train)에서 보정 이미지를 고른다. (jpg 폴더, Hailo 용 npy, 장수)

    jpg 폴더는 DX-COM 이 직접 읽고(전처리는 json 에서), npy 는 Hailo DFC 에 준다(단순 리사이즈한 uint8 RGB,
    (N, H, W, 3)). 시험 세트는 prepare_seg 에서 이미 빠진 목록이다.
    """
    import cv2
    import numpy as np

    paths = RoundPaths(cfg)
    e = cfg["export"]
    h, w = (int(v) for v in e["seg_imgsz"])
    src = os.path.join(paths.rd, "seg", "img_dir", "train")
    if not os.path.isdir(src):
        raise FileNotFoundError(f"{src} 가 없습니다. train_seg 로 세그 데이터를 먼저 준비하세요.")
    names = sorted(x for x in os.listdir(src) if x.lower().endswith((".jpg", ".png")))
    n = min(int(e["seg_calib_n"]), len(names))
    step = max(1, len(names) // max(n, 1))
    picked = names[::step][:n]  # 이름순(주행, 시각순)으로 고르게 건너뛰며 고른다
    out = os.path.join(paths.rd, "calib_seg")
    if os.path.isdir(out):
        shutil.rmtree(out)  # 회차 폴더 안 보정 사본만 지운다
    os.makedirs(out)
    arr = np.zeros((len(picked), h, w, 3), np.uint8)
    for i, name in enumerate(picked):
        shutil.copyfile(os.path.join(src, name), os.path.join(out, name))
        img = cv2.imread(os.path.join(src, name), cv2.IMREAD_COLOR)
        arr[i] = cv2.cvtColor(cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    npy = os.path.join(paths.rd, "export", f"calib_seg_{cfg['round']}.npy")
    os.makedirs(os.path.dirname(npy), exist_ok=True)
    np.save(npy, arr)
    return out, npy, len(picked)


def dxcom_seg_config(cfg: dict, calib_dir: str) -> dict:
    """DX-COM 세그 설정. 전처리는 파이와 같은 단순 리사이즈 + RGB, 정규화는 mmseg 평균과 표준편차(0~1 단위).

    키 이름(resize 의 mode, normalize 의 mean, std)은 검출 json 과 같은 DEEPX 예제 형식을 따랐고 확인 필요다.
    """
    e = cfg["export"]
    h, w = (int(v) for v in e["seg_imgsz"])
    return {
        "inputs": {"images": [1, 3, h, w]},
        "calibration_num": int(e["seg_calib_n"]),
        "calibration_method": "ema",
        "default_loader": {
            "dataset_path": calib_dir,
            "file_extensions": ["jpeg", "jpg", "png", "JPEG"],
            "preprocessings": [
                {"resize": {"mode": "default", "size": [w, h]}},
                {"convertColor": {"form": "BGR2RGB"}},
                {"div": {"x": 255}},
                {"normalize": {"mean": [round(m / 255, 6) for m in SEG_MEAN], "std": [round(v / 255, 6) for v in SEG_STD]}},
                {"transpose": {"axis": [2, 0, 1]}},
                {"expandDim": {"axis": 0}},
            ],
        },
    }


def hailo_seg_alls(cfg: dict, n_calib: int) -> str:
    """Hailo 모델 스크립트(.alls). 정규화를 칩 안에 넣어 파이가 uint8 RGB 를 그대로 넣게 한다(문법 확인 필요)."""
    mean = ", ".join(f"{m:g}" for m in SEG_MEAN)
    std = ", ".join(f"{v:g}" for v in SEG_STD)
    return (
        "# BiSeNetV2 도로 2 클래스. 입력 uint8 RGB(단순 리사이즈), 출력 (H, W, 2) 로짓\n"
        f"normalization1 = normalization([{mean}], [{std}])\n"
        f"model_optimization_config(calibration, batch_size=8, calibset_size={max(1, n_calib)})\n"
    )


def build_seg_commands(cfg: dict, calib_dir: str, calib_npy: str, dx_json: str, alls: str) -> list:
    """(설명, 명령) 목록. 저장소 맨 위 폴더에서 실행한다고 본다."""
    e = cfg["export"]
    f = seg_files(cfg)
    q = shlex.quote
    onnx, hef, dxnn, work, stem = rel(f["onnx"]), rel(f["hef"]), rel(f["dxnn"]), rel(f["work"]), f["stem"]
    har, har_opt = f"{work}/{stem}.har", f"{work}/{stem}_optimized.har"
    arch = e["hailo_arch"]
    return [
        ("세그 ONNX 내보내기(세그 환경 ~/venv-seg, mmseg 1.x. 출력 (1, 2, H, W) 로짓)",
         f"python3 -m training.train_seg --config {{config}} --export-onnx {q(onnx)}"),
        ("Hailo 파싱(DFC 3.x 가상환경, 옵션 확인 필요)",
         f"mkdir -p {q(work)} && hailo parser onnx {q(onnx)} --hw-arch {q(arch)} --har-path {q(har)} -y"),
        ("Hailo 양자화(모델 스크립트에 정규화와 보정 설정)",
         f"hailo optimize {q(har)} --hw-arch {q(arch)} --calib-set-path {q(rel(calib_npy))}"
         f" --model-script {q(rel(alls))} --output-har-path {q(har_opt)}"),
        ("Hailo 컴파일(만들어지는 hef 이름은 확인 필요)",
         f"hailo compiler {q(har_opt)} --hw-arch {q(arch)} --output-dir {q(work)}"
         f" && mv {q(work)}/{q(stem)}_optimized.hef {q(hef)}"),
        ("DX-M1 dxnn(DX-COM, x86_64. 옵션 이름 확인 필요)",
         f"dxcom -m {q(onnx)} -c {q(rel(dx_json))} -o {q(work)} && mv {q(work)}/{q(stem)}.dxnn {q(dxnn)}"),
        ("체크섬 기록", f"sha256sum {q(onnx)} {q(hef)} {q(dxnn)} > {q(rel(f['sha256']))}"),
        ("파이로 보내기(대상 주소는 자리표시자)",
         f"rsync -av --progress {q(hef)} {q(dxnn)} {q(rel(f['sha256']))} {e['pi_target']}"),
    ]


def seg_pi_steps(cfg: dict) -> list:
    """세그 모델을 파이 설정에 넣는 방법. 2 클래스 출력이라 npu.seg_num_classes: 2 로 출력 모양을 검사한다."""
    f = seg_files(cfg)
    b = os.path.basename
    return [
        ("DX-M1 세그로 쓰기: 설정 npu 항목을 아래처럼 바꿈(road_classes 는 [0] 그대로)",
         f"dx_seg_model: models/{b(f['dxnn'])}, seg_num_classes: 2, dx_seg_channels_first: true"),
        ("Hailo 세그로 쓰기: 설정 npu 항목",
         f"seg_hef: models/{b(f['hef'])}, seg_num_classes: 2"),
        ("20초 확인(DX-M1 세그 스레드, 실행 전후 dx_temp.py)",
         "timeout -s INT -k 10 30 python3 scripts/run_demo.py --config configs/two_cam_current.yaml --backend hailo"
         " --seg-npu dxm1 --replay out/rec/room_100 --headless --duration 20"
         " --health-csv out/measure/seg_health.csv --health-interval 10 --hailo-stop-temp 95"),
    ]


def export_seg(cfg: dict, run: bool = False, config_path: str = "training/configs/round.yaml") -> dict:
    """세그 변환 명령을 만든다(기본은 출력만). 보정 이미지, npy, alls, DX-COM json 은 이때 만든다."""
    paths = RoundPaths(cfg)
    out = os.path.join(paths.rd, "export")
    os.makedirs(out, exist_ok=True)
    calib_dir, calib_npy, n = prepare_seg_calib(cfg)
    stem = seg_files(cfg)["stem"]
    dx_json = os.path.join(out, f"dxcom_{stem}.json")
    write_json(dx_json, dxcom_seg_config(cfg, calib_dir))
    alls = os.path.join(out, f"{stem}.alls")
    with open(alls, "w", encoding="utf-8") as fh:
        fh.write(hailo_seg_alls(cfg, n))
    cmds = [(d, c.replace("{config}", shlex.quote(config_path)))
            for d, c in build_seg_commands(cfg, calib_dir, calib_npy, dx_json, alls)]
    sh = os.path.join(out, "seg_commands.sh")
    with open(sh, "w", encoding="utf-8") as fh:
        fh.write("#!/usr/bin/env bash\n# 세그 모델 변환. 저장소 맨 위 폴더에서 단계마다 맞는 가상환경을 켜고 한 줄씩 실행합니다.\n")
        fh.write("set -euo pipefail\n")
        for desc, c in cmds:
            if has_placeholder(c):
                fh.write(f"\n# {desc}\n# 설정 export.pi_target 의 주소를 바꾼 뒤 실행합니다.\n# {c}\n")
            else:
                fh.write(f"\n# {desc}\n{c}\n")
        write_pi_block(fh, seg_pi_steps(cfg))
    os.chmod(sh, 0o755)
    ran = []
    if run:
        for desc, c in cmds:
            if has_placeholder(c):
                print(f"건너뜀(주소 자리표시자): {desc}")
                continue
            print(f"실행: {desc}\n  {c}")
            subprocess.run(c, shell=True, check=True, cwd=REPO_ROOT)
            ran.append(desc)
    info = {"calib_dir": calib_dir, "calib_npy": calib_npy, "calib_images": n, "dx_json": dx_json, "alls": alls,
            "commands": sh, "dry_run": not run, "ran": ran,
            "files": {k: v for k, v in seg_files(cfg).items() if k in ("onnx", "hef", "dxnn")}}
    update_meta(paths, "export_seg", info)
    info["cmds"] = cmds
    info["pi_steps"] = seg_pi_steps(cfg)
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ONNX, HEF, dxnn 변환 명령")
    ap.add_argument("--config", default="training/configs/round.yaml")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true", default=True, help="명령만 출력(기본)")
    g.add_argument("--run", action="store_true", help="명령을 실제로 실행(학습 서버에서)")
    ap.add_argument("--no-calib", action="store_true", help="보정 이미지 폴더를 새로 만들지 않음")
    ap.add_argument("--seg", action="store_true", help="검출 대신 세그 모델(BiSeNetV2 도로 2 클래스) 변환 명령을 만듦")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.seg:
        info = export_seg(cfg, run=args.run, config_path=args.config)
        print(f"세그 보정 이미지 {info['calib_images']}장: {info['calib_dir']} (Hailo 용 {info['calib_npy']})")
        print(f"DX-COM 설정: {info['dx_json']}\nHailo 모델 스크립트: {info['alls']}")
        for desc, c in info["cmds"]:
            print(f"\n# {desc}\n{c}")
        print("\n# 파이에서 할 일")
        for desc, c in info["pi_steps"]:
            print(f"# {desc}\n#   {c}")
        print(f"\n명령 모음: {info['commands']}")
        return 0
    info = export_round(cfg, run=args.run, prepare_calib_files=not args.no_calib)
    print(f"보정 이미지 {info['calib_images']}장: {info['calib_dir']}")
    print(f"DX-COM 설정: {info['dx_json']}")
    for desc, c in info["cmds"]:
        print(f"\n# {desc}\n{c}")
    print("\n# 파이에서 할 일(파이 저장소 폴더, .venv)")
    for desc, c in info["pi_steps"]:
        print(f"# {desc}\n{c}")
    print(f"\n명령 모음: {info['commands']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
