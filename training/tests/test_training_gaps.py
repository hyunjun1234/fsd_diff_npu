from __future__ import annotations

import importlib.util
import json
import os
import subprocess

import cv2
import numpy as np
import pytest
import yaml

from training.common import REPO_ROOT, Box, RoundPaths, read_yolo, write_csv, write_yolo
from training.evaluate import DirPredictor, apply_score_floor, compare_int8, evaluate_dirs
from training.evaluate import main as evaluate_main
from training.export_npu import export_round, export_seg, pi_steps
from training.train_seg import last_checkpoint
from training.tests.conftest import make_cfg

# 학습 파이프라인 빈칸 시험: 파이 NPU 예측 덤프(scripts/dump_npu_preds.py), INT8 하락폭 비교(evaluate.py),
# 세그 변환 명령(export_npu.py --seg), 회차 배포 명령(파이에서 할 일). 모두 가짜 백엔드와 임시 폴더로 돈다.


def _load_dump():
    spec = importlib.util.spec_from_file_location("dump_npu_preds", os.path.join(REPO_ROOT, "scripts", "dump_npu_preds.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeBackend:
    """infer([영상]) 만 있는 가짜 NPU 백엔드. 이름(파일 크기)으로 상자를 정한다."""

    def __init__(self, dets_by_width):
        self.dets_by_width = dets_by_width

    def infer(self, frames):
        from realityview.types import Detection, FrameResult

        w = frames[0].shape[1]
        return [FrameResult(detections=[Detection(*d) for d in self.dets_by_width.get(w, [])])]


# ---------------------------------------------------------------------------
# 파이 예측 덤프
# ---------------------------------------------------------------------------
def test_dump_predictions_writes_txt_for_every_frame(tmp_path):
    mod = _load_dump()
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    cv2.imwrite(str(img_dir / "a.jpg"), np.zeros((100, 200, 3), np.uint8))
    cv2.imwrite(str(img_dir / "b.png"), np.zeros((50, 80, 3), np.uint8))
    be = _FakeBackend({200: [("2", 0.8, (20.0, 10.0, 60.0, 50.0)), ("0", 0.3, (-10.0, 0.0, 10.0, 20.0))]})
    out = tmp_path / "preds"
    info = mod.dump_predictions(be, mod.list_images([str(img_dir)]), str(out))
    assert info["done"] == 2 and info["boxes"] == 2
    assert (out / "b.txt").read_text() == ""  # 상자 없는 프레임도 빈 파일
    boxes = read_yolo(str(out / "a.txt"), 200, 100)
    assert [b.cls for b in boxes] == [2, 0]
    assert boxes[0].xyxy() == pytest.approx((20, 10, 60, 50), abs=0.01) and boxes[0].score == pytest.approx(0.8)
    assert boxes[1].x1 == 0.0  # 영상 밖으로 나간 부분은 잘림
    # 시간 제한과 장수 제한
    info = mod.dump_predictions(be, mod.list_images([str(img_dir)]), str(tmp_path / "p2"), max_frames=1)
    assert info["done"] == 1 and info["planned"] == 1


def test_dump_list_images_and_defaults(tmp_path):
    mod = _load_dump()
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    for d in ("x", "y"):
        cv2.imwrite(str(tmp_path / d / "same.jpg"), np.zeros((4, 4, 3), np.uint8))
    with pytest.raises(ValueError, match="겹칩니다"):
        mod.list_images([str(tmp_path / "x"), str(tmp_path / "y")])
    assert len(mod.list_images([str(tmp_path / "x" / "*.jpg")])) == 1
    a = mod.build_parser().parse_args(["--backend", "dxm1", "--model", "m", "--images", "i", "--out", "o"])
    assert (a.score_thr, a.iou_thr, a.max_det) == (0.001, 0.7, 300)  # 서버 FP32 평가와 같은 값
    assert mod.id_labels()[56] == "56" and len(mod.id_labels()) == 80


# ---------------------------------------------------------------------------
# INT8 하락폭 비교
# ---------------------------------------------------------------------------
def _make_test_set(cfg, n=4):
    """사람 라벨 시험 세트: 프레임마다 차 하나, 사람 하나."""
    p = RoundPaths(cfg)
    rows = []
    os.makedirs(os.path.join(p.test_dir, "images"), exist_ok=True)
    for i in range(n):
        fid = f"d1__seg_0000__front__{i:06d}"
        cv2.imwrite(os.path.join(p.test_dir, "images", fid + ".jpg"), np.zeros((100, 200, 3), np.uint8))
        write_yolo(os.path.join(p.test_dir, "labels", fid + ".txt"),
                   [Box(2, 20, 20, 80, 60), Box(0, 120, 10, 140, 90)], 200, 100)
        rows.append({"frame_id": fid, "label_source": "human", "added_round": "r001", "scene": "day"})
    write_csv(p.test_csv, rows, ["frame_id", "label_source", "added_round", "scene"])
    return rows


def _write_preds(folder, rows, drop_person_from=99, score=0.9):
    for i, r in enumerate(rows):
        bs = [Box(2, 20, 20, 80, 60, score)]
        if i < drop_person_from:
            bs.append(Box(0, 120, 10, 140, 90, score))
        write_yolo(os.path.join(folder, r["frame_id"] + ".txt"), bs, 200, 100, with_score=True)


def test_compare_int8_reports_drop_without_touching_round_eval(tmp_path):
    cfg = make_cfg(str(tmp_path))
    rows = _make_test_set(cfg)
    fp32, npu = str(tmp_path / "fp32"), str(tmp_path / "npu")
    _write_preds(fp32, rows)
    _write_preds(npu, rows, drop_person_from=2)  # NPU 가 사람 절반을 놓침
    res = compare_int8(cfg, [("fp32", fp32), ("r001_hailo", npu)], "fp32", score_floor=0.2)
    a, b = res["models"]["fp32"]["all"], res["models"]["r001_hailo"]["all"]
    assert a["map50"] == pytest.approx(1.0) and b["per_class"]["person"]["recall"] == pytest.approx(0.5)
    eval_dir = os.path.join(RoundPaths(cfg).rd, "eval")
    md = open(os.path.join(eval_dir, "int8_fp32.md"), encoding="utf-8").read()
    assert md.startswith("이 문서는") and "| person 재현율 (4개) | 1.000 | 0.500 (-0.500) |" in md
    assert not os.path.exists(os.path.join(eval_dir, "eval.md"))  # 회차 비교 결과는 건드리지 않음
    # 점수 하한보다 낮은 상자만 낸 모델은 모두 놓친 것으로 셈
    low = str(tmp_path / "low")
    _write_preds(low, rows, score=0.1)
    res = compare_int8(cfg, [("fp32", fp32), ("low", low)], "fp32", score_floor=0.2)
    assert res["models"]["low"]["all"]["map50"] == 0.0


def test_compare_int8_stops_on_missing_txt(tmp_path):
    cfg = make_cfg(str(tmp_path))
    rows = _make_test_set(cfg)
    fp32, npu = str(tmp_path / "fp32"), str(tmp_path / "npu")
    _write_preds(fp32, rows)
    _write_preds(npu, rows[:2])  # 덜 돌린 폴더
    with pytest.raises(RuntimeError, match="2장"):
        compare_int8(cfg, [("fp32", fp32), ("npu", npu)], "fp32")
    res = compare_int8(cfg, [("fp32", fp32), ("npu", npu)], "fp32", allow_missing=True)
    assert res["missing"] == {"fp32": 0, "npu": 2}
    with pytest.raises(ValueError, match="reference"):
        compare_int8(cfg, [("fp32", fp32)], "nope")


def test_score_floor_and_dir_predictor_missing(tmp_path):
    preds = {"a": [Box(0, 0, 0, 1, 1, 0.1), Box(0, 0, 0, 1, 1, 0.5)]}
    assert len(apply_score_floor(preds, 0.2)["a"]) == 1 and apply_score_floor(preds, 0) is preds
    dp = DirPredictor(str(tmp_path))
    assert dp.predict(np.zeros((4, 4, 3), np.uint8), "x/f1.jpg") == [] and dp.missing == ["f1"]


def test_evaluate_dirs_pseudo_gt_cli(tmp_path):
    img = tmp_path / "imgs"
    img.mkdir()
    rows = []
    for i in range(3):
        fid = f"cam_{i:05d}"
        cv2.imwrite(str(img / f"{fid}.png"), np.zeros((100, 200, 3), np.uint8))
        rows.append({"frame_id": fid})
    hailo, dx = str(tmp_path / "hailo"), str(tmp_path / "dx")
    _write_preds(hailo, rows)
    _write_preds(dx, rows, drop_person_from=1)
    for f in os.listdir(hailo):  # 의자(56)도 하나씩: --all-classes 일 때만 잰다
        with open(os.path.join(hailo, f), "a") as fh:
            fh.write("56 0.5 0.5 0.1 0.1 0.9\n")
    res = evaluate_dirs(str(img), hailo, [("dx", dx)], gt_min_score=0.4)
    assert set(res["models"]["dx"]["all"]["per_class"]) == {"car", "person"}
    out = tmp_path / "agree.md"
    rc = evaluate_main(["--images", str(img), "--gt-dir", hailo, "--model", f"dx={dx}", "--all-classes",
                        "--out", str(out), "--allow-missing"])
    assert rc == 0
    text = out.read_text(encoding="utf-8")
    assert text.startswith("이 문서는") and "chair 재현율 (3개)" in text and "| 지표 | 정답폴더 | dx |" in text
    assert json.load(open(tmp_path / "agree.json"))["frames"] == 3


# ---------------------------------------------------------------------------
# 회차 배포 명령(파이에서 할 일)
# ---------------------------------------------------------------------------
def test_pi_steps_shadow_and_config_sed(tmp_path):
    cfg = make_cfg(str(tmp_path), round_name="r002", prev_round="r001")
    steps = dict(pi_steps(cfg))
    text = "\n".join(steps.values())
    assert "--det-round 1 --shadow-round 2" in text and "--duration 15" in text and "--hailo-stop-temp 95" in text
    assert "sha256sum -c --ignore-missing models/yolov8s_r002.sha256" in text
    # sed 명령을 실제 설정 사본에 돌려 회차가 바뀌고 나머지는 그대로인지 확인
    conf = tmp_path / "two_cam_current.yaml"
    conf.write_text(open(os.path.join(REPO_ROOT, "configs", "two_cam_current.yaml"), encoding="utf-8").read())
    sed = [c for d, c in pi_steps(cfg, config=str(conf)) if d.startswith("기본 회차")][0]
    if subprocess.run(["sed", "--version"], capture_output=True).returncode != 0:
        sed = sed.replace("sed -i ", "sed -i '' ")  # 맥(BSD sed)
    subprocess.run(sed, shell=True, check=True)
    m = yaml.safe_load(conf.read_text())["models"]
    assert (m["det_model_round"], m["shadow_model_round"]) == (2, 1) and 0 in m["rounds"]


def test_commands_sh_has_pi_block_as_comments(tmp_path):
    cfg = make_cfg(str(tmp_path))
    os.makedirs(os.path.join(RoundPaths(cfg).rd, "calib"), exist_ok=True)
    info = export_round(cfg, prepare_calib_files=False)
    sh = open(info["commands"], encoding="utf-8").read()
    assert "파이 저장소 폴더" in sh and "#   timeout -s INT -k 10 40 python3 scripts/run_demo.py" in sh
    assert "\ntimeout" not in sh and "\nsed" not in sh  # 파이 명령은 서버에서 실행되지 않게 주석
    assert subprocess.run(["bash", "-n", info["commands"]], capture_output=True).returncode == 0


# ---------------------------------------------------------------------------
# 세그 변환 명령
# ---------------------------------------------------------------------------
def test_export_seg_dry_run_files(tmp_path):
    cfg = make_cfg(str(tmp_path), export={"seg_imgsz": [32, 64], "seg_calib_n": 2})
    src = os.path.join(RoundPaths(cfg).rd, "seg", "img_dir", "train")
    os.makedirs(src)
    for i in range(5):
        cv2.imwrite(os.path.join(src, f"f{i}.jpg"), np.full((60, 100, 3), (10, 20, 200), np.uint8))  # BGR 빨강
    info = export_seg(cfg)
    assert info["dry_run"] and info["ran"] == [] and info["calib_images"] == 2
    arr = np.load(info["calib_npy"])
    assert arr.shape == (2, 32, 64, 3) and arr.dtype == np.uint8 and arr[0, 0, 0, 0] > 150  # RGB 로 바뀜
    dx = json.load(open(info["dx_json"]))
    pre = dx["default_loader"]["preprocessings"]
    assert dx["inputs"]["images"] == [1, 3, 32, 64] and "normalize" in str(pre) and "pad" not in str(pre)
    alls = open(info["alls"]).read()
    assert "normalization1 = normalization([123.675" in alls and "calibset_size=2" in alls
    text = "\n".join(c for _, c in info["cmds"])
    for s in ("--export-onnx", "hailo parser onnx",
              "hailo optimize", "--model-script", "hailo compiler", "dxcom -m", "bisenetv2_r001.dxnn"):
        assert s in text, s
    pi = "\n".join(c for _, c in info["pi_steps"])
    assert "seg_num_classes: 2" in pi and "--duration 20" in pi
    assert subprocess.run(["bash", "-n", info["commands"]], capture_output=True).returncode == 0


def test_seg_export_needs_trained_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError, match="train_seg --run"):
        last_checkpoint(str(tmp_path))
    (tmp_path / "last_checkpoint").write_text(str(tmp_path / "iter_20000.pth") + "\n")
    assert last_checkpoint(str(tmp_path)).endswith("iter_20000.pth")
