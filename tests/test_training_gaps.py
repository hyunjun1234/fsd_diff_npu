import importlib.util
import os
import sys

import numpy as np
import pytest

from realityview.detectors import (
    DXM1Backend,
    PPU_BBOX_DTYPE,
    check_seg_classes,
    dx_seg_to_road_mask,
    seg_to_road_mask,
)
from realityview.model_rounds import apply_round_overrides, resolve_round_model, round_file_name, shadow_det_model
from realityview.types import COCO_ALL

sys.path.insert(0, os.path.dirname(__file__))
from test_dxm1 import FakeEngine, _touch  # noqa: E402

# 학습 파이프라인 빈칸 채우기 중 파이 쪽 코드 시험.
#   - 세그 출력 클래스 수 확인(npu.seg_num_classes): 재학습 도로 세그는 (1, 2, H, W) 로짓
#   - PPU 없이 만든 재학습 검출 모델(원시 출력 (1, 84, 8400))도 PPU 모델과 같은 상자를 내는지
#   - probe_dxm1.py 의 PPU 출력 정리, run_demo.py 의 --det-round, --shadow-round
# dx_engine 과 hailo_platform 없이 맥에서도 돈다(가짜 엔진).

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 세그 2 클래스 출력
# ---------------------------------------------------------------------------
def _two_class_logits(h=8, w=16, channels_first=True):
    """왼쪽 절반은 도로(0번 로짓이 큼), 오른쪽 절반은 그 밖."""
    lg = np.zeros((2, h, w), np.float32)
    lg[0, :, : w // 2] = 3.0
    lg[1, :, w // 2 :] = 3.0
    return lg[None] if channels_first else np.transpose(lg, (1, 2, 0))


def test_check_seg_classes_accepts_two_class_logits_and_maps():
    check_seg_classes(_two_class_logits(), 2, [0], channels_first=True)  # DX-M1 (1,2,H,W)
    check_seg_classes(_two_class_logits(channels_first=False), 2, [0], channels_first=False)  # Hailo (H,W,2)
    check_seg_classes(np.zeros((1, 8, 16), np.uint16), 2, [0], channels_first=True)  # argmax 넣은 클래스 맵
    check_seg_classes(np.zeros((8, 16, 1), np.uint8), 2, [0], channels_first=False)  # Hailo (H,W,1) 클래스 맵
    check_seg_classes(np.zeros((1, 19, 8, 16), np.float32), None, [0], True)  # None 이면 확인 안 함


def test_check_seg_classes_rejects_mismatch():
    with pytest.raises(ValueError, match="채널 수 19"):
        check_seg_classes(np.zeros((1, 19, 8, 16), np.float32), 2, [0], True)
    with pytest.raises(ValueError, match="channels_first"):
        # (1,2,H,W)를 Hailo 처럼 채널 마지막으로 읽으면 채널이 W 로 잡힌다
        check_seg_classes(_two_class_logits(), 2, [0], channels_first=False)
    with pytest.raises(ValueError, match="번호 18"):
        check_seg_classes(np.full((1, 8, 16), 18, np.uint16), 2, [0], True)  # 공식 19 클래스 맵에 2를 적은 경우
    with pytest.raises(ValueError, match="road_classes"):
        check_seg_classes(_two_class_logits(), 2, [2], True)


def test_two_class_logits_give_left_half_road():
    m = dx_seg_to_road_mask(_two_class_logits(), (16, 32), [0], channels_first=True)
    assert m.shape == (16, 32) and m[:, :16].all() and not m[:, 16:].any()
    m = seg_to_road_mask(_two_class_logits(channels_first=False), (16, 32), [0])  # Hailo NHWC 경로
    assert m[:, :16].all() and not m[:, 16:].any()


def test_dxm1_backend_two_class_seg_and_wrong_count(tmp_path):
    out = _two_class_logits(64, 128)
    fac = lambda p: FakeEngine(p, input_shape=(1, 64, 128, 3), outputs=[("logits", [1, 2, 64, 128])],
                               out_fn=lambda x: [out.copy()])
    be = DXM1Backend(None, _touch(tmp_path, "seg.dxnn"), seg_num_classes=2, engine_factory=fac)
    masks = be.segment([np.zeros((120, 240, 3), np.uint8)] * 2)
    assert masks[0].shape == (120, 240) and masks[0][:, :120].all() and not masks[0][:, 120:].any()
    be.close()
    be = DXM1Backend(None, _touch(tmp_path, "seg19.dxnn"), seg_num_classes=19, engine_factory=fac)
    with pytest.raises(ValueError, match="채널 수 2"):
        be.segment([np.zeros((120, 240, 3), np.uint8)])
    be.close()


def test_configs_keep_seg_check_off_by_default():
    import yaml

    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "two_cam_current.yaml"), encoding="utf-8"))
    assert cfg["npu"]["seg_num_classes"] is None and cfg["npu"]["road_classes"] == [0]


# ---------------------------------------------------------------------------
# PPU 없는 재학습 모델: 원시 출력도 PPU 모델과 같은 상자로 풀리는지
# ---------------------------------------------------------------------------
BOXES = [  # (cx, cy, w, h, 점수, 클래스) 모델 입력 640 픽셀
    (320.0, 300.0, 80.0, 160.0, 0.91, 0),
    (326.0, 304.0, 80.0, 156.0, 0.55, 0),  # 위 상자와 많이 겹쳐 NMS 로 빠져야 함
    (100.0, 400.0, 120.0, 60.0, 0.66, 2),
    (500.0, 200.0, 40.0, 40.0, 0.30, 56),  # 의자, 점수 0.3
]


def _ppu(rows):
    b = np.zeros(len(rows), PPU_BBOX_DTYPE)
    for i, (cx, cy, w, h, s, c) in enumerate(rows):
        b[i]["x"], b[i]["y"], b[i]["w"], b[i]["h"], b[i]["score"], b[i]["label"] = cx, cy, w, h, s, c
    return b.view(np.uint8).reshape(1, len(rows), 32)


def _raw(rows, transpose=False):
    out = np.zeros((1, 84, 8400), np.float32)
    out[0, 0] = np.linspace(0, 640, 8400)  # 빈 앵커 중심(점수 0)
    out[0, 1] = np.linspace(0, 640, 8400)
    for a, (cx, cy, w, h, s, c) in enumerate(rows):
        out[0, :4, 100 + a * 7] = (cx, cy, w, h)
        out[0, 4 + c, 100 + a * 7] = s
    return np.transpose(out, (0, 2, 1)).copy() if transpose else out


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("thr", [0.25, 0.4])
def test_retrained_raw_model_decodes_like_ppu(tmp_path, transpose, thr):
    ppu = DXM1Backend(_touch(tmp_path, "ppu.dxnn"), score_thr=thr, labels=COCO_ALL,
                      engine_factory=lambda p: FakeEngine(p, outputs=[("BBOX", [8400])], ppu=True,
                                                          out_fn=lambda x: [_ppu(BOXES)]))
    shape = [1, 8400, 84] if transpose else [1, 84, 8400]
    raw = DXM1Backend(_touch(tmp_path, "raw.dxnn"), score_thr=thr, labels=COCO_ALL,
                      engine_factory=lambda p: FakeEngine(p, outputs=[("output0", shape)],
                                                          out_fn=lambda x: [_raw(BOXES, transpose)]))
    frame = np.zeros((480, 640, 3), np.uint8)  # 레터박스(위아래 80 화소)를 되돌리는 계산까지 같이 본다
    a, b = ppu.infer([frame])[0].detections, raw.infer([frame])[0].detections
    assert not raw.det.is_ppu and ppu.det.is_ppu
    assert [(d.label, round(d.score, 4)) for d in a] == [(d.label, round(d.score, 4)) for d in b]
    for da, db in zip(a, b):
        np.testing.assert_allclose(da.box, db.box, atol=1e-3)
    assert [d.label for d in a] == (["person", "car", "chair"] if thr == 0.25 else ["person", "car"])
    np.testing.assert_allclose(a[0].box, (280, 140, 360, 300), atol=1e-3)  # y 는 패딩 80 을 뺀 값
    ppu.close()
    raw.close()


def test_probe_summarize_ppu():
    mod = _load_script("probe_dxm1")
    rep = mod.summarize_ppu([_ppu(BOXES)], score_thr=0.25)
    assert rep["n_boxes"] == 4 and rep["raw_shape"] == [1, 4, 32] and "label" in rep["fields"]
    assert rep["x_range"] == [100.0, 500.0] and rep["after_nms_at_0.25"] == 3
    assert rep["label_counts_top5"][0] == 2
    empty = mod.summarize_ppu([np.zeros((0, 0), np.uint8)])
    assert empty["n_boxes"] == 0 and "x_range" not in empty


# ---------------------------------------------------------------------------
# 회차 배포: 이름 규칙, --det-round, --shadow-round
# ---------------------------------------------------------------------------
def test_training_and_pi_use_same_round_file_names():
    from training.common import RoundPaths, load_config

    p = RoundPaths(load_config(None, {"round": "r001", "paths": {"models_root": "models"}}))
    for kind in ("hef", "dxnn"):
        assert os.path.basename(p.npu_file(kind)) == round_file_name("yolov8s", 1, kind)
        assert os.path.basename(p.npu_file(kind, "r000")) == round_file_name("yolov8s", 0, kind)


def test_round_overrides_pick_named_files():
    cfg = {"models": {"dir": "models", "det_name": "yolov8s", "det_model_round": 0, "shadow_model_round": 0,
                      "rounds": {0: {"hef": "models/yolov8s_h8.hef", "dxnn": "models/dxnn/x_ppu.dxnn"}}}}
    assert apply_round_overrides(cfg) is cfg  # 옵션이 없으면 그대로
    o = apply_round_overrides(cfg, None, 1)
    assert o["models"]["shadow_model_round"] == 1 and cfg["models"]["shadow_model_round"] == 0  # 원본은 안 바뀜
    assert shadow_det_model(o, "dxm1") == ("models/yolov8s_r001.dxnn", 1)
    # 0회차가 등록된 설정은 등록 경로, 등록을 뺀 설정은 이름 규칙(r000)
    assert resolve_round_model(cfg, 0, "hef") == "models/yolov8s_h8.hef"
    bare = dict(cfg, models={k: v for k, v in cfg["models"].items() if k != "rounds"})
    assert resolve_round_model(bare, 0, "hef") == "models/yolov8s_r000.hef"


def test_run_demo_round_options():
    mod = _load_script("run_demo")
    a = mod.build_parser().parse_args([])
    assert a.det_round is None and a.shadow_round is None  # 기본 동작은 그대로
    a = mod.build_parser().parse_args(["--backend", "hailo", "--shadow", "--det-round", "0", "--shadow-round", "2"])
    assert (a.det_round, a.shadow_round) == (0, 2)
