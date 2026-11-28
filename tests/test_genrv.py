"""genrv(생성형 리얼리티 뷰 G1, G2) 시험. 가짜 영상과 가짜 데이터셋 폴더로 변환부터 학습 몇 단계까지 돌린다."""
import json
import os

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from genrv.clipfmt import (  # noqa: E402
    R_FLU_FROM_CV,
    Clip,
    ShardWriter,
    cover_crop_params,
    encode_jpeg,
    pick_clip_indices,
    quat_wxyz_to_R,
    read_shard,
    relative_poses,
    resize_cover,
    scale_K,
    split_of,
)
from genrv.sources import Cfg, get_source  # noqa: E402


def _write_video(path, n=60, fps=20.0, hw=(120, 160)):
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (hw[1], hw[0]))
    for i in range(n):
        img = np.zeros((*hw, 3), np.uint8)
        img[:, :, 1] = (i * 4) % 255
        cv2.putText(img, str(i), (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
        vw.write(img)
    vw.release()


def test_cover_crop_and_K():
    s, ox, oy = cover_crop_params((900, 1600), (256, 512))
    assert s == pytest.approx(0.32) and ox == 0 and oy == (288 - 256) // 2
    K = scale_K([[1000, 0, 800], [0, 1000, 450], [0, 0, 1]], (900, 1600), (256, 512))
    assert K[0][0] == pytest.approx(320) and K[0][2] == pytest.approx(256) and K[1][2] == pytest.approx(128)
    img = np.zeros((900, 1600, 3), np.uint8)
    assert resize_cover(img, (256, 512)).shape == (256, 512, 3)


def test_pick_clip_indices_drops_gaps():
    t = (np.arange(0, 100) * 50e6).astype(np.int64)  # 20Hz, 5초
    sel = pick_clip_indices(t, fps=5, frames=8)
    assert len(sel) == 3 and list(sel[0]) == [0, 4, 8, 12, 16, 20, 24, 28]
    t2 = np.delete(t, range(30, 50))  # 1초 빠짐
    sel2 = pick_clip_indices(t2, fps=5, frames=8)
    for idx in sel2:
        assert np.max(np.diff(t2[idx])) < 0.3e9


def test_poses_and_axes():
    q = [np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)]  # z 축 90도
    R = quat_wxyz_to_R(q)
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0])
    T0 = np.eye(4)
    T1 = np.eye(4)
    T1[:3, 3] = [5, 0, 0]
    rel = relative_poses([T0 + 0, T1])
    assert np.allclose(rel[0], np.eye(4)) and np.allclose(np.asarray(rel[1])[:3, 3], [5, 0, 0])
    # OpenCV 카메라의 앞(z)은 FLU 의 x
    assert np.allclose(R_FLU_FROM_CV @ [0, 0, 1], [1, 0, 0])
    assert split_of("scene-0001", 3.0) == split_of("scene-0001", 3.0)


def test_shard_roundtrip(tmp_path):
    jpg = encode_jpeg(np.full((32, 64, 3), 100, np.uint8))
    w = ShardWriter(str(tmp_path), "train-x-000000", max_samples=2)
    for k in range(3):
        w.write(Clip("x", "s1", [1, 2], ["a", "b"], {"a": [jpg, jpg], "b": [jpg, jpg]}, (32, 64), 5.0, start_index=k))
    paths = w.close()
    assert len(paths) == 2 and not any(p.endswith(".part") for p in os.listdir(tmp_path))
    got = [m for p in paths for m, _ in read_shard(p)]
    assert [m["key"] for m in got] == ["x_s1_000000", "x_s1_000001", "x_s1_000002"]
    m, imgs = next(read_shard(paths[0]))
    assert set(imgs) == {("a", 0), ("a", 1), ("b", 0), ("b", 1)}
    with pytest.raises(ValueError):
        ShardWriter(str(tmp_path), "bad").write(Clip("x", "s", [1], ["a.b"], {"a.b": [jpg]}, (32, 64), 5.0))


def test_video_source_and_prepare(tmp_path):
    from genrv import check_shards, prepare

    vids = tmp_path / "videos"
    vids.mkdir()
    _write_video(str(vids / "vidA.mp4"), n=80)  # 4초
    out = tmp_path / "shards"
    rc = prepare.main(["--source", "video", "--root", str(vids), "--out", str(out), "--size", "64x128", "--fps", "5", "--frames", "4", "--workers", "1", "--val-pct", "0"])
    assert rc == 0
    man = json.loads((out / "manifest.json").read_text())
    assert man["clips"]["train"] == 5  # 4초 x 5fps = 20장 -> 4장씩 5개
    assert check_shards.main([str(out / "train-*.tar")]) == 0
    m, imgs = next(read_shard(sorted(out.glob("train-*.tar"))[0]))
    assert m["cameras"] == ["front"] and cv2.imdecode(np.frombuffer(imgs[("front", 0)], np.uint8), 1).shape == (64, 128, 3)
    assert np.allclose(np.diff(m["t_ns"]), 0.2e9, atol=0.06e9)
    # 다시 실행하면 끝난 단위는 건너뛴다
    assert prepare.main(["--source", "video", "--root", str(vids), "--out", str(out), "--size", "64x128", "--fps", "5", "--frames", "4", "--workers", "1", "--val-pct", "0"]) == 0
    assert len(list(out.glob("train-*.tar"))) == 1


def test_comma2k19_source(tmp_path):
    seg = tmp_path / "Chunk_1" / "route1" / "0"
    (seg / "global_pose").mkdir(parents=True)
    _write_video(str(seg / "video.mp4"), n=40, fps=20.0, hw=(874 // 4, 1164 // 4))
    n = 40
    t = np.arange(n) / 20.0
    pos = np.stack([np.arange(n) * 1.0, np.zeros(n), np.zeros(n)], 1) + 6.0e6
    ori = np.tile([1.0, 0, 0, 0], (n, 1))
    for name, arr in (("frame_times", t), ("frame_positions", pos), ("frame_orientations", ori)):
        with open(seg / "global_pose" / name, "wb") as f:
            np.save(f, arr)
    mod = get_source("comma2k19")
    cfg = Cfg(size=(64, 128), fps=5, frames=4, opts={"video_name": "video.mp4", "src_w": 291, "src_h": 218, "focal": 227.5})
    units = mod.list_units(str(tmp_path), cfg.opts)
    assert len(units) == 1
    clips = list(mod.clips(units[0], cfg))
    assert len(clips) == 2
    P = np.asarray(clips[0].ego_poses)
    assert np.allclose(P[1][:3, 3], [4, 0, 0])  # 20Hz 에서 4프레임 = 4m
    assert clips[0].ego_frame == "frd" and len(clips[0].frames["front"]) == 4


def test_av2_source(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    log = tmp_path / "train" / "log0"
    cams = ["ring_front_center", "ring_side_left"]
    for cam in cams:
        d = log / "sensors" / "cameras" / cam
        d.mkdir(parents=True)
        for i in range(20):  # 20Hz, 1초
            cv2.imwrite(str(d / f"{1_000_000_000 + i * 50_000_000 + (3_000_000 if cam != cams[0] else 0)}.jpg"), np.full((155, 205, 3), i * 10, np.uint8))
    (log / "calibration").mkdir()
    pd.DataFrame({"sensor_name": cams, "fx_px": [100.0] * 2, "fy_px": [100.0] * 2, "cx_px": [102.0] * 2, "cy_px": [77.0] * 2, "height_px": [155] * 2, "width_px": [205] * 2}).to_feather(log / "calibration" / "intrinsics.feather")
    pd.DataFrame({"sensor_name": cams, "qw": [1.0] * 2, "qx": [0.0] * 2, "qy": [0.0] * 2, "qz": [0.0] * 2, "tx_m": [1.5, 0.0], "ty_m": [0.0, 1.0], "tz_m": [1.4] * 2}).to_feather(log / "calibration" / "egovehicle_SE3_sensor.feather")
    ts = 1_000_000_000 + np.arange(20) * 50_000_000
    pd.DataFrame({"timestamp_ns": ts, "qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0, "tx_m": np.arange(20) * 0.5, "ty_m": 0.0, "tz_m": 0.0}).to_feather(log / "city_SE3_egovehicle.feather")
    mod = get_source("av2")
    cfg = Cfg(size=(64, 128), fps=5, frames=4, cameras=cams)
    units = mod.list_units(str(tmp_path), {})
    assert units == [str(log)]
    clips = list(mod.clips(units[0], cfg))
    assert len(clips) == 1 and clips[0].split == "train"
    c = clips[0]
    assert set(c.frames) == set(cams) and np.allclose(np.asarray(c.ego_poses[1])[:3, 3], [2.0, 0, 0])
    assert np.allclose(np.asarray(c.cam_to_ego["ring_side_left"])[:3, 3], [0, 1.0, 1.4])


def test_ae_train_steps_and_export(tmp_path):
    torch = pytest.importorskip("torch")
    from genrv import prepare, train_ae
    from genrv.ae import AutoEncoder

    m = AutoEncoder(16, 16, blocks=1)
    y, z = m(torch.zeros(2, 3, 64, 128))
    assert y.shape == (2, 3, 64, 128) and z.shape == (2, 4, 8, 16)

    vids = tmp_path / "v"
    vids.mkdir()
    _write_video(str(vids / "a.mp4"), n=80)
    sh = tmp_path / "sh"
    assert prepare.main(["--source", "video", "--root", str(vids), "--out", str(sh), "--size", "64x128", "--fps", "5", "--frames", "4", "--workers", "1", "--val-pct", "0"]) == 0
    run = tmp_path / "run"
    args = ["--out", str(run), "--train", str(sh / "train-*.tar"), "--val", str(sh / "train-*.tar"), "--size", "64x128", "--batch", "4", "--steps", "6",
            "--enc-ch", "16", "--dec-ch", "16", "--blocks", "1", "--lpips", "0", "--workers", "0", "--eval-every", "3", "--eval-batches", "2", "--save-every", "3", "--device", "cpu"]
    pytest.importorskip("onnx")
    assert train_ae.main(args) == 0
    assert (run / "last.pt").exists() and (run / "best.pt").exists()
    assert (run / "decoder_64x128.onnx").exists() and (run / "decoder_32x64.onnx").exists()
    rows = (run / "log.csv").read_text().strip().splitlines()
    assert rows[0].startswith("step") and len(rows) >= 3
