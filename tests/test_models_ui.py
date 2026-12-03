from __future__ import annotations

import importlib.util
import json
import math
import os
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from realityview import models3d as m3
from realityview.bev import BevGrid
from realityview.render3d import Renderer3D, View3DConfig, demo_tracks
from realityview.tracker import Track
from realityview.webui import StatusSampler, WebUI, client_allowed, parse_command, token_ok

ROOT = os.path.join(os.path.dirname(__file__), "..")

# 3D 저폴리 모양(models3d.py, --view3d-models)과 휴대폰 조작 화면(webui.py, --web) 시험.


# ---------------------------------------------------------------------------
# 도우미
# ---------------------------------------------------------------------------
def _plain(**kw) -> View3DConfig:
    base = dict(show_grid=False, show_rings=False, show_ego=False, show_ids=False, show_velocity=False)
    base.update(kw)
    return View3DConfig(**base)


def _track(tid, label, x, y, size, vel=(0.0, 0.0)) -> Track:
    return Track(tid, label, np.array([x, y], float), vel=np.array(vel, float), size=size)


def _load_run_demo():
    spec = importlib.util.spec_from_file_location("run_demo_19", os.path.join(ROOT, "scripts", "run_demo.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 모양 만들기
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("label", m3.MODEL_CLASSES)
@pytest.mark.parametrize("lod", [0, 1])
def test_models_have_outward_normals_and_fit_nominal_box(label, lod):
    """모든 면 법선이 자기 부품 바깥을 향하고, 모양이 기준 크기 상자(0~1로 나눈) 안에 거의 들어간다."""
    m = m3.get_model(label, lod)
    for f in range(len(m.faces)):
        k = m.face_part[f]
        part_c = m.verts[m.faces[m.face_part == k][:, 0]].mean(axis=0)
        face_c = m.verts[m.faces[f, : m.face_n[f]]].mean(axis=0)
        assert float(m.normals[f] @ (face_c - part_c)) > 0
    assert m.verts[:, 2].min() >= -1e-9 and m.verts[:, 2].max() <= 1.0 + 1e-9
    assert np.abs(m.verts[:, :2]).max() <= 0.56  # 바퀴가 몸통 밖으로 조금 나온다


def test_lod1_has_no_wheels_and_unknown_label_is_none():
    assert any(p["wheel"] for p in m3.get_model("car", 0).parts)
    assert not any(p["wheel"] for p in m3.get_model("car", 1).parts)
    assert m3.get_model("traffic light", 0) is None
    assert m3.lod_for(5.0, 25.0, 40.0) == 0 and m3.lod_for(30.0, 25.0, 40.0) == 1 and m3.lod_for(50.0, 25.0, 40.0) == 2


def test_place_rotates_by_heading():
    """yaw 90도로 돌리면 모양의 앞(+x)이 왼쪽(+y)을 향한다. 법선은 단위 길이."""
    m = m3.get_model("car", 1)
    v0, n0, _ = m3.place(m, (0.0, 0.0), 0.0, (4.5, 1.9, 1.5))
    v1, n1, _ = m3.place(m, (10.0, 2.0), math.pi / 2, (4.5, 1.9, 1.5))
    assert np.allclose(v1[:, 0], 10.0 - v0[:, 1]) and np.allclose(v1[:, 1], 2.0 + v0[:, 0])
    assert np.allclose(np.linalg.norm(n1, axis=1), 1.0)
    assert np.ptp(v0[:, 0]) > np.ptp(v0[:, 1]) and np.ptp(v1[:, 1]) > np.ptp(v1[:, 0])


def test_face_shades_follow_light_direction():
    """빛을 정면으로 받는 면이 가장 밝고, 빛을 등진 면은 주변광만 받는다."""
    sh = m3.face_shades(np.array([m3.LIGHT_DIR, -m3.LIGHT_DIR, [0.0, 0.0, 1.0]]))
    assert sh[0] == pytest.approx(m3.AMBIENT + m3.DIFFUSE)
    assert sh[1] == pytest.approx(m3.AMBIENT)
    assert m3.AMBIENT < sh[2] < sh[0]


def test_draw_order_puts_visible_side_wheels_last_and_cabin_after_body():
    """카메라가 오른쪽 뒤 위에 있으면: 왼쪽(안 보이는 쪽) 바퀴, 몸통, 캐빈, 지붕, 오른쪽(보이는 쪽) 바퀴 순서."""
    m = m3.get_model("car", 0)
    verts, normals, centers = m3.place(m, (0.0, 0.0), 0.0, (4.5, 1.9, 1.5))
    cam = np.array([-8.0, -5.0, 4.0])
    visible = np.einsum("ij,ij->i", normals, cam - verts[m.faces[:, 0]]) > 0
    order = m3.draw_order(m, visible, centers, cam)
    roles = [("wheel_r" if centers[k][1] < 0 else "wheel_l") if m.parts[k]["wheel"] else m.parts[k]["role"]
             for k in order]
    body, cabin = roles.index("base"), roles.index("glass")
    assert body < cabin
    assert all(roles.index(r) < body for r in roles if r == "wheel_l")
    right = [i for i, r in enumerate(roles) if r == "wheel_r"]
    assert len(right) == 2 and min(right) > cabin


def test_blend_heading_wraps_the_short_way():
    assert m3.blend_heading(None, 1.0, 0.5) == pytest.approx(1.0)
    # 170도에서 -170도로: 340도를 돌지 않고 20도만 돈다(절반이면 180도)
    out = m3.blend_heading(math.radians(170), math.radians(-170), 0.5)
    assert abs(abs(out) - math.pi) < 1e-9


# ---------------------------------------------------------------------------
# 렌더러에 붙인 모양
# ---------------------------------------------------------------------------
def test_models_off_is_unchanged_default():
    """옵션을 끄면(기본) 예전 상자 그림과 화소 하나까지 같다."""
    grid = BevGrid()
    tr = demo_tracks(8, 1.0)
    a = Renderer3D(grid, View3DConfig()).render(tr)
    b = Renderer3D(grid, View3DConfig(models=False, lod_near_m=1.0, lod_far_m=2.0)).render(tr)
    assert View3DConfig().models is False
    assert np.array_equal(a, b)


def test_models_draw_and_differ_from_boxes():
    grid = BevGrid()
    tr = demo_tracks(8, 1.0)
    box = Renderer3D(grid, View3DConfig()).render(tr)
    r = Renderer3D(grid, View3DConfig(models=True))
    mod = r.render(tr)
    assert mod.shape == box.shape and (mod != box).any()
    assert sum(r.lod_counts) > 0


def test_model_heading_holds_when_slow():
    """빠르게 움직이면 방향을 갱신하고, 느려지면(min_speed 미만) 마지막 방향을 유지한다."""
    r = Renderer3D(BevGrid(), _plain(models=True, heading_alpha=1.0))
    r.render([_track(1, "car", 10.0, 0.0, (4.5, 1.9), vel=(0.0, 3.0))])
    assert r._headings[1] == pytest.approx(math.pi / 2)
    r.render([_track(1, "car", 10.0, 0.0, (4.5, 1.9), vel=(0.1, 0.0))], refresh_ground=False)
    assert r._headings[1] == pytest.approx(math.pi / 2)
    r.render([], refresh_ground=False)
    assert r._headings == {}  # 사라진 ID는 지운다


def test_rotated_model_footprint_turns():
    """옆으로 가는 차는 화면에서 세로(앞뒤)보다 가로 폭이 더 작아진다(상자는 늘 차축과 나란하다)."""
    grid = BevGrid()

    def width_px(vel):
        r = Renderer3D(grid, _plain(models=True, heading_alpha=1.0, model_alpha=1.0))
        empty = r.render([])
        img = r.render([_track(1, "car", 12.0, 0.0, (4.5, 1.9), vel=vel)], refresh_ground=False)
        cols = np.nonzero((img != empty).any(axis=2).any(axis=0))[0]
        return cols.max() - cols.min()

    assert width_px((0.0, 3.0)) > width_px((3.0, 0.0))  # 옆으로 가면 긴 쪽이 화면 가로로 눕는다


def test_far_model_falls_back_to_box():
    """lod_far보다 멀면 예전 상자와 같은 그림이 된다(세부 수준 2)."""
    grid = BevGrid()
    tr = [_track(1, "car", 20.0, 0.0, (4.5, 1.9))]
    box = Renderer3D(grid, _plain()).render(tr)
    r = Renderer3D(grid, _plain(models=True, lod_near_m=1.0, lod_far_m=2.0))
    assert np.array_equal(r.render(tr), box) and r.lod_counts == [0, 0, 1]


def test_ego_model_and_config_checks():
    grid = BevGrid()
    a = Renderer3D(grid, View3DConfig(show_grid=False, show_rings=False)).render([])
    b = Renderer3D(grid, View3DConfig(show_grid=False, show_rings=False, models=True)).render([])
    assert (a != b).any()  # 자차 모양이 바뀐다
    for bad in (dict(lod_near_m=30.0, lod_far_m=20.0), dict(heading_alpha=0.0), dict(model_alpha=1.5)):
        with pytest.raises(ValueError):
            View3DConfig(**bad).checked()


def test_scale_invariance_with_models():
    """모형 축척(0.1)에서도 같은 화면이 나온다(세부 수준 거리도 축척을 곱한다)."""
    tr1 = [_track(1, "truck", 14.0, 2.0, (8.0, 2.5), vel=(2.0, 1.0)), _track(2, "person", 6.0, -3.0, (0.6, 0.6))]
    tr2 = [dataclass_scaled(t, 0.1) for t in tr1]
    a = Renderer3D(BevGrid(), _plain(models=True)).render(tr1)
    b = Renderer3D(BevGrid(-1.5, 2.5, -1.2, 1.2, 0.005), _plain(models=True), scale=0.1).render(tr2)
    assert np.mean(np.abs(a.astype(int) - b.astype(int)) > 30) < 0.01


def dataclass_scaled(t: Track, s: float) -> Track:
    return Track(t.tid, t.label, t.xy * s, vel=t.vel * s, size=(t.size[0] * s, t.size[1] * s), min_speed=t.min_speed * s)


# ---------------------------------------------------------------------------
# 웹 화면: 순수 함수
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("addr,ok", [
    ("127.0.0.1", True), ("192.168.0.10", True), ("10.1.2.3", True), ("172.20.0.5", True),
    ("169.254.3.4", True), ("::1", True), ("::ffff:192.168.1.7", True), ("fd00::5", True), ("fe80::1%wlan0", True),
    ("8.8.8.8", False), ("172.32.0.1", False), ("2001:4860::8888", False), ("::ffff:8.8.8.8", False), ("bad", False),
])
def test_client_allowed(addr, ok):
    assert client_allowed(addr) is ok


def test_token_and_command_parsing():
    assert token_ok(None, None) and token_ok("", "x")
    assert token_ok("abc", "abc") and not token_ok("abc", "abd") and not token_ok("abc", None)
    assert parse_command(b'{"view": "3d"}', "application/json") == {"view": "3d"}
    assert parse_command(b"record=start") == {"record": "start"}
    for bad in (b'{"view": "side"}', b'{"path": "/etc"}', b"", b"[1]"):
        with pytest.raises(ValueError):
            parse_command(bad, "application/json")


def test_status_sampler_reads_and_tolerates_errors(tmp_path):
    def boom():
        raise RuntimeError("no device")

    s = StatusSampler({"soc": lambda: 55.04, "dxm1": boom, "hailo": lambda: None}, disk_path=str(tmp_path))
    snap = s.sample()
    assert snap["temps"] == {"soc": 55.0, "dxm1": None, "hailo": None}
    assert snap["disk_free_gb"] is not None and snap["thermal"] is None


# ---------------------------------------------------------------------------
# 웹 화면: 실제 서버(127.0.0.1, 빈 포트)
# ---------------------------------------------------------------------------
def _req(url, data=None, headers=None, method=None):
    r = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(r, timeout=5) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


@pytest.fixture
def web():
    ui = WebUI(0, bind="127.0.0.1", fps=50.0, width=320).start()
    yield ui
    ui.close()


def test_web_page_status_and_commands(web):
    base = f"http://127.0.0.1:{web.port}"
    code, body = _req(base + "/")
    assert code == 200 and b"stream.mjpg" in body
    assert b"http://" not in body and b"https://" not in body  # 차 안에서 인터넷 없이도 열리게 밖의 파일을 부르지 않는다
    web.update_status(fps=12.5, view="bev")
    code, body = _req(base + "/status")
    assert code == 200 and json.loads(body)["view"] == "bev"
    # X-RV 헤더 없는 명령은 거절(교차 사이트 요청 막기)
    code, _ = _req(base + "/cmd", b'{"view":"3d"}', {"Content-Type": "application/json"}, "POST")
    assert code == 403 and web.take_commands() == []
    code, _ = _req(base + "/cmd", b'{"view":"3d"}', {"Content-Type": "application/json", "X-RV": "1"}, "POST")
    assert code == 202
    code, _ = _req(base + "/cmd", b'{"view":"side"}', {"Content-Type": "application/json", "X-RV": "1"}, "POST")
    assert code == 400
    assert web.take_commands() == [{"view": "3d"}]
    assert _req(base + "/nothing")[0] == 404


def test_web_snapshot_and_stream(web):
    base = f"http://127.0.0.1:{web.port}"
    frame = np.full((540, 1280, 3), 80, np.uint8)
    web.publish(frame)
    assert web.stats["encoded"] == 0  # 보는 사람이 없으면 압축하지 않는다
    import threading

    got = {}

    def grab():
        got["snap"] = _req(base + "/snapshot.jpg")

    th = threading.Thread(target=grab)
    th.start()
    for _ in range(100):
        web.publish(frame)
        time.sleep(0.02)
        if not th.is_alive():
            break
    th.join(5)
    code, jpg = got["snap"]
    assert code == 200 and jpg[:2] == b"\xff\xd8"
    # 스트림: 첫 두 장을 읽는다
    resp = urllib.request.urlopen(base + "/stream.mjpg", timeout=5)
    assert resp.headers["Content-Type"].startswith("multipart/x-mixed-replace")
    buf = b""
    for _ in range(200):
        web.publish(frame)
        time.sleep(0.02)
        if buf.count(b"\xff\xd8") >= 2:
            break
        buf += resp.read1(65536) if hasattr(resp, "read1") else resp.read(4096)
    resp.close()
    assert buf.count(b"--rvframe") >= 2 and buf.count(b"\xff\xd8") >= 2
    assert web.stats["max_clients"] == 1


def test_web_token_required_when_set():
    ui = WebUI(0, bind="127.0.0.1", token="s3cret").start()
    try:
        base = f"http://127.0.0.1:{ui.port}"
        assert _req(base + "/status")[0] == 403
        assert _req(base + "/status?token=s3cret")[0] == 200
        assert _req(base + "/status", headers={"X-RV-Token": "s3cret"})[0] == 200
    finally:
        ui.close()


# ---------------------------------------------------------------------------
# 실행 스크립트와 파이프라인
# ---------------------------------------------------------------------------
def test_run_demo_options_default_off_and_parse():
    mod = _load_run_demo()
    ap = mod.build_parser()
    a = ap.parse_args([])
    assert a.web == 0 and not a.view3d_models and a.view3d_lod is None and a.view3d_test_tracks == 0
    c = mod.make_view3d_config(ap.parse_args(["--view3d-models", "--view3d-lod", "10,20"]), {})
    assert c.models and (c.lod_near_m, c.lod_far_m) == (10.0, 20.0)
    for bad in (["--view3d-lod", "10"], ["--view3d-lod", "30,20"]):
        with pytest.raises(SystemExit):
            mod.make_view3d_config(ap.parse_args(bad), {})


class _FakePipe:
    def __init__(self):
        self.view, self.fps = "bev", 12.0
        self.views = []

    def set_view(self, v):
        self.view = v
        self.views.append(v)


def test_web_control_applies_commands(tmp_path):
    mod = _load_run_demo()
    args = mod.build_parser().parse_args(["--web", "8080", "--web-record-dir", str(tmp_path / "v"),
                                          "--trigger-dir", str(tmp_path / "t")])
    pipe = _FakePipe()
    ctl = mod.WebControl(args, pipe, ["front", "rear"], 1.0)
    ctl.apply({"view": "3d"}, file_recording=False)
    assert pipe.view == "3d"
    ctl.apply({"view": "both"}, file_recording=True)  # 파일 녹화 중에는 거절
    assert pipe.view == "3d" and "녹화" in ctl.message
    ctl.apply({"record": "start"}, file_recording=False)
    assert ctl.recorder is not None and ctl.recorder.path.startswith(str(tmp_path / "v"))
    ctl.apply({"view": "bev"}, file_recording=False)  # 웹 녹화 중에도 거절
    assert pipe.view == "3d"
    ctl.recorder.submit(np.zeros((540, 960, 3), np.uint8))
    ctl.apply({"record": "stop"}, file_recording=False)
    assert ctl.recorder is None and ctl.record_stats[0]["written"] >= 1
    ctl.apply({"triggers": "on"}, file_recording=False)
    assert ctl.clipper is not None and ctl.id_watch is not None
    ctl.apply({"triggers": "off"}, file_recording=False)
    assert ctl.clipper is None and len(ctl.trigger_stats) == 1
    ctl.close()


def test_pipeline_set_view_creates_3d_lazily():
    from realityview.config import load_config
    from realityview.pipeline import RealityViewPipeline
    from realityview.sim import SimBackend, SimWorld

    cams, grid, _ = load_config(os.path.join(ROOT, "configs", "two_cam.yaml"))
    world = SimWorld(cams)
    pipe = RealityViewPipeline(cams, SimBackend(world), grid, view3d=View3DConfig(models=True))
    world.step(0.1)
    a = pipe.step(world.render(), 0.1)
    assert pipe.r3d is None and a.view3d is None
    pipe.set_view("3d")
    pipe.test_tracks_3d = demo_tracks(3, 1.0)
    world.step(0.1)
    b = pipe.step(world.render(), 0.1)
    assert b.view3d is not None and b.bev is None and pipe.r3d.cfg.models
    pipe.set_view("bev")
    world.step(0.1)
    c = pipe.step(world.render(), 0.1)
    assert c.view3d is None and c.dashboard.shape == a.dashboard.shape
    with pytest.raises(ValueError):
        pipe.set_view("side")
    pipe.close()
