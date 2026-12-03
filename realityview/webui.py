from __future__ import annotations

import hmac
import ipaddress
import json
import queue
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

# 차 안에서 휴대폰 브라우저로 보는 작은 조작 화면(파이썬 표준 라이브러리 http.server만 쓴다).
#
# 주소
#   GET  /             조작 화면(HTML 한 장, 글꼴과 스크립트를 밖에서 받지 않는다)
#   GET  /stream.mjpg  대시보드 MJPEG 스트림(multipart/x-mixed-replace)
#   GET  /snapshot.jpg 대시보드 한 장
#   GET  /status       상태 JSON(FPS, 온도, 남은 저장 공간, 과열 단계, 녹화와 트리거 상태)
#   POST /cmd          버튼 명령. 본문 JSON 예: {"view": "3d"}, {"record": "start"}, {"triggers": "on"}
#
# 지키는 것
#   - 요청 처리 스레드는 파이프라인, 녹화기, 트리거를 직접 건드리지 않는다. 명령은 큐에 넣기만 하고
#     run_demo.py 메인 루프가 프레임마다 take_commands()로 꺼내 적용한다(과열 대응과 같은 방식).
#   - 메인 루프는 publish()로 대시보드를 넘기기만 한다. JPEG 압축은 별도 스레드가 하고,
#     보는 사람이 있을 때만, 초당 fps 번까지만 한다(아무도 안 보면 추가 비용이 거의 없다).
#   - 접속은 같은 네트워크(사설, 링크 로컬, 루프백 주소)만 받는다. 나머지는 403.
#   - 토큰을 쓰려면 실행 때 환경 변수로 준다(저장소에 넣지 않는다). 토큰이 있으면 ?token= 이나 X-RV-Token 헤더가 맞아야 한다.
#   - 명령은 POST이고 X-RV 헤더가 있어야 받는다. 다른 사이트의 페이지가 휴대폰 브라우저를 시켜
#     몰래 명령을 보내는 것(교차 사이트 요청)을 막는다. 사용자 정의 헤더는 브라우저가 사전 확인 없이 다른 출처로 보내지 않는다.

# 명령 이름 -> 받는 값. 이 밖의 값은 400으로 거절한다(파일 경로 같은 값은 받지 않는다)
COMMANDS = {
    "view": ("bev", "3d", "both"),
    "record": ("start", "stop"),
    "triggers": ("on", "off"),
}
BOUNDARY = "rvframe"


# ---------------------------------------------------------------------------
# 접속 허용 판단 (순수 함수)
# ---------------------------------------------------------------------------
def client_allowed(addr: str) -> bool:
    """같은 네트워크에서 온 접속인지. 루프백, 사설(10/8, 172.16/12, 192.168/16, fc00::/7), 링크 로컬만 허용한다.

    IPv6로 들어온 IPv4 주소(::ffff:192.168.0.5)는 IPv4로 바꿔 본다. 주소를 읽지 못하면 거절한다.
    """
    try:
        ip = ipaddress.ip_address(addr.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if ip.is_loopback or ip.is_link_local:
        return True
    # is_private에는 문서용, 예약 주소도 들어가므로 실제로 공유기가 나눠 주는 사설 대역만 따로 본다
    if isinstance(ip, ipaddress.IPv4Address):
        return any(ip in ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"))
    return ip in ipaddress.ip_network("fc00::/7")


def token_ok(expected: str | None, given: str | None) -> bool:
    """토큰을 정하지 않았으면 늘 통과. 정했으면 같은지(비교 시간이 값에 따라 달라지지 않게 hmac으로) 본다."""
    if not expected:
        return True
    return given is not None and hmac.compare_digest(expected.encode(), given.encode())


def parse_command(body: bytes, content_type: str = "") -> dict:
    """POST 본문(JSON 또는 a=b 형식)을 명령 사전으로. 모르는 이름이나 값이 있으면 ValueError."""
    text = body.decode("utf-8", "replace").strip()
    if "json" in content_type or text.startswith("{"):
        data = json.loads(text or "{}")
        if not isinstance(data, dict):
            raise ValueError("JSON 객체여야 합니다")
    else:
        data = {k: v[-1] for k, v in parse_qs(text).items()}
    if not data:
        raise ValueError("명령이 비었습니다")
    cmd = {}
    for k, v in data.items():
        if k not in COMMANDS or v not in COMMANDS[k]:
            raise ValueError(f"받지 않는 명령입니다: {k}={v}")
        cmd[k] = v
    return cmd


# ---------------------------------------------------------------------------
# 상태 읽기 스레드(온도, 남은 저장 공간)
# ---------------------------------------------------------------------------
class StatusSampler:
    """interval초마다 온도와 남은 저장 공간을 읽어 둔다. /status 요청은 읽어 둔 값만 돌려준다.

    readers: 이름 -> 온도(도) 함수. dxrt-cli는 프로세스를 띄우고 Hailo 온도는 장치를 같이 쓰므로
             요청마다 읽지 않고 이 스레드에서만 읽는다.
    state_fn: 과열 감시(--thermal)가 켜져 있으면 그 상태를 돌려주는 함수. 있으면 온도를 따로 읽지 않고 그 값을 쓴다
    """

    def __init__(self, readers: dict, interval: float = 5.0, disk_path: str = ".", state_fn=None):
        self.readers = dict(readers)
        self.interval = max(0.5, float(interval))
        self.disk_path = disk_path
        self.state_fn = state_fn
        self._lock = threading.Lock()
        self._snap: dict = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="web-status", daemon=True)

    def sample(self) -> dict:
        """한 번 읽는다. 읽기 실패는 None으로 남긴다(맥이나 장치가 없을 때)."""
        snap = {"temps": {}, "thermal": None, "disk_free_gb": None, "t": time.time()}
        st = self.state_fn() if self.state_fn is not None else None
        if st is not None:
            snap["temps"] = {k: (round(v, 1) if v is not None else None) for k, v in st.temps.items()}
            snap["thermal"] = st.name
        else:
            for name, fn in self.readers.items():
                try:
                    v = fn()
                except Exception:  # noqa: BLE001 - 온도 하나 못 읽어도 화면은 계속
                    v = None
                snap["temps"][name] = round(float(v), 1) if v is not None else None
        try:
            snap["disk_free_gb"] = round(shutil.disk_usage(self.disk_path).free / 1e9, 2)
        except OSError:
            pass
        with self._lock:
            self._snap = snap
        return snap

    def latest(self) -> dict:
        with self._lock:
            return dict(self._snap)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(self.interval)

    def start(self) -> "StatusSampler":
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        self._thread.join(2.0)


# ---------------------------------------------------------------------------
# 웹 화면 본체
# ---------------------------------------------------------------------------
class WebUI:
    """MJPEG 스트림, 상태, 버튼 명령을 내주는 작은 웹 서버.

    port: 0이면 빈 포트를 고른다(시험용). 실제 포트는 self.port
    fps: 스트림 최대 초당 장 수. width: 이 폭보다 크면 줄여서 보낸다. quality: JPEG 품질
    token: 정하면 모든 요청에 같은 토큰이 있어야 한다(실행 때 환경 변수에서 읽어 넘긴다)
    """

    def __init__(self, port: int, bind: str = "0.0.0.0", fps: float = 10.0, width: int = 960, quality: int = 70,
                 token: str | None = None, max_clients: int = 3, sampler: StatusSampler | None = None):
        self.fps = max(0.5, float(fps))
        self.width = int(width)
        self.quality = int(quality)
        self.token = token or None
        self.max_clients = max(1, int(max_clients))
        self.sampler = sampler
        self._cmds: queue.Queue = queue.Queue(maxsize=32)
        self._lock = threading.Condition()
        self._status: dict = {}  # 메인 루프가 update_status()로 넣는 값(FPS, 화면 종류, 녹화 등)
        self._pending: np.ndarray | None = None  # 압축할 대시보드 사본
        self._jpeg: bytes | None = None
        self._seq = 0  # 압축한 장 번호(스트림이 새 장을 기다릴 때 쓴다)
        self._next_due = 0.0
        self._snapshot_wait = 0.0  # 이 시각까지는 보는 사람이 없어도 압축한다(/snapshot.jpg 요청 뒤)
        self._stop = False
        self.clients = 0
        self.stats = {"encoded": 0, "sent": 0, "rejected": 0, "max_clients": 0, "commands": 0}
        self._encoder = threading.Thread(target=self._encode_loop, name="web-encode", daemon=True)
        self.httpd = _Server((bind, int(port)), _Handler)
        self.httpd.ui = self
        self.port = self.httpd.server_address[1]
        self._server_thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.5},
                                               name="web-http", daemon=True)

    # ---- 시작과 끝 --------------------------------------------------------
    def start(self) -> "WebUI":
        if self.sampler is not None:
            self.sampler.start()
        self._encoder.start()
        self._server_thread.start()
        return self

    def close(self) -> None:
        with self._lock:
            self._stop = True
            self._lock.notify_all()
        self.httpd.shutdown()
        self.httpd.server_close()
        self._encoder.join(2.0)
        if self.sampler is not None:
            self.sampler.close()

    # ---- 메인 루프 쪽 ------------------------------------------------------
    def publish(self, frame: np.ndarray) -> None:
        """대시보드를 넘긴다. 보는 사람이 없거나 다음 차례가 아니면 아무것도 하지 않는다(복사도 안 함)."""
        now = time.monotonic()
        with self._lock:
            want = self.clients > 0 or now < self._snapshot_wait
            if not want or now < self._next_due:
                return
            self._next_due = now + 1.0 / self.fps
            # 메인 루프가 다음 프레임에 같은 배열에 글자를 덧그릴 수 있어서 사본을 넘긴다
            self._pending = frame.copy()
            self._lock.notify_all()

    def update_status(self, **kw) -> None:
        with self._lock:
            self._status.update(kw)

    def take_commands(self) -> list[dict]:
        """쌓인 명령을 모두 꺼낸다(메인 루프가 프레임마다 부른다)."""
        out = []
        while True:
            try:
                out.append(self._cmds.get_nowait())
            except queue.Empty:
                return out

    # ---- 압축 스레드 -------------------------------------------------------
    def _encode_loop(self) -> None:
        while True:
            with self._lock:
                while self._pending is None and not self._stop:
                    self._lock.wait(1.0)
                if self._stop:
                    return
                frame, self._pending = self._pending, None
            h, w = frame.shape[:2]
            if w > self.width:
                frame = cv2.resize(frame, (self.width, int(round(h * self.width / w))), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            if not ok:
                continue
            with self._lock:
                self._jpeg = buf.tobytes()
                self._seq += 1
                self.stats["encoded"] += 1
                self._lock.notify_all()

    def wait_jpeg(self, after_seq: int, timeout: float) -> tuple[int, bytes | None]:
        """after_seq보다 새 장이 나올 때까지 기다린다. (장 번호, JPEG) 또는 시간이 지나면 (after_seq, None)."""
        deadline = time.monotonic() + timeout
        with self._lock:
            while self._seq <= after_seq and not self._stop:
                left = deadline - time.monotonic()
                if left <= 0:
                    return after_seq, None
                self._lock.wait(left)
            return self._seq, self._jpeg

    # ---- 요청 처리 쪽 ------------------------------------------------------
    def status(self) -> dict:
        with self._lock:
            st = dict(self._status)
            st["clients"] = self.clients
        if self.sampler is not None:
            st.update(self.sampler.latest())
        return st

    def push_command(self, cmd: dict) -> None:
        self._cmds.put_nowait(cmd)  # 가득 차면 queue.Full(요청 쪽에서 503으로 답한다)
        with self._lock:
            self.stats["commands"] += 1

    def client_enter(self) -> bool:
        with self._lock:
            if self.clients >= self.max_clients:
                return False
            self.clients += 1
            self.stats["max_clients"] = max(self.stats["max_clients"], self.clients)
            return True

    def client_leave(self) -> None:
        with self._lock:
            self.clients -= 1

    def want_snapshot(self) -> int:
        with self._lock:
            self._snapshot_wait = time.monotonic() + 3.0
            self._next_due = 0.0
            return self._seq

    @property
    def stopped(self) -> bool:
        return self._stop


class _Server(ThreadingHTTPServer):
    daemon_threads = True  # 스트림 연결이 남아 있어도 프로그램 종료를 막지 않는다
    allow_reuse_address = True  # 바로 다시 실행해도 포트가 "사용 중"으로 막히지 않게
    ui: WebUI


# ---------------------------------------------------------------------------
# 요청 처리
# ---------------------------------------------------------------------------
class _Handler(BaseHTTPRequestHandler):
    server_version = "RealityViewWeb/1"
    protocol_version = "HTTP/1.0"  # 스트림은 연결을 닫아 끝낸다

    def log_message(self, fmt, *args):  # 접속 기록(주소)을 화면과 로그에 남기지 않는다
        pass

    @property
    def ui(self) -> WebUI:
        return self.server.ui

    # ---- 공통 검사 ---------------------------------------------------------
    def _check(self) -> bool:
        if not client_allowed(self.client_address[0]):
            self.ui.stats["rejected"] += 1
            self._send(403, b"forbidden\n", "text/plain")
            return False
        q = parse_qs(urlparse(self.path).query)
        given = self.headers.get("X-RV-Token") or (q.get("token") or [None])[-1]
        if not token_ok(self.ui.token, given):
            self.ui.stats["rejected"] += 1
            self._send(403, b"token\n", "text/plain")
            return False
        return True

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj: dict) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    # ---- GET ----------------------------------------------------------------
    def do_GET(self):
        if not self._check():
            return
        path = urlparse(self.path).path
        if path == "/":
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        elif path == "/status":
            self._json(200, self.ui.status())
        elif path == "/snapshot.jpg":
            seq = self.ui.want_snapshot()
            _, jpg = self.ui.wait_jpeg(seq, 3.0)
            if jpg is None:
                self._send(503, b"no frame yet\n", "text/plain")
            else:
                self._send(200, jpg, "image/jpeg")
        elif path == "/stream.mjpg":
            self._stream()
        else:
            self._send(404, b"not found\n", "text/plain")

    def _stream(self) -> None:
        ui = self.ui
        if not ui.client_enter():
            self._send(503, b"too many viewers\n", "text/plain")
            return
        try:
            self.send_response(200)
            self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            seq = 0
            while not ui.stopped:
                seq, jpg = ui.wait_jpeg(seq, 2.0)
                if jpg is None:
                    continue  # 아직 새 장이 없다(메인 루프가 느리거나 막 시작함)
                self.wfile.write(f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpg)}\r\n\r\n".encode())
                self.wfile.write(jpg)
                self.wfile.write(b"\r\n")
                with ui._lock:
                    ui.stats["sent"] += 1
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
            pass  # 보는 사람이 창을 닫음
        finally:
            ui.client_leave()

    # ---- POST ---------------------------------------------------------------
    def do_POST(self):
        if not self._check():
            return
        if urlparse(self.path).path != "/cmd":
            self._send(404, b"not found\n", "text/plain")
            return
        if self.headers.get("X-RV") != "1":
            self._json(403, {"error": "X-RV 헤더가 필요합니다"})
            return
        n = min(int(self.headers.get("Content-Length") or 0), 4096)
        try:
            cmd = parse_command(self.rfile.read(n), self.headers.get("Content-Type", ""))
        except ValueError as e:
            self._json(400, {"error": str(e)})
            return
        try:
            self.ui.push_command(cmd)
        except queue.Full:
            self._json(503, {"error": "명령이 밀려 있습니다"})
            return
        self._json(202, {"queued": cmd})


# ---------------------------------------------------------------------------
# 조작 화면(HTML 한 장). 휴대폰 세로 화면에 맞춘 큰 버튼
# ---------------------------------------------------------------------------
PAGE = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reality View</title>
<style>
body{margin:0;background:#111;color:#ddd;font-family:sans-serif}
img{width:100%;display:block;background:#000}
.row{display:flex;gap:6px;padding:6px}
button{flex:1;padding:14px 4px;font-size:16px;border:0;border-radius:6px;background:#333;color:#eee}
button.on{background:#2a6;color:#fff}
#st{padding:6px 10px;font-size:15px;line-height:1.6}
.hot{color:#f80}
</style></head><body>
<img id="v" alt="stream">
<div class="row"><button data-k="view" data-v="bev">BEV</button><button data-k="view" data-v="3d">3D</button><button data-k="view" data-v="both">BOTH</button></div>
<div class="row"><button id="rec" data-k="record">REC</button><button id="trg" data-k="triggers">TRIGGER</button></div>
<div id="st">...</div>
<script>
const tok=new URLSearchParams(location.search).get('token')||'';
const q=tok?('?token='+encodeURIComponent(tok)):'';
document.getElementById('v').src='/stream.mjpg'+q;
let S={};
function send(k,v){fetch('/cmd'+q,{method:'POST',headers:{'Content-Type':'application/json','X-RV':'1','X-RV-Token':tok},body:JSON.stringify({[k]:v})}).then(r=>r.json()).then(()=>setTimeout(poll,400));}
document.querySelectorAll('button').forEach(b=>b.onclick=()=>{
  let k=b.dataset.k,v=b.dataset.v;
  if(k==='record')v=S.recording?'stop':'start';
  if(k==='triggers')v=S.triggers?'off':'on';
  send(k,v);});
function t(x){return x==null?'-':x.toFixed(1)+'C'}
function poll(){fetch('/status'+q).then(r=>r.json()).then(s=>{S=s;
  document.querySelectorAll('button[data-k=view]').forEach(b=>b.classList.toggle('on',b.dataset.v===s.view));
  document.getElementById('rec').classList.toggle('on',!!s.recording);
  document.getElementById('trg').classList.toggle('on',!!s.triggers);
  const T=s.temps||{};
  let h='FPS '+(s.fps==null?'-':s.fps.toFixed(1))+' / Hailo '+t(T.hailo)+' / DX-M1 '+t(T.dxm1)+' / SoC '+t(T.soc);
  h+='<br>free '+(s.disk_free_gb==null?'-':s.disk_free_gb+' GB');
  if(s.thermal)h+=' / <span class="'+(s.thermal==='normal'?'':'hot')+'">thermal '+s.thermal+'</span>';
  if(s.recording)h+='<br>REC '+(s.record_file||'');
  if(s.message)h+='<br>'+s.message;
  document.getElementById('st').innerHTML=h;}).catch(()=>{});}
poll();setInterval(poll,2000);
</script></body></html>
"""
