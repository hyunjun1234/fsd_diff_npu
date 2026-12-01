"""공통 클립 형식과 tar 샤드 읽기/쓰기.

샘플 하나는 "한 시간 구간(T프레임) x 카메라 여러 대"이다. tar 안에는 샘플마다 다음 파일이 이어서 들어간다.

    {key}.json                  메타데이터(아래 Clip.meta)
    {key}.{camera}.{t:02d}.jpg  카메라 camera 의 t번째 프레임(출력 크기로 줄이고 가운데를 자른 JPEG)

좌표 규칙
- 카메라 좌표는 OpenCV 규칙(x 오른쪽, y 아래, z 앞)으로 통일한다. 데이터셋마다 다르면 변환기에서 맞춘다.
- cam_to_ego 는 카메라 좌표 -> 그 데이터셋의 차량(ego) 좌표 4x4 행렬이다. 차량 좌표 규칙은 데이터셋마다 다르며
  meta["ego_frame"] 에 적는다(예: "flu" = x 앞, y 왼쪽, z 위).
- ego_poses 는 프레임마다 "첫 프레임 차량 좌표 <- 그 프레임 차량 좌표" 4x4 행렬이다(첫 프레임은 단위행렬).
- K 는 출력 크기(줄이고 자른 뒤) 기준 3x3 내부 행렬이다. 모르면 None.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tarfile
import time
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

try:  # cv2 는 영상 디코딩과 크기 조절에 쓴다. 메타데이터만 읽을 때는 없어도 된다.
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


# ---------------------------------------------------------------------------
# 데이터 구조
# ---------------------------------------------------------------------------
@dataclass
class Clip:
    dataset: str
    scene: str
    t_ns: list[int]  # 기준 카메라 프레임 시각(ns)
    cameras: list[str]
    frames: dict[str, list[bytes]]  # 카메라 -> T개의 JPEG 바이트(이미 출력 크기)
    size: tuple[int, int]  # (H, W)
    fps: float
    K: dict[str, list] | None = None  # 카메라 -> 3x3
    cam_to_ego: dict[str, list] | None = None  # 카메라 -> 4x4
    ego_poses: list | None = None  # T개의 4x4
    ego_frame: str | None = None
    extra: dict = field(default_factory=dict)
    split: str = "train"
    start_index: int = 0  # 장면 안에서 몇 번째 클립인지(키를 만들 때 씀)

    @property
    def key(self) -> str:
        return sanitize(f"{self.dataset}_{self.scene}_{self.start_index:06d}")

    def meta(self) -> dict:
        return {
            "key": self.key,
            "dataset": self.dataset,
            "scene": self.scene,
            "split": self.split,
            "t_ns": [int(t) for t in self.t_ns],
            "cameras": list(self.cameras),
            "size": list(self.size),
            "fps": float(self.fps),
            "K": self.K,
            "cam_to_ego": self.cam_to_ego,
            "ego_poses": self.ego_poses,
            "ego_frame": self.ego_frame,
            "extra": self.extra,
        }


def sanitize(s: str) -> str:
    """tar 안 파일 이름에 쓸 수 있게 영문, 숫자, - , _ 만 남긴다(점은 확장자 구분에 쓰므로 뺀다)."""
    return re.sub(r"[^A-Za-z0-9_-]+", "-", s).strip("-")


def split_of(scene: str, val_pct: float) -> str:
    """장면 이름의 해시로 train/val 을 정한다. 같은 장면은 언제 돌려도 같은 쪽에 간다."""
    h = int(hashlib.md5(scene.encode()).hexdigest()[:8], 16) % 10000
    return "val" if h < val_pct * 100 else "train"


# ---------------------------------------------------------------------------
# 영상 크기 조절
# ---------------------------------------------------------------------------
def cover_crop_params(src_hw: tuple[int, int], dst_hw: tuple[int, int]) -> tuple[float, int, int]:
    """원본을 dst 를 덮도록 같은 비율로 키우거나 줄인 뒤 가운데를 자를 때의 (배율, 자를 x, 자를 y)."""
    sh, sw = src_hw
    dh, dw = dst_hw
    s = max(dh / sh, dw / sw)
    nw, nh = int(round(sw * s)), int(round(sh * s))
    return s, (nw - dw) // 2, (nh - dh) // 2


def resize_cover(img: np.ndarray, dst_hw: tuple[int, int]) -> np.ndarray:
    s, ox, oy = cover_crop_params(img.shape[:2], dst_hw)
    nw, nh = int(round(img.shape[1] * s)), int(round(img.shape[0] * s))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    out = cv2.resize(img, (nw, nh), interpolation=interp)
    return out[oy : oy + dst_hw[0], ox : ox + dst_hw[1]]


def scale_K(K, src_hw: tuple[int, int], dst_hw: tuple[int, int]) -> list:
    """resize_cover 를 거친 영상에 맞게 내부 행렬을 고친다."""
    K = np.asarray(K, dtype=np.float64).copy()
    s, ox, oy = cover_crop_params(src_hw, dst_hw)
    K[0, 0] *= s
    K[1, 1] *= s
    K[0, 2] = K[0, 2] * s - ox
    K[1, 2] = K[1, 2] * s - oy
    return K.tolist()


def encode_jpeg(img: np.ndarray, quality: int = 90) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG 인코딩 실패")
    return buf.tobytes()


def decode_jpeg(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("JPEG 디코딩 실패")
    return img


def prepare_image(img_or_bytes, dst_hw: tuple[int, int], quality: int = 90) -> tuple[bytes, tuple[int, int]]:
    """원본(배열 또는 JPEG/PNG 바이트)을 출력 크기 JPEG 로 바꾼다. (바이트, 원본 HxW)를 돌려준다."""
    img = decode_jpeg(img_or_bytes) if isinstance(img_or_bytes, (bytes, bytearray)) else img_or_bytes
    return encode_jpeg(resize_cover(img, dst_hw), quality), img.shape[:2]


# ---------------------------------------------------------------------------
# 자세 계산
# ---------------------------------------------------------------------------
def quat_wxyz_to_R(q) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def make_T(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = np.asarray(R, dtype=np.float64)
    T[:3, 3] = np.asarray(t, dtype=np.float64)
    return T


def relative_poses(world_from_ego: list[np.ndarray]) -> list:
    """프레임별 world<-ego 행렬을 첫 프레임 기준 ego0<-ego_t 로 바꾼다."""
    inv0 = np.linalg.inv(world_from_ego[0])
    return [(inv0 @ T).tolist() for T in world_from_ego]


# 카메라 좌표 규칙 변환: OpenCV(x 오른쪽, y 아래, z 앞) -> 다른 규칙
# FLU 카메라(x 앞, y 왼쪽, z 위, Waymo 카메라 좌표): x_f = z_cv, y_l = -x_cv, z_u = -y_cv
R_FLU_FROM_CV = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float64)
# FRD 차량(x 앞, y 오른쪽, z 아래, comma 기기 좌표): x_f = z_cv, y_r = x_cv, z_d = y_cv
R_FRD_FROM_CV = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.float64)


# ---------------------------------------------------------------------------
# 프레임 고르기
# ---------------------------------------------------------------------------
def pick_clip_indices(t_ns: np.ndarray, fps: float, frames: int, stride: int | None = None) -> list[np.ndarray]:
    """오름차순 시각 배열에서 fps 간격으로 T프레임짜리 클립들의 원본 번호를 고른다.

    목표 시각마다 가장 가까운 원본 프레임을 쓰고, 그 차이가 목표 간격의 절반을 넘는 클립(프레임이 빠진 구간)은
    버린다. stride 는 클립 시작 사이 간격(목표 프레임 단위)이며 기본은 frames(겹치지 않음).
    """
    t_ns = np.asarray(t_ns, dtype=np.int64)
    if len(t_ns) == 0:
        return []
    stride = stride or frames
    period = 1e9 / fps
    targets = np.arange(t_ns[0], t_ns[-1] + 1, period)
    j = np.searchsorted(t_ns, targets)
    j = np.clip(j, 1, len(t_ns) - 1) if len(t_ns) > 1 else np.zeros_like(j)
    if len(t_ns) > 1:
        left, right = t_ns[j - 1], t_ns[j]
        j = np.where(np.abs(targets - left) <= np.abs(right - targets), j - 1, j)
    err = np.abs(t_ns[j] - targets)
    out = []
    for s in range(0, len(targets) - frames + 1, stride):
        idx = j[s : s + frames]
        if np.max(err[s : s + frames]) > period / 2 or len(np.unique(idx)) < frames:
            continue
        out.append(idx.astype(np.int64))
    return out


def nearest(t_ref: np.ndarray, t_other: np.ndarray) -> np.ndarray:
    """t_ref 각 시각에 가장 가까운 t_other 의 번호."""
    t_other = np.asarray(t_other, dtype=np.int64)
    j = np.searchsorted(t_other, t_ref)
    if len(t_other) == 1:
        return np.zeros(len(t_ref), dtype=np.int64)
    j = np.clip(j, 1, len(t_other) - 1)
    left, right = t_other[j - 1], t_other[j]
    return np.where(np.abs(t_ref - left) <= np.abs(right - t_ref), j - 1, j).astype(np.int64)


# ---------------------------------------------------------------------------
# tar 샤드
# ---------------------------------------------------------------------------
class ShardWriter:
    """샘플을 tar 샤드로 쓴다. max_samples 를 넘으면 다음 번호 샤드를 연다.

    쓰는 동안에는 .tar.part 로 두었다가 닫을 때 이름을 바꾼다(중간에 끊긴 샤드를 읽지 않게).
    """

    def __init__(self, out_dir: str, prefix: str, max_samples: int = 256):
        self.out_dir = out_dir
        self.prefix = prefix
        self.max_samples = max_samples
        self.n_shard = 0
        self.n_in_shard = 0
        self.total = 0
        self.paths: list[str] = []
        self._tar: tarfile.TarFile | None = None
        self._part = ""
        os.makedirs(out_dir, exist_ok=True)

    def _open(self) -> None:
        name = f"{self.prefix}-{self.n_shard:03d}.tar"
        self._final = os.path.join(self.out_dir, name)
        self._part = self._final + ".part"
        self._tar = tarfile.open(self._part, "w")
        self.n_in_shard = 0

    def _add(self, name: str, data: bytes) -> None:
        info = tarfile.TarInfo(name)
        info.size = len(data)
        info.mtime = int(time.time())
        self._tar.addfile(info, io.BytesIO(data))

    def write(self, clip: Clip) -> None:
        if self._tar is None:
            self._open()
        key = clip.key
        for cam in clip.cameras:
            if sanitize(cam) != cam:
                raise ValueError(f"카메라 이름 {cam!r} 에는 영문, 숫자, -, _ 만 쓸 수 있습니다")
            if len(clip.frames[cam]) != len(clip.t_ns):
                raise ValueError(f"{key}: 카메라 {cam} 프레임 수가 시각 수와 다릅니다")
        self._add(f"{key}.json", json.dumps(clip.meta()).encode())
        for cam in clip.cameras:
            for t, data in enumerate(clip.frames[cam]):
                self._add(f"{key}.{cam}.{t:02d}.jpg", data)
        self.n_in_shard += 1
        self.total += 1
        if self.n_in_shard >= self.max_samples:
            self._close_one()

    def _close_one(self) -> None:
        if self._tar is None:
            return
        self._tar.close()
        os.replace(self._part, self._final)
        self.paths.append(self._final)
        self._tar = None
        self.n_shard += 1

    def close(self) -> list[str]:
        self._close_one()
        return self.paths


def read_shard(path: str) -> Iterator[tuple[dict, dict[tuple[str, int], bytes]]]:
    """샤드 하나를 읽어 (메타, {(카메라, t): JPEG 바이트}) 를 차례로 돌려준다."""
    with tarfile.open(path, "r") as tar:
        meta = None
        imgs: dict[tuple[str, int], bytes] = {}
        for m in tar:
            if not m.isfile():
                continue
            data = tar.extractfile(m).read()
            if m.name.endswith(".json"):
                if meta is not None:
                    yield meta, imgs
                meta = json.loads(data)
                imgs = {}
            elif m.name.endswith(".jpg") and meta is not None:
                key, cam, t, _ = m.name.rsplit(".", 3)
                if key != meta["key"]:
                    raise ValueError(f"{path}: {m.name} 이 메타데이터 {meta['key']} 와 맞지 않습니다")
                imgs[(cam, int(t))] = data
        if meta is not None:
            yield meta, imgs
