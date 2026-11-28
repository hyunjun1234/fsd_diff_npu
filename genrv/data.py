"""샤드를 읽는 PyTorch 데이터셋.

여러 데이터셋의 샤드를 비율을 정해 섞어 읽는다. 각 항목은 "glob 패턴@비율" 형식이다.

    ds = ShardMix(["out/genrv/shards/nuscenes/train-*.tar@1", "out/genrv/shards/opendv/train-*.tar@2"],
                  mode="frames", size=(256, 512))

mode
    frames  프레임 한 장씩(카메라와 시간 무작위). 오토인코더(G2) 학습용. (3, H, W) float, -1~1
    clips   클립 하나(카메라 1대를 무작위로). (T, 3, H, W)와 메타. 교사(G4) 사전 학습용
"""
from __future__ import annotations

import glob
import os
import random
from typing import Iterator

import numpy as np

from .clipfmt import decode_jpeg, read_shard

try:
    import torch
    from torch.utils.data import IterableDataset, get_worker_info
except ImportError:  # pragma: no cover
    torch = None
    IterableDataset = object


def parse_mix(items: list[str]) -> list[tuple[list[str], float]]:
    out = []
    for it in items:
        pat, _, w = it.rpartition("@") if "@" in it else (it, "", "1")
        paths = sorted(glob.glob(pat))
        if not paths:
            raise FileNotFoundError(f"{pat} 에 맞는 샤드가 없습니다")
        out.append((paths, float(w)))
    return out


def _to_tensor(img: np.ndarray) -> "torch.Tensor":
    x = torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1]))  # BGR -> RGB
    return x.permute(2, 0, 1).float().div_(127.5).sub_(1.0)


class ShardMix(IterableDataset):
    def __init__(
        self,
        mix: list[str],
        mode: str = "frames",
        size: tuple[int, int] | None = None,
        shuffle_buffer: int = 512,
        seed: int = 0,
        loop: bool = True,
        frames_per_clip: int = 2,
    ):
        self.groups = parse_mix(mix)
        self.mode = mode
        self.size = size
        self.shuffle_buffer = shuffle_buffer
        self.seed = seed
        self.loop = loop
        self.frames_per_clip = frames_per_clip  # frames 모드에서 클립 하나에서 뽑을 장 수

    def _shards_for_me(self, paths: list[str]) -> list[str]:
        rank = int(os.environ.get("RANK", 0))
        world = int(os.environ.get("WORLD_SIZE", 1))
        wi = get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi else (0, 1)
        k, n = rank * nw + wid, world * nw
        mine = paths[k::n]
        return mine or paths  # 샤드가 작업자보다 적으면 모두 읽는다(중복 허용)

    def _items(self, paths: list[str], rng: random.Random) -> Iterator:
        while True:
            order = list(paths)
            rng.shuffle(order)
            for p in order:
                for meta, imgs in read_shard(p):
                    yield from self._expand(meta, imgs, rng)
            if not self.loop:
                return

    def _expand(self, meta: dict, imgs: dict, rng: random.Random) -> Iterator:
        T = len(meta["t_ns"])
        cams = meta["cameras"]
        if self.mode == "frames":
            for _ in range(self.frames_per_clip):
                cam, t = rng.choice(cams), rng.randrange(T)
                yield self._load(imgs[(cam, t)])
        elif self.mode == "clips":
            cam = rng.choice(cams)
            x = torch.stack([self._load(imgs[(cam, t)]) for t in range(T)])
            info = {"key": meta["key"], "dataset": meta["dataset"], "camera": cam}
            poses = meta.get("ego_poses")
            info["has_pose"] = poses is not None
            info["ego_poses"] = torch.tensor(poses, dtype=torch.float32) if poses is not None else torch.eye(4).repeat(T, 1, 1)
            yield x, info
        else:
            raise ValueError(self.mode)

    def _load(self, data: bytes) -> "torch.Tensor":
        img = decode_jpeg(data)
        if self.size and img.shape[:2] != tuple(self.size):
            import cv2

            img = cv2.resize(img, (self.size[1], self.size[0]), interpolation=cv2.INTER_AREA)
        return _to_tensor(img)

    def __iter__(self):
        wi = get_worker_info()
        rng = random.Random(self.seed + 1000 * int(os.environ.get("RANK", 0)) + (wi.id if wi else 0))
        gens = [self._items(self._shards_for_me(p), rng) for p, _ in self.groups]
        weights = [w for _, w in self.groups]
        alive = list(range(len(gens)))
        buf = []
        while alive:
            g = rng.choices(alive, weights=[weights[i] for i in alive])[0]
            try:
                item = next(gens[g])
            except StopIteration:
                alive.remove(g)
                continue
            if len(buf) < self.shuffle_buffer:
                buf.append(item)
                continue
            j = rng.randrange(len(buf))
            buf[j], item = item, buf[j]
            yield item
        rng.shuffle(buf)
        yield from buf
