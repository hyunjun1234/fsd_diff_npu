"""데이터셋 하나를 공통 클립 형식 샤드로 바꾼다.

예
    python3 -m genrv.prepare --source nuscenes --root /data/nuscenes --out out/genrv/shards/nuscenes --workers 16
    python3 -m genrv.prepare --source video --root /data/opendv/videos --out out/genrv/shards/opendv \
        --opt meta_json=/data/opendv/meta/OpenDV-YouTube.json --fps 2 --workers 32

처리 단위(장면, 로그, 영상)마다 샤드를 따로 쓰고, 끝난 단위는 _done/<번호>.json 표시를 남긴다. 중간에 멈춰도
같은 명령을 다시 실행하면 끝난 단위는 건너뛴다. 끝나면 manifest.json 에 단위별 클립 수와 시간을 모은다.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import traceback

from .clipfmt import ShardWriter, sanitize
from .sources import SOURCES, Cfg, get_source


def parse_size(s: str) -> tuple[int, int]:
    h, w = s.lower().split("x")
    return int(h), int(w)


def parse_opts(items: list[str]) -> dict:
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        if v.lower() in ("true", "false"):
            out[k] = v.lower() == "true"
        else:
            try:
                out[k] = float(v) if "." in v else int(v)
            except ValueError:
                out[k] = v
    return out


def _unit_label(unit) -> str:
    if isinstance(unit, (tuple, list)):
        unit = unit[-1]
    return sanitize(os.path.basename(os.path.normpath(str(unit))))[:60]


def run_unit(args) -> dict:
    source, i, unit, cfg, out_dir, max_samples = args
    done_path = os.path.join(out_dir, "_done", f"{i:06d}.json")
    if os.path.exists(done_path):
        with open(done_path) as f:
            return json.load(f)
    mod = get_source(source)
    writers: dict[str, ShardWriter] = {}
    n = {"train": 0, "val": 0}
    secs = {"train": 0.0, "val": 0.0}
    t0 = time.time()
    err = None
    try:
        for clip in mod.clips(unit, cfg):
            w = writers.get(clip.split)
            if w is None:
                w = writers[clip.split] = ShardWriter(out_dir, f"{clip.split}-{source}-{i:06d}", max_samples)
            w.write(clip)
            n[clip.split] = n.get(clip.split, 0) + 1
            secs[clip.split] = secs.get(clip.split, 0.0) + len(clip.t_ns) / clip.fps
    except Exception as e:  # 한 단위가 깨져도 전체는 계속한다
        err = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    shards = []
    for w in writers.values():
        shards += [os.path.basename(p) for p in w.close()]
    rec = {"index": i, "unit": _unit_label(unit), "clips": n, "seconds": secs, "shards": shards, "error": err, "took_s": time.time() - t0}
    if err is None:  # 실패한 단위는 표시를 남기지 않아 다음 실행에서 다시 한다
        os.makedirs(os.path.dirname(done_path), exist_ok=True)
        with open(done_path, "w") as f:
            json.dump(rec, f)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, choices=SOURCES)
    ap.add_argument("--root", required=True, help="데이터셋을 내려받은 폴더")
    ap.add_argument("--out", required=True, help="샤드를 쓸 폴더")
    ap.add_argument("--size", default="256x512", help="출력 HxW (기본 256x512)")
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--frames", type=int, default=8, help="클립 길이 T")
    ap.add_argument("--stride", type=int, default=None, help="클립 시작 간격(프레임). 기본은 --frames")
    ap.add_argument("--val-pct", type=float, default=3.0)
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--cameras", default=None, help="쉼표로 구분한 카메라 이름(데이터셋 고유 이름)")
    ap.add_argument("--opt", action="append", default=[], help="변환기별 설정 key=value (여러 번 가능)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--max-samples", type=int, default=256, help="샤드 하나에 넣을 클립 수")
    ap.add_argument("--limit", type=int, default=None, help="앞에서부터 이만큼의 단위만 처리(시험용)")
    a = ap.parse_args(argv)

    cfg = Cfg(
        size=parse_size(a.size),
        fps=a.fps,
        frames=a.frames,
        stride=a.stride,
        val_pct=a.val_pct,
        quality=a.quality,
        cameras=[c.strip() for c in a.cameras.split(",")] if a.cameras else None,
        opts=parse_opts(a.opt),
    )
    mod = get_source(a.source)
    units = mod.list_units(a.root, cfg.opts)
    if a.limit:
        units = units[: a.limit]
    if not units:
        print(f"{a.root} 에서 처리할 단위를 찾지 못했습니다", file=sys.stderr)
        return 1
    os.makedirs(a.out, exist_ok=True)
    print(f"{a.source}: 단위 {len(units)}개, 출력 {cfg.size[0]}x{cfg.size[1]}, {cfg.fps}fps, T={cfg.frames}, 작업자 {a.workers}")

    jobs = [(a.source, i, u, cfg, a.out, a.max_samples) for i, u in enumerate(units)]
    recs = []
    t0 = time.time()
    if a.workers <= 1:
        it = map(run_unit, jobs)
    else:
        pool = mp.get_context("fork").Pool(a.workers)
        it = pool.imap_unordered(run_unit, jobs)
    for k, rec in enumerate(it, 1):
        recs.append(rec)
        if k % 10 == 0 or k == len(jobs) or rec.get("error"):
            hrs = sum(sum(r["seconds"].values()) for r in recs) / 3600
            status = f" 오류: {rec['error']}" if rec.get("error") else ""
            print(f"[{k}/{len(jobs)}] {rec['unit']} 클립 {sum(rec['clips'].values())}, 누적 {hrs:.2f}시간, {time.time() - t0:.0f}초{status}", flush=True)
    if a.workers > 1:
        pool.close()
        pool.join()

    recs.sort(key=lambda r: r["index"])
    summary = {
        "source": a.source,
        "root": os.path.abspath(a.root),
        "cfg": {"size": list(cfg.size), "fps": cfg.fps, "frames": cfg.frames, "stride": cfg.stride, "val_pct": cfg.val_pct, "quality": cfg.quality, "cameras": cfg.cameras, "opts": cfg.opts},
        "units": len(recs),
        "failed": [r["unit"] for r in recs if r.get("error")],
        "clips": {s: sum(r["clips"].get(s, 0) for r in recs) for s in ("train", "val")},
        "hours": {s: round(sum(r["seconds"].get(s, 0.0) for r in recs) / 3600, 3) for s in ("train", "val")},
        "per_unit": recs,
    }
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"끝: train 클립 {summary['clips']['train']}({summary['hours']['train']}시간), val 클립 {summary['clips']['val']}({summary['hours']['val']}시간), 실패 {len(summary['failed'])}")
    return 0 if not summary["failed"] else 2


if __name__ == "__main__":
    sys.exit(main())
