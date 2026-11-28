"""G2 오토인코더 학습.

    python3 -m genrv.train_ae --out out/genrv/runs/ae_v1 \
        --train "out/genrv/shards/opendv/train-*.tar@2" --train "out/genrv/shards/nuscenes/train-*.tar@1" \
        --val "out/genrv/shards/nuscenes/val-*.tar" --size 256x512 --batch 32 --steps 200000

손실은 L1 + LPIPS(설치돼 있을 때, --lpips 비율) + 잠재 크기 규제입니다. bf16 자동 혼합 정밀도로 돌고,
--save-every 마다 last.pt 를, 검증 PSNR 이 가장 좋을 때 best.pt 를 씁니다. 같은 --out 으로 다시 실행하면
last.pt 에서 이어 합니다. 끝나면(또는 --export-only 로) 인코더와 디코더를 ONNX 로 내보냅니다.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .ae import AutoEncoder, n_params, psnr
from .data import ShardMix
from .prepare import parse_size


def make_lpips(device):
    try:
        import lpips  # pip install lpips (처음 실행할 때 VGG 가중치를 내려받음)
    except ImportError:
        print("lpips 가 없어 L1 손실만 씁니다(pip install lpips)", file=sys.stderr)
        return None
    m = lpips.LPIPS(net="vgg", verbose=False).to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


@torch.no_grad()
def evaluate(model, loader, device, n_batches: int, lp=None) -> dict:
    model.eval()
    ps, ls, n = 0.0, 0.0, 0
    for x in itertools.islice(loader, n_batches):
        x = x.to(device, non_blocking=True)
        y, _ = model(x)
        ps += float(psnr(y.float(), x))
        if lp is not None:
            ls += float(lp(y.float().clamp(-1, 1), x).mean())
        n += 1
    model.train()
    return {"psnr": ps / max(n, 1), "lpips": (ls / n) if (lp is not None and n) else None}


def export_onnx(model: AutoEncoder, size: tuple[int, int], out_dir: str) -> list[str]:
    model = model.float().cpu().eval()
    h, w = size
    paths = []
    x = torch.zeros(1, 3, h, w)
    z = torch.zeros(1, model.cfg["latent"], h // 8, w // 8)
    for name, mod, inp in (("encoder", model.encoder, x), ("decoder", model.decoder, z)):
        p = os.path.join(out_dir, f"{name}_{h}x{w}.onnx")
        torch.onnx.export(mod, inp, p, input_names=["input"], output_names=["output"], opset_version=17, dynamo=False)
        paths.append(p)
    return paths


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", action="append", default=[], help="glob@비율, 여러 번 가능")
    ap.add_argument("--val", action="append", default=[])
    ap.add_argument("--size", default="256x512")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--enc-ch", type=int, default=64)
    ap.add_argument("--dec-ch", type=int, default=64, help="파이용으로 줄이려면 32")
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--lpips", type=float, default=0.1, help="LPIPS 손실 비율(0 이면 안 씀)")
    ap.add_argument("--latent-reg", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-batches", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--compile", action="store_true", help="torch.compile 사용")
    ap.add_argument("--export-only", default=None, help="이 체크포인트를 ONNX 로만 내보내고 끝냄")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    size = parse_size(a.size)
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)

    if a.export_only:
        ck = torch.load(a.export_only, map_location="cpu")
        model = AutoEncoder(**ck["model_cfg"])
        model.load_state_dict(ck["model"])
        for p in export_onnx(model, size, a.out):
            print(f"ONNX: {p}")
        return 0
    if not a.train:
        ap.error("--train 이 필요합니다")

    device = torch.device(a.device)
    model = AutoEncoder(a.enc_ch, a.dec_ch, blocks=a.blocks).to(device)
    print(f"인코더 {n_params(model.encoder) / 1e6:.2f}M, 디코더 {n_params(model.decoder) / 1e6:.2f}M 파라미터")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.99), weight_decay=0.0)
    def lr_at(s: int) -> float:  # 워밍업 뒤 코사인으로 처음 값의 10%까지 줄인다
        warm = min(1.0, (s + 1) / a.warmup)
        cos = 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps))
        return warm * (0.1 + 0.9 * cos)

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    step, best = 0, -1.0
    last = os.path.join(a.out, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location="cpu")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step, best = ck["step"], ck.get("best", -1.0)
        print(f"{last} 에서 이어 합니다({step}단계)")
    with open(os.path.join(a.out, "args.json"), "w") as f:
        json.dump(vars(a), f, indent=1)

    ds = ShardMix(a.train, mode="frames", size=size, seed=a.seed + step)
    dl = DataLoader(ds, batch_size=a.batch, num_workers=a.workers, pin_memory=device.type == "cuda", drop_last=True, persistent_workers=a.workers > 0)
    vdl = None
    if a.val:
        vds = ShardMix(a.val, mode="frames", size=size, seed=1234, shuffle_buffer=64)
        vdl = DataLoader(vds, batch_size=a.batch, num_workers=min(4, a.workers))
    lp = make_lpips(device) if a.lpips > 0 else None
    fwd = torch.compile(model) if a.compile else model
    use_bf16 = device.type == "cuda" and not a.no_bf16

    log_path = os.path.join(a.out, "log.csv")
    new_log = not os.path.exists(log_path)
    logf = open(log_path, "a", newline="")
    log = csv.writer(logf)
    if new_log:
        log.writerow(["step", "loss", "l1", "lpips", "psnr", "val_psnr", "val_lpips", "lr", "img_per_s"])

    def save(path):
        torch.save({"model": model.state_dict(), "model_cfg": model.cfg, "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "best": best, "size": list(size)}, path + ".tmp")
        os.replace(path + ".tmp", path)

    model.train()
    t0, n_img = time.time(), 0
    it = iter(dl)
    while step < a.steps:
        x = next(it).to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            y, z = fwd(x)
        y = y.float()
        l1 = F.l1_loss(y, x)
        loss = l1 + a.latent_reg * z.float().pow(2).mean()
        lpv = torch.zeros((), device=device)
        if lp is not None:
            lpv = lp(y.clamp(-1, 1), x).mean()
            loss = loss + a.lpips * lpv
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1
        n_img += x.shape[0]

        val = {"psnr": None, "lpips": None}
        if vdl is not None and step % a.eval_every == 0:
            val = evaluate(model, vdl, device, a.eval_batches, lp)
            if val["psnr"] > best:
                best = val["psnr"]
                save(os.path.join(a.out, "best.pt"))
        if step % 100 == 0 or val["psnr"] is not None or step == a.steps:
            ips = n_img / (time.time() - t0)
            tr_psnr = float(psnr(y.detach(), x))
            log.writerow([step, f"{loss.item():.5f}", f"{l1.item():.5f}", f"{lpv.item():.5f}", f"{tr_psnr:.2f}", val["psnr"] and f"{val['psnr']:.2f}", val["lpips"] and f"{val['lpips']:.4f}", f"{sched.get_last_lr()[0]:.2e}", f"{ips:.1f}"])
            logf.flush()
            vs = f", 검증 PSNR {val['psnr']:.2f}" if val["psnr"] is not None else ""
            print(f"{step}/{a.steps} 손실 {loss.item():.4f} PSNR {tr_psnr:.2f}{vs}, 초당 {ips:.0f}장", flush=True)
            t0, n_img = time.time(), 0
        if step % a.save_every == 0 or step == a.steps:
            save(last)
    logf.close()
    final = os.path.join(a.out, "best.pt") if os.path.exists(os.path.join(a.out, "best.pt")) else last
    ck = torch.load(final, map_location="cpu")
    model.load_state_dict(ck["model"])
    for p in export_onnx(model, size, a.out):
        print(f"ONNX: {p}")
    for p in export_onnx(model, (size[0] // 2, size[1] // 2), a.out):  # 파이 첫 목표 해상도용
        print(f"ONNX: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
