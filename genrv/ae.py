"""작은 오토인코더(G2). 영상을 8배 줄인 4채널 잠재로 바꿨다가 되살린다.

구조는 TAESD(madebyollin/taesd)를 참고했다. 합성곱, ReLU, 최근접 업샘플링만 써서 Hailo 와 DEEPX 컴파일러가
받기 쉬운 연산으로 만든다. 디코더는 파이에서 돌 몫이라 채널 수(dec_ch)를 줄여 더 작게 만들 수 있다.

256x512 입력 -> 잠재 32x64x4, 128x256 입력 -> 잠재 16x32x4.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv(n_in: int, n_out: int, **kw) -> nn.Conv2d:
    return nn.Conv2d(n_in, n_out, 3, padding=1, **kw)


class Block(nn.Module):
    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        self.conv = nn.Sequential(conv(n_in, n_out), nn.ReLU(), conv(n_out, n_out), nn.ReLU(), conv(n_out, n_out))
        self.skip = nn.Conv2d(n_in, n_out, 1, bias=False) if n_in != n_out else nn.Identity()
        self.fuse = nn.ReLU()

    def forward(self, x):
        return self.fuse(self.conv(x) + self.skip(x))


class Encoder(nn.Module):
    def __init__(self, ch: int = 64, latent: int = 4, blocks: int = 3):
        super().__init__()
        layers = [conv(3, ch), Block(ch, ch)]
        for _ in range(3):  # 1/2 씩 세 번 = 1/8
            layers += [conv(ch, ch, stride=2, bias=False)] + [Block(ch, ch) for _ in range(blocks)]
        layers += [conv(ch, latent)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, ch: int = 64, latent: int = 4, blocks: int = 3):
        super().__init__()
        layers = [conv(latent, ch), nn.ReLU()]
        for _ in range(3):
            layers += [Block(ch, ch) for _ in range(blocks)] + [nn.Upsample(scale_factor=2, mode="nearest"), conv(ch, ch, bias=False)]
        layers += [Block(ch, ch), conv(ch, 3)]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        z = torch.tanh(z / 3) * 3  # 잠재 값의 범위를 묶어 INT8 양자화를 쉽게 한다
        return self.net(z)


class AutoEncoder(nn.Module):
    def __init__(self, enc_ch: int = 64, dec_ch: int = 64, latent: int = 4, blocks: int = 3):
        super().__init__()
        self.cfg = {"enc_ch": enc_ch, "dec_ch": dec_ch, "latent": latent, "blocks": blocks}
        self.encoder = Encoder(enc_ch, latent, blocks)
        self.decoder = Decoder(dec_ch, latent, blocks)

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def psnr(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """-1~1 영상 사이의 PSNR(dB), 배치 평균."""
    mse = F.mse_loss((x.clamp(-1, 1) + 1) / 2, (y + 1) / 2, reduction="none").flatten(1).mean(1)
    return (10 * torch.log10(1.0 / mse.clamp_min(1e-10))).mean()
