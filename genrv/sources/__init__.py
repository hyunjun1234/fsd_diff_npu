"""데이터셋별 변환기.

변환기 모듈마다 두 함수를 둔다.

    list_units(root, opts) -> list      처리 단위(장면, 로그, 영상 파일) 목록. 병렬 처리와 이어 하기의 단위다.
    clips(unit, cfg) -> Iterator[Clip]  단위 하나에서 공통 형식 클립을 만든다.

cfg 는 genrv.sources.Cfg 이다.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Cfg:
    size: tuple[int, int] = (256, 512)  # 출력 (H, W)
    fps: float = 5.0  # 클립 프레임 간격
    frames: int = 8  # 클립 길이 T
    stride: int | None = None  # 클립 시작 간격(프레임). None 이면 frames
    val_pct: float = 3.0  # 장면 해시로 val 에 보낼 비율(%)
    quality: int = 90  # JPEG 품질
    cameras: list[str] | None = None  # 쓸 카메라(데이터셋 고유 이름). None 이면 변환기 기본값
    opts: dict = field(default_factory=dict)  # 변환기별 추가 설정


SOURCES = ("comma2k19", "nuscenes", "av2", "waymo", "video", "own")


def get_source(name: str):
    if name == "comma2k19":
        from . import comma2k19 as m
    elif name == "nuscenes":
        from . import nuscenes as m
    elif name == "av2":
        from . import av2 as m
    elif name == "waymo":
        from . import waymo as m
    elif name == "video":
        from . import video as m
    elif name == "own":
        from . import own as m
    else:
        raise ValueError(f"모르는 데이터셋 {name!r}. 고를 수 있는 값: {', '.join(SOURCES)}")
    return m
