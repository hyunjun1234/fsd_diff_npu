from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# 3D 화면에 그릴 저폴리 물체 모양(승용차, 트럭, 버스, 자전거, 오토바이, 사람, 자차).
#
# 모양 하나 = 부품 여러 개. 부품은 볼록한 다면체(상자, 위가 좁은 상자, 바퀴 기둥)라서
#   - 부품 안에서는 카메라를 향한 면만 칠하면 면끼리 겹치지 않고(뒷면 버리기),
#   - 부품 사이 순서만 정하면 된다(draw_order).
# 좌표는 물체 중심 바닥이 원점이고 x 앞, y 왼쪽, z 위(m)다. 모양은 클래스 기본 크기(NOMINAL)로 만들고
# 0~1로 나눠 두었다가, 그릴 때 트랙 크기(길이, 폭)와 클래스 높이를 곱해 늘린다.


# ---------------------------------------------------------------------------
# 기본 크기와 색
# ---------------------------------------------------------------------------
# 모양을 만든 기준 크기(길이, 폭, 높이 m). 길이와 폭은 bev.DEFAULT_SIZE, 높이는 render3d.CLASS_HEIGHT와 같다
NOMINAL = {
    "car": (4.5, 1.9, 1.5),
    "truck": (8.0, 2.5, 3.0),
    "bus": (11.0, 2.6, 3.2),
    "bicycle": (1.8, 0.6, 1.5),
    "motorcycle": (2.0, 0.8, 1.5),
    "person": (0.6, 0.6, 1.7),
}
MODEL_CLASSES = tuple(NOMINAL)

# 부품 역할별 색. "base"는 클래스 색(CLASS_COLOR)을 그대로 쓰라는 뜻이다
ROLE_COLOR = {
    "glass": (70, 62, 58),  # 창(캐빈 윗부분). 렌더러는 클래스 색을 어둡게 해서 쓰고, 이 값은 따로 정하지 않았을 때만 쓴다
    "wheel": (38, 38, 40),  # 바퀴
    "skin": (150, 175, 205),  # 사람 머리
    "dark": (70, 72, 76),  # 다리, 자전거 틀
}

# 빛 방향(차량 좌표, 단위 벡터): 가상 카메라 쪽(뒤 왼쪽 위)에서 비춘다. 면 밝기 = AMBIENT + DIFFUSE x max(0, 법선 . 빛)
# 가상 카메라가 자차 뒤에 있으므로 빛도 뒤에서 와야 화면에 보이는 면(뒷면, 윗면)이 밝게 나온다
LIGHT_DIR = np.array([-0.45, 0.5, 0.85]) / np.linalg.norm([-0.45, 0.5, 0.85])
AMBIENT = 0.45
DIFFUSE = 0.55

WHEEL_SIDES = 6  # 바퀴 기둥 옆면 수(가까운 세부 수준). 많을수록 둥글고 느리다


# ---------------------------------------------------------------------------
# 부품과 모양
# ---------------------------------------------------------------------------
@dataclass
class Part:
    """볼록 부품 하나. verts(N,3)와 면 목록(꼭짓점 번호 목록, 바깥에서 볼 때 반시계)."""

    verts: np.ndarray
    faces: list[list[int]]
    role: str = "base"  # 색 역할(ROLE_COLOR 키 또는 "base")
    stack: int = 0  # 그리는 층. 아래 부품(0)을 먼저, 그 위에 올린 부품(1, 2)을 나중에
    wheel: bool = False  # 바퀴면 바깥 면이 보이는지에 따라 몸통 앞이나 뒤에 그린다
    edges: bool = True  # 테두리 선을 그을지(바퀴는 지저분해져서 끈다)


@dataclass
class Model:
    """그리기 좋게 모든 부품을 한 배열에 모은 모양.

    verts: (V,3) 크기 1로 나눈 꼭짓점
    faces: (F,K) 면별 꼭짓점 번호. 꼭짓점이 K개보다 적은 면은 마지막 번호를 되풀이해 채운다
    face_n: (F,) 면별 실제 꼭짓점 수
    normals: (F,3) 크기 1로 나눈 좌표의 바깥 법선(늘릴 때 다시 계산한다)
    face_part: (F,) 면이 속한 부품 번호
    parts: 부품 정보 목록(역할, 층, 바퀴 여부, 테두리 여부, 부품 중심)
    """

    verts: np.ndarray
    faces: np.ndarray
    face_n: np.ndarray
    normals: np.ndarray
    face_part: np.ndarray
    parts: list[dict]


def _newell(p: np.ndarray) -> np.ndarray:
    """다각형 꼭짓점(N,3)의 법선(Newell 방법, 꼭짓점이 조금 어긋나도 안정적)."""
    q = np.roll(p, -1, axis=0)
    n = np.array([
        np.sum((p[:, 1] - q[:, 1]) * (p[:, 2] + q[:, 2])),
        np.sum((p[:, 2] - q[:, 2]) * (p[:, 0] + q[:, 0])),
        np.sum((p[:, 0] - q[:, 0]) * (p[:, 1] + q[:, 1])),
    ])
    return n / (np.linalg.norm(n) + 1e-12)


def _outward(verts: np.ndarray, faces: list[list[int]]) -> list[list[int]]:
    """볼록 부품의 면 순서를 법선이 부품 바깥을 향하도록 맞춘다(만들 때 순서를 헷갈려도 되게)."""
    c = verts.mean(axis=0)
    out = []
    for f in faces:
        p = verts[f]
        if float(_newell(p) @ (p.mean(axis=0) - c)) < 0:
            f = f[::-1]
        out.append(list(f))
    return out


# ---------------------------------------------------------------------------
# 부품 만들기(단위 m, 물체 중심 바닥 원점)
# ---------------------------------------------------------------------------
def box(x0, x1, y0, y1, z0, z1, top=None, **kw) -> Part:
    """상자. top=(위 x0, 위 x1, 위 y0, 위 y1)을 주면 윗면이 좁은 상자(캐빈, 앞유리 경사)."""
    tx0, tx1, ty0, ty1 = top if top is not None else (x0, x1, y0, y1)
    v = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [tx0, ty0, z1], [tx1, ty0, z1], [tx1, ty1, z1], [tx0, ty1, z1],
    ], float)
    faces = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    return Part(v, _outward(v, faces), **kw)


def wheel(cx, cy, r, width, sides=WHEEL_SIDES, **kw) -> Part:
    """축이 y 방향인 바퀴(다각기둥). 중심 높이는 반지름(바닥에 닿음)."""
    a = np.linspace(0.0, 2 * np.pi, sides, endpoint=False) + np.pi / sides
    ring = np.stack([cx + r * np.cos(a), r + r * np.sin(a)], axis=1)  # (x, z)
    y0, y1 = cy - width / 2, cy + width / 2
    v = np.vstack([np.c_[ring[:, 0], np.full(sides, y0), ring[:, 1]], np.c_[ring[:, 0], np.full(sides, y1), ring[:, 1]]])
    faces = [list(range(sides)), list(range(sides, 2 * sides))]
    faces += [[i, (i + 1) % sides, sides + (i + 1) % sides, sides + i] for i in range(sides)]
    kw.setdefault("role", "wheel")
    return Part(v, _outward(v, faces), wheel=True, edges=False, **kw)


# ---------------------------------------------------------------------------
# 클래스별 모양(세부 수준 0: 바퀴 모두, 1: 바퀴 없이 몸통만)
# ---------------------------------------------------------------------------
def _wheels(xs, half_w, r, width, sides) -> list[Part]:
    """앞뒤 축 x 위치마다 좌우 바퀴 두 개. 바깥 면이 몸통보다 조금 밖으로 나오게 둔다."""
    out = []
    for x in xs:
        for side in (1, -1):
            out.append(wheel(x, side * (half_w - width / 2 + 0.03), r, width, sides))
    return out


def car_parts(lod: int = 0) -> list[Part]:
    parts = [
        box(-2.25, 2.25, -0.9, 0.9, 0.22, 0.85, top=(-2.2, 2.1, -0.88, 0.88)),
        box(-1.5, 0.8, -0.82, 0.82, 0.85, 1.42, top=(-1.15, 0.2, -0.68, 0.68), role="glass", stack=1),
        box(-1.12, 0.17, -0.66, 0.66, 1.42, 1.47, stack=2),  # 지붕(차체 색)
    ]
    if lod == 0:
        parts += _wheels((-1.45, 1.4), 0.95, 0.34, 0.26, WHEEL_SIDES)
    return parts


def truck_parts(lod: int = 0) -> list[Part]:
    # 뒤쪽 긴 짐칸과 앞쪽 낮은 캐빈(앞유리 경사)
    parts = [
        box(-4.0, 2.1, -1.25, 1.25, 0.5, 3.0),
        box(2.2, 4.0, -1.2, 1.2, 0.5, 1.6),  # 캐빈 아래(차체 색)
        box(2.2, 4.0, -1.2, 1.2, 1.6, 2.6, top=(2.2, 3.65, -1.15, 1.15), role="glass", stack=1),  # 캐빈 창
    ]
    if lod == 0:
        parts += _wheels((-2.7, 3.0), 1.25, 0.5, 0.35, WHEEL_SIDES)
    return parts


def bus_parts(lod: int = 0) -> list[Part]:
    # 긴 차체와 앞쪽 경사진 앞유리 부분
    parts = [
        box(-5.5, 4.7, -1.3, 1.3, 0.35, 3.2),
        box(4.7, 5.5, -1.3, 1.3, 0.35, 3.0, top=(4.7, 5.25, -1.25, 1.25), role="glass"),
    ]
    if lod == 0:
        parts += _wheels((-3.6, 3.7), 1.3, 0.5, 0.35, WHEEL_SIDES)
    return parts


def _rider(x=-0.1) -> list[Part]:
    """자전거와 오토바이 위 사람(몸통과 머리)."""
    return [
        box(x - 0.2, x + 0.2, -0.2, 0.2, 0.8, 1.3, top=(x - 0.12, x + 0.18, -0.18, 0.18), stack=1),
        box(x - 0.02, x + 0.2, -0.11, 0.11, 1.3, 1.5, role="skin", stack=2),
    ]


def bicycle_parts(lod: int = 0) -> list[Part]:
    parts = [
        box(-0.5, 0.5, -0.05, 0.05, 0.45, 0.65, role="dark"),  # 얇은 틀
        box(0.45, 0.58, -0.25, 0.25, 0.85, 0.95, role="dark", stack=1),  # 핸들
    ] + _rider()
    if lod == 0:
        parts += [wheel(x, 0.0, 0.34, 0.07, WHEEL_SIDES) for x in (-0.55, 0.55)]
    return parts


def motorcycle_parts(lod: int = 0) -> list[Part]:
    parts = [
        box(-0.65, 0.6, -0.2, 0.2, 0.3, 0.75, top=(-0.6, 0.45, -0.17, 0.17)),  # 몸통(엔진, 연료통)
        box(0.55, 0.7, -0.35, 0.35, 0.85, 0.95, role="dark", stack=1),  # 핸들
    ] + _rider(-0.15)
    if lod == 0:
        parts += [wheel(x, 0.0, 0.32, 0.14, WHEEL_SIDES) for x in (-0.68, 0.7)]
    return parts


def person_parts(lod: int = 0) -> list[Part]:
    parts = [
        box(-0.1, 0.1, -0.22, 0.22, 0.85, 1.45, top=(-0.09, 0.09, -0.2, 0.2), stack=1),  # 몸통
        box(-0.1, 0.1, -0.1, 0.1, 1.48, 1.7, role="skin", stack=2),  # 머리
    ]
    if lod == 0:
        parts += [box(-0.08, 0.08, y0, y0 + 0.15, 0.0, 0.85, role="dark") for y0 in (0.02, -0.17)]  # 다리 두 개
    else:
        parts.append(box(-0.08, 0.08, -0.17, 0.17, 0.0, 0.85, role="dark"))  # 다리를 하나로
    return parts


PART_BUILDERS = {
    "car": car_parts,
    "truck": truck_parts,
    "bus": bus_parts,
    "bicycle": bicycle_parts,
    "motorcycle": motorcycle_parts,
    "person": person_parts,
}


# ---------------------------------------------------------------------------
# 부품 목록을 그리기용 배열로
# ---------------------------------------------------------------------------
def build_model(parts: list[Part], nominal: tuple[float, float, float]) -> Model:
    """부품들을 한 배열로 모으고 기준 크기로 나눈다(그릴 때 실제 크기를 곱하면 된다)."""
    size = np.asarray(nominal, float)
    verts, faces, face_n, normals, face_part, info = [], [], [], [], [], []
    base = 0
    kmax = max(len(f) for p in parts for f in p.faces)
    for k, p in enumerate(parts):
        v = p.verts / size
        outer = []  # 바퀴의 바깥 원판 면 번호(전체 면 목록 기준)
        if p.wheel:
            cy = float(v[:, 1].mean())
            for j in range(2):  # 원판은 바퀴 부품의 처음 두 면
                ny = _newell(v[p.faces[j]])[1]
                # 차체 바깥쪽을 향한 원판. 가운데 있는 바퀴(자전거, 오토바이)는 두 원판 모두 바깥이다
                if abs(cy) < 1e-6 or ny * cy > 0:
                    outer.append(len(faces) + j)
        for f in p.faces:
            idx = [base + i for i in f]
            faces.append(idx + [idx[-1]] * (kmax - len(idx)))
            face_n.append(len(f))
            normals.append(_newell(v[f]))
            face_part.append(k)
        info.append({"role": p.role, "stack": p.stack, "wheel": p.wheel, "edges": p.edges,
                     "center": v.mean(axis=0), "outer": outer})
        verts.append(v)
        base += len(v)
    return Model(np.vstack(verts), np.array(faces, np.int32), np.array(face_n, np.int32), np.array(normals),
                 np.array(face_part, np.int32), info)


_CACHE: dict[tuple[str, int], Model] = {}


def get_model(label: str, lod: int = 0) -> Model | None:
    """클래스와 세부 수준(0 또는 1)의 모양. 모양이 없는 클래스면 None(호출하는 쪽이 상자로 그린다)."""
    key = (label, min(int(lod), 1))
    if label not in PART_BUILDERS:
        return None
    if key not in _CACHE:
        _CACHE[key] = build_model(PART_BUILDERS[label](key[1]), NOMINAL[label])
    return _CACHE[key]


def ego_model() -> Model:
    """자차 모양(승용차와 같은 부품, 크기는 render.EGO_SIZE에 맞춰 그릴 때 늘린다)."""
    return get_model("car", 0)


# ---------------------------------------------------------------------------
# 늘리고 돌려서 차량 좌표로
# ---------------------------------------------------------------------------
def place(model: Model, center_xy, yaw: float, size_lwh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """모양을 크기(L, W, H)로 늘리고 yaw(rad, 차량 X축에서 왼쪽으로)만큼 돌려 center_xy에 놓는다.

    돌려주는 값: 꼭짓점(V,3), 면 법선(F,3, 단위 벡터), 부품 중심(P,3)
    - 법선은 늘린 비율의 역수를 곱해야 면에 수직으로 남는다(늘린 상자의 경사면).
    """
    s = np.asarray(size_lwh, float)
    c, sn = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
    off = np.array([center_xy[0], center_xy[1], 0.0])
    verts = (model.verts * s) @ R.T + off
    n = (model.normals / s) @ R.T
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    centers = (np.array([p["center"] for p in model.parts]) * s) @ R.T + off
    return verts, n, centers


def face_shades(normals: np.ndarray) -> np.ndarray:
    """면 밝기(0~1): 주변광 + 확산광(빛 방향과 법선의 내적, 음수는 0)."""
    return AMBIENT + DIFFUSE * np.clip(normals @ LIGHT_DIR, 0.0, None)


def draw_order(model: Model, visible: np.ndarray, centers: np.ndarray, cam_pos: np.ndarray) -> list[int]:
    """그릴 부품 순서(먼저 그릴 것부터).

    - 바퀴: 바깥 원판이 카메라를 향하면(보이는 쪽 바퀴) 몸통 위에 맨 나중에, 아니면 몸통보다 먼저 그린다.
      먼 쪽 바퀴는 안쪽 원판이 카메라를 향하므로 "원판 하나라도 보임"으로 판단하면 안 된다.
      부품 중심 거리만으로 정하면 보이는 쪽 앞바퀴가 몸통 중심보다 멀어서 몸통에 가려지기 때문이다.
    - 나머지: 층(stack)이 낮은 것부터, 같은 층은 카메라에서 먼 것부터(화가 알고리즘).
    """
    keys = []
    for k, p in enumerate(model.parts):
        mine = model.face_part == k
        if not np.any(visible & mine):
            continue
        d = float(np.linalg.norm(centers[k] - cam_pos))
        if p["wheel"]:
            layer = 99 if np.any(visible[p["outer"]]) else -1
        else:
            layer = p["stack"]
        keys.append((layer, -d, k))
    keys.sort()
    return [k for _, _, k in keys]


def lod_for(distance: float, near: float, far: float) -> int:
    """카메라와의 거리로 세부 수준을 고른다. 0: 바퀴까지 모두, 1: 바퀴 없이, 2: 예전 상자 하나."""
    if distance < near:
        return 0
    if distance < far:
        return 1
    return 2


def blend_heading(prev: float | None, new: float, alpha: float) -> float:
    """지난 방향에서 새 방향 쪽으로 alpha만큼 돈다(-pi~pi를 넘는 쪽으로 돌지 않게 차이를 감싼다)."""
    if prev is None:
        return float(new)
    d = (new - prev + math.pi) % (2 * math.pi) - math.pi
    out = prev + alpha * d
    return (out + math.pi) % (2 * math.pi) - math.pi
