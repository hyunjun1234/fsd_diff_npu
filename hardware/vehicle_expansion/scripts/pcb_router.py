# Simple grid maze router (A*, 8-direction, 2 signal layers F.Cu/B.Cu + through vias) for the VEB board.
# Written for this project (no external autorouter). Obstacles are rasterised on a 0.1 mm grid:
#   T[l] = 0 free, k = only net k copper (incl. clearance halo), 255 = blocked for everybody.
#   C[l] = net id of real copper (pad interior, track centreline, via), used as route targets.
import heapq, math
import numpy as np
import pcbnew

G = 0.1
CLR = 0.1          # DRC clearance
MARGIN = 0.035     # grid quantisation margin (worst-case track clearance 0.126 mm, via clearance 0.101 mm with VIA_ER)
VIA_ER = 2.0       # erosion radius (cells) of the free mask for a via centre
HV_EXTRA = 0.05    # extra clearance for the nets in Grid.hv (netclass Power, 0.15 mm)
W0 = 0.15          # default track width
VIA_D, VIA_H = 0.5, 0.3
EDGE = 0.3


def mm(v):
    return pcbnew.ToMM(v)


class Grid:
    def __init__(s, x0, y0, x1, y1):
        s.x0, s.y0 = x0, y0
        s.W = int(round((x1 - x0) / G)); s.H = int(round((y1 - y0) / G))
        s.T = np.zeros((2, s.H, s.W), np.uint8)
        s.C = np.zeros((2, s.H, s.W), np.uint8)
        s.PADV = np.zeros((s.H, s.W), bool)      # cells where a via would touch a pad (any net)
        s.OWN = np.zeros((2, 2, s.H, s.W), np.uint64)   # 128-bit mask per cell: router-made nets whose halo covers it (rip-up)
        s.rec = 0                                 # net id that _apply records into OWN (0 = off)
        s.hv = set()                              # net ids that need HV_EXTRA clearance
        s.xs = s.x0 + G * (np.arange(s.W) + 0.5)
        s.ys = s.y0 + G * (np.arange(s.H) + 0.5)
        s.R = CLR + W0 / 2 + MARGIN             # halo radius from copper edge
        s.e = 0
        r = s.R + EDGE - CLR
        n = int(math.ceil(r / G))
        s.T[:, :n, :] = 255; s.T[:, -n:, :] = 255; s.T[:, :, :n] = 255; s.T[:, :, -n:] = 255

    def cell(s, x, y):
        return int((x - s.x0) / G), int((y - s.y0) / G)

    def win(s, bx0, by0, bx1, by1):
        i0 = max(0, int((bx0 - s.x0) / G) - 1); i1 = min(s.W, int((bx1 - s.x0) / G) + 2)
        j0 = max(0, int((by0 - s.y0) / G) - 1); j1 = min(s.H, int((by1 - s.y0) / G) + 2)
        return i0, i1, j0, j1

    def _apply(s, layers, d, sl, k, cop):
        i0, i1, j0, j1 = sl
        m = d < s.R + (HV_EXTRA if k in s.hv else 0)
        for l in layers:
            sub = s.T[l, j0:j1, i0:i1]
            cur = sub[m]
            sub[m] = np.where((cur == 0) | (cur == k), k, 255) if k != 255 else 255
            if cop is not None and k != 255:
                s.C[l, j0:j1, i0:i1][d <= cop] = k
        if s.rec and k != 255:
            for l in layers:
                s.OWN[s.rec >> 6, l, j0:j1, i0:i1][m] |= np.uint64(1 << (s.rec & 63))

    def rect(s, layers, cx, cy, hw, hh, k, rr=0.0, padv=False):
        pad = s.R + 0.3
        sl = s.win(cx - hw - pad, cy - hh - pad, cx + hw + pad, cy + hh + pad)
        i0, i1, j0, j1 = sl
        X, Y = np.meshgrid(s.xs[i0:i1], s.ys[j0:j1])
        dx = np.maximum(np.abs(X - cx) - hw, 0); dy = np.maximum(np.abs(Y - cy) - hh, 0)
        d = np.hypot(dx, dy)
        s._apply(layers, d, sl, k, 0.0)
        if padv:
            s.PADV[j0:j1, i0:i1] |= d < VIA_D / 2 + CLR + MARGIN + (HV_EXTRA if k in s.hv else 0)

    def circle(s, layers, cx, cy, r, k, padv=False, cop=True):
        pad = s.R + 0.3
        sl = s.win(cx - r - pad, cy - r - pad, cx + r + pad, cy + r + pad)
        i0, i1, j0, j1 = sl
        X, Y = np.meshgrid(s.xs[i0:i1], s.ys[j0:j1])
        d = np.maximum(np.hypot(X - cx, Y - cy) - r, 0)
        s._apply(layers, d, sl, k, 0.0 if cop else None)
        if padv:
            s.PADV[j0:j1, i0:i1] |= d < VIA_D / 2 + CLR + MARGIN + (HV_EXTRA if k in s.hv else 0)

    def seg(s, layer, x1, y1, x2, y2, hw, k):
        pad = s.R + hw + 0.2
        sl = s.win(min(x1, x2) - pad, min(y1, y2) - pad, max(x1, x2) + pad, max(y1, y2) + pad)
        i0, i1, j0, j1 = sl
        X, Y = np.meshgrid(s.xs[i0:i1], s.ys[j0:j1])
        vx, vy = x2 - x1, y2 - y1
        L2 = vx * vx + vy * vy
        t = np.clip(((X - x1) * vx + (Y - y1) * vy) / L2, 0, 1) if L2 > 0 else np.zeros_like(X)
        d = np.maximum(np.hypot(X - x1 - t * vx, Y - y1 - t * vy) - hw, 0)
        s._apply([layer], d, sl, k, None)
        if k != 255:
            dc = np.hypot(X - x1 - t * vx, Y - y1 - t * vy)
            s.C[layer, j0:j1, i0:i1][dc <= G * 0.75] = k


LAYER = {pcbnew.F_Cu: 0, pcbnew.B_Cu: 1}


def add_pad(g, pad, k):
    layers = []
    th = pad.GetAttribute() in (pcbnew.PAD_ATTRIB_PTH, pcbnew.PAD_ATTRIB_NPTH)
    if th:
        layers = [0, 1]
    else:
        if pad.IsOnLayer(pcbnew.F_Cu): layers.append(0)
        if pad.IsOnLayer(pcbnew.B_Cu): layers.append(1)
    p = pad.GetPosition(); cx, cy = mm(p.x), mm(p.y)
    if pad.GetAttribute() == pcbnew.PAD_ATTRIB_NPTH and pad.GetSizeX() <= pad.GetDrillSizeX():
        g.circle([0, 1], cx, cy, mm(pad.GetDrillSizeX()) / 2 + 0.12, 255, padv=True)
        return
    bb = pad.GetBoundingBox()
    hw, hh = mm(bb.GetWidth()) / 2, mm(bb.GetHeight()) / 2
    if pad.GetShape() == pcbnew.PAD_SHAPE_CUSTOM:   # anchor is not the centre of the shape (H5/H6 solder ring)
        cx, cy = mm(bb.GetLeft() + bb.GetRight()) / 2, mm(bb.GetTop() + bb.GetBottom()) / 2
    if pad.GetShape() == pcbnew.PAD_SHAPE_CIRCLE:
        g.circle(layers, cx, cy, hw, k, padv=True)
    else:
        g.rect(layers, cx, cy, hw, hh, k, padv=True)
    if th and pad.GetDrillSizeX() > 0:   # hole blocks vias (hole-to-hole)
        g.circle([0, 1], cx, cy, mm(pad.GetDrillSizeX()) / 2 + 0.15, k, padv=True, cop=False)


def add_track(g, t, k):
    if t.GetClass() == 'PCB_VIA':
        p = t.GetPosition(); r = mm(t.GetWidth()) / 2
        g.circle([0, 1], mm(p.x), mm(p.y), r, k)
        g.PADV  # vias of other nets handled through T
        return
    l = t.GetLayer()
    if l not in LAYER:
        return
    a, b = t.GetStart(), t.GetEnd()
    g.seg(LAYER[l], mm(a.x), mm(a.y), mm(b.x), mm(b.y), mm(t.GetWidth()) / 2, k)


def erode(m, r):
    """Erode boolean mask (h,w) by disk of radius r cells."""
    if r <= 0:
        return m
    out = m.copy()
    ri = int(math.ceil(r))
    h, w = m.shape
    for dy in range(-ri, ri + 1):
        for dx in range(-ri, ri + 1):
            if dx * dx + dy * dy > r * r + 1e-9:
                continue
            sh = np.zeros_like(m)
            ys0, ys1 = max(0, dy), min(h, h + dy)
            xs0, xs1 = max(0, dx), min(w, w + dx)
            sh[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx] = m[ys0:ys1, xs0:xs1]
            # cells outside window treated as free (window has margin)
            out &= sh | _outside(h, w, dx, dy)
    return out


def _outside(h, w, dx, dy):
    o = np.zeros((h, w), bool)
    if dy > 0: o[h - dy:, :] = True
    if dy < 0: o[:-dy, :] = True
    if dx > 0: o[:, w - dx:] = True
    if dx < 0: o[:, :-dx] = True
    return o


DIRS = [(1, 0, 10), (-1, 0, 10), (0, 1, 10), (0, -1, 10), (1, 1, 14), (1, -1, 14), (-1, 1, 14), (-1, -1, 14)]


def astar(free, viaok, starts, target, hpts, wide=None, via_cost=80, max_exp=1500000, layer_cost=(0, 0),
          pen=None, vpen=None, soft_cost=600):
    """free: (2,h,w) bool; viaok (h,w) bool; starts: list of (l,x,y); target (2,h,w) bool.
    Returns list of (l,x,y) or None."""
    _, h, w = free.shape
    N = h * w
    fb = free.reshape(-1).tobytes()
    tb = target.reshape(-1).tobytes()
    vb = viaok.reshape(-1).tobytes()
    wb = wide.reshape(-1).tobytes() if wide is not None else None
    pb = pen.reshape(-1).tobytes() if pen is not None else None      # soft mode: cells occupied by rippable nets
    vpb = vpen.reshape(-1).tobytes() if vpen is not None else None
    hp = hpts[:6]

    def hfun(x, y):
        best = 1 << 30
        for (tx, ty) in hp:
            dx = abs(tx - x); dy = abs(ty - y)
            v = 10 * max(dx, dy) + 4 * min(dx, dy)
            if v < best: best = v
        return best if hp else 0
    g = {}
    par = {}
    pdir = {}
    pq = []
    for (l, x, y) in starts:
        idx = l * N + y * w + x
        if not fb[idx]:
            continue
        g[idx] = 0; par[idx] = -1; pdir[idx] = -1
        heapq.heappush(pq, (hfun(x, y), 0, idx))
    exp = 0
    while pq:
        f, gc, idx = heapq.heappop(pq)
        if gc > g.get(idx, 1 << 40):
            continue
        if tb[idx]:
            # reconstruct
            path = []
            while idx != -1:
                l, r = divmod(idx, N); y, x = divmod(r, w)
                path.append((l, x, y)); idx = par[idx]
            return path[::-1]
        exp += 1
        if exp > max_exp:
            return None
        l, r = divmod(idx, N); y, x = divmod(r, w)
        d0 = pdir[idx]
        for di, (dx, dy, c) in enumerate(DIRS):
            nx, ny = x + dx, y + dy
            if nx < 0 or ny < 0 or nx >= w or ny >= h:
                continue
            ni = l * N + ny * w + nx
            if not fb[ni]:
                continue
            nc = gc + c + layer_cost[l] + (3 if d0 != di and d0 >= 0 else 0)
            if wb is not None and not wb[ni]:
                nc += 25
            if pb is not None and pb[ni]:
                nc += soft_cost
            if nc < g.get(ni, 1 << 40):
                g[ni] = nc; par[ni] = idx; pdir[ni] = di
                heapq.heappush(pq, (nc + hfun(nx, ny), nc, ni))
        if vb[r]:
            ni = (1 - l) * N + r
            if fb[ni]:
                nc = gc + via_cost
                if vpb is not None and vpb[r]:
                    nc += 3 * soft_cost
                if pb is not None and pb[ni]:
                    nc += soft_cost
                if nc < g.get(ni, 1 << 40):
                    g[ni] = nc; par[ni] = idx; pdir[ni] = -1
                    heapq.heappush(pq, (nc + hfun(x, y), nc, ni))
    return None


def path_to_items(path, wideflags=None):
    """Convert cell path to list of ('seg', layer, [(x,y)...], wide) runs and ('via', x, y)."""
    out = []
    run = [path[0]]
    for p in path[1:]:
        if p[0] != run[-1][0]:
            out.append(('seg', run[-1][0], run)); out.append(('via', p[1], p[2]))
            run = [p]
        else:
            run.append(p)
    out.append(('seg', run[-1][0], run))
    return out


def simplify(pts):
    if len(pts) <= 2:
        return pts
    res = [pts[0]]
    for i in range(1, len(pts) - 1):
        a, b, c = res[-1], pts[i], pts[i + 1]
        d1 = (b[0] - a[0], b[1] - a[1]); d2 = (c[0] - b[0], c[1] - b[1])
        if d1[0] * d2[1] - d1[1] * d2[0] == 0 and d1[0] * d2[0] + d1[1] * d2[1] > 0:
            continue
        res.append(b)
    res.append(pts[-1])
    return res
