#!/usr/bin/env python3
"""Build the VEB 4-layer PCB from design.py (KiCad 7 pcbnew API).
Steps: placement -> P1 orientation check -> courtyard check -> locked high-speed routes (explicit coordinates)
-> GND / power-zone fanout vias -> grid maze router for the rest -> zones -> fill -> DRC report.
Usage: python3 scripts/build_pcb.py [--place-only]
"""
import os, sys, math, json, time, re
import numpy as np
import pcbnew
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import design as D
import pcb_router as R

ROOT = os.path.abspath(os.path.join(HERE, '..'))
KDIR = os.path.join(ROOT, 'kicad')
FAB = os.path.join(ROOT, 'fab')
OUT = os.path.join(KDIR, 'vehicle_expansion.kicad_pcb')
SYSLIB = '/usr/share/kicad/footprints'
BX0, BY0, BX1, BY1 = 131.0, 68.75, 253.0, 128.75
FM = pcbnew.FromMM

# ------------------------------------------------------------------ placement (x, y, rot) all F.Cu except P1
PL = {
    'J3': (153.0, 80.5, 90), 'H1': (144.75, 72.25, 0), 'H2': (144.75, 123.75, 0), 'H3': (248.0, 71.6, 0),
    'H4': (247.0, 125.9, 0), 'H5': (194.85, 80.5, 0), 'H6': (232.85, 80.5, 0),
    'U2': (196.0, 115.8, 0), 'J1': (241.5, 107.0, -90), 'J5': (240.5, 86.0, 90),
    'FID1': (133.5, 71.0, 0), 'FID2': (237.0, 71.0, 0), 'FID3': (139.5, 127.3, 0),
    # buck 15V -> 3V3_M2
    'U3': (155.0, 98.8, 0), 'L1': (164.0, 97.8, 90), 'C34': (159.6, 99.3, 90), 'C33': (159.6, 97.4, 90),
    'R30': (159.6, 95.2, 270), 'R31': (156.5, 103.3, 0), 'C30': (149.8, 98.2, 90), 'C31': (149.8, 103.2, 90),
    'C32': (153.2, 103.3, 0),
    'C35': (170.0, 93.4, 0), 'C36': (173.8, 93.4, 0), 'C37': (177.6, 93.4, 0), 'C38': (170.0, 96.0, 0),
    'C39': (174.0, 95.9, 0), 'R32': (177.3, 95.9, 0), 'D30': (180.5, 95.9, 0), 'R33': (159.5, 77.5, 90),
    'TP12': (184.6, 94.0, 0), 'TP11': (172.5, 100.0, 0),
    # 15V out
    'C5': (163.5, 111.0, 0), 'C6': (176.0, 99.5, 90), 'J2': (152.0, 125.0, 180),
    # CAN1 (MCP2518FD + TCAN)
    'U60': (152.0, 112.5, 0), 'C61': (152.0, 106.6, 0), 'R60': (150.0, 118.8, 0), 'R61': (152.5, 118.8, 0),
    'C60': (155.0, 118.8, 0), 'U50': (162.0, 120.0, 0), 'Y1': (168.2, 119.0, 0), 'C62': (168.2, 122.0, 0),
    'C50': (159.8, 124.2, 0), 'C51': (162.2, 124.2, 0), 'C52': (166.2, 123.9, 0),
    'R50': (159.6, 126.8, 0), 'R51': (163.0, 126.8, 0), 'JP1': (167.5, 126.6, 0),
    # IMU
    'U70': (190.0, 97.3, 0), 'C70': (190.0, 100.6, 0), 'C71': (193.5, 97.3, 90), 'R70': (186.0, 100.6, 0),
    'R71': (186.0, 101.8, 0),
    # GNSS
    'U80': (205.0, 97.2, 0), 'J4': (215.5, 100.0, 0), 'C83': (212.0, 100.5, 0), 'L80': (212.4, 98.6, 90),
    'R80': (215.5, 95.4, 0), 'C82': (212.5, 95.4, 90), 'C80': (197.0, 99.4, 90), 'C81': (197.0, 96.6, 90),
    'TP1': (197.0, 93.6, 0), 'TP2': (214.0, 93.0, 0),
    # USB
    'U91': (224.0, 90.3, 0), 'U92': (219.0, 94.5, 0), 'U90': (246.0, 93.8, 0), 'C91': (250.8, 92.0, 90),
    'C92': (250.8, 95.6, 90), 'C93': (242.6, 91.0, 0), 'C90': (241.2, 93.0, 90), 'R93': (240.2, 96.4, 0),
    'R90': (243.0, 96.4, 0), 'R91': (245.4, 96.4, 0), 'R92': (247.8, 96.4, 0), 'TP16': (251.5, 99.0, 0),
    # vehicle power input
    'F1': (241.0, 99.85, 180), 'Q1': (229.5, 100.0, 180), 'D1': (230.0, 94.2, 180), 'U1': (222.5, 99.5, 0),
    'C1': (222.5, 102.0, 0), 'C2': (223.6, 106.5, 90), 'C3': (223.6, 111.4, 90), 'D2': (227.6, 108.0, 90),
    'C4': (229.5, 123.0, 0), 'Q2': (224.0, 115.7, 0), 'R1': (228.0, 115.6, 0), 'D3': (232.2, 115.6, 0),
    'TP10': (227.6, 113.4, 0), 'D40': (233.0, 106.3, 0), 'D50': (233.0, 110.5, 0),
    # left column: CAN0, ignition / hold logic, LEDs, test points
    'U40': (135.5, 109.5, 0), 'C40': (133.0, 105.4, 0), 'C41': (136.5, 105.4, 0),
    'JP0': (133.5, 78.0, 90), 'R40': (133.0, 81.6, 0), 'R41': (133.0, 83.2, 0), 'C42': (133.0, 85.0, 0),
    'Q3': (133.0, 95.0, 0), 'Q4': (137.2, 95.0, 0), 'Q5': (133.0, 99.5, 0), 'R2': (137.0, 98.3, 0),
    'R3': (137.0, 100.0, 0), 'C7': (137.0, 101.3, 0), 'D4': (135.5, 103.0, 0),
    'R4': (133.0, 113.2, 0), 'R5': (136.5, 113.2, 0), 'R6': (136.5, 114.5, 0),
    'D6': (133.0, 116.5, 0), 'R8': (136.5, 116.5, 0), 'D5': (133.0, 118.5, 0), 'R7': (136.8, 118.5, 0),
    'C8': (133.0, 120.5, 0), 'C9': (136.8, 120.6, 0), 'TP13': (133.0, 123.0, 0), 'TP14': (136.5, 123.0, 0),
    'TP17': (133.0, 126.0, 0), 'TP15': (136.5, 126.0, 0),
}
P1_POS = (143.75, 98.75)

# L3 power regions (x0,y0,x1,y1); everything else on L3 is GND
REGIONS = {'3V3_M2': (147.8, 69.3, 186.0, 95.3), '15V': (147.8, 95.9, 176.5, 128.35),
           'VIN_P': (217.0, 96.7, 236.6, 128.35)}
FANOUT_NETS = {'GND'} | set(REGIONS)


def libpath(lib):
    return os.path.join(KDIR, 'VEB.pretty') if lib == 'VEB' else os.path.join(SYSLIB, lib + '.pretty')


def V2(x, y):
    return pcbnew.VECTOR2I(FM(x), FM(y))


def setup_board():
    b = pcbnew.BOARD()
    b.SetCopperLayerCount(4)
    ds = b.GetDesignSettings()
    ds.m_TrackMinWidth = FM(0.1); ds.m_MinClearance = FM(0.1)
    ds.m_ViasMinSize = FM(0.45); ds.m_MinThroughDrill = FM(0.3); ds.m_ViasMinAnnularWidth = FM(0.075)
    ds.m_CopperEdgeClearance = FM(0.3); ds.m_HoleToHoleMin = FM(0.25); ds.m_HoleClearance = FM(0.15)
    ds.m_MinSilkTextHeight = FM(0.6)
    nc = ds.m_NetSettings.m_DefaultNetClass
    nc.SetClearance(FM(0.1)); nc.SetTrackWidth(FM(0.15)); nc.SetViaDiameter(FM(0.5)); nc.SetViaDrill(FM(0.3))
    ds.SetCustomViaSize(True) if hasattr(ds, 'SetCustomViaSize') else None
    # outline
    pts = [(BX0, BY0), (BX1, BY0), (BX1, BY1), (BX0, BY1)]
    for i in range(4):
        s = pcbnew.PCB_SHAPE(b); s.SetShape(pcbnew.SHAPE_T_SEGMENT)
        s.SetStart(V2(*pts[i])); s.SetEnd(V2(*pts[(i + 1) % 4])); s.SetLayer(pcbnew.Edge_Cuts)
        s.SetWidth(FM(0.1)); b.Add(s)
    return b


def place(b):
    nets = {}
    def net(n):
        if n not in nets:
            ni = pcbnew.NETINFO_ITEM(b, n); b.Add(ni); nets[n] = ni
        return nets[n]
    fps = {}
    for p in D.P:
        lib, name = p['fp'].split(':')
        f = pcbnew.FootprintLoad(libpath(lib), name)
        assert f is not None, p['fp']
        f.SetFPID(pcbnew.LIB_ID(lib, name))
        f.SetReference(p['ref']); f.SetValue(p['value'])
        b.Add(f)
        ref = p['ref']
        if ref == 'P1':
            f.SetPosition(V2(*P1_POS)); f.Flip(f.GetPosition(), False); f.SetOrientationDegrees(90)
        else:
            assert ref in PL, 'no placement for ' + ref
            x, y, r = PL[ref]
            f.SetPosition(V2(x, y)); f.SetOrientationDegrees(r)
        if p['dnp']:
            try:
                f.SetAttributes(f.GetAttributes() | pcbnew.FP_EXCLUDE_FROM_BOM | pcbnew.FP_EXCLUDE_FROM_POS_FILES)
            except Exception:
                pass
        for pad in f.Pads():
            num = pad.GetNumber()
            if num in p['pins'] and p['pins'][num][0]:
                pad.SetNet(net(p['pins'][num][0]))
        fps[ref] = f
    return fps, nets


def check_p1(fps):
    f = fps['P1']; err = 0
    for pad in f.Pads():
        n = pad.GetNumber()
        if not n: continue
        n = int(n); k = (n - 1) // 2
        sx = 141.501 if n % 2 else 145.999; sy = 83.151 + 0.8 * k
        err = max(err, abs(R.mm(pad.GetPosition().x) - sx), abs(R.mm(pad.GetPosition().y) - sy))
    assert err < 0.01, 'P1 pad mismatch %.3f' % err
    return err


def courtyard_check(fps):
    boxes = []
    for ref, f in fps.items():
        for lay in (pcbnew.F_CrtYd, pcbnew.B_CrtYd):
            c = f.GetCourtyard(lay)
            if c.OutlineCount():
                bb = c.BBox()
                boxes.append((ref, lay, R.mm(bb.GetLeft()), R.mm(bb.GetTop()), R.mm(bb.GetRight()), R.mm(bb.GetBottom())))
    bad = []
    for i in range(len(boxes)):
        a = boxes[i]
        if a[2] < BX0 - 0.01 or a[3] < BY0 - 0.01 or a[4] > BX1 + 0.01 or a[5] > BY1 + 0.01:
            bad.append(('edge', a[0]))
        for j in range(i + 1, len(boxes)):
            c = boxes[j]
            if a[1] != c[1]: continue
            ox = min(a[4], c[4]) - max(a[2], c[2]); oy = min(a[5], c[5]) - max(a[3], c[3])
            if ox > 0.01 and oy > 0.01:
                bad.append((a[0], c[0], round(ox, 2), round(oy, 2)))
    return bad


# ------------------------------------------------------------------ explicit track helpers
LOCKED = []


def trk(b, netname, layer, pts, w, nets, lock=True):
    for a, c in zip(pts, pts[1:]):
        if abs(a[0] - c[0]) < 1e-6 and abs(a[1] - c[1]) < 1e-6: continue
        t = pcbnew.PCB_TRACK(b); t.SetStart(V2(*a)); t.SetEnd(V2(*c)); t.SetWidth(FM(w))
        t.SetLayer(layer); t.SetNet(nets[netname]); t.SetLocked(lock); b.Add(t)


def via(b, netname, x, y, nets, lock=False):
    v = pcbnew.PCB_VIA(b); v.SetPosition(V2(x, y)); v.SetWidth(FM(R.VIA_D)); v.SetDrill(FM(R.VIA_H))
    v.SetLayerPair(pcbnew.F_Cu, pcbnew.B_Cu); v.SetNet(nets[netname]); v.SetLocked(lock); b.Add(v)
    return v


def offset(pts, h):
    """Offset polyline to the LEFT of travel by h (KiCad y-down): left normal of (dx,dy) is (dy,-dx)."""
    out = []
    n = len(pts)
    for i in range(n):
        if i == 0:
            d = (pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]); L = math.hypot(*d); nv = (d[1] / L, -d[0] / L); k = 1
        elif i == n - 1:
            d = (pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]); L = math.hypot(*d); nv = (d[1] / L, -d[0] / L); k = 1
        else:
            d1 = (pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]); d2 = (pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
            L1, L2 = math.hypot(*d1), math.hypot(*d2)
            n1 = (d1[1] / L1, -d1[0] / L1); n2 = (d2[1] / L2, -d2[0] / L2)
            s = (n1[0] + n2[0], n1[1] + n2[1]); Ls = math.hypot(*s); nv = (s[0] / Ls, s[1] / Ls)
            k = 1 / (nv[0] * n1[0] + nv[1] * n1[1])
        out.append((pts[i][0] + nv[0] * h * k, pts[i][1] + nv[1] * h * k))
    return out


def plen(pts):
    return sum(math.hypot(c[0] - a[0], c[1] - a[1]) for a, c in zip(pts, pts[1:]))


def bump(pts, seg_i, extra, side, h=0.25, flat=0.3, gap=0.4):
    """Insert trapezoid bumps (45 deg flanks, height h) on segment seg_i, to the given side (+1 left, -1 right)."""
    a, c = pts[seg_i], pts[seg_i + 1]
    L = math.hypot(c[0] - a[0], c[1] - a[1]); u = ((c[0] - a[0]) / L, (c[1] - a[1]) / L)
    nl = (u[1], -u[0]); nv = (nl[0] * side, nl[1] * side)
    per = 2 * h * (math.sqrt(2) - 1)           # extra length per bump
    nb = int(math.ceil(extra / per - 1e-9))
    if nb == 0: return pts, 0
    hh = h * extra / (nb * per)                 # scale height so the sum is exact
    hh = min(hh, h)
    per2 = 2 * hh * (math.sqrt(2) - 1)
    hh2 = extra / (nb * 2 * (math.sqrt(2) - 1))
    unit = 2 * hh2 + flat + gap
    assert nb * unit + gap < L, ('bump does not fit', L, nb, unit)
    s0 = (L - nb * unit + gap) / 2
    new = [a]
    for i in range(nb):
        t = s0 + i * unit
        for (dt, dn) in ((0, 0), (hh2, hh2), (hh2 + flat, hh2), (2 * hh2 + flat, 0)):
            q = t + dt
            new.append((a[0] + u[0] * q + nv[0] * dn, a[1] + u[1] * q + nv[1] * dn))
    new.append(c)
    return pts[:seg_i] + new + pts[seg_i + 2:], nb


def m2pad(n):
    lx = (-9.25 + 0.25 * (n - 1)) if n % 2 else (-9.0 + 0.25 * (n - 2))
    return (153.0 + (-3.775 if n % 2 else 3.773), 80.5 - lx)


def p1pad(n):
    k = (n - 1) // 2
    return (141.501 if n % 2 else 145.999, 83.151 + 0.8 * k)


def build_pair(spec):
    """Return P and N F.Cu point lists from a spec of parts."""
    P, N = [spec['pv']], [spec['nv']]
    for part in spec['parts']:
        if part[0] == 'C':
            h = spec['h']
            P += offset(part[1], h * spec['ps']); N += offset(part[1], -h * spec['ps'])
        else:
            P += part[1]; N += part[2]
    return P, N


def m2end(yc, x0=147.5):
    """Tail from the end of the offset (x0) to M.2 pads: converge to the 0.5 mm pad pitch."""
    return [(147.8, yc - 0.25), (149.225, yc - 0.25)], [(147.8, yc + 0.25), (149.225, yc + 0.25)]


def hs_specs():
    S = []
    hp, hu = 0.22, 0.205
    def mk(name, p, n, h, w, pv, nv, parts, ps=+1, segs=None):
        S.append(dict(name=name, P=p, N=n, h=h, w=w, pv=pv, nv=nv, parts=parts, ps=ps, segs=segs))
    # TX1: odd row pins 3 (N) / 5 (P); heading north first (P left/west).
    e = m2end(81.0)
    mk('PCIE2_TX1', 'PCIE2_TX1_P', 'PCIE2_TX1_N', hp, 0.29, (142.9, 84.751), (144.0, 83.951),
       [('X', [(142.9, 83.8)], [(144.0, 83.8)]), ('C', [(143.45, 83.47), (143.45, 79.9), (146.3, 79.9), (147.4, 81.0), (147.5, 81.0)]),
        ('X', e[0], e[1])], segs='V')
    S[-1]['bh'] = 0.4
    e = m2end(82.5)
    mk('PCIE2_RX1', 'PCIE2_RX1_P', 'PCIE2_RX1_N', hp, 0.29, (146.95, 85.551), (148.05, 85.07),
       [('X', [(147.005, 85.45)], [(147.445, 84.465)]), ('C', [(147.225, 84.0), (147.225, 82.5), (147.5, 82.5)]),
        ('X', e[0], e[1])])
    e = m2end(78.0)
    mk('PCIE2_TX0', 'PCIE2_TX0_P', 'PCIE2_TX0_N', hp, 0.29, (140.2, 87.151), (140.2, 86.351),
       [('C', [(139.8, 86.75), (137.4, 86.75), (137.4, 77.5), (146.3, 77.5), (146.8, 78.0), (147.5, 78.0)]),
        ('X', e[0], e[1])])
    e = m2end(79.5)
    mk('PCIE2_RX0', 'PCIE2_RX0_P', 'PCIE2_RX0_N', hp, 0.29, (147.3, 87.951), (147.3, 87.151),
       [('C', [(147.0, 87.55), (143.5, 87.55), (143.5, 85.55), (138.8, 85.55), (138.8, 78.7), (146.3, 78.7),
               (147.1, 79.5), (147.5, 79.5)]), ('X', e[0], e[1])])
    e = m2end(76.5)
    mk('PCIE2_CLK', 'PCIE2_CLK_P', 'PCIE2_CLK_N', hp, 0.29, (140.2, 89.551), (140.2, 88.751),
       [('C', [(139.8, 89.15), (136.0, 89.15), (136.0, 76.3), (146.3, 76.3), (146.5, 76.5), (147.5, 76.5)]),
        ('X', e[0], e[1])])
    # USB3 RX: even row pins 24 (N) / 26 (P) -> U91 pads 1/10 (N) 2/9 (P) -> J5 5 (N) / 6 (P)
    mk('USBSS_RX', 'USBSS_RX_P', 'USBSS_RX_N', hu, 0.26, (147.3, 92.751), (147.3, 91.951),
       [('C', [(147.6, 92.35), (159.4, 92.35), (159.4, 89.55), (222.9, 89.55)]),
        ('X', [(223.61, 89.8), (224.39, 89.8)], [(223.61, 89.3), (224.39, 89.3)]),
        ('C', [(225.1, 89.55), (237.15, 89.55), (237.15, 81.2)]),
        ('X', [(238.055, 80.5), (239.0, 80.5)], [(236.945, 79.2), (237.645, 78.5), (239.0, 78.5)])], ps=-1)
    # USB3 TX: odd row pins 21 (N) / 23 (P) -> U91 4/7 (N) 5/6 (P) -> J5 8 (N) / 9 (P)
    mk('USBSS_TX', 'USBSS_TX_P', 'USBSS_TX_N', hu, 0.26, (140.2, 91.951), (140.2, 91.151),
       [('C', [(140.6, 91.55), (143.0, 91.55), (143.0, 93.75), (160.6, 93.75), (160.6, 91.05), (222.9, 91.05)]),
        ('X', [(223.61, 91.3), (224.39, 91.3)], [(223.61, 90.8), (224.39, 90.8)]),
        ('C', [(225.1, 91.05), (238.05, 91.05), (238.05, 87.25)]),
        ('X', [(239.0, 86.5)], [(237.845, 85.655), (239.0, 84.5)])], ps=-1)
    return S


P1PIN = {'PCIE2_TX1_N': 3, 'PCIE2_TX1_P': 5, 'PCIE2_RX1_N': 6, 'PCIE2_RX1_P': 8, 'PCIE2_TX0_N': 9, 'PCIE2_TX0_P': 11,
         'PCIE2_RX0_N': 12, 'PCIE2_RX0_P': 14, 'PCIE2_CLK_N': 15, 'PCIE2_CLK_P': 17, 'USBSS_TX_N': 21,
         'USBSS_TX_P': 23, 'USBSS_RX_N': 24, 'USBSS_RX_P': 26}
BH, BF, BG = 0.3, 0.3, 0.3     # bump height, flat top, gap


def tune(pts, extra, side, segs=None, BH=BH):
    """Add 45-degree trapezoid bumps (height <= BH) on the longest straight segments until the length grows by extra."""
    per = 2 * BH * (math.sqrt(2) - 1)
    nb = int(math.ceil(extra / per - 1e-9))
    unit = 2 * BH + BF + BG
    cand = []
    for i in range(len(pts) - 1):
        a, c = pts[i], pts[i + 1]
        L = math.hypot(c[0] - a[0], c[1] - a[1])
        if segs == 'V' and abs(c[0] - a[0]) > 1e-6: continue
        if abs(c[0] - a[0]) > 1e-6 and abs(c[1] - a[1]) > 1e-6: continue   # only axis-aligned runs
        cand.append((L, i))
    cand.sort(reverse=True)
    alloc = {}
    left = nb
    for L, i in cand:
        fit = int((L - BG - 0.2) // unit)
        if fit <= 0 or left <= 0: continue
        alloc[i] = min(fit, left); left -= alloc[i]
    assert left == 0, ('tuning does not fit', extra, nb, cand[:3])
    ex_each = extra / nb
    for i in sorted(alloc, reverse=True):
        pts, _ = bump(pts, i, ex_each * alloc[i], side, h=BH, flat=BF, gap=BG)
    return pts



def route_hs(b, nets, report):
    for s in hs_specs():
        P, N = build_pair(s)
        sp, sn = [p1pad(P1PIN[s['P']]), s['pv']], [p1pad(P1PIN[s['N']]), s['nv']]
        lp = plen(P) + plen(sp); ln = plen(N) + plen(sn)
        # length match: bump the shorter trace on its longest straight segment, away from the partner
        d = lp - ln
        if abs(d) > 0.02:
            pts = N if d > 0 else P
            side = (-s['ps']) if d > 0 else s['ps']
            pts = tune(pts, abs(d), side, s['segs'], s.get('bh', BH))
            if d > 0: N = pts
            else: P = pts
        lp = plen(P) + plen(sp); ln = plen(N) + plen(sn)
        vias = 2
        report.append((s['name'], round(lp, 3), round(ln, 3), round(lp - ln, 3), vias // 2, vias // 2))
        for nm, pts, stub, v in ((s['P'], P, sp, s['pv']), (s['N'], N, sn, s['nv'])):
            trk(b, nm, pcbnew.B_Cu, stub, s['w'], nets)
            via(b, nm, v[0], v[1], nets, lock=True)
            trk(b, nm, pcbnew.F_Cu, pts, s['w'], nets)


# ------------------------------------------------------------------ grid building
def build_grid(b, netid):
    g = R.Grid(BX0, BY0, BX1, BY1)
    for f in b.GetFootprints():
        for pad in f.Pads():
            n = pad.GetNetname()
            R.add_pad(g, pad, netid.get(n, 255) if n else 255)
    for f in b.GetFootprints():
        for z in f.Zones():
            if z.GetIsRuleArea():
                bb = z.GetBoundingBox()
                x0, y0, x1, y1 = R.mm(bb.GetLeft()), R.mm(bb.GetTop()), R.mm(bb.GetRight()), R.mm(bb.GetBottom())
                g.rect([0, 1], (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2, 255, padv=True)
    for t in b.GetTracks():
        R.add_track(g, t, netid.get(t.GetNetname(), 255))
        if t.GetClass() == 'PCB_VIA':
            viakeep(g, R.mm(t.GetPosition().x), R.mm(t.GetPosition().y))
    return g


def region_mask(g, name):
    x0, y0, x1, y1 = REGIONS[name]
    m = np.zeros((g.H, g.W), bool)
    i0, i1, j0, j1 = int((x0 + 0.4 - g.x0) / R.G), int((x1 - 0.4 - g.x0) / R.G), int((y0 + 0.4 - g.y0) / R.G), int((y1 - 0.4 - g.y0) / R.G)
    m[j0:j1, i0:i1] = True
    return m


def pad_cells(g, pad, i0, j0, h, w):
    bb = pad.GetBoundingBox()
    cx, cy = R.mm(pad.GetPosition().x), R.mm(pad.GetPosition().y)
    hw, hh = R.mm(bb.GetWidth()) / 2 - 0.02, R.mm(bb.GetHeight()) / 2 - 0.02
    if pad.GetShape() == pcbnew.PAD_SHAPE_CIRCLE:
        hw = hh = hw / math.sqrt(2)
    xa, xb = int(math.ceil((cx - hw - g.x0) / R.G - 0.5)), int(math.floor((cx + hw - g.x0) / R.G - 0.5))
    ya, yb = int(math.ceil((cy - hh - g.y0) / R.G - 0.5)), int(math.floor((cy + hh - g.y0) / R.G - 0.5))
    if xa > xb: xa = xb = int((cx - g.x0) / R.G)
    if ya > yb: ya = yb = int((cy - g.y0) / R.G)
    layers = []
    if pad.GetAttribute() == pcbnew.PAD_ATTRIB_PTH: layers = [0, 1]
    else:
        if pad.IsOnLayer(pcbnew.F_Cu): layers.append(0)
        if pad.IsOnLayer(pcbnew.B_Cu): layers.append(1)
    out = []
    for l in layers:
        for y in range(ya, yb + 1):
            for x in range(xa, xb + 1):
                if i0 <= x < i0 + w and j0 <= y < j0 + h:
                    out.append((l, x - i0, y - j0))
    return out


def masks(g, k, win, width=R.W0, region=None):
    i0, i1, j0, j1 = win
    T = g.T[:, j0:j1, i0:i1]
    free = (T == 0) | (T == k)
    wide = None
    if width > R.W0 + 1e-6:
        wide = []     # width levels, widest first: (width, mask)
        for wl in sorted({width, max(R.W0, round(width * 0.6, 2)), max(R.W0, round(width * 0.35, 2))}, reverse=True):
            if wl <= R.W0 + 1e-6: continue
            r = (wl - R.W0) / 2 / R.G
            wide.append((wl, np.stack([R.erode(free[0], r), R.erode(free[1], r)])))
    vr = (R.VIA_D / 2 - R.W0 / 2) / R.G
    vok = R.erode(free[0], vr) & R.erode(free[1], vr) & ~g.PADV[j0:j1, i0:i1]
    if region is not None:
        vok &= region[j0:j1, i0:i1]
    return free, wide, vok


def emit_path(b, g, k, netname, nets, path, win, width, wide, items, spad=None, epad=None):
    i0, i1, j0, j1 = win
    def xy(c):
        return (g.x0 + R.G * (c[1] + i0 + 0.5), g.y0 + R.G * (c[2] + j0 + 0.5))
    runs = R.path_to_items(path)
    for it in runs:
        if it[0] == 'via':
            x, y = xy((0, it[1], it[2])); v = via(b, netname, x, y, nets); items.append(v)
            g.circle([0, 1], x, y, R.VIA_D / 2, k); viakeep(g, x, y)
            continue
        l, cells = it[1], it[2]
        # split by width level (0 = widest; len(wide) = W0)
        def lev(c):
            if not wide: return 0
            for li, (wl, mk) in enumerate(wide):
                if mk[l, c[2], c[1]]: return li
            return len(wide)
        subs = []; cur = [cells[0]]; fl = lev(cells[0])
        for c in cells[1:]:
            f2 = lev(c)
            if f2 != fl:
                if f2 > fl:   # getting narrower: shared cell is the last wider cell
                    subs.append((fl, cur)); cur = [cur[-1], c]
                else:
                    cur.append(c); subs.append((fl, cur)); cur = [c]
                fl = f2
            else:
                cur.append(c)
        subs.append((fl, cur))
        for fl, cs in subs:
            pts = simplify_xy([xy(c) for c in cs])
            w = (wide[fl][0] if fl < len(wide) else R.W0) if wide else width
            layer = pcbnew.F_Cu if l == 0 else pcbnew.B_Cu
            for a, c in zip(pts, pts[1:]):
                t = pcbnew.PCB_TRACK(b); t.SetStart(V2(*a)); t.SetEnd(V2(*c)); t.SetWidth(FM(w)); t.SetLayer(layer)
                t.SetNet(nets[netname]); b.Add(t); items.append(t)
                g.seg(l, a[0], a[1], c[0], c[1], w / 2, k)
            if len(pts) == 1:
                pass
    # stubs into pad centres
    for pad, cell in ((spad, path[0]), (epad, path[-1])):
        if pad is None: continue
        a = xy(cell); c = (R.mm(pad.GetPosition().x), R.mm(pad.GetPosition().y))
        if math.hypot(a[0] - c[0], a[1] - c[1]) < 0.01: continue
        layer = pcbnew.F_Cu if cell[0] == 0 else pcbnew.B_Cu
        t = pcbnew.PCB_TRACK(b); t.SetStart(V2(*a)); t.SetEnd(V2(*c)); t.SetLayer(layer); t.SetNet(nets[netname])
        bbp = pad.GetBoundingBox()
        cw = width
        if wide:
            cw = R.W0
            for wl, mk in wide:
                if mk[cell[0], cell[2], cell[1]]: cw = wl; break
        t.SetWidth(FM(max(R.W0, min(cw, 0.9 * R.mm(min(pad.GetSize().x, pad.GetSize().y))))))
        b.Add(t); items.append(t)


def viakeep(g, x, y, r=0.62):
    i0, i1, j0, j1 = g.win(x - r, y - r, x + r, y + r)
    X, Y = np.meshgrid(g.xs[i0:i1], g.ys[j0:j1])
    g.PADV[j0:j1, i0:i1] |= np.hypot(X - x, Y - y) < r


def simplify_xy(pts):
    if len(pts) <= 2: return pts
    res = [pts[0]]
    for i in range(1, len(pts) - 1):
        a, q, c = res[-1], pts[i], pts[i + 1]
        cr = (q[0] - a[0]) * (c[1] - q[1]) - (q[1] - a[1]) * (c[0] - q[0])
        if abs(cr) < 1e-9: continue
        res.append(q)
    res.append(pts[-1])
    return res


def window(g, pts, m=6.0):
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    return g.win(min(xs) - m, min(ys) - m, max(xs) + m, max(ys) + m)


def fanout(b, g, netid, nets, log):
    """Give every SMD pad of GND / L3-zone nets its own via(s) into the plane."""
    made = 0; fails = []
    for f in b.GetFootprints():
        for pad in f.Pads():
            n = pad.GetNetname()
            if n not in FANOUT_NETS: continue
            if pad.GetAttribute() == pcbnew.PAD_ATTRIB_PTH: continue
            k = netid[n]
            area = R.mm(pad.GetBoundingBox().GetWidth()) * R.mm(pad.GetBoundingBox().GetHeight())
            nv = max(1, min(6, int(area / 2.5) + (1 if area > 1.5 else 0)))
            cx, cy = R.mm(pad.GetPosition().x), R.mm(pad.GetPosition().y)
            reg = None if n == 'GND' else region_mask(g, n)
            if f.GetReference() == 'P1':      # P1 GND vias go in the channel between the two pad rows
                reg = np.zeros((g.H, g.W), bool)
                reg[:, int((142.45 - g.x0) / R.G):int((145.1 - g.x0) / R.G)] = True
            for vi in range(nv):
                ok = False
                for m in (3.0, 6.0):
                    win = window(g, [(cx, cy)], m)
                    i0, i1, j0, j1 = win
                    free, wide, vok = masks(g, k, win, region=reg)
                    l = 1 if pad.IsOnLayer(pcbnew.B_Cu) and not pad.IsOnLayer(pcbnew.F_Cu) else 0
                    fr = free.copy(); fr[1 - l] = False
                    tgt = np.zeros_like(free); tgt[l] = vok
                    st = [c for c in pad_cells(g, pad, i0, j0, j1 - j0, i1 - i0) if c[0] == l]
                    path = R.astar(fr, np.zeros_like(vok), st, tgt, [], max_exp=60000)
                    if path:
                        items = []
                        x = g.x0 + R.G * (path[-1][1] + i0 + 0.5); y = g.y0 + R.G * (path[-1][2] + j0 + 0.5)
                        if len(path) > 1:
                            emit_path(b, g, k, n, nets, path, win, R.W0 if n == 'GND' else 0.3, None, items, spad=pad)
                        else:
                            emit_path(b, g, k, n, nets, path, win, R.W0, None, items, spad=pad)
                        via(b, n, x, y, nets); g.circle([0, 1], x, y, R.VIA_D / 2, k); viakeep(g, x, y)
                        made += 1; ok = True
                        break
                if not ok:
                    if vi == 0: fails.append((f.GetReference(), pad.GetNumber(), n))
                    break
    log.append('fanout vias %d, failed %s' % (made, fails))
    return fails


def route_nets(b, g, netid, nets, order, log, router_items):
    failed = []
    pads_by_net = {}
    for f in b.GetFootprints():
        for pad in f.Pads():
            n = pad.GetNetname()
            if n: pads_by_net.setdefault(n, []).append(pad)
    for n in order:
        pads = pads_by_net.get(n, [])
        if len(pads) < 2: continue
        k = netid[n]; width = D.POWER_W.get(n, R.W0)
        if n.startswith('USB_D'): width = 0.2
        pc = [(R.mm(p.GetPosition().x), R.mm(p.GetPosition().y)) for p in pads]
        # Prim order
        inS = [0]; rest = list(range(1, len(pads))); netcells = []
        compcells = {0: None}
        ok_net = True
        while rest:
            bi, bd = None, 1e9
            for i in rest:
                for j in inS:
                    d = math.hypot(pc[i][0] - pc[j][0], pc[i][1] - pc[j][1])
                    if d < bd: bd, bi = d, i
            i = bi; rest.remove(i)
            done = False
            for m in (5.0, 15.0, 200.0):
                win = window(g, [pc[i]] + [pc[j] for j in inS], m)
                i0, i1, j0, j1 = win
                free, wide, vok = masks(g, k, win, width)
                h, w = j1 - j0, i1 - i0
                tgt = np.zeros_like(free)
                for j in inS:
                    for c in pad_cells(g, pads[j], i0, j0, h, w): tgt[c[0], c[2], c[1]] = True
                # own tracks of this net already routed are targets too
                for (l, X, Y) in netcells:
                    if i0 <= X < i1 and j0 <= Y < j1 and free[l, Y - j0, X - i0]: tgt[l, Y - j0, X - i0] = True
                st = pad_cells(g, pads[i], i0, j0, h, w)
                for c in st: tgt[c[0], c[2], c[1]] = False
                hp = []
                for j in inS:
                    hp.append((int((pc[j][0] - g.x0) / R.G) - i0, int((pc[j][1] - g.y0) / R.G) - j0))
                hp.sort(key=lambda q: abs(q[0] - (pc[i][0] - g.x0) / R.G + i0) + abs(q[1] - (pc[i][1] - g.y0) / R.G + j0))
                path = R.astar(free, vok, st, tgt, hp, wide=wide[0][1] if wide else None, max_exp=900000 if m > 100 else 300000)
                if path:
                    # end pad?
                    ep = None
                    for j in inS:
                        if path[-1] in set(pad_cells(g, pads[j], i0, j0, h, w)): ep = pads[j]; break
                    emit_path(b, g, k, n, nets, path, win, width, wide, router_items, spad=pads[i], epad=ep)
                    netcells += [(c[0], c[1] + i0, c[2] + j0) for c in path]
                    done = True
                    break
            if not done:
                failed.append((n, pads[i].GetParent().GetReference() + '.' + pads[i].GetNumber()))
                ok_net = False
            inS.append(i)
    return failed


def add_zone(b, netname, layer, rect, nets, prio=0):
    z = pcbnew.ZONE(b)
    z.SetLayer(layer)
    if netname: z.SetNet(nets[netname])
    x0, y0, x1, y1 = rect
    ol = z.Outline(); ol.NewOutline()
    for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
        ol.Append(FM(x), FM(y))
    z.SetAssignedPriority(prio)
    z.SetLocalClearance(FM(0.2)); z.SetMinThickness(FM(0.2))
    z.SetPadConnection(pcbnew.ZONE_CONNECTION_FULL)
    z.SetIslandRemovalMode(pcbnew.ISLAND_REMOVAL_MODE_ALWAYS)
    z.SetIsFilled(False)
    b.Add(z)
    return z


def zones(b, nets):
    full = (BX0, BY0, BX1, BY1)
    add_zone(b, 'GND', pcbnew.In1_Cu, full, nets, 0)
    add_zone(b, 'GND', pcbnew.In2_Cu, full, nets, 0)
    for n, r in REGIONS.items():
        add_zone(b, n, pcbnew.In2_Cu, r, nets, 2)
    add_zone(b, 'GND', pcbnew.F_Cu, full, nets, 0)
    add_zone(b, 'GND', pcbnew.B_Cu, full, nets, 0)


def fill(b):
    b.BuildConnectivity()
    pcbnew.ZONE_FILLER(b).Fill(b.Zones())


def drc(b, path):
    pcbnew.WriteDRCReport(b, path, pcbnew.EDA_UNITS_MILLIMETRES, True)
    s = open(path).read()
    e = re.search(r'Found (\d+) DRC violations', s); u = re.search(r'Found (\d+) unconnected pads', s)
    errs = len(re.findall(r'; error', s)); warns = len(re.findall(r'; warning', s))
    return (int(e.group(1)) if e else -1), (int(u.group(1)) if u else -1), errs, warns


def write_project():
    pro = {
        "board": {"design_settings": {
            "defaults": {"board_outline_line_width": 0.1, "copper_line_width": 0.2},
            "rules": {"min_clearance": 0.1, "min_track_width": 0.1, "min_via_diameter": 0.45, "min_through_hole_diameter": 0.3,
                      "min_via_annular_width": 0.075, "min_copper_edge_clearance": 0.3, "min_hole_to_hole": 0.25,
                      "min_hole_clearance": 0.15, "min_silk_clearance": 0.0, "min_text_height": 0.6},
            "track_widths": [0.0, 0.15, 0.2, 0.26, 0.29, 0.5, 0.8, 1.2, 1.5, 2.0],
            "via_dimensions": [{"diameter": 0.0, "drill": 0.0}, {"diameter": 0.5, "drill": 0.3}],
            "diff_pair_dimensions": [{"gap": 0.0, "via_gap": 0.0, "width": 0.0}, {"gap": 0.15, "via_gap": 0.3, "width": 0.29},
                                     {"gap": 0.15, "via_gap": 0.3, "width": 0.26}]}},
        "meta": {"filename": "vehicle_expansion.kicad_pro", "version": 1},
        "net_settings": {
            "classes": [
                {"name": "Default", "clearance": 0.1, "track_width": 0.15, "via_diameter": 0.5, "via_drill": 0.3,
                 "diff_pair_width": 0.2, "diff_pair_gap": 0.15, "microvia_diameter": 0.3, "microvia_drill": 0.1,
                 "bus_width": 12, "line_style": 0, "schematic_color": "rgba(0, 0, 0, 0.000)", "pcb_color": "rgba(0, 0, 0, 0.000)",
                 "wire_width": 6},
                {"name": "PCIe85", "clearance": 0.1, "track_width": 0.29, "via_diameter": 0.5, "via_drill": 0.3,
                 "diff_pair_width": 0.29, "diff_pair_gap": 0.15, "microvia_diameter": 0.3, "microvia_drill": 0.1,
                 "bus_width": 12, "line_style": 0, "schematic_color": "rgba(0, 0, 0, 0.000)", "pcb_color": "rgba(0, 0, 0, 0.000)",
                 "wire_width": 6},
                {"name": "USB90", "clearance": 0.1, "track_width": 0.26, "via_diameter": 0.5, "via_drill": 0.3,
                 "diff_pair_width": 0.26, "diff_pair_gap": 0.15, "microvia_diameter": 0.3, "microvia_drill": 0.1,
                 "bus_width": 12, "line_style": 0, "schematic_color": "rgba(0, 0, 0, 0.000)", "pcb_color": "rgba(0, 0, 0, 0.000)",
                 "wire_width": 6},
                {"name": "Power", "clearance": 0.15, "track_width": 0.5, "via_diameter": 0.5, "via_drill": 0.3,
                 "diff_pair_width": 0.2, "diff_pair_gap": 0.15, "microvia_diameter": 0.3, "microvia_drill": 0.1,
                 "bus_width": 12, "line_style": 0, "schematic_color": "rgba(0, 0, 0, 0.000)", "pcb_color": "rgba(0, 0, 0, 0.000)",
                 "wire_width": 6}],
            "meta": {"version": 3},
            "netclass_patterns": [{"netclass": "PCIe85", "pattern": "PCIE2_TX*"}, {"netclass": "PCIe85", "pattern": "PCIE2_RX*"},
                                  {"netclass": "PCIe85", "pattern": "PCIE2_CLK_*"}, {"netclass": "USB90", "pattern": "USBSS_*"},
                                  {"netclass": "USB90", "pattern": "USB_D_*"}] +
                                 [{"netclass": "Power", "pattern": n} for n in D.POWER_W if n != 'GND']},
        "pcbnew": {"last_paths": {"gencad": "", "idf": "", "netlist": "", "specctra_dsn": "", "step": "", "vrml": ""}},
        "sheets": [], "text_variables": {}}
    pp = os.path.join(KDIR, 'vehicle_expansion.kicad_pro')
    if os.path.exists(pp):
        try:
            old = json.load(open(pp))
            old.update({k: pro[k] for k in ('board', 'net_settings')})
            pro = old
        except Exception:
            pass
    json.dump(pro, open(pp, 'w'), indent=2)
    open(os.path.join(KDIR, 'fp-lib-table'), 'w').write(
        '(fp_lib_table\n  (version 7)\n  (lib (name "VEB")(type "KiCad")(uri "${KIPRJMOD}/VEB.pretty")(options "")(descr "VEB custom footprints"))\n)\n')


def build_once(prio, quiet=False):
    t0 = time.time()
    log = []
    b = setup_board()
    fps, nets = place(b)
    err = check_p1(fps)
    log.append('P1 orientation: flipped to B.Cu, rot 90, max pad error vs baseboard J11 %.4f mm' % err)
    bad = courtyard_check(fps)
    log.append('courtyard problems: %s' % bad)
    hs = []
    route_hs(b, nets, hs)
    netid = {}
    for i, n in enumerate(sorted(nets)):
        netid[n] = i + 1
    assert len(netid) < 250
    g = build_grid(b, netid)
    fanout(b, g, netid, nets, log)
    hsn = set(P1PIN)
    allnets = [n for n in nets if n not in hsn and n not in FANOUT_NETS]
    wide = [n for n in allnets if n in D.POWER_W]
    order = sorted([n for n in allnets if n not in D.POWER_W], key=lambda n: netspan(b, n)) + \
        sorted(wide, key=lambda n: -D.POWER_W[n])
    if '--wide-first' in sys.argv:
        order = sorted(wide, key=lambda n: -D.POWER_W[n]) + [n for n in order if n not in wide]
    order = prio + [n for n in order if n not in prio]
    items = []
    failed = route_nets(b, g, netid, nets, order, log, items)
    log.append('route failures: %s (%.0fs)' % (failed, time.time() - t0))
    print('\n'.join(log))
    return b, nets, failed, hs


def main():
    t0 = time.time()
    if '--place-only' in sys.argv:
        b = setup_board(); fps, nets = place(b); print(courtyard_check(fps)); pcbnew.SaveBoard(OUT, b); return
    prio = [n for n in sys.argv[1:] if not n.startswith('-')]
    best = None
    for it in range(int(os.environ.get('VEB_ITERS', '6'))):
        b, nets, failed, hs = build_once(prio)
        if best is None or len(failed) < len(best[2]):
            best = (b, nets, failed, hs)
        if not failed: break
        fn = []
        for n, _ in failed:
            if n not in fn: fn.append(n)
        prio = fn + [n for n in prio if n not in fn]
        print('retry with priority', prio)
    b, nets, failed, hs = best
    print('using result with failures:', failed)
    zones(b, nets)
    write_project()
    pcbnew.SaveBoard(OUT, b)
    b = pcbnew.LoadBoard(OUT)
    fill(b)
    pcbnew.SaveBoard(OUT, b)
    os.makedirs(FAB, exist_ok=True)
    rep = os.path.join(FAB, 'drc_report.txt')
    res = drc(b, rep)
    print('DRC violations %d unconnected %d' % res[:2])
    with open(os.path.join(FAB, 'hs_lengths.txt'), 'w') as fh:
        fh.write('pair P_len_mm N_len_mm P-N_mm vias_P vias_N\n')
        for r in hs: fh.write(' '.join(str(x) for x in r) + '\n')
    print('%.0fs' % (time.time() - t0))


def netspan(b, n):
    xs, ys = [], []
    for f in b.GetFootprints():
        for p in f.Pads():
            if p.GetNetname() == n:
                xs.append(R.mm(p.GetPosition().x)); ys.append(R.mm(p.GetPosition().y))
    return (max(xs) - min(xs) + max(ys) - min(ys)) if xs else 0


if __name__ == '__main__':
    main()
