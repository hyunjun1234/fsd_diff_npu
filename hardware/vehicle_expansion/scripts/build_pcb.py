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
# second review R1 (pass 4): notch in the top-left corner over the latch of the baseboard SoM socket J15 (its F.CrtYd reaches x 131.59,
# y 70.98..89.98): the board edge is at x = NOTCH_X for y < NOTCH_Y. FID1 / FID4 moved 1 mm east; nothing else was in that strip.
NOTCH_X, NOTCH_Y = 132.5, 92.5
FM = pcbnew.FromMM

# ------------------------------------------------------------------ placement (x, y, rot) all F.Cu except P1
PL = {
    'J3': (153.0, 80.5, 90), 'H1': (144.75, 72.25, 0), 'H2': (144.75, 123.75, 0), 'H3': (248.0, 71.6, 0),
    'H4': (247.0, 125.9, 0), 'H5': (194.85, 80.5, 0), 'H6': (232.85, 80.5, 0),
    # RPA60 (KiCad RECOM footprint, rot 270): +Vin/-Vin/CTRL at x=218.86 (y 108.18/113.26/123.42), outputs at x=173.14
    'U2': (218.86, 108.18, 270), 'J1': (241.5, 107.0, -90),
    # USB3 Type-A moved next to P1 (bottom edge, mating face south)
    'J5': (151.8, 116.23, 0),
    'FID1': (134.5, 71.0, 0), 'FID2': (237.0, 71.0, 0), 'FID3': (139.5, 127.3, 0),
    'FID4': (134.5, 89.5, 0), 'FID5': (166.0, 117.5, 0),          # bottom side
    # buck 15V -> 3V3_M2
    'U3': (155.0, 98.8, 0), 'L1': (164.0, 97.8, 270), 'C34': (159.6, 99.3, 90), 'C33': (159.6, 97.4, 90),
    'R31': (159.6, 101.3, 90), 'R30': (159.6, 103.2, 90), 'C30': (151.0, 103.45, 0), 'C31': (155.6, 103.45, 0),
    'C32': (150.55, 97.55, 90), 'R34': (150.3, 99.9, 0),
    'C35': (170.0, 93.4, 0), 'C36': (173.8, 93.4, 0), 'C37': (177.6, 93.4, 0), 'C38': (170.0, 96.0, 0),
    'C39': (174.0, 95.9, 0), 'R32': (176.8, 95.9, 0), 'D30': (180.0, 95.9, 0), 
    'TP12': (184.6, 94.0, 0), 'TP11': (172.5, 100.0, 0),
    # 15V out
    'C5': (164.6, 107.4, 90), 'C6': (176.0, 99.5, 90), 'J2': (165.1, 125.0, 180),
    # USB VBUS switch / ESD
    'U90': (143.0, 119.3, 0), 'C90': (139.8, 119.6, 90), 'C93': (146.0, 118.3, 0), 'R92': (146.0, 119.6, 0),
    'C91': (150.4, 107.1, 0), 'C92': (150.4, 109.2, 0), 'R90': (153.4, 106.8, 0), 'R91': (153.4, 108.0, 0),
    'R93': (153.4, 109.2, 0), 'TP16': (156.5, 110.0, 0), 'U91': (155.5, 106.15, 0), 'U92': (146.6, 112.9, 0),
    # CAN1 controller + SPI1 translator (top right, freed by the USB move)
    'U60': (242.6, 79.4, 90), 'U61': (250.1, 79.4, 90), 'Y1': (236.7, 86.8, 0), 'C62': (236.7, 89.3, 0),
    'C60': (238.3, 74.9, 0), 'C61': (240.8, 74.9, 0), 'C63': (246.9, 75.0, 0), 'C64': (248.9, 75.0, 0),
    'R60': (239.6, 84.4, 0), 'R61': (241.5, 84.4, 0), 'R62': (243.4, 84.4, 0), 'R64': (245.3, 84.4, 0), 'R65': (247.2, 84.4, 0), 'R66': (249.1, 84.4, 0),
    'C4': (245.9, 91.3, 0),
    # IMU (VDDIO 1V8)
    # IMU, 1V8 LDO and the UART/PPS/INT translator sit on the TOP side directly above P1 (between the USB_D vertical
    # at x 140 and the USB3 RX vertical at x 148.4): short 1.8 V runs to the J11 pins, and the IMU is over the supported end.
    'U70': (144.3, 95.6, 0), 'C70': (142.0, 92.9, 0), 'C72': (144.0, 92.9, 0), 'C71': (145.0, 98.5, 0),
    'R70': (143.3, 101.6, 0), 'R71': (143.3, 100.2, 0),      # R70 directly below R71: both 1V8 pads at x 142.79 (hand track)
    'U81': (185.6, 99.0, 90), 'C84': (182.2, 97.3, 90), 'C85': (182.2, 99.5, 90), 'R63': (182.2, 101.7, 90), 'R82': (189.0, 101.7, 90),
    'U4': (134.5, 107.5, 0), 'C10': (133.0, 110.2, 0), 'C11': (135.4, 110.2, 0), 'R9': (134.2, 111.7, 0),
    # GNSS
    'U80': (205.0, 97.2, 0), 'J4': (215.5, 100.0, 0), 'C83': (212.0, 100.5, 180), 'L80': (212.48, 98.6, 270),
    'R80': (215.5, 95.4, 0), 'C82': (212.5, 95.4, 90), 'C80': (197.0, 99.4, 90), 'C81': (197.0, 96.6, 90),
    'TP1': (197.0, 93.6, 0), 'TP2': (214.0, 93.0, 0),
    # vehicle power input
    'F1': (241.0, 99.85, 180), 'Q1': (229.5, 100.0, 180), 'D1': (230.0, 94.2, 180), 'U1': (222.5, 99.5, 0),
    'C1': (222.5, 102.0, 0), 'C2': (223.6, 106.5, 90), 'C3': (223.6, 111.4, 90), 'D2': (228.15, 108.45, 90),
    'Q2': (224.0, 115.7, 0), 'R1': (228.0, 114.6, 0), 'D3': (232.2, 114.9, 0), 'C12': (232.5, 112.8, 0),
    'TP10': (233.0, 111.0, 0),
    # CAN transceivers, ESD and terminations next to J1 (CAN pins at x 238.5/241.5, y 116/119)
    'U40': (225.7, 120.15, 0), 'U50': (225.7, 125.6, 0),
    'C40': (226.9, 116.9, 0), 'C41': (228.72, 116.9, 0), 'C50': (230.54, 116.9, 0), 'C51': (232.36, 116.9, 0),
    'D40': (231.4, 119.15, 0), 'JP0': (235.3, 119.15, 90), 'R40': (231.2, 121.6, 0), 'R41': (231.2, 123.1, 0),
    'C42': (231.2, 124.6, 0), 'R50': (235.3, 121.6, 0), 'R51': (235.3, 123.1, 0), 'C52': (235.3, 124.6, 0),
    'D50': (231.4, 127.05, 0), 'JP1': (235.3, 127.0, 90),
    'C53': (224.55, 126.85, 270), 'C54': (226.55, 127.45, 270),     # bottom side, under U50 (second review L11)
    # left column: ignition / hold logic, LEDs, test points
    'Q3': (133.1, 95.0, 0), 'Q4': (136.75, 95.0, 90), 'Q5': (133.0, 99.5, 0), 'R2': (137.0, 98.3, 0),
    'R3': (137.0, 100.0, 0), 'C7': (137.0, 101.3, 0), 'D4': (135.5, 103.0, 0),
    'R4': (133.0, 113.2, 0), 'R5': (136.5, 113.2, 0), 'R6': (136.5, 114.5, 0),
    'D6': (133.0, 116.5, 0), 'R8': (136.5, 116.5, 0), 'D5': (133.0, 118.5, 0), 'R7': (136.8, 118.5, 0),
    'C8': (133.0, 120.5, 0), 'C9': (136.8, 120.6, 0), 'TP13': (133.0, 123.0, 0), 'TP14': (136.5, 123.0, 0),
    'TP17': (133.0, 126.0, 0), 'TP15': (136.5, 126.0, 0),
}
BOTTOM = {'FID4', 'FID5', 'C53', 'C54'}
for _kv in filter(None, os.environ.get('VEB_PL', '').split(';')):     # experiments only: VEB_PL='R70=143.3,101.6,0;...'
    _r, _v = _kv.split('='); PL[_r] = tuple(float(_x) for _x in _v.split(','))
P1_POS = (143.75, 98.75)

# L3 power regions (x0,y0,x1,y1); everything else on L3 is GND
# lists of rects; the area under the USB pairs (x<160.5, y>105) stays GND on L3
REGIONS = {'3V3_M2': [(147.8, 69.3, 186.0, 95.3)],
           '15V': [(147.8, 95.9, 176.5, 105.0), (160.5, 105.0, 176.5, 128.35)],
           'VIN_P': [(217.0, 96.7, 236.6, 128.35), (238.5, 85.2, 252.7, 96.5),
                     (233.0, 93.0, 242.0, 99.0)]}   # third rect bridges the U2-side and the C4-side regions
# zone outlines: ONE polygon per net (second review F1-F3: KiCad 9 reports overlapping same-net zones of equal priority as zones_intersect)
REGION_POLY = {'3V3_M2': [(147.8, 69.3), (186.0, 69.3), (186.0, 95.3), (147.8, 95.3)],
               '15V': [(147.8, 95.9), (176.5, 95.9), (176.5, 128.35), (160.5, 128.35), (160.5, 105.0), (147.8, 105.0)],
               'VIN_P': [(217.0, 96.7), (233.0, 96.7), (233.0, 93.0), (238.5, 93.0), (238.5, 85.2), (252.7, 85.2), (252.7, 96.5),
                         (242.0, 96.5), (242.0, 99.0), (236.6, 99.0), (236.6, 128.35), (217.0, 128.35)]}
FANOUT_NETS = {'GND'} | set(REGIONS)
FANOUT_SKIP = {('L1', '2'), ('R30', '1'), ('C53', '2'), ('C54', '2')}      # 3V3_M2 pads outside the In2 region that hand_tracks() connects (second review P2/L9)
HAND_NETS = {'BUCK_SW', 'ANT', 'GNSS_RF'}       # routed completely by hand_tracks(); the maze router must not add parallel copper
RFW = 0.30                                    # GNSS RF line width on F.Cu (second review L2: about 49 ohm with the 0.2 mm pour gap)
HV_NETS = ('VIN_RAW', 'VIN_F', 'VIN_P', '15V', 'BUCK_SW')    # netclass Power: 0.15 mm clearance (up to 53 V clamp voltage)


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
    if hasattr(ds, 'm_MinResolvedSpokes'): ds.m_MinResolvedSpokes = 1   # a THT pad may keep 1 spoke on a layer (4 layers connect)
    nc = ds.m_NetSettings.m_DefaultNetClass
    nc.SetClearance(FM(0.1)); nc.SetTrackWidth(FM(0.15)); nc.SetViaDiameter(FM(0.5)); nc.SetViaDrill(FM(0.3))
    ds.SetCustomViaSize(True) if hasattr(ds, 'SetCustomViaSize') else None
    # outline
    pts = [(NOTCH_X, BY0), (BX1, BY0), (BX1, BY1), (BX0, BY1), (BX0, NOTCH_Y), (NOTCH_X, NOTCH_Y)]
    for i in range(len(pts)):
        s = pcbnew.PCB_SHAPE(b); s.SetShape(pcbnew.SHAPE_T_SEGMENT)
        s.SetStart(V2(*pts[i])); s.SetEnd(V2(*pts[(i + 1) % len(pts)])); s.SetLayer(pcbnew.Edge_Cuts)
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
            f.SetPosition(V2(x, y))
            if ref in BOTTOM: f.Flip(f.GetPosition(), False)
            f.SetOrientationDegrees(r)
        if p['dnp']:
            try:
                f.SetAttributes(f.GetAttributes() | pcbnew.FP_EXCLUDE_FROM_BOM | pcbnew.FP_EXCLUDE_FROM_POS_FILES)
            except Exception:
                pass
        for pad in f.Pads():
            num = pad.GetNumber()
            if num in p['pins'] and p['pins'][num][0]:
                pad.SetNet(net(p['pins'][num][0]))
            if re.match(r'H[1-4]$', ref):      # screw holes: solid plane connection (not soldered)
                pad.SetZoneConnection(pcbnew.ZONE_CONNECTION_FULL)
        f.Reference().SetTextSize(pcbnew.VECTOR2I(FM(0.8), FM(0.8))); f.Reference().SetTextThickness(FM(0.15))   # second review L12
        if ref == 'Q3':      # keep the text clear of the outline notch (second review R1)
            f.Reference().SetPosition(f.Reference().GetPosition() + pcbnew.VECTOR2I(FM(0.8), 0))
        if re.match(r'(FID|H)\d', ref):        # no silk text for fiducials / holes (was clipped by the board edge)
            f.Reference().SetVisible(False)
        fps[ref] = f
    return fps, nets


def check_p1(fps):
    f = fps['P1']; err = 0
    for pad in f.Pads():
        n = pad.GetNumber()
        if not n: continue
        n = int(n); k = (n - 1) // 2
        sx = 141.85 if n % 2 else 145.65; sy = 83.151 + 0.8 * k   # ERM8 rows +-1.90 about the J11 centreline x=143.75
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
    return (141.85 if n % 2 else 145.65, 83.151 + 0.8 * k)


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
    # Second review L6 (pass 3): the PCIe top horizontals now sit 1.1 mm above their M.2 pad rows (1.5 mm pair pitch, 0.77 mm edge gap)
    # and all step down on parallel 45-degree segments from x 146.3 to 147.4; verticals RX0 138.8, TX0 136.6, CLK 134.6.
    S = []
    hp, hu = HS_PITCH[PCIE_RW] / 2, HS_PITCH[USB_RW] / 2      # half the centre distance of a pair
    def mk(name, p, n, h, w, pv, nv, parts, ps=+1, segs=None):
        S.append(dict(name=name, P=p, N=n, h=h, w=w, pv=pv, nv=nv, parts=parts, ps=ps, segs=segs))
    # TX1: odd row pins 3 (N) / 5 (P); heading north first (P left/west).
    e = m2end(81.0)
    mk('PCIE2_TX1', 'PCIE2_TX1_P', 'PCIE2_TX1_N', hp, PCIE_RW, (142.9, 84.751), (144.0, 83.951),
       [('X', [(142.9, 83.8)], [(144.0, 83.8)]), ('C', [(143.45, 83.47), (143.45, 79.9), (146.3, 79.9), (147.4, 81.0), (147.5, 81.0)]),
        ('X', e[0], e[1])], segs='V')
    S[-1]['bh'] = 0.4
    e = m2end(82.5)
    mk('PCIE2_RX1', 'PCIE2_RX1_P', 'PCIE2_RX1_N', hp, PCIE_RW, (146.95, 85.551), (148.05, 85.07),
       [('X', [(147.005, 85.45)], [(147.445, 84.465)]), ('C', [(147.225, 84.0), (147.225, 82.5), (147.5, 82.5)]),
        ('X', e[0], e[1])])
    e = m2end(78.0)
    mk('PCIE2_TX0', 'PCIE2_TX0_P', 'PCIE2_TX0_N', hp, PCIE_RW, (140.2, 87.151), (140.2, 86.351),
       [('C', [(139.8, 86.75), (136.6, 86.75), (136.6, 76.9), (146.3, 76.9), (147.4, 78.0), (147.5, 78.0)]),
        ('X', e[0], e[1])])
    e = m2end(79.5)
    mk('PCIE2_RX0', 'PCIE2_RX0_P', 'PCIE2_RX0_N', hp, PCIE_RW, (147.3, 87.951), (147.3, 87.151),
       [('C', [(147.0, 87.55), (143.5, 87.55), (143.5, 85.55), (138.8, 85.55), (138.8, 78.4), (146.3, 78.4),
               (147.4, 79.5), (147.5, 79.5)]), ('X', e[0], e[1])])
    e = m2end(76.5)
    mk('PCIE2_CLK', 'PCIE2_CLK_P', 'PCIE2_CLK_N', hp, PCIE_RW, (140.2, 89.551), (140.2, 88.751),
       [('C', [(139.8, 89.15), (134.6, 89.15), (134.6, 75.4), (146.3, 75.4), (147.4, 76.5), (147.5, 76.5)]),
        ('X', e[0], e[1])])
    # USB3 RX: even row pins 24 (N) / 26 (P) -> east, south along x 148.4, east along y 105.4 through U91 (pads 1/10 N,
    # 2/9 P), south along x 158.4 -> J5 6 (P, west) / 5 (N). All F.Cu over In1 GND, one via pair.
    mk('USBSS_RX', 'USBSS_RX_P', 'USBSS_RX_N', hu, USB_RW, (147.3, 92.751), (147.3, 91.951),
       [('C', [(147.6, 92.35), (148.4, 92.35), (148.4, 105.4), (158.4, 105.4), (158.4, 113.0)]),
        ('X', [(157.3, 113.895), (157.3, 114.73)], [(159.3, 113.695), (159.3, 114.73)])], ps=-1)
    # USB3 TX: odd row pins 21 (N) / 23 (P) -> vias west of the row (P further west), south along x 138.85,
    # east along y 113.65 through U92 (pads 4/7 N, 5/6 P) -> J5 9 (P, west) / 8 (N).
    mk('USBSS_TX', 'USBSS_TX_P', 'USBSS_TX_N', hu, USB_RW, (139.2, 91.951), (140.2, 91.151),
       [('X', [(138.645, 92.506)], [(140.2, 92.3), (139.055, 93.445)]),
        ('C', [(138.85, 93.6), (138.85, 113.65), (150.0, 113.65)]),
        ('X', [(150.6, 113.855), (151.3, 114.555), (151.3, 114.73)], [(152.0, 113.445), (153.3, 114.745), (153.3, 114.73)])], ps=-1)
    # USB 2.0: odd row pins 41 (N) / 43 (P) -> L-shaped B.Cu stubs to side-by-side vias (N west), south along x 140.0,
    # east along y 112.15 through U92 (pads 1/10 P, 2/9 N) -> J5 2 (D-) / 3 (D+) between the row-2 pins.
    mk('USB_D', 'USB_D_P', 'USB_D_N', hu, USB_RW, (140.45, 100.4), (139.55, 100.4),
       [('X', [(140.45, 100.6), (140.205, 100.845)], [(139.55, 100.6), (139.795, 100.845)]),
        ('C', [(140.0, 100.85), (140.0, 112.15), (154.1, 112.15)]),
        ('X', [(155.9, 111.945), (156.3, 112.345), (156.3, 116.23)], [(154.3, 112.555), (154.3, 116.23)])], ps=+1)
    S[-1]['stubP'] = [(141.85, 99.951), (140.45, 99.951), (140.45, 100.4)]
    S[-1]['stubN'] = [(141.85, 99.151), (139.55, 99.151), (139.55, 100.4)]
    return S


P1PIN = {'PCIE2_TX1_N': 3, 'PCIE2_TX1_P': 5, 'PCIE2_RX1_N': 6, 'PCIE2_RX1_P': 8, 'PCIE2_TX0_N': 9, 'PCIE2_TX0_P': 11,
         'PCIE2_RX0_N': 12, 'PCIE2_RX0_P': 14, 'PCIE2_CLK_N': 15, 'PCIE2_CLK_P': 17, 'USBSS_TX_N': 21,
         'USBSS_TX_P': 23, 'USBSS_RX_N': 24, 'USBSS_RX_P': 26, 'USB_D_N': 41, 'USB_D_P': 43}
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
        sp = s.get('stubP', [p1pad(P1PIN[s['P']]), s['pv']]); sn = s.get('stubN', [p1pad(P1PIN[s['N']]), s['nv']])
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


PCIE_RW, USB_RW = 0.29, 0.26                    # widths at which hs_specs() routes the PCIe and the USB pairs
HS_FINAL_W = {PCIE_RW: 0.28, USB_RW: 0.25}      # routed (keep-out) width -> drawn width of the pairs, see narrow_hs()
HS_PITCH = {PCIE_RW: 0.44, USB_RW: 0.41}        # centre distance P to N of a pair; hs_specs() routes with half of it


def narrow_hs(b):
    """Draw the pairs 0.01 mm narrower than they were routed, on the same centre lines (gap 0.15 -> 0.16 mm).
    The maze router keeps its clearance to the routed width, so the rest of the board does not move. Reason: with the
    calculation parameters that JLCPCB publishes for its impedance calculator (impedance_check.py, fab/impedance.txt)
    the routed widths 0.29 / 0.26 mm give about 81 to 84 ohm (PCIe) and 85 to 87 ohm (USB); the lower value is with
    the ground pour 0.2 mm beside the pair, the higher one without it, and the pour is beside the pairs over only
    part of their length (fab/pour_coverage.txt). 0.28 / 0.25 mm give about 84 to 86 ohm and 87 to 90 ohm."""
    n = 0
    for t in b.GetTracks():
        if t.GetClass() != 'PCB_TRACK' or t.GetNetname() not in P1PIN: continue
        w = round(R.mm(t.GetWidth()), 3)
        if w in HS_FINAL_W:
            t.SetWidth(FM(HS_FINAL_W[w])); n += 1
    return n


# ------------------------------------------------------------------ grid building
def build_grid(b, netid):
    g = R.Grid(BX0, BY0, BX1, BY1)
    # outline notch (R1): no tracks or vias there; 0.3 mm extra for the copper-to-edge clearance
    g.rect([0, 1], (BX0 + NOTCH_X) / 2, (BY0 + NOTCH_Y) / 2, (NOTCH_X - BX0) / 2 + 0.3, (NOTCH_Y - BY0) / 2 + 0.3, 255, padv=True)
    g.hv = {netid[n] for n in HV_NETS if n in netid}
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
    for f in b.GetFootprints():
        if f.GetReference().startswith('FID'):
            x, y = R.mm(f.GetPosition().x), R.mm(f.GetPosition().y)
            g.rect([1 if f.IsFlipped() else 0], x, y, 1.25, 1.25, 255, padv=True)
    g.rect([0], 155.3, 122.6, 7.4, 5.7, 255, padv=False)      # J5 shell body (y 116.9-128.3) on F.Cu
    if 'L3' not in os.environ.get('VEB_SKIP', ''):             # second review L3: no tracks or vias on F.Cu under the GNSS module
        g.rect([0], 205.0, 97.2, 3.55, 4.75, 255, padv=True)
    for t in b.GetTracks():
        R.add_track(g, t, netid.get(t.GetNetname(), 255))
        if t.GetClass() == 'PCB_VIA':
            viakeep(g, R.mm(t.GetPosition().x), R.mm(t.GetPosition().y))
    return g


def region_mask(g, name):
    m = np.zeros((g.H, g.W), bool)
    for x0, y0, x1, y1 in REGIONS[name]:
        i0, i1, j0, j1 = int((x0 + 0.4 - g.x0) / R.G), int((x1 - 0.4 - g.x0) / R.G), int((y0 + 0.4 - g.y0) / R.G), int((y1 - 0.4 - g.y0) / R.G)
        m[j0:j1, i0:i1] = True
    return m


def pad_cells(g, pad, i0, j0, h, w):
    bb = pad.GetBoundingBox()
    cx, cy = R.mm(pad.GetPosition().x), R.mm(pad.GetPosition().y)
    hw, hh = R.mm(bb.GetWidth()) / 2 - 0.02, R.mm(bb.GetHeight()) / 2 - 0.02
    if pad.GetShape() == pcbnew.PAD_SHAPE_CIRCLE:
        hw = hh = hw / math.sqrt(2)
    if pad.GetShape() == pcbnew.PAD_SHAPE_CUSTOM:   # H5/H6 ring: start from the anchor circle only
        hw = hh = 0.25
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
            r = (wl - R.W0) / 2 / R.G + 1.0      # +1 cell: lattice reach, so the wider track keeps the full clearance
            wide.append((wl, np.stack([R.erode(free[0], r), R.erode(free[1], r)])))
    if k in g.hv:        # high-voltage net: keep one more cell away from foreign copper
        free = np.stack([R.erode(free[0], 1), R.erode(free[1], 1)])
    vr = R.VIA_ER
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
            if (f.GetReference(), pad.GetNumber()) in FANOUT_SKIP: continue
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
                    if n != 'GND': fr[l] = R.erode(fr[l], 1.75)      # these stubs are 0.3 mm wide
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


def raster_items(g, k, items):
    g.rec = k
    for t in items:
        R.add_track(g, t, k)
        if t.GetClass() == 'PCB_VIA':
            viakeep(g, R.mm(t.GetPosition().x), R.mm(t.GetPosition().y))
    g.rec = 0


def own_nets(g, l, Y, X, r=0):
    sub = g.OWN[:, l, max(0, Y - r):Y + r + 1, max(0, X - r):X + r + 1]
    v = int(np.bitwise_or.reduce(sub[0].ravel())) | (int(np.bitwise_or.reduce(sub[1].ravel())) << 64)
    out = set(); i = 0
    while v:
        if v & 1: out.add(i)
        v >>= 1; i += 1
    return out


MAXEXP = int(os.environ.get('VEB_MAXEXP', '2500000'))


def route_one(b, g, netid, nets, n, pads, items, hard, allow_rip, copper=False):
    """Route one net in Prim order. Returns ('rip', victim net ids) or ('done', [names of pads left unconnected]).
    copper=True: connect each given pad to any existing copper of the net (pads that got no plane via in fanout)."""
    k = netid[n]; width = 0.2 if (copper or n.startswith('USB_D')) else D.POWER_W.get(n, R.W0)
    pc = [(R.mm(p.GetPosition().x), R.mm(p.GetPosition().y)) for p in pads]
    inS = [] if copper else [0]; rest = list(range(0 if copper else 1, len(pads))); netcells = []; failed = []

    def prep(i, win, free):
        i0, i1, j0, j1 = win; h, w = j1 - j0, i1 - i0
        tgt = np.zeros_like(free)
        if copper:
            tgt |= (g.C[:, j0:j1, i0:i1] == k) & free
            bb = pads[i].GetBoundingBox()
            a0, a1, c0, c1 = g.win(R.mm(bb.GetLeft()), R.mm(bb.GetTop()), R.mm(bb.GetRight()), R.mm(bb.GetBottom()))
            tgt[:, max(c0 - j0, 0):max(c1 - j0, 0), max(a0 - i0, 0):max(a1 - i0, 0)] = False
        for j in inS:
            for c in pad_cells(g, pads[j], i0, j0, h, w): tgt[c[0], c[2], c[1]] = True
        for (l, X, Y) in netcells:      # tracks of this net that are already routed are targets too
            if i0 <= X < i1 and j0 <= Y < j1 and free[l, Y - j0, X - i0]: tgt[l, Y - j0, X - i0] = True
        st = pad_cells(g, pads[i], i0, j0, h, w)
        for c in st: tgt[c[0], c[2], c[1]] = False
        hp = [(int((pc[j][0] - g.x0) / R.G) - i0, int((pc[j][1] - g.y0) / R.G) - j0) for j in inS]
        hp.sort(key=lambda q: abs(q[0] - (pc[i][0] - g.x0) / R.G + i0) + abs(q[1] - (pc[i][1] - g.y0) / R.G + j0))
        return tgt, st, hp

    while rest:
        i = min(rest, key=lambda r: min(math.hypot(pc[r][0] - pc[j][0], pc[r][1] - pc[j][1]) for j in inS)) if inS else rest[0]
        rest.remove(i)
        done = False
        for m in (5.0, 15.0, 200.0):
            win = window(g, [pc[i]] + [pc[j] for j in inS], m)
            free, wide, vok = masks(g, k, win, width)
            tgt, st, hp = prep(i, win, free)
            path = R.astar(free, vok, st, tgt, hp, wide=wide[0][1] if wide else None, max_exp=MAXEXP if m > 100 else 300000)
            if path:
                i0, i1, j0, j1 = win
                ep = None
                for j in inS:
                    if path[-1] in set(pad_cells(g, pads[j], i0, j0, j1 - j0, i1 - i0)): ep = pads[j]; break
                g.rec = k
                emit_path(b, g, k, n, nets, path, win, width, wide, items, spad=pads[i], epad=ep)
                g.rec = 0
                netcells += [(c[0], c[1] + i0, c[2] + j0) for c in path]
                done = True
                break
        if not done and allow_rip:
            # soft search: cells held by router-made tracks of other nets are passable at a high cost; rip those nets up
            for m in (15.0, 200.0):
                win = window(g, [pc[i]] + [pc[j] for j in inS], m)
                i0, i1, j0, j1 = win
                free, wide, vok = masks(g, k, win, R.W0)
                hT = hard[0][:, j0:j1, i0:i1]; hfree = (hT == 0) | (hT == k)
                vr = R.VIA_ER
                hvok = R.erode(hfree[0], vr) & R.erode(hfree[1], vr) & ~hard[2][j0:j1, i0:i1]
                tgt, st, hp = prep(i, win, hfree)
                path = R.astar(hfree, hvok, st, tgt, hp, max_exp=MAXEXP if m > 100 else 500000, pen=hfree & ~free, vpen=hvok & ~vok)
                if not path: continue
                vict = set()
                for q, c in enumerate(path):
                    l, X, Y = c[0], c[1] + i0, c[2] + j0
                    if (q > 0 and path[q - 1][0] != l) or (q + 1 < len(path) and path[q + 1][0] != l):
                        vict |= own_nets(g, 0, Y, X, 5) | own_nets(g, 1, Y, X, 5)
                    elif not free[l, c[2], c[1]]:
                        vict |= own_nets(g, l, Y, X, 0)
                vict.discard(k)
                if vict: return 'rip', vict
                break
        if not done:
            failed.append(pads[i].GetParent().GetReference() + '.' + pads[i].GetNumber())
        inS.append(i)
    return 'done', failed


def route_nets(b, g, netid, nets, order, log, fan_fails=()):
    """Sequential maze routing with rip-up and re-route. Deterministic: no random numbers, fixed net order."""
    from collections import deque
    hard = (g.T.copy(), g.C.copy(), g.PADV.copy())      # pads, locked high-speed tracks, fanout vias: never ripped
    pads_by_net = {}
    for f in b.GetFootprints():
        for pad in f.Pads():
            n = pad.GetNetname()
            if n: pads_by_net.setdefault(n, []).append(pad)
    extra = {}
    for ref, num, n in fan_fails:
        extra.setdefault(n, []).append([p for p in pads_by_net[n] if p.GetParent().GetReference() == ref and p.GetNumber() == num][0])
    q = deque(['+' + n for n in extra] + [n for n in order if len(pads_by_net.get(n, [])) >= 2])
    routed = {}; rips = {}; total = 0; failed = []
    maxrip = int(os.environ.get('VEB_MAXRIP', '8')); maxtotal = int(os.environ.get('VEB_MAXTOTAL', '300'))
    while q:
        key = q.popleft()
        cop = key.startswith('+'); n = key[1:] if cop else key
        items = []
        allow = rips.get(key, 0) < maxrip and total < maxtotal
        res, val = route_one(b, g, netid, nets, n, extra[n] if cop else pads_by_net[n], items, hard, allow, cop)
        if res == 'rip':
            rips[key] = rips.get(key, 0) + 1; total += 1
            vk = [v for v in routed if netid[v.lstrip('+')] in val]
            for it in items: b.Remove(it)
            for v in vk:
                for it in routed.pop(v): b.Remove(it)
            failed[:] = [f for f in failed if f[0] not in vk]
            g.T[:] = hard[0]; g.C[:] = hard[1]; g.PADV[:] = hard[2]; g.OWN[:] = 0
            for v, its in routed.items(): raster_items(g, netid[v.lstrip('+')], its)
            for v in vk:
                if v in q: q.remove(v)
            q.extendleft(reversed([key] + vk))
            if os.environ.get('VEB_VERBOSE'): print('rip', key, '->', vk, flush=True)
            continue
        routed[key] = items
        failed += [(key, p) for p in val]
    log.append('rip-ups %d' % total)
    return failed


def add_zone(b, netname, layer, rect, nets, prio=0):
    z = pcbnew.ZONE(b)
    z.SetLayer(layer)
    if netname: z.SetNet(nets[netname])
    if len(rect) == 4 and not isinstance(rect[0], tuple):
        x0, y0, x1, y1 = rect; rect = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    ol = z.Outline(); ol.NewOutline()
    for x, y in rect:
        ol.Append(FM(x), FM(y))
    z.SetAssignedPriority(prio)
    z.SetLocalClearance(FM(0.2)); z.SetMinThickness(FM(0.2))
    # review S13: thermal reliefs on through-hole pads only (hand soldering); SMD pads and vias stay solid
    z.SetPadConnection(pcbnew.ZONE_CONNECTION_THT_THERMAL)
    z.SetThermalReliefGap(FM(0.3)); z.SetThermalReliefSpokeWidth(FM(1.0))
    z.SetIslandRemovalMode(pcbnew.ISLAND_REMOVAL_MODE_ALWAYS)
    z.SetIsFilled(False)
    b.Add(z)
    return z


def zones(b, nets):
    full = (BX0, BY0, BX1, BY1)
    add_zone(b, 'GND', pcbnew.In1_Cu, full, nets, 0)
    add_zone(b, 'GND', pcbnew.In2_Cu, full, nets, 0)
    assert set(REGION_POLY) == set(REGIONS)
    for n, poly in REGION_POLY.items():
        add_zone(b, n, pcbnew.In2_Cu, poly, nets, 2)
    # second review P7: the 7.4 A input path as F.Cu pours on top of the 2.0 mm tracks (cooling copper for F1); no copper under the fuse body
    add_zone(b, 'VIN_RAW', pcbnew.F_Cu, [(242.3, 98.2), (246.0, 98.2), (246.0, 111.2), (240.3, 111.2), (240.3, 102.0), (242.3, 102.0)], nets, 1)
    add_zone(b, 'VIN_F', pcbnew.F_Cu, [(230.8, 93.0), (235.8, 93.0), (235.8, 96.4), (239.75, 96.4), (239.75, 101.5), (236.45, 101.5),
                                       (236.45, 98.9), (233.2, 98.9), (233.2, 96.4), (230.8, 96.4)], nets, 1)
    add_zone(b, 'GND', pcbnew.F_Cu, full, nets, 0)
    add_zone(b, 'GND', pcbnew.B_Cu, full, nets, 0)


def gnd_stitch(b, nets):
    """Second review L7/L4: one GND return via next to every high-speed layer-change via, and a GND stitching grid around the GNSS
    receiver. Runs after routing and before the zones; every site is checked against all pads, all vias and all non-GND tracks."""
    mm = pcbnew.ToMM
    segs, vias, pads = [], [], []
    for t in b.GetTracks():
        if t.GetClass() == 'PCB_VIA':
            vias.append((mm(t.GetPosition().x), mm(t.GetPosition().y), t.GetNetname()))
        elif t.GetNetname() != 'GND':
            s, e = t.GetStart(), t.GetEnd()
            segs.append((mm(s.x), mm(s.y), mm(e.x), mm(e.y), mm(t.GetWidth()) / 2, t.GetNetname() in P1PIN))
    for f in b.GetFootprints():
        for p in f.Pads():
            bb = p.GetBoundingBox()
            pads.append((mm(bb.GetLeft()), mm(bb.GetTop()), mm(bb.GetRight()), mm(bb.GetBottom())))
    u2 = b.FindFootprintByReference('U2').GetBoundingBox(False, False)
    keep = [r for rs in REGIONS.values() for r in rs] + [(mm(u2.GetLeft()), mm(u2.GetTop()), mm(u2.GetRight()), mm(u2.GetBottom()))]

    def dseg(x, y, s):
        x0, y0, x1, y1 = s[:4]; dx, dy = x1 - x0, y1 - y0; l2 = dx * dx + dy * dy
        t = 0.0 if l2 == 0 else max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / l2))
        return math.hypot(x - x0 - t * dx, y - y0 - t * dy)

    def free(x, y):
        if not (BX0 + 1.0 < x < BX1 - 1.0 and BY0 + 1.0 < y < BY1 - 1.0): return False
        if any(x0 - 0.5 < x < x1 + 0.5 and y0 - 0.5 < y < y1 + 0.5 for x0, y0, x1, y1 in pads): return False
        if any(math.hypot(x - vx, y - vy) < 0.85 for vx, vy, _ in vias): return False
        return all(dseg(x, y, s) >= s[4] + 0.25 + (0.4 if s[5] else 0.2) for s in segs)

    def near_gnd(x, y, r):
        return any(n == 'GND' and math.hypot(x - vx, y - vy) < r for vx, vy, n in vias)

    def put(x, y):
        via(b, 'GND', x, y, nets, lock=True); vias.append((x, y, 'GND'))

    hs_n, grid_n, miss = 0, 0, []
    for vx, vy, n in list(vias):
        if n not in P1PIN or near_gnd(vx, vy, 1.0): continue
        for r, k in [(r, k) for r in (0.9, 1.0, 1.1, 1.25) for k in range(16)]:
            x, y = round(vx + r * math.cos(k * math.pi / 8), 3), round(vy + r * math.sin(k * math.pi / 8), 3)
            if free(x, y):
                put(x, y); hs_n += 1; break
        else: miss.append(n)
    for i in range(15):                                   # 3 mm grid, x 190..232, y 87.5..102.5 (within about 15 mm of U80 / J4)
        for j in range(6):
            x, y = 190.0 + 3.0 * i, 87.5 + 3.0 * j
            if any(x0 - 0.6 < x < x1 + 0.6 and y0 - 0.6 < y < y1 + 0.6 for x0, y0, x1, y1 in keep) or near_gnd(x, y, 2.0): continue
            for dx, dy in ((0, 0), (0.6, 0), (-0.6, 0), (0, 0.6), (0, -0.6), (0.6, 0.6), (-0.6, -0.6), (0.6, -0.6), (-0.6, 0.6)):
                if free(x + dx, y + dy):
                    put(x + dx, y + dy); grid_n += 1; break
    print('gnd_stitch: %d HS return vias, %d GNSS stitching vias; no free site next to: %s' % (hs_n, grid_n, miss))


def silk(b):
    """Second review L12: polarity and pin functions at J2 / J1, board name, bottom-side outline and pin-1 dot for P1."""
    mm = pcbnew.ToMM

    def text(s, x, y, layer=pcbnew.F_SilkS, h=1.0):
        t = pcbnew.PCB_TEXT(b); t.SetText(s); t.SetLayer(layer); t.SetPosition(V2(x, y))
        t.SetTextSize(pcbnew.VECTOR2I(FM(h), FM(h))); t.SetTextThickness(FM(0.15))
        if layer == pcbnew.B_SilkS: t.SetMirrored(True)
        b.Add(t)
    text('+15V', 161.6, 125.0); text('GND', 161.9, 122.5)                       # J2 pin 1 / pin 2, top side
    text('J2 +15V', 159.5, 125.0, pcbnew.B_SilkS); text('J2 GND', 159.5, 122.5, pcbnew.B_SilkS)
    text('J1 9-32V', 229.0, 104.2, pcbnew.B_SilkS)                              # J1 legend on the bottom side, one line per pin row
    for k, s in enumerate(('1 VIN  6 GND', '2 VIN  7 GND', '3 IGN  8 GND', '4 CAN0H 9 CAN0L', '5 CAN1H 10 CAN1L')):
        text(s, 229.0, 107.0 + 3.0 * k, pcbnew.B_SilkS, 0.9)
    text('VEHICLE EXPANSION VEB 2026-11', 196.0, 118.0, pcbnew.B_SilkS, 1.2)
    f = b.FindFootprintByReference('P1'); bb = f.GetBoundingBox(False, False)
    p1 = [p for p in f.Pads() if p.GetNumber() == '1'][0].GetPosition()
    x0, y0, x1, y1 = mm(bb.GetLeft()) - 0.2, mm(bb.GetTop()) - 0.2, mm(bb.GetRight()) + 0.2, mm(bb.GetBottom()) + 0.2
    r = pcbnew.PCB_SHAPE(b); r.SetShape(pcbnew.SHAPE_T_RECT); r.SetStart(V2(x0, y0)); r.SetEnd(V2(x1, y1))
    r.SetLayer(pcbnew.B_SilkS); r.SetWidth(FM(0.15)); b.Add(r)
    cx = x0 - 0.6 if mm(p1.x) < (x0 + x1) / 2 else x1 + 0.6
    c = pcbnew.PCB_SHAPE(b); c.SetShape(pcbnew.SHAPE_T_CIRCLE); c.SetCenter(V2(cx, mm(p1.y))); c.SetEnd(V2(cx + 0.3, mm(p1.y)))
    c.SetFilled(True); c.SetLayer(pcbnew.B_SilkS); c.SetWidth(FM(0.1)); b.Add(c)


def fill(b):
    b.BuildConnectivity()
    pcbnew.ZONE_FILLER(b).Fill(b.Zones())


def drc(b, path):
    pcbnew.WriteDRCReport(b, path, pcbnew.EDA_UNITS_MILLIMETRES, True)
    s = open(path).read()
    e = re.search(r'Found (\d+) DRC violations', s); u = re.search(r'Found (\d+) unconnected pads', s)
    viol = s.split('unconnected pads')[0]            # violations section only
    errs = len(re.findall(r'Severity: error', viol)); warns = len(re.findall(r'Severity: warning', viol))
    return errs, (int(u.group(1)) if u else -1), warns


def write_project():
    pw, uw = HS_FINAL_W[PCIE_RW], HS_FINAL_W[USB_RW]                                  # drawn pair widths: PCIe, USB
    pg, ug = round(HS_PITCH[PCIE_RW] - pw, 3), round(HS_PITCH[USB_RW] - uw, 3)        # and the gaps that follow
    pro = {
        "board": {"design_settings": {
            "defaults": {"board_outline_line_width": 0.1, "copper_line_width": 0.2},
            "rules": {"min_clearance": 0.1, "min_track_width": 0.1, "min_via_diameter": 0.45, "min_through_hole_diameter": 0.3,
                      "min_via_annular_width": 0.075, "min_copper_edge_clearance": 0.3, "min_hole_to_hole": 0.25,
                      "min_hole_clearance": 0.15, "min_resolved_spokes": 1, "min_silk_clearance": 0.0, "min_text_height": 0.6},
            "track_widths": [0.0, 0.15, 0.2, uw, pw, 0.5, 0.8, 1.2, 1.5, 2.0],
            "via_dimensions": [{"diameter": 0.0, "drill": 0.0}, {"diameter": 0.5, "drill": 0.3}],
            "diff_pair_dimensions": [{"gap": 0.0, "via_gap": 0.0, "width": 0.0}, {"gap": pg, "via_gap": 0.3, "width": pw},
                                     {"gap": ug, "via_gap": 0.3, "width": uw}]}},
        "meta": {"filename": "vehicle_expansion.kicad_pro", "version": 1},
        "net_settings": {
            "classes": [
                {"name": "Default", "clearance": 0.1, "track_width": 0.15, "via_diameter": 0.5, "via_drill": 0.3,
                 "diff_pair_width": 0.2, "diff_pair_gap": 0.15, "microvia_diameter": 0.3, "microvia_drill": 0.1,
                 "bus_width": 12, "line_style": 0, "schematic_color": "rgba(0, 0, 0, 0.000)", "pcb_color": "rgba(0, 0, 0, 0.000)",
                 "wire_width": 6},
                {"name": "PCIe85", "clearance": 0.1, "track_width": pw, "via_diameter": 0.5, "via_drill": 0.3,
                 "diff_pair_width": pw, "diff_pair_gap": pg, "microvia_diameter": 0.3, "microvia_drill": 0.1,
                 "bus_width": 12, "line_style": 0, "schematic_color": "rgba(0, 0, 0, 0.000)", "pcb_color": "rgba(0, 0, 0, 0.000)",
                 "wire_width": 6},
                {"name": "USB90", "clearance": 0.1, "track_width": uw, "via_diameter": 0.5, "via_drill": 0.3,
                 "diff_pair_width": uw, "diff_pair_gap": ug, "microvia_diameter": 0.3, "microvia_drill": 0.1,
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
                                 [{"netclass": "Power", "pattern": n} for n in HV_NETS]},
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


def padxy(fps, ref, num):
    for p in fps[ref].Pads():
        if p.GetNumber() == num: return (R.mm(p.GetPosition().x), R.mm(p.GetPosition().y))
    raise KeyError(ref + '.' + num)


def hand_tracks(b, fps, nets):
    """Locked low-speed tracks that the maze router cannot make reliably (placed before the fanout vias)."""
    # BMI088 VDDIO: U70.11 -> C71.1. Without it the fanout puts a GND via right below the 0.25 mm pad and boxes it in.
    a = padxy(fps, 'U70', '11'); c = padxy(fps, 'C71', '1')
    dx = c[0] - a[0]
    trk(b, '1V8', pcbnew.F_Cu, [a, (a[0], c[1] - 0.47 - abs(dx)), (c[0], c[1] - 0.47), c], 0.2, nets)
    # C71.1 -> R71.1 (45 degrees across the channel between the P1 pad rows): the router loses this one to rip-up loops.
    r = padxy(fps, 'R71', '1')
    trk(b, '1V8', pcbnew.F_Cu, [c, (r[0] + 0.03, c[1] + (c[0] - r[0] - 0.03)), (r[0] + 0.03, r[1]), r], 0.2, nets)
    trk(b, '1V8', pcbnew.F_Cu, [r, padxy(fps, 'R70', '1')], 0.2, nets)      # R71.1 -> R70.1 straight (R70 sits below R71)
    F = pcbnew.F_Cu
    # USB VBUS (1.45 A limit): U90.1 -> J5.1 direct, 0.6 mm, with a tee to C93.1. The router necked this path down to 0.15 mm between
    # the P1 peg hole (145.25,116.15) and a GND via. y = 117.45 keeps 0.27 mm to the peg hole and 0.24 mm to C93.2.
    a = padxy(fps, 'U90', '1'); j = padxy(fps, 'J5', '1'); c = padxy(fps, 'C93', '1'); y = 117.45
    trk(b, 'VBUS_A', F, [a, (a[0], y + 0.5), (a[0] + 0.5, y), (j[0] - (y - j[1]), y), j], 0.6, nets)
    trk(b, 'VBUS_A', F, [c, (c[0], y)], 0.5, nets)
    # Input TVS D1 -> Q1 source (F1.2 side): 1.5 mm on F.Cu. The router made this link through two single vias and a 0.15 mm neck.
    d = padxy(fps, 'D1', '1'); q = padxy(fps, 'Q1', '3')
    trk(b, 'VIN_F', F, [d, (q[0], d[1] + (q[0] - d[0])), q], 1.5, nets)
    # Review S5, buck U3 input loop: HF capacitor C32 tied to VIN (pin 2) and PGND (pin 1) with 0.6 mm F.Cu tracks
    # (pad height 0.6 mm), loop about 2.0 x 1.4 mm. Before, C32 reached U3 only through vias and the In2/In1 planes.
    v = padxy(fps, 'U3', '2'); c1 = padxy(fps, 'C32', '1')
    trk(b, '15V', F, [v, (c1[0] + 0.75, v[1]), (c1[0] + 0.75 - abs(c1[1] - v[1]), c1[1]), c1], 0.6, nets)
    g1 = padxy(fps, 'U3', '1'); c2 = padxy(fps, 'C32', '2')
    trk(b, 'GND', F, [g1, (c2[0] + 0.75, g1[1]), (c2[0] + 0.75 - abs(c2[1] - g1[1]), c2[1]), c2], 0.6, nets)
    # Second review P2/L9 (pass 3): L1 is turned by 180 degrees (rot 270) so that its switch-node pad faces U3 pin 8. The switch node is one
    # locked 1.2 mm F.Cu track U3.8 -> C33.2 -> L1.1 without vias (about 5.5 mm). The output goes from L1.2 on a 1.8 mm F.Cu track to
    # C38.1 / C35.1 and through five vias into the In2 3V3_M2 region. The FB sense R30.1 joins the output at L1.2 (not under L1).
    s8 = padxy(fps, 'U3', '8')
    trk(b, 'BUCK_SW', F, [s8, (s8[0] + 0.3, 96.7), (160.6, 96.7), (161.9, 95.4), (163.0, 95.4)], 1.2, nets)
    trk(b, '3V3_M2', F, [(165.0, 100.2), (167.2, 100.2), (168.6, 98.8), (168.6, 95.4)], 1.8, nets)
    trk(b, '3V3_M2', F, [(168.6, 95.4), (168.6, 93.3)], 1.5, nets)
    trk(b, '3V3_M2', F, [(167.4, 95.6), (167.4, 93.3)], 1.2, nets)
    for vx, vy in ((168.1, 92.95), (168.1, 93.85), (168.1, 94.75), (167.3, 93.4), (167.3, 94.3)):
        via(b, '3V3_M2', vx, vy, nets, lock=True)
    r30 = padxy(fps, 'R30', '1')
    trk(b, '3V3_M2', F, [r30, (r30[0] + 1.3, r30[1]), (r30[0] + 3.2, r30[1] - 1.9)], 0.2, nets)
    if 'L11' not in os.environ.get('VEB_SKIP', ''):
        # Second review L11 (pass 4): 100 nF C53 (5V) and C54 (3V3) on the bottom side under U50. Each supply pin gets a short F.Cu stub
        # and a via next to the capacitor pad; both GND pads share one GND via between them (In1 GND plane is 0.2 mm below F.Cu).
        B = pcbnew.B_Cu
        p3 = padxy(fps, 'U50', '3'); p5 = padxy(fps, 'U50', '5')
        c53 = {n: padxy(fps, 'C53', n) for n in '12'}; c54 = {n: padxy(fps, 'C54', n) for n in '12'}
        v5 = (224.55, 125.60); v3 = (226.55, 126.20); vg = (225.50, 127.60)
        hi = lambda c: min(c.values(), key=lambda q: q[1]); lo = lambda c: max(c.values(), key=lambda q: q[1])
        assert hi(c53) == c53['1'] and hi(c54) == c54['1'], 'C53 / C54: pad 1 (supply) must be the upper pad'
        trk(b, '5V', F, [p3, (224.15, p3[1] - 0.23), v5], 0.4, nets); via(b, '5V', v5[0], v5[1], nets, lock=True)
        trk(b, '5V', B, [v5, c53['1']], 0.5, nets)
        trk(b, '3V3', F, [p5, (227.4, p5[1]), (v3[0], 126.65), v3], 0.4, nets); via(b, '3V3', v3[0], v3[1], nets, lock=True)
        trk(b, '3V3', B, [v3, c54['1']], 0.5, nets)
        via(b, 'GND', vg[0], vg[1], nets, lock=True)
        trk(b, 'GND', B, [c53['2'], vg], 0.4, nets); trk(b, 'GND', B, [c54['2'], vg], 0.4, nets)
    if 'L7' not in os.environ.get('VEB_SKIP', ''):
        # Second review L7 (pass 3): GND return vias in line with the high-speed via columns, fed from the P1 GND pins 13, 19 (odd row,
        # between TX0 / CLK / USB3 TX) and 10, 22 (even row, between RX1 / RX0 and next to USB3 RX): 0.8 mm from the nearest signal via.
        for pin, vx in ((13, 140.2), (19, 140.2), (10, 147.3), (22, 147.3)):
            p = p1pad(pin)
            via(b, 'GND', vx, p[1], nets, lock=True); trk(b, 'GND', pcbnew.B_Cu, [p, (vx, p[1])], 0.29, nets)
    if 'L2' not in os.environ.get('VEB_SKIP', ''):
        # Second review L2 (pass 3): C83 and L80 are turned by 180 degrees; the RF path U80.11 -> C83 -> J4.1 is a straight F.Cu line
        # without vias, the bias inductor tees off at C83.1, and five GND vias fence the line.
        u = padxy(fps, 'U80', '11'); c2 = padxy(fps, 'C83', '2'); c1 = padxy(fps, 'C83', '1'); j = padxy(fps, 'J4', '1')
        trk(b, 'GNSS_RF', F, [u, c2], RFW, nets)
        trk(b, 'ANT', F, [c1, (j[0] - 1.15, c1[1]), (j[0] - 0.65, j[1]), j], RFW, nets)
        trk(b, 'ANT', F, [padxy(fps, 'L80', '2'), c1], RFW, nets)
        for x, y in ((211.3, 99.3), (211.3, 101.7), (212.7, 101.7), (213.6, 101.5), (213.6, 99.0)):
            via(b, 'GND', x, y, nets, lock=True)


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
    for dx in (-0.6, 0.6):                      # U3 (LMR33630) exposed pad: 6 thermal vias into In1/In2 GND
        for dy in (-1.1, 0.0, 1.1):
            via(b, 'GND', 155.0 + dx, 98.8 + dy, nets, lock=True)
    hand_tracks(b, fps, nets)
    netid = {}
    for i, n in enumerate(sorted(nets)):
        netid[n] = i + 1
    assert len(netid) < 250
    g = build_grid(b, netid)
    ff = fanout(b, g, netid, nets, log)
    hsn = set(P1PIN)
    allnets = [n for n in nets if n not in hsn and n not in FANOUT_NETS and n not in HAND_NETS]
    wide = [n for n in allnets if n in D.POWER_W]
    order = sorted([n for n in allnets if n not in D.POWER_W], key=lambda n: netspan(b, n)) + \
        sorted(wide, key=lambda n: -D.POWER_W[n])
    if '--wide-first' in sys.argv:
        order = sorted(wide, key=lambda n: -D.POWER_W[n]) + [n for n in order if n not in wide]
    order = prio + [n for n in order if n not in prio]
    failed = route_nets(b, g, netid, nets, order, log, ff)
    log.append('route failures: %s (%.0fs)' % (failed, time.time() - t0))
    print('\n'.join(log))
    return b, nets, failed, hs


def neck_report(b):
    """Length of router track narrower than 0.3 mm per power net (the router necks down where the full width does not fit)."""
    out = {}
    for t in b.GetTracks():
        n = t.GetNetname()
        if t.GetClass() == 'PCB_VIA' or n not in D.POWER_W or D.POWER_W[n] < 0.5: continue
        w = R.mm(t.GetWidth())
        if w < 0.3:
            o = out.setdefault(n, [0.0, 9.9]); o[0] += R.mm(t.GetLength()); o[1] = min(o[1], w)
    return {n: (round(v[0], 2), v[1]) for n, v in out.items()}


def main():
    import tempfile, shutil
    t0 = time.time()
    if '--place-only' in sys.argv:
        b = setup_board(); fps, nets = place(b); print(courtyard_check(fps)); return
    force = '--force' in sys.argv
    prio = [n for n in sys.argv[1:] if not n.startswith('-')]
    best = None
    for it in range(int(os.environ.get('VEB_ITERS', '2'))):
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
    print('power tracks narrower than 0.3 mm (net: length mm, min width):', neck_report(b))
    gnd_stitch(b, nets)
    print('pairs drawn at the final width: %d track segments' % narrow_hs(b))
    zones(b, nets)
    silk(b)
    pro_file = os.path.join(KDIR, 'vehicle_expansion.kicad_pro')
    pro_old = open(pro_file, 'rb').read() if os.path.exists(pro_file) else None

    def keep_project():                  # the candidate is not saved: the project file goes back to that of the saved board
        if pro_old is not None:
            with open(pro_file, 'wb') as fh: fh.write(pro_old)

    write_project()
    # candidate board is built and checked in a temporary directory; the saved board is replaced only if it is not worse
    tmpd = tempfile.mkdtemp(prefix='veb_')
    for fn in ('vehicle_expansion.kicad_pro', 'fp-lib-table'): shutil.copy(os.path.join(KDIR, fn), tmpd)
    shutil.copytree(os.path.join(KDIR, 'VEB.pretty'), os.path.join(tmpd, 'VEB.pretty'))
    cand = os.path.join(tmpd, 'vehicle_expansion.kicad_pcb')
    pcbnew.SaveBoard(cand, b)
    b = pcbnew.LoadBoard(cand)
    fill(b)
    pcbnew.SaveBoard(cand, b)
    rep = os.path.join(tmpd, 'drc_report.txt')
    errs, unc, warns = drc(b, rep)
    new = {'drc_errors': errs, 'unconnected': unc, 'drc_warnings': warns, 'route_failures': len(failed)}
    print('candidate: DRC errors %d, unconnected %d, warnings %d' % (errs, unc, warns))
    if '--no-save' in sys.argv:
        print('NOT SAVED (--no-save): candidate and DRC report in %s' % tmpd)
        print(open(rep).read().split('unconnected pads')[1][:1500])
        keep_project()
        return
    stf = os.path.join(KDIR, 'build_status.json')
    old = json.load(open(stf)) if os.path.exists(stf) and os.path.exists(OUT) else None
    if old is not None and errs + unc > old['drc_errors'] + old['unconnected'] and not force:
        print('REJECTED: worse than the saved board %s. Saved board kept; candidate and its DRC report are in %s '
              '(use --force after a design change that makes the saved board obsolete)' % (old, tmpd))
        keep_project()
        sys.exit(2)
    shutil.copy(cand, OUT)
    os.makedirs(FAB, exist_ok=True)
    shutil.copy(rep, os.path.join(FAB, 'drc_report.txt'))
    json.dump(new, open(stf, 'w'))
    with open(os.path.join(FAB, 'hs_lengths.txt'), 'w') as fh:
        fh.write('pair P_len_mm N_len_mm P-N_mm vias_P vias_N\n')
        for r in hs: fh.write(' '.join(str(x) for x in r) + '\n')
    print('SAVED %s: DRC errors %d, unconnected %d (%.0fs)' % (OUT, errs, unc, time.time() - t0))


def netspan(b, n):
    xs, ys = [], []
    for f in b.GetFootprints():
        for p in f.Pads():
            if p.GetNetname() == n:
                xs.append(R.mm(p.GetPosition().x)); ys.append(R.mm(p.GetPosition().y))
    return (max(xs) - min(xs) + max(ys) - min(ys)) if xs else 0


if __name__ == '__main__':
    main()
