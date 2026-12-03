#!/usr/bin/env python3
"""Impedance of the controlled lines of the vehicle expansion board, from a 2D field calculation.

Quasi-static boundary-element solution of the cross-section of a surface microstrip (single line or edge-coupled pair)
over the L2 ground plane. The unknown is the total surface charge on the conductor surfaces and on the dielectric
boundaries; the kernel is the free-space one with an image in the ground plane, so the ground plane is infinite and no
box cuts the field off. The capacitance per length is computed twice, with the dielectrics and with air only, and
Z = 1 / (c * sqrt(C * C_air)).

The cross-section follows the calculation parameters that JLCPCB publishes for its impedance calculator
(https://jlcpcb.com/help/article/user-guide-to-the-jlcpcb-impedance-calculator): outer copper 1.6 mil, trace top width
= base width - 0.7 mil, solder mask 0.6 mil on copper and 1.2 mil on the laminate and between traces, mask Dk 3.8.
Stackup JLC04161H-7628 (https://jlcpcb.com/impedance): L1 to L2 prepreg 0.2104 mm, Dk 4.4. The drawn width is taken as
the base width of the trace.

Every line is calculated with and without the F.Cu ground pour 0.2 mm beside it (zone clearance in build_pcb.py), because
the pour runs beside the tracks over only part of their length (scripts/pour_coverage.py, fab/pour_coverage.txt).

Usage:  python3 scripts/impedance_check.py > fab/impedance.txt
Needs numpy. Runs for about one minute. LINES must follow HS_FINAL_W, HS_PITCH and RFW of build_pcb.py, and ROUTED its
PCIE_RW, USB_RW and HS_PITCH.
"""
import math

import numpy as np

ETA0 = 376.730313668
MIL = 0.0254

H_PREPREG = 0.2104           # mm, L1 to L2 (JLC04161H-7628)
ER_PREPREG = 4.4
T_CU = 1.6 * MIL             # mm, outer copper in JLCPCB's calculation
TOP_NARROWER = 0.7 * MIL     # mm, trace top width = base width - this
ER_MASK = 3.8
MASK_ON_CU = 0.6 * MIL       # mm
MASK_ON_LAM = 1.2 * MIL      # mm, on the laminate and between traces
POUR_GAP = 0.2               # mm, zone clearance in build_pcb.py
JLC_REPORT = 'https://www.eevblog.com/forum/beginners/controlled-impdance-jlcpcb-vs-kicad-calcs/'

JLC = dict(h=H_PREPREG, er=ER_PREPREG, t=T_CU, inset=TOP_NARROWER / 2, er_mask=ER_MASK, mask_cu=MASK_ON_CU, mask_lam=MASK_ON_LAM)
# the same lines as a plain rectangle of the nominal 1 oz thickness under a thinner mask, for comparison
RECT = dict(h=H_PREPREG, er=ER_PREPREG, t=0.035, inset=0.0, er_mask=ER_MASK, mask_cu=0.015, mask_lam=0.020)

LINES = (
    # name, target ohm, width, gap (None = single ended)
    ('PCIe pairs (PCIE2_TX0/1, RX0/1, CLK)', 85.0, 0.28, 0.16),
    ('USB pairs (USBSS_TX, USBSS_RX, USB_D)', 90.0, 0.25, 0.16),
    ('GNSS RF line (GNSS_RF, ANT)', 50.0, 0.30, None),
)
ROUTED = (('PCIe', 0.29, 0.15), ('USB', 0.26, 0.15))      # name, width, gap at which build_pcb.py routes the pairs before it
                                                           # narrows them; printed for comparison only


def _graded(length, d0, ratio, dmax, ends):
    """Panel boundaries 0..length: panel size d0 at the graded end(s), growing by ratio up to dmax."""
    def side(lh):
        s, d, tot = [], d0, 0.0
        while tot + d < lh:
            s.append(d); tot += d; d = min(d * ratio, dmax)
        rem = lh - tot
        if not s or rem > 0.5 * s[-1]:
            s.append(rem)
        else:
            s[-1] += rem
        return np.array(s)
    if ends == 'both':
        a = side(length / 2.0)
        sizes = np.concatenate([a, a[::-1]])
    elif ends == 'start':
        sizes = side(length)
    else:
        sizes = side(length)[::-1]
    x = np.concatenate([[0.0], np.cumsum(sizes)])
    return x * (length / x[-1])


class Panels:
    """Straight panels of a cross-section. kind 0 = conductor surface (cid, eadj = permittivity outside the copper),
    kind 1 = dielectric boundary (el = permittivity on the left of the direction of travel, er = on the right)."""

    def __init__(self):
        self.a, self.b, self.kind, self.cid, self.eadj, self.el, self.er = [], [], [], [], [], [], []

    def seg(self, p0, p1, kind, mesh, ends='both', cid=-1, eadj=1.0, el=1.0, er=1.0):
        p0, p1 = np.array(p0, float), np.array(p1, float)
        length = float(np.hypot(*(p1 - p0)))
        if length <= 0:
            return
        x = _graded(length, mesh[0], mesh[1], mesh[2], ends)
        tdir = (p1 - p0) / length
        for i in range(len(x) - 1):
            self.a.append(p0 + tdir * x[i]); self.b.append(p0 + tdir * x[i + 1])
            self.kind.append(kind); self.cid.append(cid); self.eadj.append(eadj); self.el.append(el); self.er.append(er)

    def done(self):
        for k in ('a', 'b', 'kind', 'cid', 'eadj', 'el', 'er'):
            setattr(self, k, np.array(getattr(self, k)))
        d = self.b - self.a
        self.len = np.hypot(d[:, 0], d[:, 1])
        self.t = d / self.len[:, None]
        self.n = np.stack([-self.t[:, 1], self.t[:, 0]], axis=1)       # normal to the left of the direction of travel
        self.mid = 0.5 * (self.a + self.b)
        return self


def _influence(pts, a, t, n, length):
    """Potential and field at pts (N, 2) of panels (M) that carry a unit charge density."""
    dx = pts[:, None, 0] - a[None, :, 0]; dy = pts[:, None, 1] - a[None, :, 1]
    xi = dx * t[None, :, 0] + dy * t[None, :, 1]
    eta = dx * n[None, :, 0] + dy * n[None, :, 1]
    eta = np.where(np.abs(eta) < 1e-10 * length[None, :], 0.0, eta)    # points on the line of the panel: principal value
    u1 = -xi; u2 = length[None, :] - xi
    ae = np.abs(eta)
    r1 = u1 * u1 + eta * eta; r2 = u2 * u2 + eta * eta
    tiny = 1e-300
    f1 = 0.5 * u1 * np.log(r1 + tiny) - u1 + ae * np.arctan2(u1, ae)
    f2 = 0.5 * u2 * np.log(r2 + tiny) - u2 + ae * np.arctan2(u2, ae)
    phi = -(f2 - f1) / (2 * np.pi)
    et = np.log((r1 + tiny) / (r2 + tiny)) / (4 * np.pi)
    en = np.sign(eta) * (np.arctan2(u2, ae) - np.arctan2(u1, ae)) / (2 * np.pi)
    return phi, et * t[None, :, 0] + en * n[None, :, 0], et * t[None, :, 1] + en * n[None, :, 1]


def _charges(m, volts, air):
    """Free charge per length on every conductor, in units of eps0 * volt, for the conductor voltages {cid: V}."""
    idx = np.where(m.kind == 0)[0] if air else np.arange(len(m.len))
    a, t, n, length, pts, kind, cid = m.a[idx], m.t[idx], m.n[idx], m.len[idx], m.mid[idx], m.kind[idx], m.cid[idx]
    phi, ex, ey = _influence(pts, a, t, n, length)
    ai = a * np.array([1.0, -1.0]); ti = t * np.array([1.0, -1.0])    # image in the ground plane y = 0, opposite charge
    ni = np.stack([-ti[:, 1], ti[:, 0]], axis=1)
    phi2, ex2, ey2 = _influence(pts, ai, ti, ni, length)
    pot = phi - phi2
    en = (ex - ex2) * n[:, 0][:, None] + (ey - ey2) * n[:, 1][:, None]
    mat = np.empty_like(pot)
    con = kind == 0
    mat[con, :] = pot[con, :]                                          # conductor panel: potential = V
    if not air:
        die = ~con                                                     # dielectric panel: normal D is continuous
        e2, e1 = m.el[idx][die], m.er[idx][die]
        mat[die, :] = (e2 - e1)[:, None] * en[die, :]
        di = np.where(die)[0]
        mat[di, di] += 0.5 * (e1 + e2)
    rhs = np.zeros(len(idx))
    for c, v in volts.items():
        rhs[con & (cid == c)] = v
    sol = np.linalg.solve(mat, rhs)
    eadj = np.ones(len(idx)) if air else m.eadj[idx]
    return {c: float(np.sum(eadj[con & (cid == c)] * sol[con & (cid == c)] * length[con & (cid == c)])) for c in volts}


def _section(w, gap, pour_gap, h, er, t, inset, er_mask, mask_cu, mask_lam, mask, fine, xmax=10.0):
    """Panels of the cross-section. Conductors: 1 = left or only trace, 2 = right trace, 0 = pour (grounded)."""
    m = Panels()
    yh, yt, yl, yc = h, h + t, h + mask_lam, h + t + mask_cu
    em = er_mask if mask else 1.0
    mc, d = mask_cu, inset
    near = (1e-4 / fine, 1.25, 0.004 / fine)                           # smallest panel, growth, largest panel (mm)
    far = (1e-4 / fine, 1.3, 0.2)
    traces = [(-w / 2, w / 2, 1)] if gap is None else [(-gap / 2 - w, -gap / 2, 1), (gap / 2, gap / 2 + w, 2)]
    xl, xr = traces[0][0], traces[-1][1]
    copper = list(traces)
    if pour_gap is not None:
        copper = [(-xmax, xl - pour_gap, 0)] + copper + [(xr + pour_gap, xmax, 0)]
    for x0, x1, cid in copper:
        if cid != 0:
            m.seg((x0, yh), (x1, yh), 0, near, cid=cid, eadj=er)
            m.seg((x0 + d, yt), (x1 - d, yt), 0, near, cid=cid, eadj=em)
            m.seg((x0, yh), (x0 + d, yt), 0, near, cid=cid, eadj=em)
            m.seg((x1, yh), (x1 - d, yt), 0, near, cid=cid, eadj=em)
            if mask:
                m.seg((x0 + d - mc, yc), (x1 - d + mc, yc), 1, near, el=1.0, er=em)
        else:
            xe, end, s = (x1, -xmax, -1.0) if x0 == -xmax else (x0, xmax, 1.0)
            m.seg((xe, yh), (end, yh), 0, far, ends='start', cid=0, eadj=er)
            m.seg((xe + s * d, yt), (end, yt), 0, far, ends='start', cid=0, eadj=em)
            m.seg((xe, yh), (xe + s * d, yt), 0, near, cid=0, eadj=em)
            if mask:
                p0, p1 = (xe + s * d - s * mc, yc), (end, yc)
                if s > 0:
                    m.seg(p0, p1, 1, far, ends='start', el=1.0, er=em)
                else:
                    m.seg(p1, p0, 1, far, ends='end', el=1.0, er=em)
    for (_, xa, _), (xb, _, _) in zip(copper[:-1], copper[1:]):        # laminate between two pieces of copper
        if mask:
            m.seg((xa, yh), (xb, yh), 1, near, el=em, er=er)
            m.seg((xa - d + mc, yc), (xa + mc, yl), 1, near, el=1.0, er=em)
            m.seg((xa + mc, yl), (xb - mc, yl), 1, near, el=1.0, er=em)
            m.seg((xb - mc, yl), (xb + d - mc, yc), 1, near, el=1.0, er=em)
        else:
            m.seg((xa, yh), (xb, yh), 1, near, el=1.0, er=er)
    if pour_gap is None:                                               # open laminate on both sides
        for xe, s in ((xr, 1.0), (xl, -1.0)):
            end = s * xmax
            if mask and s > 0:
                m.seg((xe, yh), (end, yh), 1, far, ends='start', el=em, er=er)
                m.seg((xe - d + mc, yc), (xe + mc, yl), 1, near, el=1.0, er=em)
                m.seg((xe + mc, yl), (end, yl), 1, far, ends='start', el=1.0, er=em)
            elif mask:
                m.seg((end, yh), (xe, yh), 1, far, ends='end', el=em, er=er)
                m.seg((xe - mc, yl), (xe + d - mc, yc), 1, near, el=1.0, er=em)
                m.seg((end, yl), (xe - mc, yl), 1, far, ends='end', el=1.0, er=em)
            elif s > 0:
                m.seg((xe, yh), (end, yh), 1, far, ends='start', el=1.0, er=er)
            else:
                m.seg((end, yh), (xe, yh), 1, far, ends='end', el=1.0, er=er)
    return m.done()


def solve(w, gap=None, pour_gap=POUR_GAP, mask=True, fine=1.0, **model):
    """Impedance in ohm: Z0 of a single line (gap None) or Zdiff = 2 * Z_odd of a pair. model: keys of JLC."""
    p = dict(JLC, **model)
    m = _section(w, gap, pour_gap, p['h'], p['er'], p['t'], p['inset'], p['er_mask'], p['mask_cu'], p['mask_lam'], mask, fine)
    volts = {1: 1.0, 0: 0.0} if gap is None else {1: 1.0, 2: -1.0, 0: 0.0}
    q, q0 = _charges(m, volts, False)[1], _charges(m, volts, True)[1]
    z = ETA0 / math.sqrt(q * q0)
    return z if gap is None else 2.0 * z


def hammerstad_jensen(w, h, er, t):
    """Closed form of Hammerstad and Jensen (1980) for a single microstrip line with strip thickness t, no mask."""
    def z01(u):
        f = 6.0 + (2 * math.pi - 6.0) * math.exp(-(30.666 / u) ** 0.7528)
        return ETA0 / (2 * math.pi) * math.log(f / u + math.sqrt(1.0 + (2.0 / u) ** 2))

    def eeff(u, e):
        a = 1.0 + math.log((u ** 4 + (u / 52.0) ** 2) / (u ** 4 + 0.432)) / 49.0 + math.log(1.0 + (u / 18.1) ** 3) / 18.7
        b = 0.564 * ((e - 0.9) / (e + 3.0)) ** 0.053
        return (e + 1.0) / 2.0 + (e - 1.0) / 2.0 * (1.0 + 10.0 / u) ** (-a * b)

    u, th = w / h, t / h
    du1 = th / math.pi * math.log(1.0 + 4.0 * math.e / (th / math.tanh(math.sqrt(6.517 * u)) ** 2))
    dur = 0.5 * (1.0 + 1.0 / math.cosh(math.sqrt(er - 1.0))) * du1
    return z01(u + dur) / math.sqrt(eeff(u + dur, er))


def width_for(target, gap, pour_gap, w0):
    """Base width that gives the target impedance at this gap (secant search from the drawn width w0)."""
    f = lambda w: solve(w, gap, pour_gap) - target
    a, b = w0, w0 * 1.1
    fa, fb = f(a), f(b)
    for _ in range(8):
        if abs(fb) < 0.005 or fb == fa:
            break
        a, b, fa = b, b - fb * (b - a) / (fb - fa), fb
        fb = f(b)
    return b


def main():
    print('Impedance of the controlled lines, 2D field calculation (scripts/impedance_check.py)')
    print(f'cross-section as in the JLCPCB impedance calculator: stackup JLC04161H-7628, prepreg {H_PREPREG} mm Dk {ER_PREPREG}, '
          f'copper {T_CU:.4f} mm, trace top {TOP_NARROWER:.4f} mm narrower than the base (drawn width = base), '
          f'solder mask Dk {ER_MASK}, {MASK_ON_CU:.4f} mm on copper, {MASK_ON_LAM:.4f} mm on the laminate and between traces')
    print(f'each line with the F.Cu ground pour {POUR_GAP} mm beside it and without the pour; the pour is beside the tracks '
          f'over part of their length only (fab/pour_coverage.txt)')
    ref = solve(0.29, None, None, mask=False, t=0.035, inset=0.0)
    print(f'solver check: single 0.29 mm line, 0.035 mm rectangular copper, no mask, no pour = {ref:.2f} ohm; '
          f'Hammerstad-Jensen closed form {hammerstad_jensen(0.29, H_PREPREG, ER_PREPREG, 0.035):.2f} ohm')
    n0 = [solve(w, s, POUR_GAP) for _, _, w, s in LINES]
    n1 = [solve(w, s, POUR_GAP, fine=2.0) for _, _, w, s in LINES]
    print('solver check: panels half as long change the nominal values by ' + ', '.join(f'{b - a:+.3f}' for a, b in zip(n0, n1)) + ' ohm')
    print(f'model check: a forum post reports that the JLCPCB calculator gives 0.1704 mm width at 0.1016 mm spacing for a 90 ohm pair '
          f'on this stackup ({JLC_REPORT}); this calculation gives {solve(0.1704, 0.1016, None):.1f} ohm for that pair')
    print()
    for name, target, w, s in LINES:
        e = 0.02
        cases = [
            ('nominal', dict(), w, s, 0.0),
            ('prepreg 0.19 mm', dict(h=0.19), w, s, 0.0),
            ('prepreg 0.23 mm', dict(h=0.23), w, s, 0.0),
            ('Dk 4.2', dict(er=4.2), w, s, 0.0),
            ('Dk 4.6', dict(er=4.6), w, s, 0.0),
            ('copper etched 0.01 mm more per edge', dict(), w - e, None if s is None else s + e, e),
            ('copper etched 0.01 mm less per edge', dict(), w + e, None if s is None else s - e, -e),
            ('rectangular trace 0.035 mm, mask 0.015 / 0.02 mm', RECT, w, s, 0.0),
        ]
        geo = f'width {w} mm' + (f', gap {s} mm' if s is not None else '')
        print(f'{name}: {geo}, target {target:.0f} ohm')
        print(f'  {"":50s} {"pour beside":>18s} {"no pour beside":>18s}')
        for label, model, ww, ss, dp in cases:
            a = solve(ww, ss, POUR_GAP + dp, **model)
            b = solve(ww, ss, None, **model)
            print(f'  {label:50s} {a:6.1f} ohm ({(a / target - 1) * 100:+5.1f} %) {b:6.1f} ohm ({(b / target - 1) * 100:+5.1f} %)')
        wa, wb = width_for(target, s, POUR_GAP, w), width_for(target, s, None, w)
        print(f'  {"width for the target at this gap":50s} {wa:9.3f} mm {"":8s} {wb:9.3f} mm')
        print()
    gaps = ' and '.join(sorted({f'{g} mm' for _, _, g in ROUTED}))
    print(f'For comparison, the widths at which the pairs are routed before build_pcb.py narrows them (gap {gaps}), pour beside / no pour:')
    print('  ' + ', '.join(f'{n} {w} mm {solve(w, g, POUR_GAP):5.1f} / {solve(w, g, None):5.1f} ohm' for n, w, g in ROUTED))


if __name__ == '__main__':
    main()
