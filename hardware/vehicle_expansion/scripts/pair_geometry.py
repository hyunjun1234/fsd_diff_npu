#!/usr/bin/env python3
"""Geometry along the differential pairs of the vehicle expansion board, and what it does to their impedance.

impedance_check.py calculates a pair whose two tracks run 0.16 mm apart. On the board they do not do so over their whole
length: the length-matching bumps, the corners, the bottom-layer sections between P1 and the vias and the fan-outs to
connector pins and vias widen the gap. This report takes from the board file
 1. the gap between the two tracks of every pair, measured along both tracks,
 2. the differential impedance against that gap (the cross-section of impedance_check.py) and the length-weighted mean of
    the local value, also with the copper etched 0.01 mm more or less per edge. The mean is an estimate: bumps, corners,
    vias and pads are 3D structures and are not calculated here,
 3. the nearest copper of other nets (ground excluded) beside the tracks and beside the via lands of every pair; the via
    lands are looked at on all four copper layers.

Usage:  python3 scripts/pair_geometry.py > fab/pair_geometry.txt
Needs the pcbnew module of KiCad, shapely 2.0 or newer and numpy. Runs for two to three minutes.
"""
import collections
import math
import sys

import numpy as np
import pcbnew
import shapely
from shapely import STRtree
from shapely.geometry import LineString, Point

from impedance_check import POUR_GAP, solve
from pour_coverage import BOARD, PAIRS, group_of, mm, polygons

STEP = 0.05                              # mm between sample points on the centre line of a track
FINE = 0.002                             # mm between the points at which the largest gap of a pair is taken
PARALLEL = 0.005                         # mm, a gap up to this much above the smallest gap counts as the drawn gap
LIMITS = (0.35, 0.6)                     # mm, the other class limits of the gap between the two tracks
GAPS = (0.16, 0.18, 0.2, 0.25, 0.3, 0.35, 0.43, 0.52, 0.65, 0.8, 1.0, 1.4, 2.0)      # mm, gaps that are calculated; main()
                                         # puts the smallest gap found on the board in front and drops the smaller values
SHOWN = (0.16, 0.2, 0.3, 0.43, 0.52, 0.8, 2.0)
BESIDE = 0.2                             # mm, other copper up to this distance counts as "beside the pair"
ETCH = 0.02                              # mm, the copper is this much narrower or wider when it is etched 0.01 mm more or less
                                         # per edge (the largest single item in fab/impedance.txt)
LAYERS = ((pcbnew.F_Cu, 'F.Cu'), (pcbnew.B_Cu, 'B.Cu'))                      # the tracks of the pairs are on these layers
INNER = ((pcbnew.In1_Cu, 'In1.Cu'), (pcbnew.In2_Cu, 'In2.Cu'))               # their vias have lands on these as well


def copper(board, layer):
    """All copper of one layer as (core shape, radius, net name, kind): the copper is the core grown by the radius."""
    g = []
    for z in board.Zones():
        if z.IsOnLayer(layer):
            g += [(p, 0.0, z.GetNetname(), 'zone') for p in polygons(z.GetFilledPolysList(layer))]
    for t in board.GetTracks():
        if t.GetClass() == 'PCB_VIA':
            if t.IsOnLayer(layer) and t.FlashLayer(layer):             # the via has a land on this layer
                c = t.GetPosition()
                g.append((Point(mm(c.x), mm(c.y)), mm(t.GetWidth()) / 2, t.GetNetname(), 'via'))
        elif t.GetLayer() == layer:
            s, e = t.GetStart(), t.GetEnd()
            g.append((LineString([(mm(s.x), mm(s.y)), (mm(e.x), mm(e.y))]), mm(t.GetWidth()) / 2, t.GetNetname(), 'track'))
    for f in board.GetFootprints():
        for pad in f.Pads():
            if pad.IsOnLayer(layer) and pad.GetAttribute() != pcbnew.PAD_ATTRIB_NPTH:      # a hole without plating is no copper
                g += [(p, 0.0, pad.GetNetname(), 'pad of ' + f.GetReference()) for p in polygons(pad.GetEffectivePolygon())]
    return g


def measure(board):
    """Per pair: samples (length, gap to the partner or None inside own pads), the smallest and the largest gap and the
    other copper beside the pair."""
    samples = collections.OrderedDict((p, []) for p in PAIRS)
    smallest = collections.OrderedDict((p, 1e9) for p in PAIRS)
    largest = collections.OrderedDict((p, 0.0) for p in PAIRS)
    near = collections.OrderedDict((p, dict(track=[1e9, '', ''], via=[1e9, '', ''], length=0.0)) for p in PAIRS)
    outer = [layer for layer, _ in LAYERS]
    for t in board.GetTracks():
        if t.GetClass() == 'PCB_TRACK' and group_of(t.GetNetname()) in PAIRS and t.GetLayer() not in outer:
            sys.exit(f'pair_geometry.py: a track of {t.GetNetname()} is on an inner layer; this script measures tracks on F.Cu and B.Cu only')
    for layer, lname in LAYERS + INNER:
        geo = copper(board, layer)
        by_net = collections.defaultdict(list)
        for o in geo:
            if group_of(o[2]) in PAIRS:
                by_net[o[2]].append(o)
        other = [o for o in geo if o[2] not in ('GND', '')]
        tree = STRtree([o[0] for o in other])
        for net, objs in by_net.items():                               # from the via lands of the pair to other copper
            own = group_of(net)
            r = near[own]
            for core, rad, _, kind in objs:
                if kind != 'via':
                    continue
                for j in tree.query(core.buffer(rad + 1.5)):
                    ocore, orad, onet, okind = other[j]
                    d = core.distance(ocore) - orad - rad
                    if group_of(onet) != own and d < r['via'][0]:
                        r['via'] = [d, f'via land of {net}', f'{okind}, net {onet}, {lname}']
        for t in board.GetTracks():                                    # (finds nothing on the inner layers)
            if t.GetClass() != 'PCB_TRACK' or t.GetLayer() != layer:
                continue
            net = t.GetNetname()
            own = group_of(net)
            if own not in PAIRS:
                continue
            s, e = t.GetStart(), t.GetEnd()
            x1, y1, x2, y2 = mm(s.x), mm(s.y), mm(e.x), mm(e.y)
            length = math.hypot(x2 - x1, y2 - y1)
            if length == 0:
                continue
            hw = mm(t.GetWidth()) / 2
            partner = by_net.get(own + ('_N' if net.endswith('_P') else '_P'), [])
            lands = [o for o in by_net[net] if o[3] != 'track']
            line = LineString([(x1, y1), (x2, y2)])
            r = near[own]
            cand = [other[j] for j in tree.query(line.buffer(1.5)) if group_of(other[j][2]) != own]
            for core, rad, onet, kind in cand:                         # exact distance of this segment to other copper
                d = line.distance(core) - rad - hw
                if d < r['track'][0]:
                    r['track'] = [d, f'track of {net}', f'{kind}, net {onet}, {lname}']
            n = max(1, int(round(length / STEP)))
            for i in range(n):
                f = (i + 0.5) / n
                pt = Point(x1 + (x2 - x1) * f, y1 + (y2 - y1) * f)
                if any(core.distance(pt) <= rad for core, rad, _, _ in lands):
                    gap = None
                else:
                    gap = min((core.distance(pt) - rad - hw for core, rad, _, _ in partner), default=1e9)
                samples[own].append((length / n, gap))
                if any(core.distance(pt) - rad - hw <= BESIDE for core, rad, _, _ in cand):
                    r['length'] += length / n
            f = np.linspace(0.0, 1.0, int(math.ceil(length / FINE)) + 1)      # the smallest and largest gap, at a finer step
            pts = shapely.points(x1 + (x2 - x1) * f, y1 + (y2 - y1) * f)
            outside = np.ones(len(f), bool)
            for core, rad, _, _ in lands:
                outside &= shapely.distance(pts, core) > rad
            gaps = np.full(len(f), 1e9)
            for core, rad, _, _ in partner:
                gaps = np.minimum(gaps, shapely.distance(pts, core) - rad - hw)
            if outside.any():
                smallest[own] = min(smallest[own], float(gaps[outside].min()))
                largest[own] = max(largest[own], float(gaps[outside].max()))
    return samples, smallest, largest, near


def curve(w, pour, de=0.0):
    """Zdiff in ohm at every gap of GAPS for the drawn width w. de: mm by which etching narrows the copper, so that the
    track is de narrower and the gap to the partner and to the pour de wider."""
    return np.array([solve(w - de, g + de, None if pour is None else pour + de) for g in GAPS])


def mean(rows, z):
    """Length-weighted mean of the local impedance z(gap) over the samples outside the pads."""
    ln = np.array([r[0] for r in rows if r[1] is not None])
    gp = np.clip(np.array([r[1] for r in rows if r[1] is not None]), GAPS[0], GAPS[-1])
    return float(np.sum(ln * np.interp(gp, GAPS, z)) / np.sum(ln))


def mmtxt(g):
    """A gap as text: two decimals when that is exact to 0.0005 mm, otherwise three."""
    return f'{g:.2f}' if abs(round(g, 2) - g) < 5e-4 else f'{g:.3f}'


def main():
    board = pcbnew.LoadBoard(BOARD)
    samples, smallest, largest, near = measure(board)
    lo, hi = min(smallest.values()), max(smallest.values())
    global GAPS, SHOWN                   # the impedance is calculated from the smallest gap on the board on
    first = round(lo, 3)
    GAPS = (first,) + tuple(g for g in GAPS if g > first)
    SHOWN = (first,) + tuple(g for g in SHOWN if g > first)
    widths = {}
    for p in PAIRS:
        for t in board.GetTracks():
            if t.GetClass() == 'PCB_TRACK' and group_of(t.GetNetname()) == p:
                widths[p] = round(mm(t.GetWidth()), 3)
                break
    table = {w: {de: (curve(w, POUR_GAP, de), curve(w, None, de)) for de in (0.0, ETCH, -ETCH)}
             for w in sorted(set(widths.values()), reverse=True)}

    print('Geometry along the differential pairs (scripts/pair_geometry.py)')
    print()
    print('1. Gap between the two tracks of a pair')
    print(f'edge-to-edge distance from points on the centre line of each track (every {STEP} mm, both tracks, F.Cu and B.Cu together)')
    print('to the copper of the partner net on the same layer; "in pads" = points inside pads and via lands of the own net.')
    print(f'The smallest and the largest gap are taken at points every {FINE} mm.')
    drawn = f'{mmtxt(lo)} mm' if round(hi - lo, 3) == 0 else f'{mmtxt(lo)} to {mmtxt(hi)} mm'
    print(f'The pairs are drawn with a gap of {drawn} (column "smallest gap"); the gap is wider at corners, length-matching bumps,')
    print('the bottom-layer sections at P1 and where the tracks spread to connector pins and vias.')
    a = round(hi + PARALLEL, 3)
    if round(hi - lo, 3) != 0:
        print(f'The first class limit, {a} mm, follows the pair with the widest drawn gap: for a pair with a smaller gap the first class')
        print('and the share below the table also hold sections that are wider than its own drawn gap.')
    print()
    b, c = LIMITS
    limits = (a, b, c)
    head = ('pair', 'track length', 'in pads', f'up to {a} mm', f'{a} to {b} mm', f'{b} to {c} mm', f'over {c} mm', 'smallest gap',
            'largest gap')
    print(f'{head[0]:10s} {head[1]:>13s} {head[2]:>8s} {head[3]:>15s} {head[4]:>17s} {head[5]:>15s} {head[6]:>12s} {head[7]:>13s} '
          f'{head[8]:>12s}')
    wide = {}
    for p, rows in samples.items():
        tot = sum(r[0] for r in rows)
        cls = [0.0] * 5
        for length, gap in rows:
            if gap is None:
                cls[0] += length
            else:
                cls[1 + sum(gap > lim for lim in limits)] += length
        outside = tot - cls[0]
        wide[p] = 100 * (cls[2] + cls[3] + cls[4]) / outside
        sh = [100 * x / tot for x in cls]
        print(f'{p:10s} {tot:10.2f} mm {sh[0]:6.0f} % {sh[1]:13.0f} % {sh[2]:15.0f} % {sh[3]:13.0f} % {sh[4]:10.0f} % '
              f'{mmtxt(smallest[p]):>10s} mm {largest[p]:9.2f} mm')
    print()
    print(f'Share of the track length outside the pads where the gap is wider than {a} mm: '
          + ', '.join(f'{p} {wide[p]:.0f} %' for p in PAIRS))
    print()
    print('2. Differential impedance against the gap')
    print('same cross-section as impedance_check.py (fab/impedance.txt), ground pour 0.2 mm beside both outer edges / no pour, in ohm')
    print()
    ws = sorted(table, reverse=True)
    print(f'{"gap":>8s} ' + ' '.join(f'{"width " + str(w) + " mm":>20s}' for w in ws))
    for g in SHOWN:
        k = GAPS.index(g)
        print(f'{mmtxt(g):>5s} mm ' + ' '.join(f'{table[w][0.0][0][k]:11.1f} / {table[w][0.0][1][k]:6.1f}' for w in ws))
    print()
    print('Length-weighted mean of the local value along each pair, outside the pads (linear interpolation between the gaps')
    print(f'{", ".join(str(g) for g in GAPS)} mm; a wider gap counts as {GAPS[-1]} mm). This is an estimate from 2D cross-sections:')
    print('bumps, corners, vias and connector pads are not calculated as 3D structures, and nothing was measured. The cross-section')
    print('has ground pour only beside the two outer edges: the pour that fills in between the two tracks in parts of the sections')
    print('with a gap over 0.6 mm is not in it.')
    print()
    print(f'{"pair":10s} {"width":>8s} {"pour beside":>14s} {"no pour":>12s}')
    for p, rows in samples.items():
        zp, zn = table[widths[p]][0.0]
        print(f'{p:10s} {widths[p]:5.2f} mm {mean(rows, zp):10.1f} ohm {mean(rows, zn):8.1f} ohm')
    print()
    print('The same mean with the copper etched 0.01 mm more or less per edge (track 0.02 mm narrower or wider, the gap to the')
    print('partner and to the pour 0.02 mm wider or narrower), pour beside / no pour, in ohm')
    print()
    print(f'{"pair":10s} {"etched more":>20s} {"etched less":>20s}')
    for p, rows in samples.items():
        t = table[widths[p]]
        print(f'{p:10s} ' + ' '.join(f'{mean(rows, t[de][0]):11.1f} / {mean(rows, t[de][1]):6.1f}' for de in (ETCH, -ETCH)))
    print()
    print('3. Nearest copper of other nets beside each pair (ground, copper without a net and the pair itself excluded)')
    print('edge-to-edge distance to the other copper on the same layer, first from the track segments of the pair (F.Cu and B.Cu),')
    print('then from its via lands (all four copper layers); the pads of the pair (connectors and ESD arrays) are not measured from.')
    print(f'"length" = length of the tracks of the pair whose sample points have such copper within {BESIDE} mm')
    print()
    print(f'{"pair":10s} {"from":27s} {"nearest":>9s}   {"to":40s} {"length":>9s}')
    for p, r in near.items():
        d, origin, what = r['track']
        print(f'{p:10s} {origin:27s} {d:6.3f} mm   {what:40s} {r["length"]:6.2f} mm')
        d, origin, what = r['via']
        print(f'{"":10s} {origin:27s} {d:6.3f} mm   {what}')


if __name__ == '__main__':
    main()
