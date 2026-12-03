#!/usr/bin/env python3
"""Where the ground pour runs beside the controlled lines of the vehicle expansion board.

impedance_check.py calculates every controlled line twice, with the ground pour 0.2 mm beside it and without the pour.
This report shows over which share of its length each case applies. Points are taken every 0.05 mm along the outer edge
of every track segment of the controlled nets (for a pair: the edge away from the partner track; for the single-ended
RF nets: both edges) and the distance to the nearest other copper on the same layer is measured: zone fills, tracks,
pads and vias of all nets except the pair itself. Holes without plating are not copper and are left out.

Usage:  python3 scripts/pour_coverage.py > fab/pour_coverage.txt
Needs the pcbnew module of KiCad and shapely 2.0 or newer.
"""
import collections
import math
import os

import pcbnew
from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
BOARD = os.path.join(HERE, '..', 'kicad', 'vehicle_expansion.kicad_pcb')
PAIRS = ('PCIE2_TX0', 'PCIE2_TX1', 'PCIE2_RX0', 'PCIE2_RX1', 'PCIE2_CLK', 'USBSS_TX', 'USBSS_RX', 'USB_D')
SINGLE = ('GNSS_RF', 'ANT')
STEP = 0.05                 # mm between sample points
NEAR, FAR = 0.215, 0.45     # mm, class limits of the distance from the track edge. The zone fill sits 0.2 to 0.21 mm from a
                            # track, and the M.2 socket pads beside the PCIe tracks sit at 0.21 mm, so the limit is kept off 0.21
mm = pcbnew.ToMM


def group_of(net):
    """Name of the controlled line a net belongs to, or None."""
    if net in SINGLE:
        return net
    for p in PAIRS:
        if net in (p + '_P', p + '_N'):
            return p
    return None


def polygons(sps):
    out = []
    for o in range(sps.OutlineCount()):
        ol = sps.Outline(o)
        ext = [(mm(ol.CPoint(i).x), mm(ol.CPoint(i).y)) for i in range(ol.PointCount())]
        holes = []
        for h in range(sps.HoleCount(o)):
            hl = sps.Hole(o, h)
            holes.append([(mm(hl.CPoint(i).x), mm(hl.CPoint(i).y)) for i in range(hl.PointCount())])
        if len(ext) >= 3:
            p = Polygon(ext, holes)
            out.append(p if p.is_valid else p.buffer(0))
    return out


def copper(board, layer):
    """All copper of one layer as (shape, net name)."""
    g = []
    for z in board.Zones():
        if z.IsOnLayer(layer):
            g += [(p, z.GetNetname()) for p in polygons(z.GetFilledPolysList(layer))]
    for t in board.GetTracks():
        if t.GetClass() == 'PCB_VIA':
            c = t.GetPosition()
            g.append((Point(mm(c.x), mm(c.y)).buffer(mm(t.GetWidth()) / 2, 16), t.GetNetname()))
        elif t.GetLayer() == layer:
            s, e = t.GetStart(), t.GetEnd()
            g.append((LineString([(mm(s.x), mm(s.y)), (mm(e.x), mm(e.y))]).buffer(mm(t.GetWidth()) / 2, 8), t.GetNetname()))
    for f in board.GetFootprints():
        for pad in f.Pads():
            if pad.IsOnLayer(layer) and pad.GetAttribute() != pcbnew.PAD_ATTRIB_NPTH:      # a hole without plating is no copper
                g += [(p, pad.GetNetname()) for p in polygons(pad.GetEffectivePolygon())]
    return g


def main():
    board = pcbnew.LoadBoard(BOARD)
    res = collections.OrderedDict((n, [0.0, 0.0, 0.0]) for n in PAIRS + SINGLE)
    for layer in (pcbnew.F_Cu, pcbnew.B_Cu):
        geo = copper(board, layer)
        tree = STRtree([g[0] for g in geo])

        by_net = collections.defaultdict(list)
        for shape, net in geo:
            if group_of(net):
                by_net[net].append(shape)
        merged = {net: unary_union(shapes) for net, shapes in by_net.items()}

        def nearest(pt, own):
            best = 1e9
            for j in tree.query(pt.buffer(2.0)):
                shape, net = geo[j]
                if group_of(net) != own:
                    best = min(best, shape.distance(pt))
            return best

        for t in board.GetTracks():
            if t.GetClass() != 'PCB_TRACK' or t.GetLayer() != layer:
                continue
            net = t.GetNetname()
            own = group_of(net)
            if own is None:
                continue
            s, e = t.GetStart(), t.GetEnd()
            x1, y1, x2, y2 = mm(s.x), mm(s.y), mm(e.x), mm(e.y)
            length = math.hypot(x2 - x1, y2 - y1)
            if length == 0:
                continue
            hw = mm(t.GetWidth()) / 2
            nx, ny = -(y2 - y1) / length, (x2 - x1) / length
            partner = merged.get(own + ('_N' if net.endswith('_P') else '_P')) if own in PAIRS else None
            n = max(1, int(round(length / STEP)))
            for i in range(n):
                f = (i + 0.5) / n
                cx, cy = x1 + (x2 - x1) * f, y1 + (y2 - y1) * f
                edges = [Point(cx + nx * hw, cy + ny * hw), Point(cx - nx * hw, cy - ny * hw)]
                if partner is not None:       # keep the edge that faces away from the partner track
                    edges = [max(edges, key=partner.distance)]
                for pt in edges:
                    d = nearest(pt, own)
                    res[own][0 if d <= NEAR else (1 if d <= FAR else 2)] += length / n
    print('Ground pour beside the controlled lines (scripts/pour_coverage.py)')
    print(f'distance from the outer edge of the track to the nearest other copper on the same layer, sampled every {STEP} mm;')
    print('pairs: the edge away from the partner track, both tracks; single lines: both edges; F.Cu and B.Cu together')
    print()
    print(f'{"line":12s} {"edge length":>12s} {"up to " + str(NEAR) + " mm":>14s} {str(NEAR) + " to " + str(FAR) + " mm":>16s} {"over " + str(FAR) + " mm":>14s}')
    for name, (a, b, c) in res.items():
        tot = a + b + c
        print(f'{name:12s} {tot:9.2f} mm {100 * a / tot:12.0f} % {100 * b / tot:14.0f} % {100 * c / tot:12.0f} %')
    print()
    print(f'The zone clearance is 0.2 mm, so "up to {NEAR} mm" means that the pour, or other copper at the same distance, runs beside the track.')


if __name__ == '__main__':
    main()
