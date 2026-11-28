#!/usr/bin/env python3
"""Generate the KiCad 7 hierarchical schematic from design.py.
Root sheet + one sub-sheet per `sheet` tag. Every pin gets a short wire to a global label named after the net
(unconnected pins get a no-connect flag), so net names in the exported netlist equal design.py net names."""
import os, sys, uuid, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import design

OUT = os.path.join(HERE, '..', 'kicad')
PROJECT = 'vehicle_expansion'
NS = uuid.UUID('6f1c2c52-1c1e-4d0e-9f55-5a1d0a0c0001')
def U(*k): return str(uuid.uuid5(NS, '/'.join(map(str, k))))
def q(s): return '"' + str(s).replace('\\', '\\\\').replace('"', '\\"') + '"'
def f(x):
    s = ('%.4f' % x).rstrip('0').rstrip('.')
    return '0' if s in ('-0', '') else s

PITCH = 2.54; PINLEN = 5.08; WIRE = 2.54; CH = 1.27
ETYPE = {'pwr_in': 'power_in', 'pwr_out': 'power_out', 'in': 'input', 'out': 'output', 'bidi': 'bidirectional',
         'oc': 'open_collector', 'tri': 'tri_state', 'passive': 'passive'}
SHEETS = ['power', 'm2', 'can', 'imu', 'gnss', 'usb', 'j11', 'misc']
TITLES = {'power': 'Vehicle power input, ideal diode, DC/DC, enable logic', 'm2': 'M.2 M-key socket and 3V3 buck',
          'can': 'CAN FD x2 (TCAN1044AV, MCP2518FD)', 'imu': 'BMI088 IMU (SPI0)', 'gnss': 'MAX-M10S GNSS',
          'usb': 'USB3 Type-A host port', 'j11': 'Jetson J11 mating connector', 'misc': 'Test points, mounting, fiducials'}
PAPERS = [('A4', 297, 210), ('A3', 420, 297), ('A2', 594, 420), ('A1', 841, 594)]

def pin_label(n):
    return ('~{%s}' % n[1:]) if n.startswith('~') else n

def pin_order(pad):
    return (0, int(pad), '') if pad.isdigit() else (1, 0, pad)

class Sym:
    """lib symbol geometry for one pin signature"""
    def __init__(self, name, pins):
        self.name = name
        self.pads = sorted(pins, key=pin_order)           # pad ids
        self.pins = pins
        n = len(self.pads)
        nl = (n + 1) // 2 if n > 1 else n
        self.left, self.right = self.pads[:nl], self.pads[nl:]
        rows = max(len(self.left), len(self.right), 1)
        self.rows = rows
        top = (rows // 2)                                    # row index 0 at y=+top*PITCH
        self.ytop = top * PITCH + CH
        self.ybot = (top - rows + 1) * PITCH - CH
        lw = max([len(pin_label(pins[p][1])) for p in self.left] + [1]) * 1.1
        rw = max([len(pin_label(pins[p][1])) for p in self.right] + [1]) * 1.1
        half = max(2, int((lw + rw + 4) / 2 / PITCH + 0.999))
        if self.right == []: half = max(2, int((lw + 3) / 2 / PITCH + 0.999))
        self.half = half * PITCH
        self.pos = {}                                         # pad -> (x, y, angle-into-body, side)
        for i, p in enumerate(self.left):
            self.pos[p] = (-self.half - PINLEN, (top - i) * PITCH, 0, 'L')
        for i, p in enumerate(self.right):
            self.pos[p] = (self.half + PINLEN, (top - i) * PITCH, 180, 'R')

    def lib(self, ref_prefix='U'):
        o = []
        o.append('    (symbol %s (pin_names (offset 1.016)) (in_bom yes) (on_board yes)' % q('VEB:' + self.name))
        for k, (v, y, hide) in enumerate([('U', self.ytop + 1.5, False), (self.name, self.ybot - 1.5, False),
                                          ('', 0, True), ('~', 0, True)]):
            nm = ['Reference', 'Value', 'Footprint', 'Datasheet'][k]
            o.append('      (property %s %s (at 0 %s 0) (effects (font (size 1.27 1.27))%s))' % (q(nm), q(v), f(y), ' hide' if hide else ''))
        o.append('      (symbol %s (rectangle (start %s %s) (end %s %s) (stroke (width 0.254) (type default)) (fill (type background))))'
                 % (q(self.name + '_0_1'), f(-self.half), f(self.ytop), f(self.half), f(self.ybot)))
        o.append('      (symbol %s' % q(self.name + '_1_1'))
        for p in self.pads:
            x, y, a, side = self.pos[p]
            net, name, t = self.pins[p]
            o.append('        (pin %s line (at %s %s %d) (length %s) (name %s (effects (font (size 1.0 1.0)))) (number %s (effects (font (size 1.0 1.0)))))'
                     % (ETYPE[t], f(x), f(y), a, f(PINLEN), q(pin_label(name)), q(p)))
        o.append('      )')
        o.append('    )')
        return '\n'.join(o)

def sig(pins):
    return tuple(sorted((p, v[1], v[2]) for p, v in pins.items()))

syms = {}
def sym_for(part):
    s = sig(part['pins'])
    if s not in syms:
        base = ''.join(c if c.isalnum() else '_' for c in (part['mpn'] or part['value']))[:24] if len(part['pins']) > 2 else \
               'P2_' + '_'.join(''.join(c if c.isalnum() else 'x' for c in v[1]) for p, v in sorted(part['pins'].items()))
        base = base or 'SYM'
        name = base; i = 1
        while any(x.name == name for x in syms.values()):
            i += 1; name = '%s_%d' % (base, i)
        syms[s] = Sym(name, part['pins'])
    return syms[s]

def lab_w(net): return len(net) * 1.27 + 3.5

def part_box(part, sym):
    ls = max([lab_w(part['pins'][p][0]) for p in sym.left if part['pins'][p][0]] + [0])
    rs = max([lab_w(part['pins'][p][0]) for p in sym.right if part['pins'][p][0]] + [0])
    lext = PINLEN + (WIRE + ls if ls else 0)
    rext = PINLEN + (WIRE + rs if rs else 0)
    lext = max(lext, PINLEN); 
    return lext, rext

def snap(x): return round(x / PITCH) * PITCH

def build_sheet(sh, parts, root_id, sheet_id, page):
    # layout (shelf packing); choose smallest paper that fits
    items = []
    for p in parts:
        s = sym_for(p)
        lext, rext = part_box(p, s)
        w = lext + s.half * 2 + rext + 6
        h = (s.ytop - s.ybot) + 10
        items.append((p, s, lext, w, h))
    for pname, pw, ph in PAPERS:
        x0, y0, maxx, maxy = 12.0, 22.0, pw - 12.0, ph - 40.0
        placed = []; x = x0; y = y0; shelf = 0; ok = True
        for it in items:
            p, s, lext, w, h = it
            if x + w > maxx and x > x0:
                x = x0; y += shelf; shelf = 0
            placed.append((it, x, y)); x += w; shelf = max(shelf, h)
        if y + shelf <= maxy:
            break
    else:
        raise SystemExit('sheet %s does not fit' % sh)
    o = []
    o.append('(kicad_sch (version 20230121) (generator eeschema)')
    o.append('  (uuid %s)' % q(sheet_id))
    o.append('  (paper %s)' % q(pname))
    o.append('  (title_block (title %s) (rev "A") (company "VEB") (comment 1 %s))' % (q('VEB - ' + sh), q(TITLES[sh])))
    o.append('  (lib_symbols')
    used = []
    for it, x, y in placed:
        if it[1] not in used: used.append(it[1])
    for s in used: o.append(s.lib())
    o.append('  )')
    o.append('  (text %s (at 12 14 0) (effects (font (size 3 3)) (justify left bottom)) (uuid %s))' % (q(TITLES[sh]), q(U(sh, 'title'))))
    for it, x, y in placed:
        p, s, lext, w, h = it
        cx = snap(x + lext + s.half); cy = snap(y + 5 + s.ytop)      # centre of symbol coordinate origin
        ref = p['ref']
        path = '/%s/%s' % (root_id, sheet_id)
        o.append('  (symbol (lib_id %s) (at %s %s 0) (unit 1) (in_bom %s) (on_board yes) (dnp %s) (uuid %s)'
                 % (q('VEB:' + s.name), f(cx), f(cy), 'no' if (ref[0] in 'HT' and ref[1] in 'P0123456789' and ref[:2] in ('TP',) or ref.startswith('H') or ref.startswith('FID')) else 'yes',
                    'yes' if p['dnp'] else 'no', q(U('sym', ref))))
        fx = [('Reference', ref, cx, cy - s.ytop - 1.5, False), ('Value', p['value'], cx, cy - s.ybot + 1.5, False),
              ('Footprint', p['fp'], cx, cy, True), ('Datasheet', '~', cx, cy, True),
              ('LCSC', p['lcsc'], cx, cy, True), ('MPN', p['mpn'], cx, cy, True)]
        for nm, v, px, py, hide in fx:
            o.append('    (property %s %s (at %s %s 0) (effects (font (size 1.27 1.27))%s))' % (q(nm), q(v), f(px), f(py), ' hide' if hide else ''))
        for pad in s.pads:
            o.append('    (pin %s (uuid %s))' % (q(pad), q(U('pin', ref, pad))))
        o.append('    (instances (project %s (path %s (reference %s) (unit 1))))' % (q(PROJECT), q(path), q(ref)))
        o.append('  )')
        for pad in s.pads:
            px, py, a, side = s.pos[pad]
            ex, ey = cx + px, cy - py
            net = p['pins'][pad][0]
            if net is None:
                o.append('  (no_connect (at %s %s) (uuid %s))' % (f(ex), f(ey), q(U('nc', ref, pad))))
                continue
            d = -1 if side == 'L' else 1
            lx = ex + d * WIRE
            o.append('  (wire (pts (xy %s %s) (xy %s %s)) (stroke (width 0) (type default)) (uuid %s))'
                     % (f(ex), f(ey), f(lx), f(ey), q(U('wire', ref, pad))))
            o.append('  (global_label %s (shape passive) (at %s %s %d) (effects (font (size 1.27 1.27)) (justify %s)) (uuid %s)'
                     % (q(net), f(lx), f(ey), 180 if side == 'L' else 0, 'right' if side == 'L' else 'left', q(U('gl', ref, pad))))
            o.append('    (property "Intersheetrefs" "${INTERSHEET_REFS}" (at 0 0 0) (effects (font (size 1.27 1.27)) hide)))')
    o.append('  (sheet_instances (path "/" (page %s)))' % q(str(page)))
    o.append(')')
    return '\n'.join(o) + '\n'

def main():
    os.makedirs(OUT, exist_ok=True)
    by = collections.OrderedDict((s, []) for s in SHEETS)
    for p in design.P:
        by[p['sheet']].append(p)
    unknown = [s for s in by if s not in SHEETS]
    assert not unknown, unknown
    root_id = U('root')
    r = []
    r.append('(kicad_sch (version 20230121) (generator eeschema)')
    r.append('  (uuid %s)' % q(root_id))
    r.append('  (paper "A4")')
    r.append('  (title_block (title "VEB - Vehicle Expansion Board") (rev "A") (company "VEB") (comment 1 "Generated by scripts/build_sch.py from design.py"))')
    r.append('  (lib_symbols)')
    r.append('  (text "Vehicle Expansion Board - hierarchical schematic. All nets are global labels named after design.py nets." (at 15 20 0) (effects (font (size 2 2)) (justify left bottom)) (uuid %s))' % q(U('roottitle')))
    pg = 2
    for i, sh in enumerate(SHEETS):
        if not by[sh]: continue
        sid = U('sheet', sh)
        fn = '%s_%s.kicad_sch' % (PROJECT, sh)
        with open(os.path.join(OUT, fn), 'w') as fh:
            fh.write(build_sheet(sh, by[sh], root_id, sid, pg))
        x = 20 + (i % 2) * 130; y = 30 + (i // 2) * 30
        r.append('  (sheet (at %s %s) (size 100 16) (fields_autoplaced) (stroke (width 0.1524) (type solid)) (fill (color 0 0 0 0.0))' % (x, y))
        r.append('    (uuid %s)' % q(sid))
        r.append('    (property "Sheetname" %s (at %s %s 0) (effects (font (size 1.27 1.27)) (justify left bottom)))' % (q(sh), x, y - 0.7))
        r.append('    (property "Sheetfile" %s (at %s %s 0) (effects (font (size 1.27 1.27)) (justify left top)))' % (q(fn), x, y + 16.7))
        r.append('    (instances (project %s (path %s (page %s))))' % (q(PROJECT), q('/' + root_id), q(str(pg))))
        r.append('  )')
        pg += 1
    r.append('  (sheet_instances (path "/" (page "1")))')
    r.append(')')
    with open(os.path.join(OUT, PROJECT + '.kicad_sch'), 'w') as fh:
        fh.write('\n'.join(r) + '\n')
    print('wrote', PROJECT + '.kicad_sch', 'and', pg - 2, 'sub-sheets;', len(syms), 'lib symbols')

if __name__ == '__main__':
    main()
