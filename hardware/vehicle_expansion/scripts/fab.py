#!/usr/bin/env python3
"""Fab outputs for JLCPCB from kicad/vehicle_expansion.kicad_pcb (run build_pcb.py first).
Writes fab/: gerbers + Excellon drill zip, bom.csv, cpl.csv, SVG previews, drc_report.txt (re-run)."""
import os, sys, csv, glob, shutil, subprocess, zipfile, re
import pcbnew
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import design as D

ROOT = os.path.abspath(os.path.join(HERE, '..'))
PCB = os.path.join(ROOT, 'kicad', 'vehicle_expansion.kicad_pcb')
FAB = os.path.join(ROOT, 'fab')
GER = os.path.join(FAB, 'gerbers')
SVG = os.path.join(FAB, 'svg')
BX0, BY1 = 131.0, 128.75     # board lower-left corner = CPL origin (y up)
SKIP = ('H', 'FID', 'TP')    # not assembled by JLC


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout, r.stderr); raise SystemExit('failed: ' + ' '.join(cmd))


def gerbers():
    shutil.rmtree(GER, ignore_errors=True); os.makedirs(GER)
    layers = 'F.Cu,In1.Cu,In2.Cu,B.Cu,F.Paste,B.Paste,F.Silkscreen,B.Silkscreen,F.Mask,B.Mask,Edge.Cuts'
    run(['kicad-cli', 'pcb', 'export', 'gerbers', '-l', layers, '--subtract-soldermask', '-o', GER + '/', PCB])
    run(['kicad-cli', 'pcb', 'export', 'drill', '--format', 'excellon', '--excellon-separate-th',
         '--generate-map', '--map-format', 'gerberx2', '-o', GER + '/', PCB])
    z = os.path.join(FAB, 'vehicle_expansion_gerbers.zip')
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(glob.glob(os.path.join(GER, '*'))):
            zf.write(f, os.path.basename(f))
    return z


def skip(ref):
    return any(ref.startswith(p) and ref[len(p):].isdigit() for p in SKIP)


HARDWARE = [
    ['HW1', '2 x M2.5 hex standoff, male-female, 10.0 mm body, male stud <= 6 mm', '', '', '',
     'H1/H2: screws into the baseboard spacers H5/H3 (Wurth 9774065151R, M2.5, 6.5 mm). 10.0 mm = ERM8/ERF8 mated height. '
     'Check on a real baseboard that the spacer thread is open from the top'],
    ['HW2', '2 x M2.5 x 5 screw', '', '', '', 'H1/H2 from the VEB top side (2.9 mm holes, 5.0 mm pads, GND)'],
    ['HW3', '2 x chassis support under H3/H4', '', '', '',
     'top of the support 18.1 mm (6.5 + 1.62 + 10.0) above the plane the baseboard spacers stand on; H3/H4 are plated and on GND. '
     'Do not run the board in a vehicle with the 100 mm overhang unsupported'],
    ['HW4', 'optional heatsink for U2 (Traco TEN-HS10, 5.7 K/W, 0.8 in high; availability to be checked)', '', '', '',
     'without a heatsink (10.8 K/W) U2 may run 60 W only up to about 50 C ambient: see README section 4.3'],
]
HAND = {'H5', 'H6'}           # SMT standoffs: hand placed


def board_info():
    """ref -> (is_tht, flipped, x, y, rot) from the PCB."""
    b = pcbnew.LoadBoard(PCB); out = {}
    for f in b.GetFootprints():
        tht = bool(f.GetAttributes() & pcbnew.FP_THROUGH_HOLE)
        pos = f.GetPosition()
        out[f.GetReference()] = (tht, f.IsFlipped(), pcbnew.ToMM(pos.x), pcbnew.ToMM(pos.y), f.GetOrientationDegrees() % 360)
    return out


def machine(p, info):
    """True if JLC places this part: not DNP, not H/FID/TP, not a solder jumper, not THT, not hand-placed."""
    ref = p['ref']
    return not (p['dnp'] or skip(ref) or ref.startswith('JP') or ref in HAND or info[ref][0])


def bom():
    info = board_info()
    groups, hand = {}, []
    for p in D.P:
        if p['dnp'] or (skip(p['ref']) and p['ref'] not in HAND) or p['ref'].startswith('JP'):
            continue        # H5/H6 (Wurth SMT standoffs) are real parts: they go to the hand-assembly BOM
        if not machine(p, info):
            hand.append(p); continue
        key = (p['value'], p['fp'].split(':')[1], p['lcsc'])
        groups.setdefault(key, []).append(p['ref'])
    path = os.path.join(FAB, 'bom.csv')
    srt = lambda r: (re.sub(r'\d', '', r), int(re.sub(r'\D', '', r) or 0))
    with open(path, 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['Comment', 'Designator', 'Footprint', 'LCSC Part #'])
        for (val, fp, lcsc), refs in sorted(groups.items(), key=lambda kv: srt(kv[1][0])):
            w.writerow([val, ','.join(sorted(refs, key=srt)), fp, lcsc])
    with open(os.path.join(FAB, 'bom_hand_assembly.csv'), 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['Designator', 'Value', 'MPN', 'LCSC Part #', 'Footprint', 'Note'])
        for p in sorted(hand, key=lambda p: srt(p['ref'])):
            w.writerow([p['ref'], p['value'], p['mpn'], p['lcsc'], p['fp'].split(':')[1], p['note']])
        for row in HARDWARE: w.writerow(row)      # second review R3 / L14 / P1: mechanical parts that are on no footprint
    nl = sum(1 for k in groups if not k[2]); hl = sum(1 for p in hand if not p['lcsc'])
    return path, len(groups), nl, len(hand), hl


def cpl():
    info = board_info()
    path = os.path.join(FAB, 'cpl.csv')
    n = 0
    with open(path, 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['Designator', 'Mid X', 'Mid Y', 'Layer', 'Rotation'])
        for p in sorted(D.P, key=lambda p: p['ref']):
            ref = p['ref']
            if not machine(p, info): continue
            tht, flip, x, y, rot = info[ref]
            w.writerow([ref, '%.3fmm' % (x - BX0), '%.3fmm' % (BY1 - y), 'Bottom' if flip else 'Top', '%g' % rot]); n += 1
    return path, n


def svgs():
    shutil.rmtree(SVG, ignore_errors=True); os.makedirs(SVG)
    sets = {'L1_F.Cu': 'F.Cu', 'L2_In1.Cu_GND': 'In1.Cu', 'L3_In2.Cu_PWR': 'In2.Cu', 'L4_B.Cu': 'B.Cu',
            'silk_top': 'F.Silkscreen', 'silk_bottom': 'B.Silkscreen', 'assembly_top': 'F.Fab,F.Silkscreen,F.Courtyard',
            'assembly_bottom': 'B.Fab,B.Silkscreen,B.Courtyard'}
    for name, lay in sets.items():
        cmd = ['kicad-cli', 'pcb', 'export', 'svg', '-l', lay + ',Edge.Cuts', '--exclude-drawing-sheet',
               '--page-size-mode', '2', '-o', os.path.join(SVG, name + '.svg'), PCB]
        if 'bottom' in name or name.startswith('L4'):
            cmd.insert(4, '--mirror')
        run(cmd)
    return sorted(os.listdir(SVG))


def drc():
    b = pcbnew.LoadBoard(PCB)
    rep = os.path.join(FAB, 'drc_report.txt')
    pcbnew.WriteDRCReport(b, rep, pcbnew.EDA_UNITS_MILLIMETRES, True)
    s = open(rep).read()
    errs = len(re.findall(r'Severity: error', s)); warns = len(re.findall(r'Severity: warning', s))
    unc = re.search(r'Found (\d+) unconnected', s)
    return errs, warns, int(unc.group(1)) if unc else -1


if __name__ == '__main__':
    os.makedirs(FAB, exist_ok=True)
    print('gerber zip:', gerbers())
    p, nl, nol, nh, noh = bom()
    print('bom:', p, '%d machine lines, %d without LCSC #; hand-assembly parts %d (%d without LCSC #)' % (nl, nol, nh, noh))
    print('cpl:', cpl())
    print('svg:', svgs())
    print('DRC errors %d warnings %d unconnected %d' % drc())
