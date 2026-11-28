#!/usr/bin/env python3
"""Export the KiCad netlist from the schematic and compare it net-by-net with design.py (must match exactly).
Also compares refdes set, footprint, value, LCSC and MPN fields."""
import os, subprocess, sys, xml.etree.ElementTree as ET
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import design
ROOT = os.path.join(HERE, '..')
SCH = os.path.join(ROOT, 'kicad', 'vehicle_expansion.kicad_sch')
XML = os.path.join(ROOT, 'fab', 'vehicle_expansion_netlist.xml')

def main():
    subprocess.run(['kicad-cli', 'sch', 'export', 'netlist', '--format', 'kicadxml', '-o', XML, SCH], check=True,
                   stdout=subprocess.DEVNULL)
    tree = ET.parse(XML).getroot()
    errs = []
    comps = {}
    for c in tree.find('components'):
        fields = {f.get('name'): (f.text or '') for f in (c.find('fields') if c.find('fields') is not None else [])}
        comps[c.get('ref')] = dict(value=(c.findtext('value') or ''), fp=(c.findtext('footprint') or ''),
                                   lcsc=fields.get('LCSC', ''), mpn=fields.get('MPN', ''))
    d = {p['ref']: p for p in design.P}
    for r in sorted(set(d) - set(comps)): errs.append('part %s missing from schematic' % r)
    for r in sorted(set(comps) - set(d)): errs.append('part %s extra in schematic' % r)
    for r in sorted(set(d) & set(comps)):
        p, c = d[r], comps[r]
        for k, kk in (('fp', 'fp'), ('value', 'value'), ('lcsc', 'lcsc'), ('mpn', 'mpn')):
            if p[kk] != c[k]:
                errs.append('%s %s: design %r vs schematic %r' % (r, k, p[kk], c[k]))
    # nets
    sch = {}
    for n in tree.find('nets'):
        name = n.get('name')
        nodes = frozenset((x.get('ref'), x.get('pin')) for x in n.findall('node'))
        if name.startswith('unconnected-') or name.startswith('/unconnected-') or 'unconnected-(' in name:
            continue
        sch[name] = nodes
    exp = {n: frozenset((r, pad) for r, pad, nm, t in l) for n, l in design.nets().items()}
    for n in sorted(set(exp) - set(sch)): errs.append('net %s missing in schematic' % n)
    for n in sorted(set(sch) - set(exp)): errs.append('net %s extra in schematic: %s' % (n, sorted(sch[n])))
    for n in sorted(set(exp) & set(sch)):
        if exp[n] != sch[n]:
            errs.append('net %s differs: only design %s, only schematic %s' % (n, sorted(exp[n] - sch[n]), sorted(sch[n] - exp[n])))
    # NC pins must be on no named net
    ncs = {(p['ref'], pad) for p in design.P for pad, v in p['pins'].items() if v[0] is None}
    on_net = set().union(*sch.values()) if sch else set()
    for x in sorted(ncs & on_net): errs.append('NC pin %s is on a net in schematic' % (x,))
    npins = sum(len(p['pins']) for p in design.P)
    print('design: %d parts, %d nets, %d pins; schematic: %d parts, %d nets' % (len(d), len(exp), npins, len(comps), len(sch)))
    if errs:
        print('NETLIST MISMATCH (%d)' % len(errs))
        for e in errs[:60]: print(' ', e)
        sys.exit(1)
    print('NETLIST MATCH: all %d nets, %d parts, footprints/values/LCSC/MPN identical' % (len(exp), len(d)))

if __name__ == '__main__':
    main()
