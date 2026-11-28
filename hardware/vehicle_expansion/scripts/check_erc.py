#!/usr/bin/env python3
"""Netlist-level ERC on design.py data. Writes fab/erc_report.txt, exits 1 on errors.
Severity: ERROR (must fix), WARN (review), WAIVED (known/intentional, reason printed), INFO (counts)."""
import os, re, sys, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import design

REPORT = os.path.join(HERE, '..', 'fab', 'erc_report.txt')
res = {'ERROR': [], 'WARN': [], 'WAIVED': []}
def add(sev, rule, msg): res[sev].append('[%s] %s' % (rule, msg))

parts = {p['ref']: p for p in design.P}
nets = design.nets()
GND = 'GND'
SRC = ('out', 'pwr_out', 'bidi', 'oc', 'tri')

# -- series conduction elements that carry a supply from one net to another (for power-source tracing)
BRIDGES = [('F1', '1', '2'), ('Q1', '3', '2'), ('L1', '1', '2')]   # fuse, pass FET (S->D), buck inductor

def value_ohm(v):
    m = re.match(r'^([\d.]+)\s*([kKMR]?)', v)
    if not m: return None
    x = float(m.group(1)); u = m.group(2)
    return x * {'': 1, 'R': 1, 'k': 1e3, 'K': 1e3, 'M': 1e6}[u]

def is_cap(p): return p['ref'].startswith('C') and len(p['pins']) == 2
def is_res(p): return p['ref'].startswith('R') and len(p['pins']) == 2 and not p['dnp']

def two_pin_nets(p):
    return tuple(p['pins'][k][0] for k in ('1', '2'))

# 1 ---- single pin nets
for n, l in sorted(nets.items()):
    if len(l) < 2:
        add('ERROR', 'single-pin-net', '%s only has %s' % (n, l))

# 2 ---- unconnected pins
NCNAMES = re.compile(r'^(NC|NPTH|MP|MH|TP)$')
UNUSED_OK = {  # (ref, pin name) -> reason
    ('U3', 'PG'): 'power-good not used', ('U60', 'CLKO/SOF'): 'output unused', ('U60', 'OSC2'): 'external XO drives OSC1, OSC2 open (datasheet)',
    ('U60', 'INT1/GPIO1'): 'GPIO unused (default input, internal pull)', ('U60', 'INT0/GPIO0/XSTBY'): 'GPIO unused',
    ('U70', 'INT2'): 'accel INT2 unused', ('U70', 'INT4'): 'gyro INT4 unused',
    ('U80', 'EXTINT'): 'unused input (internal pull-up)', ('U80', 'LNA_EN'): 'output unused',
    ('U80', 'Reserved'): 'pin 15 is Reserved on MAX-M10S (leave open, u-blox datasheet)', ('U80', 'SDA'): 'DDC unused', ('U80', 'SCL'): 'DDC unused',
    ('U2', 'Trim'): 'trim open = 15.0 V nominal', ('U91', 'IO3'): 'spare TVS channel', ('U91', 'IO4'): 'spare TVS channel',
}
nc_total = 0
for p in design.P:
    for pad, (net, name, t) in p['pins'].items():
        if net is not None: continue
        nc_total += 1
        if NCNAMES.match(name): continue
        key = (p['ref'], name)
        if key in UNUSED_OK:
            add('WAIVED', 'unconnected', '%s.%s (%s): %s' % (p['ref'], pad, name, UNUSED_OK[key])); continue
        if p['ref'] == 'J3' or p['ref'] == 'P1' or name in ('NC',):
            continue                                            # connector pins not used by this design
        if t == 'pwr_in':
            add('ERROR', 'unconnected-power', '%s.%s %s' % (p['ref'], pad, name))
        elif t == 'in':
            add('WARN', 'unconnected-input', '%s.%s %s floating input' % (p['ref'], pad, name))
        else:
            add('WARN', 'unconnected', '%s.%s %s (%s) not connected' % (p['ref'], pad, name, t))

# 3 ---- power trace: nets driven by a pwr_out, extended across series bridges
driven = {n for n, l in nets.items() if any(t == 'pwr_out' for _, _, _, t in l)}
changed = True
while changed:
    changed = False
    for ref, a, b in BRIDGES:
        na, nb = parts[ref]['pins'][a][0], parts[ref]['pins'][b][0]
        if na in driven and nb not in driven:
            driven.add(nb); changed = True
for n, l in sorted(nets.items()):
    pin = [x for x in l if x[3] == 'pwr_in']
    if pin and n not in driven:
        add('ERROR', 'power-no-source', 'net %s has pwr_in pins %s and no power source' % (n, [(r, p) for r, p, _, _ in pin]))
    elif pin and not any(t == 'pwr_out' for _, _, _, t in l):
        add('WAIVED', 'power-via-series', 'net %s is supplied through a series element (fuse/FET/inductor): %s' % (n, [(r, p) for r, p, _, _ in pin][:4]))

# inputs need a driver
for n, l in sorted(nets.items()):
    ins = [x for x in l if x[3] == 'in']
    if ins and not any(t in SRC + ('passive',) for _, _, _, t in l):
        add('ERROR', 'input-undriven', 'net %s: input pins %s have no driver/passive' % (n, [(r, p) for r, p, _, _ in ins]))

# 4 ---- output conflicts
OUT_WAIVE = {
    'GND': 'all ground sources share one reference',
    '3V3': 'J11 pins 67/69 are the same rail', '5V': 'J11 pins 77/79 are the same rail',
    'SPI0_MISO': 'BMI088 SDO1/SDO2 are tri-state (released unless CSB low); datasheet: tie together in SPI mode',
}
for n, l in sorted(nets.items()):
    drv = [x for x in l if x[3] in ('out', 'pwr_out')]
    if len({(r, nm) for r, _, nm, _ in drv}) > 1:
        if n in OUT_WAIVE:
            add('WAIVED', 'output-conflict', '%s: %s (%s)' % (n, OUT_WAIVE[n], [(r, p) for r, p, _, _ in drv])); continue
        add('ERROR', 'output-conflict', 'net %s has multiple drivers %s' % (n, [(r, p, nm) for r, p, nm, _ in drv]))

# pin-name vs net sanity: GND-named pins on GND, supply-named pins not on GND
GNDN = re.compile(r'^(GND|PGND|GNDA|GNDIO|VSS|-Vin|-Vo|EP|GND_DRAIN|SHIELD|MP|MH)$')
SUPN = re.compile(r'^(VDD|VDDIO|VCC|VCC_IO|VIN|VIO|IN|\+Vin|V_BCKP|VBUS|3\.3V)$')
for p in design.P:
    for pad, (net, name, t) in p['pins'].items():
        if net is None: continue
        if GNDN.match(name) and net != GND:
            add('ERROR', 'gnd-pin-off-ground', '%s.%s %s on %s' % (p['ref'], pad, name, net))
        if SUPN.match(name) and net == GND:
            add('ERROR', 'supply-pin-on-gnd', '%s.%s %s on GND' % (p['ref'], pad, name))

# every IC has a GND pin on GND (ground reference)
ics = [p for p in design.P if any(v[2] in ('in', 'out', 'bidi', 'oc', 'pwr_in', 'pwr_out') for v in p['pins'].values()) and p['ref'][0] in 'UY']
for p in ics:
    if not any(v[0] == GND for v in p['pins'].values()):
        add('ERROR', 'no-ground-ref', '%s has no pin on GND' % p['ref'])
if GND not in nets: add('ERROR', 'no-ground-ref', 'GND net missing')
# connected groups (through 2-pin passives and FET channels) must reach GND
adj = collections.defaultdict(set)
for p in design.P:
    ns = [v[0] for v in p['pins'].values() if v[0]]
    if len(p['pins']) == 2 or p['ref'].startswith('Q'):
        for a in ns:
            for b in ns: adj[a].add(b)
seen = set(); stack = [GND]
while stack:
    x = stack.pop()
    if x in seen: continue
    seen.add(x); stack.extend(adj[x] - seen)
# also IC internal connectivity: any net sharing an IC with a reached net is "referenced" through that IC
for p in design.P:
    ns = {v[0] for v in p['pins'].values() if v[0]}
    if ns & seen: seen |= ns
for n in sorted(set(nets) - seen):
    add('ERROR', 'floating-net', 'net %s has no path to GND reference' % n)

# 5 ---- decoupling: each power net feeding an IC/module power pin needs a cap to GND
caps_on = collections.defaultdict(list)
for p in design.P:
    if is_cap(p):
        a, b = two_pin_nets(p)
        if b == GND: caps_on[a].append(p['ref'])
        if a == GND: caps_on[b].append(p['ref'])
WAIVE_DEC = {('U1', 'ANODE'): 'LM74700 anode is the input sense pin, TVS D1 and fuse upstream, bulk on VIN_P',
             ('J5', 'VBUS'): 'covered by C91-C93'}
checked = set()
for p in design.P:
    if p['ref'][0] not in 'UYJ' or p['ref'] in ('J1', 'J2', 'J3', 'J4'): continue
    for pad, (net, name, t) in p['pins'].items():
        if t != 'pwr_in' or net in (None, GND): continue
        key = (p['ref'], net)
        if key in checked: continue
        checked.add(key)
        if (p['ref'], name) in WAIVE_DEC:
            add('WAIVED', 'decoupling', '%s.%s on %s: %s' % (p['ref'], name, net, WAIVE_DEC[(p['ref'], name)])); continue
        if not caps_on[net]:
            add('ERROR', 'decoupling', '%s.%s (%s) has no capacitor to GND on net %s' % (p['ref'], name, pad, net))
# M.2 3.3 V and J11-fed rails
for n in ('3V3_M2', '3V3', '5V', '15V', 'VIN_P', 'VBUS_A'):
    if not caps_on[n]: add('ERROR', 'decoupling', 'rail %s has no bulk/decoupling capacitor' % n)
# per-IC local 100n: IC on 3V3/5V with its own cap count (info only)
dec_info = []
for p in ics:
    for n in sorted({v[0] for v in p['pins'].values() if v[2] == 'pwr_in' and v[0] not in (None, GND)}):
        dec_info.append('%s on %s: %d cap(s) on net (%s)' % (p['ref'], n, len(caps_on[n]), ','.join(caps_on[n][:6])))

# 6 ---- pull-ups on open-drain / FET-drain / I2C lines
RAILS = {'3V3', '5V', '15V', 'VIN_P', '3V3_M2', 'VBUS_A', '1V8'}
def pulled_up(net):
    for r, pad, nm, t in nets.get(net, []):
        p = parts[r]
        if is_res(p):
            other = p['pins']['2' if pad == '1' else '1'][0]
            if other in RAILS: return r
    return None
od_nets = set()
for n, l in nets.items():
    if any(t == 'oc' for _, _, _, t in l): od_nets.add(n)
    for r, pad, nm, t in l:
        if r.startswith('Q') and nm in ('D', 'C'): od_nets.add(n)
OD_WAIVE = {'PCIE2_CLKREQ_N': 'pulled up on the Orin module (47k to 3.3 V, DS Table 12); a VEB pull-up from 3V3_M2 is forbidden by DG 6.1',
            'DCDC_CTRL': 'Q2 pulls the module CTRL low; Traco TEN 60WIN (and XP JTL60, RECOM RPA60 /P): Remote open or 3-12 V = ON, 0-1.2 V or short = OFF, so no external pull-up is needed',
            'LM_GATE': None}
for n in sorted(od_nets):
    if n in OD_WAIVE and OD_WAIVE[n]:
        add('WAIVED', 'open-drain-pullup', '%s: %s' % (n, OD_WAIVE[n])); continue
    if n == 'VIN_P': continue                                   # Q1 drain is the power path
    r = pulled_up(n)
    if r is None:
        add('ERROR', 'open-drain-pullup', 'open-drain/FET-drain net %s has no pull-up resistor to a rail' % n)
i2c = [n for n in nets if re.search(r'(SDA|SCL)', n)]
if i2c:
    for n in i2c:
        if not pulled_up(n): add('ERROR', 'i2c-pullup', 'I2C net %s has no pull-up' % n)
else:
    add('WAIVED', 'i2c-pullup', 'no I2C net is used on this board (SDA/SCL pins left open)')
# SPI chip selects idle high
# XLT_OE_N: translator OE (active low) must be pulled high = translators off until software drives J11 pin 46 low
for n in ('SPI0_CS0_N', 'SPI0_CS1_N', 'SPI1_CS0_N', 'SPI1_CS_3V3_N', 'MCP_INT_3V3_N', 'USB_FLG_N', 'IGN_SENSE_N', 'XLT_OE_N'):
    if not pulled_up(n): add('ERROR', 'pullup', 'net %s needs a pull-up' % n)

# 6b ---- I/O voltage domains. Jetson SPI0/SPI1/UART1/GPIO on J11 are 1.8 V CMOS (NVIDIA Orin NX pin table);
# CAN_TX/RX and PCIe sideband are 3.3 V. Every pin on a 1.8 V net must be a 1.8 V-referenced pin.
J11_18V = {31, 33, 35, 36, 39, 40, 42, 44, 46, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60}   # 46 = I2S0_SCLK (XLT_OE_N), 1.8 V
J11_33V = {27, 29, 68, 70}
p1 = parts['P1']['pins']
n18 = {p1[str(k)][0] for k in J11_18V if p1[str(k)][0]}
n33 = {p1[str(k)][0] for k in J11_33V if p1[str(k)][0]}
def io_rail(p, pad, name):
    """Supply rail that a pin's logic level is referenced to (None = not a logic pin / passive)."""
    r = p['ref']; pins = p['pins']
    if r.startswith('U') and p['value'].startswith('SN74AXC'):
        return pins['16'][0] if name.startswith(('A', 'DIR', 'OE')) else pins['15'][0]
    if p['value'] == 'BMI088': return pins['11'][0]                       # VDDIO
    for sup in ('VIO', 'VCC_IO', 'VDD', 'VCC'):
        for k, v in pins.items():
            if v[1] == sup and v[2] == 'pwr_in': return v[0]
    return None
for n in sorted(n18):
    for r, pad, nm, t in nets[n]:
        p = parts[r]
        if r == 'P1' or r.startswith('TP'): continue
        if is_res(p):
            other = p['pins']['2' if pad == '1' else '1'][0]
            if other in RAILS and other != '1V8':
                add('ERROR', 'io-domain', '%s (1.8 V) pulled to %s by %s' % (n, other, r))
            continue
        if r.startswith('Q'):
            if nm in ('D', 'C', 'B'): continue                      # open drain / collector output, or NPN base via R5
        rail = io_rail(p, pad, nm)
        if rail == '1V8': continue
        add('ERROR', 'io-domain', '%s (1.8 V Jetson pin) reaches %s.%s %s on the %s domain' % (n, r, pad, nm, rail))
for n in sorted(n33):
    for r, pad, nm, t in nets[n]:
        p = parts[r]
        if r == 'P1' or is_res(p) or r.startswith(('J', 'Q')): continue
        rail = io_rail(p, pad, nm)
        if rail not in ('3V3', '3V3_M2', None):
            add('ERROR', 'io-domain', '%s (3.3 V Jetson pin) reaches %s.%s on %s' % (n, r, nm, rail))
# translator sanity: A side on 1V8, B side on 3V3, DIR tied to a rail
for p in design.P:
    if p['value'].startswith('SN74AXC'):
        if p['pins']['16'][0] != '1V8' or p['pins']['15'][0] != '3V3':
            add('ERROR', 'io-domain', '%s VCCA/VCCB must be 1V8/3V3' % p['ref'])
add('INFO' if 'INFO' in res else 'WAIVED', 'io-domain', 'checked %d 1.8 V and %d 3.3 V J11 signal nets' % (len(n18), len(n33)))

# 7 ---- CAN
for i in (0, 1):
    h, l, ht, mid = 'CAN%d_H' % i, 'CAN%d_L' % i, 'CAN%d_HT' % i, 'CAN%d_MID' % i
    rs = [p for p in parts.values() if is_res(p) and {p['pins']['1'][0], p['pins']['2'][0]} & {ht, mid, l}]
    r_ht = [p for p in rs if {p['pins']['1'][0], p['pins']['2'][0]} == {ht, mid}]
    r_l = [p for p in rs if {p['pins']['1'][0], p['pins']['2'][0]} == {mid, l}]
    jp = [p for p in parts.values() if p['ref'].startswith('JP') and {p['pins']['1'][0], p['pins']['2'][0]} == {h, ht}]
    cm = [p for p in parts.values() if p['ref'].startswith('C') and len(p['pins']) == 2 and {p['pins']['1'][0], p['pins']['2'][0]} == {mid, GND}]
    if not (r_ht and r_l and jp and cm):
        add('ERROR', 'can-termination', 'CAN%d termination incomplete (R_H %s R_L %s JP %s C %s)' % (i, bool(r_ht), bool(r_l), bool(jp), bool(cm)))
    else:
        tot = value_ohm(r_ht[0]['value']) + value_ohm(r_l[0]['value'])
        if not 118 <= tot <= 122: add('ERROR', 'can-termination', 'CAN%d termination %.1f ohm' % (i, tot))
        elif not cm[0]['dnp']: add('ERROR', 'can-termination', 'CAN%d: split capacitor %s fitted behind the single jumper %s: CANL keeps R + C to GND when the jumper is open (review 2 E2)' % (i, cm[0]['ref'], jp[0]['ref']))
        else: add('WAIVED', 'can-termination', 'CAN%d: termination %.1f ohm behind solder jumper %s (open by default); split capacitor %s %s is DNP (fit at a bus end only)' % (i, tot, jp[0]['ref'], cm[0]['ref'], cm[0]['value']))
    esd = [p for p in parts.values() if p['value'].startswith(('ESD CAN', 'PESD')) and {p['pins']['1'][0], p['pins']['2'][0]} == {h, l}]
    if not esd: add('ERROR', 'can-esd', 'no ESD diode on CAN%d' % i)
    tx = [p for p in parts.values() if p['mpn'].startswith('TCAN1044') and p['pins']['7'][0] == h and p['pins']['6'][0] == l]
    if not tx: add('ERROR', 'can-transceiver', 'no transceiver on CAN%d' % i)
    else:
        t = tx[0]
        if t['pins']['8'][0] != GND: add('ERROR', 'can-mode', '%s STB/S pin not low (normal mode)' % t['ref'])
        if t['pins']['5'][0] != '3V3': add('WARN', 'can-vio', '%s VIO not 3V3' % t['ref'])

# 8 ---- LEDs have a series resistor, diff pairs complete, duplicate refdes
for p in design.P:
    if p['value'].startswith('LED'):
        an = p['pins']['2'][0]
        rr = [x for x in nets[an] if x[0].startswith('R')]
        if not rr: add('ERROR', 'led-resistor', '%s has no series resistor' % p['ref'])
refs = [p['ref'] for p in design.P]
for r in {r for r in refs if refs.count(r) > 1}: add('ERROR', 'duplicate-ref', r)
for a, b, c in design.DIFF:
    if a not in nets or b not in nets: add('ERROR', 'diff-pair', '%s/%s missing' % (a, b)); continue
    if {r for r, *_ in nets[a]} != {r for r, *_ in nets[b]}:
        add('ERROR', 'diff-pair', '%s and %s connect to different parts: %s vs %s' % (a, b, sorted({r for r, *_ in nets[a]}), sorted({r for r, *_ in nets[b]})))
# parts without footprint / LCSC info
nolcsc = [p['ref'] for p in design.P if not p['lcsc'] and not p['ref'].startswith(('H', 'FID', 'TP'))]
if nolcsc: add('WARN', 'lcsc-missing', 'no LCSC number: ' + ' '.join(nolcsc))
# TVS/zener polarity sanity
for ref in ('D2', 'D3', 'D4'):
    if parts[ref]['pins']['1'][0] == GND: add('ERROR', 'diode-polarity', '%s cathode on GND' % ref)

out = []
out.append('VEB netlist ERC (design.py): %d parts, %d nets, %d unconnected (NC) pins' % (len(design.P), len(nets), nc_total))
out.append('ERRORS %d   WARNINGS %d   WAIVED %d' % (len(res['ERROR']), len(res['WARN']), len(res['WAIVED'])))
out.append('')
for sev in ('ERROR', 'WARN', 'WAIVED'):
    out.append('== %s (%d) ==' % (sev, len(res[sev])))
    out.extend(res[sev] or ['(none)'])
    out.append('')
out.append('== decoupling inventory (info) ==')
out.extend(dec_info)
txt = '\n'.join(out) + '\n'
os.makedirs(os.path.dirname(REPORT), exist_ok=True)
open(REPORT, 'w').write(txt)
print('\n'.join(out[:2]))
for s in ('ERROR', 'WARN'):
    for m in res[s]: print(s, m)
sys.exit(1 if res['ERROR'] else 0)
