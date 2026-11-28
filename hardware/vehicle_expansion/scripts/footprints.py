# Generates custom footprints into kicad/VEB.pretty (KiCad 7 s-expr).
# ERM8 plug + M.2 socket pad geometry derived from Antmicro jetson-orin-baseboard
# (Apache-2.0, (c) Antmicro) footprints Conn_Socket_Samtec_ERF8_2x40 and Bus_M.2_Socket_Key_M_TE_1-2199230-6.
import os
OUT = os.path.join(os.path.dirname(__file__), '..', 'kicad', 'VEB.pretty')
os.makedirs(OUT, exist_ok=True)

def smd(n, x, y, w, h, shape='rect'):
    return '  (pad "%s" smd %s (at %.4f %.4f) (size %.3f %.3f) (layers "F.Cu" "F.Paste" "F.Mask"))\n' % (n, shape, x, y, w, h)

def pth(n, x, y, d, pad, shape='circle'):
    return '  (pad "%s" thru_hole %s (at %.4f %.4f) (size %.3f %.3f) (drill %.3f) (layers "*.Cu" "*.Mask"))\n' % (n, shape, x, y, pad, pad, d)

def npth(x, y, d):
    return '  (pad "" np_thru_hole circle (at %.4f %.4f) (size %.3f %.3f) (drill %.3f) (layers "*.Cu" "*.Mask"))\n' % (x, y, d, d, d)

def rect(layer, x1, y1, x2, y2, w=0.12):
    return ''.join('  (fp_line (start %.3f %.3f) (end %.3f %.3f) (stroke (width %.2f) (type solid)) (layer "%s"))\n' % (a + b + (w, layer))
                   for a, b in [((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))])

def text(kind, val, y, layer):
    return '  (fp_text %s "%s" (at 0 %.2f) (layer "%s") (effects (font (size 0.8 0.8) (thickness 0.12))))\n' % (kind, val, y, layer)

def write(name, descr, body, bbox, attr='smd', silk=True):
    x1, y1, x2, y2 = bbox
    s = '(footprint "%s" (version 20221018) (generator pcbnew) (layer "F.Cu")\n  (descr "%s")\n  (attr %s)\n' % (name, descr, attr)
    s += text('reference', 'REF**', y1 - 1.0, 'F.SilkS') + text('value', name, y2 + 1.0, 'F.Fab')
    s += rect('F.CrtYd', x1 - 0.25, y1 - 0.25, x2 + 0.25, y2 + 0.25, 0.05) + rect('F.Fab', x1, y1, x2, y2, 0.1)
    if silk:
        s += rect('F.SilkS', x1 - 0.1, y1 - 0.1, x2 + 0.1, y2 + 0.1)
    s += body + ')\n'
    open(os.path.join(OUT, name + '.kicad_mod'), 'w').write(s)

# --- Samtec ERM8-040-xx.x-x-DV plug. Pads in the SAME local frame as the Antmicro ERF8 socket footprint
# (mirrored in X: pin1 at x=+15.6, odd row y=+2.249); build_pcb.py flips it to B.Cu and verifies pad-over-pad mating.
b = ''
for n in range(1, 81):
    k = (n - 1) // 2
    x = 15.599 - 0.8 * k   # mirrored vs ERF8: plug contact face is the mirror image of the socket
    y = 2.249 if n % 2 else -2.249
    b += smd(n, x, y, 0.5, 1.1)
b += npth(17.4, -1.499, 1.45) + npth(-17.399, -1.499, 1.45)
write('Samtec_ERM8-040-DV_Plug_Bottom', 'Samtec ERM8-040 plug 0.8mm 2x40, land pattern copied from ERF8 (확인 필요)',
      b, (-18.5, -3.2, 18.5, 3.2), silk=False)

# --- M.2 M-key socket TE 2199230 (top side version: Antmicro B.Cu geometry mirrored in Y)
b = ''
odd = {}
xs_odd = [-9.25, -8.753, -8.253, -7.752, -7.252, -6.752, -6.252, -5.752, -5.252, -4.752, -4.252, -3.751, -3.251, -2.751,
          -2.251, -1.752, -1.252, -0.751, -0.251]
for n in list(range(1, 59)) + list(range(67, 76)):
    x = -9.25 + 0.25 * (n - 1)
    y = -3.775 if n % 2 else 3.773
    b += smd(n, round(x, 3), y, 0.3, 1.55)
b += smd('MP1', -10.352, -3.0, 1.2, 2.75) + smd('MP2', 10.349, -3.0, 1.2, 2.75)
b += npth(-10.0, 1.499, 1.1) + npth(9.997, 1.499, 1.6)
write('M.2_M-Key_TE_1-2199230', 'M.2 M key socket TE 1-2199230-x, card extends toward +Y', b, (-11.2, -4.8, 11.2, 4.8))

# --- Bosch BMI088 LGA-16 3x4.5 mm, 0.5 mm pitch (pad map 확인 필요 vs Bosch datasheet)
b = ''
n = 1
for i in range(5):           # bottom long side, left->right: 1..5
    b += smd(n, -1.0 + 0.5 * i, 1.175, 0.3, 0.55); n += 1
for i in range(3):           # right short side, bottom->top: 6..8
    b += smd(n, 1.925, 0.5 - 0.5 * i, 0.55, 0.3); n += 1
for i in range(5):           # top long side, right->left: 9..13
    b += smd(n, 1.0 - 0.5 * i, -1.175, 0.3, 0.55); n += 1
for i in range(3):           # left short side, top->bottom: 14..16
    b += smd(n, -1.925, -0.5 + 0.5 * i, 0.55, 0.3); n += 1
b += '  (fp_circle (center -2.6 1.8) (end -2.45 1.8) (stroke (width 0.15) (type solid)) (fill solid) (layer "F.SilkS"))\n'
write('Bosch_LGA-16_3x4.5mm_P0.5mm', 'BMI088 LGA-16 4.5x3mm (pad layout 확인 필요)', b, (-2.25, -1.5, 2.25, 1.5), silk=False)

# --- 2"x1" DC/DC module (MORNSUN/YLPTEC URB24xxLD-60WR3) - pin coordinates 확인 필요
b = ''
b += pth(1, 22.86, -5.08, 1.4, 2.6) + pth(2, 22.86, 5.08, 1.4, 2.6) + pth(3, 22.86, 0, 1.1, 2.0)
b += pth(4, -22.86, -5.08, 1.4, 2.6) + pth(5, -22.86, 0, 1.1, 2.0) + pth(6, -22.86, 5.08, 1.4, 2.6)
write('DCDC_2x1inch_URB_LD-60W', '50.8x25.4mm DC/DC module footprint (pinout 확인 필요)', b, (-25.4, -12.7, 25.4, 12.7), 'through_hole')

# --- holes
write('M2_Standoff_Hole', 'M2 standoff hole (plated, GND)', pth(1, 0, 0, 2.2, 4.0), (-2.0, -2.0, 2.0, 2.0), 'through_hole', silk=False)
write('MountingHole_2.7mm_M2.5_Pad', 'M2.5 mounting hole plated', pth(1, 0, 0, 2.7, 5.0), (-2.5, -2.5, 2.5, 2.5), 'through_hole', silk=False)
print('footprints written to', os.path.abspath(OUT))
