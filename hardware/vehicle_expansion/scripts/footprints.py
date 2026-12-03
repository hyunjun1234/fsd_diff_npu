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
# (mirrored in X: pin1 at x=+15.6, odd row y=+1.9); build_pcb.py flips it to B.Cu and verifies pad-over-pad mating.
b = ''
for n in range(1, 81):
    k = (n - 1) // 2
    x = 15.599 - 0.8 * k   # mirrored vs ERF8: plug contact face is the mirror image of the socket
    y = 1.9 if n % 2 else -1.9    # ERM8 plug rows (Samtec ERM8 footprint 4.90 over 1.10 pads; Antmicro/KiCad ERM8 +-1.9)
    b += smd(n, x, y, 0.5, 1.1)
b += npth(17.4, -1.499, 1.45) + npth(-17.399, -1.499, 1.45)
write('Samtec_ERM8-040-DV_Plug_Bottom', 'Samtec ERM8-040 plug 0.8mm 2x40, rows +-1.90 (ERM8 drawing), holes as ERF8 frame',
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

# --- Bosch BMI088 LGA-16 4.5 x 3.0 mm, 0.5 mm pitch, 7+1+7+1 pads, clockwise numbering (top view).
# Recreated from the Bosch BMI088 datasheet (bst-bmi088-ds001, land pattern) with the same geometry as KiCad's official
# Package_LGA:Bosch_LGA-16_4.5x3mm_P0.5mm_LayoutBorder7x1y_ClockwisePinNumbering:
# pins 1-7 on y=-1.2625 from x=-1.5 to +1.5, pin 8 at (+2.0125, 0), pins 9-15 on y=+1.2625 from x=+1.5 to -1.5,
# pin 16 at (-2.0125, 0); long-side pads 0.25 x 0.675, short-side pads 0.675 x 0.25.
b = ''
for i in range(7):
    b += smd(1 + i, -1.5 + 0.5 * i, -1.2625, 0.25, 0.675)
b += smd(8, 2.0125, 0, 0.675, 0.25)
for i in range(7):
    b += smd(9 + i, 1.5 - 0.5 * i, 1.2625, 0.25, 0.675)
b += smd(16, -2.0125, 0, 0.675, 0.25)
b += '  (fp_circle (center -2.55 -1.75) (end -2.4 -1.75) (stroke (width 0.15) (type solid)) (fill solid) (layer "F.SilkS"))\n'
b += '  (fp_line (start -2.25 -1.0) (end -1.75 -1.5) (stroke (width 0.1) (type solid)) (layer "F.Fab"))\n'
write('Bosch_LGA-16_4.5x3mm_P0.5mm_ClockwisePinNumbering', 'Bosch BMI088 LGA-16 4.5x3mm 7x1y border layout, clockwise pin numbering',
      b, (-2.25, -1.5, 2.25, 1.5), silk=False)

# (The U2 footprint VEB:DCDC_2x1in_Traco_TEN60WIN is generated further down from KiCad's Converter_DCDC_RECOM_RPA60-xxxxSFW.)

# --- 2410 (6125 metric) SMD cartridge fuse (Littelfuse NANO2 451/453 style pad layout: 2.0 x 2.8 pads, 2.6 mm gap).
# second review P5 (pass 4): the fitted fuse is now Littelfuse 0452012.MRL (NANO2, body 6.10 x 2.69 mm, vendor pad layout 6.86 overall, gap 2.95: text only, 확인 필요 against the drawing).
# second review P5: pads enlarged to the vendor land of the fitted fuse (LCSC C5220749 data sheet, text: L 8.7, H 2.9, G 3.0 mm):
# 2.85 x 2.9 pads at +-2.925. A 6.1 mm NANO2 body (terminals x 1.85..3.05) still lands fully on these pads.
b = smd(1, -2.925, 0, 2.85, 2.9) + smd(2, 2.925, 0, 2.85, 2.9)
write('Fuse_2410_6125Metric', 'SMD fuse 2410 / 6125 metric (vendor land 8.7 x 2.9, gap 3.0)', b, (-4.35, -1.45, 4.35, 1.45))

# --- Wurth WA-SMSI SMT steel spacer M2, H 2.5 mm (9774025243R): plated ring the spacer is reflowed/hand soldered onto,
# plated 3.0 mm hole for the M2 screw. Replaces KiCad's Mounting_Wuerth footprint whose NPTH-vs-pad spacing trips DRC.
# 확인 필요: pad / hole against the Wurth 9774025243 land pattern (datasheet: hole 3.0 mm? pad ring 4.4-5.4 mm).
write('Wurth_SMSI_M2_H2.5mm_9774025243', 'Wurth WA-SMSI M2 SMT spacer 2.5 mm, plated hole + solder ring',
      npth(0, 0, 3.0) + '  (pad "1" smd custom (at 2.2 0) (size 0.9 0.9) (layers "F.Cu" "F.Paste" "F.Mask")\n'
      '    (options (clearance outline) (anchor circle))\n'
      '    (primitives (gr_circle (center -2.2 0) (end 0 0) (width 0.9))))\n',
      (-2.65, -2.65, 2.65, 2.65), 'smd', silk=False)
# closure agent: Wurth land = 3.0 mm NPTH + 5.3 mm pad (we-online 9774025243R). Ring ID 3.5 / OD 5.3 keeps 0.25 mm hole-to-copper.

# --- U2: 2x1 inch 60 W brick with Traco TEN 60WIN pad numbers (1 +Vin, 2 -Vin, 3 Remote, 4 +Vout, 5 -Vout, 6 Trim); the pin layout of
# the XP JTL60 is unchecked.
# Geometry = KiCad Converter_DCDC_RECOM_RPA60-xxxxSFW (drill 1.5, pad 3.0), only pads 4 and 6 swap numbers.
import pcbnew
_fp = pcbnew.FootprintLoad('/usr/share/kicad/footprints/Converter_DCDC.pretty', 'Converter_DCDC_RECOM_RPA60-xxxxSFW')
for _p in _fp.Pads():
    _p.SetNumber({'4': '6', '6': '4'}.get(_p.GetNumber(), _p.GetNumber()))
_fp.SetFPID(pcbnew.LIB_ID('VEB', 'DCDC_2x1in_Traco_TEN60WIN'))
_fp.SetDescription('2x1 inch 60 W DC-DC, Traco TEN 60WIN numbering; RECOM RPA60 fits with pads 4/6 renumbered; XP JTL60 pin layout unchecked')
pcbnew.FootprintSave(os.path.abspath(OUT), _fp)

# --- holes
# second review R2: 2.9 mm drill as on the Antmicro storage expansion (MP_Pad5.5mm_Drill2.9mm); the pad stays 5.0 mm (5.5 would hit 5V/VBUS_A/3V3 copper)
write('MountingHole_2.9mm_M2.5_Pad5.0', 'M2.5 mounting hole plated, 2.9 mm drill, 5.0 mm pad', pth(1, 0, 0, 2.9, 5.0), (-2.5, -2.5, 2.5, 2.5), 'through_hole', silk=False)
print('footprints written to', os.path.abspath(OUT))
