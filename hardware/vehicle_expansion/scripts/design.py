# Vehicle Expansion Board (VEB) - single source of truth for parts and connectivity.
# Every generator (schematic, PCB, BOM/CPL, ERC check) imports this file.
# pin tuple: pad -> (net or None for no-connect, pin_name, pin_type)
# pin types: pwr_in, pwr_out, in, out, bidi, oc, passive
P = []          # parts list

def part(ref, value, fp, pins, lcsc='', mpn='', sheet='misc', dnp=False, note=''):
    P.append(dict(ref=ref, value=value, fp=fp, pins=pins, lcsc=lcsc, mpn=mpn,
                  sheet=sheet, dnp=dnp, note=note))

def two(ref, value, fp, n1, n2, lcsc='', mpn='', sheet='misc', dnp=False, note='', names=('1', '2')):
    part(ref, value, fp, {'1': (n1, names[0], 'passive'), '2': (n2, names[1], 'passive')},
         lcsc, mpn, sheet, dnp, note)

R0402 = 'Resistor_SMD:R_0402_1005Metric'
R0603 = 'Resistor_SMD:R_0603_1608Metric'
R0805 = 'Resistor_SMD:R_0805_2012Metric'
R1206 = 'Resistor_SMD:R_1206_3216Metric'
C0402 = 'Capacitor_SMD:C_0402_1005Metric'
C0603 = 'Capacitor_SMD:C_0603_1608Metric'
C0805 = 'Capacitor_SMD:C_0805_2012Metric'
C1206 = 'Capacitor_SMD:C_1206_3216Metric'
L0402 = 'Inductor_SMD:L_0402_1005Metric'
LED0603 = 'LED_SMD:LED_0603_1608Metric'
SOT23 = 'Package_TO_SOT_SMD:SOT-23'
TP = 'TestPoint:TestPoint_Pad_D1.0mm'

def R(ref, val, a, b, fp=R0402, lcsc='', sheet='misc', dnp=False, note=''):
    two(ref, val, fp, a, b, lcsc, '', sheet, dnp, note)

def C(ref, val, a, b, fp=C0402, lcsc='', sheet='misc', note=''):
    two(ref, val, fp, a, b, lcsc, '', sheet, False, note)

# LCSC numbers for jellybean passives: common JLC basic parts (재확인 권장)
L_100N = 'C1525'      # 100nF 16V X7R 0402
L_100N50 = 'C14663'   # 100nF 50V X7R 0603
L_1U = 'C52923'       # 1uF 0402
L_10U = 'C19702'      # 10uF 0603
L_22U = 'C45783'      # 22uF 0805
L_10K = 'C25744'
L_100K = 'C25741'
L_1K = 'C11702'

def nmos(ref, g, d, s, sheet):
    part(ref, '2N7002', SOT23, {'1': (g, 'G', 'in'), '2': (s, 'S', 'passive'), '3': (d, 'D', 'passive')},
         'C8545', '2N7002', sheet)

def led(ref, net_a, sheet, color='green'):
    two(ref, 'LED_' + color, LED0603, None, None, 'C72043' if color == 'green' else 'C2286', '', sheet,
        names=('K', 'A'))
    P[-1]['pins'] = {'1': ('GND', 'K', 'passive'), '2': (net_a, 'A', 'passive')}

# ---------------------------------------------------------------- J11 mating plug
J11_MAP = {
    1: 'GND', 2: 'GND', 3: 'PCIE2_TX1_N', 4: 'GND', 5: 'PCIE2_TX1_P', 6: 'PCIE2_RX1_N', 7: 'GND', 8: 'PCIE2_RX1_P',
    9: 'PCIE2_TX0_N', 10: 'GND', 11: 'PCIE2_TX0_P', 12: 'PCIE2_RX0_N', 13: 'GND', 14: 'PCIE2_RX0_P',
    15: 'PCIE2_CLK_N', 16: 'GND', 17: 'PCIE2_CLK_P', 18: None, 19: 'GND', 20: None,
    21: 'USBSS_TX_N', 22: 'GND', 23: 'USBSS_TX_P', 24: 'USBSS_RX_N', 25: 'GND', 26: 'USBSS_RX_P',
    27: 'PCIE2_RST_N', 28: 'GND', 29: 'PCIE2_CLKREQ_N', 30: None, 31: 'MCP_INT_N', 32: None, 33: 'IMU_ACC_INT',
    34: None, 35: 'IGN_SENSE_N', 36: 'PWR_HOLD', 37: 'GND', 38: 'GND', 39: 'UART1_RXD', 40: 'GNSS_PPS',
    41: 'USB_D_N', 42: 'IMU_GYR_INT', 43: 'USB_D_P', 44: 'UART1_TXD',
    45: None, 46: None, 47: None, 48: None, 49: 'GND', 50: 'GND',
    51: 'SPI0_SCK', 52: 'SPI1_SCK', 53: 'SPI0_MOSI', 54: 'SPI1_MOSI', 55: 'SPI0_MISO', 56: 'SPI1_MISO',
    57: 'SPI0_CS0_N', 58: 'SPI1_CS0_N', 59: 'SPI0_CS1_N', 60: None,
    61: 'GND', 62: 'GND', 63: None, 64: None, 65: None, 66: None, 67: '3V3', 68: 'CAN0_RXD', 69: '3V3', 70: 'CAN0_TXD',
    71: 'GND', 72: 'GND', 73: None, 74: None, 75: 'GND', 76: 'GND', 77: '5V', 78: None, 79: '5V', 80: None}
J11_NAMES = {3: 'PCIE2_TX1_N', 5: 'PCIE2_TX1_P', 6: 'PCIE2_RX1_N', 8: 'PCIE2_RX1_P', 9: 'PCIE2_TX0_N', 11: 'PCIE2_TX0_P',
    12: 'PCIE2_RX0_N', 14: 'PCIE2_RX0_P', 15: 'PCIE2_CLK_N', 17: 'PCIE2_CLK_P', 18: 'PCIE3_CLK_N', 20: 'PCIE3_CLK_P',
    21: 'USBSS_TX_N', 23: 'USBSS_TX_P', 24: 'USBSS1_RX_N', 26: 'USBSS1_RX_P', 27: 'PCIE2_RST*', 29: 'PCIE2_CLKREQ*',
    30: 'PCIE3_RST*', 31: 'GPIO01', 32: 'PCIE3_CLKREQ*', 33: 'GPIO07', 34: 'PCIE_WAKE_SEL_EXT', 35: 'GPIO09', 36: 'GPIO13',
    39: 'UART1_RXD', 40: 'GPIO12', 41: 'USB1_D_N', 42: 'GPIO11', 43: 'USB1_D_P', 44: 'UART1_TXD', 45: 'I2S0_SDIN',
    46: 'I2S0_SCLK', 47: 'I2S0_LRCK', 48: 'I2S0_SDOUT', 51: 'SPI0_SCK', 52: 'SPI1_SCK', 53: 'SPI0_MOSI', 54: 'SPI1_MOSI',
    55: 'SPI0_MISO', 56: 'SPI1_MISO', 57: 'SPI0_CS0*', 58: 'SPI1_CS0*', 59: 'SPI0_CS1*', 60: 'SPI1_CS1*', 63: 'SYS_SDA',
    64: 'I2C2_SDA', 65: 'SYS_SCL', 66: 'I2C2_SCL', 67: '3V3', 68: 'CAN_RX', 69: '3V3', 70: 'CAN_TX', 73: '1V8',
    74: '3V3_STDB', 77: '5V', 78: 'VCC_NC', 79: '5V', 80: 'VCC_NC'}
J11_TYPES = {'3V3': 'pwr_out', '5V': 'pwr_out', 'GND': 'pwr_out'}
pins = {}
_seen = set()
for n, net in J11_MAP.items():
    name = J11_NAMES.get(n, 'GND')
    t = J11_TYPES.get(net, 'passive') if net else 'passive'
    # one source pin per rail, the rest passive (avoids power_out-to-power_out ERC errors)
    if t == 'pwr_out':
        t = 'passive' if net in _seen else t
        _seen.add(net)
    if net in ('3V3', '5V', 'GND'):
        name = net
    pins[str(n)] = (net, name, t)
pins['MH1'] = (None, 'NPTH', 'passive')
part('P1', 'ERM8-040-05.0-L-DV-K-TR', 'VEB:Samtec_ERM8-040-DV_Plug_Bottom', pins, 'C7184767',
     'ERM8-040-05.0-L-DV-K-TR', 'j11', note='mates baseboard J11 ERF8; BOTTOM side; 10 mm stack')

# ---------------------------------------------------------------- M.2 M-key socket (PCIe x2)
m2 = {}
for n in list(range(1, 59)) + list(range(67, 76)):
    m2[str(n)] = (None, 'NC', 'passive')
for n in (1, 3, 9, 15, 21, 27, 33, 39, 45, 51, 57, 71, 73, 75):
    m2[str(n)] = ('GND', 'GND', 'pwr_in')
for n in (2, 4, 12, 14, 16, 18, 70, 72, 74):
    m2[str(n)] = ('3V3_M2', '3.3V', 'pwr_in')
m2.update({'41': ('PCIE2_RX0_N', 'PETn0', 'out'), '43': ('PCIE2_RX0_P', 'PETp0', 'out'),
           '47': ('PCIE2_TX0_N', 'PERn0', 'in'), '49': ('PCIE2_TX0_P', 'PERp0', 'in'),
           '29': ('PCIE2_RX1_N', 'PETn1', 'out'), '31': ('PCIE2_RX1_P', 'PETp1', 'out'),
           '35': ('PCIE2_TX1_N', 'PERn1', 'in'), '37': ('PCIE2_TX1_P', 'PERp1', 'in'),
           '53': ('PCIE2_CLK_N', 'REFCLKn', 'in'), '55': ('PCIE2_CLK_P', 'REFCLKp', 'in'),
           '50': ('PCIE2_RST_N', 'PERST#', 'in'), '52': ('PCIE2_CLKREQ_N', 'CLKREQ#', 'oc'),
           '5': (None, 'PETn3', 'passive'), '7': (None, 'PETp3', 'passive'), '11': (None, 'PERn3', 'passive'),
           '13': (None, 'PERp3', 'passive'), '17': (None, 'PETn2', 'passive'), '19': (None, 'PETp2', 'passive'),
           '23': (None, 'PERn2', 'passive'), '25': (None, 'PERp2', 'passive'), '38': (None, 'DEVSLP', 'passive'),
           '40': (None, 'SMB_CLK', 'passive'), '42': (None, 'SMB_DATA', 'passive'), '44': (None, 'ALERT#', 'passive'),
           '54': (None, 'PEWAKE#', 'passive'), '68': (None, 'SUSCLK', 'passive'), '69': (None, 'PEDET', 'passive'),
           '10': (None, 'LED1#', 'passive'),
           'MP1': ('GND', 'MP', 'passive'), 'MP2': ('GND', 'MP', 'passive')})
part('J3', 'M.2_M-key_2280', 'VEB:M.2_M-Key_TE_1-2199230', m2, 'C590854', 'TE 1-2199230-5', 'm2',
     note='TE 2199230 family, 4.2 mm stack (확인 필요: -5 vs -6 height)')
part('H5', 'M2_standoff_2242', 'VEB:M2_Standoff_Hole', {'1': ('GND', 'MH', 'passive')}, '', 'M2 standoff (hand)', 'm2')
part('H6', 'M2_standoff_2280', 'VEB:M2_Standoff_Hole', {'1': ('GND', 'MH', 'passive')}, '', 'M2 standoff (hand)', 'm2')

# 3.3 V / 3 A buck for M.2 from 15 V: TI LMR33630ADDAR (HSOIC-8, 400 kHz, 1.0 V FB)
part('U3', 'LMR33630ADDAR', 'Package_SO:SOIC-8-1EP_3.9x4.9mm_P1.27mm_EP2.41x3.3mm',
     {'1': ('GND', 'PGND', 'pwr_in'), '2': ('15V', 'VIN', 'pwr_in'), '3': ('15V', 'EN', 'in'),
      '4': (None, 'PG', 'oc'), '5': ('BUCK_FB', 'FB', 'in'), '6': ('BUCK_VCC', 'VCC', 'pwr_out'),
      '7': ('BUCK_BOOT', 'BOOT', 'passive'), '8': ('BUCK_SW', 'SW', 'pwr_out'), '9': ('GND', 'EP', 'pwr_in')},
     '', 'LMR33630ADDAR', 'm2', note='LCSC 확인 필요')
C('C30', '10uF/50V', '15V', 'GND', C1206, '', 'm2')
C('C31', '10uF/50V', '15V', 'GND', C1206, '', 'm2')
C('C32', '100nF/50V', '15V', 'GND', C0603, L_100N50, 'm2')
C('C33', '100nF', 'BUCK_BOOT', 'BUCK_SW', C0402, L_100N, 'm2')
C('C34', '1uF', 'BUCK_VCC', 'GND', C0402, L_1U, 'm2')
part('L1', '6.8uH/6A', 'Inductor_SMD:L_Bourns_SRP7028A_7.3x6.6mm',
     {'1': ('BUCK_SW', '1', 'passive'), '2': ('3V3_M2', '2', 'pwr_out')}, '', 'Bourns SRP7028A-6R8M', 'm2',
     note='Isat>=5A; LCSC 확인 필요')
R('R30', '100k 1%', '3V3_M2', 'BUCK_FB', R0402, L_100K, 'm2')
R('R31', '43.2k 1%', 'BUCK_FB', 'GND', R0402, '', 'm2')
for i in range(4):
    C('C%d' % (35 + i), '22uF/25V', '3V3_M2', 'GND', C0805, L_22U, 'm2')
C('C39', '100nF', '3V3_M2', 'GND', C0402, L_100N, 'm2')
R('R32', '1k', '3V3_M2', 'LED_M2_A', R0402, L_1K, 'm2')
led('D30', 'LED_M2_A', 'm2')
# added by schematic agent: CLKREQ# is open-drain on the card side, needs a pull-up (ERC open-drain-pullup)
R('R33', '10k', '3V3_M2', 'PCIE2_CLKREQ_N', R0402, L_10K, 'm2', note='CLKREQ# pull-up (added by schematic agent)')

# ---------------------------------------------------------------- vehicle power input
part('J1', 'Micro-Fit 2x5 R/A', 'Connector_Molex:Molex_Micro-Fit_3.0_43045-1000_2x05_P3.00mm_Horizontal',
     {'1': ('VIN_RAW', 'VIN', 'pwr_out'), '2': ('VIN_RAW', 'VIN', 'passive'), '3': ('IGN_IN', 'IGN', 'passive'),
      '4': ('CAN0_H', 'CAN0_H', 'passive'), '5': ('CAN1_H', 'CAN1_H', 'passive'), '6': ('GND', 'GND', 'passive'),
      '7': ('GND', 'GND', 'passive'), '8': ('GND', 'GND', 'passive'), '9': ('CAN0_L', 'CAN0_L', 'passive'),
      '10': ('CAN1_L', 'CAN1_L', 'passive')}, '', 'Molex 43045-1000', 'power', note='LCSC 확인 필요')
two('F1', 'Fuse 7.5A slow 2920', 'Fuse:Fuse_2920_7451Metric', 'VIN_RAW', 'VIN_F', '', 'SMD fuse/PTC >=40V (확인 필요)', 'power')
two('D1', 'SMBJ36CA', 'Diode_SMD:D_SMB', 'VIN_F', 'GND', 'C83326', 'SMBJ36CA (bidir)', 'power')
part('U1', 'LM74700QDBVRQ1', 'Package_TO_SOT_SMD:SOT-23-6',
     {'1': ('LM_VCAP', 'VCAP', 'passive'), '2': ('GND', 'GND', 'pwr_in'), '3': ('VIN_F', 'EN', 'in'),
      '4': ('VIN_P', 'CATHODE', 'passive'), '5': ('LM_GATE', 'GATE', 'out'), '6': ('VIN_F', 'ANODE', 'pwr_in')},
     'C2941042', 'LM74700QDBVRQ1', 'power')
C('C1', '100nF/50V', 'LM_VCAP', 'VIN_F', C0603, L_100N50, 'power')
part('Q1', 'N-MOSFET 60V', 'Package_TO_SOT_SMD:TO-252-2',
     {'1': ('LM_GATE', 'G', 'in'), '2': ('VIN_P', 'D', 'passive'), '3': ('VIN_F', 'S', 'passive')},
     '', '60V N-FET DPAK, Rds<10mR (e.g. IPD50N06S4L-12, 확인 필요)', 'power')
two('D2', 'SMBJ30A', 'Diode_SMD:D_SMB', 'GND', 'VIN_P', '', 'SMBJ30A (uni, K=VIN_P)', 'power', names=('A', 'K'))
P[-1]['pins'] = {'1': ('VIN_P', 'K', 'passive'), '2': ('GND', 'A', 'passive')}
C('C2', '10uF/50V', 'VIN_P', 'GND', C1206, '', 'power')
C('C3', '10uF/50V', 'VIN_P', 'GND', C1206, '', 'power')
two('C4', '100uF/63V', 'Capacitor_SMD:CP_Elec_10x10.5', 'VIN_P', 'GND', '', 'Alu 100uF 63V 10x10.5', 'power',
    names=('+', '-'))
part('U2', 'URB2415LD-60WR3', 'VEB:DCDC_2x1inch_URB_LD-60W',
     {'1': ('VIN_P', '+Vin', 'pwr_in'), '2': ('GND', '-Vin', 'pwr_in'), '3': ('DCDC_CTRL', 'Ctrl', 'in'),
      '4': ('15V', '+Vo', 'pwr_out'), '5': (None, 'Trim', 'passive'), '6': ('GND', '-Vo', 'pwr_in')},
     'C42389623', 'URB2415LD-60WR3', 'power', note='THT, hand solder; pin geometry 확인 필요')
two('C5', '220uF/25V', 'Capacitor_SMD:CP_Elec_10x10.5', '15V', 'GND', '', 'Alu 220uF 25V 10x10.5', 'power',
    names=('+', '-'))
C('C6', '10uF/50V', '15V', 'GND', C1206, '', 'power')
part('J2', 'Nano-Fit 1x2 15V OUT', 'Connector_Molex:Molex_Nano-Fit_105309-xx02_1x02_P2.50mm_Vertical',
     {'1': ('15V', '15V', 'passive'), '2': ('GND', 'GND', 'passive'), 'MP': (None, 'MP', 'passive')},
     '', 'Molex 105309-1202', 'power', note='cable to baseboard J12 (pin polarity 확인 필요)')

# enable logic: module ON when IGN or PWR_HOLD. Ctrl open = ON, Ctrl low = OFF (확인 필요)
R('R1', '220k', 'VIN_P', 'EN_N', R0603, '', 'power')
two('D3', 'BZT52C12', 'Diode_SMD:D_SOD-123', 'EN_N', 'GND', '', 'BZT52C12 12V zener', 'power', names=('K', 'A'))
nmos('Q2', 'EN_N', 'DCDC_CTRL', 'GND', 'power')
R('R2', '47k', 'IGN_IN', 'IGN_DIV', R0603, '', 'power')
R('R3', '47k', 'IGN_DIV', 'GND', R0402, '', 'power')
two('D4', 'BZT52C5V1', 'Diode_SMD:D_SOD-123', 'IGN_DIV', 'GND', '', 'BZT52C5V1 zener', 'power', names=('K', 'A'))
C('C7', '100nF', 'IGN_DIV', 'GND', C0402, L_100N, 'power')
nmos('Q3', 'IGN_DIV', 'EN_N', 'GND', 'power')
nmos('Q4', 'IGN_DIV', 'IGN_SENSE_N', 'GND', 'power')
R('R4', '10k', '3V3', 'IGN_SENSE_N', R0402, L_10K, 'power')
R('R5', '1k', 'PWR_HOLD', 'HOLD_G', R0402, L_1K, 'power')
R('R6', '100k', 'HOLD_G', 'GND', R0402, L_100K, 'power')
nmos('Q5', 'HOLD_G', 'EN_N', 'GND', 'power')
R('R7', '15k', 'IGN_IN', 'LED_IGN_A', R0805, '', 'power')
led('D5', 'LED_IGN_A', 'power')
R('R8', '1k', '3V3', 'LED_3V3_A', R0402, L_1K, 'power')
led('D6', 'LED_3V3_A', 'power')
C('C8', '10uF', '3V3', 'GND', C0603, L_10U, 'power')
C('C9', '10uF', '5V', 'GND', C0603, L_10U, 'power')

# ---------------------------------------------------------------- CAN FD x2
def tcan(ref, txd, rxd, h, l, sheet):
    part(ref, 'TCAN1044AVDRQ1', 'Package_SO:SOIC-8_3.9x4.9mm_P1.27mm',
         {'1': (txd, 'TXD', 'in'), '2': ('GND', 'GND', 'pwr_in'), '3': ('5V', 'VCC', 'pwr_in'),
          '4': (rxd, 'RXD', 'out'), '5': ('3V3', 'VIO', 'pwr_in'), '6': (l, 'CANL', 'bidi'),
          '7': (h, 'CANH', 'bidi'), '8': ('GND', 'STB', 'in')}, 'C3234993', 'TCAN1044AVDRQ1', sheet)

def canbus(i, txd, rxd, base):
    h, l = 'CAN%d_H' % i, 'CAN%d_L' % i
    tcan('U%d' % base, txd, rxd, h, l, 'can')
    C('C%d' % base, '100nF', '5V', 'GND', C0402, L_100N, 'can')
    C('C%d' % (base + 1), '100nF', '3V3', 'GND', C0402, L_100N, 'can')
    part('D%d' % base, 'ESD CAN', SOT23, {'1': (h, 'K1', 'passive'), '2': (l, 'K2', 'passive'), '3': ('GND', 'A', 'passive')},
         '', 'PESD2CANFD24LT-Q (확인 필요)', 'can')
    two('JP%d' % i, 'TERM', 'Jumper:SolderJumper-2_P1.3mm_Open_RoundedPad1.0x1.5mm', h, 'CAN%d_HT' % i, '', '', 'can')
    R('R%d' % base, '60.4R', 'CAN%d_HT' % i, 'CAN%d_MID' % i, R0603, '', 'can')
    R('R%d' % (base + 1), '60.4R', 'CAN%d_MID' % i, l, R0603, '', 'can')
    C('C%d' % (base + 2), '4.7nF', 'CAN%d_MID' % i, 'GND', C0603, '', 'can')

canbus(0, 'CAN0_TXD', 'CAN0_RXD', 40)
canbus(1, 'CAN1_TXD', 'CAN1_RXD', 50)
part('U60', 'MCP2518FDT-E/SL', 'Package_SO:SOIC-14_3.9x8.7mm_P1.27mm',
     {'1': ('CAN1_TXD', 'TXCAN', 'out'), '2': ('CAN1_RXD', 'RXCAN', 'in'), '3': (None, 'CLKO/SOF', 'out'),
      '4': ('MCP_INT_N', 'INT', 'out'), '5': (None, 'OSC2', 'passive'), '6': ('MCP_OSC', 'OSC1', 'in'),
      '7': ('GND', 'VSS', 'pwr_in'), '8': (None, 'INT1/GPIO1', 'bidi'), '9': (None, 'INT0/GPIO0/XSTBY', 'bidi'),
      '10': ('SPI1_SCK', 'SCK', 'in'), '11': ('SPI1_MOSI', 'SDI', 'in'), '12': ('SPI1_MISO', 'SDO', 'out'),
      '13': ('SPI1_CS0_N', 'nCS', 'in'), '14': ('3V3', 'VDD', 'pwr_in')}, 'C626758', 'MCP2518FDT-E/SL', 'can')
C('C60', '100nF', '3V3', 'GND', C0402, L_100N, 'can')
C('C61', '10uF', '3V3', 'GND', C0603, L_10U, 'can')
part('Y1', '40MHz XO 3.3V', 'Oscillator:Oscillator_SMD_Kyocera_KC2520Z-4Pin_2.5x2.0mm',
     {'1': ('3V3', 'OE', 'in'), '2': ('GND', 'GND', 'pwr_in'), '3': ('MCP_OSC', 'OUT', 'out'), '4': ('3V3', 'VDD', 'pwr_in')},
     '', '40MHz CMOS XO 2520, +-50ppm (확인 필요)', 'can')
C('C62', '100nF', '3V3', 'GND', C0402, L_100N, 'can')
R('R60', '10k', '3V3', 'MCP_INT_N', R0402, L_10K, 'can')
R('R61', '10k', '3V3', 'SPI1_CS0_N', R0402, L_10K, 'can')

# ---------------------------------------------------------------- IMU BMI088 (SPI0)
part('U70', 'BMI088', 'VEB:Bosch_LGA-16_3x4.5mm_P0.5mm',
     {'1': (None, 'INT2', 'out'), '2': (None, 'NC', 'passive'), '3': ('3V3', 'VDD', 'pwr_in'),
      '4': ('GND', 'GNDA', 'pwr_in'), '5': ('SPI0_CS1_N', 'CSB2', 'in'), '6': ('GND', 'GNDIO', 'pwr_in'),
      '7': ('GND', 'PS', 'in'), '8': ('SPI0_SCK', 'SCK', 'in'), '9': ('SPI0_MOSI', 'SDI', 'in'),
      '10': ('SPI0_MISO', 'SDO2', 'out'), '11': ('3V3', 'VDDIO', 'pwr_in'), '12': ('IMU_GYR_INT', 'INT3', 'out'),
      '13': (None, 'INT4', 'out'), '14': ('SPI0_CS0_N', 'CSB1', 'in'), '15': ('SPI0_MISO', 'SDO1', 'out'),
      '16': ('IMU_ACC_INT', 'INT1', 'out')}, 'C194919', 'BMI088', 'imu')
C('C70', '100nF', '3V3', 'GND', C0402, L_100N, 'imu')
C('C71', '100nF', '3V3', 'GND', C0402, L_100N, 'imu')
R('R70', '10k', '3V3', 'SPI0_CS0_N', R0402, L_10K, 'imu')
R('R71', '10k', '3V3', 'SPI0_CS1_N', R0402, L_10K, 'imu')

# ---------------------------------------------------------------- GNSS MAX-M10S (UART1)
part('U80', 'MAX-M10S-00B', 'RF_GPS:ublox_MAX',
     {'1': ('GND', 'GND', 'pwr_in'), '2': ('UART1_RXD', 'TXD', 'out'), '3': ('UART1_TXD', 'RXD', 'in'),
      '4': ('GNSS_PPS', 'TIMEPULSE', 'out'), '5': (None, 'EXTINT', 'in'), '6': ('3V3', 'V_BCKP', 'pwr_in'),
      '7': ('3V3', 'VCC_IO', 'pwr_in'), '8': ('3V3', 'VCC', 'pwr_in'), '9': ('GNSS_RST_N', '~RESET', 'in'),
      '10': ('GND', 'GND', 'pwr_in'), '11': ('GNSS_RF', 'RF_IN', 'in'), '12': ('GND', 'GND', 'pwr_in'),
      '13': (None, 'LNA_EN', 'out'), '14': ('GNSS_VCCRF', 'VCC_RF', 'pwr_out'), '15': (None, 'Reserved', 'passive'),
      '16': (None, 'SDA', 'bidi'), '17': (None, 'SCL', 'in'), '18': ('GNSS_SAFEBOOT_N', '~SAFEBOOT', 'in')},
     'C4153167', 'MAX-M10S-00B', 'gnss')
C('C80', '10uF', '3V3', 'GND', C0603, L_10U, 'gnss')
C('C81', '100nF', '3V3', 'GND', C0402, L_100N, 'gnss')
R('R80', '47R 1206', 'GNSS_VCCRF', 'ANT_BIAS', R1206, '', 'gnss', note='active antenna current limit (short ~70 mA)')
C('C82', '100nF', 'ANT_BIAS', 'GND', C0402, L_100N, 'gnss')
two('L80', '47nH', L0402, 'ANT_BIAS', 'ANT', '', 'Murata LQG15HS47NJ02 (확인 필요)', 'gnss')
C('C83', '47pF', 'ANT', 'GNSS_RF', C0402, '', 'gnss', note='DC block, NP0')
part('J4', 'U.FL GNSS', 'Connector_Coaxial:U.FL_Hirose_U.FL-R-SMT-1_Vertical',
     {'1': ('ANT', 'SIG', 'passive'), '2': ('GND', 'GND', 'passive')}, '', 'Hirose U.FL-R-SMT-1', 'gnss',
     note='LCSC 확인 필요')
part('TP1', 'TP', TP, {'1': ('GNSS_RST_N', 'TP', 'passive')}, '', '', 'gnss')
part('TP2', 'TP', TP, {'1': ('GNSS_SAFEBOOT_N', 'TP', 'passive')}, '', '', 'gnss')

# ---------------------------------------------------------------- USB3 Type-A host port
part('U90', 'AP22615AWU-7', 'Package_TO_SOT_SMD:TSOT-23-6',
     {'1': ('VBUS_A', 'OUT', 'pwr_out'), '2': ('GND', 'GND', 'pwr_in'), '3': ('USB_FLG_N', 'FLG', 'oc'),
      '4': ('USB_EN', 'EN', 'in'), '5': ('USB_ISET', 'ISET', 'passive'), '6': ('5V', 'IN', 'pwr_in')},
     'C2680357', 'AP22615AWU-7', 'usb')
R('R90', '0R', '5V', 'USB_EN', R0402, '', 'usb', note='EN active-high assumed (확인 필요)')
R('R91', '0R', 'USB_EN', 'GND', R0402, '', 'usb', dnp=True, note='DNP: fit instead of R90 if EN active-low')
R('R92', '4.7k 1%', 'USB_ISET', 'GND', R0402, '', 'usb', note='ILIM ~1.5A (formula 확인 필요)')
R('R93', '10k', '3V3', 'USB_FLG_N', R0402, L_10K, 'usb')
C('C90', '10uF', '5V', 'GND', C0603, L_10U, 'usb')
C('C91', '22uF/25V', 'VBUS_A', 'GND', C0805, L_22U, 'usb')
C('C92', '22uF/25V', 'VBUS_A', 'GND', C0805, L_22U, 'usb')
C('C93', '100nF', 'VBUS_A', 'GND', C0402, L_100N, 'usb')
part('J5', 'USB3.0 Type-A', 'Connector_USB:USB3_A_Molex_48393-001',
     {'1': ('VBUS_A', 'VBUS', 'pwr_in'), '2': ('USB_D_N', 'D-', 'bidi'), '3': ('USB_D_P', 'D+', 'bidi'),
      '4': ('GND', 'GND', 'pwr_in'), '5': ('USBSS_RX_N', 'SSRX-', 'out'), '6': ('USBSS_RX_P', 'SSRX+', 'out'),
      '7': ('GND', 'GND_DRAIN', 'pwr_in'), '8': ('USBSS_TX_N', 'SSTX-', 'in'), '9': ('USBSS_TX_P', 'SSTX+', 'in'),
      '10': ('GND', 'SHIELD', 'passive')}, '', 'Molex 48393-0003', 'usb', note='LCSC 확인 필요')
# TPD4E05U06 flow-through: IO 1,2,4,5 (pads 10,9,7,6 are NC, same trace passes over them); GND 3,8
part('U91', 'TPD4E05U06DQAR', 'Package_SON:USON-10_2.5x1.0mm_P0.5mm',
     {'1': ('USBSS_RX_N', 'IO1', 'passive'), '2': ('USBSS_RX_P', 'IO2', 'passive'), '3': ('GND', 'GND', 'pwr_in'),
      '4': ('USBSS_TX_N', 'IO3', 'passive'), '5': ('USBSS_TX_P', 'IO4', 'passive'), '6': ('USBSS_TX_P', 'NC', 'passive'),
      '7': ('USBSS_TX_N', 'NC', 'passive'), '8': ('GND', 'GND', 'pwr_in'), '9': ('USBSS_RX_P', 'NC', 'passive'),
      '10': ('USBSS_RX_N', 'NC', 'passive')}, 'C138714', 'TPD4E05U06DQAR', 'usb')
part('U92', 'TPD4E05U06DQAR', 'Package_SON:USON-10_2.5x1.0mm_P0.5mm',
     {'1': ('USB_D_N', 'IO1', 'passive'), '2': ('USB_D_P', 'IO2', 'passive'), '3': ('GND', 'GND', 'pwr_in'),
      '4': (None, 'IO3', 'passive'), '5': (None, 'IO4', 'passive'), '6': (None, 'NC', 'passive'),
      '7': (None, 'NC', 'passive'), '8': ('GND', 'GND', 'pwr_in'), '9': ('USB_D_P', 'NC', 'passive'),
      '10': ('USB_D_N', 'NC', 'passive')}, 'C138714', 'TPD4E05U06DQAR', 'usb')

# ---------------------------------------------------------------- test points, mechanics
for i, n in enumerate(['VIN_P', '15V', '3V3_M2', '3V3', '5V', 'GND', 'VBUS_A', 'IGN_SENSE_N']):
    part('TP%d' % (10 + i), 'TP', TP, {'1': (n, 'TP', 'passive')}, '', '', 'misc')
for i in range(4):
    part('H%d' % (i + 1), 'M2.5 hole', 'VEB:MountingHole_2.7mm_M2.5_Pad', {'1': ('GND', 'MH', 'passive')}, '', '', 'misc')
for i in range(3):
    part('FID%d' % (i + 1), 'Fiducial', 'Fiducial:Fiducial_1mm_Mask2mm', {}, '', '', 'misc')

# high-speed differential pairs: (P, N, class)
DIFF = [('PCIE2_TX0_P', 'PCIE2_TX0_N', 'PCIE'), ('PCIE2_TX1_P', 'PCIE2_TX1_N', 'PCIE'),
        ('PCIE2_RX0_P', 'PCIE2_RX0_N', 'PCIE'), ('PCIE2_RX1_P', 'PCIE2_RX1_N', 'PCIE'),
        ('PCIE2_CLK_P', 'PCIE2_CLK_N', 'PCIE'), ('USBSS_TX_P', 'USBSS_TX_N', 'USB'),
        ('USBSS_RX_P', 'USBSS_RX_N', 'USB'), ('USB_D_P', 'USB_D_N', 'USB')]
POWER_W = {'VIN_RAW': 2.0, 'VIN_F': 2.0, 'VIN_P': 2.0, '15V': 2.0, '3V3_M2': 1.5, 'BUCK_SW': 1.2,
           '5V': 0.8, 'VBUS_A': 0.8, '3V3': 0.5, 'GND': 0.5}

def nets():
    d = {}
    for p in P:
        for pad, (n, name, t) in p['pins'].items():
            if n:
                d.setdefault(n, []).append((p['ref'], pad, name, t))
    return d

if __name__ == '__main__':
    d = nets()
    print(len(P), 'parts', len(d), 'nets')
    for n, l in sorted(d.items()):
        if len(l) < 2:
            print('single-pin net', n, l)
