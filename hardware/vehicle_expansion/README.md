# 차량 확장 보드

이 문서는 Jetson Orin 베이스보드의 확장 커넥터에 꽂는 차량 확장 보드의 설명서입니다. 보드가 하는 일, 커넥터의 핀 배치, 전원과 시동 연동, 설계 파일을 다시 만드는 순서, 주문 전에 확인할 것, 이 설계에 남아 있는 한계를 다룹니다.

이 보드는 아직 제작하지 않았습니다. 아래에 적은 검사 결과는 설계 파일을 프로그램으로 검사한 것이고, 신호 무결성, 전원, 열 시뮬레이션과 실물 측정은 하지 않았습니다. `[E번호]`는 문서 끝의 출처 목록을 가리키고, 근거를 확인하지 못한 내용은 "확인 필요"로 적었습니다.

## 1. 개요

차량 확장 보드는 Antmicro Jetson Orin Baseboard rev 1.3.4의 확장 소켓 J11에 꽂는 4층 기판입니다. 차량의 12V 전원을 15V로 바꿔 베이스보드에 공급하고, 가속기 카드를 꽂는 M.2 슬롯, CAN FD 2채널, IMU, GNSS, USB 3 포트를 더합니다. 차량 컴퓨터 전체에서 이 보드가 맡는 자리는 [차량 AI 컴퓨터 설계](../../docs/13_vehicle_computer_design.md)에 있습니다.

신호는 모두 보드 아랫면의 플러그 P1을 거쳐 J11과 오갑니다. 전원은 J11로 보내지 않고, J2의 15V를 케이블로 베이스보드의 DC 입력 J12에 넣습니다 [E1].

| 항목 | 값 | 출처 |
|---|---|---|
| 크기 | 122 x 60mm, 왼쪽 위 모서리를 1.5 x 23.75mm 따냄 | [E3] |
| 층 구성 | 4층. L1 신호와 고속 쌍, L2 GND, L3 GND와 전원 영역(3V3_M2, 15V, VIN_P), L4 신호와 고속 쌍의 P1 쪽 끝 | [E3] |
| 두께와 스택업 | 1.6mm, JLCPCB JLC04161H-7628 | [E3][E19] |
| 결합 높이 | 베이스보드와 10mm 간격 | [E1][E5] |
| 부품 수 | 141개. 기계 실장 112개, 손 납땜 5개 | [E1][E2] |

따낸 자리는 베이스보드의 모듈 소켓 걸쇠 위를 비우기 위한 것입니다 [E3]. L1과 L4의 빈 곳은 GND로 채웠고, L1의 전원 입력부에는 VIN_F와 VIN_RAW 영역이 있습니다 [E3]. 보드 파일에는 두께만 들어 있고 스택업은 들어 있지 않습니다. 고속 신호의 선폭은 JLC04161H-7628(바깥층과 안층 사이 프리프레그 0.2104mm, 코어 1.065mm)을 가정하고 정했으므로 주문할 때 같은 스택업을 고릅니다 [E19]. 기계 실장 부품 가운데 P1, C53, C54는 아랫면에 있어 양면 조립이 필요합니다. 손으로 납땜하는 부품은 U2, J1, J2, J5와 M.2 스페이서 1개이고, 나머지 24개는 시험 패드, 기준 마크, 고정 구멍, 납땜 점퍼, 실장하지 않는 부품입니다 [E2].

![차량 확장 보드 윗면 조립도](fab/preview/assembly_top.png)

그림의 왼쪽 끝이 베이스보드의 J11 위에 놓이고 오른쪽 끝에 차량 커넥터 J1이 있습니다. 왼쪽 위의 세로로 긴 사각형이 M.2 소켓 J3, 아래쪽 가운데의 큰 사각형이 DC-DC 모듈 U2, 아래쪽 가장자리의 J5가 USB 포트, 그 옆 J2가 15V 출력입니다.

```mermaid
flowchart LR
  subgraph VEB["차량 확장 보드"]
    J1["J1 차량 커넥터"] --> PROT["F1 퓨즈, U1과 Q1 역접속 보호, D1과 D2 TVS"]
    PROT --> U2["U2 절연 DC-DC 15V 60W"]
    U2 --> J2["J2 15V 출력"]
    U2 --> U3["U3 3.3V 3A 강압"]
    U3 --> J3["J3 M.2 가속기 슬롯"]
    J1 -- "IGN" --> LOGIC["시동 감지와 전원 유지"]
    LOGIC --> U2
    J1 --- CAN0["U40 CAN FD 0"]
    J1 --- CAN1["U50 CAN FD 1"]
    CAN1 --- U60["U60 MCP2518FD"]
    U60 --- XLT["U4 1.8V, U61과 U81 레벨 변환"]
    GNSS["U80 GNSS"] --- XLT
    P1["P1 플러그"] -- "PCIe 2레인" --- J3
    P1 -- "CAN" --- CAN0
    P1 -- "SPI1, UART1, PPS" --- XLT
    P1 -- "SPI0" --- IMU["U70 IMU"]
    P1 -- "USB 3" --- USB["J5 USB 3 Type-A"]
    P1 -- "GPIO" --- LOGIC
  end
  BAT["차량 배터리 12V, 시동 신호, CAN 버스"] --- J1
  P1 --- J11["베이스보드 J11"]
  J2 -- "케이블" --> J12["베이스보드 J12"]
  ANT["GNSS 안테나"] --- GNSS
```

## 2. 기능과 주요 부품

부품과 연결의 기준은 [design.py](scripts/design.py)이고, 아래 표의 부품 번호와 값은 모두 이 파일에서 가져왔습니다 [E1].

| 기능 | 부품 | 비고 |
|---|---|---|
| 가속기 M.2 슬롯 | J3 TE 1-2199230-6, H5와 H6 Wurth 9774025243R | M-key, PCIe 2레인, 전원 3V3_M2 |
| 차량 전원 입력 | J1 Molex 43045-1000, F1 Littelfuse 0452012.MRL | 12A 지연형 퓨즈, 75V DC |
| 역접속 보호 | U1 LM74700QDBVRQ1, Q1 IPD50N06S4L-12-VB | 이상적 다이오드 제어기와 60V N채널 MOSFET |
| 서지 흡수 | D1 SMBJ33CA, D2 SMCJ33A, C4 100uF 63V | D1은 퓨즈 뒤, D2는 Q1 뒤 |
| 15V 변환 | U2 Traco TEN 60-2413WIN | 입력 9~36V, 출력 15V 4A, 절연형 |
| 15V 출력 | J2 Molex 105309-1202 | 베이스보드 J12로 가는 케이블 |
| 3.3V 강압 | U3 LMR33630ADDAR, L1 6.8uH | 15V에서 3V3_M2 3A, M.2 전용 |
| 1.8V와 레벨 변환 | U4 XC6206P182MR, U61과 U81 SN74AXC4T774PWR | Jetson 1.8V 핀과 3.3V 부품 사이 |
| CAN FD 0 | U40 TCAN1044AVDRQ1, D40 PESD2CANFD24LT-QR | Jetson 내장 CAN 제어기 사용 |
| CAN FD 1 | U60 MCP2518FDT-E/SL, Y1 40MHz, U50, D50 | SPI1로 연결 |
| IMU | U70 BMI088 | SPI0, CS0 가속도계, CS1 자이로 |
| GNSS | U80 MAX-M10S-00B, J4 U.FL | UART1과 PPS |
| USB 3 포트 | J5 Molex 48393-0003, U90 AP22615AWU-7, U91과 U92 TPD4E05U06DQAR | VBUS 전류 제한 1.45A |
| 시동 감지와 전원 유지 | Q2, Q3, Q4 2N7002, Q5 MMBT3904, D3, D4 | 4장 참고 |

U2는 2 x 1인치 관통형 모듈이고 LCSC에서 팔지 않습니다. 대체품 후보는 XP Power JTL6024S15이고 핀 배치가 같은지는 도면으로 확인 필요입니다 [E1][E7]. U3의 EN은 R34(100kΩ)를 거쳐 J11의 3V3에 묶여 있어 Jetson 모듈이 켜진 뒤에만 M.2 전원이 들어갑니다. R34는 15V 없이 3V3만 있을 때 EN 핀으로 흘러드는 전류를 30uA 이하로 묶지만 [E11], 이 보드의 15V를 끈 채 베이스보드를 다른 전원으로 오래 켜 두는 일은 피합니다. 베이스보드에는 전원을 한 가지만 연결합니다. USB-C 전원이나 PoE로 켤 때는 15V 케이블을 J12에서 먼저 뽑고, 케이블을 꽂고 쓰는 동안에는 USB-C 충전기나 전원을 내보내는 USB-C 장치(충전 기능이 있는 모니터나 도킹 스테이션 등), PoE를 연결하지 않습니다(8장). U4는 J11의 3V3에서 1.8V를 만들고, 이 1.8V가 BMI088의 VDDIO, 레벨 변환기의 Jetson 쪽, 풀업 저항의 기준이 됩니다. J11의 1V8 핀(73번)은 베이스보드에서 연결되어 있지 않아 쓰지 않습니다 [E1][E4].

## 3. 커넥터와 핀 배치

### 3.1 차량 커넥터 J1

J1은 Molex Micro-Fit 3.0 2 x 5 직각형(43045-1000)입니다. 같은 핀 표가 보드 아랫면 실크스크린에 있습니다 [E1][E3].

| 핀 | 신호 | 설명 |
|---|---|---|
| 1, 2 | VIN | 배터리 상시 전원 9~32V |
| 3 | IGN | 시동 신호(감지 전용) |
| 4, 9 | CAN0_H, CAN0_L | CAN FD 0 |
| 5, 10 | CAN1_H, CAN1_L | CAN FD 1 |
| 6, 7, 8 | GND | 차체 접지 |

CAN 종단 저항은 기본으로 연결되어 있지 않습니다. 보드를 버스 끝에 둘 때 납땜 점퍼 JP0(CAN0)이나 JP1(CAN1)을 이으면 120.8Ω이 걸립니다. 분할 종단용 커패시터 C42와 C52(4.7nF)는 실장하지 않으며, 점퍼가 열린 상태에서는 달지 않습니다. 달면 CANL에 60.4Ω과 4.7nF가 GND로 남기 때문입니다 [E1].

### 3.2 15V 출력 J2

J2는 Molex Nano-Fit 1 x 2 수직형(105309-1202)이고 윗면 실크스크린에 +15V와 GND가 적혀 있습니다 [E1][E3].

| 핀 | 신호 | 베이스보드 J12 |
|---|---|---|
| 1 | +15V | 1번(+) |
| 2 | GND | 2번(GND) |

베이스보드 J12(Molex Nano-Fit 105430-1202)는 윗면을 위로 하고 커넥터 입구를 몸 쪽으로 두었을 때 오른쪽 접점이 1번(+)입니다 [E4]. 케이블은 1번끼리, 2번끼리 잇습니다. 회로를 분석하면 J12에는 역접속 보호가 없으므로(실물 확인 필요) 처음 꽂기 전에 멀티미터로 극성을 확인합니다.

### 3.3 GNSS 안테나 커넥터 J4

J4는 Hirose U.FL-R-SMT-1(10)이고 중심 핀이 RF 신호, 바깥 접점이 GND입니다. 중심 핀에는 능동 안테나용 직류 전원이 함께 실립니다. MAX-M10S의 VCC_RF(약 3.2V)가 R80(47Ω)과 L80(47nH)을 거쳐 나가며, 안테나가 15mA를 쓰면 약 2.5V가 됩니다 [E1][E14]. 쓸 안테나의 전압과 전류 범위는 확인 필요입니다.

### 3.4 USB 3 포트 J5

J5는 USB 3.0 Type-A 호스트 포트(Molex 48393-0003)입니다. VBUS는 U90이 켜고 끄며 전류 제한은 R92(4.7kΩ)로 정한 1.45A입니다 [E1][E13].

| 핀 | 신호 | J11 핀 |
|---|---|---|
| 1 | VBUS(5V, 1.45A 제한) | 77, 79의 5V에서 U90을 거침 |
| 2, 3 | D-, D+ | 41, 43 |
| 5, 6 | SSRX-, SSRX+ | 24, 26 |
| 8, 9 | SSTX-, SSTX+ | 21, 23 |
| 4, 7, 외함 | GND | GND |

베이스보드를 기본 사양으로 조립하면 J11의 41번과 43번에 USB 2.0 신호가 나오지 않습니다. 베이스보드 아랫면의 R134와 R141(0Ω 0402) 자리가 비어 있기 때문이며, 이 두 저항을 달아야 USB 2.0 장치가 동작합니다 [E4].

### 3.5 M.2 슬롯 J3

J3는 M-key 소켓(TE 1-2199230-6, 높이 4.2mm)이고 PCIe 2레인(레인 0과 1), 기준 클럭, PERST#(50번), CLKREQ#(52번), 3.3V 전원만 연결했습니다. 레인 2와 3, SMBus, PEWAKE#, DEVSLP, SUSCLK, LED1#, PEDET는 연결하지 않았습니다 [E1].

| 카드 길이 | 실장할 스페이서 |
|---|---|
| 2280 | H6 (기본) |
| 2242 | H5 |

스페이서는 Wurth 9774025243R(M2 나사, 높이 2.5mm, 표면 실장형)이고 둘 가운데 하나만 손으로 납땜합니다. 2280 카드를 쓰면서 H5까지 달면 H5가 카드 가운데 아래에 놓여 카드 아랫면 부품과 닿을 수 있습니다 [E1][E15].

### 3.6 확장 커넥터 J11

P1은 Samtec ERM8-040-05.0-L-DV-K-TR이고 베이스보드의 ERF8 소켓 J11과 맞물립니다. 아래는 보드가 쓰는 핀이며 기준은 design.py의 `J11_MAP`입니다 [E1]. 레벨은 NVIDIA 데이터시트의 핀 설명을 따랐습니다 [E17]. 1.8V 신호 가운데 3.3V 부품으로 가는 것은 레벨 변환기 U61과 U81을 거칩니다.

| 핀 | 신호 | 레벨 | 쓰임 |
|---|---|---|---|
| 3, 5 / 6, 8 | PCIE2_TX1, PCIE2_RX1 | 차동 | M.2 레인 1 |
| 9, 11 / 12, 14 | PCIE2_TX0, PCIE2_RX0 | 차동 | M.2 레인 0 |
| 15, 17 | PCIE2_CLK | 차동 | M.2 기준 클럭 |
| 21, 23 / 24, 26 | USBSS_TX, USBSS_RX | 차동 | USB 3 |
| 41, 43 | USB_D | 차동 | USB 2.0 |
| 51, 53, 55, 57, 59 | SPI0 SCK, MOSI, MISO, CS0, CS1 | 1.8V | BMI088 |
| 52, 54, 56, 58 | SPI1 SCK, MOSI, MISO, CS0 | 1.8V | MCP2518FD |
| 39, 44 | UART1_RXD, UART1_TXD | 1.8V | GNSS |
| 40 | GPIO12 | 1.8V | GNSS_PPS |
| 31 | GPIO01 | 1.8V | MCP_INT_N |
| 33, 42 | GPIO07, GPIO11 | 1.8V | IMU_ACC_INT, IMU_GYR_INT |
| 35 | GPIO09 | 1.8V | IGN_SENSE_N |
| 36 | GPIO13 | 1.8V | PWR_HOLD |
| 46 | I2S0_SCLK | 1.8V | XLT_OE_N |
| 68, 70 | CAN_RX, CAN_TX | 3.3V | CAN FD 0 트랜시버 U40 |
| 27, 29 | PCIE2_RST*, PCIE2_CLKREQ* | 3.3V | M.2 PERST#, CLKREQ# |
| 67, 69 | 3V3 | 전원 | 논리부 전원, U4 입력 |
| 77, 79 | 5V | 전원 | CAN 트랜시버 VCC, USB VBUS |

Jetson 쪽 송신선의 AC 결합 커패시터는 베이스보드에 있어 이 보드에는 두지 않았습니다. J11의 3V3은 베이스보드에서 Jetson 모듈의 SYS_RESET*가 풀린 뒤에 켜집니다 [E4]. 보드가 3V3과 5V에서 쓰는 전류는 각각 2A 이하로 잡았고, 커넥터 접점의 허용 전류는 확인 필요입니다. 18, 20, 30, 32, 34, 45, 47, 48, 60, 63~66, 73, 74, 78, 80번은 연결하지 않았습니다. 78번과 80번에는 베이스보드의 입력 전압이 그대로 나와 있습니다 [E1][E4].

## 4. 전원과 시동 연동

### 4.1 입력 범위와 보호

입력은 차량의 상시 전원에 연결합니다. 시동을 끈 뒤에도 Jetson이 정리를 마칠 때까지 전원이 남아 있어야 하기 때문입니다. 연속 입력 범위는 9~32V이고 12V 승용차만 대상으로 합니다. 아래쪽 한계는 U2의 입력 범위 9~36V에서, 위쪽 한계는 D1과 D2의 대기 전압 33V에서 나옵니다 [E1][E6][E10].

| 상황 | 결과 |
|---|---|
| 배터리 역접속 | 막습니다. U1과 Q1이 이상적 다이오드로 동작합니다 [E8] |
| 12V 차량에 24V 점프 스타트 | 견딥니다. 24V는 33V보다 낮고 U2의 입력 범위 안입니다 |
| 차량 쪽에서 35V 이하로 억제된 로드 덤프 | 견딥니다. D2의 항복 전압은 36.7V 이상이고 U2의 서지 정격은 50V 1초입니다 [E6][E10] |
| 억제되지 않은 로드 덤프(ISO 16750-2 시험 A) | 견디지 못합니다. 1.5kW급 TVS인 D2로는 부족합니다 |
| 24V 계통 차량 | 쓸 수 없습니다. 점프 스타트와 로드 덤프가 33V를 넘습니다 |
| 시동을 걸 때의 전압 강하 | 입력이 약 8V 아래로 내려가면 U2가 꺼집니다(저전압 차단 7~8.8V, 표준 8V) [E6][E24] |

F1은 12A 지연형이고 75V DC 정격입니다 [E9]. 입력 전류가 가장 큰 경우는 9V에서 60W를 낼 때의 약 7.4A(효율 90% 가정)로 정격의 62%입니다 [E1]. 보드의 퓨즈만으로 배터리 단락 전류를 끊을 수 있는지는 확인 필요이므로 배선의 배터리 쪽에 차량용 퓨즈를 따로 답니다.

### 4.2 시동과 PWR_HOLD

U2는 Remote 핀이 열려 있거나 3~12V이면 켜지고 0~1.2V이면 꺼집니다 [E6]. 보드는 기본으로 꺼져 있습니다. R1(220kΩ)이 EN_N을 높게 당겨 Q2가 Remote를 GND로 내리기 때문입니다. IGN(J1 3번)이 들어오면 Q3가 EN_N을 낮춰 Q2가 꺼지고 U2가 켜집니다. Jetson이 PWR_HOLD를 높게 내면 Q5가 같은 일을 합니다. 따라서 U2는 IGN과 PWR_HOLD 가운데 하나라도 높으면 켜져 있고 둘 다 낮아야 꺼집니다 [E1].

시동을 켜면 15V가 베이스보드에 들어가 Jetson이 부팅합니다. 이때 베이스보드의 슬라이드 스위치 SW1이 1-2(AUTO)에 있어야 버튼을 누르지 않아도 켜집니다 [E4]. 소프트웨어가 다뤄야 하는 핀은 세 개입니다.

| 신호 | J11 핀과 Jetson 핀 | 방향 | 동작 레벨 |
|---|---|---|---|
| PWR_HOLD | 36, GPIO13 (PH.00, 줄 43) | 출력 | HIGH이면 전원 유지 |
| IGN_SENSE_N | 35, GPIO09 (PAC.06, 줄 144) | 입력 | LOW이면 시동 켜짐 |
| XLT_OE_N | 46, I2S0_SCLK (PH.07, 줄 50) | 출력 | LOW이면 레벨 변환기 켜짐 |

줄 번호는 NVIDIA Jetson.GPIO의 핀 정의에서 가져온 값이고 실제 장치의 `gpioinfo` 출력과 맞는지는 확인 필요입니다 [E18]. 소프트웨어는 다음 순서로 동작해야 합니다.

1. 부팅 직후 PWR_HOLD를 HIGH로 올립니다. 이 핀은 부팅 기본값이 풀다운 입력이어서 올리기 전에는 시동 신호만으로 전원이 유지됩니다 [E18].
2. IGN_SENSE_N을 읽어 시동 상태를 봅니다. NVIDIA 기본 MB1 설정은 GPIO09를 LOW 출력으로 만들므로 입력으로 바꿔야 합니다 [E18].
3. SPI0과 SPI1 핀을 SPI 기능으로 설정한 다음 XLT_OE_N을 LOW로 내립니다. 기본값은 R63(4.7kΩ)이 1.8V로 당긴 HIGH이고, 이때 U61과 U81의 입출력은 모두 끊겨 있어 SPI1, UART1, PPS, MCP_INT_N이 동작하지 않습니다 [E1][E12].
4. 시동이 꺼지면 녹화를 닫고 시스템을 종료합니다. 종료되어 PWR_HOLD가 LOW가 되면 U2가 꺼집니다. 종료 도중에 시동이 다시 켜지면 전원이 끊기지 않으므로 이 경우에는 전원 끄기 대신 재부팅을 씁니다.

저장소의 소프트웨어에는 PWR_HOLD를 올리는 부분이 아직 없습니다. [realityview/power.py](../../realityview/power.py)는 시동 입력을 읽기만 하고 [deploy/systemd](../../deploy/systemd/)의 서비스는 이 핀을 다루지 않습니다. 이 상태에서는 시동을 끄면 10밀리초 안팎에 U2가 꺼져 4번의 종료 절차를 밟지 못합니다(R2, R3, C7과 R1, C12의 시정수로 계산한 값) [E1]. 부팅 초기에 이 핀을 HIGH로 잡고 종료가 끝날 때까지 놓지 않는 설정을 따로 만들어야 하고, 방법은 [보드 주문, 조립, 첫 전원 인가](../../docs/14_board_order_and_bringup.md) 10장에 적었습니다.

기본 MB1 핀 설정에서는 SPI0과 SPI1의 패드가 GPIO로 되어 있습니다. Antmicro 이미지에서 J11의 SPI가 별도 설정 없이 동작하는지는 확인 필요입니다 [E18].

### 4.3 대기 전류와 열 한계

시동이 꺼지고 PWR_HOLD도 LOW이면 U2는 꺼지지만 배터리에서 약 3mA가 계속 흐릅니다. U2가 원격으로 꺼져 있을 때의 입력 전류 3.0mA가 거의 전부이고, R1(220kΩ)과 12V 제너 D3을 지나는 전류는 입력 14V 이하에서 0.02mA보다 작습니다. U1의 소비 전류는 들어 있지 않으며 확인 필요입니다 [E1][E6]. 하루 약 0.07Ah입니다.

U2는 방열판이 없을 때 케이스와 주위 사이 열저항이 10.8K/W이고, 60W 출력에서 손실이 약 5.2W(효율 92%)입니다. 자연 대류에서 60W는 주위 온도 약 50도까지만 낼 수 있고 그 위로는 1도마다 2.5%씩 줄여야 해서 60도에서는 약 45W입니다 [E6]. 데이터시트 개정판에는 방열판 네 가지의 열저항이 나와 있고, 그중 가장 낮은 것이 높이 0.8인치인 TEN-HS10의 5.7K/W입니다 [E24]. 이 값으로 계산하면 주위 60도, 60W에서 케이스가 약 90도이고 케이스 한도는 105도입니다 [E6][E24]. 구판에 나온 TEN-HS1(10.3K/W)은 같은 조건에서 약 114도가 되어 맞지 않습니다 [E6]. 개정판은 온도에 따른 감쇠를 응용 노트로 넘기고 있어 TEN-HS10을 달았을 때의 감쇠는 확인 필요이고, 이 방열판을 바로 살 수 있는지도 확인 필요입니다 [E24].

## 5. 파일 구성과 다시 만드는 법

| 폴더 | 내용 |
|---|---|
| [scripts/](scripts/) | 기준 파일 design.py와 생성, 검사 스크립트 |
| [kicad/](kicad/) | KiCad 프로젝트. 보드 파일, 회로도, 자체 풋프린트 |
| [fab/](fab/) | 거버와 드릴, BOM과 부품 위치 파일, 검사 보고서, 그림 |

`scripts/`에는 design.py, footprints.py, build_pcb.py(pcb_router.py 사용), build_sch.py, check_netlist.py, check_erc.py, fab.py, impedance_check.py, pour_coverage.py, pair_geometry.py, preview.js가 있습니다. fpinfo.py와 j11_orient.py는 풋프린트 치수와 P1 방향을 확인할 때 쓴 보조 스크립트입니다. `kicad/`의 회로도는 루트와 하위 시트 8개이고 자체 풋프린트는 `VEB.pretty`에 있습니다. `fab/`에는 거버와 드릴(`gerbers/`와 압축 파일), `bom.csv`, `cpl.csv`, `bom_hand_assembly.csv`, 회로도 PDF, 넷리스트, 검사 보고서(`drc_report.txt`, `erc_report.txt`), 고속 쌍 길이(`hs_lengths.txt`), 임피던스 계산 결과(`impedance.txt`, `pour_coverage.txt`, `pair_geometry.txt`), 그림(`svg/`, `preview/`)이 있습니다.

`kicad/`와 `fab/`의 파일은 모두 스크립트가 만듭니다. 손으로 고치지 않고, 바꿀 것이 있으면 `scripts/`의 파일을 고친 뒤 아래 순서로 다시 만듭니다. KiCad 7.0.11(pcbnew 파이썬 모듈과 kicad-cli), numpy, Node.js의 playwright 패키지, ImageMagick이 필요하고, pour_coverage.py와 pair_geometry.py에는 shapely 2.0 이상도 필요합니다.

```bash
cd hardware/vehicle_expansion
python3 scripts/design.py          # 부품 수와 넷 수를 출력(파일은 만들지 않음)
python3 scripts/footprints.py      # kicad/VEB.pretty
python3 scripts/build_pcb.py       # kicad/ 보드와 프로젝트 파일, fab/drc_report.txt, fab/hs_lengths.txt
python3 scripts/build_sch.py       # kicad/ 회로도
python3 scripts/check_netlist.py   # fab/vehicle_expansion_netlist.xml, design.py와 비교
python3 scripts/check_erc.py       # fab/erc_report.txt
python3 scripts/fab.py             # 거버, 드릴, 압축 파일, BOM, CPL, fab/svg/, DRC 재실행
kicad-cli sch export pdf -o fab/vehicle_expansion_schematic.pdf kicad/vehicle_expansion.kicad_sch
node scripts/preview.js            # fab/preview/ PNG 5장
python3 scripts/impedance_check.py > fab/impedance.txt   # 선로 임피던스 계산
python3 scripts/pour_coverage.py > fab/pour_coverage.txt # 접지면이 선 옆에 있는 구간의 비율
python3 scripts/pair_geometry.py > fab/pair_geometry.txt # 쌍의 두 선 간격과 그에 따른 임피던스, 쌍 옆의 다른 구리
```

design.py는 부품, 핀, 넷을 담은 기준 파일이고 나머지 스크립트가 모두 이 파일을 읽습니다. build_pcb.py는 배치, 고속 쌍의 고정 배선, 나머지 넷의 자동 배선, 영역 채우기, DRC를 차례로 하며 1~2분이 걸립니다. 고속 쌍은 0.29mm(PCIe)와 0.26mm(USB) 폭으로 자리를 잡아 배선한 다음 같은 중심선에서 0.28mm와 0.25mm로 좁혀 그립니다. 배선 폭은 `PCIE_RW`와 `USB_RW`에, 다시 그리는 폭은 `HS_FINAL_W`에, 두 선의 중심선 간격은 `HS_PITCH`에 있습니다 [E3]. 새 결과의 DRC 오류와 미연결 수가 저장된 보드보다 많으면 저장하지 않고 끝납니다. 설계를 바꿔서 저장된 보드가 더 이상 기준이 아닐 때는 `--force`를 붙이고, 저장하지 않고 결과만 보려면 `--no-save`를 붙입니다 [E3]. check_netlist.py는 회로도에서 내보낸 넷리스트를 design.py와 넷 단위로 비교하고, check_erc.py는 design.py의 연결을 규칙으로 검사합니다. fab.py가 만드는 `bom.csv`와 `cpl.csv`는 JLCPCB 조립 주문 형식이고 `bom_hand_assembly.csv`는 손으로 납땜할 부품과 고정 부품 목록입니다. preview.js는 `fab/svg/`의 그림을 이 문서에 넣는 PNG로 바꿉니다. impedance_check.py는 선로 단면의 임피던스를 계산하고, pour_coverage.py는 고속 쌍과 RF 선 옆에 접지면이 있는 구간의 비율을 보드 파일에서 잽니다. pair_geometry.py는 쌍의 두 선 사이 간격을 선을 따라 재고, 간격에 따른 임피던스와 길이로 가중한 추정값, 쌍의 선과 비아 옆에 있는 다른 넷의 구리(접지 제외)까지의 거리를 냅니다. 쌍의 선은 바깥 두 층에서, 비아는 네 층 모두에서 봅니다. 간격에 따른 임피던스는 보드에서 잰 가장 좁은 간격부터 계산합니다. 이 스크립트는 2~3분이 걸립니다.

## 6. 검증 상태

설계 파일에 대한 검사 결과는 다음과 같습니다.

- KiCad 7.0.11 DRC([fab/drc_report.txt](fab/drc_report.txt)): 오류 0건, 미연결 패드 0건, 풋프린트 오류 0건입니다. 경고는 292건이고 종류는 lib_footprint_issues 130건, silk_overlap 92건, silk_over_copper 70건입니다. lib_footprint_issues는 검사에 쓴 KiCad 설정에 해당 풋프린트 라이브러리가 등록되어 있지 않다는 경고이고, 나머지 둘은 실크스크린이 서로 겹치거나 솔더 마스크 개구부에 걸려 잘린다는 경고입니다. 글자가 읽히는지는 `fab/svg/silk_top.svg`와 `silk_bottom.svg`에서 확인합니다.
- 넷리스트 비교(check_netlist.py): 회로도에서 내보낸 [fab/vehicle_expansion_netlist.xml](fab/vehicle_expansion_netlist.xml)과 design.py가 넷 91개, 부품 141개 모두에서 일치하고 풋프린트, 값, LCSC 번호, MPN도 같습니다.
- 스크립트 ERC([fab/erc_report.txt](fab/erc_report.txt)): 오류 0건, 경고 1건, 사유를 적어 넘긴 항목 22건입니다. 경고는 LCSC 번호가 없는 부품(U2, JP0, JP1, J5)입니다.
- KiCad 9 검사(저장소 워크플로 [hardware.yml](../../.github/workflows/hardware.yml)의 vehicle-expansion 작업): DRC 오류 0건, 미연결 0건, ERC 오류 0건입니다. 이 작업은 오류 등급 DRC(회로도와 보드의 일치 검사 포함), 모든 등급 DRC, 오류 등급 ERC를 돌립니다. 위반이 있어도 작업은 실패로 끝나지 않으므로 결과는 작업 기록의 요약이나 보고서에서 읽습니다. 보고서는 산출물 `vehicle-expansion-kicad9-check`의 `reports/` 폴더에 있습니다 [E20].

고속 차동 쌍의 길이는 [fab/hs_lengths.txt](fab/hs_lengths.txt)에 있습니다. 이 보드 안의 길이이고, 쌍마다 P와 N의 길이 차는 0.003mm 이하입니다.

| 쌍 | 길이(mm) | 비아 |
|---|---|---|
| PCIE2_TX1 | 12.71 | 1 |
| PCIE2_RX1 | 6.81 | 1 |
| PCIE2_TX0 | 29.10 | 1 |
| PCIE2_RX0 | 31.11 | 1 |
| PCIE2_CLK | 37.00 | 1 |
| USBSS_RX | 35.89 | 1 |
| USBSS_TX | 39.22 | 1 |
| USB_D | 33.87 | 1 |

베이스보드 쪽 배선은 PCIe가 46.6~76.7mm, USB 3이 48.8~49.7mm, USB 2.0이 106.6mm입니다 [E4]. 두 보드를 더한 길이가 NVIDIA 설계 가이드의 허용 길이 안에 드는지는 확인 필요입니다. 가이드의 표에서 이 경로에 적용할 행이 확인되지 않았습니다 [E17].

![윗면 구리층 L1](fab/preview/L1_F.Cu.png)

윗면 구리층입니다. 왼쪽 위에서 구불구불하게 M.2 소켓으로 가는 선이 PCIe 쌍입니다. 나머지 층은 [L2](fab/preview/L2_In1.Cu_GND.png), [L3](fab/preview/L3_In2.Cu_PWR.png), [L4](fab/preview/L4_B.Cu.png) 그림에 있고 L4는 아랫면에서 본 모습입니다.

하지 않은 것은 다음과 같습니다.

- 시뮬레이션을 하지 않았습니다. 고속 신호의 신호 무결성, 전원 회로, 열 모두 해당합니다.
- 차동 쌍과 RF 선의 선폭을 제조사의 임피던스 계산기로 확인하지 않았습니다. 저장소 안의 2차원 전계 계산 결과는 8장에 적었습니다.
- 보드를 주문하거나 조립하지 않았습니다.
- 전압, 리플, 온도, 링크 속도, GNSS 수신 감도 어느 것도 측정하지 않았습니다.

## 7. 주문 전에 확인할 것

주문 절차와 처음 전원을 넣는 순서는 [보드 주문, 조립, 첫 전원 인가](../../docs/14_board_order_and_bringup.md) 문서를 따릅니다. 아래 목록은 그 문서 1장의 목록과 같은 순서이고 위험이 큰 것부터 적었습니다. 1~3번은 틀리면 보드를 쓸 수 없으므로 주문 전에 끝냅니다.

1. U2의 핀 배치. Traco TEN 60WIN 도면(아랫면 기준)이나 실물 모듈을 1:1 출력물에 대어 확인합니다. 핀 1, 2, 3이 한쪽 짧은 변을 따라 5.08, 10.16, 20.32mm 자리에, 핀 4, 5, 6이 반대쪽 짧은 변을 따라 2.54, 12.7, 22.86mm 자리에 있는지(같은 긴 변에서 잰 거리이고 두 줄 사이는 45.72mm), 출력 쪽 구멍 가운데 어느 것이 +Vout이고 어느 것이 Trim인지 봅니다. 풋프린트의 핀 위치는 제조사 도면과 대조되지 않은 값입니다. 다르면 footprints.py에서 4번과 6번 패드를 바꾸거나 x를 뒤집고 다시 만듭니다 [E6].
2. 베이스보드 Q15의 게이트 전압. Q15(SSM3J332R)의 게이트-소스 정격은 ±12V입니다 [E21]. 베이스보드 회로를 해석하면 15V 입력에서는 부하가 약 1A를 넘을 때와 전원을 넣는 순간에 이 전압이 12V를 넘습니다(주문 문서 5.4절, 확인 필요) [E4]. 그래서 15V를 넣기 전에 10V 제너를 캐소드가 Q15의 소스(2번 핀), 애노드가 게이트(1번 핀)에 가도록 답니다. 제너를 달기 전의 값은 입력을 12V보다 낮춰서 재고(이 전압은 입력 전압보다 커질 수 없습니다), 달고 난 뒤에는 15V에서 가장 큰 부하를 걸어 10V 근처에 머무는지 잽니다. U2의 Trim으로는 출력을 13.5V까지만 낮출 수 있어 부하가 크면 여전히 12V를 넘습니다 [E6].
3. 고정. 베이스보드 스페이서의 나사산이 위쪽에서 열려 있는지 보고, H3과 H4를 베이스보드 스페이서가 서 있는 면에서 18.1mm 높이로 받칠 수 있는지 확인합니다. 안 되면 H1과 H2의 고정 방법을 바꿉니다. 고정 부품은 [bom_hand_assembly.csv](fab/bom_hand_assembly.csv)의 HW1~HW4입니다.
4. 모듈 소켓 걸쇠. 실제 베이스보드에서 걸쇠를 닫았을 때와 열었을 때, 그리고 모듈 방열판이 따낸 자리와 그 아래 가장자리에 닿지 않는지 봅니다. 보드 아랫면과의 높이 여유는 공칭 0.75mm입니다. 닿으면 더 깊게 따내야 하고, 그러려면 PCIe CLK 쌍을 다시 배선합니다.
5. F1. Littelfuse 452 데이터시트에서 12A 행의 75V DC 정격, DC 차단 정격, 온도 보정, 패드 도면을 확인하고 LCSC C151123의 재고를 봅니다 [E9]. 배터리 쪽 배선 퓨즈의 정격은 전선 굵기에 맞춰 정합니다.
6. 임피던스 선폭. [JLCPCB 임피던스 계산기](https://jlcpcb.com/pcb-impedance-calculator)에 4층, 1.6mm, 신호층 L1, 아래 기준층 L2, 간격 0.16mm를 넣고 적층 JLC04161H-7628에서 계산기가 주는 선폭을 저장소 계산과 비교합니다. 입력값 전체는 주문 문서 1.1절에 있습니다. 저장소 계산으로는 85Ω이 되는 선폭이 접지면이 없을 때 0.289mm, 0.2mm 옆에 있을 때 0.269mm이고, 90Ω은 0.250mm와 0.232mm, 50Ω 단일 선은 0.350mm와 0.294mm입니다([fab/impedance.txt](fab/impedance.txt)) [E19][E22]. 이 비교로 확인되는 것은 두 선이 0.16mm 간격으로 나란한 구간의 값이고, 간격이 벌어지는 구간은 8장에 적었습니다.
7. 부품 방향. 조립 주문 화면의 배치 미리보기에서 아랫면의 P1, C53, C54와 L1(CPL 회전 270도), 극성 부품의 방향을 확인합니다.
8. J5. Molex 48393-0003은 유통사 목록에 제조사 상태가 신규 설계 비권장으로 올라 있고(Molex 부품 자료 사본에는 Active로 적혀 있어 확인 필요) LCSC에서 팔지 않습니다 [E1][E16]. 핀 길이가 1.1mm여서 1.6mm 기판의 구멍을 다 지나지 못합니다 [E16]. 구멍 안을 납으로 채워 납땜할 수 있는지 확인하고, 어렵다면 1.6mm 기판용 긴 핀 제품으로 바꿔 풋프린트를 새로 만듭니다.
9. 그 밖의 항목. U2는 방열판 없이 주위 약 50도까지만 60W를 냅니다(4.3절). GNSS 안테나를 먼저 정합니다. R80이 47Ω이어서 단락 시 약 68mA가 흐르고 u-blox의 VCC_RF 동작 한도는 50mA입니다 [E14]. LCSC 재고(P1 C7184767, D1 C83325 등)는 주문 직전에 다시 봅니다 [E10]. 조립 주문에 5mm 가장자리 레일이나 패널을 넣고(부품 자리를 기준으로 가장자리에서 0.6mm 안에 SMT 부품이 11개 있습니다), 따낸 자리 안쪽 모서리에 가공 반경만큼 남는 부분이 걸쇠와 닿지 않는지 확인합니다. 베이스보드 SW1의 1-2(AUTO)가 어느 쪽으로 민 상태인지도 확인합니다.

첫 보드에서 잴 항목은 다음과 같습니다.

- 3.3V 강압부: 3A 부하에서 3V3_M2와 C32의 리플, L1과 출력 배선의 온도.
- PCIe: 실제 카드의 링크 속도와 오류 카운터. 오류가 나면 디바이스 트리에서 링크 속도를 낮추는 방법이 있으나 시험하지 않았습니다.
- 전원 방전 시간: SYS_RESET*가 내려간 뒤 3V3, 1V8, 3V3_M2가 떨어지는 시간. NVIDIA 규칙은 3.3V 입출력 1.5ms, 1.8V 입출력 4ms 안에 0.5V 이하입니다 [E17].
- GNSS: U2에 부하를 걸고 M.2 카드를 돌리는 상태의 C/N0.
- CAN: 종단은 3.1절대로 설정하고 두 채널을 서로 이어 주고받기를 시험합니다.

## 8. 알려진 한계

- 강압부 입력 커패시터. C30과 C31(10uF)이 U3에 비아 4개와 L3의 15V 영역을 거쳐 닿고, 핀 바로 옆에는 C32(100nF)만 있습니다 [E1][E3]. 입력 리플과 방사 잡음이 커질 수 있어 첫 보드에서 3A 부하로 C32의 리플을 재야 합니다.
- 전원 영역을 건너는 아랫면 신호. SPI1, UART1, GNSS_PPS, PWR_HOLD, CAN TXD와 RXD 등 L4의 신호가 L3의 15V, VIN_P, 3V3_M2 영역 위를 지납니다 [E3]. 귀환 전류의 길이 끊겨 방사 잡음이 늘 수 있고, 시험하지 않았습니다.
- 40MHz 클럭. Y1에서 U60으로 가는 MCP_OSC가 10.5mm이고 비아 2개를 지나며 일부가 L3 영역의 틈 위에 있습니다 [E3]. Y1이 CMOS 발진기여서 동작에는 지장이 없을 것으로 보지만 방사 잡음의 원인이 될 수 있습니다.
- GNSS 수신기의 위치. U80이 U2와 M.2 카드 사이에 있고 양쪽과의 간격이 1mm가 안 됩니다 [E3]. U2의 열과 카드의 잡음으로 수신 감도가 떨어질 수 있어 능동 안테나를 쓰고 C/N0를 재야 합니다. 자리를 옮기려면 배치를 다시 해야 합니다.
- 시동 시 전압 강하. U2 입력의 커패시터가 버티는 시간은 65W 부하에서 약 74마이크로초로 계산되어 전압 강하를 넘기지 못합니다 [E1]. 입력이 약 8V 아래로 내려가면 Jetson이 예고 없이 꺼지므로 루트 파일 시스템을 읽기 전용으로 두거나 저널링 파일 시스템을 쓰고, 엔진 시동이 끝난 뒤에 부팅하도록 합니다.
- 제조사 계산기로 확인하지 않은 임피던스. 선폭은 PCIe 0.28mm 폭에 0.16mm 간격(목표 85Ω), USB 0.25mm 폭에 0.16mm 간격(목표 90Ω), GNSS RF 0.30mm(목표 50Ω)입니다 [E3]. 2차원 전계 계산([fab/impedance.txt](fab/impedance.txt), [impedance_check.py](scripts/impedance_check.py))에는 JLC04161H-7628 적층과, JLCPCB가 임피던스 계산기의 계산 조건으로 공개한 값(바깥층 구리 1.6mil, 선 윗변이 밑변보다 0.7mil 좁음, 솔더 마스크는 구리 위 0.6mil과 그 밖 1.2mil, 마스크 유전율 3.8)을 넣었습니다 [E19][E22]. 그린 선폭은 선 밑변의 폭으로 보았는데, JLCPCB 안내에는 어느 쪽인지 나와 있지 않아 확인 필요입니다 [E22]. 계산값은 선 옆 0.2mm에 같은 층 접지면이 있을 때 PCIe 83.6Ω, USB 87.4Ω, RF 49.5Ω이고 접지면이 없을 때 86.1Ω, 90.0Ω, 54.1Ω입니다. 차동 쌍의 값은 두 선이 0.16mm 간격으로 나란한 구간의 값입니다. 접지면이나 다른 구리가 0.2mm 옆까지 와 있는 구간은 차동 쌍마다 바깥쪽 가장자리 길이의 31~87%입니다([fab/pour_coverage.txt](fab/pour_coverage.txt)). RF 선은 두 구간을 합쳐 5.4mm입니다. 프리프레그 두께 0.19~0.23mm, 유전율 4.2~4.6, 가장자리마다 0.01mm의 식각 편차를 하나씩 넣으면 이 구간의 값은 PCIe 78.4~91.2Ω, USB 81.7~95.7Ω까지 움직입니다. JLCPCB 계산기가 이 적층에서 90Ω 차동에 선폭 0.1704mm, 간격 0.1016mm를 준다는 사용자 글 [E23]의 값을 같은 계산에 넣으면 89.9Ω이 나옵니다. 모두 계산값이고 측정값이 아니므로 제조사 계산기와 실측으로 확인 필요입니다.
- 쌍의 두 선이 벌어지는 구간. 위의 값은 두 선이 0.16mm 간격일 때만 맞습니다. 길이를 맞추는 굴곡의 꼭대기(간격 0.42~0.51mm), P1에서 비아까지의 아랫면 구간(대체로 0.4~0.55mm), 모서리, 커넥터 핀과 비아로 갈라지는 곳(최대 1.76mm)에서는 간격이 더 넓고, 그런 구간이 쌍마다 패드 밖 선 길이의 19~61%입니다 [E3]. 같은 계산으로 간격 0.2mm일 때 PCIe 87.8~90.6Ω과 USB 92.0~94.9Ω, 0.43mm일 때 99.1~102.9Ω과 104.3~108.3Ω, 2mm일 때 106.1~111.0Ω과 111.7~117.1Ω입니다(앞의 값이 접지면이 옆에 있을 때). 선을 따라 잰 간격으로 이 값을 길이 가중한 추정값은 PCIe 86.2~92.2Ω, USB 89.9~95.2Ω이고, 가장자리마다 0.01mm의 식각 편차를 넣으면 PCIe 81.1~96.9Ω, USB 84.3~100.6Ω입니다([fab/pair_geometry.txt](fab/pair_geometry.txt), [pair_geometry.py](scripts/pair_geometry.py)). 굴곡, 모서리, 비아, 패드는 3차원 구조인데 2차원 단면으로만 본 추정이고, 측정값이 아닙니다. 간격이 0.6mm를 넘는 구간 일부에는 두 선 사이에도 접지면이 들어가 있는데, 계산 단면에는 쌍 바깥쪽의 접지면만 넣었습니다. NVIDIA 설계 가이드의 목표는 PCIe 85Ω ±15%, USB 2.0 90Ω ±15%이고, USB 3.2는 85Ω ±15%로 읽히지만 표의 칸 배치는 확인 필요입니다 [E17]. 85Ω ±15%의 위쪽 끝은 97.75Ω이므로 PCIe는 식각이 많이 된 쪽에서 여유가 1Ω 안팎이고, USB 3 쌍은 목표가 85Ω이라면 그 끝을 넘을 수 있습니다.
- PCIe 송신과 수신이 같은 층. TX와 RX 쌍이 모두 L1에 있고, 선끼리 가장 가까운 곳의 간격은 TX1과 RX0 사이 0.299mm, TX0과 RX0 사이 0.301mm입니다 [E3]. TX1_P의 비아 패드는 RX0_N 선에서 0.189mm, TX0_N의 비아 패드는 RX0_P 선에서 0.191mm 떨어져 있습니다([fab/pair_geometry.txt](fab/pair_geometry.txt)). NVIDIA 설계 가이드는 TX와 RX를 다른 층에 두도록 권합니다 [E17]. 누화로 높은 링크 속도에서 오류가 날 수 있습니다.
- 고속 쌍 옆의 다른 신호. USBSS_RX_P의 길이 맞춤 굴곡 세 곳은 꼭대기가 SPI1_MOSI 선에서 0.149mm이고(굴곡이 없는 곳에서는 0.445mm), 이 선이 0.2mm 안에 있는 길이는 1.3mm입니다 [E3]. 3V3 선과 다른 넷의 비아 7개까지 합치면 USBSS_RX 쌍에서 다른 넷의 구리가 0.2mm 안에 있는 길이는 4.5mm입니다. USBSS_TX_N 선과 USB_D_N의 비아 패드 사이는 0.120mm이고, USB_D 쌍의 선은 아랫면의 IGN_SENSE_N 선에서 0.165mm 떨어져 있습니다([fab/pair_geometry.txt](fab/pair_geometry.txt)). 쌍의 두 선 간격인 0.16mm와 비슷하거나 더 가까운 거리여서 누화가 생길 수 있고, 해석하거나 재지 않았습니다.
- 고속 쌍의 모양. 쌍에는 45도 두 번이 아니라 90도로 한 번에 꺾이는 모서리가 넷마다 1~4곳 있습니다. 꺾이면서 생긴 길이 차이는 한쪽 선에만 넣은 굴곡으로 맞췄고, 굴곡은 선이 바깥으로 0.26~0.35mm 나갔다 들어오는 모양이어서 그 자리의 간격이 그린 간격의 두 배를 넘습니다. 선마다 P1에서 비아까지 1.1~3.5mm는 L4에 있고 그 아래 L3은 접지 영역입니다 [E3].
- 베이스보드를 다른 전원으로 켤 때. 베이스보드는 J12 말고도 USB-C 전원 포트(J4)와 PoE(J6)로 켤 수 있습니다 [E4]. 15V 케이블이 J12에 꽂혀 있고 U2가 꺼진 채로 그렇게 켜면, J12 쪽은 0V 근처인데 베이스보드 안쪽 전원은 살아 있어서 입력 회로의 트랜지스터 쌍 Q13(BCM857BS) 한쪽의 이미터와 베이스 사이에 입력 전압에 가까운 역전압이 걸립니다 [E4]. 이 접합의 정격은 5V입니다 [E25]. 접합이 통하면 전류가 이 보드의 15V 선으로 들어오고, 베이스보드의 3.3V로 켜지는 U3이 그 전류를 끌어 씁니다 [E1]. 회로도에서 읽은 내용이고 재 보지 않았습니다(확인 필요). 베이스보드를 USB-C나 PoE로 켤 때는 15V 케이블을 먼저 뽑고, 케이블을 꽂고 쓰는 동안에는 USB-C 충전기나 전원을 내보내는 USB-C 장치(충전 기능이 있는 모니터나 도킹 스테이션 등), PoE를 연결하지 않습니다. 연결해 두면 U2가 꺼진 뒤에도 베이스보드가 켜져 있어 같은 상태가 됩니다.
- Q1의 내압. Q1은 60V 부품입니다. D1을 SMBJ33CA로 둔 것은 음의 과도 전압에서 Q1에 걸리는 전압을 60V 안으로 묶기 위한 것이고 [E8], 여유가 작습니다.
- 기구. 보드가 베이스보드 바깥으로 약 100mm 뻗습니다 [E3][E4]. H3과 H4를 받치지 않은 채 차에서 쓰면 0.8mm 피치인 P1에 힘이 걸립니다 [E5].

## 9. 라이선스와 출처

P1(Samtec ERM8)과 J3(M.2 소켓)의 패드 배치는 Antmicro Jetson Orin Baseboard의 풋프린트 `Conn_Socket_Samtec_ERF8_2x40`과 `Bus_M.2_Socket_Key_M_TE_1-2199230-6`에서 가져와 고친 것입니다. 원본은 Antmicro의 저작물이고 Apache-2.0 라이선스로 공개되어 있습니다 [E4]. 가져온 내용은 [footprints.py](scripts/footprints.py)가 만드는 `kicad/VEB.pretty`에 들어 있습니다. 이 폴더의 나머지 파일에 적용할 라이선스는 저장소에 라이선스 파일이 없어 확인 필요입니다.

- E1: [scripts/design.py](scripts/design.py) (부품, 핀, 넷, LCSC 번호, MPN, 부품별 설계 메모)
- E2: [fab](fab/) 폴더의 bom.csv, bom_hand_assembly.csv, cpl.csv, drc_report.txt, erc_report.txt, hs_lengths.txt, impedance.txt, pour_coverage.txt, pair_geometry.txt
- E3: [scripts/build_pcb.py](scripts/build_pcb.py)와 [kicad/vehicle_expansion.kicad_pcb](kicad/vehicle_expansion.kicad_pcb) (외곽, 층, 선폭, 두께, 실크스크린)
- E4: [Antmicro Jetson Orin Baseboard, GitHub](https://github.com/antmicro/jetson-orin-baseboard/tree/34f0e7f5fbca441191e20ed55d93cf8614e12bed) (rev 1.3.4의 KiCad 파일과 문서: J11 핀 이름과 직렬 부품, J12 극성, 3V3과 5V 레일, R134와 R141, Q13과 Q15, 전원을 넣는 세 가지 방법, SW1, 고속 배선 길이, 풋프린트)
- E5: [Samtec ERM8 카탈로그](https://suddendocs.samtec.com/catalog_english/erm8.pdf), [Samtec ERF8 카탈로그](https://suddendocs.samtec.com/catalog_english/erf8.pdf)
- E6: [Traco TEN 60WIN 데이터시트 구판(Rev. August 5. 2013), Farnell 사본](https://www.farnell.com/datasheets/1858123.pdf) (입력 범위, Remote, 저전압 차단 표준값, 꺼진 상태의 입력 전류, 서지, 출력 조정 범위, 효율, 열저항, 케이스 최고 온도, 감쇠, TEN-HS1)
- E7: [XP Power JTL60 데이터시트](https://www.xppower.com/storage/portals/0/pdfs/SF_JTL60.pdf)
- E8: [LM74700-Q1 데이터시트, TI](https://www.ti.com/lit/ds/symlink/lm74700-q1.pdf)
- E9: [Littelfuse 452/454 시리즈 데이터시트, Mouser 사본](https://www.mouser.com/datasheet/2/240/Littelfuse_Fuse_452_454_Datasheet_pdf-693330.pdf)
- E10: [SMCJ33A, LCSC C332239](https://www.lcsc.com/product-detail/C332239.html), [SMBJ33CA, LCSC C83325](https://www.lcsc.com/product-detail/C83325.html)
- E11: [LMR33630 데이터시트, TI](https://www.ti.com/lit/ds/symlink/lmr33630.pdf)
- E12: [SN74AXC4T774 데이터시트, TI](https://www.ti.com/lit/gpn/SN74AXC4T774)
- E13: [AP22615 데이터시트, Diodes](https://diodes.com/datasheet/download/AP22815_615.pdf)
- E14: [MAX-M10S 데이터시트 UBX-20035208, u-blox](https://content.u-blox.com/sites/default/files/MAX-M10S_DataSheet_UBX-20035208.pdf), [MAX-M10S 통합 설명서 UBX-20053088](https://cdn.sparkfun.com/assets/5/c/a/0/b/MAX-M10S_IntegrationManual_UBX-20053088.pdf)
- E15: [Wurth 9774025243R 데이터시트](https://www.we-online.com/components/products/datasheet/9774025243R.pdf), [TE 1-2199230-6](https://www.te.com/en/product-1-2199230-6.html)
- E16: [Molex 48393-0003 부품 자료, Farnell 사본](https://www.farnell.com/datasheets/2696893.pdf), [Molex USB 3.0 안내서](https://www.farnell.com/datasheets/1803272.pdf), [48393-0003, Octopart 목록](https://octopart.com/part/molex/48393-0003) (제조사 상태 표시)
- E17: [Jetson Orin NX 데이터시트 DS-10712-001 v0.4](https://connecttech.com/pdf/jetson_orin_nx_datasheet.pdf), [Jetson Orin NX와 Orin Nano 설계 가이드 DG-10931-001 v1.1](https://www.mouser.lt/pdfDocs/Jetson_Orin_NX_Series_and_Orin_Nano_Series_Design_Guide_DG-10931-001_v11.pdf)
- E18: [NVIDIA Jetson.GPIO](https://github.com/NVIDIA/jetson-gpio) (Orin NX 핀 정의), [Jetson Linux r36.4 Orin NX와 Nano 이식 안내](https://docs.nvidia.com/jetson/archives/r36.4/DeveloperGuide/HR/JetsonModuleAdaptationAndBringUp/JetsonOrinNxNanoSeries.html), [MB1 핀 설정 파일 사본](https://github.com/otischung/jetson_linux_36.4/tree/main/dtsi)
- E19: [JLCPCB 임피던스와 스택업](https://jlcpcb.com/impedance), [JLCPCB 임피던스 계산기](https://jlcpcb.com/pcb-impedance-calculator)
- E20: 저장소 워크플로 [.github/workflows/hardware.yml](../../.github/workflows/hardware.yml)
- E21: [SSM3J332R, Toshiba](https://toshiba.semicon-storage.com/tw/semiconductor/product/mosfets/detail.SSM3J332R.html), [SSM3J332R 데이터시트, Farnell 사본](https://www.farnell.com/datasheets/3622419.pdf) (게이트-소스 정격, 핀 배치)
- E22: [JLCPCB 임피던스 계산기 사용 안내](https://jlcpcb.com/help/article/user-guide-to-the-jlcpcb-impedance-calculator) (계산에 쓰는 구리와 솔더 마스크 두께, 선 윗변 폭, 계산기의 입력 항목)
- E23: [EEVblog 포럼, Controlled impedance, JLCPCB vs KiCad calcs](https://www.eevblog.com/forum/beginners/controlled-impdance-jlcpcb-vs-kicad-calcs/) (JLCPCB 계산기가 JLC04161H-7628에서 준 90Ω 차동 선폭과 간격)
- E24: [Traco TEN 60WIN 데이터시트 개정판(Rev. August 23, 2022), ChipDip에 올라 있는 사본](https://static.chipdip.ru/lib/376/DOC029376688.pdf) (저전압 차단 범위, 방열판 종류와 열저항, 케이스 최고 온도, 감쇠를 응용 노트로 넘긴 내용)
- E25: [Diodes BCM857BS 데이터시트 DS37299 Rev. 2-2, LCSC C105896 페이지에 올라 있는 사본](https://www.lcsc.com/product-detail/C105896.html) (이미터-베이스 정격)
