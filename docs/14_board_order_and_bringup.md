# 보드 주문, 조립, 첫 전원 인가

이 문서는 차량 AI 컴퓨터를 이루는 보드를 제작 업체에 주문하고, 받은 보드를 조립해 처음 전원을 넣기까지의 절차를 적은 안내서입니다.

설계의 배경과 구성도는 [13 문서](13_vehicle_computer_design.md)에, 시동과 함께 프로그램을 띄우고 끄는 방법은 [차량 전원과 자동 시작 문서](vehicle_power_and_autostart.md)에 있습니다. 출처는 `[번호]`로 적고 목록은 문서 끝에 있습니다. 근거를 찾지 못했거나 실물로 확인하지 않은 내용은 "확인 필요"로 적었습니다.

## 1. 주문 전에 알아 둘 것

세 보드 모두 만들어 본 적이 없고, 전기 측정이나 시뮬레이션 결과도 없습니다. 차량 확장 보드는 KiCad 7.0.11의 DRC에서 오류 0건, 미연결 0건, 경고 292건(검사에 쓴 KiCad 설정에 풋프린트 라이브러리가 등록되어 있지 않다는 경고, 실크스크린끼리의 겹침, 실크스크린이 솔더 마스크 개구부에 걸린다는 경고)이고, design.py의 연결을 규칙으로 검사하는 `check_erc.py`는 오류 0건, 경고 1건(LCSC 번호가 없는 U2, JP0, JP1, J5)입니다 [5]. 저장소 워크플로가 KiCad 9로 다시 돌린 검사에서도 DRC 오류 0건, 미연결 0건, ERC 오류 0건입니다 [3]. 이 결과는 배선이 회로도와 같고 간격 규칙을 지킨다는 뜻일 뿐, 보드가 동작한다는 뜻은 아닙니다.

그래서 확장 보드는 먼저 시제품 5장만 주문합니다. PCIe와 USB 3 같은 고속 배선이 있으므로, 가능하면 고속 PCB를 설계해 본 사람에게 회로도 PDF와 `fab/svg/`의 층별 그림을 한 번 보여 주고 주문하기를 권합니다.

아래는 주문 전에 직접 확인할 항목이고, 위험이 큰 순서입니다. 1번부터 3번까지는 틀리면 보드를 쓸 수 없게 됩니다.

1. DC-DC 모듈 U2(Traco TEN 60-2413WIN)의 핀 위치. Traco 데이터시트의 바닥면 그림(Bottom View) [13]이나 실제 모듈을, `fab/svg/assembly_top.svg`를 1:1로 인쇄한 종이에 대 봅니다. 1, 2, 3번 핀(+Vin, -Vin, Remote)이 한쪽 짧은 변을 따라 5.08, 10.16, 20.32mm 자리에, 4, 5, 6번 핀이 반대쪽 짧은 변을 따라 2.54, 12.7, 22.86mm 자리에 있어야 하고(같은 긴 변에서 잰 거리이고 두 줄 사이는 45.72mm), 출력 쪽 구멍은 +Vin 맞은편이 +Vout(4번), 가운데가 -Vout(5번), Remote 맞은편이 Trim(6번)이어야 합니다 [4]. 이 풋프린트의 핀 위치가 도면 그림과 같은지는 확인 필요입니다. 다르면 `scripts/footprints.py`에서 4번과 6번 패드를 바꾸거나 좌우를 뒤집고 보드를 다시 만든 뒤 주문합니다.
2. 베이스보드 입력 FET Q15의 게이트 전압. 확장 보드는 베이스보드에 15V를 넣는데, Q15(Toshiba SSM3J332R)의 게이트-소스 정격은 ±12V입니다 [14]. 5.4절의 방법으로 15V에서 게이트-소스 전압을 재서 12V를 넘는지 봅니다. 넘으면 Q15의 소스와 게이트 사이에 10V 제너 다이오드를 덧붙입니다(베이스보드에 자리가 없어 부품 다리에 직접 납땜해야 하고, 시험되지 않은 방법입니다).
3. 고정 방법. 베이스보드 아랫면 스페이서(Würth 9774065151R, M2.5, 높이 6.5mm [16])의 나사산이 위쪽에서도 열려 있는지 실물로 봅니다. 열려 있어야 10mm 스탠드오프를 위에서 돌려 끼울 수 있습니다. 그리고 확장 보드의 먼 쪽 구멍 H3, H4는 베이스보드 끝에서 약 98mm 바깥에 있으므로, 그 아래를 받칠 지지대(베이스보드 스페이서가 놓인 면에서 18.1mm 높이)를 케이스나 받침판에 마련할 수 있는지 정합니다 [5]. 나사산이 막혀 있으면 H1, H2를 다른 방법으로 고정해야 합니다.
4. 모듈 소켓 걸쇠와 보드 모서리. 확장 보드는 Jetson 모듈 소켓의 걸쇠를 피하려고 J11 쪽 모서리를 1.5 x 23.75mm 따냈습니다 [6]. 걸쇠를 닫았을 때와 열었을 때, 그리고 모듈의 방열판과 팬이 이 가장자리에 닿지 않는지 실제 베이스보드에서 봅니다. 걸쇠 윗면과 확장 보드 아랫면 사이는 계산으로 0.75mm입니다(실측 아님). 닿으면 모서리를 더 따내야 하고, 그러려면 바로 옆의 PCIe 클럭 배선을 옮겨 다시 만들어야 합니다.
5. 퓨즈 F1(Littelfuse 0452012.MRL, 12A). Littelfuse 452 시리즈 데이터시트 [15]에서 12A 품목의 정격 전압(75V DC), 직류 차단 용량, 온도에 따른 정격 감소, 권장 패드 그림을 확인하고, LCSC C151123의 재고를 봅니다. 이 퓨즈만으로는 배터리 단락 전류를 끊는다고 볼 수 없으므로 7장의 하네스 퓨즈가 반드시 필요합니다. 같은 자리에 10A 품목 0452010.MRL도 맞습니다 [4].
6. 임피던스 선폭. PCIe는 선폭 0.28mm에 간격 0.16mm(목표 85Ω), USB는 0.25mm에 0.16mm(목표 90Ω), GNSS 안테나 선은 0.30mm(목표 50Ω)로 그렸습니다 [6]. JLCPCB가 공개한 계산 조건 [30]을 넣은 저장소의 2차원 전계 계산으로는, 선 옆 0.2mm에 같은 층 접지면이 있을 때 PCIe 83.6Ω, USB 87.4Ω, GNSS 49.5Ω이고 접지면이 없을 때 86.1Ω, 90.0Ω, 54.1Ω입니다([impedance.txt](../hardware/vehicle_expansion/fab/impedance.txt)). 접지면은 선 길이의 일부에서만 0.2mm 옆까지 와 있으므로([pour_coverage.txt](../hardware/vehicle_expansion/fab/pour_coverage.txt)) 실제 값은 두 값 사이입니다. 계산값이고 제조사 값이 아니므로 JLCPCB 임피던스 계산기 [8]로 확인합니다. 계산기에 적층 JLC04161H-7628, 신호층 L1, 아래 기준층 L2, 도체 간격 0.16mm를 넣고, 종류를 Differential Pair (Non coplanar)로 했을 때와 Coplanar Differential Pair에 접지 간격 0.2mm를 넣었을 때 나오는 선폭을 봅니다 [30]. 저장소 계산으로는 85Ω에서 0.289mm와 0.269mm, 90Ω에서 0.250mm와 0.232mm입니다. 계산기가 주는 선폭이 이 값과 0.03mm(임피던스로 약 4Ω) 넘게 다르면 `scripts/build_pcb.py`의 `HS_FINAL_W`(차동 쌍)와 `RFW`(안테나 선)를 고치고 `scripts/impedance_check.py`의 `LINES`도 같은 값으로 바꿔 다시 만듭니다.
7. 부품 방향. JLCPCB 주문 화면의 부품 배치 미리보기에서 4.2절의 부품을 하나씩 봅니다. 틀린 방향은 화면에서 돌려 고치거나 `fab/cpl.csv`의 Rotation 값을 고칩니다.
8. USB 커넥터 J5(Molex 48393-0003). Molex 자료에 적힌 핀 꼬리 길이는 1.10mm이고 권장 기판 두께는 1.20mm인데 [19], 이 보드는 1.6mm입니다. 핀이 구멍 밖으로 나오지 않으므로 구멍 안을 땜납으로 채워야 합니다. 이것이 부담스러우면 주문 전에 1.6mm 기판용 커넥터로 바꾸고 풋프린트를 다시 그립니다(대체 품번은 확인 필요).
9. 그 밖의 항목. U2는 방열판 없이 주변 온도 약 50도까지만 60W를 낼 수 있고 그 위로는 1도에 2.5%씩 줄여야 합니다 [13]. GNSS 안테나는 7장의 조건에 맞는 것을 먼저 고릅니다. LCSC 재고는 주문 직전에 다시 보고, P1 커넥터(C7184767)는 특히 확인합니다 [20]. 따낸 모서리 안쪽의 라우터 반경은 확인 필요입니다. 베이스보드 SW1의 1-2(AUTO)가 어느 쪽으로 민 상태인지도 실물에서 확인합니다(5.3절).

## 2. 주문할 보드

| 보드 | 파일 위치 | 층수와 크기 |
|---|---|---|
| 베이스보드 (Antmicro Jetson Orin Baseboard rev 1.3.4) | Actions 아티팩트 `jetson-baseboard-fab` | 8층, 120 x 60mm, 두께 1.62mm |
| GMSL 역직렬화 보드 (Antmicro GMSL Deserializer rev 1.0.4), 선택 | Actions 아티팩트 `gmsl-deserializer-fab` | 4층, 75 x 60mm, 두께 1.6mm |
| 차량 확장 보드 (이 저장소의 설계) | [hardware/vehicle_expansion/fab/](../hardware/vehicle_expansion/fab/) | 4층, 122 x 60mm, 두께 1.6mm |

층수, 크기, 두께는 각 보드의 KiCad 파일에 있는 값입니다 [1][2][6]. 위의 두 보드는 Antmicro가 Apache-2.0 라이선스로 공개한 설계이고 [1][2], 이 저장소는 정해 둔 커밋의 설계를 그대로 받아 제작 파일만 만듭니다 [3]. 역직렬화 보드는 카메라 4대에 1장이 필요하고 최대 2장까지 씁니다.

Antmicro 문서에는 CircuitHub에서 만들어 파는 베이스보드가 있다고 적혀 있습니다 [1]. 조립된 보드를 살 수 있으면 직접 주문하는 것보다 쉽습니다. 다만 지금 파는 리비전이 1.3.4인지, 재고가 있는지, 역직렬화 보드도 파는지는 [Antmicro의 CircuitHub 매장](https://antmicro-hardware.circuithub.com)에서 확인 필요입니다. 산 보드에도 5.3절의 조립 변경은 해야 합니다.

## 3. 제작 파일 받는 법

### 3.1 Antmicro 보드 두 장

제작 파일은 저장소의 [hardware 워크플로](../.github/workflows/hardware.yml)가 KiCad 9로 만들어 아티팩트로 올립니다 [3].

1. GitHub에 로그인하고 이 저장소 페이지에서 위쪽의 Actions 탭을 누릅니다.
2. 왼쪽 목록에서 hardware를 고릅니다.
3. 실행 목록 맨 위(가장 최근)의 실행을 누릅니다.
4. 페이지 아래 Artifacts 칸에서 `jetson-baseboard-fab`과 `gmsl-deserializer-fab`을 누르면 zip 파일로 내려받습니다.

아티팩트는 기본 90일이 지나면 지워집니다 [12]. 목록에 없으면 hardware 워크플로 화면 오른쪽의 Run workflow 버튼으로 다시 돌리고, 끝난 뒤 같은 방법으로 받습니다.

| 파일 | 내용 |
|---|---|
| `jetson-baseboard-gerbers.zip`, `gmsl-deserializer-gerbers.zip` | 거버와 드릴 파일 묶음. 제작 업체에 올리는 파일 |
| `gerbers/` | 위 묶음을 풀어 둔 것과 드릴 지도 |
| `assembly/positions.csv` | 부품 위치(양면, mm). DNP 부품 제외 |
| `assembly/bom.csv` | 부품 목록(Reference, Value, Footprint, 수량, MPN, Manufacturer). DNP 부품 제외 |
| `assembly/bom_all_with_dnp_flag.csv` | 모든 부품과 DNP 표시 |
| `assembly/schematic.pdf` | 회로도 |
| `reports/drc.rpt`, `reports/erc.rpt` | KiCad 9의 DRC, ERC 결과 |
| `SOURCE.txt`, `LICENSE-antmicro` | 원본 저장소 주소와 커밋, 라이선스 |

DNP는 설계자가 일부러 달지 않기로 한 부품입니다. 각 보드의 DRC와 ERC 결과는 아티팩트의 `reports/` 폴더에서 봅니다.

### 3.2 차량 확장 보드

파일은 [hardware/vehicle_expansion/fab/](../hardware/vehicle_expansion/fab/)에 있고 `scripts/fab.py`가 기판 파일에서 만듭니다 [5].

| 파일 | 내용 |
|---|---|
| `vehicle_expansion_gerbers.zip` | 구리 4층, 솔더마스크, 페이스트, 실크(각 양면), 외곽선, 도금 구멍과 비도금 구멍 드릴 파일 등 16개 |
| `bom.csv` | 업체가 기계로 올릴 부품 48줄. 열은 Comment, Designator, Footprint, LCSC Part # |
| `cpl.csv` | 부품 위치 112개. 열은 Designator, Mid X, Mid Y, Layer, Rotation |
| `bom_hand_assembly.csv` | 직접 납땜할 부품 6줄(스페이서 H5와 H6은 하나만 실장)과 고정용 부품 HW1~HW4 |

`bom.csv`에는 DNP 부품(C42, C52), 시험점, 고정 구멍, 기준 마크, 납땜 점퍼(JP0, JP1), 구멍에 꽂는 부품, 스페이서 H5와 H6이 들어 있지 않습니다. `cpl.csv`의 좌표는 보드 왼쪽 아래 모서리가 원점이고 y는 위쪽이 양수이며, 아랫면 부품은 P1, C53, C54 세 개입니다 [5]. 같은 폴더의 `vehicle_expansion_schematic.pdf`(회로도), `svg/`(층별 그림과 조립도), `drc_report.txt`, `erc_report.txt`, `hs_lengths.txt`(고속 배선 길이)는 확인용입니다.

## 4. 차량 확장 보드 주문 (JLCPCB)

### 4.1 PCB 옵션

`vehicle_expansion_gerbers.zip`을 올리고 아래처럼 고릅니다. 주문 화면에 나오는 옵션 이름은 아래 표의 이름과 다를 수 있습니다(확인 필요).

| 항목 | 선택 | 이유 |
|---|---|---|
| 층수, 두께 | 4층, 1.6mm | 기판 파일의 값 [6] |
| 임피던스 제어 | 예, 적층 JLC04161H-7628 | 선폭을 이 적층에 맞춰 그림. 프리프레그 0.2104mm, 코어 1.065mm [8] |
| 기판 재질 | FR-4, TG155 등급 | JLCPCB 계산기가 Nan Ya NP-155F 재질을 기준으로 계산 [30] |
| 구리 두께 | 바깥층 1oz, 안층 0.5oz | 이 적층의 값(0.035mm, 0.0152mm) [8] |
| 표면 처리 | ENIG | 아래 설명 |
| 비아 처리 | 덮음(Tented) | 거버에 비아의 마스크 개구가 없음 [5] |
| 수량 | 5 | 시제품 |
| 엣지 레일 | 5mm, 스탬프 홀로 연결 | 아래 설명 |

ENIG를 고르는 까닭은 패드 간격이 좁은 부품이 많기 때문입니다. M.2 소켓 J3과 IMU, USB 보호 소자는 0.5mm 피치이고 J11에 꽂히는 Samtec 커넥터 P1은 0.8mm 피치 80핀입니다 [4]. 땜납을 입히는 HASL은 패드 높이가 고르지 않아 이런 부품에서 납땜 불량이 나기 쉽고, ENIG는 패드가 평평합니다.

엣지 레일은 조립 기계가 보드를 잡는 덧살입니다. JLCPCB는 Standard PCBA에 엣지 레일과 기준 마크가 필요하다고 적고 있고 레일 폭은 5mm 이상입니다 [7][10]. 이 보드는 부품 자리(코트야드)를 기준으로 SMT 부품 11개가 가장자리에서 0.6mm 안에 있고, 패드 구리는 가장자리에서 0.32mm까지 다가가 있습니다 [6]. JLCPCB의 V컷 가장자리는 구리와 0.4mm 이상 떨어져야 하므로 [9] 레일을 V컷이 아니라 스탬프 홀(작은 구멍을 줄지어 뚫은 연결부)로 붙여 달라고 요청합니다. 레일을 업체가 붙여 주는 옵션의 이름과 스탬프 홀을 고를 수 있는지는 확인 필요입니다. 기준 마크는 보드에 5개(윗면 3, 아랫면 2) 있습니다 [4].

선폭과 비아는 일반 사양 안에 있습니다. 가장 가는 선은 0.15mm, 간격 규칙은 0.10mm, 비아는 모두 패드 0.5mm에 구멍 0.3mm인 관통 비아이고 [6], JLCPCB 다층 기판의 최소값은 선폭과 간격 0.09mm, 비아 구멍 0.15mm입니다 [9].

### 4.2 조립 옵션

- 조립 종류는 Standard PCBA를 고릅니다. P1, C53, C54가 아랫면에 있어 양면 조립이 필요한데 Economic PCBA는 한 면만 됩니다 [7].
- 조립 면은 양면, 조립 수량은 5장으로 합니다. 부품 재고가 모자라면 수량을 줄입니다.
- 부품 목록에 `bom.csv`, 위치 파일에 `cpl.csv`를 올립니다. 열 이름은 JLCPCB가 받는 형식과 같습니다 [11].
- 부품 확인 화면에서 줄마다 LCSC 번호가 맞게 잡혔는지, 재고가 있는지 봅니다. 재고가 없는 부품은 미리 사서 맡기는 방법이 있습니다(절차 확인 필요).
- 배치 미리보기에서 방향과 극성을 봅니다. 볼 것은 다음과 같습니다. 아랫면의 P1(1번 핀 점이 실크의 점과 같은 쪽인지), 아랫면 C53과 C54, 인덕터 L1, 전해 커패시터 C4와 C5의 극성, 다이오드 D1~D4와 LED D5, D6, D30의 방향, U1, U3, U4, U40, U50, U60, U61, U81, U90~U92와 발진기 Y1의 1번 핀, IMU U70과 GNSS 모듈 U80, M.2 소켓 J3. `cpl.csv`의 회전값은 KiCad 기준이라 JLCPCB 부품 자료와 90도나 180도 어긋날 수 있습니다.

업체가 올리지 않는 부품은 받아서 직접 납땜합니다 [5].

| 부품 | 품번 | 구하는 곳 |
|---|---|---|
| U2 DC-DC 모듈 | Traco TEN 60-2413WIN | 부품 유통사(Octopart 목록 [21]). LCSC에 없음 |
| J1 차량 커넥터 | Molex 43045-1000 | LCSC C122421 또는 유통사 |
| J2 15V 출력 | Molex 105309-1202 | LCSC C586233 또는 유통사 |
| J5 USB 3 Type-A | Molex 48393-0003 | 유통사(Octopart 목록 [19]). LCSC 번호 없음, 신규 설계 비권장 품목 |
| H6 M.2 스페이서 | Würth 9774025243R | 유통사. LCSC에 없음 |

H6은 2280 길이 카드용입니다. 2242 카드를 쓸 때는 H6 대신 H5 자리에 같은 부품을 달고, 둘을 함께 달지 않습니다 [4]. U2의 대체품은 XP Power JTL6024S15이고 핀 배치가 같은지는 도면으로 확인 필요입니다 [4].

### 4.3 주문 메모

주문 화면의 메모 칸에 아래 글을 붙여 넣습니다.

```text
4-layer, 1.6 mm, ENIG, FR-4 TG155, impedance controlled, stackup JLC04161H-7628 (outer 1 oz, inner 0.5 oz).
Controlled traces on the outer layers: 85 ohm differential = 0.28 mm width / 0.16 mm gap (PCIe),
90 ohm differential = 0.25 mm width / 0.16 mm gap (USB), 50 ohm single-ended = 0.30 mm (GNSS antenna).
A ground pour on the same layer runs 0.2 mm beside these traces along part of their length.
If your calculation differs by more than 10 %, please contact me before changing any trace width.
Assembly: Standard PCBA, both sides. Bottom side parts: P1 (Samtec ERM8-040-05.0-L-DV-K-TR), C53, C54.
Components are within 0.6 mm of the board edge and pad copper is 0.32 mm from the edge.
Please add 5 mm edge rails joined by stamp holes (mouse bites), NOT V-cut, and keep the tabs away from components.
The outline has a 1.5 x 23.75 mm notch at one corner; a router radius in its inside corner is acceptable.
U2, J1, J2, J5, H5, H6, JP0, JP1, C42 and C52 are left out of the BOM on purpose. Please do not populate them.
Please send me the placement drawing for confirmation before production.
```

## 5. 베이스보드 주문

### 5.1 기판 사양

아래는 Antmicro 기판 파일(`jetson-orin-baseboard.kicad_pcb`), 프로젝트 파일, 설계 규칙 파일에 있는 값입니다 [1].

| 항목 | 값 |
|---|---|
| 구리 층 | 8층, 층마다 0.035mm |
| 두께와 적층 | 1.62mm. 프리프레그 0.12, 코어 0.2, 프리프레그 0.24, 코어 0.2, 프리프레그 0.24, 코어 0.2, 프리프레그 0.12mm |
| 표면 처리, 색 | ENIG, 검은 솔더마스크, 흰 실크 |
| 가장 가는 선과 간격 | 선폭 0.125mm, 선 사이 간격 0.125mm |
| 비아 | 1345개 모두 윗면에서 아랫면까지 뚫는 관통 비아. 패드 0.45mm, 구멍 0.1mm |
| 임피던스 | 차동 85Ω(CSI, PCIe, USB)과 100Ω(HDMI, 이더넷) |
| 가장 좁은 부품 피치 | 0.4mm (TUSB1046, TPS65988, HD3SS3220, 미니 HDMI 커넥터, 0201 저항 어레이) |
| 부품 수 | 풋프린트 681개. 윗면 285, 아랫면 373, 구멍에 꽂는 부품 15. DNP 77 |

블라인드 비아, 매립 비아, 마이크로 비아는 없고 설계 규칙에서도 허용하지 않습니다. 풋프린트 이름으로 보면 BGA 부품도 없습니다. 임피던스 선폭은 설계 규칙 파일에 적혀 있습니다. 85Ω은 바깥층 0.155mm에 간격 0.144mm, 안층 0.16mm에 0.138mm이고, 100Ω은 0.125mm 선폭에 간격 0.125~0.225mm입니다. 기판 파일에는 임피던스 제어 표시가 꺼져 있고 저장소에 제작 도면 파일이 없으므로, 주문할 때 위 적층과 선폭을 알려 주고 업체가 임피던스를 맞추게 해야 합니다. Antmicro 문서는 Open Hardware Portal에 적층 정의가 있다고 적고 있으므로 [1] 그 값과 같은지도 확인 필요입니다.

걸리는 곳은 비아 구멍입니다. 파일에 적힌 0.1mm는 1.62mm 두께 기판에서 일반 드릴로 뚫기 어려운 크기입니다. JLCPCB는 다층 기판의 최소 비아 구멍을 0.15mm로 적고 있고, 0.1mm 구멍은 두께 1mm 이하에서만 된다고 적고 있습니다 [9]. 업체에 0.45mm 패드를 그대로 두고 구멍을 0.15~0.2mm로 뚫어도 되는지 물어야 하고, Antmicro가 실제로 어떤 구멍 크기로 만들었는지는 확인 필요입니다. JLCPCB의 표준 8층 적층에서 위 선폭이 같은 임피던스를 내는지도 확인 필요입니다.

정리하면 8층, 선폭과 간격 0.125mm, 임피던스 제어, ENIG, 0.4mm 피치 양면 조립을 할 수 있는 업체가 필요합니다. JLCPCB라면 Standard PCBA가 이 등급입니다(IC 최소 핀 간격 0.35mm, 양면) [7].

### 5.2 조립은 턴키로

베이스보드의 `bom.csv`는 제조사 품번(MPN)으로 적혀 있고 LCSC 번호가 없습니다 [3]. JLCPCB에 맡기려면 부품마다 LCSC 번호를 손으로 찾아야 하고, 없는 부품은 따로 사서 보내야 합니다. 품번만 주면 부품을 사서 조립까지 해 주는 턴키 업체에 맡기는 편이 맞습니다. Antmicro가 보드를 만들어 파는 CircuitHub가 이런 업체입니다 [1]. 견적을 받을 때 거버 묶음, `positions.csv`, `bom.csv`, 5.1절의 사양, 5.3절의 변경을 함께 보냅니다. `bom.csv`와 `positions.csv`에는 DNP 부품이 빠져 있으므로 그대로 조립하면 Antmicro의 기본 조립 상태가 됩니다.

### 5.3 확장 보드 때문에 바꿀 조립

기본 조립 상태에서 J11의 PCIe, USB 3, SPI, UART, CAN, GPIO, 3.3V, 5V는 구리 배선과 장착 부품으로 모듈까지 이어져 있습니다. USB 2.0만 끊겨 있습니다 [1].

| 부품 | 위치 | 할 일 | 이유 |
|---|---|---|---|
| R134, R141 | 아랫면 | 0Ω 0402 장착 | USB 2.0 신호를 J11 41, 43번 핀으로 연결 |
| R52, R20 | 윗면 | 제거(권장) | 같은 신호가 M.2 key E 슬롯으로 갈라지는 가지를 없앰 |
| R248 | 윗면 | 제거(권장) | J11 78, 80번 핀에 입력 전압 15V가 나오지 않게 함 |

R134와 R141은 DNP라서 `bom.csv`에 없으므로 업체에 추가를 요청합니다. R52와 R20을 떼면 M.2 key E 슬롯에서 USB를 쓰는 카드(블루투스 등)는 쓸 수 없습니다. 확장 보드는 78, 80번 핀을 어디에도 잇지 않았습니다 [4]. 직접 고칠 때는 0402 크기 부품을 다뤄야 합니다.

그 밖에 슬라이드 스위치 SW1을 1-2(AUTO) 쪽에 둡니다 [1]. 반대쪽이면 전원이 들어와도 POWER 버튼을 눌러야 모듈이 켜지므로 시동만으로 부팅되지 않습니다. 어느 방향이 1-2인지는 실물에서 확인 필요입니다.

USB-C 전력 공급 제어기(TPS65988)는 USB-C로 전원을 받을 때만 설정이 필요합니다. Antmicro 문서에 따르면 직접 만든 보드는 이 제어기의 SPI 플래시에 설정 파일을 써야 USB-C 전원을 쓸 수 있고, 쓰는 방법은 외부 SPI 프로그래머(J9)나 디버그용 USB-C 포트(J3)를 통한 Antmicro 도구입니다 [1][22]. 이 설계는 DC 커넥터 J12로 15V를 넣으므로 이 설정 없이 시작합니다. 설정하지 않은 상태에서 USB-C 포트의 데이터 기능이 어떻게 되는지는 확인 필요입니다.

### 5.4 Q15 게이트 전압

베이스보드 입력에는 P채널 FET Q15(SSM3J332R)가 역류 방지용으로 있고, 게이트는 R254 10kΩ으로 GND에 묶여 있으며 게이트와 소스 사이에 전압을 제한하는 부품이 없습니다 [1]. 이 회로에서는 부하 전류가 흐를 때 게이트-소스 전압이 입력 전압에 가까워진다는 것이 회로 해석이고, 15V 입력이면 이 FET의 정격 ±12V [14]를 넘게 됩니다. 측정한 값은 아닙니다.

한편 Antmicro는 rev 1.3.0 이상의 DC 입력 범위를 9~20V로 적고 있고, rev 1.3.4의 변경 내역에는 15V가 넘는 입력에서 모듈이 제대로 부팅하도록 전원 인가 회로를 조정했다고 적혀 있습니다 [1]. 문서의 범위와 부품 정격이 어긋나므로 실물에서 잽니다.

확인 방법은 이렇습니다. 베이스보드만 벤치 전원 15V로 켜고 모듈이 부팅한 상태에서 Q15의 게이트(1번 핀)와 소스(2번 핀) 사이 전압을 멀티미터로 잽니다. 12V를 넘지 않으면 그대로 씁니다. 넘으면 1장 2번의 제너 다이오드를 달거나 Antmicro에 문의합니다. 입력 전압을 낮추는 것은 해결이 되지 않습니다. U2의 출력은 13.5V까지만 낮출 수 있어 [13] 여전히 12V를 넘습니다(조정 범위는 데이터시트에서 다시 확인 필요).

## 6. GMSL 역직렬화 보드 (선택)

이 보드는 동축 케이블로 오는 GMSL2 카메라 신호 4개를 4레인 MIPI CSI-2 두 개로 바꿔 50핀 FFC 케이블로 베이스보드의 CSI 커넥터에 넘깁니다. 역직렬화 칩은 Analog Devices MAX96724이고 카메라 커넥터는 FAKRA 4개이며, 동축 케이블로 카메라에 한 줄당 최대 12W를 보낼 수 있습니다 [2]. 카메라를 CSI로 직접 잇는다면 이 보드는 필요 없습니다.

| 항목 | 값 |
|---|---|
| 구리 층, 두께 | 4층, 1.6mm. 프리프레그 0.12, 코어 1.2, 프리프레그 0.12mm |
| 가장 가는 선과 간격 | 선폭 0.125mm(대부분 0.155mm와 0.187mm), 간격 0.125mm |
| 비아 | 362개 모두 관통 비아. 패드 0.6mm, 구멍 0.35mm |
| 임피던스 | 기판 파일에 임피던스 제어 표시가 켜져 있음 |
| 가장 좁은 부품 피치 | 0.5mm (MAX96724 QFN-56, 50핀 FFC 커넥터) |
| 부품 수 | 풋프린트 237개. 윗면 173, 아랫면 54, 구멍에 꽂는 부품 8. DNP 9 |

표는 기판 파일에 있는 값입니다 [2]. 표면 처리는 파일에 정해져 있지 않으므로 0.5mm 피치에 맞춰 ENIG를 권합니다. 선폭과 비아는 일반 4층 사양이고 양면 조립이 필요합니다. 부품 목록은 베이스보드처럼 제조사 품번으로 되어 있습니다 [3]. 프리프레그 0.12mm는 확장 보드에 쓰는 JLC04161H-7628 적층(0.2104mm)과 다르므로 같은 적층으로 주문하면 임피던스가 달라집니다. 맞는 적층은 업체와 확인 필요입니다.

전원 입력은 J1(Molex Nano-Fit 105430-1202, 베이스보드 J12와 같은 종류)이고 4A 퓨즈가 있습니다. 회로도에는 FFC의 5V를 12V로 올리는 승압 회로, 12V에서 1.8V와 1.2V를 만드는 강압 회로, 전원 선택 회로가 있습니다 [2]. J1에 넣을 전압 범위와 극성은 아티팩트의 `schematic.pdf`로 확인 필요이고, 확인하기 전에는 확장 보드의 15V를 넣지 않습니다.

이 보드를 주문하기 전에 카메라 모듈을 먼저 정해야 합니다. 저장소에는 하드웨어만 있고 카메라 센서용 Jetson 드라이버는 없습니다 [2]. 쓰려는 카메라의 직렬화 칩이 MAX96724와 맞는지, JetPack용 드라이버가 있는지는 확인 필요입니다.

## 7. 따로 사야 하는 것

| 품목 | 규격이나 품번 | 비고 |
|---|---|---|
| Jetson 모듈 | Jetson Orin NX 16GB | 모듈 번호(P3767-0000)와 판매 품번은 구입처에서 확인 필요 |
| 방열판과 팬 | Waveshare 24076 | Antmicro 문서가 쓰는 제품 [1]. 확장 보드 가장자리와 닿는지 확인 필요 |
| NVMe SSD | M.2 key M, 64GB 이상 | 베이스보드 아랫면 J2에 꽂고 M2.5 x 5mm 나사로 고정 [1]. 부팅 디스크 |
| AI 가속기 카드 | M.2 key M, 길이 2280 또는 2242, PCIe | 확장 보드 J3. 3.3V 최대 3A [4]. 고정 나사는 M2(길이 확인 필요) |
| 스탠드오프 (HW1) | M2.5 육각, 수-암, 몸통 10.0mm, 수나사 6mm 이하, 2개 | H1, H2 아래. 10.0mm는 두 커넥터를 맞물린 높이 [17] |
| 나사 (HW2) | M2.5 x 5mm, 2개 | H1, H2 위에서 체결 |
| 먼 쪽 지지대 (HW3) | 윗면 높이 18.1mm, 2개 | H3, H4 아래. 케이스에 맞춰 제작 |
| 15V 케이블 | Molex 105307-1202 하우징과 79758-2130 전선, 또는 완제품 45130-0203 | J2와 베이스보드 J12 사이 [1] |
| 차량 하네스 커넥터 | Molex Micro-Fit 3.0, 2열 10핀 리셉터클 하우징과 암 단자 | J1(43045-1000)의 짝. 품번은 Molex 제품 페이지에서 확인 필요 |
| 하네스 퓨즈 | 블레이드 퓨즈, 배터리 쪽에 직렬 | 15A를 제안하지만 전선 굵기에 맞춘 계산은 확인 필요 |
| GNSS 안테나 | 능동 안테나, U.FL 플러그(또는 U.FL-SMA 변환선) | 전원 조건은 표 아래 |
| USB SSD | USB 3 | 확장 보드 J5. VBUS 전류 제한 1.45A [4] |
| 카메라와 케이블 | GMSL2 카메라, FAKRA 동축 케이블, 50핀 0.5mm FFC | 6장 참고. 품번 확인 필요 |
| 작업 도구 | 전류 제한이 되는 벤치 전원, 멀티미터, USB-C 케이블 2개, 리눅스 PC | 9장과 모듈 플래싱 [1] |

15V 케이블의 품번은 Antmicro가 J12용으로 적은 것입니다 [1]. J2에도 맞는지, 완제품이 1:1 결선인지는 확인 필요입니다. GNSS 안테나에 보드가 주는 전원은 15mA에서 약 2.5V, 5mA에서 약 3.0V이고 전류는 50mA 이하여야 합니다 [18][4].

U2에 방열판을 달려면 Traco TEN-HS 계열을 씁니다. `bom_hand_assembly.csv`에는 TEN-HS10이 선택 품목(HW4)으로 들어 있습니다 [5]. 입수 가능 여부는 확인 필요입니다.

## 8. 조립 순서

### 8.1 확장 보드 납땜

납땜 전에 U2부터 맞춰 봅니다. 모듈을 납땜하지 않고 구멍에 끼워 6개 핀이 모두 들어가는지 보고, 멀티미터의 도통 모드로 보드 쪽 연결을 확인합니다. 1번 구멍(+Vin)은 시험점 TP10, 4번 구멍(+Vout)은 TP11, 2번과 5번 구멍은 TP15(GND)와 이어져 있어야 합니다 [4]. 그다음 모듈 라벨이나 데이터시트의 핀 이름과 대조합니다. 하나라도 다르면 납땜하지 않습니다.

납땜은 낮은 부품부터 합니다.

1. H6 스페이서(2242 카드면 H5). 금속 덩어리라 열이 많이 필요합니다.
2. J5 USB 커넥터. 핀이 구멍 밖으로 나오지 않으므로 아랫면에서 구멍 안까지 땜납이 차도록 넣고, 금속 껍데기의 다리 4개도 납땜합니다.
3. J2. 윗면 실크의 +15V, GND 표시와 방향을 맞춥니다.
4. J1.
5. U2. 마지막에 합니다.
6. CAN 종단 점퍼 JP0, JP1. 이 보드가 CAN 버스의 끝일 때만 땜납으로 잇습니다(120.8Ω). 차량 버스 중간에 물릴 때는 열어 둡니다. C42, C52는 달지 않습니다 [4].

### 8.2 쌓기

1. 베이스보드에 5.3절의 변경을 하고 SW1을 1-2로 둡니다.
2. Jetson 모듈에 방열판과 팬을 달고 베이스보드 J15에 꽂은 뒤 팬 커넥터를 J10에 꽂습니다. NVMe SSD를 아랫면 J2에 꽂고 나사로 고정합니다 [1]. 확장 보드 가장자리가 모듈 소켓 걸쇠 위에 오므로 모듈은 확장 보드보다 먼저 꽂아야 합니다(실물 확인 필요).
3. 이 상태에서 9.2절의 베이스보드 단독 시험을 합니다.
4. 전원을 빼고 10초 넘게 기다린 뒤 [1], J11 양옆의 베이스보드 구멍 두 곳에 스탠드오프 HW1을 위에서 돌려 끼웁니다.
5. 확장 보드 아랫면의 P1을 J11 위에 맞추고 커넥터 바로 위를 수직으로 눌러 끼웁니다. 0.8mm 피치라 비스듬히 누르면 핀이 상합니다.
6. H1, H2에 나사 HW2를 채우고, H3, H4를 지지대 HW3에 고정합니다. 먼 쪽을 받치지 않은 채로 차에서 쓰지 않습니다.
7. M.2 카드를 J3에 꽂고 H6에 나사로 고정합니다. GNSS 안테나를 J4에 꽂습니다.
8. 15V 케이블은 9.3절에서 극성을 잰 뒤에 꽂습니다.

### 8.3 틀리면 부품이 망가지는 배선

차량 커넥터 J1의 핀은 다음과 같습니다 [4].

| J1 핀 | 신호 | 연결할 곳 |
|---|---|---|
| 1, 2 | VIN | 차량 상시 전원 +12V. 하네스 퓨즈를 거침 |
| 3 | IGN | 시동 신호 +12V. 약 2~5V를 넘으면 켜짐으로 봄(부품값으로 계산) |
| 4, 9 | CAN0_H, CAN0_L | 첫 번째 CAN 버스 (Jetson 내장 CAN) |
| 5, 10 | CAN1_H, CAN1_L | 두 번째 CAN 버스 (MCP2518FD) |
| 6, 7, 8 | GND | 차량 접지 |

핀 번호는 KiCad 기본 풋프린트를 따른 것이고 Molex 도면과 같은지는 확인 필요입니다. 하네스를 만든 뒤 보드 아랫면 실크의 핀 표시와 멀티미터로 1, 2번이 F1 퓨즈로, 6~8번이 TP15로 이어지는지 확인하고 나서 전원을 넣습니다. 이 보드는 12V 승용차 전용입니다. 입력 보호 소자의 동작 전압이 33V라서 24V 차량에는 쓸 수 없습니다 [4].

15V 케이블은 J2의 1번 핀이 +15V, 2번 핀이 GND이고, 베이스보드 J12도 1번이 +, 2번이 GND이므로 1번끼리, 2번끼리 잇습니다 [4][1]. 베이스보드 윗면을 위로 하고 J12의 입구를 몸 쪽으로 두면 오른쪽 접점이 +이고, 실크에 + 표시가 있습니다 [1]. 회로를 분석하면 J12에는 역접속 보호가 없어서 거꾸로 꽂으면 베이스보드가 망가질 수 있습니다(실물 확인 필요).

## 9. 첫 전원 인가

차에 달기 전에 전류 제한이 되는 벤치 전원으로 합니다. 아래에 나오는 전압 판단 범위는 이 문서가 정한 기준이고 데이터시트의 허용 오차가 아닙니다. 시험점은 TP10(VIN_P), TP11(15V), TP12(3V3_M2), TP13(3V3), TP14(5V), TP15(GND), TP16(VBUS_A), TP17(IGN_SENSE_N)입니다 [4]. 1.8V에는 시험점이 없어 C11에서 잽니다.

### 9.1 확장 보드만

1. 확장 보드를 베이스보드에 꽂지 않은 상태로 둡니다. 벤치 전원을 12.0V, 전류 제한 0.1A로 맞추고 J1의 1, 2번에 +, 6~8번에 -를 잇습니다. 3번(IGN)은 비워 둡니다.
2. 전원을 켭니다. 변환기는 꺼져 있어야 합니다. TP10은 약 12V, TP11은 0V이고 전류는 약 3mA로 예상됩니다(계산값, 확인 필요) [4][13]. TP11에 15V가 나오거나 전류가 20mA를 넘으면 멈춥니다.
3. 전류 제한을 0.5A로 올리고 3번 핀을 +12V에 잇습니다. LED D5가 켜지고 TP11이 15V가 되어야 합니다. 14.5~15.5V를 벗어나거나 전류 제한에 걸린 채 머물면 멈춥니다. 무부하 입력 전류의 기준값은 확인 필요입니다.
4. 이때 TP12, TP13, TP14, TP16은 0V가 맞습니다. 3.3V와 5V는 베이스보드에서 오고, M.2용 3.3V 변환기 U3도 베이스보드의 3.3V가 있어야 켜집니다 [4].
5. J2의 1번 핀이 TP15 기준 +15V인지 잽니다.
6. 3번 핀을 떼면 TP11이 0V로 내려가야 합니다. 내려가지 않으면 멈춥니다.
7. 입력을 9V와 16V로 바꿔 3번을 되풀이합니다.

### 9.2 베이스보드만

8. 확장 보드를 꽂지 않은 베이스보드에 모듈, 방열판과 팬, SSD를 달고 벤치 전원 15V, 전류 제한 3A를 J12에 잇습니다. 극성을 먼저 확인합니다.
9. 전원 표시 LED D53이 켜지는지 봅니다 [1]. Antmicro 문서의 절차대로 모듈에 BSP를 올리고 디버그용 USB-C 포트(J3)의 콘솔로 부팅을 확인합니다 [1].
10. 부팅한 상태에서 5.4절대로 Q15의 전압을 잽니다.

### 9.3 쌓은 상태

11. 8.2절대로 쌓되 15V 케이블은 꽂지 않습니다. 벤치 전원 12V, 전류 제한 3A를 J1에 잇고 3번 핀을 +12V에 이은 다음, 케이블을 J2에만 꽂고 반대쪽 플러그에서 극성을 잽니다. 맞으면 전원을 끄고 J12에 꽂습니다.
12. 전원을 켭니다. 모듈이 부팅하면 확장 보드의 D6(3.3V)과 D30(M.2 3.3V)이 켜집니다. TP13 3.3V, TP14 5.0V, C11 1.8V, TP12 3.3V, TP16 5V를 잽니다. 입력 전류는 측정값이 없고, [13 문서](13_vehicle_computer_design.md) 6장의 추정으로는 일반 부하에서 12V 기준 약 4.2A입니다. 부팅 중 전류 제한에 걸리면 5A까지 올립니다. 그래도 걸리거나 부품이 뜨거우면 멈춥니다.
13. 10장의 설정을 한 뒤 TP17을 봅니다. 시동 신호가 있으면 0V, 없으면 1.8V입니다. PWR_HOLD를 HIGH로 하고 3번 핀을 떼도 전원이 유지되는지, PWR_HOLD를 LOW로 하면 꺼지는지 봅니다. 꺼진 뒤 전류는 2번의 값으로 돌아와야 합니다.
14. M.2 카드: `lspci`에 카드가 보이는지, `sudo lspci -vv`의 LnkSta 줄에서 속도와 레인 수를 봅니다. 오류 수는 `dmesg`에서 봅니다.
15. CAN: 하네스에서 CAN0_H와 CAN1_H, CAN0_L과 CAN1_L을 서로 잇고 JP0, JP1을 닫은 보드로 시험합니다. `sudo ip link set can0 up type can bitrate 500000 dbitrate 1000000 fd on`으로 두 채널을 올리고 [23], 한쪽에서 `cansend`, 다른 쪽에서 `candump`로 주고받습니다. 차량 버스에 물리기 전에 이 시험을 먼저 합니다.
16. GNSS와 PPS: 하늘이 보이는 곳에서 UART1 장치를 열어 NMEA 문장이 나오는지 보고(장치 이름과 기본 속도는 확인 필요), `ppstest`로 1초 펄스를 봅니다. U2에 부하가 걸렸을 때와 M.2 카드가 돌 때 위성 신호 세기(C/N0)가 떨어지는지 비교합니다.
17. IMU: SPI0의 CS0(가속도)과 CS1(자이로)에서 칩 ID를 읽어 Bosch BMI088 데이터시트의 값과 비교합니다.
18. USB: J5에 USB 3 SSD를 꽂고 `lsusb -t`에서 5000M으로 잡히는지 봅니다. USB 2.0 장치는 5.3절의 변경을 한 베이스보드에서만 잡힙니다.

확장 보드를 꽂은 채로 베이스보드에만 다른 전원을 넣어 오래 두지 않습니다. 확장 보드의 15V가 없는 상태에서 U3의 EN 핀에 3.3V가 걸리기 때문입니다 [4].

## 10. 소프트웨어 설정

확장 보드가 쓰는 핀 가운데 일부는 Jetson의 기본 설정에서 다른 용도로 잡혀 있습니다. 아래 표의 줄 번호는 주 GPIO 칩(라벨 `tegra234-gpio`)의 번호이고 [24], 실제 보드의 `gpioinfo` 출력과 같은지는 확인 필요입니다.

| 기능 | J11 핀, 모듈 신호 | 설정할 것 |
|---|---|---|
| IMU (SPI0) | 51, 53, 55, 57, 59 | 패드를 GPIO에서 SPI로 바꿈. 장치 트리에 BMI088(가속도 CS0, 자이로 CS1), 인터럽트 GPIO07(PG.06, 41번)과 GPIO11(PQ.06, 106번) |
| 두 번째 CAN (SPI1) | 52, 54, 56, 58 | 패드를 SPI로 바꾸고 CS0의 풀다운을 없앰. 장치 트리에 MCP2518FD(40MHz), 인터럽트 GPIO01(PQ.05, 105번) |
| GNSS (UART1) | 39 RXD, 44 TXD | 기본 설정에서 이미 UART. 장치 이름 확인 필요 |
| 첫 번째 CAN | 68 RX, 70 TX | 기본 설정에서 이미 CAN. 모듈 `can`, `can_raw`, `mttcan`을 올림 [23] |
| GNSS PPS | 40, GPIO12 (PN.01, 85번) | 장치 트리에 `pps-gpio` 노드 |
| 시동 감지 IGN_SENSE_N | 35, GPIO09 (PAC.06, 144번) | 기준 설정이 출력 LOW로 잡으므로 입력으로 바꿈. LOW가 시동 켜짐 |
| 전원 유지 PWR_HOLD | 36, GPIO13 (PH.00, 43번) | 출력. HIGH로 두면 시동 신호가 없어도 전원 유지 |
| 레벨 변환기 XLT_OE_N | 46, I2S0_SCLK (PH.07, 50번) | 출력. LOW로 내려야 SPI1, UART1, PPS, CAN 인터럽트가 통함 |
| PCIe (M.2) | 3~17, 27, 29. 컨트롤러 C7 | ODMDATA `gbe-uphy-config-8`, C7 노드에 레인 2개 |

SPI0과 SPI1의 패드는 NVIDIA 기준 pinmux에서 GPIO 입력으로 남아 있고, 시동 감지 핀은 출력 LOW로 잡혀 있습니다 [25]. NVIDIA 개발 키트에서는 jetson-io 도구가 장치 트리 오버레이로 핀 기능을 바꾸지만 [26], Antmicro의 Yocto BSP에는 이 도구가 없으므로 NVIDIA pinmux 표로 MB1 pinmux 파일을 새로 만들어 플래싱하거나 커널 장치 트리에 pinmux 노드를 넣어야 합니다 [27]. 어느 BSP를 쓸지와 구체적인 파일은 정해지지 않았습니다(확인 필요).

레벨 변환기는 기본이 꺼짐입니다. XLT_OE_N이 풀업 저항 R63으로 1.8V에 묶여 있어서, 소프트웨어가 46번 핀을 LOW로 내리기 전에는 MCP2518FD와 GNSS 쪽 신호가 끊겨 있습니다 [4]. pinmux를 먼저 맞춘 뒤, CAN과 시리얼 드라이버가 붙기 전에 이 핀을 LOW로 내리는 순서를 지킵니다. 손으로 시험할 때는 `gpioset --mode=signal gpiochip0 50=0`처럼 하고, 칩 이름은 `gpiodetect`로 찾습니다(JetPack의 gpiod 버전에 맞는 문법인지 확인 필요).

전원 유지는 이렇게 동작하도록 설계했습니다. 변환기 U2는 시동 신호(J1 3번)가 HIGH이거나 PWR_HOLD가 HIGH인 동안 켜져 있고, 둘 다 LOW가 되면 꺼집니다 [4]. PWR_HOLD는 부팅 직후 입력에 풀다운이라 LOW이므로, 부팅이 끝나면 곧바로 HIGH로 올려 두어야 시동을 꺼도 정리할 시간이 생깁니다. 정리가 끝나고 시스템이 꺼지면 핀이 LOW로 돌아가 전원이 끊깁니다. 종료하는 사이에 시동 신호가 다시 들어왔으면 `poweroff` 대신 `reboot`을 씁니다. 꺼진 모듈의 핀이 실제로 LOW가 되는지는 9.3절 13번에서 확인합니다.

PCIe는 JetPack 6의 기본 ODMDATA가 C7 컨트롤러에 레인 2개를 주는 `gbe-uphy-config-8`입니다 [27]. Antmicro BSP의 장치 트리는 C7을 레인 1개로 줄여 두었으므로, 2레인으로 쓰려면 그 노드의 `phys`에 `p2u_gbe_1`을 더해야 합니다 [28]. `num-lanes` 값은 확인 필요입니다. GNSS 모듈은 백업 전원이 3.3V에 묶여 있어 전원을 켤 때마다 설정이 초기값으로 돌아가므로 부팅 때마다 설정을 다시 보냅니다 [4].

기존 [차량 전원과 자동 시작 문서](vehicle_power_and_autostart.md)의 안전 종료 방식은 그대로 쓰고 배선만 달라집니다. 그 문서 3.3절의 포토커플러 대신 확장 보드의 IGN_SENSE_N을 읽습니다. [deploy/systemd](../deploy/systemd/)의 서비스 파일에서 `ExecStart` 끝에 `--acc-gpio 144 --acc-chip /dev/gpiochipN --acc-bias disabled --power-loss-cmd "sudo -n /usr/sbin/poweroff"`를 더합니다. LOW가 시동 켜짐이므로 `--acc-on-value`는 기본값 0 그대로입니다. `realityview/power.py`는 칩을 라즈베리파이의 라벨로 찾으므로 Jetson에서는 `--acc-chip`을 반드시 줘야 하고, N은 `gpiodetect`로 찾습니다. 서비스 파일의 카메라 설정과 경로는 파이 기준이라 Jetson에 맞게 고쳐야 하며, 이 조합이 Jetson에서 도는지는 확인 필요입니다.

## 11. 잘 안 될 때의 대안

DC-DC 모듈이 풋프린트에 맞지 않을 때. 모듈을 달지 않아도 나머지 회로는 쓸 수 있습니다. U2의 출력 구멍 4번(+15V)과 5번(GND)에 바깥의 15V 전원을 전선으로 넣으면 J2와 M.2용 변환기가 그대로 전원을 받습니다. 모듈을 보드 밖에 두고 6개 핀을 짧은 전선으로 맞는 구멍에 잇는 방법도 있습니다. 바깥 전원을 쓰면 시동 연동과 전원 유지는 그 전원의 켜기 단자로 따로 만들어야 합니다. 두 방법 모두 시험되지 않았습니다.

베이스보드에 USB 2.0이 연결되지 않았을 때. USB 3 신호선은 기본 조립에서도 이어져 있으므로 USB 3 SSD는 잡힐 수 있지만, USB 2.0 선 없이 모든 장치가 잡히는지는 확인 필요입니다. R134와 R141을 달 수 없으면 SSD를 베이스보드의 USB-C 포트에 꽂습니다 [1].

PCIe 링크가 잡히지 않을 때. 먼저 Antmicro BSP의 기본값인 1레인으로 시험하고, 장치 트리에서 링크 속도를 낮춰 봅니다(시험되지 않은 방법). 그래도 안 되면 가속기 카드를 베이스보드의 M.2 슬롯에 꽂는 구성으로 바꿉니다. 이 경우 부팅 디스크를 어디에 둘지는 확인 필요입니다. 확장 보드의 CAN, IMU, GNSS, USB, 전원은 PCIe와 관계없이 쓸 수 있습니다.

GNSS 수신이 나쁠 때. GNSS 모듈은 DC-DC 모듈과 같은 보드에 있습니다. 안테나를 변환선으로 보드에서 멀리, 하늘이 보이는 곳에 두고 9.3절 16번의 비교를 다시 합니다. 그래도 나쁘면 USB GNSS 수신기를 쓰고 보드의 GNSS는 쓰지 않습니다. 이때 PPS 신호는 없습니다.

## 12. 출처

1. [Antmicro Jetson Orin Baseboard, GitHub, 커밋 34f0e7f5](https://github.com/antmicro/jetson-orin-baseboard/tree/34f0e7f5fbca441191e20ed55d93cf8614e12bed) (README, `jetson-orin-baseboard.kicad_pcb`, `.kicad_pro`, `.kicad_dru`, `supply.kicad_sch`, `doc/source/getting_started.md`, `board_overview.md`, `release_notes.md`)
2. [Antmicro GMSL Deserializer Board, GitHub, 커밋 43d9aad9](https://github.com/antmicro/gmsl-deserializer/tree/43d9aad97bb4ee6b41d31b778ddc4b8d0eceaa63) (README, `gmsl-deserializer.kicad_pcb`, 회로도 파일)
3. 저장소의 [.github/workflows/hardware.yml](../.github/workflows/hardware.yml)
4. 저장소의 [hardware/vehicle_expansion/scripts/design.py](../hardware/vehicle_expansion/scripts/design.py) (부품, 핀, 넷, 품번)
5. 저장소의 [hardware/vehicle_expansion/scripts/fab.py](../hardware/vehicle_expansion/scripts/fab.py)와 [fab/](../hardware/vehicle_expansion/fab/) 폴더의 `bom.csv`, `cpl.csv`, `bom_hand_assembly.csv`, `drc_report.txt`, `erc_report.txt`, 거버 파일
6. 저장소의 [hardware/vehicle_expansion/kicad/vehicle_expansion.kicad_pcb](../hardware/vehicle_expansion/kicad/vehicle_expansion.kicad_pcb)와 `vehicle_expansion.kicad_pro`
7. [JLCPCB PCB Assembly Capabilities](https://jlcpcb.com/capabilities/pcb-assembly-capabilities)
8. [JLCPCB 임피던스와 적층](https://jlcpcb.com/impedance)
9. [JLCPCB PCB Capabilities](https://jlcpcb.com/capabilities/Capabilities)
10. [JLCPCB, How to add edge rails/fiducials for PCB assembly order](https://jlcpcb.com/help/article/how-to-add-edge-rails-fiducials-for-pcb-assembly-order)
11. [JLCPCB, How To Export BOM and CPL Files From KiCad](https://jlcpcb.com/help/article/how-to-generate-the-bom-and-centroid-file-from-kicad)
12. [GitHub Docs, Downloading workflow artifacts](https://docs.github.com/en/actions/managing-workflow-runs-and-deployments/managing-workflow-runs/downloading-workflow-artifacts)
13. [Traco TEN 60WIN 데이터시트, Farnell 사본](https://www.farnell.com/datasheets/1858123.pdf)
14. [Toshiba SSM3J332R 제품 페이지](https://toshiba.semicon-storage.com/tw/semiconductor/product/mosfets/detail.SSM3J332R.html)
15. [Littelfuse 452/454 시리즈 데이터시트, Mouser 사본](https://www.mouser.com/datasheet/2/240/Littelfuse_Fuse_452_454_Datasheet_pdf-693330.pdf)
16. [Würth 9774065151R 데이터시트](https://www.we-online.com/components/products/datasheet/9774065151R.pdf)
17. [Samtec ERF8 카탈로그](https://suddendocs.samtec.com/catalog_english/erf8.pdf)
18. [u-blox MAX-M10S 데이터시트 UBX-20035208](https://content.u-blox.com/sites/default/files/MAX-M10S_DataSheet_UBX-20035208.pdf)
19. [Molex 48393-0003 부품 자료, Farnell 사본](https://www.farnell.com/datasheets/2696893.pdf), [Octopart 목록](https://octopart.com/part/molex/48393-0003)
20. [ERM8-040-05.0-L-DV-K-TR, LCSC C7184767](https://www.lcsc.com/product-detail/C7184767.html)
21. [Traco TEN 60-2413WIN, Octopart 목록](https://octopart.com/part/traco-power/TEN%2060-2413WIN)
22. [Antmicro TPS65988 설정 도구, GitHub](https://github.com/antmicro/antmicro-jetson-orin-baseboard-tps65988-config)
23. [NVIDIA Jetson Linux r36.4.4, Controller Area Network (CAN)](https://docs.nvidia.com/jetson/archives/r36.4.4/DeveloperGuide/HR/ControllerAreaNetworkCan.html)
24. [NVIDIA Jetson.GPIO, GitHub](https://github.com/NVIDIA/jetson-gpio) (`lib/python/Jetson/GPIO/gpio_pin_data.py`의 Orin NX 핀 표)
25. [NVIDIA MB1 pinmux와 GPIO 기준 파일의 사본, GitHub](https://github.com/otischung/jetson_linux_36.4/tree/main/dtsi) (`tegra234-mb1-bct-pinmux-p3767-dp-a03.dtsi`, `tegra234-mb1-bct-gpio-p3767-dp-a03.dtsi`)
26. [NVIDIA Jetson Linux r36.3, Configuring the Jetson Expansion Headers](https://docs.nvidia.com/jetson/archives/r36.3/DeveloperGuide/HR/ConfiguringTheJetsonExpansionHeaders.html)
27. [NVIDIA Jetson Linux r36.4, Jetson Orin NX and Nano Series 적응과 구동](https://docs.nvidia.com/jetson/archives/r36.4/DeveloperGuide/HR/JetsonModuleAdaptationAndBringUp/JetsonOrinNxNanoSeries.html)
28. [Antmicro의 NVIDIA t23x 장치 트리 저장소, GitHub](https://github.com/antmicro/antmicro-jetson-orin-baseboard-nvidia-t23x-public-dts) (`tegra234-antmicro-job-pcie.dtsi`)
29. 저장소 문서 [13_vehicle_computer_design.md](13_vehicle_computer_design.md), [vehicle_power_and_autostart.md](vehicle_power_and_autostart.md)와 [deploy/systemd](../deploy/systemd/)
30. [JLCPCB, User Guide to the JLCPCB Impedance Calculator](https://jlcpcb.com/help/article/user-guide-to-the-jlcpcb-impedance-calculator) (계산기의 입력 항목, 계산에 쓰는 구리와 솔더 마스크 두께, 기준 재질)
