# 차량 AI 컴퓨터 설계

이 문서는 이 프로젝트가 차에 싣기 위해 직접 구성하는 차량 AI 컴퓨터의 설계 문서입니다. 테슬라 차량 컴퓨터가 하는 일을 어떤 부품으로 대신하는지, 연산 성능과 전력이 어느 정도인지, 새로 만드는 확장 보드에 무엇이 들어가는지, 무엇이 아직 확인되지 않았는지를 다룹니다.

테슬라 HW3, AI4, AI5의 사양은 [12 문서](12_tesla_vehicle_computer_specs.md)에 있습니다. 이 문서에서 `[H번호]`로 적은 출처는 12 문서의 [출처 목록](12_tesla_vehicle_computer_specs.md#10-출처-목록)을 가리키고, `[V번호]`는 이 문서 끝의 출처 목록을 가리킵니다. "추정"은 이 문서에서 계산하거나 가정한 값이고, 아직 근거를 찾지 못한 내용은 "확인 필요"로 적었습니다.

## 1. 목표와 결론

지금 차에 달린 장비는 라즈베리파이 5에 Hailo-8과 DX-M1을 PCIe Gen3 x1로 하나씩 붙인 구성이고, 기아 카니발에 카메라 5대를 다는 배치까지 정해졌습니다([진행 상황](progress.md)). 이 구성은 CPU가 병목이고([08 문서](08_pi_offload_options.md)), 카메라 입력과 전원 제어를 케이블과 외부 부품으로 이어 붙여야 합니다. 목표는 카메라 입력, 가속기, 차량 전원, CAN, 위치 센서, 녹화 저장 장치를 한 덩어리로 묶은 차량용 컴퓨터를 만드는 것입니다.

결론은 다음과 같습니다. 연산은 NVIDIA Jetson Orin NX 16GB 모듈이 맡고, 이 모듈을 Antmicro의 공개 베이스보드(Jetson Orin Baseboard rev 1.3.4)에 꽂습니다. 카메라는 베이스보드의 50핀 CSI 커넥터 2개에 Antmicro GMSL 역직렬화 보드를 하나씩 달아 최대 8대까지 받습니다. 그 위에 이 프로젝트가 새로 설계하는 차량 확장 보드를 얹어 두 번째 NPU, 12V 승용차 전원(동작 범위 9~32V), 시동 감지와 지연 종료, CAN FD 2채널, IMU, GNSS, 블랙박스용 USB 3 포트를 더합니다. 이렇게 하면 테슬라 컴퓨터의 카메라 입력, 녹화, 화면 출력, 전원 제어는 작은 규모로 따라갈 수 있습니다. 반면 3B 주행 모델과 이중화는 재현하지 않습니다. 이 프로젝트는 차를 제어하지 않기 때문입니다([09 문서](09_tesla_3b_1b_models.md) 1장). 확장 보드는 첫 시제품이어서 그대로 동작한다고 보장할 수 없으며, 9장에 위험을 정리했습니다. 확장 보드의 부품, 핀, 검사 상태는 [보드 설명서](../hardware/vehicle_expansion/README.md)에, 주문과 첫 시동 순서는 [14 문서](14_board_order_and_bringup.md)에 있습니다.

Jetson 대신 Turing RK1(RK3588) SO-DIMM 모듈을 꽂는 방안도 후보로 둡니다. RK1은 Jetson Nano와 NX의 260핀 SO-DIMM 설계를 따른다고 소개되지만 [V4], Antmicro 베이스보드에서 전원 레일, PCIe와 USB 배정, 부팅 설정이 맞는지는 확인 필요입니다.

## 2. 테슬라 기능과 대응 하드웨어

| 기능 | 이 컴퓨터의 하드웨어 | 재현하지 못하는 부분 |
|---|---|---|
| 카메라 인식(UVE) | Jetson GPU, 두 번째 NPU | 모델 규모, 5MP 입력 |
| 주행 모델 | 없음 | 전부 |
| 리얼리티 뷰 렌더러 | 학생 렌더러 30M~50M | 1B 규모와 화질 |
| 블랙박스 녹화 | USB 3 SSD, NVMe | 충돌 연동 |
| 화면 출력 | 베이스보드 HDMI, DP | 차량 화면 연동 |
| 차량 CAN | CAN FD 2채널 | 차량 제어 |
| GNSS, IMU | MAX-M10S, BMI088 | 3대역 GPS |
| 전원 제어 | 시동 감지, 지연 종료 | 이중 전원 |
| 이중화 | 없음 | 전부 |

테슬라 쪽 기준은 12 문서에 있습니다. UVE는 주행 모델과 렌더러가 함께 쓰는 비전 인코더이고, 주행 모델은 약 3B, 렌더러는 약 1B입니다([12 문서](12_tesla_vehicle_computer_specs.md) 7장, [H13][H14]). 이 컴퓨터에서는 UVE 자리에 CNN 공유 인코더를 두고, 렌더러는 [10 문서](10_mini_reality_view_build_plan.md)의 계획대로 학습 서버의 교사 렌더러를 증류한 30M~50M 학생 렌더러로 대신합니다. AI4는 약 5MP 카메라를 최대 11대 받지만(3자 [H5][H8][H10][H15]) 이 컴퓨터가 5MP급 8대를 받을 수 있는지는 4장에 적은 대로 확인 필요입니다.

주행 모델은 만들지 않습니다. 운전 동작 데이터가 없고 차를 제어하지 않으므로 만들 이유가 없다는 것이 09 문서의 결론입니다. 화면에 경로를 그리는 작은 경로 예측 모델만 선택 단계로 둡니다([10 문서](10_mini_reality_view_build_plan.md) 1장).

블랙박스 녹화는 지금의 `scripts/record_drive.py` 방식(카메라별 세그먼트 녹화)을 그대로 옮기고, 저장 장치는 확장 보드의 USB 3 포트에 단 SSD로 합니다. 부팅용 NVMe는 베이스보드의 M.2 key M에 꽂습니다 [V1]. 화면은 베이스보드의 Micro HDMI 커넥터나 DP를 지원하는 USB-C로 내보냅니다 [V1]. 지금 파이에서는 전방으로 HDMI 5m를 쓰고 있습니다([진행 상황](progress.md)). AI4는 인포테인먼트용 AMD 프로세서가 같은 보드에 있어 차량 화면과 바로 이어지지만(3자 [H5][H6][H8]), 이 컴퓨터는 별도 화면을 씁니다.

CAN은 차량 정보를 읽는 데만 씁니다. 트랜시버는 송신도 할 수 있는 부품이므로, 소프트웨어에서 듣기 전용으로 설정할 계획입니다. Jetson 내장 CAN과 MCP2518FD의 듣기 전용 모드 지원은 확인 필요입니다. GNSS는 u-blox MAX-M10S입니다 [V12]. AI4의 3대역 GPS 모듈(3자 [H5][H8])과 달리 MAX-M10S가 몇 대역을 받는지는 확인 필요입니다.

테슬라 HW3는 칩마다 전원, DRAM, 플래시, 운영체제를 따로 두고 두 칩의 주행 계획을 안전 시스템이 비교합니다([12 문서](12_tesla_vehicle_computer_specs.md) 3.5절, [H1]). 이 컴퓨터는 모듈이 하나이고 전원도 하나이므로 이중화가 없습니다. 차를 제어하지 않으므로 고장 나도 화면과 녹화가 멈출 뿐이지만, 같은 이유로 이 컴퓨터의 출력을 운전 판단에 써서는 안 됩니다.

## 3. 구성도

```mermaid
flowchart LR
  BAT["12V 차량 배터리 9~32V"] --> J1["차량 커넥터 J1"]
  IGN["시동 신호 IGN"] --> J1
  subgraph VEB["차량 확장 보드"]
    J1 --> PROT["퓨즈, 역접속 보호, TVS"]
    PROT --> DCDC["절연 DC-DC 15V 60W"]
    DCDC --> BUCK["3.3V 강압"]
    BUCK --> M2["M.2 M-key 두 번째 NPU"]
    CTRL["시동 감지, 전원 유지"] --> DCDC
    CAN0["CAN FD 0 TCAN1044AV"]
    MCP["MCP2518FD"] --> CAN1["CAN FD 1 TCAN1044AV"]
    LDO["1.8V LDO"]
    XLT["레벨 변환기 1.8V, 3.3V"]
    XLT --- MCP
    XLT --- GNSS
    IMU["IMU BMI088"]
    GNSS["GNSS MAX-M10S"]
    USB["USB 3 Type-A"]
  end
  J1 --- CAN0
  J1 --- CAN1
  DCDC -- "15V 케이블" --> J12["베이스보드 DC 입력 J12"]
  subgraph BB["Antmicro 베이스보드"]
    J12 --> SOM["Jetson Orin NX 16GB"]
    NVME["부팅 NVMe M.2 key M"] --- SOM
    KEYE["M.2 key E"] --- SOM
    HDMI["Micro HDMI, USB-C DP"] --- SOM
    CSI1["CSI 커넥터 J7"] --- SOM
    CSI2["CSI 커넥터 J8"] --- SOM
    J11["확장 소켓 J11"] --- SOM
  end
  J11 -- "PCIe x2" --- M2
  J11 -- "CAN" --- CAN0
  J11 -- "SPI1" --- XLT
  J11 -- "SPI0" --- IMU
  J11 -- "UART, PPS" --- XLT
  J11 -- "3V3" --- LDO
  J11 -- "USB 3" --- USB
  J11 -- "GPIO" --- CTRL
  CTRL -. "IGN" .- J1
  DES1["GMSL 역직렬화 보드 1"] --- CSI1
  DES2["GMSL 역직렬화 보드 2"] --- CSI2
  CAMA["카메라 4대"] --> DES1
  CAMB["카메라 4대"] --> DES2
  SSD["블랙박스 SSD"] --- USB
  ANT["GNSS 안테나"] --- GNSS
```

확장 보드는 베이스보드의 Samtec ERF8 소켓 J11에 ERM8 플러그로 꽂히고, 신호는 모두 이 커넥터로 오갑니다. 전원만은 J11을 거치지 않고, 확장 보드의 15V 출력을 케이블로 베이스보드의 DC 입력 J12에 넣습니다. 베이스보드의 DC 입력 범위는 9~20V이고 Orin NX에는 45W 이상의 전원이 권장됩니다 [V1]. 15V는 이 범위의 가운데에 있습니다. 다만 15V 입력에서는 베이스보드 입력 FET Q15(SSM3J332R)의 게이트 전압이 정격 ±12V를 넘을 수 있어 확인 필요이며 [V1][V28], 대응은 8장의 베이스보드 조립 변경에 적었습니다. J11의 VCC 핀 78번과 80번은 베이스보드 입력 전원과 이어져 있어, 거꾸로 전원이 흘러드는 일을 막기 위해 확장 보드에서 연결하지 않았습니다 [V20].

## 4. 연산 성능 비교

| 항목 | HW3 | AI4 | 이 컴퓨터 |
|---|---|---|---|
| CPU 코어 | A72 24개 | A72 40개 | A78AE 8개 |
| INT8 TOPS | 147 | 100~243 (추정) | 약 120~143 (확인 필요) |
| 주 메모리 | 16GB | 32GB | 16GB |
| 메모리 대역폭 | 68GB/s 2개 | 384GB/s 2개 | 102.4GB/s 1개 |
| NPU 쪽 메모리 | SRAM 128MB | 미공개 | 4GB 또는 8GB |
| 카메라 입력 | 8대 | 최대 11대 | 최대 8대 (확인 필요) |
| 전력 | 72W | 확인 필요 | 약 50W 입력 (추정) |

HW3와 AI4 열은 보드 전체 기준이며 [12 문서](12_tesla_vehicle_computer_specs.md) 2장과 8.2절의 값을 옮겼습니다. HW3는 공식 값이고 [H1][H3], AI4의 TOPS는 추정 범위입니다 [H7][H9][H10][H14]. AI4의 전력은 공식 값이 없고 시스템 80~100W [H9], SoC 두 개 150~200W [H7]라는 추정만 있습니다.

이 컴퓨터 열의 Jetson 값은 NVIDIA 제품 페이지에서 가져왔습니다 [V3]. Orin NX 16GB는 기본 100 TOPS, Super 표기로 117 TOPS이고, 8코어 Cortex-A78AE 최대 2.0GHz, CUDA 코어 1024개, LPDDR5 16GB 128bit 102.4GB/s, 전력 10~25W로 나와 있습니다. 다만 이 페이지는 표가 어긋나게 보여 값을 잘못 읽었을 가능성이 있으므로, 모듈 데이터시트로 다시 확인해야 합니다. NVIDIA의 TOPS가 테슬라 수치와 같은 조건(희소 연산 포함 여부, GPU와 DLA 합산 여부)인지도 확인 필요입니다.

TOPS 합계는 Orin NX의 100~117에 두 번째 NPU 하나를 더한 값입니다. Hailo-10H는 20, DX-M1은 25, Hailo-8은 26 TOPS입니다([02 문서](02_edge_npu_spec_comparison.md) 2장). NPU 쪽 메모리는 DX-M1을 꽂으면 4GB, Hailo-10H를 꽂으면 8GB이고 Hailo-8은 없습니다. 전력은 6장의 일반 부하 추정입니다.

수치만 보면 이 컴퓨터의 연산량은 HW3 보드와 비슷한 자릿수이고, 주 메모리 대역폭은 HW3 SoC 하나보다 크지만 AI4 SoC 하나의 약 4분의 1입니다(102.4 / 384, 추정). 12 문서가 비교한 RK3588 조합(약 34GB/s 추정)보다는 약 3배입니다. 메모리 대역폭이 추론의 병목이라는 테슬라의 설명 [H11]에 비추면, 큰 모델일수록 AI4와의 차이가 TOPS 비율보다 크게 드러날 것으로 봅니다.

카메라 입력에는 Jetson 쪽 제약이 있습니다. NVIDIA 페이지에는 Orin NX가 카메라 최대 4대(가상 채널로 8대), CSI 8레인으로 나와 있습니다 [V3]. GMSL 역직렬화 보드 하나는 GMSL2 카메라 4대를 받아 4레인 MIPI CSI-2 2개로 내보내지만 [V2], 두 보드를 합치면 출력이 16레인이어서 Jetson의 8레인보다 많습니다. 따라서 8대를 받으려면 보드마다 4레인에 카메라 4대를 가상 채널로 묶어야 하고, 베이스보드 CSI 커넥터 하나에 몇 레인이 배정되는지와 함께 확인 필요입니다. 픽셀 양으로는 1.2MP 8대 36fps가 초당 약 3.5억 픽셀, 5.4MP 8대 36fps가 초당 약 15.6억 픽셀입니다([12 문서](12_tesla_vehicle_computer_specs.md) 6장, 추정). Orin NX의 ISP와 CSI 대역폭이 어느 쪽까지 감당하는지는 확인 필요이고, 카메라 센서 드라이버도 역직렬화 보드 저장소에는 없어 확인 필요입니다 [V2].

## 5. 가속기별 모델 배치

| 처리 | 처음 배치 | 비교할 배치 |
|---|---|---|
| 객체 검출 YOLOv8s | Jetson GPU 또는 DLA | Hailo-8 |
| 도로 세그, 단안 깊이 | DX-M1 | Jetson GPU |
| 공유 인코더 | DX-M1 | Jetson GPU |
| 학생 렌더러, 디코더 | DX-M1 | Jetson GPU, Hailo-10H |
| BEVPool, IPM, 병합, 추적 | Jetson CPU, GPU | 없음 |
| 화면 렌더링 | Jetson GPU | 없음 |

배치는 [03 문서](03_pi5_hailo8_dxm1_implementation_plan.md) 3장과 [10 문서](10_mini_reality_view_build_plan.md) 3장의 원칙을 따릅니다. NPU에는 CNN만 올리고 grid_sample이나 scatter 같은 기하 변환은 NPU 밖에서 하며, 온보드 메모리가 있는 DX-M1에 무거운 모델과 여러 모델을 함께 올립니다. 10 문서는 DX-M1에 공유 인코더, 학생 렌더러, 디코더를 두는 것에서 시작하므로 확장 보드의 M.2 슬롯에는 DX-M1을 먼저 꽂습니다.

파이에서 CPU가 하던 일(BEVPool, IPM 합성, 카메라 간 병합, 추적, 화면 렌더링)은 Jetson으로 옮깁니다. 파이에서 병목이 CPU였으므로([08 문서](08_pi_offload_options.md)) 이 부분이 가장 크게 나아질 것으로 봅니다. 다만 얼마나 빨라지는지는 실측 전이라 확인 필요입니다.

확장 보드의 NPU 슬롯은 하나이므로 Hailo-8과 DX-M1을 함께 쓰려면 한쪽을 다른 곳에 두어야 합니다. 처음에는 Hailo-8이 맡던 검출을 Jetson의 GPU나 DLA에서 TensorRT로 돌리고, Hailo-8의 A+E key 제품을 베이스보드의 M.2 key E에 꽂을 수 있으면 03 문서의 배치와 같게 맞춥니다. Orin NX의 DLA 개수와 성능, key E 슬롯의 PCIe 레인 수, Hailo-8 key E 제품의 존재는 확인 필요입니다. 생성형 렌더러를 키울 때는 메모리 8GB와 LLM, VLM 지원을 갖춘 Hailo-10H를 같은 슬롯에 바꿔 꽂는 방안을 시험합니다([02 문서](02_edge_npu_spec_comparison.md) 1장). Jetson GPU는 FP16을 쓸 수 있어 NPU 컴파일러를 통과하지 못하는 연산이 있는 모델을 돌려 보는 비교 대상으로도 씁니다. 어느 배치가 빠른지는 10 문서의 G6 단계에서 재고 정합니다.

## 6. 전력 예산

| 부하 | 일반 (추정) | 최대 (추정) |
|---|---|---|
| Jetson Orin NX 16GB | 15W | 25W |
| 베이스보드, NVMe, 팬 | 3W | 6W |
| 두 번째 NPU | 5W | 8.25W |
| GMSL 역직렬화 보드 2장 | 3W | 5W |
| 카메라 8대 (PoC) | 12W | 24W |
| 블랙박스 USB SSD | 3W | 7.25W |
| 확장 보드 논리부 | 1W | 1.5W |
| 합계 | 42W | 77W |

근거가 있는 값은 다음과 같습니다. Orin NX의 최대 25W는 NVIDIA 페이지의 10~25W에서 가져왔고 [V3], Super 표기 상태에서는 더 올라가므로 확인 필요입니다. 두 번째 NPU의 일반 값은 DX-M1의 2~5W 가운데 위쪽이고, 최대 값은 Hailo-8의 최대 8.25W입니다([02 문서](02_edge_npu_spec_comparison.md) 2장). USB SSD의 최대 값은 확장 보드 전류 제한 스위치 AP22615의 설정 1.45A(ISET 4.7k)에 5V를 곱한 값입니다 [V13][V20].

나머지는 가정입니다. Orin NX의 일반 15W, 베이스보드와 NVMe와 팬, 역직렬화 보드, USB SSD의 일반 값, 확장 보드 논리부(CAN, IMU, GNSS, 레벨 변환기)의 값은 비슷한 부품의 흔한 값을 넣었고 확인 필요입니다. 카메라는 한 대에 일반 1.5W, 최대 3W로 가정했습니다. 역직렬화 보드의 PoC는 한 줄에 최대 12W까지 줄 수 있으므로 [V2], 이 값은 회로 한계이지 카메라 소비 전력이 아닙니다. 실제 카메라를 고른 뒤 다시 계산해야 합니다.

입력 전류는 다음과 같이 계산했습니다. 15V 뒤의 변환 효율(베이스보드의 레귤레이터와 확장 보드의 3.3V 강압)을 90%로 가정하고, 절연 DC-DC 모듈의 효율은 데이터시트의 전부하 값 92%를 씁니다 [V6]. 일반 부하 42W는 15V 쪽에서 약 46.7W, 차량 입력에서 약 50.7W가 되고, 이때 12V 차량의 입력 전류는 약 4.2A입니다(추정). 낮은 입력 전압에서의 모듈 효율은 데이터시트에 없어 확인 필요입니다.

최대 부하 77W는 15V 쪽에서 약 85.6W가 되어 DC-DC 모듈의 정격 60W [V6]를 넘습니다. 모든 부하가 동시에 최대가 될 가능성은 낮지만, 카메라 8대의 PoC까지 이 모듈에서 받으면 여유가 없습니다. 역직렬화 보드에는 자체 DC 전원 커넥터가 있으므로 [V2] 카메라 전원은 그쪽에 따로 넣는 편이 안전합니다. 그 커넥터의 입력 전압 범위는 확인 필요입니다. 모듈이 정격 60W를 낼 때 낮은 입력에서의 효율을 90%로 잡으면 입력은 약 66.7W이고, 입력 전류는 12V에서 약 5.6A, 시동 걸 때처럼 9V까지 떨어지면 약 7.4A입니다(추정).

확장 보드의 퓨즈 F1은 Littelfuse 0452012.MRL(NANO2 Slo-Blo, 12A, 75V DC)입니다 [V20][V21]. 이 계열 데이터시트는 연속 사용 때 정격의 75%까지 쓰도록 권하며, 12A x 0.75 = 9A는 9V 입력 때의 7.4A보다 큽니다 [V21]. 데이터시트 본문에 적힌 차단 정격 가운데 가장 큰 값은 75V DC에서 100A여서, 이 퓨즈만으로 배터리 단락 전류를 끊는다고 볼 수 없습니다 [V21]. 그래서 배선의 배터리 쪽에 차량용 블레이드 퓨즈를 따로 넣어야 합니다. 그 정격(예를 들어 15A, 32V)은 전선 굵기에 맞춰 정해야 하며 확인 필요입니다. 차단 정격이 어느 전류 행에 해당하는지, 온도에 따른 정격 저하, 패드 도면도 데이터시트 그림으로 확인 필요입니다.

DC-DC 모듈의 온도도 출력의 한계입니다. 데이터시트에는 방열판이 없을 때 케이스와 공기 사이 열저항 10.8K/W, 케이스 최대 105°C, 자연 대류에서 50°C 위로 1K마다 출력 2.5% 감액이 나와 있습니다 [V6]. 60W에서 모듈 손실은 약 5.2W(60 / 0.92 - 60)이므로, 방열판 없이 60W를 낼 수 있는 것은 주변 온도 약 50°C까지이고 60°C에서는 약 45W입니다(추정). 일반 부하의 15V 쪽 46.7W는 60°C에서의 한계 약 45W를 이미 넘으므로, 차 안 온도가 50°C를 넘을 수 있는 자리에 두려면 방열판이나 금속 케이스 벽으로 열을 빼는 열전도 패드가 필요합니다. 데이터시트 개정판에 나온 방열판 가운데 열저항이 가장 낮은 것은 높이 0.8인치인 TEN-HS10의 5.7K/W이고 [V33], 이 값으로는 60°C 주변 온도, 60W에서 케이스가 약 90°C로 추정됩니다. 구판에 나온 TEN-HS1(10.3K/W)로는 약 114°C가 되어 한도를 넘습니다 [V6]. TEN-HS10은 손 조립 목록에 선택 품목 HW4로 들어 있고 [V20], 바로 살 수 있는지와 방열판을 달았을 때의 감액은 확인 필요입니다.

시동을 끈 뒤에도 정리할 시간이 필요하므로 확장 보드의 입력은 상시 전원(배터리)에서 받고, 시동 신호는 감지용으로만 씁니다. 이것은 [차량 전원과 자동 시작 문서](vehicle_power_and_autostart.md) 3.3절의 원칙과 같습니다. 시동이 꺼진 상태에서 확장 보드가 배터리에서 끌어가는 대기 전류는 약 3mA, 하루 약 0.07Ah로 추정합니다. Traco 모듈이 원격으로 꺼져 있을 때의 입력 전류 3.0mA [V6]가 거의 전부이고, R1(220kΩ)과 12V 제너 D3을 지나는 전류는 입력 14V 이하에서 0.02mA보다 작습니다 [V20]. LM74700-Q1의 소비 전류는 넣지 않아 확인 필요입니다.

## 7. J11 신호 배정

| 용도 | J11 핀 | 확장 보드 연결 |
|---|---|---|
| PCIe x2 데이터 | 3, 5, 6, 8, 9, 11, 12, 14 | M.2 소켓 J3 |
| PCIe 클럭, 리셋, CLKREQ | 15, 17, 27, 29 | M.2 소켓 J3 |
| USB 3, USB 2 | 21, 23, 24, 26, 41, 43 | USB-A J5 |
| CAN | 68 RX, 70 TX | TCAN1044AV |
| SPI1과 인터럽트 | 52, 54, 56, 58, 31 | U61, U81 거쳐 MCP2518FD |
| SPI0과 인터럽트 | 51, 53, 55, 57, 59, 33, 42 | BMI088 |
| UART1과 PPS | 39, 44, 40 | U81 거쳐 MAX-M10S |
| 레벨 변환기 켜기 | 46 | U61, U81의 OE |
| 시동 감지, 전원 유지 | 35, 36 | 전원 제어 회로 |
| 전원 | 67, 69 (3V3), 77, 79 (5V) | 논리부, 1.8V LDO, USB 전원 |

핀 배정의 기준은 [design.py](../hardware/vehicle_expansion/scripts/design.py)의 `J11_MAP`이고, 핀 이름은 베이스보드 설계 파일에서 읽었습니다 [V1][V20]. 나머지 GND 핀은 모두 GND에 잇습니다.

PCIe는 베이스보드의 두 번째 PCIe(PCIE2) 2레인을 씁니다. Jetson 쪽 송신(PCIE2_TX)은 M.2 카드의 수신 핀으로, Jetson 쪽 수신(PCIE2_RX)은 카드의 송신 핀으로 갑니다. Jetson 송신 쪽의 AC 결합 커패시터는 베이스보드에 이미 있고 카드 송신 쪽 커패시터는 카드에 있으므로, 확장 보드에는 넣지 않았습니다. USB 3도 같은 이유로 확장 보드에 커패시터가 없습니다 [V1][V20]. J11 41번과 43번의 USB 2.0은 베이스보드 기본 조립에서는 이어져 있지 않아 8장의 조립 변경이 필요합니다 [V1].

GPIO는 다음과 같이 씁니다. GPIO09(35번)는 시동 감지 입력이고 시동이 켜지면 낮아집니다. GPIO13(36번)은 전원 유지 출력, GPIO01(31번)은 MCP2518FD 인터럽트, GPIO07(33번)과 GPIO11(42번)은 BMI088의 가속도와 자이로 인터럽트, GPIO12(40번)는 GNSS의 PPS입니다. PPS는 카메라와 IMU의 시각을 맞추는 데 씁니다. BMI088은 SPI0의 CS0을 가속도계에, CS1을 자이로에 씁니다. GNSS 모듈의 송신은 J11 39번(UART1_RXD)으로, 수신은 44번(UART1_TXD)에서 받습니다 [V20]. I2S0_SCLK(46번)는 레벨 변환기를 켜는 출력으로 씁니다.

쓰지 않는 핀은 세 번째 PCIe(18, 20, 30, 32), 34번, I2S(45, 47, 48), I2C(63~66), SPI1_CS1(60), 1V8(73), 3V3_STDB(74), VCC(78, 80)입니다. 이 핀들은 확장 보드에서 연결하지 않았습니다 [V20].

J11의 GPIO, SPI, UART 신호는 베이스보드에서 330옴 직렬 저항만 거쳐 모듈로 가므로 [V1], 모듈 핀의 전압인 1.8V CMOS 레벨 그대로입니다 [V24]. CAN의 TXD와 RXD, PCIe 리셋과 CLKREQ는 3.3V 핀이어서 CAN 트랜시버의 VIO를 3.3V에 잇습니다 [V20][V24]. 베이스보드에서는 J11 73번 1V8 핀으로 가는 0옴 저항 R234가 실장되지 않아 이 핀이 비어 있으므로 [V1], 확장 보드가 J11 3V3에서 LDO U4(XC6206P182MR)로 1.8V를 따로 만듭니다 [V20]. 이 1.8V는 BMI088의 VDDIO, 레벨 변환기의 A쪽, 1.8V 쪽 풀업 저항에 씁니다. BMI088은 VDDIO가 1.8V여서 SPI0과 인터럽트를 바로 잇습니다. 3.3V로 동작하는 MCP2518FD와 입출력 전압이 2.7~3.6V인 MAX-M10S [V29]는 TI SN74AXC4T774 레벨 변환기를 거칩니다 [V22]. U61은 SPI1 4선을, U81은 UART1 송수신, PPS, MCP2518FD 인터럽트를 맡습니다 [V20].

레벨 변환기는 기본으로 꺼져 있습니다. 두 변환기의 OE(낮을 때 켜짐)를 R63 4.7k가 1.8V로 당겨 두므로 출력은 고임피던스이고, 소프트웨어가 J11 46번(I2S0_SCLK, PH.07, GPIO 줄 번호 50)을 낮게 내려야 SPI1, UART1, PPS, MCP2518FD 인터럽트가 이어집니다 [V20][V25]. 이 4.7k가 패드 내부의 기본 풀다운을 이기는지는 내부 풀 저항 값을 찾지 못해 확인 필요입니다. NVIDIA 기준 MB1 pinmux는 SPI 패드를 GPIO 모드로 두고 GPIO09를 출력 low로 잡으므로 [V30], SPI0과 SPI1 핀(SoC 패드 이름으로는 SPI1과 SPI3)을 SFIO로, GPIO09를 입력으로 바꾼 pinmux를 넣은 다음 46번을 내려야 합니다. Antmicro BSP에서 SPI가 바로 동작하는지는 확인 필요입니다.

J11의 3V3와 5V는 모듈이 SYS_RESET*을 풀어야 켜지므로 [V1], 1.8V와 레벨 변환기도 모듈이 켜진 뒤에만 전원을 받습니다. M.2용 3.3V 강압 U3의 EN(R34 100k 경유)과 USB VBUS 스위치의 EN도 J11 3V3를 따르므로, 모듈이 리셋 상태일 때 M.2 카드와 USB VBUS는 꺼져 있습니다 [V20]. NVIDIA 설계 지침은 모듈이 꺼질 때 캐리어의 전원이 정해진 시간 안에 내려가야 한다고 정하고 있어 [V23], 1.8V에는 1k 방전 저항 R9를 두었습니다 [V20]. 3V3, 1V8, 3V3_M2가 실제로 그 시간 안에 내려가는지는 확인 필요입니다. J11 3V3와 5V 핀에서 꺼낼 수 있는 전류는 커넥터 접점 정격을 확인하지 못해 각각 2A 이하로 잡았습니다(확인 필요). 5V에는 CAN 트랜시버 2개와 USB 전류 제한 1.45A가 걸립니다 [V20].

확장 보드 안의 전원 제어는 이렇게 동작합니다. DC-DC 모듈의 Remote 핀은 열려 있거나 3~12V이면 켜지고, 0~1.2V이거나 -Vin에 붙이면 꺼집니다 [V6]. 확장 보드는 기본으로 R1과 Q2가 Remote를 낮게 당겨 두고, 시동 신호(J1 3번)가 높거나 Jetson이 GPIO13(PWR_HOLD)을 높게 내면 이를 풀어 모듈을 켭니다 [V20]. 시동을 끄면 Jetson이 녹화 세그먼트를 닫고 종료를 마칠 때까지 전원 유지 신호를 냈다가 놓고, 그때 모듈이 꺼집니다. Jetson이 꺼져 있으면 GPIO에 전원이 없으므로, 시동 신호가 없을 때는 꺼진 상태가 기본이 되게 했습니다 [V20]. 소프트웨어 쪽의 종료 처리는 이미 있는 `deploy/systemd/`와 ACC 신호 처리를 Jetson용으로 옮겨 씁니다([차량 전원과 자동 시작 문서](vehicle_power_and_autostart.md)). 전원 유지 신호를 내는 부분은 저장소에 아직 없어 따로 만들어야 합니다([14 문서](14_board_order_and_bringup.md) 10장).

차량 커넥터 J1은 Molex Micro-Fit 2x5이고, 배터리 입력 2핀, GND 3핀, 시동 신호, CAN0과 CAN1의 H와 L을 담습니다 [V20]. 각 CAN 버스에는 ESD 다이오드 PESD2CANFD24LT-QR과 종단 회로가 있습니다. 기본은 종단 없음으로, 납땜 점퍼 JP0(CAN0)과 JP1(CAN1)이 열려 있고 분할 종단 커패시터 C42와 C52(4.7nF)는 달지 않습니다. 버스 끝에 놓일 때는 점퍼를 닫아 60.4옴 2개, 합계 120.8옴을 넣고, 분할 종단이 필요하면 같은 버스의 커패시터를 손으로 더합니다. 점퍼가 열린 채로 커패시터만 달면 CANL에 60.4옴과 4.7nF가 GND로 걸리므로 그렇게 하지 않습니다 [V20].

확장 보드의 주요 부품은 아래와 같습니다. LCSC 번호와 재고는 판매 페이지 기준이고 바뀔 수 있습니다.

| 부품 | 역할 | LCSC 번호 |
|---|---|---|
| ERM8-040-05.0-L-DV-K-TR | J11 플러그 | C7184767 [V17] |
| TE 1-2199230-6 | M.2 M-key 소켓 | C4710843 [V18] |
| Littelfuse 0452012.MRL | 퓨즈 12A 75V DC | C151123 [V21][V26] |
| SMBJ33CA, SMCJ33A | 입력 TVS | C83325, C332239 [V26] |
| LM74700-Q1 | 역접속 보호 | C2941042 [V8] |
| Traco TEN 60-2413WIN | 절연 DC-DC 15V 60W | 없음 [V6] |
| LMR33630ADDAR | NPU용 3.3V 3A 강압 | C841384 [V16][V26] |
| XC6206P182MR | 1.8V LDO | C347373 [V26] |
| SN74AXC4T774PWR (2개) | 레벨 변환기 | C1849453 [V22][V26] |
| TCAN1044AV-Q1 (2개) | CAN FD 트랜시버 | C3234993 [V9] |
| MCP2518FD | SPI CAN FD 컨트롤러 | C626758 [V10] |
| BMI088 | IMU | C194919 [V11] |
| MAX-M10S | GNSS | C4153167 [V12] |
| AP22615A | USB 전원 스위치 | C2680357 [V13] |
| TPD4E05U06 | USB ESD 보호 | C138714 [V14] |

입력 보호는 퓨즈 F1, 양방향 TVS D1(SMBJ33CA), LM74700-Q1과 60V N채널 MOSFET Q1(IPD50N06S4L-12-VB)으로 만든 역접속 보호, 단방향 TVS D2(SMCJ33A, 1.5kW, VRWM 33V, 항복 36.7V 이상, 28A에서 클램프 53.3V), 100µF 63V 전해 커패시터 순서이고, 그 뒤에 DC-DC 모듈이 옵니다 [V20]. DC-DC 모듈 U2는 Traco TEN 60-2413WIN으로 입력 9~36V, 출력 15V 4A, 입력 서지 50V 1초, 절연 1.5kVDC 60초입니다 [V6]. LCSC에 없어 따로 사서 손으로 납땜합니다. 두 번째 공급원 후보는 XP Power JTL6024S15이고, 같은 구멍에 들어가는지는 도면으로 확인 필요입니다 [V7][V20].

확장 보드의 동작 입력 범위는 9~32V이고 12V 승용차만 대상으로 합니다 [V20]. 배터리 역접속, 12V 차에 24V로 점프 시동을 거는 경우, 차량 쪽에서 억제된 부하 덤프(35V 이하)는 이 보호 회로가 맡습니다. 억제되지 않은 부하 덤프(ISO 16750-2 시험 A)와 24V 계통 차량, 약 8~9V 아래로 떨어지는 냉간 시동은 맡지 못합니다(9장).

MCP2518FD에는 40MHz 발진기(YXC OT252040MJBA4SL)를 붙이며, 이 부품의 3.3V 품번이 맞는지는 확인 필요입니다 [V20]. GNSS 안테나는 U.FL 커넥터로 받고, 능동 안테나용 바이어스 전원을 47옴과 47nH를 거쳐 넣습니다 [V20]. 47옴은 안테나가 단락되면 약 68mA를 흘리므로, 안테나를 고른 뒤 MAX-M10S의 안테나 전원 한도와 맞는지 확인 필요입니다 [V29].

## 8. 기구 구성

확장 보드는 베이스보드 위에 10mm 간격으로 얹고, 베이스보드 바깥으로 길게 뻗는 형태입니다. ERF8 소켓에 ERM8 플러그의 -05.0 높이를 맞추면 두 보드 사이가 10.00mm가 됩니다 [V5]. 피치는 0.8mm입니다 [V5]. 플러그는 확장 보드의 아랫면에 있습니다.

베이스보드는 120 x 60mm이고 J11은 베이스보드 윗면의 오른쪽 끝에 있습니다 [V1]. 확장 보드는 122 x 60mm로, 베이스보드와 세로 방향을 맞춰 J11 위에서 시작해 바깥쪽으로 이어집니다. 베이스보드와 같은 좌표로 x 131mm부터 253mm까지, y 68.75mm부터 128.75mm까지입니다. 왼쪽 위 모서리는 1.5 x 23.75mm만큼 잘라 내어, y 92.5mm보다 위쪽에서는 가장자리가 x 132.5mm에 있습니다. 이 홈은 베이스보드의 모듈 소켓(J15) 걸쇠 위를 비우기 위한 것이고, 실제 베이스보드에서 걸쇠를 닫고 열었을 때와 모듈 방열판에 닿지 않는지는 재지 않아 확인 필요입니다. 홈 안쪽 모서리에 남는 밀링 반경도 확인 필요입니다. 두 보드를 이은 전체 길이는 약 223mm입니다(추정, 29.75mm에서 253mm까지) [V1][V20].

고정 구멍은 M2.5용 4개(H1~H4, 지름 2.9mm 도금 구멍, 5.0mm 패드, GND 연결)입니다 [V20]. H1과 H2는 베이스보드의 H5, H3와 같은 자리에 있고, 그 아래에는 베이스보드의 6.5mm SMT 스페이서(Würth 9774065151R)가 있습니다 [V1][V27]. 두 보드는 몸통 10.0mm(ERM8과 ERF8이 맞물린 높이), 수나사 6mm 이하인 M2.5 암수 스페이서 2개와 M2.5 x 5 나사 2개로 묶습니다. 베이스보드 스페이서의 나사 구멍이 윗면에서 쓸 수 있게 뚫려 있는지는 설계 파일에 없어 확인 필요입니다. H3와 H4는 베이스보드 가장자리에서 약 98mm 바깥에 있으므로, 베이스보드 스페이서가 서 있는 면보다 18.1mm(6.5 + 1.62 + 10.0) 높은 차체 쪽 받침에 고정합니다. 이 고정 부품은 손 조립 목록에 HW1~HW3로 들어 있습니다 [V20]. 커넥터 피치가 0.8mm이므로 먼 쪽을 받치지 않은 채 차에서 쓰면 안 됩니다. 고정 구멍이 GND에 이어져 있으므로 차체를 그 자리에서 GND에 붙여도 되는지도 정해야 합니다.

M.2 카드는 확장 보드 윗면에서 베이스보드 반대쪽으로 눕혀 꽂습니다. 소켓은 높이 4.2mm인 TE 1-2199230-6이고, 카드 끝은 손으로 납땜하는 높이 2.5mm의 M2 SMT 스페이서(Würth 9774025243R)로 고정합니다 [V18][V20][V27]. 차량 커넥터 J1은 확장 보드 먼 쪽 끝(x 253mm 쪽)에 있고, USB-A J5와 15V 출력 커넥터 J2는 베이스보드에 가까운 쪽의 긴 가장자리(y 128.75mm)에, GNSS U.FL J4는 GNSS 모듈 옆 보드 안쪽에 있습니다 [V20]. 15V는 J2에서 1:1 케이블로 베이스보드 J12에 넣습니다. J2는 1번이 +15V, 2번이 GND이고, J12는 1번이 +입니다. J12를 윗면이 위로, 꽂는 입구가 자기 쪽을 보게 두면 오른쪽 접점이 +입니다 [V1][V20]. 회로를 분석하면 J12에는 역접속 보호가 없으므로 전원을 넣기 전에 테스터로 극성을 확인합니다 [V1]. GMSL 역직렬화 보드는 베이스보드 아랫면의 CSI 커넥터 J7과 J8에 FFC 케이블로 잇습니다 [V1]. 케이스, 방열 경로, 차 안에서 놓을 자리(지금 파이처럼 조수석 아래 바닥)는 아직 정하지 않았습니다.

확장 보드는 4층 기판(JLCPCB JLC04161H-7628 적층)으로 설계합니다 [V15]. 설계 데이터는 [hardware/vehicle_expansion](../hardware/vehicle_expansion/)에 있고, 부품과 연결의 기준 파일은 [design.py](../hardware/vehicle_expansion/scripts/design.py)입니다. 보드의 구성, 검사 상태, 제작 파일을 다시 만드는 순서는 [보드 설명서](../hardware/vehicle_expansion/README.md)에, 주문 전 확인과 첫 시동 순서는 [14 문서](14_board_order_and_bringup.md)에 있습니다.

손으로 납땜하는 부품은 DC-DC 모듈 U2, 차량 커넥터 J1, 15V 커넥터 J2, USB-A J5, M.2 고정용 SMT 스페이서 하나입니다. 스페이서는 2280 카드면 H6, 2242 카드면 H5 하나만 달고 둘을 함께 달지 않습니다. H5를 달면 2280 카드 가운데 아래에 닿기 때문입니다. 이 목록과 고정 부품 HW1~HW4는 [fab/bom_hand_assembly.csv](../hardware/vehicle_expansion/fab/bom_hand_assembly.csv)에 있습니다 [V20]. J5(Molex 48393-0003)는 LCSC 번호가 없어 다른 유통사에서 사야 합니다. 핀 길이가 1.10mm여서 1.6mm 기판에서는 핀이 구멍 밖으로 나오지 않으므로, 구멍 안을 땜납으로 채워 납땜할 수 있는지 확인 필요입니다 [V31]. J11 플러그 P1과 커패시터 C53, C54는 아랫면 부품이어서 양면 조립으로 주문해야 하고, P1은 LCSC 재고가 적은 부품이어서 주문할 때 수량을 확인해야 합니다 [V17][V20]. 기판 가장자리 가까이에 SMT 부품이 여러 개 있으므로 JLCPCB 조립은 5mm 가장자리 레일을 붙이거나 패널로 주문합니다 [V20].

베이스보드는 Antmicro 저장소의 커밋 34f0e7f5fbca441191e20ed55d93cf8614e12bed를 그대로 씁니다 [V1]. 8층, 120 x 60mm, KiCad 설계이고 Apache-2.0 라이선스입니다. 이 저장소의 [hardware 워크플로](../.github/workflows/hardware.yml)가 고정한 커밋으로 베이스보드와 GMSL 역직렬화 보드(커밋 43d9aad97bb4ee6b41d31b778ddc4b8d0eceaa63) [V2]의 제작 파일(거버, 드릴, 부품 위치, BOM, 회로도, DRC와 ERC 보고서)을 만들고, 확장 보드도 다시 검사합니다. 검사 상태는 [보드 설명서](../hardware/vehicle_expansion/README.md)를 봅니다.

베이스보드를 확장 보드와 함께 쓰려면 조립을 아래처럼 바꿔야 합니다. 부품 위치와 근거는 베이스보드 설계 파일에서 읽은 것입니다 [V1].

- 필수: R134와 R141(아랫면, 0옴 0402)을 답니다. 기본 조립에서는 빠져 있어 J11 41번과 43번의 USB 2.0이 모듈과 이어지지 않습니다.
- 필수: 입력 FET Q15(SSM3J332R)는 게이트와 소스 사이 정격이 ±12V인데 [V28], 베이스보드의 입력 회로에서는 부하 전류가 크거나 전원을 넣는 순간에 이 전압이 입력 전압 가까이 올라갑니다 [V1]. 15V를 넣기 전에 10V 제너 다이오드를 캐소드가 Q15의 소스(2번 핀), 애노드가 게이트(1번 핀)에 가도록 달고, 달기 전의 값은 입력을 12V보다 낮춰서 잽니다. 순서는 [14 문서](14_board_order_and_bringup.md) 5.4절에 있습니다. 회로 분석이며 측정 전이어서 확인 필요입니다.
- 권장: R52와 R20(윗면)을 떼어 USB 2.0이 M.2 key E 슬롯으로 갈라지지 않게 합니다. 떼면 key E 카드는 USB를 쓰지 못합니다.
- 권장: R248(윗면)을 떼어 J11 78번과 80번에 걸린 입력 전압(15V)을 끊습니다. 이 줄의 C115는 10V 정격 부품으로 보이며 확인 필요입니다.
- 설정: 슬라이드 스위치 SW1을 1-2(AUTO)에 둡니다. 그래야 시동이 켜졌을 때 버튼을 누르지 않아도 Jetson이 켜집니다. 어느 쪽으로 밀어야 1-2인지는 확인 필요입니다.

R234, R120, R121은 확장 보드가 쓰지 않으므로 달지 않습니다 [V1].

## 9. 한계와 위험

가장 큰 위험은 고속 신호입니다. 확장 보드는 PCIe 2레인과 USB 3을 커넥터 하나와 비아를 거쳐 M.2 소켓과 USB-A까지 끌고 가는데, 신호 무결성 해석(SI 시뮬레이션)을 하지 않았습니다. 차동 임피던스를 맞추는 선폭은 PCIe 0.28mm 폭에 0.16mm 간격(목표 85옴), USB 3 0.25mm 폭에 0.16mm 간격(목표 90옴)입니다. JLCPCB가 임피던스 계산기의 계산 조건으로 공개한 구리와 솔더 마스크 치수를 넣은 저장소의 2차원 전계 계산으로는, 쌍의 두 선이 0.16mm 간격으로 나란한 구간에서 PCIe 83.6~86.1옴, USB 3 87.4~90.0옴입니다([fab/impedance.txt](../hardware/vehicle_expansion/fab/impedance.txt)) [V15][V32]. 낮은 값은 선 옆 0.2mm에 같은 층 접지면이 있는 구간, 높은 값은 접지면이 없는 구간의 값입니다. 길이 맞춤 굴곡, 모서리, 커넥터 쪽 끝에서는 두 선이 더 벌어지고, 그런 구간이 쌍마다 패드 밖 선 길이의 19~61%입니다. 이 구간을 넣어 길이로 가중한 추정값은 PCIe 86~92옴, USB 90~95옴이고(USB는 USB 2.0 쌍까지 넣은 범위), 가장자리마다 0.01mm의 식각 편차를 넣으면 PCIe 81~97옴, USB 84~101옴입니다([fab/pair_geometry.txt](../hardware/vehicle_expansion/fab/pair_geometry.txt)). 2차원 단면 계산에서 나온 추정이고 제조사 값도 측정값도 아니므로 JLCPCB 임피던스 계산기와 실측으로 확인해야 합니다. 고속 쌍에는 90도로 꺾이는 모서리가 있고, 다른 신호의 구리가 0.12~0.19mm까지 다가온 곳도 있습니다([보드 설명서](../hardware/vehicle_expansion/README.md) 8장). 링크 속도가 설계보다 낮게 잡히거나 장치가 아예 인식되지 않을 수 있습니다. 확장 보드 위의 차동 쌍 길이는 PCIe 6.8~37.0mm, USB 3 35.9mm와 39.2mm이고 쌍마다 비아는 한 쌍입니다([fab/hs_lengths.txt](../hardware/vehicle_expansion/fab/hs_lengths.txt)). 여기에 베이스보드 쪽 길이를 더한 값이 NVIDIA 설계 지침의 길이 한도 안에 드는지는, 지침의 어느 한도 표를 적용할지와 함께 확인 필요입니다 [V1][V23]. 실제 카드로 링크 속도와 오류 횟수를 확인해야 합니다.

ERM8 플러그의 랜드 패턴은 Samtec ERM8 풋프린트 도면 본문의 치수(패드 바깥 4.90mm)와 Antmicro, KiCad의 ERM8 풋프린트에 맞춰 두 열을 ±1.90mm에 두었고, 정렬 구멍과 핀 1 방향은 베이스보드 ERF8 소켓의 좌표에 맞췄습니다 [V5][V20]. 도면 그림으로는 대조하지 않았으므로 패드 크기와 정렬 구멍은 확인 필요입니다. 플러그는 LCSC 재고가 적어 [V17] 공급도 불안합니다.

차량 전원 쪽에도 한계가 있습니다. 이 보드는 12V 승용차만 대상으로 하며, 24V 계통에서는 점프 시동과 부하 덤프 전압이 TVS의 33V를 넘으므로 쓸 수 없습니다 [V20]. 억제되지 않은 부하 덤프(ISO 16750-2 시험 A)는 1.5kW TVS로 감당할 수 없고, DC-DC 모듈은 50V를 1초까지만 견딥니다 [V6]. 그런 환경에서 쓰려면 SM8S급 TVS [V19]나 서지 차단 회로를 더해야 합니다. 시동을 걸 때 입력이 약 8V 아래로 떨어지면 모듈이 저전압 차단(7~8.8V, 표준 8V)으로 꺼지고 [V6][V33], 입력 커패시터 약 120µF로는 65W에서 약 74µs만 버티므로(추정) Jetson은 예고 없이 전원을 잃습니다. 그래서 루트 파일 시스템을 읽기 전용이나 저널링 방식으로 두고, 시동이 걸린 뒤 부팅하는 쪽으로 운용합니다. DC-DC 모듈의 온도 한계는 6장에 적었습니다.

데이터시트 그림과 대조되지 않은 핀 배치와 풋프린트가 남아 있습니다. 가장 위험한 것은 DC-DC 모듈 U2입니다. 구멍 배치는 데이터시트 본문의 치수와 제3자 풋프린트에 맞지만, 출력 쪽 두 구멍 가운데 어느 것이 +Vout이고 어느 것이 Trim인지는 Traco 도면의 아래에서 본 그림이나 실물 모듈을 1:1 인쇄물에 대 보는 것으로 확인해야 합니다 [V6][V20]. 그 밖에 M.2 카드가 앉는 높이, 40MHz 발진기의 핀 배치, 인덕터 L1의 랜드, J5의 납땜 방법이 확인 필요입니다.

베이스보드 쪽 위험도 있습니다. 15V 입력에서 Q15의 게이트 전압이 정격을 넘을 수 있고, H1과 H2를 받칠 베이스보드 스페이서의 나사 구멍과 모듈 소켓 걸쇠와의 간격은 실물에서 재야 합니다(8장). 베이스보드를 USB-C 전원이나 PoE로 켤 때 15V 케이블이 J12에 꽂혀 있고 확장 보드의 U2가 꺼져 있으면 입력 회로의 트랜지스터 쌍 Q13에 정격을 넘는 역전압이 걸립니다 [V1]. 그래서 베이스보드에는 전원을 한 가지만 연결합니다. USB-C나 PoE로 켤 때는 케이블을 J12에서 먼저 뽑고, 케이블을 꽂고 쓰는 동안에는 USB-C 충전기나 전원을 내보내는 USB-C 장치(충전 기능이 있는 모니터나 도킹 스테이션 등), PoE를 연결하지 않습니다. 회로도에서 읽은 내용이고 정격과 근거는 [14 문서](14_board_order_and_bringup.md) 9.3절에 있습니다(확인 필요). M.2용 3.3V 강압부는 입력 대용량 커패시터가 비아를 거쳐 이어져 있어, 3A에서 3V3_M2 리플과 L1 온도를 재 봐야 합니다 [V20].

이런 이유로 첫 제작품은 그대로 동작하지 않을 수 있다고 보고 계획을 세웁니다. 시제품을 5장 정도 주문해 전원부, 저속 신호, PCIe, USB 3 순서로 하나씩 살려 보는 것을 권합니다. 주문 전에 회로도와 기판을 고속 디지털과 차량 전원을 다뤄 본 사람에게 검토받는 것이 좋습니다. 주문 전 확인 항목과 첫 시동 순서는 [14 문서](14_board_order_and_bringup.md)에 있습니다.

## 10. 확인이 필요한 항목

- Orin NX 16GB의 TOPS 조건, 메모리 대역폭, 전력 모드, DLA 개수, PCIe 레인 배정(모듈 데이터시트로)
- Turing RK1이 Antmicro 베이스보드에서 동작하는지
- 베이스보드 CSI 커넥터별 레인 수, 카메라 8대를 가상 채널로 받을 수 있는지, Orin NX ISP의 처리량
- GMSL 카메라의 센서 드라이버, 카메라 한 대의 소비 전력, 역직렬화 보드 DC 입력의 전압 범위
- 베이스보드 M.2 key E의 레인 수와 Hailo-8 A+E key 제품으로 NPU를 하나 더 쓸 수 있는지
- Jetson 내장 CAN과 MCP2518FD의 듣기 전용 모드, MAX-M10S가 받는 대역 수
- J11 3V3와 5V 핀의 허용 전류(ERF8, ERM8 접점 정격), 46번 패드의 내부 풀다운과 R63 4.7k의 관계
- 레벨 변환기와 1.8V를 쓰는 pinmux(SPI0, SPI1 핀을 SFIO로, GPIO09를 입력으로)와 Antmicro BSP에서의 SPI 동작
- 모듈이 꺼질 때 3V3, 1V8, 3V3_M2가 내려가는 시간
- DC-DC 모듈 U2의 핀 기능(+Vout과 Trim 구멍), Traco 도면 또는 실물 모듈로
- 베이스보드 Q15의 게이트 전압(제너를 달기 전에는 12V보다 낮은 입력에서, 달고 난 뒤에는 15V에서 잽니다)
- 15V 케이블을 꽂은 채 베이스보드를 USB-C나 PoE로 켜면 Q13에 걸리는 역전압(회로 해석과 Antmicro 문의로 확인하고, 이 상태를 실제로 만들어 재지 않습니다)
- 베이스보드 스페이서 나사 구멍을 윗면에서 쓸 수 있는지, H3와 H4를 받칠 18.1mm 받침
- 모듈 소켓 걸쇠와 방열판이 홈 가장자리(x 132.5mm, x 131.0mm)에 닿지 않는지, 홈 모서리의 밀링 반경
- DC-DC 모듈의 감액 곡선과 낮은 입력 전압에서의 효율, 케이스 안의 실제 온도
- 퓨즈 F1의 DC 차단 정격과 온도 정격 저하, 패드 도면, 배선에 넣을 블레이드 퓨즈 정격
- D1(SMBJ33CA)의 재고와 데이터시트, Q1이 60V 부품이어도 되는지
- M.2용 3.3V 강압부의 리플과 L1 온도, L1 랜드
- 실제 카드에서 PCIe 링크 속도와 오류 횟수, 차동 쌍 길이 한도의 적용 표
- J5(Molex 48393-0003)의 공급 상태와 1.6mm 기판에서의 납땜 방법
- 베이스보드 SW1을 1-2(AUTO)로 두는 방향
- GNSS 안테나 선택과 바이어스 전류, U2와 M.2 카드가 동작할 때의 수신 감도, 0.30mm RF 선로의 임피던스
- 40MHz 발진기의 3.3V 품번과 핀 배치, M.2 카드 높이와 TE 1-2199230-6 랜드
- ERM8 플러그의 랜드 패턴과 정렬 구멍
- 차동 선폭의 임피던스(JLCPCB 계산기), PCIe와 USB 3 신호 무결성
- 시동이 꺼졌을 때의 대기 전류(LM74700-Q1 포함), 냉간 시동 때의 동작
- 실크 인쇄 글자가 읽히는지, 아랫면 부품 C53과 C54의 조립 방향(JLCPCB 미리보기)
- 베이스보드 J12 커넥터 래치 방향(극성은 설계 파일 기준으로 정해짐, 실물에서 테스터로 확인)

## 11. 출처 목록

- V1: [Antmicro Jetson Orin Baseboard, GitHub](https://github.com/antmicro/jetson-orin-baseboard/tree/34f0e7f5fbca441191e20ed55d93cf8614e12bed) (README와 KiCad 설계 파일: DC 입력 9~20V, 권장 전원, J11 핀 이름과 그 뒤의 직렬 저항, 실장하지 않는 부품, J11 전원 핀의 켜짐 조건, J12 극성과 입력 회로, 고정 구멍과 스페이서, SW1, CSI 커넥터, M.2, HDMI와 DP)
- V2: [Antmicro GMSL Deserializer Board, GitHub](https://github.com/antmicro/gmsl-deserializer) (MAX96724, GMSL2 4포트, 4레인 CSI-2 2개, PoC 한 줄 최대 12W, DC 전원 커넥터)
- V3: [NVIDIA Jetson Orin](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/)
- V4: [Turing RK1 RK3588 system-on-module, CNX Software](https://www.cnx-software.com/2023/07/28/turing-rk1-rk3588-system-on-module-for-cluster-boards/)
- V5: [Samtec ERF8 카탈로그](https://suddendocs.samtec.com/catalog_english/erf8.pdf), [Samtec ERM8 카탈로그](https://suddendocs.samtec.com/catalog_english/erm8.pdf), [Samtec ERM8 풋프린트 도면](https://suddendocs.samtec.com/prints/erm8-xxx-xx.x-dv-xxxx-footprint.pdf)
- V6: [Traco Power TEN 60WIN 데이터시트 구판(Rev. August 5. 2013), Farnell 사본](https://www.farnell.com/datasheets/1858123.pdf) (입력 9~36V, Remote 핀 논리, 효율, 서지, 저전압 차단 표준값, 원격 끔 전류, 열저항과 감액, TEN-HS1 방열판), [TEN 60-2413WIN, Octopart](https://octopart.com/part/traco-power/TEN%2060-2413WIN)
- V7: [XP Power JTL60 데이터시트](https://www.xppower.com/storage/portals/0/pdfs/SF_JTL60.pdf)
- V8: [LM74700-Q1 데이터시트, TI](https://www.ti.com/document-viewer/lit/html/SNOSD17G/GUID-09612342-F828-40B4-A5B9-7EFF65A0422F), [LCSC C2941042](https://www.lcsc.com/product-detail/C2941042.html)
- V9: [TCAN1044AVDRQ1, LCSC](https://lcsc.com/product-detail/CAN-Transceivers_Texas-Instruments-TCAN1044AVDRQ1_C3234993.html)
- V10: [MCP2518FDT-E/SL, LCSC](https://www.lcsc.com/product-detail/C626758.html)
- V11: [BMI088, LCSC](https://www.lcsc.com/product-detail/C194919.html)
- V12: [MAX-M10S-00B, LCSC](https://www.lcsc.com/product-detail/C4153167.html)
- V13: [AP22615 데이터시트, Diodes](https://diodes.com/datasheet/download/AP22815_615.pdf), [JLCPCB C2680357](https://jlcpcb.com/partdetail/AP22615AWU-7/C2680357)
- V14: [TPD4E05U06DQAR, JLCPCB](https://jlcpcb.com/partdetail/TPD4E05U06DQAR/C138714)
- V15: [JLCPCB 임피던스와 적층](https://jlcpcb.com/impedance)
- V16: [LMR33630 데이터시트, TI](https://www.ti.com/lit/ds/symlink/lmr33630.pdf)
- V17: [ERM8-040-05.0-L-DV-K-TR, LCSC](https://lcsc.com/product-detail/Board-to-Board-and-Backplane-Connector_Samtec-ERM8-040-05-0-L-DV-K-TR_C7184767.html)
- V18: [TE 1-2199230-6, LCSC C4710843](https://www.lcsc.com/product-detail/C4710843.html)
- V19: [SM8S36CA, LCSC](https://lcsc.com/product-detail/Electrostatic-and-Surge-Protection-TVS-ESD_MDD-Microdiode-Electronics-SM8S36CA_C3719612.html)
- V20: 확장 보드 설계 파일: [design.py](../hardware/vehicle_expansion/scripts/design.py) (부품, MPN, LCSC 번호, 핀, 넷, J11 배정), [vehicle_expansion.kicad_pcb](../hardware/vehicle_expansion/kicad/vehicle_expansion.kicad_pcb) (외곽, 좌표), [fab](../hardware/vehicle_expansion/fab/) (bom.csv, cpl.csv, bom_hand_assembly.csv, hs_lengths.txt), [보드 설명서](../hardware/vehicle_expansion/README.md)
- V21: [Littelfuse 452/454 Series 데이터시트](https://www.mouser.com/datasheet/2/240/Littelfuse_Fuse_452_454_Datasheet_pdf-693330.pdf)
- V22: [SN74AXC4T774 데이터시트, TI](https://www.ti.com/lit/gpn/SN74AXC4T774)
- V23: [NVIDIA Jetson Orin NX Series and Orin Nano Series Design Guide DG-10931-001](https://www.mouser.lt/pdfDocs/Jetson_Orin_NX_Series_and_Orin_Nano_Series_Design_Guide_DG-10931-001_v11.pdf)
- V24: [NVIDIA Jetson Orin NX Series Data Sheet DS-10712-001](https://connecttech.com/pdf/jetson_orin_nx_datasheet.pdf) (핀별 전압)
- V25: [NVIDIA Jetson.GPIO](https://github.com/NVIDIA/jetson-gpio) (`lib/python/Jetson/GPIO/gpio_pin_data.py`, GPIO 줄 번호)
- V26: LCSC 판매 페이지: [C151123](https://www.lcsc.com/product-detail/C151123.html), [C83325](https://www.lcsc.com/product-detail/C83325.html), [C332239](https://www.lcsc.com/product-detail/C332239.html), [C841384](https://www.lcsc.com/product-detail/C841384.html), [C347373](https://www.lcsc.com/product-detail/C347373.html), [C1849453](https://www.lcsc.com/product-detail/C1849453.html)
- V27: [Würth 9774065151R 데이터시트](https://www.we-online.com/components/products/datasheet/9774065151R.pdf), [Würth 9774025243R 데이터시트](https://www.we-online.com/components/products/datasheet/9774025243R.pdf)
- V28: [Toshiba SSM3J332R](https://toshiba.semicon-storage.com/tw/semiconductor/product/mosfets/detail.SSM3J332R.html), [SSM3J332R 데이터시트, Farnell 사본](https://www.farnell.com/datasheets/3622419.pdf) (게이트-소스 정격, 핀 배치)
- V29: [u-blox MAX-M10S 데이터시트 UBX-20035208](https://content.u-blox.com/sites/default/files/MAX-M10S_DataSheet_UBX-20035208.pdf)
- V30: NVIDIA 기준 MB1 pinmux와 GPIO 설정 파일 `tegra234-mb1-bct-pinmux-p3767-dp-a03.dtsi`, `tegra234-mb1-bct-gpio-p3767-dp-a03.dtsi` (제3자 미러: [otischung/jetson_linux_36.4](https://github.com/otischung/jetson_linux_36.4/tree/main/dtsi))
- V31: [Molex 48393-0003 부품 자료, Farnell 사본](https://www.farnell.com/datasheets/2696893.pdf) (핀 꼬리 길이 1.10mm)
- V32: [JLCPCB 임피던스 계산기 사용 안내](https://jlcpcb.com/help/article/user-guide-to-the-jlcpcb-impedance-calculator) (계산에 쓰는 구리와 솔더 마스크 두께, 선 윗변 폭)
- V33: [Traco Power TEN 60WIN 데이터시트 개정판(Rev. August 23, 2022), ChipDip에 올라 있는 사본](https://static.chipdip.ru/lib/376/DOC029376688.pdf) (저전압 차단 범위, 방열판 종류와 열저항)
