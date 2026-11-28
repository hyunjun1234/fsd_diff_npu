# 차량 AI 컴퓨터 설계

이 문서는 이 프로젝트가 차에 싣기 위해 직접 구성하는 차량 AI 컴퓨터의 설계 문서입니다. 테슬라 차량 컴퓨터가 하는 일을 어떤 부품으로 대신하는지, 연산 성능과 전력이 어느 정도인지, 새로 만드는 확장 보드에 무엇이 들어가는지, 무엇이 아직 확인되지 않았는지를 다룹니다.

테슬라 HW3, AI4, AI5의 사양은 [12 문서](12_tesla_vehicle_computer_specs.md)에 있습니다. 이 문서에서 `[H번호]`로 적은 출처는 12 문서의 [출처 목록](12_tesla_vehicle_computer_specs.md#10-출처-목록)을 가리키고, `[V번호]`는 이 문서 끝의 출처 목록을 가리킵니다. "추정"은 이 문서에서 계산하거나 가정한 값이고, 아직 근거를 찾지 못한 내용은 "확인 필요"로 적었습니다.

## 1. 목표와 결론

지금 차에 달린 장비는 라즈베리파이 5에 Hailo-8과 DX-M1을 PCIe Gen3 x1로 하나씩 붙인 구성이고, 기아 카니발에 카메라 5대를 다는 배치까지 정해졌습니다([진행 상황](progress.md)). 이 구성은 CPU가 병목이고([08 문서](08_pi_offload_options.md)), 카메라 입력과 전원 제어를 케이블과 외부 부품으로 이어 붙여야 합니다. 목표는 카메라 입력, 가속기, 차량 전원, CAN, 위치 센서, 녹화 저장 장치를 한 덩어리로 묶은 차량용 컴퓨터를 만드는 것입니다.

결론은 다음과 같습니다. 연산은 NVIDIA Jetson Orin NX 16GB 모듈이 맡고, 이 모듈을 Antmicro의 공개 베이스보드(Jetson Orin Baseboard rev 1.3.4)에 꽂습니다. 카메라는 베이스보드의 50핀 CSI 커넥터 2개에 Antmicro GMSL 역직렬화 보드를 하나씩 달아 최대 8대까지 받습니다. 그 위에 이 프로젝트가 새로 설계하는 차량 확장 보드를 얹어 두 번째 NPU, 9~36V 차량 전원, 시동 감지와 지연 종료, CAN FD 2채널, IMU, GNSS, 블랙박스용 USB 3 포트를 더합니다. 이렇게 하면 테슬라 컴퓨터의 카메라 입력, 녹화, 화면 출력, 전원 제어는 작은 규모로 따라갈 수 있습니다. 반면 3B 주행 모델과 이중화는 재현하지 않습니다. 이 프로젝트는 차를 제어하지 않기 때문입니다([09 문서](09_tesla_3b_1b_models.md) 1장). 확장 보드는 첫 시제품이어서 그대로 동작한다고 보장할 수 없으며, 9장에 위험을 정리했습니다.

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
  BAT["차량 배터리 9~36V"] --> J1["차량 커넥터 J1"]
  IGN["시동 신호 IGN"] --> J1
  subgraph VEB["차량 확장 보드"]
    J1 --> PROT["퓨즈, 역접속 보호, TVS"]
    PROT --> DCDC["절연 DC-DC 15V 60W"]
    DCDC --> BUCK["3.3V 강압"]
    BUCK --> M2["M.2 M-key 두 번째 NPU"]
    CTRL["시동 감지, 전원 유지"] --> DCDC
    CAN0["CAN FD 0 TCAN1044AV"]
    MCP["MCP2518FD"] --> CAN1["CAN FD 1 TCAN1044AV"]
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
  J11 -- "SPI1" --- MCP
  J11 -- "SPI0" --- IMU
  J11 -- "UART, PPS" --- GNSS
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

확장 보드는 베이스보드의 Samtec ERF8 소켓 J11에 ERM8 플러그로 꽂히고, 신호는 모두 이 커넥터로 오갑니다. 전원만은 J11을 거치지 않고, 확장 보드의 15V 출력을 케이블로 베이스보드의 DC 입력 J12에 넣습니다. 베이스보드의 DC 입력 범위는 9~20V이고 Orin NX에는 45W 이상의 전원이 권장됩니다 [V1]. 15V는 이 범위의 가운데에 있습니다. J11의 VCC 핀 78번과 80번은 베이스보드 입력 전원과 이어져 있어, 거꾸로 전원이 흘러드는 일을 막기 위해 확장 보드에서 연결하지 않았습니다 [V20].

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

근거가 있는 값은 다음과 같습니다. Orin NX의 최대 25W는 NVIDIA 페이지의 10~25W에서 가져왔고 [V3], Super 표기 상태에서는 더 올라가므로 확인 필요입니다. 두 번째 NPU의 일반 값은 DX-M1의 2~5W 가운데 위쪽이고, 최대 값은 Hailo-8의 최대 8.25W입니다([02 문서](02_edge_npu_spec_comparison.md) 2장). USB SSD의 최대 값은 확장 보드 전류 제한 스위치 AP22615의 설정 1.45A(ISET 4.7k)에 5V를 곱한 값입니다 [V13][V20]. 확장 보드 논리부는 CAN, IMU, GNSS를 합쳐 3.3V 300mA 이하로 잡은 설계 예산입니다 [V20].

나머지는 가정입니다. Orin NX의 일반 15W, 베이스보드와 NVMe와 팬, 역직렬화 보드, USB SSD의 일반 값은 비슷한 부품의 흔한 값을 넣었고 확인 필요입니다. 카메라는 한 대에 일반 1.5W, 최대 3W로 가정했습니다. 역직렬화 보드의 PoC는 한 줄에 최대 12W까지 줄 수 있으므로 [V2], 이 값은 회로 한계이지 카메라 소비 전력이 아닙니다. 실제 카메라를 고른 뒤 다시 계산해야 합니다.

입력 전류는 다음과 같이 계산했습니다. 15V 뒤의 변환 효율(베이스보드의 레귤레이터와 확장 보드의 3.3V 강압)을 90%로 가정하고, 절연 DC-DC 모듈의 효율은 데이터에 나온 93%를 씁니다 [V6]. 일반 부하 42W는 15V 쪽에서 약 46.7W, 차량 입력에서 약 50.2W가 됩니다. 이때 입력 전류는 12V 차량에서 약 4.2A, 24V 차량에서 약 2.1A입니다(추정).

최대 부하 77W는 15V 쪽에서 약 85.6W가 되어 DC-DC 모듈의 정격 60W [V6]를 넘습니다. 모든 부하가 동시에 최대가 될 가능성은 낮지만, 카메라 8대의 PoC까지 이 모듈에서 받으면 여유가 없습니다. 역직렬화 보드에는 자체 DC 전원 커넥터가 있으므로 [V2] 카메라 전원은 그쪽에 따로 넣는 편이 안전합니다. 그 커넥터의 입력 전압 범위는 확인 필요입니다. 모듈이 정격 60W를 낼 때 입력은 약 64.5W이고, 입력 전류는 12V에서 약 5.4A, 24V에서 약 2.7A, 시동 걸 때처럼 9V까지 떨어지면 약 7.2A입니다(추정). 확장 보드의 퓨즈는 7.5A 지연형으로 잡혀 있어 [V20] 9V 부근에서는 여유가 거의 없습니다. 퓨즈 정격과 부품 번호는 아직 정해지지 않아 확인 필요입니다.

시동을 끈 뒤에도 정리할 시간이 필요하므로 확장 보드의 입력은 상시 전원(배터리)에서 받고, 시동 신호는 감지용으로만 씁니다. 이것은 [차량 전원과 자동 시작 문서](vehicle_power_and_autostart.md) 3.3절의 원칙과 같습니다. 시동이 꺼진 상태에서 확장 보드가 배터리에서 끌어가는 대기 전류는 확인 필요입니다.

## 7. J11 신호 배정

| 용도 | J11 핀 | 확장 보드 연결 |
|---|---|---|
| PCIe x2 데이터 | 3, 5, 6, 8, 9, 11, 12, 14 | M.2 소켓 J3 |
| PCIe 클럭, 리셋, CLKREQ | 15, 17, 27, 29 | M.2 소켓 J3 |
| USB 3, USB 2 | 21, 23, 24, 26, 41, 43 | USB-A J5 |
| CAN | 68 RX, 70 TX | TCAN1044AV |
| SPI1과 인터럽트 | 52, 54, 56, 58, 31 | MCP2518FD |
| SPI0과 인터럽트 | 51, 53, 55, 57, 59, 33, 42 | BMI088 |
| UART1과 PPS | 39, 44, 40 | MAX-M10S |
| 시동 감지, 전원 유지 | 35, 36 | 전원 제어 회로 |
| 전원 | 67, 69 (3V3), 77, 79 (5V) | 논리부, USB 전원 |

핀 배정의 기준은 [design.py](../hardware/vehicle_expansion/scripts/design.py)의 `J11_MAP`이고, 핀 이름은 베이스보드 설계 파일에서 읽었습니다 [V1][V20]. 나머지 GND 핀은 모두 GND에 잇습니다.

PCIe는 베이스보드의 두 번째 PCIe(PCIE2) 2레인을 씁니다. Jetson 쪽 송신(PCIE2_TX)은 M.2 카드의 수신 핀으로, Jetson 쪽 수신(PCIE2_RX)은 카드의 송신 핀으로 갑니다. Jetson 송신 쪽의 AC 결합 커패시터는 베이스보드에 이미 있고 카드 송신 쪽 커패시터는 카드에 있으므로, 확장 보드에는 넣지 않았습니다. USB 3도 같은 이유로 확장 보드에 커패시터가 없습니다 [V20].

GPIO는 다음과 같이 씁니다. GPIO09(35번)는 시동 감지 입력이고 시동이 켜지면 낮아집니다. GPIO13(36번)은 전원 유지 출력, GPIO01(31번)은 MCP2518FD 인터럽트, GPIO07(33번)과 GPIO11(42번)은 BMI088의 가속도와 자이로 인터럽트, GPIO12(40번)는 GNSS의 PPS입니다. PPS는 카메라와 IMU의 시각을 맞추는 데 씁니다. BMI088은 SPI0의 CS0을 가속도계에, CS1을 자이로에 씁니다. GNSS 모듈의 송신은 J11 39번(UART1_RXD)으로, 수신은 44번(UART1_TXD)에서 받습니다 [V20].

쓰지 않는 핀은 세 번째 PCIe(18, 20, 30, 32), 34번, I2S(45~48), I2C(63~66), SPI1_CS1(60), 1V8(73), 3V3_STDB(74), VCC(78, 80)입니다. 이 핀들은 확장 보드에서 연결하지 않았습니다 [V20]. J11의 GPIO, SPI, UART 신호는 베이스보드에서 330옴 직렬 저항만 거쳐 모듈로 가고, 이 신호들의 전압을 3.3V로 보고 설계했으나 NVIDIA 핀 안내서로 확인 필요입니다. J11 3V3와 5V 핀에서 꺼낼 수 있는 전류도 확인 필요입니다.

확장 보드 안의 전원 제어는 이렇게 동작합니다. DC-DC 모듈은 Ctrl 핀이 열려 있으면 켜지고 낮게 당기면 꺼집니다 [V7]. 확장 보드는 기본으로 Ctrl을 낮게 당겨 두고, 시동 신호가 들어오거나 Jetson이 전원 유지 신호를 내면 이를 풀어 모듈을 켭니다. 시동을 끄면 Jetson이 녹화 세그먼트를 닫고 종료를 마칠 때까지 전원 유지 신호를 냈다가 놓고, 그때 모듈이 꺼집니다. Jetson이 꺼져 있으면 GPIO에 전원이 없으므로, 시동 신호가 없을 때는 꺼진 상태가 기본이 되게 했습니다 [V20]. 소프트웨어 쪽의 종료 처리는 이미 있는 `deploy/systemd/`와 ACC 신호 처리를 Jetson용으로 옮겨 씁니다([차량 전원과 자동 시작 문서](vehicle_power_and_autostart.md)).

차량 커넥터 J1은 Molex Micro-Fit 2x5이고, 배터리 입력 2핀, GND 3핀, 시동 신호, CAN0과 CAN1의 H와 L을 담습니다 [V20]. 각 CAN 버스에는 ESD 다이오드와, 납땜 점퍼로 고르는 분할 종단(60옴 2개와 4.7nF)이 있습니다.

확장 보드의 주요 부품은 아래와 같습니다. LCSC 번호와 재고는 판매 페이지 기준이고 바뀔 수 있습니다.

| 부품 | 역할 | LCSC 번호 |
|---|---|---|
| ERM8-040-05.0-L-DV-K-TR | J11 플러그 | C7184767 [V17] |
| TE 1-2199230-5 | M.2 M-key 소켓 | C590854 [V18] |
| LM74700-Q1 | 역접속 보호 | C2941042 [V8] |
| URB2415LD-60WR3 | 절연 DC-DC 15V 60W | C42389623 [V6] |
| LMR33630ADDA | NPU용 3.3V 3A 강압 | 확인 필요 [V16] |
| TCAN1044AV-Q1 (2개) | CAN FD 트랜시버 | C3234993 [V9] |
| MCP2518FD | SPI CAN FD 컨트롤러 | C626758 [V10] |
| BMI088 | IMU | C194919 [V11] |
| MAX-M10S | GNSS | C4153167 [V12] |
| AP22615A | USB 전원 스위치 | C2680357 [V13] |
| TPD4E05U06 | USB ESD 보호 | C138714 [V14] |

입력 보호는 퓨즈, 양방향 TVS SMBJ36CA, LM74700-Q1과 N채널 MOSFET, 단방향 TVS SMBJ33A 순서이고, 그 뒤에 DC-DC 모듈이 옵니다 [V20]. DC-DC 모듈은 입력 9~36V, 출력 15V 4A, 절연 1.6kVrms입니다 [V6]. MCP2518FD에는 40MHz 발진기를 붙입니다. GNSS 안테나는 U.FL 커넥터로 받고, 능동 안테나용 바이어스 전원을 47옴과 47nH를 거쳐 넣습니다 [V20].

## 8. 기구 구성

확장 보드는 베이스보드 위에 10mm 간격으로 얹고, 베이스보드 바깥으로 길게 뻗는 형태입니다. ERF8 소켓에 ERM8 플러그의 -05.0 높이를 맞추면 두 보드 사이가 10.00mm가 됩니다 [V5]. 피치는 0.8mm입니다 [V5]. 플러그는 확장 보드의 아랫면에 있습니다.

베이스보드는 120 x 60mm이고 J11은 베이스보드 윗면의 오른쪽 끝에 있습니다 [V1]. 확장 보드는 122 x 60mm로, 베이스보드와 세로 방향을 맞춰 J11 위에서 시작해 바깥쪽으로 이어집니다. 베이스보드 좌표로 x 131mm부터 253mm까지이고, 왼쪽 끝을 x 130mm보다 오른쪽에 둔 것은 Jetson 모듈의 방열판과 팬을 피하기 위해서입니다. 두 보드를 이은 전체 길이는 약 223mm입니다(추정, 29.75mm에서 253mm까지) [V20].

고정은 M2.5 구멍 4개로 합니다. 2개는 베이스보드의 J11 옆 구멍 2개와 같은 자리에 있어 10mm 스페이서로 두 보드를 묶고, 나머지 2개는 확장 보드 먼 쪽 끝에서 브래킷이나 케이스에 고정합니다 [V20]. 베이스보드에서 멀리 뻗은 쪽이 차량 진동에 흔들리지 않도록 이 먼 쪽 고정을 반드시 해야 합니다.

M.2 카드는 확장 보드 윗면에서 베이스보드 반대쪽으로 눕혀 꽂고, 2242와 2280 길이에 맞는 고정 자리를 둡니다. 차량 커넥터, USB-A, GNSS U.FL은 확장 보드의 먼 쪽 가장자리에 모았습니다. 15V는 확장 보드의 Nano-Fit 커넥터 J2에서 케이블로 베이스보드 J12에 넣고, 이 커넥터의 극성은 확인 필요입니다 [V20]. GMSL 역직렬화 보드는 베이스보드 아랫면의 CSI 커넥터 J7과 J8에 FFC 케이블로 잇습니다 [V1]. 케이스, 방열 경로, 차 안에서 놓을 자리(지금 파이처럼 조수석 아래 바닥)는 아직 정하지 않았습니다.

확장 보드는 4층 기판(JLCPCB JLC04161H-7628 적층)으로 설계합니다 [V15]. 설계 데이터는 [hardware/vehicle_expansion](../hardware/vehicle_expansion/)에 있고, 부품과 연결의 기준 파일은 [design.py](../hardware/vehicle_expansion/scripts/design.py)입니다. 기판 배선과 검사 결과는 [hardware/vehicle_expansion/README.md](../hardware/vehicle_expansion/README.md)에 정리합니다.

베이스보드는 Antmicro 저장소의 커밋 34f0e7f5fbca441191e20ed55d93cf8614e12bed를 그대로 씁니다 [V1]. 8층, 120 x 60mm, KiCad 설계이고 Apache-2.0 라이선스입니다. 이 저장소의 [hardware 워크플로](../.github/workflows/hardware.yml)가 KiCad 9로 거버, 드릴, 부품 위치, BOM, 회로도를 다시 만듭니다. 이때 DRC는 미연결 0개, 오류 1개이고, 오류는 In1.Cu 층 (74.98, 120.10) 위치에서 우선순위가 같은 GND 영역 2개가 겹친 zones_intersect입니다. 같은 넷이라 문제가 없을 가능성이 크지만 확인 필요입니다. ERC 오류는 0개입니다.

## 9. 한계와 위험

가장 큰 위험은 고속 신호입니다. 확장 보드는 PCIe 2레인과 USB 3을 커넥터 하나와 비아를 거쳐 M.2 소켓과 USB-A까지 끌고 가는데, 신호 무결성 해석(SI 시뮬레이션)을 하지 않았습니다. 차동 임피던스를 맞추는 선폭(PCIe 0.29mm 폭에 0.15mm 간격으로 85옴, USB 3 0.26mm 폭에 0.15mm 간격으로 90옴)은 근사식으로 손으로 계산한 값이어서 JLCPCB 임피던스 계산기로 다시 확인해야 합니다 [V15]. 링크 속도가 설계보다 낮게 잡히거나 장치가 아예 인식되지 않을 수 있습니다.

ERM8 플러그의 랜드 패턴은 Samtec 도면을 확인하지 못해 베이스보드에 있는 ERF8 소켓의 패턴을 옮겨 와 좌우로 뒤집은 것입니다. 핀 1끼리 맞물리는 방향은 좌표로 맞췄지만, 플러그의 실제 패드 크기와 정렬 구멍 위치가 소켓과 다르면 납땜이나 결합이 안 될 수 있습니다. 플러그는 LCSC 재고가 17개뿐이라 [V17] 공급도 불안합니다.

24V 차량의 부하 덤프(ISO 16750-2)에는 대비가 부족합니다. 지금의 SMBJ 계열 TVS는 그 에너지를 견디도록 만든 부품이 아니고, DC-DC 모듈은 50V를 1초까지만 견딥니다 [V7]. 트럭처럼 24V 계통에서 쓰려면 SM8S급 TVS [V19]나 서지 차단 회로를 더해야 합니다. 12V 차량에서도 시동을 걸 때 전압이 9V 아래로 떨어지면 이 모듈은 출력이 끊길 수 있습니다 [V6].

여러 부품의 핀 배치와 풋프린트를 데이터시트 그림으로 직접 대조하지 못했습니다. DC-DC 모듈의 핀 좌표, BMI088의 랜드 패턴, MCP2518FD의 외부 발진기 연결, M.2 소켓의 높이와 고정 나사 높이가 그렇습니다. LM74700-Q1과 MCP2518FD는 핀 배치 오류를 데이터시트 대조로 찾아 고쳤으므로 [V20], 다른 부품에도 같은 종류의 오류가 남아 있을 수 있습니다.

이런 이유로 첫 제작품은 그대로 동작하지 않을 수 있다고 보고 계획을 세웁니다. 시제품을 5장 정도 주문해 전원부, 저속 신호, PCIe, USB 3 순서로 하나씩 살려 보는 것을 권합니다. 주문 전에 회로도와 기판을 고속 디지털과 차량 전원을 다뤄 본 사람에게 검토받는 것이 좋습니다. DC-DC 모듈과 플러그는 스루홀이거나 재고가 적어 JLCPCB 조립 대신 직접 납땜할 준비도 필요합니다 [V6][V17].

## 10. 확인이 필요한 항목

- Orin NX 16GB의 TOPS 조건, 메모리 대역폭, 전력 모드, DLA 개수, PCIe 레인 배정(모듈 데이터시트로)
- Turing RK1이 Antmicro 베이스보드에서 동작하는지
- 베이스보드 CSI 커넥터별 레인 수, 카메라 8대를 가상 채널로 받을 수 있는지, Orin NX ISP의 처리량
- GMSL 카메라의 센서 드라이버, 카메라 한 대의 소비 전력, 역직렬화 보드 DC 입력의 전압 범위
- 베이스보드 M.2 key E의 레인 수와 Hailo-8 A+E key 제품으로 NPU를 하나 더 쓸 수 있는지
- Jetson 내장 CAN과 MCP2518FD의 듣기 전용 모드, MAX-M10S가 받는 대역 수
- J11 GPIO, SPI, UART의 전압이 3.3V인지, J11 3V3와 5V 핀의 허용 전류
- ERM8 플러그의 랜드 패턴과 정렬 구멍, 핀 1 결합 방향
- 차동 선폭의 임피던스(JLCPCB 계산기), PCIe와 USB 3 신호 무결성
- DC-DC 모듈의 핀 좌표, 9V 아래 시동 전압에서의 동작, 24V 부하 덤프 대책
- 퓨즈 정격과 부품 번호, 시동이 꺼졌을 때의 대기 전류
- 베이스보드 J12 Nano-Fit 커넥터의 극성
- LCSC 번호가 비어 있는 부품(퓨즈, MOSFET, SMBJ33A, 커넥터 J1 J2 J4 J5, 인덕터, LMR33630, 40MHz 발진기, CAN ESD 다이오드)
- 베이스보드 DRC의 zones_intersect 오류 1개

## 11. 출처 목록

- V1: [Antmicro Jetson Orin Baseboard, GitHub](https://github.com/antmicro/jetson-orin-baseboard/tree/34f0e7f5fbca441191e20ed55d93cf8614e12bed) (README와 KiCad 설계 파일: DC 입력 9~20V, 권장 전원, J11 핀 이름, CSI 커넥터, M.2, HDMI와 DP)
- V2: [Antmicro GMSL Deserializer Board, GitHub](https://github.com/antmicro/gmsl-deserializer) (MAX96724, GMSL2 4포트, 4레인 CSI-2 2개, PoC 한 줄 최대 12W, DC 전원 커넥터)
- V3: [NVIDIA Jetson Orin](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/)
- V4: [Turing RK1 RK3588 system-on-module, CNX Software](https://www.cnx-software.com/2023/07/28/turing-rk1-rk3588-system-on-module-for-cluster-boards/)
- V5: [Samtec ERF8 카탈로그](https://suddendocs.samtec.com/catalog_english/erf8.pdf), [Samtec ERM8 카탈로그](https://suddendocs.samtec.com/catalog_english/erm8.pdf)
- V6: [URB2415LD-60WR3, LCSC](https://lcsc.com/product-detail/Isolated-Power-Modules_YLPTEC-URB2415LD-60WR3_C42389623.html)
- V7: [MORNSUN URB24_LD-60W(H)R3 데이터시트](https://www.mornsun-power.com/public/uploads/pdf/URB24_LD-60W(H)R3.pdf)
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
- V18: [TE 1-2199230-5, JLCPCB](https://jlcpcb.com/partdetail/1-2199230-5/C590854)
- V19: [SM8S36CA, LCSC](https://lcsc.com/product-detail/Electrostatic-and-Surge-Protection-TVS-ESD_MDD-Microdiode-Electronics-SM8S36CA_C3719612.html)
- V20: 확장 보드 설계 파일 [design.py](../hardware/vehicle_expansion/scripts/design.py)와 [HANDOFF.md](../hardware/vehicle_expansion/HANDOFF.md) (부품, 넷, J11 배정, 좌표, 전원 경로)
