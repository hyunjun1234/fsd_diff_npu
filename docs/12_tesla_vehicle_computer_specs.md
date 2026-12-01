# 테슬라 차량 컴퓨터 사양: HW3, AI4, AI5

이 문서는 테슬라가 차량에 넣는 자체 컴퓨터인 HW3, AI4(HW4), AI5의 사양을 SoC 구조, 연산 성능, 메모리, 전력, 이중화, 카메라 입력으로 나눠 정리하고, RK3588에 외장 NPU를 붙인 구성과 수치로 비교한 자료입니다.

리얼리티 뷰의 처리 과정과 카메라 센서는 [01 문서](01_fsd_v15_reality_view_research.md)에, 3B 주행 모델과 1B 렌더러는 [09 문서](09_tesla_3b_1b_models.md)에, Hailo와 DEEPX 제품 사양은 [02 문서](02_edge_npu_spec_comparison.md)에 있으므로 여기서는 컴퓨터 하드웨어만 다룹니다.

출처 번호는 `[H번호]`로 적고 목록은 문서 끝에 있습니다. "공식"은 테슬라의 발표 자료나 머스크의 발언, "3자"는 분해 분석과 기사, "추정"은 출처가 추정이라고 밝혔거나 이 문서에서 계산한 값입니다.

## 1. 요약

테슬라가 수치를 직접 공개한 것은 HW3뿐입니다. AI4는 분해 분석과 부품 번호로 알려진 값이 대부분이고, AI5는 머스크의 발언과 보도에 기대고 있습니다.

AI4 보드에는 SoC가 2개 있고, SoC 하나에 Cortex-A72 20코어, TRIP이라는 NPU 3개, GDDR6 16GB가 붙습니다. 메모리 대역폭은 SoC마다 약 384GB/s로 HW3(68GB/s)의 5.6배입니다. 머스크는 추론에서 막히는 곳이 메모리 대역폭이라고 여러 번 말했습니다.

FSD v15의 리얼리티 뷰 렌더러는 SoC B의 TRIP 3개 가운데 절반 1개, 곧 보드 전체 NPU의 12분의 1만 씁니다. 나머지는 UVE와 주행 모델이 쓰는 것으로 보이지만 배분은 공개되지 않았습니다.

RK3588에 Hailo-10H와 DX-M1을 함께 붙이면 INT8 기준 약 51 TOPS로 HW3 보드의 약 3분의 1입니다. 렌더러의 몫(약 8~20 TOPS로 추정)은 외장 NPU 하나로 감당할 자릿수입니다. 그러나 주 메모리 대역폭은 AI4 SoC 하나의 약 11분의 1이어서 모델을 NPU별로 나눠 올리는 설계가 필요합니다.

## 2. 세대별 핵심 수치

| 항목 | HW3 | AI4 (HW4) | AI5 |
|---|---|---|---|
| 출시 | 2019년 | 2023년 | 양산 2027년 예정 |
| 공정 | 삼성 14nm | 삼성 7nm급 | 2nm (보도) |
| 보드의 SoC | 2개 | 2개 | 1개 또는 2개 |
| CPU | A72 12코어 | A72 20코어 | 미공개 |
| NPU | 2개 | TRIP 3개 | 미공개 |
| NPU 클럭 | 2GHz | 2.2GHz | 미공개 |
| INT8 TOPS | 73.7 | 공식 수치 없음 | 공식 수치 없음 |
| 메모리 | LPDDR4 8GB | GDDR6 16GB | LPDDR5 96GB |
| 메모리 대역폭 | 68GB/s | 384GB/s | AI4의 5배 |

CPU부터 메모리 대역폭까지는 SoC 하나 기준입니다. HW3 열은 공식이고 [H1][H3], AI4 열은 메모리 용량만 공식이며 나머지는 3자입니다. [H5][H6][H11] AI5 열은 머스크의 발언과 보도입니다. [H13][H19][H21] 항목별 근거는 아래 장에 적었습니다.

## 3. HW3

HW3의 수치는 테슬라가 2019년 Autonomy Day와 Hot Chips 31에서 발표한 내용이고, 위키칩이 정리한 값을 함께 썼습니다. [H1][H2][H3][H4]

### 3.1 SoC 구조

| 블록 | 구성 | 클럭 또는 처리량 |
|---|---|---|
| CPU | Cortex-A72 12코어 | 2.2GHz |
| GPU | Mali-G71 MP12 | 1GHz, 600 GFLOPS |
| NPU | 2개, 각 9,216 MAC | 2GHz 이상 |
| ISP | 24bit, HDR 센서 8개 | 초당 10억 픽셀 |
| 카메라 입력 | CSI | 초당 25억 픽셀 |
| 영상 인코더 | H.265 | 미공개 |

칩은 삼성 14nm FinFET 공정이고 다이 260mm², 트랜지스터 60억 개입니다. 패키지는 한 변 37.5mm인 FCBGA이며 AEC-Q100 Grade 2를 만족합니다. [H1][H3] CPU는 4코어 묶음 3개로 이뤄지고, GPU는 후처리처럼 가벼운 일에 씁니다. [H1]

### 3.2 NPU

NPU 하나는 96x96, 곧 9,216개의 MAC 배열입니다. MAC 하나는 8비트 곱셈과 30비트 누산을 하고 부동소수점은 다루지 않습니다. [H3][H4] 2GHz에서 NPU 하나가 36.86 TOPS, 칩 하나가 73.7 TOPS이고 보드 전체로는 약 147 TOPS입니다. [H1] 테슬라는 발표에서 보드 전체를 144 TOPS라고 했습니다. [H26]

NPU마다 SRAM 32MB가 있습니다. [H3] 한 사이클에 활성값 256바이트와 가중치 128바이트를 읽어 최대 읽기 대역폭이 786GB/s라고 분석됐습니다. (3자 [H2]) 외부 DRAM을 거치지 않고 SRAM 안에서 계산을 끝내는 구조입니다.

명령어는 8개뿐이고, 실행되는 연산의 98.1%가 합성곱, 1.6%가 역합성곱입니다. 활성 함수는 ReLU, SiLU, TanH를 지원하고 풀링 장치가 따로 있습니다. (3자 [H1][H2]) 합성곱 신경망에 맞춘 설계입니다.

### 3.3 메모리

LPDDR4-4266을 128bit로 연결하고 대역폭은 68.3GB/s이며 ECC를 지원합니다. SoC 하나가 쓸 수 있는 최대 용량은 8GiB입니다. [H1] 분해 분석에서는 SoC마다 1GB 칩 8개가 확인됐습니다. (3자 [H6])

### 3.4 전력과 비용

컴퓨터 전체가 72W를 쓰고 그중 NPU가 15W입니다. 칩 하나는 36W, NPU 하나는 7.5W입니다. [H1][H2][H4] 설계 목표는 칩 40W 미만, 시스템 100W 미만이었습니다. [H3] 이전 세대인 HW2.5와 견주면 초당 처리 프레임이 21배, 전력은 1.25배, 비용은 0.8배입니다. [H3][H4]

### 3.5 이중화

보드에는 서로 독립된 칩 2개가 있고, 칩마다 전원, DRAM, 플래시, 운영체제를 따로 둡니다. 두 칩이 같은 카메라 영상을 받아 각자 주행 계획을 만들고, 이중 코어 락스텝 CPU로 된 안전 시스템이 두 계획이 일치하는지 확인한 뒤 구동 장치로 보냅니다. 전원도 둘로 나뉘어 카메라를 절반씩 맡습니다. [H1] 두 칩은 이중화로도, 서로 다른 일을 나눠서도 돌릴 수 있게 만들어졌습니다. [H4]

## 4. AI4 (HW4)

테슬라는 AI4의 사양서를 낸 적이 없습니다. 아래 값은 분해 분석(green의 분석을 옮긴 기사), 부품 번호에서 읽은 값, 머스크의 발언을 모은 것입니다.

### 4.1 SoC 구조

CPU는 Cortex-A72 20코어(4코어 묶음 5개)이고 최대 2.35GHz, 대기 1.37GHz입니다. (3자 [H5][H6]) NPU는 TRIP 3개이고 최대 2.2GHz입니다. (3자 [H5][H7][H8]) 머스크도 SoC B에 TRIP이 3개 있다고 말했습니다. (공식, 매체 인용 [H13]) SoC 안의 GPU, ISP, H.265 인코더는 있다는 사실만 알려져 있고 수치는 공개되지 않았습니다. (3자 [H6])

공정은 삼성 7nm급으로 알려져 있습니다. 칩 표기와 전원 구성에서 추정한 값이며 [H7], 분해로 확인됐다고 쓴 기사도 있습니다. [H9] 다이 크기는 확인 필요입니다.

### 4.2 TRIP과 TOPS

TRIP은 사실상 8비트 정수만 다루고, softmax는 28단계에 걸친 에뮬레이션으로 계산합니다. (공식, 매체 인용 [H13]) HW3의 NPU처럼 정수 MAC 배열에 SRAM을 붙인 구조로 보입니다. (추정)

공식 TOPS는 없습니다. 매체의 추정은 보드 전체 100~150 [H9][H10], TRIP 하나에 17~25 [H14], 보드 전체 216 [H7], 약 500 [H15]으로 서로 다릅니다. TRIP이 HW3와 같은 96x96 배열이라고 가정하고 2.2GHz를 넣으면 TRIP 하나에 약 40.6 TOPS, SoC 하나에 약 122, 보드 전체 약 243이 됩니다. 배열 크기는 공개되지 않았으므로 이 값도 추정입니다. 이 문서에서는 보드 전체를 100~243 TOPS 범위로 봅니다.

### 4.3 메모리

SoC마다 GDDR6 2GB 칩 8개, 합계 16GB가 붙습니다. 256bit, 12Gbps 연결이어서 대역폭은 384GB/s입니다. (3자, 부품 번호 [H6][H9]) 용량 16GB는 머스크가 실적 발표에서 직접 말했습니다. (공식 [H11][H12]) 공급사는 삼성과 마이크론입니다. (3자 [H10])

머스크는 AI 추론에서 막히는 곳이 메모리 대역폭이라고 했고 [H11], 대역폭 제약 때문에 32GB는 어차피 다 쓰기 어렵다고도 했습니다. [H13] 용량보다 대역폭을 먼저 본다는 뜻입니다.

### 4.4 보드 구성, 전력, 냉각

FSD SoC 2개와 인포테인먼트용 AMD 프로세서, GPU가 한 보드에 있습니다. 인포테인먼트 쪽은 메모리 16GB, NVMe 256GB입니다. (3자 [H5][H6][H8]) FSD 쪽 저장 장치는 부품 번호로 보아 128GB UFS 2.1이라는 분석이 있으나 확인 필요입니다. [H7]

전력은 공식 값이 없습니다. 시스템 80~100W라는 추정 [H9]과 SoC 하나에 80~120W, 두 개에 150~200W라는 추정 [H7]이 있습니다. 냉각은 수랭입니다. (3자 [H6][H7])

제조 원가는 HW3보다 약 32% 늘었다는 TechInsights의 분석이 인용됩니다. (3자 [H10])

### 4.5 이중화

보드는 두 SoC가 대칭을 이루는 구조이고 한쪽이 고장 나도 다른 쪽이 이어받게 되어 있습니다. (3자 [H5][H6][H10]) 다만 A쪽 전원을 끊으면 네트워크 스위치가 꺼져 연결이 끊긴다는 분해 결과가 있어 완전한 이중화는 아닙니다. (3자 [H5])

v15에서는 SoC B가 디코더와 리얼리티 뷰 렌더러를 맡고 있어 SoC A의 복제본으로 쉬고 있지 않습니다. 고장에 대비해 연산을 얼마나 남겨 두는지 테슬라는 밝히지 않았습니다. (3자 [H13])

### 4.6 AI4 Plus와 AI4.5

머스크는 2026년 1분기 실적 발표에서 AI4.1 또는 AI4 Plus라는 개선판을 알렸습니다. 메모리를 SoC마다 16GB에서 32GB로(합계 64GB) 늘리고, 연산과 메모리 대역폭이 10%쯤 늘며, 다음 해에 나온다는 내용입니다. (공식 [H11][H12])

그 뒤 머스크는 AI4.5의 메모리를 32GB에서 24GB로 줄였다고 했고, AI4.5는 메모리를 LPDDR5X로 바꿔야 해서 나온 작은 성능 개선이라고 설명했습니다. 메모리와 저장 장치 값이 올라 AI4의 원가가 두 배가 됐다는 말도 했습니다. (공식, 매체 인용 [H13]) AI4 Plus와 AI4.5가 같은 제품인지, 2026년 초 일부 차량에서 발견됐다는 칩 3개짜리 컴퓨터와 어떤 관계인지는 확인 필요입니다. [H11][H13]

## 5. AI5

### 5.1 칩

머스크는 2026년 4월 15일 AI5의 테이프아웃을 알렸습니다. (공식, 매체 인용 [H16][H17]) 생산은 TSMC와 삼성이 함께 맡습니다. (공식, 매체 인용 [H17]) 공정은 2nm로 보도됐고, 삼성 테일러 공장이 AI5 웨이퍼를 만들기 시작했다는 보도가 있습니다. (3자 [H19][H20])

다이는 하프 레티클 크기입니다. 머스크는 같은 하프 레티클과 같은 공정에서 AI6 하나가 이중 SoC AI5와 맞먹을 수 있다고 했습니다. (공식, 매체 인용 [H23]) 약 430mm²라는 값은 출처가 없는 보도입니다. [H22] CPU 코어와 TRIP의 수는 공개되지 않았습니다.

머스크는 단일 SoC 구성과 이중 SoC 구성을 모두 언급했습니다. 단일 SoC는 엔비디아 Hopper급, 이중 SoC는 Blackwell급이라고 비유했습니다. (공식, 매체 인용 [H16])

### 5.2 메모리

메모리는 LPDDR5입니다. 처음에는 144GB로 알려졌고 [H20], 머스크가 72GB로 절반을 줄였다고 밝힌 뒤 [H19][H20] 다시 96GB로 올렸습니다. (공식 [H21]) 다이 둘레에 DRAM 패키지 12개가 놓입니다. (3자 [H20][H22]) 용량을 줄여도 메모리 대역폭은 그대로 둔다고 보도됐습니다. (3자 [H19])

대역폭은 AI4의 5배라는 머스크의 말이 인용되지만 [H9][H16] 절대값은 확인 필요입니다. 머스크는 AI5와 AI6가 TRIP 가속기의 절반가량을 SRAM에 할당해, SRAM 안에서 끝나는 계산은 실효 대역폭이 DRAM보다 한 자릿수 높다고 했습니다. (공식, 매체 인용 [H20])

### 5.3 성능과 전력

머스크는 AI5 하나가 이중 SoC AI4의 약 5배에 이르는 유효 연산을 낸다고 했습니다. (공식, 매체 인용 [H16]) 약 12배, 일부 지표에서 40배라는 말도 했는데 기준이 서로 달라 직접 견주기 어렵습니다. [H13][H18] 2,000~2,500 TOPS는 매체의 추정입니다. [H15][H16]

전력은 약 200W [H22], 250W 목표 [H23], 최대 800W [H18]로 출처마다 달라 확인 필요입니다.

### 5.4 쓰임새와 일정

머스크는 AI5가 옵티머스로 가고 차량은 AI4에 머문다고 했습니다. (공식, 매체 인용 [H13]) 앞선 실적 발표에서는 언젠가 차량도 AI5로 바꾸는 것이 맞다고 했습니다. (공식 [H12]) 양산은 2027년으로 알려져 있습니다. (공식, 매체 인용 [H17])

다음 세대인 AI6는 LPDDR6 144GB이고, 같은 하프 레티클 크기에서 AI5의 약 2배 성능을 목표로 합니다. (공식, 매체 인용 [H19][H20])

## 6. 카메라 입력

HW3는 외부 카메라 8대(1.2MP)의 영상을 두 칩이 함께 받습니다. [H1] AI4 보드에는 카메라 커넥터가 12개 있고 그중 하나는 예비여서 실내 카메라를 포함해 최대 11대를 받습니다. (3자 [H5][H8]) 카메라는 약 5MP입니다. (3자 [H10][H15]) 그 밖에 히터가 달린 고해상도 레이더용 커넥터와 3대역 GPS 모듈이 있습니다. (3자 [H5][H8])

역직렬화 칩은 4채널짜리 2개이고 MAX96712로 추정된다는 분석 [H7]과 텍사스 인스트루먼트가 카메라 영상 인터페이스를 공급한다는 분석 [H10]이 있어 부품은 확인 필요입니다.

컴퓨터가 받아야 하는 픽셀 양을 계산하면 1.2MP(1280x960) 8대가 36fps일 때 초당 약 3.5억 픽셀, 5.4MP(2896x1876) 8대가 36fps일 때 초당 약 15.6억 픽셀입니다. 36fps는 [01 문서](01_fsd_v15_reality_view_research.md)에서 추정으로 둔 값이어서 이 계산도 추정입니다. 센서와 렌즈는 01 문서 6장에 있습니다.

## 7. 어떤 모델이 어디서 도는가

| 모델 | 크기 | 실행 위치 |
|---|---|---|
| UVE | 미공개 | AI4, 18Hz |
| 주행 모델 | 약 3B | AI4, 배분 미공개 |
| 리얼리티 뷰 렌더러 | 약 1B | SoC B의 TRIP 절반 |
| v14 Lite | 미공개 | HW3 |

UVE는 주행 모델과 렌더러가 함께 쓰는 비전 인코더입니다. 렌더러는 UVE 특징에서 갈라져 나와 SoC B의 TRIP 3개 가운데 절반 1개에서 돕니다. 머스크는 작은 디코더를 SRAM으로 옮긴 뒤 이 몫만 남았다고 했습니다. (공식, 매체 인용 [H13]) 보드 전체 TRIP 6개에 견주면 12분의 1입니다. [H14]

주행 모델과 UVE가 TRIP을 몇 개 쓰는지는 공개되지 않았습니다. 머스크는 연산을 쓸 수 있는 만큼 썼다고 했고, 테슬라의 칩 엔지니어는 AI4의 활용률을 마지막 몇 퍼센트까지 짜냈다고 했습니다. (공식, 매체 인용 [H13]) v15가 AI4의 연산을 거의 다 쓰고 있다고 볼 수 있습니다.

두 모델의 구조와 수치는 [09 문서](09_tesla_3b_1b_models.md)에 있습니다.

## 8. RK3588과 외장 NPU 조합과의 비교

### 8.1 RK3588 사양

RK3588은 8nm LP 공정이고 Cortex-A76 4코어(2.4GHz)와 Cortex-A55 4코어(1.8GHz), Mali-G610 MP4 GPU, 6 TOPS NPU를 갖췄습니다. 메모리는 LPDDR4, LPDDR4X, LPDDR5를 최대 32GB까지 지원합니다. (공식, 데이터시트를 옮긴 기사 [H24])

카메라 입력은 MIPI D-PHY와 C-PHY 겸용 포트 2개(D-PHY로 쓰면 4레인), 2레인 MIPI CSI 포트 4개, DVP 1개입니다. ISP는 48MP(24MP 2개)에 HDR을 지원합니다. PCIe 3.0은 4레인이며 4레인 1개, 2레인 2개, 1레인 4개로 나눠 쓸 수 있습니다. 영상은 H.265와 H.264를 8K 30fps로 인코딩합니다. [H24] 차량용인 RK3588M은 카메라 입력을 16개까지 지원한다고 소개됩니다. (3자 [H25])

메모리 대역폭은 데이터시트를 옮긴 기사에 없습니다. 64bit 연결 [H25]에 LPDDR4X-4266을 넣어 계산하면 약 34GB/s입니다. (추정, 확인 필요)

### 8.2 수치 비교

아래 표는 보드 전체 기준이고, RK3588 조합은 RK3588에 Hailo-10H와 DX-M1을 하나씩 붙인 구성입니다.

| 항목 | HW3 | AI4 | RK3588 조합 |
|---|---|---|---|
| CPU 코어 | A72 24개 | A72 40개 | A76 4개, A55 4개 |
| INT8 TOPS | 147 | 100~243 (추정) | 51 |
| 주 메모리 | 16GB | 32GB | 최대 32GB |
| 주 메모리 대역폭 | 68GB/s 2개 | 384GB/s 2개 | 약 34GB/s (추정) |
| NPU 쪽 메모리 | SRAM 128MB | 미공개 | 12GB |
| 카메라 입력 | 8대 | 최대 11대 | MIPI 6포트 |
| 전력 | 72W | 확인 필요 | 약 20W (추정) |

RK3588 조합의 TOPS는 내장 NPU 6, Hailo-10H 20(INT8), DX-M1 25를 더한 값이고, NPU 쪽 메모리는 Hailo-10H 8GB와 DX-M1 4GB를 더한 값입니다. 두 제품의 수치는 [02 문서](02_edge_npu_spec_comparison.md)에서 가져왔습니다. 전력은 RK3588M 보드의 최대 약 14.4W [H25]에 Hailo-10H 2.5W와 DX-M1 2~5W를 더한 추정입니다.

### 8.3 해석

이 절은 이 문서의 해석입니다.

연산량으로 보면 RK3588 조합은 HW3 보드의 약 35%, AI4 추정치의 21~51%입니다. 리얼리티 뷰 렌더러의 몫은 AI4 NPU의 12분의 1이므로 약 8~20 TOPS이고, Hailo-10H나 DX-M1 하나와 같은 자릿수입니다. 반면 UVE와 주행 모델이 쓰는 나머지 12분의 11(약 92~223 TOPS)은 이 조합으로 그대로 옮길 수 없으므로 인코더와 주행 쪽 모델은 크기를 크게 줄여야 합니다.

메모리 대역폭의 차이가 더 큽니다. RK3588의 주 메모리 대역폭은 AI4 SoC 하나의 약 11분의 1입니다. 외장 NPU는 PCIe로 이어져 있어 큰 텐서를 자주 주고받으면 느려집니다. 모델을 NPU마다 나눠 각자의 메모리 안에서 계산을 끝내고, NPU 사이에는 작은 특징만 오가게 짜는 편이 맞습니다. 테슬라가 작은 디코더를 SRAM으로 옮긴 것과 같은 방향입니다.

양자화 조건은 비슷합니다. TRIP도 8비트 정수만 다루므로 테슬라의 모델은 INT8에 맞춰 만들어졌고, softmax처럼 정수 가속기에 맞지 않는 연산은 테슬라도 에뮬레이션으로 풉니다. 엣지 NPU에서 트랜스포머 연산자 지원이 걸림돌이 되는 사정과 같습니다.

카메라 입력은 RK3588이 MIPI 포트 6개를 갖춰 CSI 포트가 2개인 라즈베리파이 5보다 유리합니다. 다만 5MP 8대를 36fps로 받는 양(초당 약 15.6억 픽셀)을 RK3588의 ISP가 처리하는지는 확인 필요입니다.

이중화는 RK3588 한 대로는 얻을 수 없습니다. HW3처럼 독립된 컴퓨터 두 대가 결과를 비교하게 하려면 보드와 전원을 둘로 나눠야 합니다.

## 9. 확인이 필요한 항목

- AI4의 공식 TOPS, TRIP의 MAC 배열 크기와 SRAM 용량, 다이 크기
- AI4의 소비 전력과 FSD 쪽 저장 장치
- AI4의 카메라 역직렬화 칩과 인터페이스 규격
- AI4 Plus와 AI4.5의 관계, 칩 3개짜리 컴퓨터의 실체
- AI5의 공정, CPU와 TRIP 구성, 메모리 대역폭 절대값, 소비 전력
- v15에서 UVE와 주행 모델이 쓰는 TRIP 수, 고장에 대비해 남겨 둔 연산
- RK3588의 메모리 대역폭과 ISP의 초당 처리량

## 10. 출처 목록

- H1: [FSD Chip, WikiChip](https://en.wikichip.org/wiki/FSD_Chip) (테슬라 2019 Autonomy Day와 Hot Chips 31 자료 정리)
- H2: [Inside Tesla's Neural Processor In The FSD Chip, WikiChip Fuse](https://fuse.wikichip.org/?p=2707)
- H3: [테슬라의 Hot Chips 31 발표 자료(FSD 컴퓨터)](https://old.hotchips.org/hc31/HC31_2.3_Tesla_Hotchips_ppt_Final_0817.pdf)
- H4: [Hot Chips 2019 테슬라 발표 정리, Cadence Breakfast Bytes](https://community.cadence.com/cadence_blogs_8/b/breakfast-bytes/posts/hc19-tesla)
- H5: [Tesla's new self-driving (HW4) computer leaks: Here's a teardown, Electrek](https://electrek.co/2023/02/15/tesla-self-driving-hw4-computer-leaks-teardown/) (green의 분해 분석 인용)
- H6: [Tesla Car Computer HW4, Jan-Eric Schäfrich](https://www.janschafrich.com/tesla-car-computer-hw4/)
- H7: [Decoding Tesla HW4.0, 42HOW](https://en.42how.com/2023/02/19/decoding-tesla-hw4-0-who-is-better-between-second-generation-fsd-and-nvidia-orin/)
- H8: [Tesla's Hardware 4 FSD Computer Teardown, autoevolution](https://www.autoevolution.com/news/tesla-s-hardware-4-fsd-computer-teardown-reveals-hd-radar-more-cameras-tri-band-gps-210416.html)
- H9: [Tesla AI4 vs. NVIDIA Thor, Electrek](https://electrek.co/2025/11/25/tesla-ai4-vs-nvidia-thor-reality-self-driving-computers/)
- H10: [Tesla's HW4, Behind the Chip](https://behindthechip.substack.com/p/teslas-hw4)
- H11: [Tesla announces HW4 Plus with doubled memory, Electrek](https://electrek.co/2026/04/23/tesla-hw4-plus-upgrade-will-hw4-follow-hw3/)
- H12: [Elon Musk announces Tesla AI4+ computer, Drive Tesla Canada](https://driveteslacanada.ca/news/elon-musk-announces-tesla-ai4-computer-reaffirms-ai5-wont-power-cars-yet/)
- H13: [Tesla FSD v15 is AI4's last shot as Musk reveals how little compute is left, Electrek](https://electrek.co/2026/11/23/tesla-fsd-v15-ai4-last-shot-compute-limit/) (머스크의 X 게시물 2124458557525397780, 2124459444620628193, 2124475458150334900, 2124631858340049214 인용)
- H14: [四大工程秘密：更逼真但更省算力，特斯拉FSD V15是如何实现Reality View？, TMTPost](https://www.tmtpost.com/8218542.html) (중국어)
- H15: [How Tesla's FSD Hardware Has Changed Over the Years, Not a Tesla App](https://www.notateslaapp.com/news/3521/how-teslas-fsd-hardware-has-changed-over-the-years)
- H16: [Tesla Tapes Out AI5 Chip for Next-Generation Self-Driving and Robotics, Eletric-Vehicles.com](https://eletric-vehicles.com/tesla/tesla-tapes-out-ai5-chip-for-next-generation-self-driving-and-robotics/)
- H17: [Tesla AI5 Tape-Out, Tech Insider](https://tech-insider.org/tesla-ai5-chip-tape-out-optimus-2026/)
- H18: [Tesla AI5 Chip: Edge Inference Just Changed, NeuralWired](https://neuralwired.com/2026/04/17/tesla-ai5-chip-edge-inference/)
- H19: [Tesla Halves AI5 AI Chip's LPDDR5 to 72GB, TrendForce](https://www.trendforce.com/news/2026/10/02/news-tesla-halves-ai5-ai-chips-lpddr5-to-72gb-cuts-ai6-lpddr6-by-one-third-as-memory-supply-tightens/)
- H20: [Elon Musk Slashes Memory Requirements For Tesla's AI5 Chip, Wccftech](https://wccftech.com/elon-musk-slashes-memory-requirements-for-teslas-ai5-chip-by-half-to-72-gb-and-ai6-by-a-third-to-144-gb-but-says-the-performance-of-optimus-wont-be-affected/)
- H21: [머스크의 X 게시물, AI5 메모리를 96GB로 올린다는 내용](https://x.com/elonmusk/status/2105930010205024419)
- H22: [Musk Ups Tesla AI5 Memory from 72GB to 96GB, BigGo Finance](https://finance.biggo.com/news/be2bdb69-d676-4475-a261-87cbe6914f67)
- H23: [Tesla AI5 Chip Uses Half-Reticle Design, Gear Musk](https://gearmusk.com/2026/03/19/ai5-chip-uses-half-reticle-design/)
- H24: [Rockchip RK3588 datasheet available, CNX Software](https://www.cnx-software.com/2021/12/16/rockchip-rk3588-datasheet-sbc-coming-soon/)
- H25: [Rockchip RK3588M automotive-grade AI SoC supports up to 16 camera inputs, CNX Software](https://www.cnx-software.com/2023/03/27/rockchip-rk3588m-automotive-grade-ai-soc-supports-up-to-16-camera-inputs/)
- H26: [Tesla's New HW3 Self-Driving Computer, CleanTechnica](https://cleantechnica.com/2019/06/15/teslas-new-hw3-self-driving-computer-its-a-beast-cleantechnica-deep-dive)
