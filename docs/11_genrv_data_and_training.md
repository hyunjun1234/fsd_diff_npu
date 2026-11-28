# 생성형 리얼리티 뷰 공개 데이터 준비와 첫 학습 안내

이 문서는 비상업 공개 주행 데이터셋을 내려받아 공통 클립 형식으로 바꾸고, 그 데이터로 첫 모델(G2 오토인코더)을 RTX PRO 6000 학습 서버에서 학습하는 방법을 정리한 안내서입니다.

계획 전체와 단계 이름(G1~G7)은 [10 문서](10_mini_reality_view_build_plan.md)에 있습니다. 코드는 저장소의 `genrv/` 폴더에 있고, 명령은 모두 저장소 맨 위 폴더에서 실행합니다.

## 1. 어떤 데이터를 어디에 쓰는가

| 단계 | 쓰는 데이터 |
|---|---|
| G2 오토인코더 | 여섯 데이터셋 전부와 자체 녹화 |
| G4 사전 학습 | OpenDV, comma2k19 중심 |
| G4 자세 조건 학습 | comma2k19, nuScenes, AV2, Waymo |
| G1 3D 재구성 정답 | nuScenes, AV2, Waymo, 자체 녹화 |
| G7 경로 예측 | comma2k19, nuScenes, AV2, Waymo |

오토인코더는 영상만 있으면 되므로 모든 데이터를 섞어 씁니다. 교사 렌더러의 사전 학습(이전 프레임에서 다음 프레임 만들기)은 양이 가장 많은 OpenDV가 중심이고, 차량 움직임을 조건으로 넣는 학습에는 자세 정보가 있는 데이터만 씁니다. 가상 시점 정답을 만드는 3D 재구성에는 보정된 카메라가 여러 대 있는 nuScenes, AV2, Waymo가 맞습니다.

nuPlan은 카메라 8대에 보정값도 있지만 공개된 센서 데이터만 128시간이고 전체 센서 데이터는 200TB가 넘는다고 합니다. [D6] 내려받기 부담이 너무 커서 이번 준비에서는 뺐고, 다른 데이터로 부족할 때 일부만 받아 쓰는 것을 검토합니다.

## 2. 라이선스와 등록

| 데이터셋 | 라이선스 | 등록 |
|---|---|---|
| OpenDV-YouTube | YouTube 약관, 주석 CC BY-NC-SA 4.0 | 필요 없음 |
| nuScenes | CC BY-NC-SA 4.0 | 필요 |
| Waymo Open | Waymo 비상업 라이선스 | 필요 |
| Argoverse 2 | CC BY-NC-SA 4.0 | 필요 없음 |
| comma2k19 | MIT | 필요 없음 |
| nuPlan | CC BY-NC-SA 4.0 | 필요 |

출처는 OpenDV [D1], nuScenes [D2], Waymo [D3], Argoverse 2 [D4], comma2k19 [D5], nuPlan [D6]입니다. nuScenes와 nuPlan의 라이선스는 공식 페이지가 자동으로 읽히지 않아 다른 문서에서 확인한 값이며 확인 필요입니다.

이 프로젝트는 비상업 연구이므로 여섯 데이터 모두 쓸 수 있다고 봅니다. 다만 두 가지는 지켜야 합니다. 변환한 샤드와 이 데이터로 학습한 모델 가중치는 공개 배포하지 않습니다. CC BY-NC-SA의 동일조건 조항이 학습한 모델에 어떻게 적용되는지는 확인 필요입니다. OpenDV는 영상 목록만 공개되고 영상 자체는 각자 YouTube에서 받는 방식이라, 받은 영상과 거기서 뽑은 프레임도 다시 배포하지 않습니다. [D1]

## 3. 필요한 자원

### 3.1 디스크

| 데이터셋 | 원본 | 변환 후 |
|---|---|---|
| OpenDV-YouTube | 약 3TB | 약 440GB(2fps) |
| nuScenes | 약 400GB | 약 21GB |
| Waymo Open | 확인 필요 | 약 36GB |
| Argoverse 2 | 약 1TB | 약 18GB |
| comma2k19 | 약 100GB | 약 21GB |
| 자체 녹화 | 시간당 약 18GB | 시간당 약 3.2GB |

원본 크기는 각 데이터셋 안내 [D1][D2][D4][D5]에 나온 값이고, nuScenes는 3자 안내의 값입니다. Waymo는 TFDS 판이 336.62GiB인데 [D3] v2 원본에서 카메라 영상만 받을 때의 크기는 확인 필요입니다. 자체 녹화는 카메라 2대 기준 시간당 약 7.1GB([진행 상황](progress.md))를 5대로 늘려 계산했습니다.

변환 후 크기는 이 문서의 추정입니다. 256x512 JPEG(품질 90) 한 장을 약 35KB로 잡고, 5fps로 솎은 "카메라 수 x 시간"에 곱했습니다. 장면에 따라 JPEG 크기가 달라서 첫 변환 뒤 `manifest.json`과 실제 폴더 크기로 다시 맞춰야 합니다. OpenDV는 5fps로 바꾸면 약 1.1TB입니다.

합치면 원본 약 4.5~5TB와 변환 후 0.6~1.3TB입니다. 원본은 HDD에 두어도 되지만 샤드는 학습 중 계속 읽으므로 NVMe에 두는 것이 좋습니다. 8TB 이상을 권합니다. OpenDV와 comma2k19 원본은 변환 뒤 지워도 되지만, nuScenes, AV2, Waymo 원본은 G1의 3D 재구성에서 원래 해상도로 다시 쓰므로 남겨 둡니다.

### 3.2 계산 자원

| 작업 | 필요한 것 | 걸리는 시간 |
|---|---|---|
| 내려받기 | 1Gbps 이상 회선 | OpenDV만 최소 7시간 |
| 변환 | CPU 16코어 이상, 메모리 64GB 이상 | OpenDV 약 반나절 |
| G2 학습 | RTX PRO 6000 한 장 | 반나절~1일 |

모두 이 문서의 추정입니다. 내려받기 시간은 3TB를 1Gbps로 쉬지 않고 받는 경우이고, YouTube가 속도를 제한하면 훨씬 길어집니다(확인 필요). OpenDV 변환은 1080p 영상 1,747시간을 CPU 한 코어가 초당 약 300프레임 디코딩한다고 보고 16코어로 나눈 값입니다. nuScenes, AV2, Waymo, comma2k19 변환은 각각 수십 분에서 몇 시간 정도입니다. 메모리는 nuScenes devkit이 표를 모두 메모리에 올리므로 64GB 이상, 여러 변환을 동시에 돌리려면 128GB를 권합니다.

G2 오토인코더는 파라미터가 인코더와 디코더 합쳐 수백만 개뿐이라 GPU 메모리는 20GB 안쪽이면 됩니다. 20만 단계, 배치 32로 640만 장을 학습하며, 계산만 보면 수 시간이지만 채널이 적은 합성곱은 GPU를 다 쓰지 못하므로 반나절에서 하루로 잡았습니다.

### 3.3 계정과 도구

nuScenes와 nuPlan은 nuscenes.org와 nuplan.org에서, Waymo는 waymo.com/open에서 계정을 만들고 약관에 동의해야 합니다. Waymo 데이터는 Google Cloud Storage에 있어 Google 계정과 `gsutil`이 필요합니다. [D3] AV2는 `s5cmd`, comma2k19는 토렌트 프로그램(`aria2c` 등), OpenDV는 `yt-dlp`와 `ffmpeg`가 필요합니다. [D1][D4][D5]

## 4. 학습 서버 환경

```bash
cd ~/work/fsd_diff_npu
python3.11 -m venv ~/venv-genrv && . ~/venv-genrv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # Blackwell 은 CUDA 12.8 이상 판(확인 필요)
pip install -r genrv/requirements.txt
python3 -m pytest -q tests/test_genrv.py          # 8개가 통과하면 됩니다
python3 -c "import torch; print(torch.cuda.get_device_name(0))"
```

아래에서 데이터 원본은 `/data/raw/<데이터셋>`, 샤드는 `/data/genrv/shards/<데이터셋>`에 둔다고 가정합니다. 오래 걸리는 명령은 `tmux` 안에서 돌립니다.

## 5. 내려받기

### 5.1 comma2k19

```bash
mkdir -p /data/raw/comma2k19 && cd /data/raw/comma2k19
aria2c --seed-time=0 "https://academictorrents.com/download/65a2fbc964078aff62076ff4e103f18b951c5ddb.torrent"
for z in Chunk_*.zip; do unzip -q "$z" && rm "$z"; done
```

토렌트 주소는 저장소 README의 Academic Torrents 항목입니다. [D5] 내려받은 파일이 zip 묶음인지는 확인 필요이며, 이미 풀려 있으면 마지막 줄은 건너뜁니다.

### 5.2 Argoverse 2 Sensor

전체를 받으면 약 1TB이고 대부분이 라이다입니다. 카메라와 보정, 자세 파일만 받는 명령은 아래와 같습니다. s5cmd의 가운데 와일드카드 지원은 확인 필요이며, 안 되면 공식 안내의 전체 받기 명령(`s5cmd --no-sign-request cp "s3://argoverse/datasets/av2/sensor/*" /data/raw/av2`) [D4]을 쓰고 라이다 폴더를 지웁니다.

```bash
mkdir -p /data/raw/av2 && cd /data/raw/av2
for sp in train val; do
  s5cmd --no-sign-request cp "s3://argoverse/datasets/av2/sensor/$sp/*/sensors/cameras/*" "$sp/"
  s5cmd --no-sign-request cp "s3://argoverse/datasets/av2/sensor/$sp/*/calibration/*" "$sp/"
  s5cmd --no-sign-request cp "s3://argoverse/datasets/av2/sensor/$sp/*/city_SE3_egovehicle.feather" "$sp/"
done
```

### 5.3 nuScenes

nuscenes.org에서 로그인한 뒤 Full dataset(v1.0)의 trainval 메타데이터와 blob 10개를 받아 한 폴더에 풉니다. 공식 devkit 안내의 기본 위치는 `/data/sets/nuscenes`이고 [D2], 여기서는 `/data/raw/nuscenes`로 둡니다.

```bash
mkdir -p /data/raw/nuscenes && cd /data/raw/nuscenes
for f in ~/Downloads/v1.0-trainval*.tgz; do tar xzf "$f"; done
ls   # maps samples sweeps v1.0-trainval 이 보이면 됩니다
```

처음에는 mini 판(v1.0-mini)으로 변환을 시험해 보고 전체를 받는 것을 권합니다.

### 5.4 Waymo Open Dataset v2

waymo.com/open에서 약관에 동의한 Google 계정으로 `gcloud auth login`을 한 뒤, v2.0.1 버킷에서 카메라 영상과 카메라 보정 두 구성 요소만 받습니다. 버킷 안의 폴더 구조는 확인 필요라서 먼저 목록을 봅니다.

```bash
gsutil ls gs://waymo_open_dataset_v_2_0_1/
mkdir -p /data/raw/waymo/training
gsutil -m cp -r gs://waymo_open_dataset_v_2_0_1/training/camera_image /data/raw/waymo/training/
gsutil -m cp -r gs://waymo_open_dataset_v_2_0_1/training/camera_calibration /data/raw/waymo/training/
```

validation도 같은 방법으로 `/data/raw/waymo/validation`에 받습니다. Waymo 공식 파이썬 패키지는 Python 3.10과 특정 TensorFlow 판에 묶여 있어 [D3] 쓰지 않고, 변환기가 parquet를 pyarrow로 바로 읽습니다.

### 5.5 OpenDV-YouTube

OpenDV는 영상 목록과 내려받기 도구만 공개합니다. 공식 절차 [D1] 가운데 영상 받기까지만 하고, 프레임으로 푸는 단계(`video2img.py`, 약 25TB)는 하지 않습니다. 변환기가 영상을 바로 읽기 때문입니다.

```bash
cd ~/work && git clone https://github.com/OpenDriveLab/DriveAGI && cd DriveAGI/opendv
python3.10 -m venv ~/venv-opendv && . ~/venv-opendv/bin/activate && pip install -r requirements.txt
# README 의 Google Sheet 를 CSV 로 받아 meta/OpenDV-YouTube.csv 로 저장
python scripts/meta_preprocess.py -i meta/OpenDV-YouTube.csv -o meta/OpenDV-YouTube.json
# configs/download.json 에서 저장 폴더를 /data/raw/opendv/videos 로, method 를 yt-dlp 로 바꾸고 num_workers 를 줄입니다
python scripts/youtube_download.py            # 시험은 --mini (약 25시간, 44GB)
```

실패한 영상은 `download_exceptions.txt`에 남습니다. 먼저 `--mini`로 받아 변환과 학습을 끝까지 돌려 본 뒤 전체를 받는 순서를 권합니다.

## 6. 공통 클립 형식으로 바꾸기

### 6.1 형식

샘플 하나는 "한 시간 구간의 T프레임 x 카메라 여러 대"이고, tar 샤드 안에 메타데이터 json과 프레임 JPEG가 이어서 들어갑니다. 기본값은 256x512, 5fps, T=8(1.6초)입니다. 메타데이터에는 데이터셋, 장면, train과 val 구분, 프레임 시각, 카메라 이름, 출력 크기 기준 내부 행렬 K, 카메라에서 차량으로 가는 행렬, 첫 프레임 기준 차량 자세가 들어갑니다. 보정이나 자세가 없는 데이터(OpenDV, 자체 녹화)는 그 값이 비어 있습니다. 카메라 좌표는 데이터셋과 관계없이 OpenCV 규칙(x 오른쪽, y 아래, z 앞)으로 맞췄고, 차량 좌표 규칙은 데이터셋마다 달라 메타데이터의 `ego_frame`에 적습니다. 자세한 규칙은 `genrv/clipfmt.py` 맨 위 설명에 있습니다.

train과 val은 데이터셋이 공식 구분을 주면 그것을 쓰고(nuScenes, AV2, Waymo, OpenDV), 없으면 장면 이름의 해시로 3%를 val로 보냅니다.

### 6.2 변환 명령

```bash
. ~/venv-genrv/bin/activate && cd ~/work/fsd_diff_npu
S=/data/genrv/shards
python3 -m genrv.prepare --source comma2k19 --root /data/raw/comma2k19 --out $S/comma2k19 --workers 16
python3 -m genrv.prepare --source nuscenes  --root /data/raw/nuscenes  --out $S/nuscenes  --workers 16
python3 -m genrv.prepare --source av2       --root /data/raw/av2       --out $S/av2       --workers 16
python3 -m genrv.prepare --source waymo     --root /data/raw/waymo/training   --out $S/waymo --workers 16
python3 -m genrv.prepare --source waymo     --root /data/raw/waymo/validation --out $S/waymo --workers 16
python3 -m genrv.prepare --source video     --root /data/raw/opendv/videos --out $S/opendv --fps 2 --workers 32 \
    --opt meta_json=$HOME/work/DriveAGI/opendv/meta/OpenDV-YouTube.json
python3 -m genrv.prepare --source own       --root out/drives --out $S/own --workers 4
```

처음에는 데이터셋마다 `--limit 5`를 붙여 다섯 단위만 바꿔 보고 다음 절의 확인을 거친 뒤 전체를 돌립니다. nuScenes mini는 `--opt version=v1.0-mini`를 붙입니다. 명령이 중간에 끊겨도 같은 명령을 다시 실행하면 끝난 단위는 건너뜁니다. 실패한 단위는 출력 끝과 `manifest.json`의 `failed`에 나오고 다음 실행에서 다시 시도합니다.

OpenDV는 영상 앞뒤의 인트로와 아웃트로를 버려야 합니다. 변환기는 `meta_json`의 `start_discard`, `end_discard`, `split` 항목을 읽도록 만들었지만 이 키 이름은 확인 필요입니다. `--limit 5`로 바꾼 뒤 미리보기에 인트로 화면이 섞여 있으면 `meta_preprocess.py` 출력의 실제 키 이름을 보고 `genrv/sources/video.py`를 고치거나, `--opt discard_start=초 --opt discard_end=초`로 일괄 지정합니다.

### 6.3 확인

```bash
python3 -m genrv.check_shards "$S/nuscenes/train-*.tar" --preview out/genrv/preview_nuscenes.jpg
cat $S/nuscenes/manifest.json | head -30
du -sh $S/*
```

`check_shards`는 빠진 프레임, 자세 행렬 모양, 시각 순서를 확인하고 카메라 x 시간 격자로 미리보기를 만듭니다. 미리보기에서 카메라가 뒤바뀌었거나 위아래가 너무 잘렸는지 사람이 한 번 봅니다. AV2의 전방 가운데 카메라는 세로 영상이라 가로로 자르면 위아래가 많이 잘리는 것이 정상입니다.

열 이름이나 폴더 구조가 이 문서의 가정과 다르면 변환기가 실제 열 목록이나 찾지 못한 경로를 보여 주고 멈춥니다. 확인 필요로 적은 가정은 Waymo parquet 열 이름, AV2 feather 열 이름, comma2k19의 카메라 내부값(초점 910px)과 쿼터니언 방향입니다.

## 7. G2 오토인코더 학습

```bash
R=out/genrv/runs/ae_v1
python3 -m genrv.train_ae --out $R \
  --train "$S/opendv/train-*.tar@3" --train "$S/comma2k19/train-*.tar@1" \
  --train "$S/nuscenes/train-*.tar@1" --train "$S/av2/train-*.tar@1" --train "$S/waymo/train-*.tar@1" \
  --train "$S/own/train-*.tar@1" \
  --val "$S/nuscenes/val-*.tar" --val "$S/own/val-*.tar" \
  --size 256x512 --batch 32 --steps 200000 --workers 16
```

`@` 뒤의 숫자는 섞는 비율입니다. OpenDV는 장면이 다양해서 비율을 높였고, 자체 녹화는 파이에서 실제로 볼 영상이라 양이 적어도 꼭 넣습니다. 자체 녹화 샤드가 아직 없으면 그 두 줄을 뺍니다. `--dec-ch 32`로 디코더를 더 작게 만들 수 있으며, 파이 속도를 본 뒤 정합니다.

학습 중에는 `$R/log.csv`에 100단계마다 손실과 PSNR, 2,000단계마다 검증 PSNR과 LPIPS가 쌓입니다. 끊기면 같은 명령으로 `last.pt`에서 이어 합니다. 끝나면 검증 PSNR이 가장 좋았던 `best.pt`로 인코더와 디코더를 256x512와 128x256 두 크기의 ONNX로 내보냅니다. 따로 내보낼 때는 다음 명령을 씁니다.

```bash
python3 -m genrv.train_ae --out $R --export-only $R/best.pt --size 128x256
```

G2의 완료 기준([10 문서](10_mini_reality_view_build_plan.md) 5.2절)은 검증 PSNR 26dB 이상, 디코더의 DX-M1 변환 성공, 파이에서 128x256 디코더 한 번 20ms 이하입니다. 디코더 ONNX(`decoder_128x256.onnx`)를 DX-COM과 Hailo DFC에 넣어 보는 일은 [학습 파이프라인 문서](training_pipeline.md)의 NPU 변환 환경에서 합니다.

## 8. 다음 단계

G1의 나머지인 3D 재구성 정답 만들기와, G3 공유 인코더 특징 미리 계산, G4 교사 학습 코드는 이 샤드 형식을 그대로 읽도록 이어서 만듭니다. 클립 모드(`genrv.data.ShardMix(mode="clips")`)는 이미 T프레임 묶음과 차량 자세를 함께 내주므로 G4 사전 학습의 입력으로 쓸 수 있습니다.

## 9. 출처 목록

- D1: [OpenDriveLab DriveAGI 저장소(OpenDV-YouTube)](https://github.com/OpenDriveLab/DriveAGI), [opendv 안내](https://github.com/OpenDriveLab/DriveAGI/blob/main/opendv/README.md), [GenAD 논문, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Yang_Generalized_Predictive_Model_for_Autonomous_Driving_CVPR_2024_paper.pdf)
- D2: [nuScenes 논문, arXiv 1903.11027](https://arxiv.org/abs/1903.11027), [nuscenes-devkit](https://github.com/nutonomy/nuscenes-devkit), [py123d nuScenes 안내(라이선스)](https://autonomousvision.github.io/py123d/datasets/nuscenes), [fiery DATASET.md(용량)](https://github.com/wayveai/fiery/blob/master/DATASET.md)
- D3: [Waymo Open Dataset 소개](https://waymo.com/open/about), [waymo-open-dataset 저장소](https://github.com/waymo-research/waymo-open-dataset), [TFDS waymo_open_dataset](https://www.tensorflow.org/datasets/catalog/waymo_open_dataset)
- D4: [Argoverse 2](https://www.argoverse.org/av2.html), [av2 사용자 안내](https://argoverse.github.io/user-guide/getting_started.html)
- D5: [comma2k19 저장소](https://github.com/commaai/comma2k19)
- D6: [nuPlan 논문, arXiv 2403.04133](https://arxiv.org/abs/2403.04133), [nuplan-devkit 데이터 안내](https://github.com/motional/nuplan-devkit/blob/master/docs/dataset_setup.md), [py123d nuPlan 안내(라이선스)](https://autonomousvision.github.io/py123d/datasets/nuplan)
