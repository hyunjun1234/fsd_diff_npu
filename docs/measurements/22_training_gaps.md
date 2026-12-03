# 학습 파이프라인 빈칸 채우기

이 문서는 학습 파이프라인(training/)의 남은 빈칸 다섯 가지(INT8 하락폭 측정 도구, 세그 모델 변환, DX-M1 PPU 출력 정리, 회차 배포 시험, 문서)를 채우고 맥과 파이에서 확인한 기록입니다. 작업일은 2026-12-01이고, 장비는 맥북(/usr/bin/python3 3.9.6)과 라즈베리파이 5(Hailo-8, HailoRT 4.23.0, DX-M1, DX-RT 3.4.2, 방열판과 팬 없음)입니다. GPU가 필요한 학습과 Hailo DFC, DX-COM 변환은 돌리지 않았고 명령만 만들었습니다. 인터넷에서 내려받은 것은 없습니다.

## 요약

| 항목 | 결과 | 조건 |
|---|---|---|
| 맥 시험 전체 | 491 통과, 5 건너뜀 | /usr/bin/python3 -m pytest -q |
| 파이 시험 전체 | 493 통과, 3 건너뜀 | .venv, 195.7초, 진짜 dx_engine 시험 포함, 마지막 코드로 다시 돌림 |
| 새 시험 | 23개(맥, 파이 모두 통과) | tests/test_training_gaps.py, training/tests/test_training_gaps.py |
| NPU 예측 덤프 | Hailo, DX PPU, DX 원시 모두 22장 txt | 각 실행 2초 이내 |
| DX 원시 출력 대 PPU 일치도 | mAP50 0.999, mAP50-95 0.998 | PPU 점수 0.4 이상을 임시 정답, COCO 80 |
| r000 섀도 실행 | 15초, 239프레임, 종료 코드 0 | 기본 Hailo r000, 섀도 DX-M1 r000 |
| 최고 온도 | DX-M1 81도, Hailo-8 83.2도 | 섀도 실행 직후 |

로그와 원자료는 out/measure/22_*에 있습니다. 거리 값은 카메라 보정 전이라 보지 않았습니다.

## 1. INT8 하락폭 측정 도구

scripts/dump_npu_preds.py를 새로 만들었습니다. 이미지 폴더(또는 파일, 글롭)를 Hailo HEF나 DX-M1 dxnn으로 한 장씩 돌려 `<프레임 이름>.txt`(클래스 cx cy w h 점수, COCO 번호)와 meta.json을 남깁니다. 상자가 없는 프레임도 빈 txt를 남겨, 덜 돌린 폴더와 구분됩니다. 기본 문턱값은 서버 FP32 평가와 같은 점수 0.001, NMS IoU 0.7, 최대 300개입니다. `--max-frames`와 `--max-seconds`로 끝나는 조건을 둡니다.

training/evaluate.py에는 두 가지를 더했습니다. `--reference fp32`를 주면 고정 시험 세트에서 기준 모델과 나머지(파이 예측 폴더)를 같은 지표로 비교해 eval/int8_fp32.md, json을 씁니다. 회차 비교 결과(eval.md)와 meta.json은 건드리지 않습니다. 모든 모델에 같은 점수 하한(`--score-floor`, 기본 0.2)을 줍니다. Hailo yolov8s_h8.hef는 NMS가 HEF 안에 있어 점수 0.2 아래 상자를 내지 않기 때문입니다. 예측 txt가 없는 프레임이 있으면 멈추고 `--allow-missing`일 때만 0개로 셉니다. `--gt-dir`를 주면 회차 설정 없이 한 예측 폴더를 임시 정답으로 두고 폴더끼리 비교합니다(`--all-classes`로 COCO 80 클래스).

파이 형식 확인에는 out/measure/01_frame_cam0.jpg, 01_frame_cam1.jpg와 out/rec/room_100의 front, rear 각 10장(0, 10, ..., 90번), 모두 22장을 썼습니다(파이 out/tmp/22_imgs).

| 모델 | 상자 수(점수 0.001 이상) | 한 장 평균 시간 |
|---|---|---|
| yolov8s_h8.hef (Hailo-8) | 137 | 12.6 ms |
| yolov8-s_640x640_ppu.dxnn (DX-M1 PPU) | 1215 | 19.6 ms |
| yolov8-s_640x640.dxnn (DX-M1 원시 출력, CPU NMS) | 1338 | 57.3 ms |

Hailo 상자 수가 적은 것은 HEF 안의 문턱 0.2 때문입니다. 시간은 전처리와 후처리를 포함한 한 장씩 실행 값이고 데모의 카메라 2대 묶음 실행과 조건이 다릅니다.

evaluate.py `--gt-dir`로 읽은 결과입니다. 방에는 사람과 차가 없어 COCO 80 클래스로 쟀고, 사람 라벨이 아니므로 정확도가 아니라 두 NPU의 일치도입니다. 점수 하한은 0.2, 재현율은 점수 0.4, IoU 0.5 기준입니다.

| 임시 정답(점수 0.4 이상) | 비교 모델 | mAP50, mAP50-95 |
|---|---|---|
| Hailo (상자 71개) | DX PPU | 0.902, 0.892 |
| Hailo (상자 71개) | DX 원시 | 0.901, 0.887 |
| DX PPU (상자 92개) | DX 원시 | 0.999, 0.998 |
| DX PPU (상자 92개) | Hailo | 0.944, 0.925 |

두 NPU 사이 차이는 대부분 의자입니다. Hailo를 정답으로 두면 DX PPU의 의자 재현율이 0.789, DX PPU를 정답으로 두면 Hailo의 의자 재현율이 0.508입니다. 같은 의자에 두 NPU가 매기는 점수가 0.4 근처에서 갈리기 때문으로 보입니다(확인 필요). 표는 out/measure/22_agree_hailo_gt.md, 22_agree_ppu_gt.md에 있습니다. 서버 FP32와의 비교는 학습 서버와 사람 라벨 시험 세트가 생긴 뒤에 합니다.

## 2. 세그 모델 변환

training/export_npu.py에 `--seg`를 더했습니다. 기본은 명령만 출력하고, 실행하면 seg_commands.sh, Hailo 모델 스크립트(.alls), DX-COM json, Hailo 보정 묶음(npy), DX-COM 보정 이미지 폴더를 만듭니다. 명령은 ONNX 내보내기(training/train_seg.py `--export-onnx`, 출력 (1, 2, H, W) 로짓), `hailo parser onnx`, `hailo optimize`(모델 스크립트 포함), `hailo compiler`, `dxcom`, 체크섬, rsync 순서입니다.

파이는 세그 입력을 단순 리사이즈한 uint8 RGB로 넣으므로, 정규화(mmseg 평균과 표준편차)를 Hailo는 alls의 normalization으로, DX-COM은 전처리 목록으로 모델 안에 넣게 했습니다. 보정 이미지도 단순 리사이즈 RGB로 만들고, 검출의 회색 레터박스는 쓰지 않습니다. 입력 크기 기본은 512x1024(`export.seg_imgsz`)입니다.

파이 쪽에는 `npu.seg_num_classes`(기본 null, 확인 안 함)를 더했습니다. 값을 적으면 HailoBackend와 DXM1Backend가 첫 세그 출력에서 채널 수나 클래스 번호, road_classes 범위를 확인하고 틀리면 이유를 적은 오류를 냅니다. 재학습 2 클래스 모델은 `seg_num_classes: 2`, `road_classes: [0]`로 씁니다. 2 클래스 로짓(DX (1,2,H,W), Hailo (H,W,2))에서 도로 마스크가 맞게 나오는지, 채널 수가 틀리면 멈추는지 가짜 엔진으로 시험했습니다. 파이에 세그 HEF가 없어 Hailo 세그 경로는 함수 시험만 했습니다.

## 3. DX-M1 PPU 출력 형식

scripts/probe_dxm1.py는 PPU 모델이면 출력을 상자 구조체로 풀어 정리한 `ppu_summary`를 더 적습니다. 공식 yolov8-s_640x640_ppu.dxnn에 01_frame_cam0.jpg를 레터박스해 넣은 결과(out/measure/22_probe_ppu.json)입니다.

| 항목 | 값 |
|---|---|
| 정보 조회 | 이름 BBOX, dtype BBOX, shape [8400], elem_size 32 |
| 실제 출력 | (1, 344, 32) uint8 하나 |
| 필드 | x, y, w, h, grid_y, grid_x, box_idx, layer_idx, score, label, pad |
| 좌표 범위 | x 14.5~625.2, y 119.1~529.7 (640 입력 픽셀, 중심) |
| 점수 범위 | 0.001~0.787 (장치 문턱 0.001) |
| layer_idx, box_idx | 모두 0 |
| 점수 0.25 이상 NMS 후 | 8개 |
| 속도(10회) | 동기 64.8, 비동기 4개씩 106.0 장/초 |

y 범위가 640 전체가 아니라 119~530인 것은 4:3 영상을 레터박스한 위아래 여백 때문입니다. 공식 모델 안 compile_config의 PPU 항목은 `"ppu": {"type": 1, "num_classes": 80, ..., "conf_thres": 0.001}`입니다(docs/measurements/09_npu_models.md). 우리 DX-COM json에 넣을 PPU 항목 형식은 확인 필요로 남깁니다.

PPU 없이 만든 재학습 모델은 출력이 (1, 84, 8400)이고 DXM1Backend가 `is_ppu()` 거짓을 보고 CPU에서 풀어 NMS합니다. 같은 상자 네 개를 PPU 구조체와 원시 출력 두 모양((1,84,8400), (1,8400,84))으로 만들어, 점수 0.25와 0.4에서 클래스, 점수, 좌표(레터박스 되돌림 포함)가 같은지 시험했습니다. 파이 실측에서도 공식 원시 출력 모델이 PPU 판과 거의 같았습니다(mAP50 0.999, tv 재현율 0.909로 11개 중 1개 놓침). 이것은 공식 원시 모델로 본 결과이고, 우리 json으로 만든 dxnn은 첫 변환 때 probe_dxm1.py로 출력 모양을 확인해야 합니다.

## 4. 회차 배포 시험

export_npu.py가 파이에서 할 명령(체크섬 확인, 두 방향 섀도 비교, 기본 회차 바꾸기, 되돌리기)을 화면과 commands.sh 끝에 주석으로 적게 했습니다. 서버에서 commands.sh를 실행해도 이 줄은 돌지 않습니다. 설정 파일을 고치지 않고 회차를 고르도록 run_demo.py에 `--det-round`, `--shadow-round`를 더했고, 시작할 때 기본 모델 경로도 찍게 했습니다. 설정 변경 sed 명령은 설정 사본에 돌려 회차 두 줄만 바뀌는지 시험했습니다.

파이에서 기존 파일을 복사해 0회차를 이름 규칙대로 두었습니다. sha256이 원본과 같습니다(out/measure/22_r000_sha256.txt).

```
cp -n models/yolov8s_h8.hef models/yolov8s_r000.hef
cp -n models/dxnn/yolov8-s_640x640_ppu.dxnn models/yolov8s_r000.dxnn
```

configs/two_cam_current.yaml은 0회차를 `models.rounds`에 예전 경로로 등록하고 있어 그대로는 r000 파일을 쓰지 않습니다. 그래서 rounds 항목을 뺀 사본(파이 out/tmp/two_cam_r000.yaml)으로 돌렸고, 이 사본에서 기본과 섀도 모델이 모두 yolov8s_r000.hef, yolov8s_r000.dxnn으로 정해지는 것을 확인했습니다(out/measure/22_r000_resolve.txt).

```
timeout -s INT -k 10 40 python3 scripts/run_demo.py --config out/tmp/two_cam_r000.yaml --backend hailo --shadow --det-round 0 --shadow-round 0 --replay out/rec/room_100 --headless --duration 15 --shadow-csv out/measure/22_shadow_r000.csv --health-csv out/measure/22_shadow_r000_health.csv --health-interval 10 --hailo-stop-temp 95
```

| 항목 | 값 |
|---|---|
| 프레임 | 239 (15초, 10초 구간 15.6 FPS) |
| 섀도 모델 | models/yolov8s_r000.dxnn, 평균 26.0 ms |
| 상자 수 | 기본 0, 섀도 0 (점수 0.4, 주행 6 클래스) |
| 온도 | Hailo-8 80.7도에서 83.2도, DX-M1 78도에서 81도 |

반대 방향(기본 DX-M1 r000, 섀도 Hailo r000)도 15초 돌렸습니다. 종료 코드 0, 113프레임(7.5 FPS), 섀도 평균 19.0 ms였고, health csv에 Hailo 온도가 81.0도에서 82.2도로 기록되어 이 방향에서도 --hailo-stop-temp가 동작할 수 있습니다. DX-M1은 77도에서 82도로 올랐습니다(out/measure/22_shadow_r000_dxm1.*).

방 녹화에는 사람과 차가 없어 두 쪽 모두 상자가 0개입니다. 이 실행은 이름 규칙, 회차 옵션, 섀도 csv 기록이 이어지는지 본 배선 확인이고, 두 모델의 일치도는 1장의 표가 보여 줍니다.

## 5. 문서

docs/training_pipeline.md에 10장(INT8 하락폭 측정)과 11장(세그 모델 변환)을 더하고, 9장의 PPU 설명, 섀도 비교와 설정 변경 명령, 확인 필요 목록을 고쳤습니다. 되돌리기와 확인 필요 목록은 12장, 13장으로 밀렸습니다.

## 6. 발열 기록

DX-M1을 쓰는 실행은 모두 30초 이내였고 실행 전후 온도를 기록했습니다(out/measure/22_dx_temp.log). 최고는 섀도 실행 직후 81도였습니다. 그 뒤 마지막 파이 시험 전에는 77도로 내려와 있었고 시험 뒤에도 77도였습니다. Hailo-8은 실행 전 80.6~80.8도로 85도 아래였고(22_hailo_temp.log), 섀도 실행 중 최고 83.2도였습니다.

## 7. 사람이 할 일

sudo가 필요한 일은 없습니다. 학습 서버(WSL2)에서 회차를 돌린 뒤 아래를 실행합니다.

```
python3 -m training.train_seg --config training/configs/r001.yaml --run
python3 -m training.export_npu --config training/configs/r001.yaml
python3 -m training.export_npu --config training/configs/r001.yaml --seg
```

결과는 models/r001/seg/, out/training/datasets/r001/export/commands.sh, seg_commands.sh입니다. 그 뒤 docs/training_pipeline.md 10장대로 파이에서 dump_npu_preds.py를 NPU마다 돌리고(DX-M1 30초, Hailo 60초 이내, 전후 dx_temp.py), 서버에서 `python3 -m training.evaluate --config training/configs/r001.yaml --reference fp32 ...`을 실행하면 eval/int8_fp32.md가 생깁니다.

## 8. 확인 필요

1. Hailo HEF 내장 NMS 문턱(0.2)을 HailoRT 4.23에서 실행 중에 낮출 수 있는지
2. DX-COM json의 PPU 항목 형식과, 우리 json으로 만든 dxnn의 출력 모양
3. DFC의 `hailo parser`, `optimize`, `compiler` 옵션 이름과 모델 스크립트 문법, 만들어지는 hef 이름
4. dxcom의 세그 전처리 키(resize mode, normalize)
5. mmseg 1.x에서 `init_model`, `extract_feat`, `decode_head.forward`로 ONNX를 내보내는 방법
6. 두 NPU가 의자 점수를 0.4 근처에서 다르게 매기는 원인
