# OpenCV 파노라마 · 객체 검출 프로젝트

연속 사진을 파노라마로 합성하고 그 안에서 기준 물체의 위치를 찾는 프로젝트입니다. SIFT·ORB·ALIKED 세 방법의 정확도와 속도를 비교했습니다.

![파노라마 합성과 객체 검출 흐름: 특징점 매칭 → RANSAC → 파노라마 → 타일 탐색 → 물체 검출](docs/media/panorama_pipeline.gif)

처리 흐름 요약입니다. 장면은 최종 보고서([docs/FinalReport.html](docs/FinalReport.html))의 set01·ALIKED 결과 그림에서 잘라 만들었습니다.

## 한눈에 보기

### 처리 흐름

```mermaid
flowchart LR
    A[연속 사진<br>data/setNN] --> B[특징점 추출·매칭<br>SIFT · ORB · ALIKED]
    B --> C[RANSAC 호모그래피]
    C --> D[파노라마 합성<br>워핑 · 페더 블렌딩]
    D --> E[검출용 축소<br>긴 변 3072px]
    R[기준 물체<br>target.jpg] --> F
    E --> F[Coarse 타일 탐색<br>512px]
    F --> G[Fine 타일 재탐색<br>256px, 상위 후보만]
    G --> H[RANSAC Inlier 검사]
    H --> I[물체 외곽 Polygon<br>원본 좌표로 복원]
```

- 파노라마 합성: `src/panorama/` (담당 김보성)
- 객체 검출: `src/detection/` (담당 양현승)
- SIFT·ORB는 BFMatcher + Lowe Ratio Test, ALIKED는 LightGlue로 매칭합니다.

### 결과 요약

객체 검출: 파노라마 5개 세트 × 조건 7가지(기준, 회전 ±30°, 크기 75%·125%, 밝기 70%·130%) × 방법 3가지 = 105회. CPU 실행, 검출용 파노라마 긴 변 3072px.

| 방법 | 성공 횟수 | 성공률 | 평균 탐색 시간 |
| --- | ---: | ---: | ---: |
| SIFT | 34 / 35 | 97.1% | 0.380초 |
| ORB | 29 / 35 | 82.9% | 0.268초 |
| ALIKED | 35 / 35 | 100.0% | 36.089초 |
| 전체 | 98 / 105 | 93.3% | |

파노라마 합성: 5개 세트의 인접 사진 쌍 15개에서 평균 RANSAC Inlier 비율은 ORB 86.2%, ALIKED 83.2%, SIFT 80.6%였습니다.

**검출 실패와 측정하지 않은 것**

| 구분 | 결과 | 설명 |
| --- | --- | --- |
| 검출 실패(물체가 있는데 못 찾음) | 105회 중 7회 (6.7%) | SIFT 1회(30° 회전, set03), ORB 6회(기준 1회, 75% 축소 1회, 125% 확대 2회, 밝기 70%·130%에서 각 1회), ALIKED 0회 |
| 물체가 없는 장면에서의 오검출 | 측정하지 않음 | 모든 실험 장면에 기준 물체가 들어 있어, 물체가 없는 파노라마에서의 오검출률은 재지 못했습니다 |
| 위치 정확도 | 측정하지 않음 | 성공 여부는 RANSAC Inlier 수(`matching.min_inliers` 이상)로만 판정했습니다. 정답 영역과 겹침(IoU)으로 위치가 맞는지는 확인하지 않아, 엉뚱한 위치를 성공으로 센 경우가 있어도 이 수치로는 드러나지 않습니다. Polygon 위치는 결과 이미지를 눈으로 확인했습니다 |

- SIFT는 30° 회전 조건의 한 세트에서만 실패했고, ORB는 크기 변화에 가장 민감했습니다. ALIKED는 모든 조건에서 성공했지만 CPU에서 가장 느렸습니다.
- 직접 찍은 사진 두 세트(cafeteria, roof)는 직접 구현한 합성이 호모그래피 누적 단계에서 실패했습니다.
- 그래프, 조건별 수치, 실패 사례 분석은 최종 보고서([FinalReport.ipynb](FinalReport.ipynb), [docs/FinalReport.html](docs/FinalReport.html))에 있습니다.

### 실행 환경

| 항목 | 내용 |
| --- | --- |
| OS | Windows (아래 명령은 PowerShell 기준) |
| Python | 3.10 (보고서 노트북 커널 3.10.21) |
| 주요 패키지 | `opencv-python==5.0.0.93`, `numpy==2.2.6`, `pandas==2.3.3`, `matplotlib==3.10.9` |
| GPU | 기본 실행은 CPU만 사용합니다. GPU 실험은 별도 환경(PyTorch 2.7.1 + CUDA 12.8, NVIDIA GPU)이며 [src/gpu_experiment/README.md](src/gpu_experiment/README.md)를 따릅니다 |
| ROS | 사용하지 않습니다 |

### 빠른 실행

```powershell
git clone https://github.com/didgustmd23/OpenCV.git
cd OpenCV
python -m pip install -r requirements.txt
# 연속 사진을 data/set01/ 에 01.jpg, 02.jpg ... 로, 기준 물체를 data/objects/set01/target.jpg 로 넣은 뒤
python -m src.cli.pipeline --input data/set01 --reference data/objects/set01/target.jpg --method sift --max-side 1024
```

- 실험에 쓴 사진은 저장소에 들어 있지 않습니다(`data/`는 빈 폴더). 위 경로에 사진을 직접 넣어야 합니다.
- ALIKED·LightGlue 모델(ONNX)은 `models/`에 들어 있어 따로 받지 않아도 됩니다.
- 자세한 실행 방법은 [4. 실행 방법](#4-실행-방법)에 있습니다.

## 1. 주제

특징점 매칭과 호모그래피를 이용해 연속 사진을 파노라마로 합성하고, 완성된 파노라마에서 기준 물체의 위치를 검출하는 프로젝트입니다. SIFT·ORB·ALIKED 방법의 매칭 정확도와 실행 시간을 비교하고, 회전·크기·조명 변화에 대한 검출 성능도 실험합니다. 과제 안내의 AKAZE는 현재 OpenCV 5.0 환경에서 사용할 수 없어 ALIKED로 대체했습니다.

## 2. 팀 구성과 역할
### 2.1 역활분담
| 구분 | 담당자 | 담당 업무 |
| --- | --- | --- |
| 파노라마 | 김보성 | 연속 사진 데이터 준비, 특징점 매칭·RANSAC 기반 파노라마 합성, 블렌딩 결과 확인 |
| 객체 검출 | 양현승 | 기준 물체-파노라마 매칭, Coarse-to-Fine 타일 탐색, 객체 외곽 Polygon 표시 |
| 공동 작업 | 양현승·김보성 | SIFT·ORB·ALIKED 성능 비교, 회전·크기·조명 변화 실험, 실패 사례 분석, 보고서·발표 자료 작성 |

### 2.2 팀원의 개인별 참여도

- 양현승 50% : 김보성 50%

### 2.3 과제 난이도

- 상

### 2.4 과제 완성도

- 중

## 3. 폴더 구성

```text
src/
├── cli/                       # 실행·관리 진입점
│   ├── main.py                # 개별 기능 테스트·디버그
│   ├── pipeline.py            # 파노라마 → 객체 검출 전체 실행
│   ├── result_cleanup.py      # 생성 결과 정리
│   └── __init__.py            # cli 패키지 표시 파일
├── common/                    # 공통 이미지·설정·경로·로그 기능
│   ├── feature_match.py        # SIFT·ORB·ALIKED 특징점 추출과 매칭
│   ├── image_io.py             # 이미지 읽기·저장·축소
│   ├── logger.py               # 파일·콘솔 로그 설정
│   ├── project_paths.py        # 프로젝트 공통 경로
│   ├── settings.py             # config.json 설정 로드
│   └── __init__.py             # common 패키지 표시 파일
├── panorama/                  # 파노라마 합성·실험·시각화
│   ├── stitcher.py             # 직접 호모그래피 기반 파노라마 합성
│   ├── stitcher_create.py      # OpenCV 내장 Stitcher 비교 구현
│   ├── panorama_experiments.py # 파노라마 세트 일괄 실험·통계 수집
│   ├── panorama_figures.py     # 매칭·합성 결과 Figure 생성
│   └── __init__.py             # panorama 패키지 표시 파일
├── detection/                 # 객체 검출·Tile 탐색·변형·시각화
│   ├── object_finder.py        # 특징점 매칭·호모그래피 기반 객체 검출
│   ├── tile_scanner.py         # Coarse-to-Fine Tile 탐색
│   ├── detection_transforms.py # 회전·크기·조명 실험용 기준 물체 변형
│   ├── detection_experiments.py # 객체 검출 실험 실행 기능
│   ├── detection_figures.py     # 객체 검출 결과 Figure 생성
│   └── __init__.py              # detection 패키지 표시 파일
├── experiment/                # 실험 설정·케이스·실행·결과 집계
│   ├── experiment_runner.py    # 실험 환경설정과 일괄 실행 진입 함수
│   ├── experiment_cases.py     # 기준 물체·파노라마 테스트 세트 탐색
│   ├── experiment_results.py   # CSV 저장과 결과 요약
│   └── __init__.py             # experiment 패키지 표시 파일
├── reporting/                 # Pandas 표·보고서 이미지 변환
│   ├── report_tables.py        # 보고서용 DataFrame·표 스타일 생성
│   ├── report_images.py        # Matplotlib Figure를 보고서 이미지로 변환
│   └── __init__.py             # reporting 패키지 표시 파일
├── gpu_experiment/            # GPU 전용 독립 실험
│   ├── main.py                # GPU 객체 검출·벤치마크 실행 진입점
│   ├── gpu_pipeline.py        # GPU Coarse-to-Fine 객체 검출 흐름
│   ├── gpu_aliked.py          # CUDA ALIKED 특징점 추출
│   ├── gpu_lightglue.py       # CUDA LightGlue 특징점 매칭
│   ├── gpu_detector.py        # GPU 검출 결과·호모그래피 계산
│   ├── gpu_visualization.py   # GPU 검출·매칭 결과 시각화
│   ├── benchmark.py           # CPU·GPU 실행 시간 비교
│   ├── requirements-gpu.txt   # GPU 실험 전용 의존성
│   ├── README.md              # GPU 실험 실행 방법
│   └── __init__.py            # gpu_experiment 패키지 표시 파일
└── __init__.py                # src 패키지 표시 파일

data/
├── objects/                    # 기준 물체: set01/target.jpg ...
└── set01/                      # 파노라마 원본 연속 사진: 01.jpg, 02.jpg, 03.jpg ...

results/
├── panorama/                   # 파노라마 합성 결과
│   └── set01/SIFT/
│       ├── matching/           # raw / 필터 후 / RANSAC 매칭 이미지
│       ├── panorama.jpg
│       ├── panorama_outline.jpg
│       └── matching_stats.csv
│   └── create/set01/           # OpenCV 내장 Stitcher 비교 결과
│       └── panorama.jpg
├── object_detection/           # 객체 검출 결과와 실험 통계
├── matching/keypoint_matches/  # Coarse·Fine 타일 및 최종 후보 매칭 이미지
├── debug/                      # main.py 디버그 결과
└── logs/opencv.log             # 실행 로그
```

## 4. 실행 방법

### 4.1 파노라마 합성만 테스트

연속 사진의 합성 기능만 확인할 때는 `src.cli.main`의 stitch 디버그 모드를 사용합니다. 실행 전 [config.json](config.json)에서 파노라마 매칭 기준, 모델 경로, 결과 폴더를 확인합니다.

```powershell
python -m src.cli.main --mode stitch --input data/set01 --method sift --max-side 1600
```

결과는 `results/debug/panorama/set01/SIFT/`에 저장됩니다. 이 경로는 테스트 전용이므로, 정식 결과인 `results/panorama/`를 덮어쓰지 않습니다.

`stitcher.py`는 명령줄 진입점 없이 `stitch_panorama()`를 제공하는 내부 합성 모듈입니다. SIFT·ORB에는 BFMatcher와 Lowe Ratio Test를, ALIKED에는 LightGlue 매칭을 사용합니다.

### 4.2 파노라마 합성 · 객체 검출 전체 실행

연속 사진을 합성한 뒤, 생성된 파노라마 메모리 이미지에서 기준 물체를 바로 검출합니다.

```powershell
python -m src.cli.pipeline --input data/set01 --reference data/objects/set01/target.jpg --method sift --max-side 1024
```

합성한 파노라마를 다른 경로에도 복사하려면 `--export`를 추가합니다. 기본 결과 경로는 그대로 유지됩니다.

```powershell
python -m src.cli.pipeline --input data/set01 --reference data/objects/set01/target.jpg --method sift --export data/exported_panorama.jpg
```

결과는 아래 위치에 저장됩니다.

```text
results/panorama/{입력_폴더명}/SIFT/                   # 파노라마·인접 사진 매칭 결과
results/object_detection/{입력_폴더명}/SIFT/          # 검출 결과와 요약 JSON
results/matching/keypoint_matches/{입력_폴더명}/SIFT/ # Coarse·Fine Tile과 final_matches.png
```

`config.json`의 `object_detection.save_feature_matches`가 참이면 Coarse·Fine 탐색 타일의 매칭 이미지를 저장하고, `save_final_matches`가 참이면 최종 후보의 `final_matches.png`를 추가로 저장합니다.

### 4.3 노트북 일괄 파노라마 실험

최종보고서용 `FinalReport.ipynb`는 `data/` 아래의 `set01`, `set02` 형식 폴더를 자동 탐색합니다. 발견한 각 세트에 SIFT, ORB, ALIKED를 적용해 파노라마를 만들고, 결과를 `results/panorama/{세트명}/{방법}/`에 분리 저장합니다.

객체 검출 실험까지 이어서 수행하려면 세트 번호를 기준 물체 폴더와 맞춥니다. 예를 들어 `data/set01/`에는 연속 사진을, `data/objects/set01/target.jpg`에는 해당 세트의 기준 물체를 둡니다.

### 4.4 개별 기능 테스트·디버그

`src.cli.main`은 전체 파이프라인을 실행하지 않습니다. 파노라마 합성 또는 완성된 파노라마의 객체 검출을 각각 확인할 때 사용합니다.

```powershell
# 완성 파노라마의 객체 검출 기능만 테스트
python -m src.cli.main --mode detect --scene results/panorama/set01/SIFT/panorama.jpg --reference data/objects/set01/target.jpg --method sift
```

디버그 결과는 `results/debug/` 아래에 저장됩니다.

## 5. 실행 요약 파일: `pipeline_summary.json`

`src.cli.pipeline` 실행이 끝나면 아래 경로에 파노라마 합성과 객체 검출의 핵심 결과를 JSON으로 저장합니다.

```text
results/object_detection/{입력 폴더명}/{METHOD}/pipeline_summary.json
```

예를 들어 `data/set01` 폴더를 SIFT로 실행하면 `results/object_detection/set01/SIFT/pipeline_summary.json`이 생성됩니다.

| 항목 | 설명 |
| --- | --- |
| `input_dir` | 파노라마 합성에 사용한 연속 사진 폴더 |
| `reference_path` | 장면에서 찾을 기준 물체 이미지 |
| `method` | 실행한 특징점 방법(SIFT, ORB, ALIKED) |
| `panorama_path` | 생성된 파노라마 이미지 경로 |
| `panorama_outline_path` | 파노라마 외곽선 확인 이미지 경로 |
| `panorama_matching_stats` | 인접 사진끼리의 비율 검사 전·후·RANSAC 매칭 수 CSV 경로 |
| `panorama_export_path` | `--export`를 지정했을 때 추가 저장한 파노라마 경로. 미지정 시 `null` |
| `detection` | Coarse-to-Fine 객체 탐색 결과 |

`detection`에는 다음 값을 기록합니다.

| 항목 | 설명 |
| --- | --- |
| `is_detection` | 최종 객체 검출 성공 여부 |
| `reference_keypoints` | 기준 물체에서 검출된 특징점 수 |
| `detection_scale`, `detection_size` | 객체 탐색에 사용한 축소 배율과 축소 파노라마 크기 |
| `coarse_checked`, `fine_checked` | 넓은 탐색과 세밀 탐색에서 검사한 타일 수 |
| `elapsed` | 객체 탐색에 걸린 시간(초) |
| `result_path` | 초록색 객체 Polygon이 표시된 검출 결과 이미지 경로 |
| `matching_path` | 최종 후보 타일의 `final_matches.png` 경로. `save_final_matches`가 꺼져 있으면 `null` |
| `tile` | 최종 후보 타일 범위 `[x1, y1, x2, y2]` |
| `match_count` | Ratio Test 또는 LightGlue 후 남은 좋은 매칭 수 |
| `inlier_count`, `inlier_ratio` | RANSAC을 통과한 매칭 수와 그 비율 |

`inlier_count`가 `config.json`의 `matching.min_inliers` 이상이면 검출 성공으로 판단합니다. 메서드별 `elapsed`, `match_count`, `inlier_count`, `inlier_ratio`를 비교하면 속도와 매칭 품질을 보고서 표로 정리할 수 있습니다.

## 6. 실험 결과 CSV

`detection_experiments.py`와 `experiment_results.py`로 기준 물체의 회전, 크기, 밝기를 바꿔 실험하면 아래 두 CSV가 생성됩니다.

```text
results/object_detection/metrics/experiment_records.csv
results/object_detection/metrics/method_condition_summary.csv
```

### 6.1 `experiment_records.csv`

각 **테스트 케이스 × 조건 × 메서드**의 원본 결과를 한 행씩 기록합니다. 실패 사례를 확인하거나 특정 이미지의 검출 결과를 추적할 때 사용합니다. 기본 조건은 검출 결과와 최종 Tile 매칭 이미지를 저장하며, 나머지 변형 조건은 실행 시간을 줄이기 위해 기본적으로 수치만 기록합니다.

| 주요 열 | 설명 |
| --- | --- |
| `case` | 기준 물체와 파노라마를 조합한 테스트 케이스 이름 |
| `condition` | `baseline`, `rotation_plus30`, `scale_075`, `brightness_070` 등 변형 조건 |
| `method` | SIFT, ORB, ALIKED |
| `rotation_deg`, `scale_factor`, `brightness_factor` | 기준 물체 이미지에 적용한 회전각, 크기, 밝기 배율 |
| `detection_scale`, `detection_size` | 탐색에 사용한 축소 파노라마의 배율과 크기 |
| `is_detection` | 해당 조건에서 객체 검출 성공 여부 |
| `keypoints`, `match_count`, `inlier_count`, `inlier_ratio` | 특징점 수와 매칭 품질 지표 |
| `elapsed` | 해당 케이스의 탐색 시간(초) |
| `tile` | 최종 객체가 선택된 파노라마 타일 좌표 |
| `result_path`, `match_image_path` | 검출 Polygon 이미지와 특징점 매칭 이미지 경로 |

### 6.2 `method_condition_summary.csv`

동일한 **메서드 × 조건**의 `experiment_records.csv` 행을 집계한 비교표입니다. 발표·보고서에는 이 파일을 우선 사용합니다.

| 주요 열 | 설명 |
| --- | --- |
| `method`, `condition` | 비교 대상 특징점 방법과 실험 조건 |
| `total_cases` | 해당 조합으로 실행한 전체 케이스 수 |
| `detection_count` | 객체 검출에 성공한 케이스 수 |
| `success_rate` | 성공률 (`detection_count / total_cases`) |
| `mean_elapsed` | 평균 탐색 시간(초) |
| `mean_match_count` | 평균 좋은 매칭 수 |
| `mean_inlier_count`, `mean_inlier_ratio` | 평균 RANSAC Inlier 수와 비율 |

예를 들어 `rotation_plus30` 행의 `success_rate`는 30도 회전에도 해당 방법이 얼마나 안정적으로 물체를 찾는지 나타냅니다. 속도는 `mean_elapsed`, 매칭 신뢰도는 `mean_inlier_ratio`, 검출 안정성은 `success_rate`를 중심으로 비교합니다.

## 7. 공통 설정

프로젝트 공통 값은 `config.json`에서 관리합니다.

- `paths`: 데이터·모델·결과물 폴더
- `models`: ALIKED·LightGlue 모델 파일 경로
- `matching`: Lowe Ratio Test, RANSAC, 최소 Inlier 수
- `object_detection`: 검출용 파노라마 최대 변, 타일 크기·간격·조기 종료 기준
- `panorama`: 파노라마 비율 검사·RANSAC·입력 축소·캔버스 제한
- `pipeline`: pipeline.py의 기본 연속 사진·기준 물체 입력 경로
- `logging`: Python·OpenCV 로그 수준

입력 폴더, 기준 물체/파노라마 조합, 실행 방법처럼 실행마다 달라지는 값은 명령줄 인자 또는 노트북 셀에서 지정합니다.

## 8. 결과 파일 정리

`result_cleanup.py`의 `clear_results()`는 `results/` 아래에서 생성된 파일만 정리합니다. `.gitkeep`, `opencv.log`, 폴더 구조는 유지합니다. 기본값은 삭제하지 않고 대상만 반환하는 미리 보기 모드입니다.

```python
from src.cli.result_cleanup import clear_results

targets = clear_results()             # 삭제 대상 확인
clear_results(dry_run=False)          # 확인 후 실제 삭제
```

## 9. 참고 자료와 출처

- [OpenCV](https://opencv.org/) 5.0: SIFT·ORB 특징점, `BFMatcher`, `findHomography`(RANSAC), `warpPerspective`, 비교용 `cv2.Stitcher_create()`, ALIKED·`LightGlueMatcher`(ONNX 모델 실행)
- ALIKED: Zhao et al., "ALIKED: A Lighter Keypoint and Descriptor Extraction Network via Deformable Transformation" (2023)
- LightGlue: Lindenberger et al., "LightGlue: Local Feature Matching at Light Speed" (ICCV 2023), GPU 실험은 [cvg/LightGlue](https://github.com/cvg/LightGlue) 구현 사용
- Lowe Ratio Test: D. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints" (IJCV 2004)
- GPU 실험: [PyTorch](https://pytorch.org/), [Kornia](https://kornia.org/)
- 데이터: 파노라마 교육용 자료 5개 세트와 직접 찍은 사진 2개 세트(cafeteria, roof)
