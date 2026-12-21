# ADRIM — 청소년 우울감 위험군 선별 모델

**ADRIM**: Adolescent Depressive Risk Identification Model

> 학교 상담 교사가 한 학기에 전교생의 10%만 우선 상담할 수 있을 때, 수면·스트레스·학업·생활 습관 설문 응답으로 우울감 위험이 높은 학생을 누구부터 만나야 할까?

- **유형:** 분류 (위험군 / 비위험군)
- **결정하는 사람:** 학교 상담 교사
- **정답 열:** `M_SAD` — "최근 12개월 동안, 2주 내내 일상생활을 중단할 정도로 슬프거나 절망감을 느낀 적이 있었습니까?" (2 = 있다 → 위험군)
- **한계:** 우울증 '진단'이 아니라 본인 응답을 바탕으로 한 '우울감 위험군' 선별입니다.

자세한 내용: [주제 카드](docs/cards/주제_카드.md) · [데이터 카드](docs/cards/데이터_카드.md) · [사람 규칙](docs/cards/사람_규칙.md) · [최종 모델](docs/cards/최종_모델.md) · [AI 사용 기록](docs/ai_log.md)

## 폴더 구조

```
ADRIM/
├── README.md
├── CLAUDE.md                  # Claude Code 작업 규칙
├── requirements.txt           # 필요한 라이브러리와 버전
├── preprocessing/
│   ├── drop_columns.py        # 1단계: 쓰면 안 되는 열 11개 제거
│   ├── split_data.py          # 2단계: Train/Valid/Test 70/15/15 층화 분할
│   ├── pipeline.py            # 전처리 Pipeline (빈칸·9999·8888·수면 시각 처리)
│   └── leak_check.py          # 누수 검사: 열 하나씩 Recall@10% (Train)
├── models/
│   ├── compare_models.py      # 3차시: 기준선 2개 + 모델 5개를 Valid로 채점
│   ├── overfit_tree_depth.py  # 4차시: 결정 트리 깊이별 과적합 실험
│   ├── threshold_shift.py     # 4차시: 상담 인원(5~30%)별 재현율·정밀도
│   ├── feature_importance.py  # 4차시: 최종 모델(로지스틱 회귀) 특성 중요도
│   ├── final_test.py          # 5차시: 최종 모델을 Test로 1회 채점 + 혼동행렬
│   └── report_table.py        # 5차시: 순위표에 F1·AUC 추가 + 순위표 막대그래프
├── graphs/
│   ├── eda_graphs.py          # 3단계: 탐색 그래프 2개 그리기
│   ├── eda1_target_ratio.png
│   ├── eda2_stress_vs_risk.png
│   ├── overfit_tree_depth.png # 과적합 그래프
│   ├── confusion_matrix_test.png # Test 혼동행렬
│   └── scoreboard_bar.png     # 순위표 막대그래프
├── docs/
│   ├── ai_log.md              # AI 요청·예상·결과 기록
│   ├── scoreboard.csv         # 모델 순위표 (Valid 7줄 + Test 최종 1줄)
│   ├── report_draft.md        # 보고서 초안 (Google Docs 양식 순서)
│   └── cards/                 # 주제 카드, 데이터 카드, 사람 규칙, 최종 모델
└── data/                      # ⚠️ GitHub에 없음 (.gitignore) - 아래 '데이터 준비' 참고
```

## 실행 환경

| 항목 | 버전 |
|---|---|
| Python | 3.11.9 |
| numpy | 2.4.6 |
| pandas | 3.1.1 |
| scikit-learn | 1.9.1 |
| matplotlib | 3.11.2 |
| xgboost | 3.2.0 |

라이브러리는 한 번에 설치할 수 있습니다.

```bash
pip install -r requirements.txt
```

그래프의 한글은 AppleGothic(맥) → 맑은 고딕(윈도우) → 나눔고딕 순서로, 컴퓨터에 설치된 글꼴을 씁니다.

## 데이터 준비

원시자료는 질병관리청 소유이고 이용 신청 후 받는 자료라서 저장소에 넣지 않았습니다. 직접 받아서 넣어 주세요.

1. [청소년건강행태조사 원시자료 페이지](https://www.kdca.go.kr/yhs/yhshmpg/result/yhsresult/rawDtaList.do)에서 **2025년(제21차) SAS 파일**을 받습니다. (회원가입·이용 신청 필요)
2. 압축을 풀어 `kyrbs2025.sas7bdat` 파일을 아래 위치에 넣습니다.

```
ADRIM/data/original/kyrbs2025.sas7bdat
```

## 실행 순서

ADRIM 폴더에서 차례대로 실행합니다.

```bash
python3 preprocessing/drop_columns.py
```

```bash
python3 preprocessing/split_data.py
```

```bash
python3 graphs/eda_graphs.py
```

```bash
python3 preprocessing/pipeline.py
```

```bash
python3 preprocessing/leak_check.py
```

```bash
python3 models/compare_models.py
```

```bash
python3 models/overfit_tree_depth.py
```

```bash
python3 models/threshold_shift.py
```

```bash
python3 models/feature_importance.py
```

`feature_importance.py`는 값을 여러 번 섞어 보느라 약 2분 걸립니다.

```bash
python3 models/final_test.py
```

`final_test.py`는 `data/test.csv`를 읽는 유일한 코드입니다. 5차시 최종 판정에서 한 번만 실행했습니다.

```bash
python3 models/report_table.py
```

`pipeline.py`는 파일을 만들지 않고, Train으로 전처리기를 학습한 뒤 Valid에 적용해서 검사만 합니다. 모델 코드에서 가져다 씁니다.

## 실행하면 나와야 하는 숫자 (재현 확인용)

| 단계 | 확인할 숫자 |
|---|---|
| `drop_columns.py` | 원본 54,170행 × 147열 → **54,170행 × 136열** |
| `split_data.py` | Train **37,918명** / Valid **8,126명** / Test **8,126명**, 위험군 비율 25.66% / 25.61% / 25.60% |
| `eda_graphs.py` | Train 위험군 **9,728명 (25.7%)**, 스트레스 단계별 위험군 비율 6.9% / 8.1% / 16.5% / 35.7% / 59.7% |
| `compare_models.py` | Valid Recall@10%: 로지스틱 회귀 **0.2633** / 랜덤 포레스트 0.2480 / XGBoost 0.2480 / 사람 규칙 0.2326 / KNN 0.1778 / 결정 트리 0.1557 / 무작위 0.0951 |
| `leak_check.py` | Train에서 열 하나만 쓴 Recall@10% 최고값 `M_STR` **0.2323** |
| `overfit_tree_depth.py` | 결정 트리 Valid Recall@10% 최고: 깊이 4 **0.2446** (Train 0.2364), 제한 없음 0.1557 (Train 0.3898) |
| `threshold_shift.py` | 로지스틱 회귀 상담 20%: 재현율 **0.4450**, 정밀도 **0.5695** (926명 / 1,626명) |
| `feature_importance.py` | 항목별로 섞었을 때 Valid Recall@10% 감소: 스트레스 **0.0799**, 수면 0.0050, 성적 0.0043, 흡연 0.0025, 음주 0.0015, 가정 상황 0.0004 |
| `final_test.py` | Test Recall@10% **0.2630** (547명 / 2,080명), Precision@10% 0.6728 |
| `report_table.py` | 로지스틱 회귀 Valid F1@10% **0.3787**, AUC **0.7708** |
| `pipeline.py` | 입력 135열 → 전처리 후 **249열**, Train·Valid 남은 빈칸 0개, 남은 9999·8888 0개 |

`random_state=42`로 고정되어 있어서 몇 번을 실행해도 같은 숫자가 나와야 합니다.

## 지켜야 할 규칙

- `data/test.csv`는 **최종 판정 때 단 한 번만** 읽습니다. 그 전에는 어떤 코드에서도 읽지 않습니다.
- 전처리 기준값(중앙값 등)은 **Train에서만** 구하고, 전처리는 Pipeline으로 묶습니다.
- 탐색 그래프와 누수 검사도 Train 데이터로만 합니다.

## 진행 상황

| 차시 | 내용 | 상태 |
|---|---|---|
| 1차시 | 문제 정의 (주제 카드, CLAUDE.md) | ✅ |
| 2차시 | 열 제거, 데이터 분할, 탐색 그래프 2개, 전처리 Pipeline, 데이터 카드 | ✅ |
| 3차시 | 기준선 2개 + 모델 5개 비교 (`scoreboard.csv`) | ✅ |
| 4차시 | 과적합 실험, 지표·임계값, 특성 중요도 | ✅ |
| 5차시 | 최종 판정 (Test 1회), 보고서 초안 | ⬜ |
| 6차시 | 교차 재현, 발표 | ⬜ |
