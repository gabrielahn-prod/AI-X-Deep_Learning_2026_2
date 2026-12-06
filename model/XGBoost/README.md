# 제주공항 출발 1시간 전 XGBoost

예정 출발 **60분 전(KST)**에 제주공항 출발편의 결항 확률, 지연 확률, 운항 시 예상 지연시간을 예측합니다. Git에는 검증 기록에서 선택된 **`airline_with_backlog` 한 세트**만 포함합니다. 결항·지연·지연시간을 담당하는 `.ubj` 3개가 이 한 모델 세트를 구성합니다.

- 최종 가중치·인코더·보정값: [model/XGBoost/best](best/README.md)
- 공통 입력: [Data/model/README.md](../../Data/model/README.md)
- 라벨·시간표: `Data/flight/dataset.csv` (로컬 준비 필요)

## 구성

| 파일 | 역할 |
| --- | --- |
| `XGBoost.py` | 데이터 검사, 학습, 저장 모델 추론·평가 |
| `prepare_departure_t60.py` | 출발편 T-60 입력 및 최근 운항·항공사 도착·출발 적체 피처 생성 |
| `risk_metrics.py` | 검증 구간 경보 임계값 선택 및 경보 평가 |
| `../probability_metrics.py` | Transformer와 공유하는 AP·log loss·일별 결항 평가 |
| `test_xgboost.py`, `test_tuning.py` | 분할·누수 경계·가중치 저장/복원·T-60 집계 검증 |

## 환경 준비

아래 명령은 모두 저장소 루트에서 실행합니다. Python 3.11~3.13을 사용합니다.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r model/XGBoost/requirements.txt
```

macOS에서 `libomp.dylib` 오류가 나면 `brew install libomp`로 런타임을 설치합니다. 저장 모델의 학습 버전은 XGBoost 3.4.1이며 `artifact.json`에 기록되어 있습니다.

## 최종 모델로 재예측

기존 보고서 결과를 재예측할 때는 보관된 `Data/model/departure_t60/lag0/`의 `flights.csv.gz`와 `inputs.csv.gz`를 사용합니다. 10분 조건은 `lag10/`을 사용합니다. 아래는 공통 입력에서 별도 입력을 다시 만드는 예시입니다. 공통 입력과 당시 보정된 실험 입력의 차이로 수치가 달라질 수 있습니다.

먼저 `Data/flight/dataset.csv`와 `Data/model/dl_inputs.csv.gz`를 준비합니다. 시간표의 `actual_time`과 신뢰 가능한 `delay_min`은 **다른 항공편의 과거 운항 이벤트를 재구성할 때** 사용합니다. 예측 대상편의 결과를 피처로 넣지 않습니다.

```bash
.venv/bin/python model/XGBoost/prepare_departure_t60.py \
  --output Data/model/departure_t60/rebuilt_lag0 \
  --event-lag-minutes 0

.venv/bin/python model/XGBoost/XGBoost.py --mode predict \
  --artifact-dir model/XGBoost/best \
  --flights Data/model/departure_t60/rebuilt_lag0/flights.csv.gz \
  --inputs Data/model/departure_t60/rebuilt_lag0/inputs.csv.gz \
  --run-name best_t60_inference
```

기본 추론 기간은 저장된 최종 평가 기간인 **2026-04-26~2026-11-20**입니다. `--predict-all` 또는 `--predict-from`, `--predict-to`로 바꿀 수 있습니다. 생성 결과는 `results/runs/XGBoost/best_t60_inference/`에 저장하고 Git에서 제외합니다. 출력 폴더가 이미 있으면 다른 이름을 사용합니다.

세 확률은 `p_cancel`, `p_delay`, `p_on_time`이며 합은 1입니다. `expected_delay_minutes_if_operated`는 운항을 조건으로 한 분 단위 예측입니다. `flag_cancel`, `flag_delay`는 저장된 위험별 임계값을 적용한 경보이며, 3클래스 최대확률 판정과 별개입니다. 추론에서는 보정값과 임계값을 다시 적합하지 않습니다.

## 같은 설정으로 재학습

아래 설정은 저장된 `training_results.json`의 후보·피처와 일치합니다. 마지막 평가 구간을 채점하지 않고 검증 결과만 저장합니다.

```bash
.venv/bin/python model/XGBoost/XGBoost.py \
  --flights Data/model/departure_t60/rebuilt_lag0/flights.csv.gz \
  --inputs Data/model/departure_t60/rebuilt_lag0/inputs.csv.gz \
  --with-recent-ops --with-recent-airline --with-departure-backlog \
  --n-estimators 400 --delay-n-estimators 1200 \
  --early-stopping-rounds 35 --cancel-weight none --delay-weight none \
  --trials 1 --seed 42 --validation-only --run-name best_t60_retrain
```

학습은 날짜를 유지하는 시간순 약 70%/15%/15% 분할입니다. 중간 검증 구간은 다시 후보 선택·조기 종료 60%, sigmoid 확률 보정 20%, 경보 임계값 선택 20%로 나눕니다. A·B는 AP 최대화, C는 MAE 최소화 기준입니다. 정상·지연·결항 라벨이 있는 편으로 결항을 학습하고, 지연은 실제 운항편으로, 지연시간은 신뢰 가능한 분 단위 정답이 있는 운항편으로 학습합니다. 마스킹 편은 예측에는 남지만 학습·평가에서 제외합니다.

범주 사전은 학습 기간에서만 만듭니다. 수치 0과 결측을 구분합니다. 기본 공통 피처에 최근 30/60분 도착·출발 집계 12개, 같은 항공사 최근 60분 도착 집계 2개, 예정 시각을 15~60분 넘겼지만 출발 확인이 없는 항공편 수 1개를 추가합니다. 특보·제안 피처·최근 변화율은 이 최종 모델에 포함하지 않습니다.

## 성능과 해석 범위

선택 기준과 최종 평가 지표는 [모델 안내](best/README.md)에 있습니다. 최종 예측·검증 결과와 비교 요약은 [results/XGBoost](../../results/XGBoost/README.md), 그래프 재생성 코드는 [EDA/model_results](../../EDA/model_results/README.md)에 있습니다. 이전 이진 실험·후보 비교 스크립트와 중복 체크포인트는 작업 폴더에서 제거했습니다.

최근 운항 이벤트의 이용 가능 시각을 기록 시각 + 보고 지연으로 가정합니다. 당시 시간표 스냅샷은 모든 날짜에 검증되지 않았습니다. 과거 확정표로 재구성한 평가라는 한계는 [데이터셋 구축 보고서](<../../Data/flight/제주공항 0530 예측 데이터셋 구축 보고서.md>)에도 설명되어 있습니다.

## 검증

```bash
.venv/bin/python -m unittest discover -s model/XGBoost -p 'test_*.py'
.venv/bin/python model/transformer/test_day_transformer.py
```

두 번째 명령에는 Transformer 폴더의 의존성도 필요합니다.
