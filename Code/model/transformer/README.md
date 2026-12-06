# 제주공항 Transformer

- **단일 시점 예측**은 05:30 KST에 당일 출도착편의 결항·지연 확률과 지연시간, 하루 결항편 수를 예측한다. `day_transformer.py`에서 학습하고 평가한다.
- **시간별 예측**은 예정 출발 60분 전에 확인된 최근 운항 실적을 반영해 출발편의 결항·지연 확률과 지연시간을 예측한다. `departure_t60_transformer.py`에서 학습과 추론을 실행한다. 공동 학습의 평가 기간은 [T-60 XGBoost](../XGBoost/README.md)와 같다.

두 모델은 당일 시간표를 하나의 시퀀스로 처리하는 [공통 인코더](<제주공항 0530 딥러닝 아키텍처 상세 설계도 (인코더·FFN 보강판, 논문 문체).html>)를 사용한다.

## 입력 파일

| 파일 | 내용 |
| --- | --- |
| [Data/flight/dataset.csv](../../../Data/flight/dataset.csv) | 항공편 679,007편의 시간표와 라벨(`status`, `mask`). 2023-01-01~2026-11-20 |
| [Data/model/dl_inputs.csv.gz](../../../Data/model/README.md) | 같은 항공편의 입력 벡터. 운항 49열, 기상 예보 26열, 기상특보 7열 |

두 파일은 `id`로 연결한다. 두 스크립트 모두 `--flights`와 `--inputs`로 다른 파일을 지정할 수 있다. 공유 입력과 로컬 시간순 평가 입력은 계획 시각 4행과 파생 피처 6행이 다르다. 보고서 결과를 재현하려면 보정된 실험 입력을 사용한다.

## 설치와 테스트

```sh
python3 -m venv .venv
.venv/bin/pip install -r Code/model/transformer/requirements.txt
.venv/bin/python -I Code/model/transformer/test_day_transformer.py
.venv/bin/python -I Code/model/transformer/test_departure_t60_transformer.py
```

두 테스트는 합성 데이터로 모델 출력, 손실, 예측 시점별 입력 제한과 체크포인트를 확인한다.

## 단일 시점 예측

모두 저장소 최상위에서 실행하며, 학습이 포함되어 시간이 걸립니다. Apple Silicon이면 MPS를 씁니다.

| 분할 | 명령 | 용도 |
| --- | --- | --- |
| 연도별 | `python Code/model/transformer/day_transformer.py --split rolling` | 성능 평가. 2025년과 2026년을 각각 시험 기간으로 둡니다. |
| 시간순 | `python Code/model/transformer/day_transformer.py --split ratio --seed 42` | 시간순 평가. 날짜 단위로 학습, 검증, 테스트를 70:15:15에 가깝게 나눈다. |
| 최종 학습 준비 | `python Code/model/transformer/day_transformer.py --split main` | 최종 모델에 쓸 설정(최적 epoch, 보정값, 경보 임계값)을 만듭니다. |
| 전체 자료 학습 | `python Code/model/transformer/day_transformer.py --split final` | 전체 기간으로 다시 학습해 실제 예측용 모델을 저장합니다. 같은 옵션으로 실행한 `main` 결과가 필요합니다. |

| 분할 | 학습 | 검증 | 시험 |
| --- | --- | --- | --- |
| rolling 2025 | 2023년 | 2024년 | 2025년 |
| rolling 2026 | 2023~2024년 | 2025년 | 2026-01-01~11-20 |
| main | 2023~2025년 | 2026-01~10 | 2026-11 |
| final | 2023-01-01~2026-11-20 전체 | (main 결과 사용) | 없음 |

학습, 검증, 시험을 1년 단위로 둔 것은 검증 기간이 한 계절에 몰리면 보정과 경보 임계값이 그 계절에 맞춰지기 때문입니다. 2024년은 앞선 1년을 학습과 검증으로 나눌 수 없어 rolling에서 뺐습니다. `rolling`은 연도별 비교에, `ratio`는 시간순 분할을 사용하는 비교에 쓴다.

## 입력 묶음과 비교 실험

| 옵션 | 입력 | 목적 |
| --- | --- | --- |
| 없음 (기본) | 확정 운항 피처 30개 + 기상 예보 26개 | 기본 모델 |
| `--with-proposed` | + 운항 제안 피처 19개 (연휴, 선행 도착편, 결항 우선순위 등) | 제안 피처의 기여 확인 |
| `--with-warnings` | + 기상특보 7개 (강풍, 대설, 호우 특보와 예비특보) | 특보의 기여 확인 |

두 옵션은 따로 켤 수 있어서 각 묶음의 기여를 나눠 볼 수 있습니다. 구조 실험(ablation)은 `--unidirectional`, `--no-film`, `--no-attn-bias`, `--no-day-head`, `--no-flight-emb`이며 `--split rolling`과 함께 씁니다.

## 결과 파일

보고서에 사용한 지표, 예측 파일과 T-60 가중치는 [공유 실험 결과](result/README.md)에서 확인할 수 있다.

단일 시점 모델은 `Data/model/results/Transformer/day_transformer/` 아래에 분할 방식, 입력 구성, seed를 표시하여 결과를 저장한다.

| 파일 | 내용 |
| --- | --- |
| `*_rolling*.json`, `*_ratio*.json`, `*_main*.json` | fold별 시험 지표와 base-rate 모델(항공사 × 시 × 월) 지표 |
| `*_predictions.csv.gz` | 항공편별 결항, 지연, 정상 확률과 경보 단계(`없음`, `주의`, `유력`) |
| `*_final.pt`, `*_final.json` | 최종 모델 가중치, 딕셔너리, 표준화 값, 보정값, 경보 임계값 |

시험 지표는 다음과 같습니다.

- 결항 AP, 지연 AP, 3클래스 log loss
- 결항 위험 상위 5%의 결항 포착률
- 경보 단계별 precision과 recall
- calibration 표
- 하루 예상 결항 수와 실제 결항 수
- 날짜 단위 bootstrap 95% 신뢰구간

valid 지표는 epoch 선택과 보정에 쓴 기간이라 실제보다 좋게 나옵니다.

## 설계서에 없어 구현에서 정한 것

설계서 10절 "구현 과정(2026-12-02)" 표에 모두 적었습니다. 주요 항목은 다음과 같습니다.

- 학습 중 항공사와 상대 공항도 확률 0.05로 `<UNK>`로 바꿉니다. 항공사를 바꾸면 편명도 함께 바꿉니다.
- 경보 임계값은 검증 기간에서 정합니다. 유력은 precision 0.5 이상인 가장 낮은 값이고, 주의는 recall 0.8 이상인 가장 높은 값입니다.
- 보정 후 평균 결항률이 실제와 20% 넘게 다르면 Platt scaling으로 바꿉니다.

## 시간별 예측

다음은 공동 학습과 저장한 체크포인트의 테스트 기간 추론 명령이다. 실행마다 새 출력 폴더를 지정한다.

```sh
.venv/bin/python -I Code/model/transformer/departure_t60_transformer.py train \
  --seed 42 --epochs 50 --output Data/model/results/Transformer/t60_joint
.venv/bin/python -I Code/model/transformer/departure_t60_transformer.py predict \
  --checkpoint Data/model/results/Transformer/t60_joint/model.pt \
  --output Data/model/results/Transformer/t60_test
```

`--one-vs-rest`를 학습에 지정하면 결항, 지연, 정상 분류기를 각각 학습한다. `predict`에 `--date YYYY-MM-DD`를 지정하면 하루치 기록으로 추론한다. 운항 실적 반영 시점의 영향을 비교하려면 `--event-lag-minutes 10`을 지정한다.
