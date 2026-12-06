# 제주국제공항 결항·지연 예측

제주공항 항공편의 결항 확률, 지연 확률, 예상 지연시간을 예측합니다. 05:30 KST에 당일 운항을 예측하는 Transformer와 예정 출발 60분 전의 최근 운항 정보를 반영하는 XGBoost·Transformer를 제공합니다.

## 폴더 안내

```text
EDA/                        # 최종 전처리·결합·EDA·결과 시각화 코드
  flight/                   # 항공운항 분석
  weather/                  # 기상 전처리·공항 운영·통합 분석
  Combined/                 # 최종 132열 생성·검사·파생변수 분석
  model_results/            # 최종 모델 비교 그래프 생성
model/                      # 최종 학습·추론 코드와 검증 테스트
  XGBoost/
    best/                   # 선택된 모델 한 세트·설정·평가·해시
  transformer/              # 05:30·T-60 모델과 공통 인코더·설계서
  probability_metrics.py    # 두 모델이 공유하는 평가 함수
results/                    # 그래프·집계표·평가·예측 결과
  EDA/                      # flight·weather·Combined 분석 결과
  XGBoost/                  # 최종 lag0·lag10 예측, 검증·선택 근거
  Transformer/              # 보고서에 사용한 평가·예측·T-60 체크포인트
  comparison/               # 최종 비교 그래프 3개
  runs/                     # 새 학습·추론 출력 (생성 시 추가, Git 제외)
Data/                       # 원본·전처리·모델 입력·변수 설명
  flight/
  weather/
  Combined/
  model/                    # 공통 입력과 최종 T-60 입력
  final_mining/             # 기존 운항·기상 분리 데이터
```

## 바로 보기

| 목적 | 안내 |
| --- | --- |
| 데이터 선택·준비 | [Data/README.md](Data/README.md) |
| 전처리·EDA 실행 | [EDA/README.md](EDA/README.md) |
| 모델 구성 | [model/README.md](model/README.md) |
| 최종 XGBoost 실행 | [model/XGBoost/README.md](model/XGBoost/README.md) |
| 선택된 가중치·성능 | [model/XGBoost/best/README.md](model/XGBoost/best/README.md) |
| Transformer 실행 | [model/transformer/README.md](model/transformer/README.md) |
| 결과·비교 그래프 | [results/README.md](results/README.md) |

## 실행

명령은 저장소 최상위에서 실행합니다. Python 3.11~3.13을 사용하며 필요한 작업의 패키지를 설치합니다.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r model/XGBoost/requirements.txt
.venv/bin/python -m pip install -r model/transformer/requirements.txt

# 최종 결합 데이터 구조 검사
.venv/bin/python EDA/Combined/check_final_csv.py

# 최종 XGBoost: 보관된 T-60 입력으로 재예측
.venv/bin/python model/XGBoost/XGBoost.py --mode predict \
  --artifact-dir model/XGBoost/best \
  --flights Data/model/departure_t60/lag0/flights.csv.gz \
  --inputs Data/model/departure_t60/lag0/inputs.csv.gz \
  --run-name best_t60_inference
```

입력 CSV는 로컬 자료이므로 Git 복제만으로 준비되지 않습니다. 입력이 없을 때의 생성 방법은 각 모델 README를 확인하세요. 새 실행은 `results/runs/`에 저장하고 기존 결과와 다른 이름을 사용합니다.

## 데이터와 평가 기준

- **EDA 데이터:** 2023-01-01~2026-10-31 출발 여객편 332,506행 × 132열. [변수·주의사항](Data/Combined/README.md)
- **모델 공통 데이터:** 2023-01-01~2026-11-20 출도착 679,007편의 시간표와 입력 벡터. EDA 데이터와 기간·대상이 다릅니다. [입력 안내](Data/model/README.md)
- **최종 XGBoost:** 검증 구간 일별 지연율 MAE로 선택한 `airline_with_backlog`. 보고 지연 0분 조건의 최종 평가에서 지연 AP 0.562163, 일별 지연율 MAE 3.9269%p입니다.
- **T-60 공통 평가 기간:** 2026-04-26~2026-11-20. 예측 시점·채점 대상이 다른 결과는 직접 순위를 매기지 않습니다. 과거 확정 시간표와 가정한 보고 지연으로 재구성한 평가입니다.

## 정리 기준

2026-12-06 기준으로 실행 코드, 결과, 입력 데이터를 분리했습니다. 최종 코드가 사용하는 공통 모듈·검증 테스트·전처리 코드는 유지합니다. 이전 XGBoost 실험 스크립트, 중복 모델과 임시 검증 산출물은 작업 폴더에서 제거했고, 최종 선택 근거와 보고서 비교 결과는 남겼습니다. Transformer의 과거 비교 지표는 `results/Transformer/`에 보관합니다.

원본·전처리 입력, 최종 가중치와 보존한 결과 파일의 내용은 변경하지 않았습니다. 평가 JSON·모델 manifest 내부의 과거 경로는 생성 당시 기록입니다. `.git/`와 `.venv/`는 버전 관리·실행을 위한 숨김 폴더입니다.
