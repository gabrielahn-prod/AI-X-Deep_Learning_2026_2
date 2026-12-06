# 모델 코드

| 모델 | 실행 코드 | 가중치·결과 |
| --- | --- | --- |
| 출발 T-60 XGBoost | [XGBoost/README.md](XGBoost/README.md) | [선택된 모델 한 세트](XGBoost/best/README.md), [최종 예측](../results/XGBoost/README.md) |
| 05:30·출발 T-60 Transformer | [transformer/README.md](transformer/README.md) | [평가·예측·T-60 체크포인트](../results/Transformer/README.md) |

`probability_metrics.py`는 두 모델이 공유하는 평가 함수입니다. 각 모델의 `test_*.py`는 분할, 누수 경계, 모델 저장·복원 등 최종 동작을 검증하므로 함께 유지합니다. `test_tuning.py`도 현재 XGBoost의 T-60 집계·검증 분할·보정·경보를 검사하는 테스트입니다.

입력은 [Data/](../Data/README.md), 보존한 결과는 [results/](../results/README.md), 새 실행 결과는 `results/runs/`에 둡니다. XGBoost 담당은 안태영, Transformer 담당은 정민엽입니다.
