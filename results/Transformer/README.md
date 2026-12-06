# Transformer 실험 결과

| 평가 | 결과 파일 |
| --- | --- |
| 단일 시점 예측의 연도별 순차 평가 | [지연시간 회귀 도입 전](day_transformer/v1/before_head_d/)과 [도입 후](day_transformer/v1/head_d_legacy/)의 평가 JSON. 2025년과 2026년을 각각 테스트하고 설정마다 seed 0, 1, 2를 사용하였다. |
| 단일 시점 예측의 시간순 평가 | [기본형](day_transformer/v2/base/)과 [운항 피처·기상특보 추가형](day_transformer/v2/proposed_warnings/)의 평가 JSON 및 검증·테스트 운항편별 예측 CSV(gzip). |
| 출발 T-60 평가 | [공동 학습](departure_t60_transformer/t60-v1/joint_e50_seed42/)과 [개별 학습](departure_t60_transformer/t60-v1/one_vs_rest_e50_seed42/)의 학습 기록, 가중치, 운항편별 예측 및 평가 JSON. `lag0`은 운항 실적 즉시 반영, `lag10`은 10분 후 반영 조건이다. |
| XGBoost와의 비교 | [동일 출발편 비교 지표](t60_paired_metrics.json). 예측 시점이 다른 모델의 공통 출발편 비교와 동일 T-60 조건의 비교를 포함한다. |

T-60 모델의 각 실험 폴더에 있는 `model.pt`를 [추론 명령](../../model/transformer/README.md#시간별-예측)의 `--checkpoint`에 지정할 수 있다. 연도별 순차 평가의 보관본은 평가 지표를 제공한다.
