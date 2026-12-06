# 최종 XGBoost 결과

선택된 모델은 [`model/XGBoost/best/`](../../model/XGBoost/best/README.md)의 `airline_with_backlog` 한 세트입니다.

| 위치 | 내용 |
| --- | --- |
| `lag0/` | 운항 실적 즉시 반영 조건의 항공편별 예측·일별 집계·평가 JSON |
| `lag10/` | 운항 실적을 10분 뒤 반영한 같은 가중치의 민감도 평가 |
| `validation/` | 선택 모델의 검증 예측·일별 집계·피처 중요도·분할 ID |
| `comparison/` | 아침 정보·최근 운항·피처 추가 실험의 요약 JSON. 비교용 모델 가중치는 정리 |

최종 평가 기간은 2026-04-26~2026-11-20입니다. 전체 평가 지표와 선택 기준은 [모델 설명](../../model/XGBoost/best/README.md), 공통 출발편의 Transformer 비교는 [비교 지표](../Transformer/t60_paired_metrics.json)에 있습니다.

보존된 입력은 `Data/model/departure_t60/lag0/`, `lag10/`입니다. 재실행은 [실행 안내](../../model/XGBoost/README.md)를 따릅니다. 예측·일별 집계·검증 CSV는 로컬 보관 자료이며, JSON 평가·선택 근거는 Git으로 공유합니다.
