# 분석·모델 결과

| 위치 | 내용 |
| --- | --- |
| [EDA/flight](EDA/flight/README.md) | 항공운항 그래프 15개·집계·실행요약 |
| [EDA/weather](EDA/weather/README.md) | 기상·공항 운영 그래프 10개·집계·실행요약 |
| [EDA/Combined](EDA/Combined/README.md) | 통합·파생변수 그래프 21개·집계 |
| [XGBoost](XGBoost/README.md) | 최종 모델의 lag0·lag10 예측과 검증·선택 근거 |
| [Transformer](Transformer/README.md) | 보고서의 평가·예측과 T-60 가중치. 과거 비교 지표 포함 |
| [comparison](comparison/README.md) | 최종 모델 비교 그래프 3개 |

새 학습·추론은 `results/runs/` 아래에 실행별 폴더를 만들어 저장하며 Git에서 제외합니다. 입력 데이터는 `Data/`, 학습·추론 코드는 `model/`에서 관리합니다. 기존 평가 JSON에 적힌 파일 경로는 생성 당시 이력이며, 현재 실행 경로는 모델 README를 따릅니다.
