# 전처리·결합·EDA 코드

| 폴더 | 역할 | 입력·결과 |
| --- | --- | --- |
| [flight](flight/README.md) | 항공편 단독 EDA | [Data/flight](../Data/flight/README.md) |
| [weather](weather/README.md) | AMOS 전처리, 항공편과 기상·공항 운영 결합, 기상·통합 공통 EDA | [Data/weather](../Data/weather/README.md), [Data/Combined](../Data/Combined/README.md) |
| [Combined](Combined/README.md) | 98열 → 132열 파생변수 생성·검사·추가 EDA | [Data/Combined](../Data/Combined/README.md) |
| [model_results](model_results/README.md) | 최종 모델 비교 그래프 생성 | [results/comparison](../results/comparison/README.md) |

각 도메인 폴더 바로 아래에 Python 코드·`requirements.txt`·`README.md`를 둡니다. 별도의 `03_EDA/`나 `EDA/` 하위 폴더는 두지 않습니다.

## 실행 순서

1. **최종 데이터만 사용할 경우:** Combined README의 CSV 구조 검사부터 실행합니다. 이미 132열에 파생변수가 포함되어 있습니다.
2. **처음부터 재현할 경우:** 기상 전처리 → 항공편 48열 + 기상·공항 운영 결합(98열) → Combined 파생변수 추가(132열) 순서입니다.
3. **그래프를 만들 경우:** 항공편 단독은 `eda_flight.py`, 기상·통합 19개는 `eda_weather.py`, 추가 파생 2개는 `make_derived_eda.py`를 사용합니다.

`Combined`와 `weather`에 나뉘어 있던 유사 EDA 코드는 수정 내용을 반영한 `weather/eda_weather.py` 하나로 통합했습니다. 전처리·결합·파생 생성은 서로 다른 단계이므로 각각 유지합니다.

EDA 담당: 김서현, 장진영. 그래프·집계는 `results/EDA/`, 모델 비교 그래프는 `results/comparison/`에 저장합니다.
