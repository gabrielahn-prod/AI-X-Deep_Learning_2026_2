# 기상 데이터 EDA

기상 데이터 전처리·탐색적 데이터 분석 코드와 결과를 정리하는 폴더입니다. 기상 변수의 분포와 결항·지연의 관계를 분석합니다. 공항 운영(여객 수요) 데이터도 이 폴더에서 함께 다룹니다.

- **데이터 위치:** [Data/weather/](../../../Data/weather/)
- **마감일:** 2026.11.19(목)

## 코드 (03_EDA/)

| 파일 | 역할 | 입력 → 출력 |
| --- | --- | --- |
| amos_preprocess.py | AMOS 원본 병합·QC·피처 생성 | Data/weather/05_AMOS원본/ → 기상 피처 CSV, 결측구간 CSV |
| eda_weather.py | 기상·공항 운영 EDA 그래프와 집계표 | 기상 피처·여객 CSV → figures/(10개), results/(8개) · `--merged` 시 통합 그래프 c01~c09 |
| merge_flights_weather_airport.py | 항공운항 피처와 기상·공항 운영 피처 결합, 누수 검사 | 48열(또는 46열) 운항 CSV → 98열 결합본 |
| fetch_jeju_hourly_pax.py | 시간대별 예상 탑승객 API 수집 | 공공데이터포털 인증키 필요 (파일에 넣지 말고 로컬에서만 입력) |
| requirements.txt | 필요 패키지 | |

## 실행 방법

프로젝트 최상위 폴더에서 실행합니다. 명령어 전체는 [Data/weather/README.md](../../../Data/weather/README.md)의 "GitHub 배치 및 실행"을 참고하세요.

```bash
python -m pip install -r Code/EDA/weather/03_EDA/requirements.txt
python Code/EDA/weather/03_EDA/eda_weather.py --amos ... --daily ... --hourly ... --out Data/weather/03_EDA_최신/figures --results Data/weather/03_EDA_최신/results
```

그래프의 한글 표시에는 Noto Sans CJK KR 글꼴이 필요합니다(없으면 글자가 깨질 수 있음).

## 주요 결과

- 관측 33,578 / 33,600시간 (99.93%). 돌풍 측풍 25kt 이상 2.71%, 위험기상 전체 4.69%.
- 돌풍 측풍은 겨울(1월 10.15%, 12월 8.92%)과 오후(16시 최대)에 집중.
- 추정 사용 활주로 07 / 25 = 51.1% / 48.9% (실제 사용 기록 아님).
- 위험기상 6시간 이상 연속 구간 61개가 위험기상 시간의 57.6%.
- 공항 운영: 출발 예상 탑승객 피크 17·13·15·20시. 하루 위험기상 11시간 이상인 날 실제 여객은 월 중앙값의 84.5%.
- 결합 후 통합 EDA(위험기상 시 결항률 9.31% vs 0.49% 등)는 [Data/Combined/](../../../Data/Combined/) 참고.
