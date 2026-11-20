# 기상·공항 운영 전처리와 공통 EDA 실행

데이터 출처·변수·품질은 [Data/weather/README.md](../../../Data/weather/README.md), 최종 결합본은 [Data/Combined/README.md](../../../Data/Combined/README.md)를 확인하세요.

## 코드 역할

| 파일 | 역할 |
| --- | --- |
| `amos_preprocess.py` | AMOS 원본 병합·중복 시각 제거·전체 시간축 재색인·기상 피처 생성 |
| `merge_flights_weather_airport.py` | 항공편 48열 + 시간별 기상·공항 운영 → 98열 중간 결합본 |
| `eda_weather.py` | 기상 7개·공항 운영 3개 그래프 및 집계표. `--merged` 지정 시 통합 9개 추가 |
| `fetch_jeju_hourly_pax.py` | 예상 탑승객 API 수집 보조 코드. 인증키·요청 기간 등 로컬 설정 필요 |
| `requirements.txt` | 설치 패키지 |

## 설치 및 기상·공항 운영 EDA

저장소 최상위에서 실행합니다. 한글 그래프에는 나눔·Noto·AppleGothic 등 한글 글꼴이 필요하며, 설치된 글꼴을 자동 선택합니다.

```bash
python -m pip install -r Code/EDA/weather/requirements.txt
python Code/EDA/weather/eda_weather.py \
  --amos Data/weather/01_기상공항피처/01_제주공항_기상피처_AMOS_시간별.csv \
  --daily Data/weather/06_공항운영_원천정리/06_제주공항_일별여객수_정리본.csv \
  --hourly Data/weather/06_공항운영_원천정리/07_제주공항_시간대별_예상탑승객_정리본.csv \
  --out Data/weather/03_EDA_최신/figures \
  --results Data/weather/03_EDA_최신/results
```

`--out`은 PNG 위치, `--results`는 CSV·실행요약 위치입니다. 통합 EDA는 아래와 같이 실행합니다. 이 명령은 참고용 기상·공항 운영 10개와 통합 9개를 함께 만듭니다.

```bash
python Code/EDA/weather/eda_weather.py \
  --amos Data/weather/01_기상공항피처/01_제주공항_기상피처_AMOS_시간별.csv \
  --daily Data/weather/06_공항운영_원천정리/06_제주공항_일별여객수_정리본.csv \
  --hourly Data/weather/06_공항운영_원천정리/07_제주공항_시간대별_예상탑승객_정리본.csv \
  --merged Data/Combined/Data/제주공항_최종결합_132열.csv \
  --out Data/Combined/figures --results Data/Combined/results
```

Combined의 `make_figures_수정.py`에 있던 기상 미결합 제외, 관측 공백별 위험기상 구간 분리, 전날 여객 비율 결측 제외를 이 공통 코드에 반영했습니다. 기존 기상 집계 CSV 8개 생성 기능도 유지합니다. c09 집계 CSV도 `--results`에 저장합니다. 재생성한 w03 파일명은 `w03_풍향분포_활주로방향추정.png`이며, 기존 기상 결과의 `w03_풍향분포_사용활주로.png`는 이전 결과로 보존합니다.

## 원천부터 재현할 때만 실행

AMOS 전처리의 출력폴더를 먼저 만든 뒤 실행합니다.

```bash
mkdir -p Data/weather/rebuilt
python Code/EDA/weather/amos_preprocess.py \
  Data/weather/05_AMOS원본 Data/weather/rebuilt
```

출력: `jeju_amos_hourly_features.csv`, `jeju_amos_missing_gaps.csv`. 현재 메인 CSV와 다른 이름으로 생성되므로 비교·확인 후 사용합니다.

```bash
mkdir -p Data/Combined/intermediate
python Code/EDA/weather/merge_flights_weather_airport.py \
  Data/flight/01_팀원에게전달_1/01_국내국제선_전체여객편_기상결합용.csv \
  Data/weather/01_기상공항피처/01_제주공항_기상피처_AMOS_시간별.csv \
  Data/weather/01_기상공항피처/02_제주공항_공항운영피처_국내선_시간별.csv \
  Data/Combined/intermediate/제주공항_결합_98열.csv
```

마지막 파일을 [Combined 파생 생성](../Combined/README.md)에 입력합니다. 기상 결합은 관측시각 ≤ 예측기준시각, 최대 3시간 전까지 허용합니다. 원천의 실제 공개시각 검증은 별도입니다. API 인증키는 코드·저장소에 기록하지 않습니다.
