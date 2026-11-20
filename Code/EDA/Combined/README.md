# Combined: 최종 결합·파생변수 코드

`Combined`는 **항공운항 + 기상 + 공항 운영을 합친 최종 분석 단계**입니다. 항공편 48열에 기상·공항 운영을 붙인 98열 중간본에 물리·통계·시계열 파생변수 34개를 추가하여 **332,506행 × 132열** CSV를 만듭니다. 학습 모델 코드는 아닙니다.

| 코드 | 역할·필요 입력 |
| --- | --- |
| `build_final_augmented.py` | 98열 중간본 + 시간별 AMOS 피처 → 132열 CSV + QA CSV. 표준 라이브러리 사용 |
| `check_final_csv.py` | 최종 CSV 행·열·고유키 중복·미래 기상 관측·정답 차이 검사. 표준 라이브러리 사용 |
| `make_derived_eda.py` | 132열 CSV → 과거 7일 이동 지연율·3시간 누적 강수 EDA 2개 및 집계 CSV 2개 |
| `requirements.txt` | EDA에 쓰는 패키지 |

최종 CSV·변수 설명·모델링 주의사항은 [Data/Combined/README.md](../../../Data/Combined/README.md)를 확인하세요. 원래 비어 있던 `R.md`는 이 README로 대체했습니다.

## 최종본 검사·추가 EDA

저장소 최상위에서 실행합니다. 최종 CSV가 있으면 중간 결합본을 다시 만들 필요가 없습니다.

```bash
python Code/EDA/Combined/check_final_csv.py
python -m pip install -r Code/EDA/Combined/requirements.txt
python Code/EDA/Combined/make_derived_eda.py \
  Data/Combined/Data/제주공항_최종결합_132열.csv \
  Data/Combined/figures --results Data/Combined/results
```

기본 CSV 검사 경로는 코드 위치를 기준으로 찾습니다. 첫 번째 인자로 다른 CSV를 지정할 수도 있습니다. 추가 EDA는 `--results`를 생략하면 기존 동작대로 그래프폴더에 집계 CSV도 저장합니다.

통합 9개 + 참고 10개 그래프 재생성은 공통 [weather EDA 실행 방법](../weather/README.md#설치-및-기상공항-운영-eda)을 사용합니다.

## 132열을 처음부터 다시 만들 때

먼저 [weather의 결합 명령](../weather/README.md#원천부터-재현할-때만-실행)으로 98열 CSV를 만듭니다. 중간본은 현재 기본 데이터 묶음에 없으며 재현 시 생성하는 파일입니다.

```bash
mkdir -p Data/Combined/rebuilt
python Code/EDA/Combined/build_final_augmented.py \
  Data/Combined/intermediate/제주공항_결합_98열.csv \
  Data/weather/01_기상공항피처/01_제주공항_기상피처_AMOS_시간별.csv \
  Data/Combined/rebuilt/제주공항_최종결합_132열.csv \
  Data/Combined/rebuilt/qa
python Code/EDA/Combined/check_final_csv.py \
  Data/Combined/rebuilt/제주공항_최종결합_132열.csv
```

기존 98열 값과 행 순서를 유지하며 `drv_*` 34열을 추가합니다. 별도 출력폴더에서 기존 최종본과 비교할 수 있습니다.

## 중복 점검 결과

2026.11.20 정리 기준:

| 대상 | 확인·처리 |
| --- | --- |
| `make_figures_수정.py` ↔ `weather/eda_weather.py` | 같은 기상·공항 10개 + 통합 9개 그래프를 만드는 유사 코드. Combined의 결측·연속구간 수정과 weather의 집계 기능을 공통 `eda_weather.py`로 통합하고 중복 파일 제거 |
| Data/weather와 Code/weather의 `requirements.txt` | 내용 완전 동일. Code 쪽 1개로 통합 |
| Data/flight의 `requirements.txt` | 코드 옆 `Code/EDA/flight/`로 이동 |
| `OBS_AMOS_TIM_20261117150410.csv` ↔ `OBS_AMOS_TIM_20261117150433.csv` | `Data/weather/05_AMOS원본/`의 내용 완전 동일한 파일 2개(각 2,412바이트). 수집 원본으로 모두 보존; 전처리의 관측시각 중복 제거로 처리 |
| 통합 항공편 CSV와 국내·국제선 분리 CSV | 같은 항공편을 다른 범위로 제공한 의도적 중복. 비교·개별 분석용으로 보존; 서로 이어 붙이지 않음 |
| API 제외 비교 CSV | API 피처 포함·제외 실험용. 메인과 같은 항공편이지만 열 구성이 달라 보존 |
| 기상·공항 그래프 10개 (weather / Combined) | 같은 분석 주제를 두 묶음에 담은 결과물. 이미지 바이트는 서로 달라 기존 결과를 보존; 재현 코드는 공통화 |
| 노션·공유 안내·수정 메모 | 각 데이터 설명 폴더의 README에 통합. 현재 안내와 과거 기록을 구분 |

최종 132열의 `drv_*`는 기존 30일 지연율·직전 1/3시간 도착 지연율을 다시 만든 것이 아니라, 다른 기간·정의의 피처입니다. 다만 반대 방향 활주로의 측풍 크기나 기존 기상 피처와 의미가 겹치는 변수는 있으므로 [변수사전](../../../Data/Combined/docs/최종132열_변수사전.csv)을 보고 모델 입력을 선택합니다.

## 정리 후 검증 (2026.11.20)

- 최종 CSV 구조 검사 통과: 332,506행 × 132열, 고유키 중복 0건, 미래 시각 기상 관측 0건. 기존 미확정 지연 판정 440건은 유지했습니다.
- 항공편 48열 메인과 최종 132열의 공통 열을 332,506행 전수 비교했습니다. 항공편 키·순서는 같고, 숫자 표기 차이(`1` / `1.0` 등)를 제외한 값 차이는 없었습니다.
- 국내선 301,109행·국제선 31,397행 분리본도 메인과 공통 열의 값·순서가 같았습니다. 분리본을 다시 붙일 필요가 없습니다.
- 임시 폴더에서 항공편 그래프 15개, 기상·통합 그래프 19개, 파생 그래프 2개를 생성했습니다. 기존 이름으로 대조 가능한 항공 집계 7개·기상 집계 8개·파생 집계 2개는 기존 CSV와 바이트까지 같았습니다.
- 원래 `Data/`의 CSV·그래프·기타 자료 154개는 해시 비교로 내용이 그대로임을 확인했습니다. 설명 문서와 설치 파일만 통합·이동했으며 원본 데이터는 삭제하지 않았습니다.
