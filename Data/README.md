# 데이터 안내

원본·전처리·입력 데이터와 변수 설명·품질 기록을 관리합니다. 분석 결과는 [results/](../results/README.md)에 있습니다. 코드와 설치 파일은 [EDA/](../EDA/)에 있습니다.

## 어떤 데이터를 쓰나요?

| 구분 | 역할·규모 | 상세 안내 |
| --- | --- | --- |
| Combined | 항공운항 + 기상 + 공항 운영 + 파생변수, 332,506행 × 132열. 모델링 시작점 | [결합 데이터](Combined/README.md) |
| flight | 기상 결합 전 항공편 피처, 332,506행 × 48열 및 출발·도착 원본 | [항공운항 데이터](flight/README.md) |
| weather | 시간별 기상 38열·국내선 공항 운영 13열, 각 33,600행 및 원천자료 | [기상·공항 운영 데이터](weather/README.md) |
| model | 05:30 Transformer 입력 벡터, 679,007행 × 83열 (2023.01.01~2026.11.20, 05:30 기준). 위 세 데이터와 기준 시각·기간이 다릅니다 | [Transformer 입력](model/README.md) |

`Combined`·기존 flight·AMOS 데이터의 기간은 2023.01.01~2026.10.31이며, 모델 공통 입력·시간표는 2026.11.20까지입니다. `Combined`는 별도 표본이 아니라 `flight`에 `weather`와 추가 피처를 붙인 결과입니다. 세 데이터를 행 방향으로 이어 붙이지 않습니다.

최종 CSV: `Data/Combined/Data/제주공항_최종결합_132열.csv`

## 보관·공유 기준

- 원본·전처리 CSV, Excel, JSON 검증자료와 ZIP은 로컬 보관 대상이며 `.gitignore`로 제외합니다. 압축을 해제한 데이터도 동일합니다.
- 변수사전 CSV 5개와 `results/EDA/`의 최종 집계 CSV는 Git에 포함합니다. README·코드·그래프·기존 실행요약도 포함합니다.
- 저장소 복제만으로 입력 CSV가 준비되지는 않습니다. 팀 공유 자료에서 각 도메인 README에 적힌 경로로 복원하세요. 현재 공유 드라이브 URL은 저장소에 기록되어 있지 않습니다.
- 원본 파일명과 폴더는 유지했습니다. 중복 원본도 검증 근거로 보존했으며, 중복 점검은 [Combined 코드 안내](../EDA/Combined/README.md#중복-점검-결과)에 기록했습니다.
- 기존 EDA 그래프·집계는 `results/EDA/flight/`, `weather/`, `Combined/`로 이동했습니다. 최종 XGBoost 가중치는 `model/XGBoost/best/`, 예측 결과는 `results/XGBoost/`에 있습니다.
- `Data/model/departure_t60/lag0/`, `lag10/`은 최종 XGBoost 재예측용 입력입니다. `Data/final_mining/`의 기존 운항·기상 분리 데이터도 보존합니다.
- `04_변수설명_노션/README.md`와 `Combined/docs/README.md`는 상세 기록입니다. 오래된 설명보다 각 도메인 최상위 README의 현재 경로·상태를 우선합니다.
