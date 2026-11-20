# 항공운항 EDA 실행

`eda_flight.py`는 기상 결합 전 국내·국제선 출발 여객편의 지연·결항과 지연원인을 분석합니다. 데이터 정의·품질은 [Data/flight/README.md](../../../Data/flight/README.md), 그래프 설명은 [결과 README](../../../Data/flight/03_EDA_최신/README.md)를 확인하세요.

## 실행

저장소 최상위에서:

```bash
python -m pip install -r Code/EDA/flight/requirements.txt
python Code/EDA/flight/eda_flight.py
```

기본 경로는 코드 파일 위치를 기준으로 찾으므로 다른 작업 디렉터리에서도 사용할 수 있습니다.

| 옵션 | 기본 경로·동작 |
| --- | --- |
| `--data` | `Data/flight/01_팀원에게전달_1/01_국내국제선_전체여객편_기상결합용.csv` |
| `--raw` | `Data/flight/05_항공운항데이터_원본/전체_제주공항_출발_원본통합.csv` |
| `--output` | `Data/flight/03_EDA_최신/` 아래 `figures/`, `results/` |
| `--min-sample` | 항공사·목적지 그래프 최소 비결항 운항편수 1,000건 |

경로를 바꾸려면 `--data <피처CSV> --raw <출발원본CSV> --output <결과폴더>`를 지정합니다. 출발 원본이 없으면 지연원인 그래프만 생략합니다. CSV 입력값을 수정하지 않습니다.

`requirements.txt`는 Data 쪽에서 이 코드 폴더로 옮겼습니다. 지연원인은 사후 정보이며 EDA에만 사용합니다.
