# 최종 모델 결과 시각화

저장소 최상위에서 실행합니다.

```bash
.venv/bin/python -m pip install -r EDA/model_results/requirements.txt
.venv/bin/python EDA/model_results/generate_figures.py
```

`results/XGBoost/comparison/`의 비교 요약, `model/XGBoost/best/selection.json`, `results/XGBoost/lag10/inference_predictions.csv.gz`를 읽어 `results/comparison/`에 그래프 3개를 저장합니다. 항공편별 예측 CSV는 로컬 보관 자료입니다. 한글 글꼴로 AppleGothic을 사용합니다.

기존 그래프를 보존하면서 확인하려면 `--output <새 폴더>`를 지정합니다.
