# 제주국제공항 결항 및 지연시간 예측

2023년 1월~2026년 10월 제주공항 출발 여객편을 대상으로 결항·지연 여부와 지연시간을 예측하는 프로젝트입니다. 예측 기준은 예정 출발 1시간 전(KST)입니다.

## 먼저 볼 곳

| 목적 | 위치 |
| --- | --- |
| 데이터 선택·준비 | [Data/README.md](Data/README.md) |
| 최종 모델링용 데이터·주의사항 | [Data/Combined/README.md](Data/Combined/README.md) — 332,506행 × 132열 |
| 분석 코드·실행 순서 | [Code/EDA/README.md](Code/EDA/README.md) |
| Combined 코드 역할·중복 점검 | [Code/EDA/Combined/README.md](Code/EDA/Combined/README.md) |
| 모델링 담당·진행 상태 | [Code/model/README.md](Code/model/README.md) |
| 최종 XGBoost 모델·실행 | [Code/model/XGBoost/README.md](Code/model/XGBoost/README.md), [선택된 가중치·평가](Data/model/best/XGBoost/README.md) |
| 05:30 Transformer 모델·입력 | [Code/model/transformer/README.md](Code/model/transformer/README.md), [Data/model/README.md](Data/model/README.md) |

## 폴더 구조와 정리 기준

```text
Code/
  EDA/
    flight/          # 항공운항 EDA 코드·의존성
    weather/         # 기상 전처리·결합·공통 EDA 코드·의존성
    Combined/        # 최종 132열 생성·검사·파생 EDA 코드·의존성
  model/             # 모델 학습·평가
    transformer/     # 05:30 Transformer 하루 인코더 코드·설계서
    XGBoost/         # 출발 T-60 최종 모델 학습·추론·입력 생성 코드
Data/
  flight/            # 항공운항 원본·피처·검증·EDA 결과
  weather/           # 기상·공항 운영 원본·피처·검증·EDA 결과
  Combined/          # 최종 결합 CSV·변수사전·EDA 결과
  model/             # 05:30 Transformer 입력 벡터
    best/XGBoost/    # 검증에서 선택한 한 세트의 가중치·설정·평가 (Git 포함)
    results/XGBoost/ # 전체 실험·예측 결과 (로컬 보존, Git 제외)
```

- **데이터·그래프·집계 결과는 `Data/`, 실행 코드·의존성은 `Code/`에 둡니다.**
- 데이터 출처·범위·변수·해석은 해당 `Data/.../README.md`, 실행 방법은 해당 `Code/.../README.md`에 정리합니다.
- 흩어져 있던 노션·공유·수정 기록은 각 설명 폴더의 `README.md`에 접힌 상세 기록으로 통합했습니다. 이전 경로가 적힌 기록은 이력 보존용입니다.
- 원본·전처리 CSV는 로컬에 보관하며 Git 추적에서 제외합니다. 새로 복제한 환경의 데이터 준비는 [데이터 안내](Data/README.md)를 확인하세요.
- XGBoost는 `Data/model/best/XGBoost/`에 명시한 최종 모델 파일만 Git에 포함합니다. 이전 비교·튜닝 스크립트는 `.local/experiments/XGBoost/`에 로컬 보존합니다.

## 프로젝트 목표와 계획

기상 조건, 최근 도착편 지연, 공항 스케줄·혼잡도 등과 결항·지연의 관계를 분석하고, 기준 모델과 후보 모델을 비교·튜닝합니다. 실제 연결 항공기 식별과 탑승 수속 지연 정보는 현재 확보하지 못했습니다.

| 단계 | 담당 | 목표일 |
| --- | --- | --- |
| 데이터 수집·전처리·EDA | 김서현, 장진영 | 2026.11.19 |
| 모델링·튜닝 | 안태영, 정민엽 | 2026.11.26 |
| 개인별 수행 내용 노션 정리 | 전원 | 2026.11.30 |

2026.11.10 회의 참석자: 김서현, 안태영, 장진영, 정민엽. 당시 다음 회의 예정일은 2026.11.17 22:00이었습니다. 위 일정은 계획이며 완료 여부를 뜻하지 않습니다.

각자 작업 브랜치에서 담당 도메인의 코드·데이터·README를 함께 관리합니다. 공통 파일과 데이터 결합 변경은 담당자끼리 공유합니다.

회의에 언급된 `flight-delay-reading-notes.html`은 현재 저장소에 없습니다.
