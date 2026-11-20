#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""제주공항 국내선·국제선 출발 여객편 EDA 재현 스크립트.

원본 데이터는 읽기만 하며 결과는 Data/flight/03_EDA_최신/ 아래 figures, results에 저장한다.
실행: python Code/EDA/flight/eda_flight.py
외부 패키지: matplotlib (집계는 Python 표준 csv만 사용)
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # PowerShell/서버/Colab에서 창을 띄우지 않고 PNG 저장
import matplotlib.pyplot as plt
from matplotlib import font_manager


MAIN_NAME = "01_국내국제선_전체여객편_기상결합용.csv"
RAW_NAME = "전체_제주공항_출발_원본통합.csv"
SCOPES = ("DOMESTIC", "INTERNATIONAL")
SCOPE_KO = {"DOMESTIC": "국내선", "INTERNATIONAL": "국제선"}
REASON_MAP = {
    "항공기 연결에 의한 지연": "항공기 연결",
    "공항 및 출입국 절차에 의한 지연": "공항·출입국 절차",
    "여객 및 화물처리에 의한 지연": "여객·화물 처리",
    "항공기 정비에 의한 지연": "항공기 정비",
    "기상에 의한 지연": "기상",
    "운항 기준 및 승무원 관련 지연": "운항기준·승무원",
    "기타 원인에 의한 지연": "기타 원인",
    "항공교통흐름에 의한 지연": "항공교통흐름",
    "지상조업 관련 지연": "지상조업",
    "회항": "회항(원본 원인 표기)",
}


def configure_font() -> None:
    available = {f.name for f in font_manager.fontManager.ttflist}
    for font in ("Malgun Gothic", "AppleGothic", "NanumGothic", "NanumSquare", "UnDotum"):
        if font in available:
            plt.rcParams["font.family"] = font
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 110
    plt.rcParams["savefig.dpi"] = 150


def empty_stats() -> Counter:
    return Counter({"전체": 0, "운항": 0, "지연": 0, "결항": 0})


def add_stats(stats: Counter, cancelled: str, delayed: str) -> None:
    stats["전체"] += 1
    if cancelled == "1":
        stats["결항"] += 1
    else:
        stats["운항"] += 1
        if delayed == "1":
            stats["지연"] += 1


def delay_rate(stats: Counter) -> float:
    return 100 * stats["지연"] / stats["운항"] if stats["운항"] else 0.0


def cancel_rate(stats: Counter) -> float:
    return 100 * stats["결항"] / stats["전체"] if stats["전체"] else 0.0


def save_csv(path: Path, header: list[str], rows) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def stats_rows(groups: dict, key_labels: list[str]) -> list[list]:
    out = []
    for key, v in sorted(groups.items()):
        key = key if isinstance(key, tuple) else (key,)
        out.append([
            *key, v["전체"], v["운항"], v["지연"], v["결항"],
            round(delay_rate(v), 4), round(cancel_rate(v), 4),
        ])
    return out


def write_stats(path: Path, groups: dict, key_labels: list[str]) -> None:
    save_csv(path, [*key_labels, "전체기록", "운항편", "지연편", "결항편",
                    "지연율_운항편분모_pct", "결항률_전체기록분모_pct"],
             stats_rows(groups, key_labels))


def save_figure(path: Path, ylabel: str = "") -> None:
    if ylabel:
        plt.ylabel(ylabel)
    plt.grid(axis="y", linestyle="--", alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def scope_lines(groups: dict, values: list, filename: Path, title: str,
                metric, xlabel: str = "", rotate: int = 0) -> None:
    plt.figure(figsize=(11, 5.2))
    for scope in SCOPES:
        values_y = [metric(groups.get((str(x), scope), empty_stats())) for x in values]
        plt.plot(range(len(values)), values_y, marker="o" if len(values) < 25 else None,
                 markersize=4, label=SCOPE_KO[scope], linewidth=1.8)
    plt.xticks(range(len(values)), values, rotation=rotate)
    if len(values) > 20:
        # 너무 빽빽한 월별 라벨은 약 3개월 간격으로 표시
        ticks = list(range(0, len(values), 3))
        plt.xticks(ticks, [values[i] for i in ticks], rotation=45)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.legend()
    save_figure(filename, "비율 (%)")


def categorical_bar(groups: dict, scope: str, filename: Path, title: str,
                    mode: str, min_operated: int = 1000, top: int = 15) -> None:
    # 적은 표본의 비율이 과장되지 않도록 표본 조건 명시
    subset = [(str(k[0]), v) for k, v in groups.items()
              if k[1] == scope and v["운항"] >= min_operated]
    if mode == "rate":
        subset.sort(key=lambda p: (delay_rate(p[1]), p[1]["운항"]), reverse=True)
        ylabel = "출발 지연율 (%)"
        numbers = [delay_rate(v) for _, v in subset[:top]]
    elif mode == "volume":
        subset.sort(key=lambda p: (p[1]["전체"], p[0]), reverse=True)
        ylabel = "출발 여객편 기록 수"
        numbers = [v["전체"] for _, v in subset[:top]]
    else:
        raise ValueError(mode)
    labels = [k for k, _ in subset[:top]]
    plt.figure(figsize=(10, max(4.6, len(labels) * 0.40 + 1.3)))
    if labels:
        ys = range(len(labels))
        plt.barh(ys, numbers)
        plt.yticks(ys, labels)
        plt.gca().invert_yaxis()
        xmax = max(numbers) or 1
        for i, n in enumerate(numbers):
            label = f"{n:.2f}%" if mode == "rate" else f"{int(n):,}"
            plt.text(n + xmax * 0.01, i, label, va="center", fontsize=9)
        plt.xlim(0, xmax * 1.19)
    else:
        plt.text(0.5, 0.5, "표본 기준을 충족하는 집단이 없습니다", ha="center", va="center")
        plt.axis("off")
    plt.title(f"{title}\n(운항편 {min_operated:,}건 이상, 최대 {top}개)")
    save_figure(filename, ylabel)


def reason_key_from_main(row: dict) -> tuple[str, str, str, str]:
    return (row["scheduled_date"].replace("-", ""), row["flight_no"].strip(),
            row["scheduled_time"].strip(), row["destination"].strip())


def reason_key_from_raw(row: dict) -> tuple[str, str, str, str]:
    return (row["date"].replace("-", ""), row["flight_no"].strip(),
            row["scheduled_time"].strip(), row["other_airport"].strip())


def collect_reason_map(raw_path: Path) -> dict:
    """지연 상태인 원본 기록을 우선 매칭. 동일 운항편의 상충 원인은 따로 처리."""
    reasons = defaultdict(set)
    with raw_path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"date", "flight_no", "scheduled_time", "other_airport",
                    "status", "delay_reason"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"원본 운항실적의 열이 부족함: {required - set(reader.fieldnames or [])}")
        for row in reader:
            if row["status"].strip() == "지연":
                reasons[reason_key_from_raw(row)].add(row["delay_reason"].strip())
    return reasons


def classify_reason(values: set[str] | None) -> str:
    if not values:
        return "원본에서 해당 지연편 확인 불가"
    if len(values) > 1:
        return "원인 표기 충돌(검토 필요)"
    v = next(iter(values))
    if not v:
        return "원인 미기재"
    if v in REASON_MAP:
        return REASON_MAP[v]
    return f"기타 코드·원문: {v}"


def reason_charts(counter: dict, delay_totals: Counter, figs: Path, results: Path):
    labels = sorted({reason for _, reason in counter})
    save_csv(results / "06_국내국제선_지연원인별_집계.csv",
             ["지연원인", "국내선_건수", "국내선_전체지연대비_pct",
              "국제선_건수", "국제선_전체지연대비_pct", "전체_건수"],
             [[reason,
               counter.get(("DOMESTIC", reason), 0),
               round(100 * counter.get(("DOMESTIC", reason), 0) / delay_totals["DOMESTIC"], 3),
               counter.get(("INTERNATIONAL", reason), 0),
               round(100 * counter.get(("INTERNATIONAL", reason), 0) / delay_totals["INTERNATIONAL"], 3),
               counter.get(("DOMESTIC", reason), 0) + counter.get(("INTERNATIONAL", reason), 0)]
              for reason in sorted(labels, key=lambda x: counter.get(("DOMESTIC", x), 0)
                                 + counter.get(("INTERNATIONAL", x), 0), reverse=True)])

    for scope in SCOPES:
        values = [(reason, n) for (s, reason), n in counter.items() if s == scope]
        values.sort(key=lambda p: p[1], reverse=True)
        top = values[:10]
        plt.figure(figsize=(11, 6))
        plt.barh(range(len(top)), [v for _, v in top])
        plt.yticks(range(len(top)), [r for r, _ in top])
        plt.gca().invert_yaxis()
        plt.title(f"{SCOPE_KO[scope]} 출발편 지연 원인 (상위 10개, 미기재 포함)")
        save_figure(figs / f"{SCOPE_KO[scope]}_출발_지연원인.png", "지연편 수 (건)")

    compare = ["항공기 연결", "원인 미기재", "공항·출입국 절차", "기상"]
    x = list(range(len(compare)))
    plt.figure(figsize=(10, 5))
    width = 0.37
    for index, scope in enumerate(SCOPES):
        vals = [100 * counter.get((scope, reason), 0) / delay_totals[scope]
                for reason in compare]
        plt.bar([i + index * width for i in x], vals, width=width,
                label=SCOPE_KO[scope])
    plt.xticks([i + width / 2 for i in x], compare)
    plt.title("국내선·국제선 주요 지연원인 비율 비교")
    plt.legend()
    save_figure(figs / "국내국제선_지연원인_비율비교.png", "전체 지연편 중 비율 (%)")

    plt.figure(figsize=(6.5, 4.6))
    rates = [100 * counter.get((scope, "원인 미기재"), 0) / delay_totals[scope]
             for scope in SCOPES]
    plt.bar([SCOPE_KO[s] for s in SCOPES], rates)
    plt.title("국내선·국제선 지연 원인 미기재율")
    save_figure(figs / "국내국제선_지연원인_미기재율.png", "전체 지연편 중 비율 (%)")


def parse_args():
    root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description="제주공항 국내선·국제선 EDA 일괄 실행")
    parser.add_argument("--data", type=Path, default=root / "Data" / "flight" / "01_팀원에게전달_1" / MAIN_NAME,
                        help="최신 통합 피처 CSV 경로")
    parser.add_argument("--raw", type=Path, default=root / "Data" / "flight" / "05_항공운항데이터_원본" / RAW_NAME,
                        help="출발 원본 통합 CSV 경로(지연원인 분석용)")
    parser.add_argument("--output", type=Path, default=root / "Data" / "flight" / "03_EDA_최신",
                        help="결과 상위 폴더. 기본값: Data/flight/03_EDA_최신/")
    parser.add_argument("--min-sample", type=int, default=1000,
                        help="항공사·목적지 지연율 비교 최소 운항편수(기본 1000)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_font()
    data_path = args.data.expanduser().resolve()
    raw_path = args.raw.expanduser().resolve()
    out_root = args.output.expanduser().resolve()
    figures = out_root / "figures"
    results = out_root / "results"
    figures.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)

    if not data_path.is_file():
        raise FileNotFoundError(
            f"통합 피처 CSV를 찾지 못함: {data_path}\n"
            f"README에 적힌 대로 Data/flight/{MAIN_NAME}에 복사하거나 --data로 경로를 지정해 주세요.")

    yearly = defaultdict(empty_stats)
    monthly = defaultdict(empty_stats)
    hourly = defaultdict(empty_stats)
    airlines = defaultdict(empty_stats)
    destinations = defaultdict(empty_stats)
    scope_totals = defaultdict(empty_stats)
    delay_keys = []  # 지연원인 집계를 위해 지연편의 운항키만 보관
    rows = 0
    with data_path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"route_scope", "scheduled_date", "scheduled_time", "flight_no", "destination",
                    "airline_code", "target_cancelled", "target_delayed_if_operated"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"통합 CSV에서 필요한 열이 없음: {required - set(reader.fieldnames or [])}")
        for row in reader:
            scope = row["route_scope"].strip()
            if scope not in SCOPES:
                raise ValueError(f"알 수 없는 route_scope: {scope!r}")
            date = row["scheduled_date"].strip()
            year, month = date[:4], date[:7]
            hour = row["scheduled_time"].split(":")[0].zfill(2)
            cancelled, delayed = row["target_cancelled"], row["target_delayed_if_operated"]
            if cancelled not in ("0", "1") or (cancelled == "0" and delayed not in ("0", "1")):
                raise ValueError(f"운항 정답값 형식 오류: {date}, {row['flight_no']}")
            for groups, key in (
                (yearly, (year, scope)),
                (monthly, (month, scope)),
                (hourly, (hour, scope)),
                (airlines, (row["airline_code"].strip() or "미확인", scope)),
                (destinations, (row["destination"].strip() or "미확인", scope)),
                (scope_totals, scope),
            ):
                add_stats(groups[key], cancelled, delayed)
            if cancelled == "0" and delayed == "1":
                delay_keys.append((scope, reason_key_from_main(row)))
            rows += 1
    print(f"[1/4] 입력 {rows:,}건: 국내선 {scope_totals['DOMESTIC']['전체']:,}건, "
          f"국제선 {scope_totals['INTERNATIONAL']['전체']:,}건")
    if rows != 332506:
        print("[참고] 기존 기준 332,506건과 다름. 다른 버전의 데이터를 사용했는지 확인해 주세요.")

    write_stats(results / "01_연도별_집계.csv", yearly, ["연도", "구분"])
    write_stats(results / "02_월별_집계.csv", monthly, ["연월", "구분"])
    write_stats(results / "03_시간대별_집계.csv", hourly, ["시간", "구분"])
    write_stats(results / "04_항공사별_집계.csv", airlines, ["항공사코드", "구분"])
    write_stats(results / "05_목적지별_집계.csv", destinations, ["목적지", "구분"])
    years = sorted({key[0] for key in yearly})
    months = sorted({key[0] for key in monthly})
    hours = [f"{i:02d}" for i in range(24)]
    scope_lines(yearly, years, figures / "01_연도별_국내국제선_출발지연율.png",
                "연도별 제주공항 출발 지연율", delay_rate, "연도")
    scope_lines(yearly, years, figures / "02_연도별_국내국제선_출발결항률.png",
                "연도별 제주공항 출발 결항률", cancel_rate, "연도")
    scope_lines(monthly, months, figures / "03_월별_국내국제선_출발지연율.png",
                "월별 제주공항 출발 지연율", delay_rate, "연월")
    scope_lines(monthly, months, figures / "04_월별_국내국제선_출발결항률.png",
                "월별 제주공항 출발 결항률", cancel_rate, "연월")
    scope_lines(hourly, hours, figures / "05_시간대별_국내국제선_출발지연율.png",
                "예정 출발시간대별 지연율", delay_rate, "시간 (KST)")
    for scope in SCOPES:
        kor = SCOPE_KO[scope]
        categorical_bar(airlines, scope, figures / f"{kor}_항공사별_지연율.png",
                        f"{kor} 항공사별 출발 지연율", "rate", args.min_sample)
        categorical_bar(destinations, scope, figures / f"{kor}_목적지별_지연율.png",
                        f"{kor} 목적지별 출발 지연율", "rate", args.min_sample)
        categorical_bar(destinations, scope, figures / f"{kor}_목적지별_운항규모.png",
                        f"{kor} 목적지별 운항 규모", "volume", args.min_sample)
    print("[2/4] 연도·월·시간대·항공사·목적지별 집계표와 그래프 생성 완료")

    reason_notes = []
    if raw_path.is_file():
        reasons = collect_reason_map(raw_path)
        reason_counts = Counter()
        delays = Counter()
        conflict_rows = []
        for scope, key in delay_keys:
            values = reasons.get(key)
            category = classify_reason(values)
            reason_counts[(scope, category)] += 1
            delays[scope] += 1
            if values and len(values) > 1:
                conflict_rows.append([scope, *key, " / ".join(sorted(v or "(미기재)" for v in values))])
        save_csv(results / "07_지연원인_충돌목록.csv",
                 ["구분", "운항일자", "편명", "예정시간", "목적지", "충돌_원인값"],
                 conflict_rows)
        reason_charts(reason_counts, delays, figures, results)
        reason_notes.append(f"지연원인 분석 수행: 국내선 {delays['DOMESTIC']:,}건, "
                            f"국제선 {delays['INTERNATIONAL']:,}건")
        reason_notes.append(f"원인 충돌 항공편 수: {len(conflict_rows)}건")
        reason_notes.append("지연원인은 사후 정보로 EDA에만 사용하며 모델 입력에 넣지 않음")
        print("[3/4] 지연원인 집계 및 비교 그래프 생성 완료")
    else:
        reason_notes.append(f"원본 출발 CSV 미존재: {raw_path}")
        reason_notes.append("지연원인 분석 생략 (원본 파일을 배치하면 자동 생성)")
        print("[3/4] 원본 출발 데이터 없음: 지연원인 분석을 건너뜀")

    notes = [
        "제주국제공항 국내선·국제선 EDA 실행 결과", "=" * 48,
        f"통합 피처 CSV: {data_path.name}",
        f"원본 출발 CSV: {raw_path.name if raw_path.is_file() else '(없음)'}",
        f"전체 출발 여객편: {rows:,}건",
        f"국내선: {scope_totals['DOMESTIC']['전체']:,}건",
        f"국제선: {scope_totals['INTERNATIONAL']['전체']:,}건", "",
        "산식: 지연율 = 지연편 / 비결항 운항편 × 100",
        "산식: 결항률 = 결항편 / 전체 분석 대상 기록 × 100", "",
        "연도별 출발 지연율 / 결항률:",
    ]
    for year in years:
        for scope in SCOPES:
            d = yearly[(year, scope)]
            notes.append(f"  {year} {SCOPE_KO[scope]}: "
                         f"지연율 {delay_rate(d):.2f}%, 결항률 {cancel_rate(d):.2f}% "
                         f"({d['전체']:,}건)")
    notes.extend(["", *reason_notes, "", "주의사항:",
                  "- 2026년은 1~10월만 포함하므로 전체 연도와 절대 건수 비교 주의",
                  "- 항공사·목적지 지연율 그래프는 기본 운항편 1,000건 이상 집단만 표시",
                  "- 결항·지연 정답은 원본 운항상태에 의존하며 외부 검증 완료를 뜻하지 않음",
                  "- 항공사·노선별 차이를 원인·인과관계로 단정하지 않음",
                  "- 모델 학습 입력에는 target_ 열과 지연원인·실제 출발시간 사용 금지",
                  "- 국내선 스케줄 API의 과거 시점 가용성은 별도 검증 필요"])
    (results / "00_실행결과_요약.txt").write_text("\n".join(notes) + "\n", encoding="utf-8")
    print(f"[4/4] 완료! 그래프: {figures} | 집계표: {results}")


if __name__ == "__main__":
    main()
