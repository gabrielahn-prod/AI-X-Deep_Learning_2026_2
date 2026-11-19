"""항공운항 피처(46열 국내선 또는 48열 국내+국제선) + 기상(AMOS) + 공항 운영 피처 결합

사용:
  python merge_flights_weather_airport.py <운항피처CSV> 01_제주공항_기상피처_AMOS_시간별.csv \
         02_제주공항_공항운영피처_국내선_시간별.csv <출력CSV>

결합 규칙
- 기상: prediction_cutoff_kst(예정 출발 1시간 전) '이전'에 관측된 마지막 정시 관측값 (as-of backward, 최대 3시간)
- 공항 운영: scheduled_date + scheduled_hour 로 결합. 국내선(DOMESTIC)만 결합하고 국제선은 빈칸(0으로 채우지 않음)
- target_* 열은 그대로 두며 입력 피처로 쓰지 않는다.
"""
import sys
import pandas as pd

FLT, WX, AP, OUT = sys.argv[1:5]

f = pd.read_csv(FLT, encoding="utf-8-sig", low_memory=False)
need = {"scheduled_date", "scheduled_hour", "prediction_cutoff_kst"}
missing = need - set(f.columns)
if missing:
    sys.exit(f"운항 CSV에 필요한 열이 없습니다: {missing}")
f["_row"] = range(len(f))
f["_cutoff"] = pd.to_datetime(f["prediction_cutoff_kst"])

# 1) 기상 as-of 결합
w = pd.read_csv(WX, encoding="utf-8-sig", parse_dates=["dt"])
w = w[~w["is_missing_hour"]].drop(columns="is_missing_hour")
w = w.add_prefix("wx_").rename(columns={"wx_dt": "wx_obs_dt"}).sort_values("wx_obs_dt")
f = f.sort_values("_cutoff")
m = pd.merge_asof(f, w, left_on="_cutoff", right_on="wx_obs_dt", direction="backward",
                  tolerance=pd.Timedelta("3h"))
m["wx_obs_age_min"] = (m["_cutoff"] - m["wx_obs_dt"]).dt.total_seconds() / 60

# 2) 공항 운영 결합 (국내선만)
a = pd.read_csv(AP, encoding="utf-8-sig")
a_cols = [c for c in a.columns if c not in ("scheduled_date", "scheduled_hour")]
m["scheduled_hour"] = pd.to_numeric(m["scheduled_hour"], errors="coerce")
m = m.merge(a.rename(columns={c: "ap_" + c for c in a_cols}), on=["scheduled_date", "scheduled_hour"], how="left")
if "route_scope" in m.columns:
    intl = m["route_scope"].ne("DOMESTIC")
    m.loc[intl, ["ap_" + c for c in a_cols]] = pd.NA

m = m.sort_values("_row").drop(columns=["_row", "_cutoff"])

# 2-1) 전날 제주 출발 국내선 전체 결항률 (전날 확정 정보 → 누수 아님, 평가 구간에도 값 있음)
if "target_cancelled" in m.columns and "route_scope" in m.columns:
    d = m[m["route_scope"].eq("DOMESTIC")].groupby("scheduled_date")["target_cancelled"].mean()
    d.index = (pd.to_datetime(d.index) + pd.Timedelta("1D")).strftime("%Y-%m-%d")
    prev = m["scheduled_date"].map(d).round(4)
    tcols = [c for c in m.columns if c.startswith("target_")]
    m = m[[c for c in m.columns if c not in tcols]].assign(prev_day_domestic_cancel_rate=prev).join(m[tcols])

# 3) 점검 출력
print("운항 행:", len(f), "→ 결합 후:", len(m))
print("기상 미결합 비율: %.3f%%" % (m["wx_obs_dt"].isna().mean() * 100))
leak = (pd.to_datetime(m["wx_obs_dt"]) > pd.to_datetime(m["prediction_cutoff_kst"])).sum()
print("누수 검사 (기상 관측시각 > 예측 기준시각):", leak, "건")
if "route_scope" in m.columns:
    print("공항 피처 결측 비율 (국내선): %.3f%%" % (m.loc[m.route_scope.eq("DOMESTIC"), "ap_exp_dep_hh"].isna().mean() * 100))
for t in ["target_cancelled", "target_delayed_if_operated"]:
    if t in m.columns:
        for flag in ["wx_fx_strongxw", "wx_fx_lowvis", "wx_fx_lowceil", "wx_fx_snow", "wx_fx_ts", "wx_fx_fog"]:
            g = m.groupby(flag)[t].agg(["mean", "size"])
            print(f"  {t} | {flag}:", {bool(k): (round(v['mean'], 4), int(v['size'])) for k, v in g.iterrows()})
m.to_csv(OUT, index=False, encoding="utf-8-sig")
print("저장:", OUT, m.shape)
