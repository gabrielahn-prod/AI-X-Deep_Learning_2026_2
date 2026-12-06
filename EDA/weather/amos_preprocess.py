"""제주공항 AMOS 시간자료 전처리 → 시간 단위 기상 피처 테이블
사용: python amos_preprocess.py <csv폴더> <출력폴더>
"""
import sys, glob, os
import numpy as np, pandas as pd

SRC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
RWY = {"07": 58.46, "25": 238.47}   # AIP RKPC AD 2.12 진방위(TRUE BRG), 2025-07-24판
START, END = "2023-01-01 01:00", "2026-11-01 00:00"

# 1) 로드·병합
frames = []
for f in sorted(glob.glob(os.path.join(SRC, "*.csv"))):
    d = pd.read_csv(f, encoding="cp949")
    d["src_file"] = os.path.basename(f)
    frames.append(d)
raw = pd.concat(frames, ignore_index=True)
raw["dt"] = pd.to_datetime(raw["일시"])
n_raw = len(raw)
dup = raw[raw.duplicated("dt", keep=False)].sort_values("dt")
# 중복 시각이 값까지 같은지 확인
val_cols = [c for c in raw.columns if c not in ("src_file", "dt")]
conflict = dup.groupby("dt")[val_cols].nunique(dropna=False).gt(1).any(axis=1).sum()
w = raw.drop_duplicates("dt").set_index("dt").sort_index()

ren = {"풍향(deg)": "wdir", "풍속(KT)": "wspd", "순간풍속(KT)": "gust", "시정(m)": "vis",
       "일기현상": "wx", "전운량(1/8)": "cloud_total", "기온(°C)": "temp",
       "이슬점온도(°C)": "dewp", "해면기압(hPa)": "slp", "현지기압(hPa)": "pres", "강수량(mm)": "rain"}
for i in range(1, 5):
    ren[f"{i}층 운량(1/8)"] = f"c{i}_amt"; ren[f"{i}층 운형"] = f"c{i}_type"; ren[f"{i}층 운고(FT)"] = f"c{i}_hgt"
w = w.rename(columns=ren)

# 2) 시간축 재색인(결측 시각을 행으로 드러냄)
full = pd.date_range(START, END, freq="h")
w = w.reindex(full); w.index.name = "dt"
w["is_missing_hour"] = w["wspd"].isna()

# 3) 결측 해석
w["gust_reported"] = w["gust"].notna()
w["gust_f"] = w["gust"].fillna(w["wspd"])            # 미보고 = 평균풍속
w["rain_f"] = w["rain"].fillna(0).where(~w["is_missing_hour"])
w["vis_capped"] = w["vis"] >= 10000

# 4) 파생변수
for r, h in RWY.items():
    th = np.deg2rad(w["wdir"] - h)
    w[f"head_{r}"] = w["wspd"] * np.cos(th)
    w[f"cross_{r}"] = (w["wspd"] * np.sin(th)).abs()
    w[f"gcross_{r}"] = (w["gust_f"] * np.sin(th)).abs()
use25 = w["head_25"] >= w["head_07"]
w["rwy_est"] = np.where(w["wdir"].isna(), np.nan, np.where(use25, 25, 7))
w["crosswind"] = np.where(use25, w["cross_25"], w["cross_07"])
w["gust_crosswind"] = np.where(use25, w["gcross_25"], w["gcross_07"])
w["tailwind"] = np.clip(-np.where(use25, w["head_25"], w["head_07"]), 0, None)
w["gust_excess"] = w["gust_f"] - w["wspd"]
# Ceiling: 운량 5/8 이상인 최저층
hg = np.full(len(w), np.nan)
for i in (4, 3, 2, 1):
    m = w[f"c{i}_amt"] >= 5
    hg = np.where(m, w[f"c{i}_hgt"], hg)
w["ceiling_ft"] = hg
a, b = 17.625, 243.04
w["rh"] = 100 * np.exp(a * w["dewp"] / (b + w["dewp"])) / np.exp(a * w["temp"] / (b + w["temp"]))
w["t_td"] = w["temp"] - w["dewp"]
wx = w["wx"]
w["fx_fog"] = wx.between(40, 49)
w["fx_rain"] = wx.between(50, 69) | wx.between(80, 84)
w["fx_snow"] = wx.between(70, 79) | wx.between(85, 88)
w["fx_ts"] = wx.between(91, 99) | (wx == 17)
w["fx_lowvis"] = w["vis"] < 1600
w["fx_lowceil"] = w["ceiling_ft"] < 500
w["fx_strongxw"] = w["gust_crosswind"] >= 25
w["wspd_d1h"] = w["wspd"].diff()
w["pres_d3h"] = w["pres"].diff(3)
w["wspd_max3h"] = w["wspd"].rolling(3, min_periods=1).max()
w["gust_max3h"] = w["gust_f"].rolling(3, min_periods=1).max()

keep = ["is_missing_hour", "wdir", "wspd", "gust", "gust_reported", "gust_f", "gust_excess", "vis", "vis_capped",
        "wx", "cloud_total", "ceiling_ft", "temp", "dewp", "rh", "t_td", "pres", "slp", "rain_f",
        "head_07", "head_25", "cross_07", "cross_25", "rwy_est", "crosswind", "gust_crosswind",
        "fx_fog", "fx_rain", "fx_snow", "fx_ts", "fx_lowvis", "fx_lowceil", "fx_strongxw",
        "wspd_d1h", "pres_d3h", "wspd_max3h", "gust_max3h"]
w[keep].to_csv(os.path.join(OUT, "jeju_amos_hourly_features.csv"), encoding="utf-8-sig")

# 5) 품질 리포트
miss = w.index[w["is_missing_hour"]]
s = pd.Series(miss); grp = (s.diff() != pd.Timedelta("1h")).cumsum()
gaps = s.groupby(grp).agg(["min", "max", "size"]).rename(columns={"min": "start", "max": "end", "size": "hours"})
gaps.to_csv(os.path.join(OUT, "jeju_amos_missing_gaps.csv"), index=False, encoding="utf-8-sig")
obs = w[~w["is_missing_hour"]]
print(f"원본 행 {n_raw}, 중복 시각 {raw['dt'].duplicated().sum()}건(값 충돌 {conflict}건)")
print(f"기대 {len(full)}시간, 관측 {len(obs)}시간 ({len(obs)/len(full):.2%}), 결측 {len(miss)}시간")
print(gaps.to_string())
print("파일별:", raw.groupby("src_file")["dt"].agg(["min", "max", "size"]).to_string(), sep="\n")
print("연도별 관측시간:", obs.groupby(obs.index.year).size().to_dict())
print("순간풍속 보고율 %.1f%%, 일기현상 기록율 %.1f%%, 시정 상한(10km) %.1f%%" % (
    obs.gust_reported.mean()*100, obs.wx.notna().mean()*100, obs.vis_capped.mean()*100))
print("Ceiling 결측(운저 없음) %.1f%%" % (obs.ceiling_ft.isna().mean()*100))
print("이상치: 1층 운량>8 %d건, 풍향0&풍속>0 %d건, 풍향360 %d건, rh>100 %d건" % (
    (raw["1층 운량(1/8)"] > 8).sum(), ((obs.wdir == 0) & (obs.wspd > 0)).sum(), (obs.wdir == 360).sum(), (obs.rh > 100.5).sum()))
print("고요(풍속0) %.1f%%" % ((obs.wspd == 0).mean()*100))
fl = ["fx_strongxw", "fx_lowvis", "fx_lowceil", "fx_fog", "fx_snow", "fx_ts"]
print("플래그 비율 %:", (obs[fl].mean()*100).round(2).to_dict())
print("측풍 분위:", obs.crosswind.quantile([.5, .9, .99]).round(2).tolist(), "돌풍측풍:", obs.gust_crosswind.quantile([.5, .9, .99]).round(2).tolist())
print("사용활주로:", obs.rwy_est.value_counts(normalize=True).round(3).to_dict())
print("상관>0.9 쌍:")
num = obs[["wspd", "gust_f", "crosswind", "gust_crosswind", "temp", "dewp", "rh", "t_td", "pres", "slp", "vis", "ceiling_ft"]].astype(float)
c = num.corr()
for i, x in enumerate(c.columns):
    for y in c.columns[i+1:]:
        if abs(c.loc[x, y]) >= 0.9: print(" ", x, y, round(c.loc[x, y], 3))
print("출력 열 수:", len(keep))
