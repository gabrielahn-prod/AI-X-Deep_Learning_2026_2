"""한국공항공사_전국공항 시간대별 탑승승객 수 조회_GW (공공데이터포털 15167062)
제주공항(CJU) 국내선 출발/도착 시간대별 탑승객 수를 월 단위로 받아 CSV로 저장한다.

사용법 (본인 PC에서 실행):
  1) 아래 SERVICE_KEY에 공공데이터포털 마이페이지 > 인증키 발급현황의 '일반 인증키'를 붙여넣기
  2) pip install requests pandas
  3) python fetch_jeju_hourly_pax.py
결과: jeju_hourly_pax_raw.csv, 콘솔에 월별 행 수(데이터가 있는 기간 확인용)
"""
import time
from pathlib import Path
import requests
import pandas as pd

SERVICE_KEY = "여기에_인증키_붙여넣기"
URL = "https://apis.data.go.kr/B551178/daily-expect-passenger/info"
AIRPORT = "CJU"
START, END = "2023-01-01", "2026-10-31"
ROWS = 100          # 한 번에 받을 행 수 (1000은 서버가 빈 결과를 줄 수 있어 100으로)
DEBUG_FIRST = [True]


def fetch(st, ed, aod):
    rows, page = [], 1
    while True:
        params = {"serviceKey": SERVICE_KEY, "pageNo": page, "numOfRows": ROWS,
                  "schStDate": st, "schEdDate": ed, "schAirport": AIRPORT,
                  "schTof": "D", "schAOD": aod, "type": "json"}
        r = requests.get(URL, params=params, timeout=30)
        r.raise_for_status()
        try:
            js = r.json()
        except ValueError:
            raise SystemExit(f"JSON이 아닌 응답(인증키·활용신청 확인 필요):\n{r.text[:500]}")
        root = js.get("response", js)
        header = root.get("header", {}) or {}
        body = root.get("body", {}) or {}
        if str(header.get("resultCode")) not in ("None", "00", "0"):
            raise SystemExit(f"API 오류: {header}")
        items = body.get("items") or []
        if isinstance(items, dict):
            items = items.get("item") or []
        if isinstance(items, dict):
            items = [items]
        total = int(body.get("totalCount") or 0)
        if DEBUG_FIRST[0]:
            DEBUG_FIRST[0] = False
            print("[확인용] 첫 요청 totalCount =", total, "/ 응답 앞부분:", r.text[:300])
        rows += items
        if page * ROWS >= total or not items:
            return rows
        page += 1


months = pd.date_range(START, END, freq="MS")
allrows = []
for m in months:
    st = m.strftime("%Y%m%d")
    ed = min(m + pd.offsets.MonthEnd(0), pd.Timestamp(END)).strftime("%Y%m%d")
    for aod in ("D", "A"):
        rows = fetch(st, ed, aod)
        print(f"{st[:6]} {'출발' if aod == 'D' else '도착'}: {len(rows)}행")
        allrows += rows
        time.sleep(0.3)

df = pd.DataFrame(allrows)
# ARP=공항, AOD=출/도착, SDT=날짜, HH=시간대, PCT=탑승객 수, TOF=국내/국제
output = Path(__file__).resolve().parents[2] / "Data/weather/06_공항운영_원천정리/jeju_hourly_pax_raw.csv"
output.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output, index=False, encoding="utf-8-sig")
print("저장 완료:", df.shape)
