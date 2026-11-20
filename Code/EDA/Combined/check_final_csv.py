#!/usr/bin/env python3
"""최종결합 132열 CSV의 기본 구조 및 핵심 결측·정답 차이 검사(표준 라이브러리만 필요).
사용: python Code/EDA/Combined/check_final_csv.py [132열 CSV 경로]
이 검사는 외부 자료의 실제 공개시각과 공식 지연 정답까지 보증하지 않습니다.
"""
import csv,sys,datetime as dt
from collections import Counter
from pathlib import Path

root=Path(__file__).resolve().parents[3]
p=Path(sys.argv[1]) if len(sys.argv)>1 else root/'Data/Combined/Data/제주공항_최종결합_132열.csv'
expected={'DOMESTIC':301109,'INTERNATIONAL':31397}
counts=Counter(); seen=set(); cols=None
with p.open(encoding='utf-8-sig',newline='') as f:
    r=csv.DictReader(f);cols=r.fieldnames
    assert len(cols)==132, f'열 수 {len(cols)} != 132'
    assert sum(c.startswith('drv_') for c in cols)==34, '파생 34열 누락'
    for a in r:
        counts['rows']+=1; counts[a['route_scope']]+=1
        key=(a['scheduled_date'],a['scheduled_time'],a['flight_no'],a['destination'])
        if key in seen:counts['duplicate']+=1
        else:seen.add(key)
        if a['target_cancelled']=='1':counts['cancelled']+=1
        if a['target_delayed_if_operated'] in ('1','1.0'):counts['delayed']+=1
        if not a['wx_obs_dt']:counts['weather_missing']+=1
        else:
            age=(dt.datetime.fromisoformat(a['prediction_cutoff_kst']) - dt.datetime.fromisoformat(a['wx_obs_dt'])).total_seconds()/60
            if age<0:counts['future_weather']+=1
            if age==0:counts['weather_at_cutoff']+=1
        if a['route_scope']=='DOMESTIC' and not a['ap_pax_ratio_lag1']:counts['domestic_pax_ratio_missing']+=1
        if a['drv_rain_3h_mm']:counts['rain_3h_valid']+=1
        if a['drv_hist7d_lag2_airport_delay_rate']:counts['hist7d_valid']+=1
        if (a['target_cancelled']=='0' and a['target_delay_minutes_valid'] in ('1','1.0')
            and a['target_delayed_if_operated'] in ('0','1','0.0','1.0') and a['target_departure_delay_minutes']):
            if (float(a['target_departure_delay_minutes'])>15)!= (a['target_delayed_if_operated'] in ('1','1.0')):
                counts['delay_status_vs_gt15_disagree']+=1
print('총 행',counts['rows'],'/ 열',len(cols))
for key in ('DOMESTIC','INTERNATIONAL','duplicate','cancelled','delayed','weather_missing','future_weather','weather_at_cutoff','rain_3h_valid','hist7d_valid','domestic_pax_ratio_missing','delay_status_vs_gt15_disagree'):
    print(f'{key}: {counts[key]:,}')
assert counts['rows']==332506 and all(counts[k]==v for k,v in expected.items())
assert counts['duplicate']==0 and counts['future_weather']==0
assert counts['weather_missing']==202 and counts['delay_status_vs_gt15_disagree']==440
print('기본 구조 검사 통과 (원천 공개시각·공식 지연판정은 미검증)')
