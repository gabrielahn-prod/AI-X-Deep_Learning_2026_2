#!/usr/bin/env python3
"""제주공항 98열 통합본에서 물리/시계열 파생 34열 추가.
Python 표준 라이브러리만 사용. 출발편 정답/원본 98열 값·순서를 수정하지 않는다.
과거 7일 지연/결항 지표는 예정 출발일 D-8..D-2에 해당하는 7개 '완료된' 날짜만 사용한다.
기상 rain_f는 제공된 AMOS 가공자료이며 보고되지 않은 강수 빈칸이 0으로 채워진 값이라는 한계가 있다.
활주로는 e-AIP 방위각으로 풍향성분을 계산할 뿐 실제 사용 이력을 추정하지 않는다.

사용:
python 코드/build_final_augmented.py <원본98열.csv> <AMOS시간별.csv> <출력132열.csv> <QA검증폴더>
"""
import collections
import csv
import datetime as dt
import math
import sys
from pathlib import Path

RUNWAYS = {'07':58.46,'25':238.47,'13':125.62,'31':305.63}  # e-AIP RKPC AD2.12 (진북기준)
WIND_COLUMNS = [f'drv_{term}_{rwy}_kt' for rwy in RUNWAYS for term in ('headwind','tailwind','crosswind')]
GUST_COLUMNS = [f'drv_gust_crosswind_{rwy}_kt' for rwy in RUNWAYS]
WX_EXTRA = WIND_COLUMNS + GUST_COLUMNS + [
    'drv_wspd_change_3h_kt','drv_pressure_change_1h_hpa',
    'drv_rain_3h_mm','drv_rain_3h_valid_hours_n',
]
PAX_EXTRA = ['drv_exp_dep_pax_3h_div_day_total']
HIST_EXTRA = ['drv_hist7d_lag2_airport_flights_n','drv_hist7d_lag2_airport_operated_n',
              'drv_hist7d_lag2_airport_delay_rate','drv_hist7d_lag2_airport_cancel_rate',
              'drv_hist7d_lag2_scope_operated_n','drv_hist7d_lag2_scope_delay_rate',
              'drv_hist7d_lag2_scope_cancel_rate']
CYCLIC_EXTRA = ['drv_hour_sin','drv_hour_cos','drv_month_sin','drv_month_cos','drv_weekday_sin','drv_weekday_cos']
EXTRA = WX_EXTRA + PAX_EXTRA + HIST_EXTRA + CYCLIC_EXTRA
assert len(EXTRA)==34 and len(set(EXTRA))==34


def number(v):
    try:
        n=float(v)
        return n if math.isfinite(n) else None
    except (ValueError,TypeError): return None


def fmt(v, n=6):
    if v is None: return ''
    if isinstance(v,int): return str(v)
    if not math.isfinite(v): return ''
    return f'{v:.{n}f}'.rstrip('0').rstrip('.')


def load_weather(p):
    with open(p,encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        assert 'dt' in reader.fieldnames and 'is_missing_hour' in reader.fieldnames
        weather={}
        for row in reader:
            t=dt.datetime.fromisoformat(row['dt'])
            if t in weather: raise ValueError(f'기상 중복 키 {t}')
            weather[t] = row
    return weather


def eligible_weather(row):
    return row is not None and str(row['is_missing_hour']).lower() not in ('true','1')


def daily_summary(p):
    daily=collections.defaultdict(lambda:[0,0,0,0]) # flights, operated with delay label, delayed, cancelled
    firstday=None;lastday=None;scope_set=set();n=0
    with open(p,encoding='utf-8-sig',newline='') as f:
        rd=csv.DictReader(f)
        required={'scheduled_date','route_scope','target_cancelled','target_delayed_if_operated'}
        if not required.issubset(rd.fieldnames): raise ValueError('missing needed columns')
        fields=rd.fieldnames
        for r in rd:
            n+=1
            day=dt.date.fromisoformat(r['scheduled_date']); scope=r['route_scope']
            firstday=day if firstday is None else min(firstday,day)
            lastday=day if lastday is None else max(lastday,day)
            scope_set.add(scope)
            for g in ('ALL',scope):
                vals=daily[(g,day)]
                vals[0]+=1
                cancelled=number(r['target_cancelled'])
                if cancelled==1: vals[3]+=1
                elif cancelled==0:
                    delayed=number(r['target_delayed_if_operated'])
                    if delayed in (0,1):
                        vals[1]+=1
                        if delayed==1: vals[2]+=1
    return daily,firstday,lastday,scope_set,n,fields


def make_prefix(daily,first,last,scopes):
    days=(last-first).days+1
    pref={}
    for group in ['ALL',*sorted(scopes)]:
        matrix=[[0]*4]
        for i in range(days):
            counts=daily.get((group,first+dt.timedelta(days=i)),[0]*4)
            prev=matrix[-1]
            matrix.append([prev[j]+counts[j] for j in range(4)])
        pref[group]=matrix
    return pref


def history(pref, group, date, first):
    idx=(date-first).days
    if idx<8: return None
    # days idx-8 .. idx-2 inclusive (exact 7 dates); prefix slice positions [idx-8,idx-1)
    p=pref[group]
    return [p[idx-1][j]-p[idx-8][j] for j in range(4)]


def add_row(r, weather, first, pref):
    out={}
    obs_str=r['wx_obs_dt'].strip()
    obs=dt.datetime.fromisoformat(obs_str) if obs_str else None
    ws=number(r.get('wx_wspd'))
    wd=number(r.get('wx_wdir'))
    gust=number(r.get('wx_gust_f'))
    if ws is not None and wd is not None:
        for rw,hdg in RUNWAYS.items():
            rad=math.radians(wd-hdg)
            head=ws*math.cos(rad)
            cross=abs(ws*math.sin(rad))
            out[f'drv_headwind_{rw}_kt']=fmt(max(0,head))
            out[f'drv_tailwind_{rw}_kt']=fmt(max(0,-head))
            out[f'drv_crosswind_{rw}_kt']=fmt(cross)
            out[f'drv_gust_crosswind_{rw}_kt']=fmt(abs(gust*math.sin(rad))) if gust is not None else ''
    if obs is not None and eligible_weather(weather.get(obs)):
        o=weather[obs]
        o3=weather.get(obs-dt.timedelta(hours=3))
        o1=weather.get(obs-dt.timedelta(hours=1))
        if eligible_weather(o3):
            cur=number(o.get('wspd')); old=number(o3.get('wspd'))
            if cur is not None and old is not None: out['drv_wspd_change_3h_kt']=fmt(cur-old)
        if eligible_weather(o1):
            cur=number(o.get('pres')); old=number(o1.get('pres'))
            if cur is not None and old is not None: out['drv_pressure_change_1h_hpa']=fmt(cur-old)
        rr=[]
        for j in range(3):
            row=weather.get(obs-dt.timedelta(hours=j))
            if eligible_weather(row):
                rain=number(row.get('rain_f'))
                if rain is not None: rr.append(rain)
        out['drv_rain_3h_valid_hours_n']=str(len(rr))
        if len(rr)==3: out['drv_rain_3h_mm']=fmt(sum(rr))
    exp3=number(r.get('ap_exp_dep_hh_pm1'))
    total=number(r.get('ap_exp_day_total'))
    if exp3 is not None and total is not None and total>0:
        out['drv_exp_dep_pax_3h_div_day_total']=fmt(exp3/total)
    date=dt.date.fromisoformat(r['scheduled_date'])
    a=history(pref,'ALL',date,first)
    s=history(pref,r['route_scope'],date,first)
    if a is not None:
        n,oper,delay,cancel=a
        out.update(drv_hist7d_lag2_airport_flights_n=str(n),
          drv_hist7d_lag2_airport_operated_n=str(oper),
          drv_hist7d_lag2_airport_delay_rate=fmt(delay/oper) if oper else '',
          drv_hist7d_lag2_airport_cancel_rate=fmt(cancel/n) if n else '')
    if s is not None:
        n,oper,delay,cancel=s
        out.update(drv_hist7d_lag2_scope_operated_n=str(oper),
          drv_hist7d_lag2_scope_delay_rate=fmt(delay/oper) if oper else '',
          drv_hist7d_lag2_scope_cancel_rate=fmt(cancel/n) if n else '')
    hour=number(r['scheduled_hour']); month=number(r['month']); weekday=number(r['weekday_mon0'])
    if hour is not None:
        out['drv_hour_sin']=fmt(math.sin(2*math.pi*hour/24))
        out['drv_hour_cos']=fmt(math.cos(2*math.pi*hour/24))
    if month is not None:
        out['drv_month_sin']=fmt(math.sin(2*math.pi*(month-1)/12))
        out['drv_month_cos']=fmt(math.cos(2*math.pi*(month-1)/12))
    if weekday is not None:
        out['drv_weekday_sin']=fmt(math.sin(2*math.pi*weekday/7))
        out['drv_weekday_cos']=fmt(math.cos(2*math.pi*weekday/7))
    return {k:out.get(k,'') for k in EXTRA}


def build(base,amos,output,qa):
    qa=Path(qa);qa.mkdir(parents=True,exist_ok=True)
    w=load_weather(amos)
    d,first,last,scopes,n,cols=daily_summary(base)
    assert n==332506 and len(cols)==98
    assert not set(cols)&set(EXTRA)
    pref=make_prefix(d,first,last,scopes)
    cnt=collections.Counter(); dup=set()
    with open(base,encoding='utf-8-sig',newline='') as fi, open(output,'w',encoding='utf-8-sig',newline='') as fo,open(qa/'파생피처_월별_결측현황.csv','w',encoding='utf-8-sig',newline='') as fq:
        rd=csv.DictReader(fi);wr=csv.DictWriter(fo,fieldnames=cols+EXTRA);wr.writeheader()
        monthly=collections.defaultdict(lambda:collections.Counter())
        for idx,r in enumerate(rd):
            key=(r['scheduled_date'],r['scheduled_time'],r['flight_no'],r['destination'])
            if key in dup: cnt['dup']+=1
            dup.add(key)
            o=add_row(r,w,first,pref)
            wr.writerow({**r,**o})
            cnt['rows']+=1
            m=monthly[r['scheduled_date'][:7]]
            m['rows']+=1
            if r['route_scope']=='DOMESTIC': cnt['domestic']+=1
            elif r['route_scope']=='INTERNATIONAL': cnt['international']+=1
            if not r['wx_obs_dt']: cnt['wx_missing']+=1; m['wx_missing']+=1
            if r['wx_obs_dt'] and r['wx_obs_dt'][:16] == r['prediction_cutoff_kst'][:16]: cnt['wx_at_cutoff']+=1
            for k in ['drv_rain_3h_mm','drv_wspd_change_3h_kt','drv_hist7d_lag2_airport_delay_rate','drv_exp_dep_pax_3h_div_day_total','drv_headwind_13_kt']:
                if not o[k]:cnt[f'null_{k}']+=1;m[f'null_{k}']+=1
            if o['drv_rain_3h_valid_hours_n']=='3': cnt['rain3h_complete']+=1
        qf=csv.writer(fq); qf.writerow(['year_month','rows','weather_missing','rain_3h_missing','wspd_change_3h_missing','historical_7d_missing','expected_pax_3h_share_missing','rwy13_headwind_missing'])
        for key,rec in sorted(monthly.items()):
            qf.writerow([key,rec['rows'],rec['wx_missing'],rec['null_drv_rain_3h_mm'],rec['null_drv_wspd_change_3h_kt'],rec['null_drv_hist7d_lag2_airport_delay_rate'],rec['null_drv_exp_dep_pax_3h_div_day_total'],rec['null_drv_headwind_13_kt']])
    assert cnt['rows']==n and not cnt['dup']
    with open(qa/'파생피처_검증요약.csv','w',encoding='utf-8-sig',newline='') as fo:
        w=csv.writer(fo);w.writerow(['항목','값'])
        for key,v in [('기간_시작',first),('기간_종료',last),('원본_열',len(cols)),('추가_열',len(EXTRA)),('수정본_열',len(cols)+len(EXTRA))]:w.writerow([key,v])
        for k,v in sorted(cnt.items()):w.writerow([k,v])
    print('CHECK',dict(cnt),'COLUMNS',len(cols),'+',len(EXTRA),'=',len(cols)+len(EXTRA))

if __name__=='__main__':
    if len(sys.argv)!=5:
        raise SystemExit('Usage: python build_final_augmented.py <base98.csv> <AMOS.csv> <output132.csv> <QA_DIR>')
    build(*sys.argv[1:])
