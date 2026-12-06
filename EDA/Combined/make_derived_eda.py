#!/usr/bin/env python3
"""추가 파생변수의 탐색적 집계 및 그래프 2종. 기존 19개 그래프는 별도 재현 코드가 생성.
Usage: python make_derived_eda.py <132열.csv> <그래프폴더> [--results <집계폴더>]
"""
import collections
import argparse
import csv
import datetime as dt
import math
from pathlib import Path
from matplotlib import pyplot as plt
from matplotlib import dates as mdates
from matplotlib import font_manager as fm
available_fonts={font.name for font in fm.fontManager.ttflist}
korean_font=next((name for name in ('NanumSquare','Noto Sans CJK KR','NanumGothic','Nanum Gothic','AppleGothic','Malgun Gothic') if name in available_fonts),'sans-serif')
plt.rcParams.update({'font.family':korean_font,'axes.unicode_minus':False,'font.size':11})

def n(x):
    try:return float(x)
    except (ValueError,TypeError):return None

def build(src,out,results=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    results=Path(results) if results is not None else out
    results.mkdir(parents=True,exist_ok=True)
    day={}; bins=collections.defaultdict(lambda:collections.Counter())
    edges=[(0,0,'0mm'),(0,1,'0~1mm'),(1,3,'1~3mm'),(3,10,'3~10mm'),(10,float('inf'),'10mm 이상')]
    cnt=collections.Counter()
    with open(src,encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f)
        for row in r:
            d=row['scheduled_date'];scope=row['route_scope'];key=(d,scope)
            h=n(row['drv_hist7d_lag2_scope_delay_rate'])
            if h is not None and key not in day: day[key]=h
            if scope!='DOMESTIC':continue
            rain=n(row['drv_rain_3h_mm'])
            if rain is None:cnt['rain_missing_domestic']+=1;continue
            cancel=n(row['target_cancelled'])
            if cancel is None:continue
            label='10mm 이상' if rain>=10 else ('3~10mm' if rain>=3 else ('1~3mm' if rain>=1 else ('0~1mm' if rain>0 else '0mm')))
            b=bins[label];b['flights']+=1;b['cancels']+=int(cancel)
    with open(results/'추가_EDA_강수3시간_결항률_국내선.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['3시간 강수량 구간','편수','결항건수','결항률_퍼센트'])
        for b in ['0mm','0~1mm','1~3mm','3~10mm','10mm 이상']:
            x=bins[b]
            w.writerow([b,x['flights'],x['cancels'],round(100*x['cancels']/x['flights'],3) if x['flights'] else ''])
    with open(results/'추가_EDA_7일이동_일별_지연율.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['scheduled_date','route_scope','7일이동_지연율_2일시차'])
        for (d,scope),v in sorted(day.items()): w.writerow([d,scope,round(v,6)])
    fig,ax=plt.subplots(figsize=(10,4.5))
    for scope,label in [('DOMESTIC','국내선'),('INTERNATIONAL','국제선')]:
        vals=sorted((dt.date.fromisoformat(d),v) for (d,s),v in day.items() if s==scope)
        ax.plot([d for d,v in vals],[v*100 for d,v in vals],label=label,linewidth=1,alpha=0.85)
    ax.set_title('과거 7일 이동 지연율 (최근 2일 제외, 예측 후보 피처)')
    ax.set_ylabel('지연율 (%)');ax.set_xlabel('날짜');ax.legend()
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6));ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'));ax.grid(alpha=0.2)
    fig.tight_layout();fig.savefig(out/'추가01_과거7일이동_지연율.png',dpi=150);plt.close(fig)
    labels=['0mm','0~1mm','1~3mm','3~10mm','10mm 이상']
    rates=[100*bins[x]['cancels']/bins[x]['flights'] if bins[x]['flights'] else 0 for x in labels]
    fig,ax=plt.subplots(figsize=(8,4.5));bars=ax.bar(labels,rates)
    for bar,key in zip(bars,labels):
        ax.annotate(f"{rates[labels.index(key)]:.2f}%\n(n={bins[key]['flights']:,})",
            (bar.get_x()+bar.get_width()/2,bar.get_height()),ha='center',va='bottom',fontsize=9)
    ax.set_ylim(0,max(rates)*1.25 if any(rates) else 1)
    ax.set_ylabel('결항률 (%)');ax.set_xlabel('3시간 누적 강수량')
    ax.set_title('3시간 누적 강수와 결항률: 국내선 (탐색적 연관성)');ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(out/'추가02_3시간누적강수_결항률.png',dpi=150);plt.close(fig)
    print('derived eda days=',len(day),'rain missing domestic=',cnt['rain_missing_domestic'],{l:dict(bins[l]) for l in labels})
if __name__=='__main__':
    parser=argparse.ArgumentParser(description='132열 결합본의 파생변수 EDA')
    parser.add_argument('src')
    parser.add_argument('out')
    parser.add_argument('--results',help='집계 CSV 저장 위치 (생략하면 그래프폴더)')
    args=parser.parse_args()
    build(args.src,args.out,args.results)
