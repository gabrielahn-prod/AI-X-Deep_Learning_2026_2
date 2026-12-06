from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT=Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description='최종 XGBoost 비교 그래프 3개 생성')
parser.add_argument('--output', type=Path, default=ROOT/'results/comparison')
OUT=parser.parse_args().output
OUT.mkdir(parents=True, exist_ok=True)
font='/System/Library/Fonts/Supplemental/AppleGothic.ttf'
if Path(font).exists(): font_manager.fontManager.addfont(font)
plt.rcParams.update({'font.family':'AppleGothic','axes.unicode_minus':False,'font.size':11,
 'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white',
 'axes.titleweight':'bold','savefig.facecolor':'white'})
base=ROOT/'results/XGBoost'
tuning=json.loads((base/'comparison/tuning_selection.json').read_text())
backlog=json.loads((ROOT/'model/XGBoost/best/selection.json').read_text())
comparison=json.loads((base/'comparison/morning_vs_t60.json').read_text())
lookup={r['model']:r for r in tuning['validation']}
rows=[('아침 정보만',comparison['validation_threshold_window'][1]['daily_delay_mae_pp']),
 ('최근 운항 12개',lookup['recent_ops_20261204_003234']['daily_delay_mae_pp']),
 ('지연 트리 상한 1,200',lookup['rounds_1200']['daily_delay_mae_pp']),
 ('최근 변화율 추가',lookup['trends']['daily_delay_mae_pp']),
 ('항공사 도착 추가',lookup['airline']['daily_delay_mae_pp']),
 ('변화율 + 항공사 도착',lookup['trends_airline']['daily_delay_mae_pp']),
 ('항공사 도착 + 출발 적체',backlog['validation_results'][0]['daily_delay_mae_pp'])]
fig,ax=plt.subplots(figsize=(11.5,5.8))
fig.subplots_adjust(left=.25,right=.94,top=.80,bottom=.15)
y=np.arange(len(rows)); vals=[r[1] for r in rows]
ax.barh(y,vals,color=['#c7cfda']*6+['#168775'],height=.62)
ax.set_yticks(y,[r[0] for r in rows]);ax.invert_yaxis();ax.set_xlim(0,8.7)
for i,v in enumerate(vals):ax.text(v+.07,i,f'{v:.4f}',va='center',weight='bold' if i==6 else 'normal')
ax.set_xlabel('일별 지연율 MAE (%p)  ·  낮을수록 좋음');ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
fig.suptitle('검증 구간에서 비교한 피처와 트리 수',fontsize=21,x=.06,ha='left',y=.97)
fig.text(.06,.88,'2026.03.14–04.25  ·  43일 / 동일 채점 9,974편  ·  최종 선택: 출발 적체 포함',color='#52647a')
fig.savefig(OUT/'validation_feature_progression.png',dpi=180);plt.close(fig)

rep=json.loads((base/'comparison/tuning_report.json').read_text())['holdout_results']
final=backlog['holdout_results'][1]
names=['아침 정보만','최근 운항','+ 항공사 도착','+ 출발 적체 (최종)']
ap=[rep['no_recent_ops']['flight_delay_ap'],rep['prior_t60']['flight_delay_ap'],rep['tuned_lag0']['flight_delay_ap'],final['flight_delay_ap']]
mae=[rep['no_recent_ops']['daily_delay_mae_pp'],rep['prior_t60']['daily_delay_mae_pp'],rep['tuned_lag0']['daily_delay_mae_pp'],final['daily_delay_mae_pp']]
fig,axes=plt.subplots(1,2,figsize=(12.5,5.5));fig.subplots_adjust(left=.08,right=.97,top=.76,bottom=.19,wspace=.28)
for ax,vs,title in zip(axes,[ap,mae],['항공편 지연 AP ↑','일별 지연율 MAE (%p) ↓']):
 ax.bar(np.arange(4),vs,color=['#bdc6d1','#7298c8','#477bb8','#168775'],width=.6)
 ax.set_xticks(np.arange(4),names,rotation=16,ha='right',fontsize=10)
 ax.set_title(title,pad=14);ax.set_ylim(0,max(vs)*1.18)
 for i,v in enumerate(vs):ax.text(i,v+max(vs)*.025,f'{v:.4f}',ha='center',fontsize=11)
 ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
fig.suptitle('동일 출발편에서 비교한 최종 평가 성능',fontsize=21,x=.06,ha='left',y=.96)
fig.text(.06,.84,'2026.04.26–11.20  ·  209일 / 채점 50,305편  ·  보고 지연 0분 가정',color='#52647a')
fig.savefig(OUT/'final_same_cohort_comparison.png',dpi=180);plt.close(fig)


def daily(path):
 df=pd.read_csv(path,dtype={'id':str});df=df[df.scored]
 return df.assign(actual=df.status.eq('delayed')).groupby('schd_date')[['actual','p_delay']].mean()*100
lag10=daily(base/'lag10/inference_predictions.csv.gz')
fig,axes=plt.subplots(1,2,figsize=(13,5.6),gridspec_kw={'width_ratios':[1.8,1]})
fig.subplots_adjust(left=.06,right=.97,top=.76,bottom=.15,wspace=.27)
dates=pd.to_datetime(lag10.index)
axes[0].plot(dates,lag10.actual,color='#273448',lw=1.5,label='실제 일별 지연율')
axes[0].plot(dates,lag10.p_delay,color='#168775',lw=1.3,label='최종 모델 예상 지연율')
axes[0].set_ylabel('전체 채점 대상 중 지연 비중 (%)');axes[0].tick_params(axis='x',rotation=20);axes[0].legend(frameon=False,fontsize=9)
axes[0].grid(alpha=.15)
axes[1].scatter(lag10.actual,lag10.p_delay,s=24,color='#168775',alpha=.6,edgecolors='none')
axes[1].plot([0,80],[0,80],ls='--',color='#8d98a6',lw=1)
axes[1].set(xlim=(0,80),ylim=(0,80),xlabel='실제 지연율 (%)',ylabel='예상 지연율 (%)')
axes[1].grid(alpha=.15)
fig.suptitle('최종 모델의 일별 지연율 추정',fontsize=21,x=.06,ha='left',y=.96)
fig.text(.06,.84,'보고 지연 10분  ·  209일 / 50,305편  ·  일별 MAE 3.8742%p  ·  정상·지연·결항 전체가 분모',color='#52647a')
fig.savefig(OUT/'final_daily_delay_lag10.png',dpi=180);plt.close(fig)
print('Created 3 report figures in',OUT)
