"""제주공항 기상·공항·통합 EDA 공통 코드 (그래프 최대 19개 + 집계표).
Combined 수정본의 결측 처리·관측 공백 처리를 통합했으며 CSV는 --results에 저장한다.

사용:
  python EDA/weather/eda_weather.py --amos 01_제주공항_기상피처_AMOS_시간별.csv \
      --daily 06_제주공항_일별여객수_정리본.csv --hourly 07_제주공항_시간대별_예상탑승객_정리본.csv \
      --merged <결합CSV> --out <그래프폴더> --results <집계폴더>
  (--merged 를 빼면 통합 EDA 그래프 c01~c09는 건너뜀)
사용 가능한 한글 글꼴을 자동 선택한다. 한글 글꼴이 없으면 기본 글꼴로 대체한다.
"""
import argparse, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
ap=argparse.ArgumentParser(); ap.add_argument('--amos',required=True); ap.add_argument('--daily',required=True); ap.add_argument('--hourly',required=True)
ap.add_argument('--merged'); ap.add_argument('--out',default=str(ROOT / 'results/EDA/weather/figures')); ap.add_argument('--results',default=str(ROOT / 'results/EDA/weather/results')); A=ap.parse_args(); OUT=A.out; RES=A.results; os.makedirs(OUT,exist_ok=True); os.makedirs(RES,exist_ok=True)
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from PIL import Image
available_fonts={font.name for font in fm.fontManager.ttflist}
korean_font=next((name for name in ('NanumSquare','Noto Sans CJK KR','NanumGothic','Nanum Gothic','AppleGothic','Malgun Gothic') if name in available_fonts),'sans-serif')
plt.rcParams.update({'font.family':korean_font,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,
 'axes.edgecolor':'#b8b7b2','axes.labelcolor':'#52514e','xtick.color':'#52514e','ytick.color':'#52514e','axes.grid':True,'grid.color':'#ecebe7','grid.linewidth':0.8,'figure.facecolor':'#fcfcfb','axes.facecolor':'#fcfcfb','font.size':11})
C=['#2a78d6','#eb6834','#1baf7a','#eda100','#e87ba4']
w=pd.read_csv(A.amos,parse_dates=['dt']); w=w[~w.is_missing_hour].copy()
w['ceil1000']=w.ceiling_ft<1000; w['vis5000']=w.vis<5000
w['haz']=w.fx_strongxw|w.fx_lowvis|w.fx_lowceil|w.fx_ts|w.fx_snow
w['m']=w.dt.dt.month; w['h']=w.dt.dt.hour; w['y']=w.dt.dt.year
S={'fx_strongxw':'돌풍 측풍 ≥ 25kt','fx_snow':'눈','ceil1000':'운고 < 1,000ft','vis5000':'시정 < 5,000m','fx_ts':'뇌우'}
out={}
mon=w.groupby('m')[list(S)].mean()*100
for k in S: t=mon[k].sort_values(ascending=False).head(2); out['m_'+k]=[(int(i),round(v,2)) for i,v in t.items()]
hr=w.groupby('h')[list(S)].mean()*100
for k in ['vis5000','ceil1000','fx_strongxw']: out['h_'+k]=(int(hr[k].idxmax()),round(hr[k].max(),2),int(hr[k].idxmin()),round(hr[k].min(),2))
dirs=['N','NNE','NE','ENE','E','ESE','SE','SSE','S','SSW','SW','WSW','W','WNW','NW','NNW']
d16=((w.wdir[w.wspd>0]%360)/22.5).round().astype(int)%16
dd=d16.value_counts(normalize=True).sort_index()*100; out['dir_top']=[(dirs[i],round(v,2)) for i,v in dd.sort_values(ascending=False).head(4).items()]
out['rwy']=(w.rwy_est.value_counts(normalize=True)*100).round(1).to_dict()
out['q_xw']=[round(x,2) for x in w.crosswind.quantile([.5,.9,.99,1])]; out['q_gxw']=[round(x,2) for x in w.gust_crosswind.quantile([.5,.9,.99,1])]
out['xw15']=round((w.crosswind>=15).mean()*100,2); out['gxw25']=round(w.fx_strongxw.mean()*100,2)
yr=w[w.m<=10].groupby('y')[['fx_strongxw','ceil1000','vis5000','fx_snow','haz']].mean()*100; out['yr']=yr.round(2)
mh=w.groupby((w.dt-pd.Timedelta(hours=1)).dt.to_period('M')).haz.sum(); out['mh_top']=[(str(i),int(v)) for i,v in mh.sort_values(ascending=False).head(3).items()]; out['mh_mean']=round(mh.mean(),1); out['mh_202312']=int(mh['2023-12']); out['mh_202502']=int(mh['2025-02'])
cc=w[['rh','t_td','temp','dewp','crosswind','gust_crosswind','wspd','gust_f','pres']].astype(float).corr()
out['corr']={'rh~t_td':round(cc.loc['rh','t_td'],2),'temp~dewp':round(cc.loc['temp','dewp'],2),'xw~gxw':round(cc.loc['crosswind','gust_crosswind'],2),'wspd~gust':round(cc.loc['wspd','gust_f'],2),'dewp~pres':round(cc.loc['dewp','pres'],2)}
out['haz_all']=round(w.haz.mean()*100,2)
for k,v in out.items(): print(k, v)
w=w  # 기상 EDA 수치 출력 끝

def save(fig,name):
    fig.savefig(f"{OUT}/{name}.png",dpi=100,bbox_inches='tight'); plt.close(fig)
    im=Image.open(f"{OUT}/{name}.png").convert('RGB').quantize(64); im.save(f"{OUT}/{name}.png",optimize=True)
def lines(df,x,title,xl,fname,xt):
    fig,ax=plt.subplots(figsize=(8.4,4))
    for i,k in enumerate(S):
        ax.plot(df.index,df[k],color=C[i],lw=2,marker='o',ms=4,label=S[k])
    ax.set_title(title,loc='left',fontsize=13,color='#0b0b0b'); ax.set_xlabel(xl); ax.set_ylabel('발생 비율 (%)'); ax.set_xticks(xt)
    ax.legend(frameon=False,ncol=5,loc='upper center',bbox_to_anchor=(0.5,-0.17),fontsize=10); save(fig,fname)
lines(mon,'m','월별 위험기상 발생 비율 (2023-01 ~ 2026-10)','월','w01_월별_위험기상_비율',range(1,13))
lines(hr,'h','시간대별 위험기상 발생 비율','시각 (KST)','w02_시간대별_위험기상_비율',range(0,24,2))
# w03 wind direction + runway lines
fig=plt.figure(figsize=(8.4,4.2)); ax=fig.add_subplot(121,projection='polar')
th=np.deg2rad(np.arange(16)*22.5); ax.bar(th,dd.reindex(range(16),fill_value=0).values,width=np.deg2rad(20),color=C[0],edgecolor='#fcfcfb',lw=1)
ax.set_theta_zero_location('N'); ax.set_theta_direction(-1); ax.set_xticks(th[::2]); ax.set_xticklabels(dirs[::2],fontsize=9)
for b in (58.46,238.47): ax.plot([np.deg2rad(b)]*2,[0,dd.max()*1.1],color=C[1],lw=2)
ax.set_rlabel_position(200); ax.set_yticks([4,8,12]); ax.tick_params(axis='y',labelsize=8); ax.set_title('풍향 빈도 (%)  주황선: 활주로 07/25',fontsize=11,pad=14)
ax2=fig.add_subplot(122); r=w.rwy_est.value_counts(normalize=True)*100
ax2.bar(['RWY 07','RWY 25'],[r.get(7,0),r.get(25,0)],color=[C[0],C[2]],width=0.5); ax2.set_ylim(0,70); ax2.set_ylabel('비율 (%)'); ax2.set_title('풍향 기반 활주로 방향 추정 (실제 사용 기록 아님)',loc='left',fontsize=11)
for i,v in enumerate([r.get(7,0),r.get(25,0)]): ax2.text(i,v+1.5,f'{v:.1f}%',ha='center',color='#0b0b0b')
fig.subplots_adjust(wspace=0.5); save(fig,'w03_풍향분포_활주로방향추정')
# w04 crosswind distribution
fig,ax=plt.subplots(figsize=(8.4,4)); bins=np.arange(0,46,1)
ax.hist(w.crosswind,bins=bins,color=C[0],alpha=.85,label='평균풍 측풍',edgecolor='#fcfcfb',lw=.5); ax.hist(w.gust_crosswind,bins=bins,histtype='step',color=C[1],lw=2,label='돌풍 반영 측풍')
ax.set_yscale('log'); ax.axvline(25,color='#52514e',ls='--',lw=1); ax.text(25.5,ax.get_ylim()[1]*0.4,'25kt',color='#52514e')
ax.set_title('측풍 분포 (활주로 진방위 058.46°/238.47° 기준)',loc='left',fontsize=13); ax.set_xlabel('측풍 (kt)'); ax.set_ylabel('시간 수 (로그)'); ax.legend(frameon=False); save(fig,'w04_측풍_분포')
# w05 yearly
fig,ax=plt.subplots(figsize=(8.4,4)); cols=['fx_strongxw','ceil1000','vis5000','fx_snow','haz']; lab=['돌풍 측풍 ≥ 25kt','운고 < 1,000ft','시정 < 5,000m','눈','위험기상 전체']
x=np.arange(len(yr)); bw=0.16
for i,k in enumerate(cols): ax.bar(x+(i-2)*bw,yr[k],width=bw-0.02,color=C[i],label=lab[i])
ax.set_xticks(x); ax.set_xticklabels([str(i) for i in yr.index]); ax.set_ylabel('발생 비율 (%)'); ax.set_title('연도별 위험기상 비교 (각 연도 1~10월)',loc='left',fontsize=13)
ax.legend(frameon=False,ncol=5,loc='upper center',bbox_to_anchor=(0.5,-0.1),fontsize=10); save(fig,'w05_연도별_위험기상_비교')
# w06 monthly hazard hours
fig,ax=plt.subplots(figsize=(8.4,4)); xs=mh.index.to_timestamp(); ax.bar(xs,mh.values,width=20,color=C[0])
ax.axhline(mh.mean(),color='#52514e',ls='--',lw=1); ax.text(xs[-1],mh.mean()+4,f'월평균 {mh.mean():.1f}시간',color='#52514e',fontsize=10,ha='right'); ax.grid(axis='x',visible=False)
for p,v in mh.sort_values(ascending=False).head(3).items(): ax.annotate(f'{p.strftime("%Y-%m")} {v}h',(p.to_timestamp(),v),xytext=(0 if p.strftime('%Y-%m')!='2025-01' else -45, 8),textcoords='offset points',ha='center',fontsize=9,color='#0b0b0b')
ax.set_ylim(0,mh.max()*1.25); ax.set_title('월별 위험기상 발생 시간 수',loc='left',fontsize=13); ax.set_ylabel('시간'); save(fig,'w06_월별_위험기상_시간수')
# w07 corr heatmap
names={'wspd':'풍속','gust_f':'돌풍','crosswind':'측풍','gust_crosswind':'돌풍측풍','temp':'기온','dewp':'이슬점','rh':'습도','t_td':'기온-이슬점','pres':'현지기압','vis':'시정','ceiling_ft':'운고'}
c2=w[list(names)].astype(float).corr().rename(index=names,columns=names)
from matplotlib.colors import LinearSegmentedColormap
cm=LinearSegmentedColormap.from_list('div',['#2a78d6','#f0efec','#eb6834'])
fig,ax=plt.subplots(figsize=(7,6)); im=ax.imshow(c2,cmap=cm,vmin=-1,vmax=1); ax.grid(False)
ax.set_xticks(range(len(c2))); ax.set_xticklabels(c2.columns,rotation=45,ha='right'); ax.set_yticks(range(len(c2))); ax.set_yticklabels(c2.index)
for i in range(len(c2)):
    for j in range(len(c2)): ax.text(j,i,f'{c2.iloc[i,j]:.2f}',ha='center',va='center',fontsize=8,color='#0b0b0b')
fig.colorbar(im,ax=ax,shrink=.8); ax.set_title('기상 변수 간 상관관계',loc='left',fontsize=13); save(fig,'w07_기상변수_상관관계')

# ===== 공항 운영 a01~a03 =====
p=pd.read_csv(A.daily,parse_dates=['date']); h=pd.read_csv(A.hourly,parse_dates=['date'])
d=h.pivot_table(index='date',columns='aod',values='pct',aggfunc='sum'); exp=(d.A+d.D)
ma=p.set_index('date').tot.resample('MS').mean(); me=exp.resample('MS').mean()
fig,ax=plt.subplots(figsize=(8.4,4)); ax.plot(ma.index,ma/1000,color=C[0],lw=2,marker='o',ms=3,label='실제 여객 (2025-10까지)'); ax.plot(me.index,me/1000,color=C[1],lw=2,marker='o',ms=3,label='예상 탑승객')
ax.set_title('월별 일 평균 여객: 실제 vs 예상',loc='left',fontsize=13); ax.set_ylabel('천 명/일'); ax.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(0.5,-0.1)); save(fig,'a01_월별_실제vs예상여객')
hp=h.groupby(['aod','hh']).pct.mean().unstack(0).reindex(range(24)).fillna(0)
fig,ax=plt.subplots(figsize=(8.4,4)); x=np.arange(24); ax.bar(x-0.2,hp.D,0.38,color=C[0],label='출발'); ax.bar(x+0.2,hp.A,0.38,color=C[2],label='도착')
ax.set_xticks(range(0,24,2)); ax.set_xlabel('시각 (KST)'); ax.set_ylabel('명/시간'); ax.set_title('시간대별 평균 예상 탑승객',loc='left',fontsize=13); ax.legend(frameon=False); ax.grid(axis='x',visible=False); save(fig,'a02_시간대별_예상탑승객')
wd=w.assign(date=(w.dt-pd.Timedelta(hours=1)).dt.normalize()).groupby('date').haz.sum()
dd2=p.set_index('date').join(wd.rename('hh')).join(exp.rename('exp')).dropna()
dd2['med']=dd2.groupby([dd2.index.year,dd2.index.month]).tot.transform('median'); bb=pd.cut(dd2.hh,[-1,0,2,5,10,24])
r1=(dd2.tot/dd2.med).groupby(bb).mean().mul(100).round(1).tolist(); r2=(dd2.tot/dd2.exp).groupby(bb).mean().mul(100).round(1).tolist(); print('a03',r1,r2)
b=['0시간','1~2시간','3~5시간','6~10시간','11시간 이상']
fig,ax=plt.subplots(figsize=(8.4,4)); x=np.arange(5); b1=ax.bar(x-0.2,r1,0.38,color=C[0],label='실제 여객 ÷ 월 중앙값'); b2=ax.bar(x+0.2,r2,0.38,color=C[1],label='실제 여객 ÷ 예상 탑승객')
for bars in (b1,b2):
    for r in bars: ax.text(r.get_x()+r.get_width()/2,r.get_height()+0.4,f'{r.get_height():.1f}%',ha='center',fontsize=9)
ax.set_ylim(80,110); ax.set_xticks(x); ax.set_xticklabels(b); ax.set_xlabel('하루 위험기상 시간'); ax.set_ylabel('%'); ax.set_title('하루 위험기상 시간별 여객 수준',loc='left',fontsize=13); ax.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(0.5,-0.15)); ax.grid(axis='x',visible=False); save(fig,'a03_위험기상시간별_여객수준')

# ===== 집계표 (results/) =====
E=lambda df,n:df.to_csv(f'{RES}/{n}.csv',encoding='utf-8-sig')
L={'fx_strongxw':'돌풍측풍25kt이상_%','fx_snow':'눈_%','ceil1000':'운고1000ft미만_%','vis5000':'시정5000m미만_%','fx_ts':'뇌우_%'}
E(mon.round(2).rename(columns=L).rename_axis('월'),'01_월별_위험기상_비율')
E(hr.round(2).rename(columns=L).rename_axis('시각'),'02_시간대별_위험기상_비율')
E(yr.round(2).rename(columns={**L,'haz':'위험기상전체_%'}).rename_axis('연도(1~10월)'),'03_연도별_위험기상_비율')
E(mh.rename('위험기상_시간').rename_axis('월'),'04_월별_위험기상_시간수')
E(pd.DataFrame({'평균풍_측풍_kt':w.crosswind.quantile([.5,.9,.99,1]).round(2),'돌풍_측풍_kt':w.gust_crosswind.quantile([.5,.9,.99,1]).round(2)}).rename_axis('분위수'),'05_측풍_분위수')
E(c2.round(3),'06_기상변수_상관행렬')
E(hp.round(0).rename(columns={'A':'도착_예상탑승객','D':'출발_예상탑승객'}).rename_axis('시각'),'07_시간대별_평균_예상탑승객')
E(pd.DataFrame({'일수':bb.value_counts().sort_index().values,'실제여객÷월중앙값_%':r1,'실제여객÷예상탑승객_%':r2},index=b).rename_axis('하루_위험기상시간'),'08_위험기상시간별_여객수준')
with open(f'{RES}/00_실행결과_요약.txt','w',encoding='utf-8') as fh:
    fh.write('기상·공항 운영 EDA 실행 결과 요약\n'); fh.write(f'관측 시간: {len(w):,} / 33,600\n')
    for k,v in out.items(): fh.write(f'{k}: {v}\n')
print('집계표 저장:',sorted(os.listdir(RES)))

# ===== 통합 EDA c01~c09 =====
if not A.merged:
    print('--merged 없음: c01~c09 건너뜀'); raise SystemExit
INK='#2b2a28'
m=pd.read_csv(A.merged,low_memory=False)
D=m[(m.route_scope=='DOMESTIC') & m.wx_obs_dt.notna()].copy()
print('통합 EDA 국내선: 기상 결합 편', len(D), ' / 기상 미결합 제외',int(((m.route_scope=='DOMESTIC')&m.wx_obs_dt.isna()).sum()))
H=['fx_strongxw','fx_lowvis','fx_lowceil','fx_snow','fx_ts']
for c in H+['fx_rain','fx_fog']: D['wx_'+c]=D['wx_'+c].map({True:1,False:0,'True':1,'False':0})
D['haz']=D[['wx_'+c for c in H]].max(axis=1).fillna(0).astype(bool)
wh=w[['dt','haz']].copy(); wh['ep']=((wh.haz!=wh.haz.shift()) | (wh.dt.diff()!=pd.Timedelta(hours=1))).cumsum(); L=wh[wh.haz].groupby('ep').size(); wh['eplen']=wh.ep.map(L).where(wh.haz)
D['obs']=pd.to_datetime(D.wx_obs_dt); D=D.merge(wh[['dt','eplen']].rename(columns={'dt':'obs'}),on='obs',how='left')
D['epcat']=pd.cut(D.eplen,[0,2,5,100],labels=['1~2h','3~5h','6h+']).cat.add_categories('없음').fillna('없음')
D['cong']=pd.qcut(D.ap_exp_dep_hh_pm1,3,labels=['낮음','중간','높음'])
D['hb']=pd.cut(D.scheduled_hour,[-1,9,12,16,19,24],labels=['~09','10~12','13~16','17~19','20~'])
# 전날 여객 비율은 결측이 많으므로 여기서 NaN<0.8로 분류하지 않음. c09에서 유효 표본만 따로 추림.
wd2=w.assign(date=(w.dt-pd.Timedelta(hours=1)).dt.strftime('%Y-%m-%d')).groupby('date').haz.sum()
DAILY=D.groupby('scheduled_date').agg(n=('target_cancelled','size'),cancel=('target_cancelled','mean'),delay=('target_delayed_if_operated','mean')).join(wd2.rename('hh'))
D['ym']=D.scheduled_date.str[:7]
MON=D.groupby('ym').agg(n=('target_cancelled','size'),cancel=('target_cancelled','mean'),delay=('target_delayed_if_operated','mean'))
MON['hh']=w.assign(ym=(w.dt-pd.Timedelta(hours=1)).dt.strftime('%Y-%m')).groupby('ym').haz.sum(); MON[['cancel','delay']]*=100; MON=MON.reset_index()
def save(fig,n):
    p=f'{OUT}/{n}.png'; fig.savefig(p,dpi=100,bbox_inches='tight'); plt.close(fig); Image.open(p).convert('RGB').quantize(64).save(p,optimize=True)

def agg(g):
    x=g.agg(n=('target_cancelled','size'),cancel=('target_cancelled','mean'),delay=('target_delayed_if_operated','mean')); x[['cancel','delay']]*=100; return x
def lab(ax,bars,fmt='{:.1f}%',horiz=False):
    for b in bars:
        if horiz: ax.text(b.get_width()+ax.get_xlim()[1]*0.01,b.get_y()+b.get_height()/2,fmt.format(b.get_width()),va='center',fontsize=9,color=INK)
        else: ax.text(b.get_x()+b.get_width()/2,b.get_height()+ax.get_ylim()[1]*0.01,fmt.format(b.get_height()),ha='center',fontsize=8.5,color=INK)
# c01 condition rates
names={'wx_fx_snow':'눈','wx_fx_lowvis':'시정 1,600m 미만','wx_fx_strongxw':'돌풍 측풍 25kt 이상','wx_fx_ts':'뇌전','wx_fx_lowceil':'운고 500ft 미만','wx_fx_rain':'비','wx_fx_fog':'안개'}
rows=[]
for c,nm in names.items():
    v=D[c].map({True:1,False:0,'True':1,'False':0,1:1,0:0,1.0:1,0.0:0})
    s=D[v==1]; rows.append((nm,s.target_cancelled.mean()*100,s.target_delayed_if_operated.mean()*100,len(s)))
s=D[~D.haz]; rows.append(('위험기상 없음',s.target_cancelled.mean()*100,s.target_delayed_if_operated.mean()*100,len(s)))
R=pd.DataFrame(rows,columns=['nm','c','d','n']).set_index('nm')
order=R.drop('위험기상 없음').sort_values('c').index.tolist(); order=['위험기상 없음']+order
fig,axs=plt.subplots(1,2,figsize=(10,4.2),sharey=True)
for ax,col,t,clr in [(axs[0],'c','결항률',C[1]),(axs[1],'d','지연률 (운항편)',C[0])]:
    vals=R.loc[order,col]; cols=['#b8b7b2' if i==0 else clr for i in range(len(order))]
    b=ax.barh(range(len(order)),vals,color=cols,height=0.6); ax.set_xlim(0,vals.max()*1.2); lab(ax,b,horiz=True); ax.set_title(t,loc='left',fontsize=11); ax.grid(axis='y',visible=False); ax.set_xlabel('%')
axs[0].set_yticks(range(len(order))); axs[0].set_yticklabels(order)
fig.suptitle('예측 시점 기상 조건별 결항률·지연률 (국내선 기상 결합 편)',x=0.02,ha='left',fontsize=13); fig.tight_layout(); save(fig,'c01_기상조건별_결항지연률')
# c02 gust crosswind bins
x=agg(D.groupby(pd.cut(D.wx_gust_crosswind,[-1,10,15,20,25,30,35,100]))); lbl=['10 이하','10~15','15~20','20~25','25~30','30~35','35 초과']
fig,axs=plt.subplots(1,2,figsize=(10,3.9))
for ax,col,t,clr in [(axs[0],'cancel','결항률',C[1]),(axs[1],'delay','지연률',C[0])]:
    b=ax.bar(range(7),x[col],color=clr,width=0.62); ax.set_ylim(0,x[col].max()*1.15); lab(ax,b); ax.set_xticks(range(7)); ax.set_xticklabels(lbl,fontsize=9); ax.set_title(t,loc='left',fontsize=11); ax.grid(axis='x',visible=False); ax.set_xlabel('돌풍 측풍 (kt)'); ax.set_ylabel('%')
fig.suptitle('돌풍 측풍 구간별 결항률·지연률',x=0.02,ha='left',fontsize=13); fig.tight_layout(); save(fig,'c02_돌풍측풍구간별_결항지연률')
# c03 episode length
x=agg(D.groupby('epcat')).loc[['없음','1~2h','3~5h','6h+']]
fig,ax=plt.subplots(figsize=(7.5,3.8)); b=ax.bar(['위험기상 없음','1~2시간','3~5시간','6시간 이상'],x.cancel,color=['#b8b7b2',C[1],C[1],C[1]],width=0.55); ax.set_ylim(0,x.cancel.max()*1.15); lab(ax,b,'{:.2f}%')
ax.set_title('위험기상 연속 구간 길이별 결항률',loc='left',fontsize=13); ax.set_ylabel('%'); ax.set_xlabel('항공편 예측 시점이 속한 위험기상 구간의 길이'); ax.grid(axis='x',visible=False); save(fig,'c03_위험기상지속시간별_결항률')
# c04 daily hazard hours
dd=DAILY; x=dd.groupby(pd.cut(dd.hh,[-1,0,2,5,10,24])).agg(days=('n','size'),cancel=('cancel','mean'))
fig,ax=plt.subplots(figsize=(7.5,3.8)); b=ax.bar([f'{a}\n({d:,}일)' for a,d in zip(['0시간','1~2시간','3~5시간','6~10시간','11시간 이상'],x.days)],x.cancel*100,color=C[1],width=0.55); ax.set_ylim(0,x.cancel.max()*115); lab(ax,b,'{:.2f}%')
ax.set_title('하루 위험기상 시간별 일평균 결항률',loc='left',fontsize=13); ax.set_ylabel('%'); ax.set_xlabel('하루 위험기상 시간 (해당 일수)'); ax.grid(axis='x',visible=False); save(fig,'c04_일위험기상시간별_결항률')
# c05 recent arrivals x hazard
D['rec']=pd.cut(D.recent_arrivals_3h_delay_rate,[-0.01,0.2,0.5,1.0],labels=['20% 이하','20~50%','50% 초과'])
x=agg(D.groupby(['rec','haz'])).reset_index()
fig,axs=plt.subplots(1,2,figsize=(10,3.9)); xi=np.arange(3)
for ax,col,t in [(axs[0],'cancel','결항률'),(axs[1],'delay','지연률')]:
    a=x[~x.haz][col].values; h=x[x.haz][col].values
    b1=ax.bar(xi-0.2,a,0.38,color=C[0],label='위험기상 없음'); b2=ax.bar(xi+0.2,h,0.38,color=C[1],label='위험기상'); ax.set_ylim(0,max(a.max(),h.max())*1.15); lab(ax,b1); lab(ax,b2)
    ax.set_xticks(xi); ax.set_xticklabels(['20% 이하','20~50%','50% 초과']); ax.set_xlabel('직전 3시간 도착편 지연율'); ax.set_title(t,loc='left',fontsize=11); ax.grid(axis='x',visible=False); ax.set_ylabel('%')
axs[1].legend(frameon=False,loc='upper left'); fig.suptitle('직전 도착 지연과 위험기상의 결합 효과',x=0.02,ha='left',fontsize=13); fig.tight_layout(); save(fig,'c05_직전도착지연x위험기상')
# c06 hour x haz delay
x=agg(D.groupby(['hb','haz'])).reset_index(); lbl=['~09시','10~12시','13~16시','17~19시','20시~']; xi=np.arange(5)
fig,axs=plt.subplots(1,2,figsize=(10,3.9))
for ax,col,t in [(axs[0],'cancel','결항률'),(axs[1],'delay','지연률')]:
    a=x[~x.haz][col].values; h=x[x.haz][col].values
    b1=ax.bar(xi-0.2,a,0.38,color=C[0],label='위험기상 없음'); b2=ax.bar(xi+0.2,h,0.38,color=C[1],label='위험기상'); ax.set_ylim(0,max(a.max(),h.max())*1.15); lab(ax,b1); lab(ax,b2)
    ax.set_xticks(xi); ax.set_xticklabels(lbl,fontsize=9); ax.set_xlabel('예정 출발 시간대'); ax.set_title(t,loc='left',fontsize=11); ax.grid(axis='x',visible=False); ax.set_ylabel('%')
axs[0].legend(frameon=False,loc='upper left'); fig.suptitle('출발 시간대 × 위험기상 결항률·지연률',x=0.02,ha='left',fontsize=13); fig.tight_layout(); save(fig,'c06_시간대x위험기상')
# c07 congestion x haz
x=agg(D.groupby(['cong','haz'])).reset_index(); xi=np.arange(3)
fig,axs=plt.subplots(1,2,figsize=(10,3.9))
for ax,col,t in [(axs[0],'cancel','결항률'),(axs[1],'delay','지연률')]:
    a=x[~x.haz][col].values; h=x[x.haz][col].values
    b1=ax.bar(xi-0.2,a,0.38,color=C[0],label='위험기상 없음'); b2=ax.bar(xi+0.2,h,0.38,color=C[1],label='위험기상'); ax.set_ylim(0,max(a.max(),h.max())*1.15); lab(ax,b1); lab(ax,b2)
    ax.set_xticks(xi); ax.set_xticklabels(['낮음','중간','높음']); ax.set_xlabel('출발 혼잡도 (예정 시각 ±1시간 예상 출발 탑승객, 3분위)'); ax.set_title(t,loc='left',fontsize=11); ax.grid(axis='x',visible=False); ax.set_ylabel('%')
axs[1].legend(frameon=False,loc='upper left'); fig.suptitle('출발 혼잡도 × 위험기상 결항률·지연률',x=0.02,ha='left',fontsize=13); fig.tight_layout(); save(fig,'c07_혼잡도x위험기상')
# c08 monthly two panels
mo=MON; xi=np.arange(len(mo))
fig,axs=plt.subplots(2,1,figsize=(10,5.4),sharex=True)
axs[0].plot(xi,mo.cancel,color=C[1],lw=2,marker='o',ms=3.5); axs[0].set_ylabel('결항률 (%)'); axs[0].set_title('월별 국내선 결항률',loc='left',fontsize=11)
axs[1].bar(xi,mo.hh,color=C[0],width=0.7); axs[1].set_ylabel('시간'); axs[1].set_title('월별 위험기상 시간',loc='left',fontsize=11); axs[1].grid(axis='x',visible=False)
for i in mo.cancel.nlargest(3).index: axs[0].annotate(f"{mo.ym[i]} {mo.cancel[i]:.2f}%",(i,mo.cancel[i]),textcoords='offset points',xytext=(6,2),fontsize=8.5,color=INK)
axs[1].set_xticks(xi[::3]); axs[1].set_xticklabels(mo.ym[::3],rotation=0,fontsize=8.5)
fig.suptitle(f'월별 결항률과 위험기상 시간 (월 단위 상관 {mo.cancel.corr(mo.hh):.2f})',x=0.02,ha='left',fontsize=13); fig.tight_layout(); save(fig,'c08_월별결항률_위험기상시간')
print(R.round(2))

# c09: 원래 코드는 NaN<0.8을 False로 간주해 77,654건을 정상 상태에 합산했음.
# 전날 실제여객 비율이 있는 편만 분석하고, 기상 미결합 편도 제외.
D9=D.loc[D.ap_pax_ratio_lag1.notna()].copy()
D9['drop']=D9.ap_pax_ratio_lag1.lt(0.8)
x=agg(D9.groupby(['drop','haz'])).reset_index()
x.to_csv(f'{RES}/c09_수정_집계.csv', index=False, encoding='utf-8-sig')
print('c09 유효 표본:',len(D9),'/ 원래 국내선 전체',int((m.route_scope=='DOMESTIC').sum()), '결측 제외',int((m.route_scope=='DOMESTIC').sum()-len(D9)))
print('c09 그룹별 개수:\n',x[['drop','haz','n']].to_string(index=False))
xi=np.arange(2)
fig,axs=plt.subplots(1,2,figsize=(10,3.9))
for ax,col,t in [(axs[0],'cancel','결항률'),(axs[1],'delay','지연률')]:
    a=x[~x.haz].set_index('drop')[col].reindex([False,True]).values; h=x[x.haz].set_index('drop')[col].reindex([False,True]).values
    b1=ax.bar(xi-0.2,a,0.38,color=C[0],label='위험기상 없음'); b2=ax.bar(xi+0.2,h,0.38,color=C[1],label='위험기상'); ax.set_ylim(0,max(a.max(),h.max())*1.15); lab(ax,b1); lab(ax,b2)
    ax.set_xticks(xi); ax.set_xticklabels(['전날 여객 급감 아님','전날 여객 급감\n(실제÷예상 < 0.8)']); ax.set_title(t,loc='left',fontsize=11); ax.grid(axis='x',visible=False); ax.set_ylabel('%')
axs[0].legend(frameon=False,loc='upper left'); fig.suptitle('전날 여객 급감 여부 × 위험기상 (여객비율 관측된 편만)',x=0.02,ha='left',fontsize=13); fig.tight_layout(); save(fig,'c09_전날여객급감x위험기상')

print('완료:',sorted(os.listdir(OUT)))
