from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FuncFormatter
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.patches import Rectangle
import zipfile, re, io, shutil
O=Path(__file__).resolve().parent/'figures'; D=Path(__file__).resolve().parent/'figure_data'
B='#456B91'; G='#167D68'; U='#C78C45'; RED='#B94E4E'; GR='#8F99A3'; P='#774D92'; DARK='#25323B'; LIGHT='#E5E9EC'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':10,'axes.titleweight':'semibold','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':DARK,'axes.linewidth':.7,'axes.labelcolor':DARK,'xtick.color':DARK,'ytick.color':DARK,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'legend.frameon':False,'figure.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42,'ps.fonttype':42,'axes.axisbelow':True})
def read(n):return pd.read_csv(D/(n+'.csv'))
def save(f,n):
    f.savefig(O/(n+'.pdf'),bbox_inches='tight',pad_inches=.06);f.savefig(O/(n+'.png'),dpi=320,bbox_inches='tight',pad_inches=.06);plt.close(f)
def grid(ax,axis='both'):ax.grid(axis=axis,color=LIGHT,lw=.55)
def panel(ax,s):ax.set_title(s,loc='left',pad=8)
def mark(ax, x,y,c,marker='o',s=35,**kw):return ax.scatter(x,y,c=c,marker=marker,s=s,edgecolors='white',linewidths=.6,zorder=4,**kw)
def sign(x, digits=2):return f'{x:+.{digits}f}'
# 3 physical feeder connectivity and exact coordinates
seg=read('feeder_segments')[['x1','y1','x2','y2']].to_numpy().reshape(-1,2,2)
assert len(seg)==905
sites=read('feeder_prosumer_locations');assert len(sites)==55 and (sites.pv_kw>0).sum()==50 and sites.rpc.sum()==30 and (sites.bess_kwh>0).sum()==15
f,ax=plt.subplots(figsize=(6.8,5.8),layout='constrained');ax.add_collection(LineCollection(seg,colors='#73818B',linewidths=.85,zorder=1)); colors={'A':'#207C90','B':'#D18037','C':'#7951A1'}
for phase,c in colors.items():
    g=sites[(sites.physical_phase==phase)&(sites.pv_kw>0)];mark(ax,g.x,g.y,c,s=48)
g=sites[sites.pv_kw==0]; ax.scatter(g.x,g.y,marker='x',s=43,c=DARK,lw=1.3,zorder=5)
g=sites[sites.rpc==1];ax.scatter(g.x,g.y,marker='+',s=20,c='white',lw=1.05,zorder=6)
g=sites[sites.bess_kwh>0];ax.scatter(g.x,g.y,marker='s',s=108,facecolors='none',edgecolors=DARK,lw=1,zorder=5)
mark(ax,0,0,DARK,'D',70);ax.annotate('MV/LV transformer',(0,0),xytext=(16,8),textcoords='offset points',arrowprops=dict(arrowstyle='-',color=DARK,lw=.8),fontsize=8)
ax.set_aspect('equal');ax.autoscale();ax.margins(.08);ax.set(xlabel='Easting relative to transformer (m)',ylabel='Northing relative to transformer (m)');grid(ax)
handles=[Line2D([],[],marker='o',ls='',color=c,label=f'PV · phase {p}',ms=6) for p,c in colors.items()]+[Line2D([],[],marker='x',ls='',color=DARK,label='Load only',ms=6),Line2D([],[],marker='P',ls='',color=GR,label='RPC (white +)',ms=6),Line2D([],[],marker='s',ls='',mfc='none',color=DARK,label='BESS',ms=7)]
ax.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,-.13),ncol=3);save(f,'feeder_topology_pv_bess_v17')
# 5 signed metric changes and actual thermal headroom
s=read('03_ANALYSIS_SUMMARY'); base=s.iloc[0]; rs=s.iloc[1]; assert base.Method=='Base-DPQOE' and rs.Method=='RSOR-DPQOE'
metrics=['PV_Used_kWh','Inverter_AC_Output_kWh','PV_Curtailed_kWh','Q_Absorption_kvarh','Network_Losses_kWh']; names=['Utilized PV','PV–BESS AC output','PV curtailment','Q absorption','Network losses']; d=np.array([100*(rs[m]/base[m]-1) for m in metrics]);f,(ax,bx)=plt.subplots(1,2,figsize=(7.1,3.0),gridspec_kw={'width_ratios':[1.65,1]},layout='constrained');y=np.arange(len(d));ax.axvline(0,color=DARK,lw=.8);ax.hlines(y,0,d,color=G,lw=2);mark(ax,d,y,G,s=34);ax.set_yticks(y,names);ax.invert_yaxis();ax.set(xlim=(-14.5,3.6),xlabel='RSOR relative to Base (%)');grid(ax,'x');panel(ax,'(a) Energy and reactive support')
for i,v in enumerate(d):ax.annotate(sign(v),(v,i),xytext=(5 if v>=0 else -5,0),textcoords='offset points',ha='left' if v>=0 else 'right',va='center',fontsize=8)
head=100-np.array([base.Max_Line_Loading_pct,rs.Max_Line_Loading_pct]);bx.barh([0,1],head,color=[B,G],height=.38);bx.set_yticks([0,1],['Base','RSOR']);bx.invert_yaxis();bx.set(xlim=(0,5.3),xlabel='Remaining thermal margin (pp)');grid(bx,'x');panel(bx,'(b) Thermal margin')
for i,v in enumerate(head):bx.text(v+.10,i,f'{v:.2f}',va='center');bx.text(v/2,i,f'Peak {100-v:.2f}%',fontsize=7,color='white',ha='center',va='center')
save(f,'deterministic')
# 6 matched scatter panels; no interpolated Pareto front
ab=read('ablation'); pa=read('parameter_sweep'); base=ab.iloc[0]
def xy(d): return 100*(d.PV_Used_kWh/base.PV_Used_kWh-1),100*(1-d.Q_Absorption_kvarh/base.Q_Absorption_kvarh)
norm=Normalize(95,100); cmap=plt.get_cmap('viridis')
f,(ax,bx)=plt.subplots(1,2,figsize=(7.15,3.55),layout='constrained')
# Panel a uses a compact zoom of the ablation cluster; baseline remains explicit in panel b.
for j,r in enumerate(ab.itertuples(index=False)):
    x,y=xy(r)
    if j==0: continue
    ax.scatter(x,y,c=[r.Max_Line_Loading_pct],norm=norm,cmap=cmap,s=76 if j==4 else 50,marker='D' if j==4 else 'o',edgecolors=G if j==4 else DARK,linewidths=1.5 if j==4 else .5,zorder=4)
    offsets={'E':(12,14),'E+R':(-13,20),'E+B':(8,-15),'E+R+B':(-14,-17)}
    dx,dy=offsets[r.Variant]; ax.annotate(r.Variant,(x,y),xytext=(dx,dy),textcoords='offset points',ha='left' if dx>0 else 'right',va='center',fontsize=8,arrowprops=dict(arrowstyle='-',color=GR,lw=.6),color=G if j==4 else DARK,weight='semibold' if j==4 else 'normal')
ax.set(xlim=(.66,.98),ylim=(10.9,12.2),xlabel='Utilized PV gain (%)',ylabel='Q absorption reduction (%)');grid(ax);panel(ax,'(a) Component ablation');ax.text(.03,.04,'Base reference: (0, 0), outside view',transform=ax.transAxes,fontsize=7,color=DARK)
for r in pa.itertuples(index=False):
    x,y=xy(r); nominal=r.Variant=='0.25/75'
    bx.scatter(x,y,c=[r.Max_Line_Loading_pct],norm=norm,cmap=cmap,s=76 if nominal else 48,marker='D' if nominal else 'o',edgecolors=G if nominal else DARK,linewidths=1.5 if nominal else .5,zorder=4)
    dx,dy={'0.15/60':(-8,6),'0.25/60':(-7,-5),'0.35/60':(-4,-15),'0.15/75':(8,1),'0.25/75':(-6,9),'0.35/75':(8,-10),'0.15/90':(5,3),'0.25/90':(5,3),'0.35/90':(5,3)}[r.Variant]
    bx.annotate(r.Variant,(x,y),xytext=(dx,dy),textcoords='offset points',ha='right' if dx<0 else 'left',fontsize=7,color=G if nominal else DARK,weight='semibold' if nominal else 'normal',arrowprops=dict(arrowstyle='-',color=GR,lw=.45) if r.Variant in ['0.15/60','0.25/60','0.35/60','0.35/75'] else None)
bx.scatter(0,0,c=[base.Max_Line_Loading_pct],norm=norm,cmap=cmap,marker='s',s=50,edgecolors=DARK,lw=.6);bx.annotate('Base',(0,0),xytext=(5,5),textcoords='offset points',fontsize=8)
bx.set(xlim=(-.08,2.03),ylim=(-1,24),xlabel='Utilized PV gain (%)');grid(bx);panel(bx,'(b) Sampled operating trade-offs');cb=f.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),ax=[ax,bx],pad=.025,shrink=.88);cb.set_label('Peak line loading (%)');save(f,'ablation_pareto')
# 7 explicit thermal tradeoff
u=read('uniform_q'); uni=u[u.alpha.notna()].sort_values('alpha'); bb=u[u.name=='base'].iloc[0]; rr=u[u.name=='rsor'].iloc[0];f,(ax,bx)=plt.subplots(1,2,figsize=(7.1,3.5),gridspec_kw={'width_ratios':[1.25,1]},layout='constrained');ax.plot([*uni.Q_Absorption_kvarh,bb.Q_Absorption_kvarh],[*uni.PV_Used_kWh,bb.PV_Used_kWh],ls='--',c=U,lw=1);mark(ax,uni.Q_Absorption_kvarh,uni.PV_Used_kWh,U,s=45);mark(ax,bb.Q_Absorption_kvarh,bb.PV_Used_kWh,B,'s',55);mark(ax,rr.Q_Absorption_kvarh,rr.PV_Used_kWh,G,'D',60)
for row in uni.itertuples():ax.annotate(f'{row.alpha:.2f}',(row.Q_Absorption_kvarh,row.PV_Used_kWh),xytext=(2,7),textcoords='offset points',fontsize=8)
ax.annotate('Base',(bb.Q_Absorption_kvarh,bb.PV_Used_kWh),xytext=(-4,7),textcoords='offset points',ha='right',color=B);ax.annotate('RSOR',(rr.Q_Absorption_kvarh,rr.PV_Used_kWh),xytext=(-6,-12),textcoords='offset points',ha='right',color=G,weight='semibold');ax.set(xlabel='Q absorption (kvarh)',ylabel='Utilized PV energy (kWh)',xlim=(135,302),ylim=(1140,1193));grid(ax);panel(ax,'(a) Energy–Q relationship')
rows=pd.concat([u[u.name=='base'],u[u.name=='rsor'],uni.sort_values('alpha',ascending=False)]); h=100-rows.Max_Line_Loading_pct.to_numpy();lab=['Base','RSOR']+[f'a = {a:.2f}' for a in rows.alpha.iloc[2:]];y=np.arange(7);bx.barh(y,h,color=[B,G]+[U]*5,height=.58);bx.set_yticks(y,lab);bx.invert_yaxis();bx.set(xlim=(0,5.25),xlabel='Remaining thermal margin (pp)');panel(bx,'(b) Thermal margin');grid(bx,'x');
for i,v in enumerate(h):bx.text(max(v,.03)+.08,i,f'{v:.3f}' if v>=.001 else '<0.001',va='center',fontsize=8)
save(f,'uniform_q')
# 8 scenario signed delta panels, nominal highlight
sc=read('scenario');f,axs=plt.subplots(1,3,figsize=(7.1,2.95),layout='constrained',sharey=True);y=np.arange(len(sc));
for j,(ax,k,title,lim) in enumerate(zip(axs,['PV_gain_pct','Q_red_pct','Loading_delta_pp'],['PV gain (%)','Q reduction (%)','Peak loading Δ (pp)'],[(0,1.03),(0,15),(-1.8,2.2)])):
    v=sc[k];cc=[G if n=='Nominal' else (U if j==2 and x>0 else B) for n,x in zip(sc.Label,v)];ax.barh(y,v,color=cc,height=.52);ax.axvline(0,c=DARK,lw=.7);ax.set(xlim=lim,xlabel=title);grid(ax,'x');ax.set_yticks(y,sc.Label);ax.tick_params(axis='y',length=0,labelleft=j==0);ax.set_ylim(len(y)-.5,-.5)
    for i,x in enumerate(v):ax.annotate(f'{x:+.2f}' if j==2 else f'{x:.2f}',(x,i),xytext=(3 if x>=0 else -3,0),textcoords='offset points',ha='left' if x>=0 else 'right',va='center',fontsize=7)
save(f,'scenario')
# 9 voltage extrema from all LV time series, same range and two method columns
sy=read('voltage_extrema_cases');caseids=['8232a245f3c54f8b','ab99fb8469778b05','d16c03173846d26c','e4f335bae3a26044','f17fab4e9a60eae9'];cases=[sy[sy.Run_ID==i].sort_values('Step') for i in caseids];assert all(len(c)==144 for c in cases)
f,axs=plt.subplots(2,2,figsize=(7.1,4.3),sharex=True,sharey='row',layout='constrained');
for col,(pv,bess,c,name) in enumerate([(1,3,B,'Base-DPQOE'),(2,4,G,'RSOR-DPQOE')]):
    for row,k in enumerate(['Voltage_Max_pu','Voltage_Min_pu']):
        ax=axs[row,col];
        for j,style,clr,label in [(0,':',GR,'Load only'),(pv,'--',c,'PV only'),(bess,'-',c,'PV + BESS')]:ax.plot(cases[j].Step/6,cases[j][k],ls=style,color=clr,lw=1.25 if j!=bess else 1.55,label=label)
        if row==0:ax.axhline(1.05,c=RED,ls='--',lw=.8);ax.set_title(name,loc='left')
        if col==0:ax.set_ylabel('Maximum LV voltage (pu)' if row==0 else 'Minimum LV voltage (pu)')
        if row==1:ax.set_xlabel('Time (h)')
        ax.set(xlim=(0,24),xticks=np.arange(0,25,4));grid(ax)
axs[0,0].legend(loc='upper left',fontsize=7.5);axs[0,0].set_ylim(.987,1.056);axs[1,0].set_ylim(.933,1.001);save(f,'pv_bess_voltage_isolation_v17')
# 10 real 50 prosumers, distinguish neutral exactly using original 1e-6 criterion
p=read('prosumer').merge(sites[['house','bess_kwh']],left_on='Prosumer',right_on='house',validate='one_to_one');assert len(p)==50
for k in ['PV_gain','Q_reduction']:p.loc[p[k].abs()<1e-6,k]=0
assert (p.PV_gain>0).sum()==28 and (p.PV_gain<0).sum()==12 and (p.Q_reduction>0).sum()==26 and (p.Q_reduction<0).sum()==4
f,(ax,bx)=plt.subplots(1,2,figsize=(7.1,3.75),gridspec_kw={'width_ratios':[1.18,1]},layout='constrained');xl=(min(-.32,p.PV_gain.min()-.06),p.PV_gain.max()+.12);yl=(min(-.65,p.Q_reduction.min()-.12),p.Q_reduction.max()+.4);ax.set(xlim=xl,ylim=yl,xlabel='Utilized PV change (kWh)',ylabel='Q absorption reduction (kvarh)');ax.add_patch(Rectangle((0,0),xl[1],yl[1],facecolor=G,alpha=.065,edgecolor='none'));ax.add_patch(Rectangle((xl[0],0),-xl[0],yl[1],facecolor=U,alpha=.075,edgecolor='none'));ax.add_patch(Rectangle((xl[0],yl[0]),-xl[0],-yl[0],facecolor=RED,alpha=.075,edgecolor='none'));ax.add_patch(Rectangle((0,yl[0]),xl[1],-yl[0],facecolor=B,alpha=.06,edgecolor='none'));ax.axhline(0,c=GR,lw=.8);ax.axvline(0,c=GR,lw=.8);grid(ax);ax.set_title('(a) Prosumer outcome map',loc='left',pad=36)
for rpc,c,marker in [(0,GR,'s'),(1,G,'o')]:
    for batt in [False,True]:
        g=p[(p.RPC==rpc)&((p.bess_kwh>0)==batt)];ax.scatter(g.PV_gain,g.Q_reduction,s=27,marker=marker,facecolors='none' if batt else c,edgecolors=c,lw=1,alpha=.9,zorder=4)
sel=list(dict.fromkeys([p.loc[p.Q_reduction.idxmax(),'Prosumer'],p.loc[p.PV_gain.idxmin(),'Prosumer'],p.loc[p.PV_gain.idxmax(),'Prosumer'],p.loc[p.Q_reduction.idxmin(),'Prosumer']]))
for name in sel:
    z=p[p.Prosumer==name].iloc[0];ax.annotate(name,(z.PV_gain,z.Q_reduction),xytext=(4,5),textcoords='offset points',fontsize=7)
ax.legend(handles=[Line2D([],[],marker='o',ls='',color=G,label='RPC',ms=5),Line2D([],[],marker='s',ls='',color=GR,label='Non-RPC',ms=5),Line2D([],[],marker='o',ls='',color=DARK,mfc='none',label='BESS (open)',ms=5)],loc='upper right',fontsize=7)
# exact same selected customers plus 2 max/min combined cases chosen by transparent ranks
for name in p.sort_values('Q_reduction',ascending=False).Prosumer:
    if name not in sel:sel.append(name)
    if len(sel)==6:break
z=p.set_index('Prosumer').loc[sel]; y=np.arange(len(z));bx.axvline(0,c=GR,lw=.8);bx.barh(y,z.PV_gain,color=[G if v>=0 else U for v in z.PV_gain],height=.42);bx.set_yticks(y,z.index);bx.invert_yaxis();bx.set(xlabel='Utilized PV change (kWh)',xlim=(xl[0]-.13,xl[1]+.2));grid(bx,'x');bx.set_title('(b) Selected prosumers',loc='left',pad=36);top=bx.twiny();top.spines['top'].set_visible(True);top.set(xlabel='Q reduction (kvarh)',xlim=(yl[0]-.4,yl[1]+.55));top.scatter(z.Q_reduction,y,c=P,marker='D',s=32,zorder=5,edgecolors='white',lw=.5);top.tick_params(axis='x',colors=P);top.xaxis.label.set_color(P);save(f,'prosumer')
# 11 MC gain scatter with PV factor and mean; marginal quantitative annotation
m=pd.read_csv(D/'mc_reproduction/Sekil_11_100_Nokta.csv').rename(columns={'PV_carpani_yeni':'pv_factor'});m['delta_q_absorption_kvarh']=-m.Q_azalmasi_kvarh_yeni;m['delta_pv_used_mwh']=m.PV_kazanci_kWh_yeni/1000;x=-m.delta_q_absorption_kvarh;y=1000*m.delta_pv_used_mwh;assert len(m)==100 and (x>0).all() and (y>0).all();f,ax=plt.subplots(figsize=(6.5,3.8),layout='constrained');scat=ax.scatter(x,y,c=m.pv_factor,cmap='viridis',s=34,edgecolors='white',linewidths=.45,alpha=.9);ax.axvline(x.mean(),c=GR,lw=.8,ls='--');ax.axhline(y.mean(),c=GR,lw=.8,ls='--');mark(ax,x.mean(),y.mean(),DARK,'D',65);ax.annotate(f'Mean: {y.mean():.2f} kWh, {x.mean():.2f} kvarh',(x.mean(),y.mean()),xytext=(-6,-20),textcoords='offset points',ha='right',fontsize=8,arrowprops=dict(arrowstyle='-',lw=.6,color=GR));ax.text(.02,.96,'100/100 paired gains in both metrics',transform=ax.transAxes,va='top',color=G,weight='semibold');ax.set(xlabel='Q absorption reduction (kvarh)',ylabel='Utilized PV gain (kWh)',xlim=(22.5,35.3),ylim=(1.8,13));grid(ax);cb=f.colorbar(scat,ax=ax,pad=.02);cb.set_label('PV scaling factor');save(f,'mc_paired_pv_q_changes_v17')
# 12 daily actual voltage/thermal security + ECDF thermal + tight replay difference
ms=pd.read_csv(D/'mc_reproduction/Sekil_12_Gunluk_200_Nokta.csv').rename(columns={k+'_fresh':k for k in ['peak_loading_pct','max_lv_voltage_pu','lv_ov_steps_exact','thermal_overload_steps']});rep=pd.read_csv(D/'mc_reproduction/Sekil_12_Kritik_Tekrarlar.csv').rename(columns={k+'_fresh':k for k in ['max_lv_voltage_pu','raw_max_lv_voltage_pu']}); assert len(ms)==200 and len(rep)==1104 and not ms.lv_ov_steps_exact.any() and not ms.thermal_overload_steps.any();f=plt.figure(figsize=(7.1,5.4),layout='constrained');gs=f.add_gridspec(2,2,height_ratios=[1.15,1]);ax=f.add_subplot(gs[0,:]);bx=f.add_subplot(gs[1,0]);cx=f.add_subplot(gs[1,1]);
# Plot voltage headroom in micro-pu on log scale (positive margins), thermal x. log makes actual separation visible; label explicit.
for method,c,marker in [('base',B,'o'),('rsor',G,'^')]:
    d=ms[ms.method==method]; v=(1.05-d.max_lv_voltage_pu)*1e6; assert (v>0).all();ax.scatter(d.peak_loading_pct,v,c=c,marker=marker,s=27,alpha=.72,edgecolors='white',linewidths=.35,label=method.upper());h=np.sort(d.peak_loading_pct.values);bx.step(h,np.arange(1,len(h)+1)/len(h)*100,where='post',color=c,lw=1.6,label=method.upper());
ax.set_yscale('log');ax.set(xlabel='Daily peak line loading (%)',ylabel='Upper-voltage margin (µpu)');ax.axvline(100,c=RED,ls='--',lw=1);ax.set_xlim(ms.peak_loading_pct.min()-.2,100.18);grid(ax);ax.legend(loc='upper left',ncol=2);panel(ax,'(a) Daily maxima: 100 paired realizations');ax.text(.98,.06,'0/200 upper-voltage or thermal violations',transform=ax.transAxes,ha='right',va='bottom',fontsize=8,color=G,bbox=dict(facecolor='white',edgecolor='none',alpha=.88,pad=2))
bx.axvline(99.9,c=RED,ls='--',lw=.9);bx.set(xlabel='Peak line loading (%)',ylabel='Cumulative realizations (%)',xlim=(94,100.05),ylim=(0,103));grid(bx);panel(bx,'(b) Thermal loading distribution');bx.text(.03,.93,'≥99.9%: Base 45/100\n                 RSOR 52/100',transform=bx.transAxes,va='top',fontsize=7.6)
err=(rep.max_lv_voltage_pu-rep.raw_max_lv_voltage_pu)*1e10;bins=np.linspace(-max(abs(err))-.03,max(abs(err))+.03,23);cx.hist([err[rep.method=='base'],err[rep.method=='rsor']],bins=bins,color=[B,G],label=['Base','RSOR'],stacked=True,alpha=.85);cx.axvline(0,c=DARK,lw=.7);cx.set(xlabel=r'Replay − daily voltage ($10^{-10}$ pu)',ylabel='Number of replays');grid(cx,'y');panel(cx,'(c) Fixed-dispatch replay');cx.text(.97,.94,f'n = {len(rep):,}\n0 observed voltage violations',transform=cx.transAxes,ha='right',va='top',fontsize=7.5);save(f,'mc_all_lv_security_and_replay_v17')
