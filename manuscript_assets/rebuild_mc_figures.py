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
