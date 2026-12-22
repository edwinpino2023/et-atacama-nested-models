# Autor: Edwin M. Pino Vargas · Universidad Nacional Jorge Basadre Grohmann, Tacna, Perú
# ORCID: https://orcid.org/0000-0001-7432-4364 · epinov@unjbg.edu.pe
# Proyecto: Modelos anidados de evapotranspiración de referencia derivados de datos en el desierto de Atacama
# Licencia: MIT
from config import *
import numpy as np, pandas as pd, json, pickle, warnings
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.ticker
from matplotlib.patches import FancyBboxPatch
from scipy import stats as st
warnings.filterwarnings('ignore')
from derive import D, terms
from structures import A, loyo, XS
plt.rcParams.update({'font.family':['Verdana','DejaVu Sans'],'font.size':10,'axes.labelsize':10,'axes.titlesize':10,'xtick.labelsize':10,'ytick.labelsize':10,'legend.fontsize':10,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':0.8,'savefig.dpi':600,'figure.dpi':100})
BL='#0072B2';VM='#D55E00';GR='#009E73';PU='#CC79A7';GY='#6B7780';INK='#1F2A33';OR='#B36B00'
S=json.load(open(OUTDIR/'stats.json')); PRED=pickle.load(open(OUTDIR/'pred.pkl','rb'))
def save(fig,n):
    fig.savefig(FIGDIR/f'{n}.png',dpi=600,bbox_inches='tight',facecolor='white'); plt.close(fig)
SN={'Y':'La Yarada (40 m)','P':'Pichones (550 m)'}
# ---- F1 workflow
fig,ax=plt.subplots(figsize=(6.3,6.6)); ax.axis('off'); ax.set_xlim(0,100); ax.set_ylim(0,106)
def box(x,y,w,h,t,c,fc,tc='white',fs=10,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.4,rounding_size=1.5',fc=fc,ec=c,lw=1.2)); ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,color=tc,fontweight='bold' if bold else 'normal',linespacing=1.3)
def arr(x1,y1,x2,y2): ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='-|>',color=GY,lw=1.2))
box(1,88,47,16,'Estaciones\nLa Yarada 2005–2020\nPichones 2019–2025\n6 581 días','#8FB6CF','#EAF2F7',INK)
box(52,88,47,16,'Control de calidad\n≥ 44 de 48 registros\npor día','#8FB6CF','#EAF2F7',INK)
arr(48,96,52,96)
box(8,66,84,15,'Biblioteca de términos físicos\n15 (T) · 29 (T, Rs, HR) · 37 (T, Rs, HR, u)','#8FB6CF','#EAF2F7',INK)
arr(75,88,60,81.5)
box(8,46,84,14,'Selección hacia adelante con\nvalidación cruzada un-año-fuera','#8FB6CF','#EAF2F7',INK)
arr(50,66,50,60.5)
for i,(t,c) in enumerate([('M1\nTmax, Tmin\nHargreaves–\nSamani',BL),('M2\n+ Rs, HR\nPriestley–\nTaylor',GR),('M3\n+ u\nPenman\n(√u·DPV)',VM)]):
    box(2+i*33,24,30,16,t,c,c,'white',10,True); arr(50,46,17+i*33,40.5)
box(1,1,98,15,'Validación: un-año-fuera · entre estaciones · hacia el futuro\n10 modelos universales · deriva · bootstrap en bloques','#8FB6CF','#F4F7F9',INK,10)
for i in range(3): arr(17+i*33,24,50,16.5)
save(fig,'F1_flujo')
# ---- F2 climatologia
fig,axs=plt.subplots(2,2,figsize=(6.3,5.6)); mn=list('EFMAMJJASOND')
vars_=[('ETd','ET$_0$ de consola (mm d$^{-1}$)'),('Rs','Rs (MJ m$^{-2}$ d$^{-1}$)'),('T','T (°C)'),('RH','HR (%)')]
for ax,(v,lab),pl in zip(axs.ravel(),vars_,'abcd'):
    for s,c in [('Y',BL),('P',VM)]:
        d=D[s]; g=d.groupby(d.index.month)[v]; m=g.mean(); sd=g.std()
        ax.plot(range(1,13),m.values,color=c,lw=2,marker='o',ms=4,label=SN[s]); ax.fill_between(range(1,13),(m-sd).values,(m+sd).values,color=c,alpha=0.15,lw=0)
    ax.set_xticks(range(1,13)); ax.set_xticklabels(mn); ax.set_ylabel(lab); ax.text(0.02,0.95,pl,transform=ax.transAxes,fontweight='bold',va='top',fontsize=11)
axs[0,0].legend(frameon=False,loc='upper center',bbox_to_anchor=(1.1,1.25),ncol=2)
fig.tight_layout(); save(fig,'F2_clima')
# ---- F3 hexbin obs vs pred
fig,axs=plt.subplots(2,3,figsize=(6.3,5.2),sharex=False)
for i,s in enumerate('YP'):
    y=D[s]['ETd'].values; P=PRED[(s,'ETd')]
    for j,m in enumerate(['M1','M2','M3']):
        ax=axs[i,j]; hb=ax.hexbin(y,P[m],gridsize=40,cmap='Blues',mincnt=1,bins='log',linewidths=0); lim=[0.4,7.2] if s=='Y' else [0.4,6.6]
        ax.plot(lim,lim,color=VM,lw=1.2); ax.set_xlim(lim); ax.set_ylim(lim)
        e=P[m]-y; rm=np.sqrt(np.mean(e**2)); ns=1-np.sum(e**2)/np.sum((y-y.mean())**2)
        ax.text(0.04,0.95,f'RMSE = {rm:.2f}\nNSE = {ns:.3f}',transform=ax.transAxes,va='top',fontsize=10,bbox=dict(fc='white',ec='none',alpha=0.8))
        if i==0: ax.set_title(['M1 (T)','M2 (T, Rs, HR)','M3 (T, Rs, HR, u)'][j])
        if j==0: ax.set_ylabel(SN[s]+'\nET$_0$ estimada (mm d$^{-1}$)',fontsize=10)
        if i==1 and j==1: ax.set_xlabel('ET$_0$ de consola (mm d$^{-1}$)')
fig.tight_layout(); save(fig,'F3_dispersion')
# ---- F4 forest RMSE (CI)
OUT=S['OUT']
def lab(k):
    return k.replace('orig ','').replace('recal ','').replace('FAO-56 Penman-Monteith','FAO-56 PM').replace('Hargreaves-Samani','Hargreaves–Samani').replace('Priestley-Taylor','Priestley–Taylor').replace('PT','Priestley–Taylor').replace('HS','Hargreaves–Samani').replace('Blaney-Criddle','Blaney–Criddle').replace('Irmak (Rs,T)','Irmak').replace('Jensen-Haise','Jensen–Haise')
fig,axs=plt.subplots(2,2,figsize=(6.3,7.6),sharey='row')
for i,s_ in enumerate('YP'):
    r0=OUT[f'{s_}|ETd']; keys=[k for k in r0 if not k.startswith('_') and k!='M3-H' and k!='recal HS']; keys=sorted(keys,key=lambda k:-r0[k]['RMSE'])
    for j,tg in enumerate(['ETd','ETpm']):
        ax=axs[i,j]; r=OUT[f'{s_}|{tg}']
        for n,k in enumerate(keys):
            if k not in r: continue
            c=BL if k in('M1','M2','M3') else (GR if k.startswith('recal') else GY)
            x=r[k]['RMSE']; lo,hi=r[k]['CI']['RMSE']; mk='s' if k in('M1','M2','M3') else 'o'
            ax.plot([lo,min(hi,1.0)],[n,n],color=c,lw=1.6); ax.plot(min(x,1.0),n,mk,color=c,ms=5.5)
            if x>1.0: ax.text(0.99,n+0.05,f'{x:.2f} →',ha='right',va='center',fontsize=10,color=INK)
        ax.set_yticks(range(len(keys))); ax.set_yticklabels([(k if k in('M1','M2','M3') else ('R: ' if k.startswith('recal') else 'O: ')+lab(k)) for k in keys],fontsize=10)
        ax.set_xlim(0,1.0); ax.axvline(r['M2']['RMSE'],color=BL,lw=0.8,ls=':'); ax.set_xticks([0,0.5,1.0])
        ax.set_title(f"{SN[s_].split(' (')[0]} · "+('consola' if tg=='ETd' else 'FAO-56 PM'),fontsize=10); ax.set_xlabel('RMSE (mm d$^{-1}$)')
        ax.grid(axis='x',color='#E3E8EC',lw=0.6); ax.set_axisbelow(True)
        if j==1: ax.tick_params(labelleft=False)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([0],[0],marker='s',color=BL,lw=1.6,label='Derivado'),Line2D([0],[0],marker='o',color=GR,lw=1.6,label='R: recalibrado'),Line2D([0],[0],marker='o',color=GY,lw=1.6,label='O: parámetros originales')],loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(0.5,-0.01),fontsize=10)
fig.tight_layout(rect=(0,0.04,1,1)); save(fig,'F4_forest')
# ---- robustez (M3 anidado) y F5 heatmap
F={'M1':['HS'],'M2':['W·Rs','HR','Ra·Tm'],'M3':['W·Rs','HR','Ra·Tm','√u·vpd']}
ROB=json.load(open(OUTDIR/'rob.json'))
fig,axs=plt.subplots(1,2,figsize=(6.3,2.9)); cols=['LOYO Y','LOYO P','Y→P','P→Y','Forward']
for ax,tg in zip(axs,['ETd','ETpm']):
    Z=np.array([[ROB[f'{tg}|{m}'][c] for c in cols] for m in ['M1','M2','M3','M3-H']]); im=ax.imshow(Z,cmap='Blues',vmin=0,vmax=0.6,aspect='auto')
    for a in range(4):
        for b in range(5): ax.text(b,a,f'{Z[a,b]:.2f}',ha='center',va='center',color='white' if Z[a,b]>0.33 else INK,fontsize=8)
    ax.set_xticks(range(5)); ax.set_xticklabels(['LOYO Yarada','LOYO Pichones','Yarada→Pichones','Pichones→Yarada','Futuro / Forward'],fontsize=10,rotation=0) if False else ax.set_xticklabels(['UAF\nY','UAF\nP','Y→P','P→Y','Futuro'],fontsize=10); ax.set_yticks(range(4)); ax.set_yticklabels(['M1','M2','M3','M3-H']); ax.set_title('Frente a ET$_0$ de consola' if tg=='ETd' else 'Frente a FAO-56 PM'); ax.spines[:].set_visible(False); ax.tick_params(length=0)
fig.tight_layout(); save(fig,'F5_robustez')
# ---- F6 Bland-Altman + estacional
import matplotlib.gridspec as gsp
fig=plt.figure(figsize=(6.3,5.6)); G=gsp.GridSpec(2,2,figure=fig,height_ratios=[1,0.85]); axs=[fig.add_subplot(G[0,0]),fig.add_subplot(G[0,1]),fig.add_subplot(G[1,:])]
for ax,s,pl in zip(axs[:2],'YP','ab'):
    y=D[s]['ETd'].values; p=PRED[(s,'ETd')]['M2']; mean=(y+p)/2; diff=p-y; dg=S['OUT'][f'{s}|ETd']['_diag']['M2']
    ax.hexbin(mean,diff,gridsize=35,cmap='Blues',mincnt=1,bins='log',linewidths=0,extent=(0.5,6.5,-0.8,0.8))
    for v,ls in [(dg['BA_bias'],'-'),(dg['BA_lo'],'--'),(dg['BA_hi'],'--')]: ax.axhline(v,color=VM,lw=1.1,ls=ls)
    ax.set_ylim(-0.8,0.8); ax.set_xlim(0.5,6.5); ax.set_xlabel('Media (mm d$^{-1}$)'); ax.set_title(SN[s],fontsize=10)
    ax.text(0.97,0.96,f"±{1.96*np.std(diff):.2f}",transform=ax.transAxes,ha='right',va='top',color=VM,fontsize=10)
    ax.text(0.02,0.04,pl,transform=axs[0].transAxes if False else ax.transAxes,fontweight='bold')
axs[0].set_ylabel('M2 − consola (mm d$^{-1}$)')
ax=axs[2]; seas=['DEF','MAM','JJA','SON']; w=0.2; x=np.arange(4)
for k,(s,c) in enumerate([('Y',BL),('P',VM)]):
    sd=S['OUT'][f'{s}|ETd']['_seasonal']['M2']; ax.bar(x+(k-0.5)*0.35,[sd[q] for q in seas],0.32,color=c,label=SN[s].split(' (')[0])
ax.set_xticks(x); ax.set_xticklabels(['DEF','MAM','JJA','SON']); ax.set_ylabel('RMSE M2 (mm d$^{-1}$)'); ax.set_ylim(0,0.30); ax.legend(frameon=False,fontsize=10,ncol=2,loc='upper center'); ax.set_title('Estacional',fontsize=10)
fig.tight_layout(); save(fig,'F6_residuos')
# ---- F7 deriva
DR=S['DR']; yrs=np.array(DR['years']); fig,axs=plt.subplots(1,2,figsize=(6.3,3.6),gridspec_kw={'width_ratios':[1.25,1]})
ax=axs[0]; r1=np.array(DR['ratio']); r2=np.array(DR['ratio_pm'])
ax.plot(yrs,r1,'o-',color=BL,lw=1.8,ms=5,label='ET$_0$ consola / M1'); ax.plot(yrs,r2,'s-',color=GR,lw=1.8,ms=5,label='FAO-56 PM / M1')
sl,ic,_,_=st.theilslopes(r1,yrs); ax.plot(yrs,ic+sl*yrs,'--',color=BL,lw=1); ax.axvline(DR['pettitt_year']+0.5,color=GY,ls=':',lw=1.2); ax.text(DR['pettitt_year']+0.6,r1.max(),f"Pettitt {DR['pettitt_year']}",fontsize=10,color=GY,va='top')
ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(3)); ax.set_ylabel('Cociente anual'); ax.set_xlabel('Año'); ax.legend(frameon=False,loc='lower left',fontsize=10); ax.text(-0.02,1.04,'a',transform=ax.transAxes,fontweight='bold',va='bottom')
ax=axs[1]
for k,(v,c,l) in enumerate([('T',GY,'T'),('Rs',OR,'Rs'),('u',PU,'u')]):
    z=np.array(DR[v]); z=(z-z.mean())/z.std(); ax.plot(yrs,z,'o-',color=c,lw=1.6,ms=4,label=l)
ax.axhline(0,color='#C9D1D6',lw=0.8); ax.set_ylabel('Anomalía normalizada (z)'); ax.set_xlabel('Año'); ax.legend(frameon=False,ncol=3,fontsize=10,loc='upper center',bbox_to_anchor=(0.5,1.14)); ax.text(-0.02,1.04,'b',transform=ax.transAxes,fontweight='bold',va='bottom')
fig.tight_layout(); save(fig,'F7_deriva')
# ---- F8 importancia relativa
C=S['COEF']; fig,axs=plt.subplots(1,2,figsize=(6.3,3.0),sharex=True)
nm={'M2':['W·Rs','HR','Ra·Tm'],'M3':['W·Rs','HR','Ra·Tm','√u·DPV']}; cc=[BL,GR,OR,VM]
for ax,s in zip(axs,'YP'):
    for r_,m in enumerate(['M2','M3']):
        v=np.array(C[f'{s}|{m}']['lmg']); v=v/v.sum()*100; left=0
        for q,(a,b) in enumerate(zip(nm[m],v)):
            ax.barh(r_,b,left=left,color=cc[q if not(m=='M3' and q==3) else 3],edgecolor='white',lw=1.5,height=0.55)
            if b>9: ax.text(left+b/2,r_,f'{b:.0f}',ha='center',va='center',color='white',fontsize=10)
            left+=b
    ax.set_yticks([0,1]); ax.set_yticklabels(['M2','M3']); ax.set_xlabel('Contribución a R² (%)'); ax.set_title(SN[s],fontsize=10); ax.invert_yaxis()
fig.legend(handles=[plt.Rectangle((0,0),1,1,color=c) for c in cc],labels=['W·Rs','HR','Ra·Tm','√u·DPV'],loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(0.5,-0.08))
fig.tight_layout(); save(fig,'F8_importancia')
print('ok')
