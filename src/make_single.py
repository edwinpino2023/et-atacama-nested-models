# Figuras de un solo panel (normas de Tecnología y ciencias del agua).
# Autor: Edwin Pino-Vargas · Licencia: MIT
# Usa Verdana si está instalada; si no, DejaVu Sans.
import json, pickle, math, warnings, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.ticker
from matplotlib import font_manager as fm
from scipy import stats as st
from config import *
warnings.filterwarnings('ignore')
import make_map as mm
from derive import D
FONT='Verdana' if any(f.name=='Verdana' for f in fm.fontManager.ttflist) else 'DejaVu Sans'
plt.rcParams.update({'font.family':FONT,'font.size':10,'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,'mathtext.fontset':'custom','mathtext.rm':FONT,'mathtext.it':FONT+':italic','mathtext.bf':FONT+':bold','mathtext.default':'regular','axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':800})
BL='#0072B2';VM='#D55E00';GR='#009E73';GY='#6B7780'
S=json.load(open(OUTDIR/'stats.json')); PRED=pickle.load(open(OUTDIR/'pred.pkl','rb')); OUT=S['OUT']
SN={'Y':'La Yarada (40 m)','P':'Pichones (550 m)'}
def save(fig,n):
    fig.savefig(FIGDIR/f'{n}.png',dpi=800,bbox_inches='tight',facecolor='white'); plt.close(fig)

# 1. mapa: solo el panel local
def mapa():
    src=open(mm.__file__,encoding='utf-8').read()
    body=src[src.index('def main():'):src.index('if __name__')]
    a=body.index('    fig = plt.figure(figsize=(7.4'); b=body.index('    # ------------------------------------------------------------ (c)')
    head="    fig, axC = plt.subplots(figsize=(6.3, 6.0))\n    boxC = (-70.78, -70.10, -18.50, -17.86)\n"
    body=body[:a]+head+body[b:]
    a=body.index('    axC.set_title("(c)'); b=body.index('    scalebar(axC'); body=body[:a]+body[b:]
    a=body.index('    axC.text(-70.30, -18.20'); b=body.index('    axC.text(-70.62'); body=body[:a]+body[b:]
    body=body.replace('dpi=600','dpi=800')
    body=body.replace('fig.text(0.045, 0.012,','fig.text(0.08, 0.005,').replace('F0_mapa_ubicacion','Articulo_Fig1')
    ns=dict(mm.__dict__); ns['plt']=plt; exec(body,ns)
    plt.rcParams['font.family']=FONT; ns['main']()

# 3. climatología de ET0
def clima():
    fig,ax=plt.subplots(figsize=(6.3,3.6))
    for s,c in [('Y',BL),('P',VM)]:
        d=D[s]; g=d.groupby(d.index.month)['ETd']; m=g.mean(); sd=g.std()
        ax.plot(range(1,13),m.values,color=c,lw=2,marker='o',ms=4,label=SN[s]); ax.fill_between(range(1,13),(m-sd).values,(m+sd).values,color=c,alpha=0.15,lw=0)
    ax.set_xticks(range(1,13)); ax.set_xticklabels(['Ene','Feb','Mar','Abr','May','Jun','Jul','Ago','Set','Oct','Nov','Dic'])
    ax.set_ylabel('ET$_0$ de consola (mm d$^{-1}$)'); ax.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(0.5,1.12)); save(fig,'Articulo_Fig3')

# 4. RMSE de los modelos frente a la consola
def rmse():
    def lab(k):
        if k in('M1','M2','M3'): return k
        t=k.replace('orig ','').replace('recal ','').replace('FAO-56 Penman-Monteith','FAO-56 PM').replace('Hargreaves-Samani','Hargreaves–Samani').replace('Priestley-Taylor','Priestley–Taylor').replace('Blaney-Criddle','Blaney–Criddle').replace('Irmak (Rs,T)','Irmak').replace('Jensen-Haise','Jensen–Haise')
        t={'PT':'Priestley–Taylor','HS':'Hargreaves–Samani'}.get(t,t)
        return ('R: ' if k.startswith('recal') else 'O: ')+t
    keys=[k for k in OUT['Y|ETd'] if not k.startswith('_') and k not in('M3-H','recal HS')]
    keys=sorted(keys,key=lambda k:-OUT['Y|ETd'][k]['RMSE'])
    fig,ax=plt.subplots(figsize=(6.3,5.0))
    for s,c,dy,mk in [('Y',BL,0.17,'o'),('P',VM,-0.17,'s')]:
        for n,k in enumerate(keys):
            r=OUT[f'{s}|ETd'].get(k)
            if not r: continue
            x=r['RMSE']; lo,hi=r['CI']['RMSE']; ax.plot([min(lo,1),min(hi,1)],[n+dy]*2,color=c,lw=1.4)
            ax.plot(min(x,1),n+dy,mk,color=c,ms=4.5,label=SN[s] if n==len(keys)-1 else None)
            if x>1: ax.text(0.98,n+dy*1.7,f'{x:.2f} →',ha='right',va='center',fontsize=8)
    ax.set_yticks(range(len(keys))); ax.set_yticklabels([lab(k) for k in keys]); ax.set_xlim(0,1); ax.set_xlabel('RMSE (mm d$^{-1}$)')
    ax.grid(axis='x',color='#E3E8EC',lw=0.6); ax.set_axisbelow(True); ax.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(0.45,1.09)); save(fig,'Articulo_Fig4')

# 5. M2 frente a la consola
def disp():
    fig,ax=plt.subplots(figsize=(6.3,4.6))
    for s,c in [('Y',BL),('P',VM)]:
        y=D[s]['ETd'].values; p=PRED[(s,'ETd')]['M2']; e=p-y
        ax.scatter(y,p,s=5,color=c,alpha=0.25,lw=0,label=f'{SN[s]}: RMSE = {np.sqrt(np.mean(e**2)):.3f} mm d$^{{-1}}$')
        print('RMSE M2',s,round(float(np.sqrt(np.mean(e**2))),3))
    ax.plot([0.4,7.2],[0.4,7.2],color='#333',lw=1); ax.set_xlim(0.4,7.2); ax.set_ylim(0.4,7.2)
    ax.set_xlabel('ET$_0$ de consola (mm d$^{-1}$)'); ax.set_ylabel('ET$_0$ estimada con M2 (mm d$^{-1}$)')
    ax.legend(frameon=False,loc='upper left',markerscale=3); save(fig,'Articulo_Fig5')

# 6. Bland-Altman de M2
def ba():
    fig,ax=plt.subplots(figsize=(6.3,3.9))
    for s,c,ls in [('Y',BL,'--'),('P',VM,':')]:
        y=D[s]['ETd'].values; p=PRED[(s,'ETd')]['M2']; dg=OUT[f'{s}|ETd']['_diag']['M2']
        ax.scatter((y+p)/2,p-y,s=5,color=c,alpha=0.25,lw=0,label=f'{SN[s]}: ±{1.96*np.std(p-y):.2f}')
        for v in (dg['BA_lo'],dg['BA_hi']): ax.axhline(v,color=c,lw=1.4,ls=ls)
        print('BA',s,round(float(1.96*np.std(p-y)),2))
    ax.axhline(0,color='#333',lw=0.8); ax.set_ylim(-0.8,0.8); ax.set_xlabel('Media (mm d$^{-1}$)'); ax.set_ylabel('M2 − consola (mm d$^{-1}$)')
    ax.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(0.5,1.12),markerscale=3); save(fig,'Articulo_Fig6')

# 7. deriva: cociente anual
def deriva():
    DR=S['DR']; yrs=np.array(DR['years']); r1=np.array(DR['ratio']); r2=np.array(DR['ratio_pm'])
    fig,ax=plt.subplots(figsize=(6.3,3.6))
    ax.plot(yrs,r1,'o-',color=BL,lw=1.8,ms=5,label='ET$_0$ de consola / M1'); ax.plot(yrs,r2,'s-',color=GR,lw=1.8,ms=5,label='FAO-56 PM / M1')
    sl,ic,_,_=st.theilslopes(r1,yrs); ax.plot(yrs,ic+sl*yrs,'--',color=BL,lw=1,label='Tendencia de Sen')
    ax.axvline(DR['pettitt_year']+0.5,color=GY,ls=':',lw=1.2); ax.text(DR['pettitt_year']+0.65,r1.max(),f"Pettitt {DR['pettitt_year']}",fontsize=9,color=GY,va='top')
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2)); ax.set_ylabel('Cociente anual'); ax.set_xlabel('Año'); ax.legend(frameon=False,loc='lower left'); save(fig,'Articulo_Fig7')

# 2. flujo (mismo diagrama del artículo)
def flujo():
    src=open(ROOT/'src'/'make_figures.py',encoding='utf-8').read()
    code=__import__('re').sub(r'(fontsize=|,size=|size=)(\d+(\.\d+)?)',lambda m:m.group(1)+str(round(float(m.group(2))*0.85,1)),src[src.index('# ---- F1 workflow'):src.index('# ---- F2')]).replace("'F1_flujo'","'Articulo_Fig2'").replace('figsize=(6.3,6.6)','figsize=(6.3,6.6)')
    from matplotlib.patches import FancyBboxPatch
    exec(code,dict(plt=plt,FancyBboxPatch=FancyBboxPatch,GY=GY,INK='#1F2A33',BL=BL,GR=GR,VM=VM,save=save))

mapa(); plt.rcParams['font.size']=9; flujo(); plt.rcParams['font.size']=10; clima(); rmse(); disp(); ba(); deriva(); print('fuente',FONT)
