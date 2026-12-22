# Autor: Edwin M. Pino Vargas · Universidad Nacional Jorge Basadre Grohmann, Tacna, Perú
# ORCID: https://orcid.org/0000-0001-7432-4364 · epinov@unjbg.edu.pe
# Proyecto: Modelos anidados de evapotranspiración de referencia derivados de datos en el desierto de Atacama
# Licencia: MIT
from config import *
import json, pickle, numpy as np, platform, sklearn, scipy, pandas, matplotlib
from derive import D
S=json.load(open(OUTDIR/'stats.json')); P=json.load(open(OUTDIR/'pooled.json')); ROB=json.load(open(OUTDIR/'rob.json')); F=json.load(open(OUTDIR/'final.json'))
PRED=pickle.load(open(OUTDIR/'pred.pkl','rb')); PP,st_,grp=pickle.load(open(OUTDIR/'pooled_pred.pkl','rb'))
O=S['OUT']; T={}
T['ver']=dict(py=platform.python_version(),np=np.__version__,sp=scipy.__version__,sk=sklearn.__version__,pd=pandas.__version__,mpl=matplotlib.__version__)
f2=lambda x:f'{x:.2f}'; f3=lambda x:f'{x:.3f}'
# T1
rows=[]
def mm(s):
    d=D[s]; return d
Y,Pi=D['Y'],D['P']
rows=[['Latitud / Latitude (°S)','18.2','18.0'],['Altitud / Altitude (m)','40','550'],
 ['Periodo / Period',f"{Y.index.min():%Y-%m-%d} – {Y.index.max():%Y-%m-%d}",f"{Pi.index.min():%Y-%m-%d} – {Pi.index.max():%Y-%m-%d}"],
 ['Días válidos / Valid days','4,957','1,624'],['Años efectivos / Effective years','13.6','4.4']]
for lab,v,fm in [('T media / mean T (°C)','T','{:.1f}'),('HR media / mean RH (%)','RH','{:.1f}'),('Rs (MJ m⁻² d⁻¹)','Rs','{:.1f}'),('u₂ (m s⁻¹)','u2','{:.2f}')]:
    rows.append([lab,fm.format(Y[v].mean()),fm.format(Pi[v].mean())])
rows.append(['Presión / Pressure (kPa)',f"{Y.P.mean()/10:.1f}",f"{Pi.P.mean()/10:.1f}"])
rows.append(['ET0 consola / console (mm d⁻¹; mm año⁻¹)',f"{Y.ETd.mean():.2f}; {Y.ETd.mean()*365:,.0f}",f"{Pi.ETd.mean():.2f}; {Pi.ETd.mean()*365:,.0f}"])
rows.append(['ET0 FAO-56 PM (mm d⁻¹; mm año⁻¹)',f"{Y.ETpm.mean():.2f}; {Y.ETpm.mean()*365:,.0f}",f"{Pi.ETpm.mean():.2f}; {Pi.ETpm.mean()*365:,.0f}"])
rows.append(['Lluvia / Rainfall (mm año⁻¹)',f"{Y.Rain.sum()/13.6:.1f}",f"{Pi.Rain.sum()/4.4:.1f}"])
rows.append(['Lluvia/ET0 / Rainfall/ET0',f"{Y.Rain.sum()/13.6/(Y.ETd.mean()*365):.3f}",f"{Pi.Rain.sum()/4.4/(Pi.ETd.mean()*365):.3f}"]); T['t1']=rows
# T2
T['t2']=[['M1','15','Hargreaves–Samani (HS)','1','0.53','0.52'],['M2','29','W·Rs; HR; Ra·Tm','3','0.16','0.08'],['M3','37','W·Rs; HR; Ra·Tm; √u₂·DPV','4','0.14','0.08']]
# T3 coefs
C=S['COEF']; PC={tg:P[tg]['_chow'] for tg in P}
def fm(b,lo,hi):
    f=lambda x:(f'{x:.2e}'.replace('e-0','e−').replace('e-','e−').replace('e+0','e').replace('e+','e') if abs(x)<0.01 else f'{x:.3f}')
    return f'{f(b)} ({f(lo)}; {f(hi)})'
names={'M1':['a₀','a₁'],'M2':['c₀','c₁','c₂','c₃'],'M3':['c₀','c₁','c₂','c₃','c₄']}
t3=[]
for m in ['M1','M2','M3']:
    for i,n in enumerate(names[m]):
        cy=C[f'Y|{m}']; cp=C[f'P|{m}']; pc=PC['ETd'][m]
        t3.append([f'{m} · {n}',fm(cy['b'][i],cy['lo'][i],cy['hi'][i]),fm(cp['b'][i],cp['lo'][i],cp['hi'][i]),fm(pc['b'][i],pc['lo'][i],pc['hi'][i])])
T['t3']=t3
T['chow']={m:dict(F=PC['ETd'][m]['F'],p=PC['ETd'][m]['p'],dummy=PC['ETd'][m]['dummyP'],ci=PC['ETd'][m]['dummy_ci']) for m in PC['ETd']}
T['chow_pm']={m:dict(F=PC['ETpm'][m]['F'],p=PC['ETpm'][m]['p'],dummy=PC['ETpm'][m]['dummyP'],ci=PC['ETpm'][m]['dummy_ci']) for m in PC['ETpm']}
T['vif']={f'{s}|{m}':C[f'{s}|{m}']['vif'] for s in 'YP' for m in ['M2','M3']}
T['lmg']={f'{s}|{m}':C[f'{s}|{m}']['lmg'] for s in 'YP' for m in ['M2','M3']}
# T4/T5 performance
def pooled_orig(tg,k):
    y=np.concatenate([D['Y'][tg].values,D['P'][tg].values]); p=np.concatenate([PRED[('Y',tg)][k],PRED[('P',tg)][k]])
    e=p-y; r=np.corrcoef(y,p)[0,1]; a=p.std()/y.std(); b=p.mean()/y.mean(); return np.sqrt(np.mean(e**2)),1-np.sqrt((r-1)**2+(a-1)**2+(b-1)**2)
nm={'M1':'M1 (T)','M2':'M2 (T, Rs, HR)','M3':'M3 (T, Rs, HR, u)','M3-H':'M3-H (hybrid)'}
def lab(k):
    base=k.replace('orig ','').replace('recal ','').replace('FAO-56 Penman-Monteith','FAO-56 PM').replace('Hargreaves-Samani','Hargreaves–Samani').replace('Priestley-Taylor','Priestley–Taylor').replace('PT','Priestley–Taylor').replace('Irmak (Rs,T)','Irmak').replace('Jensen-Haise','Jensen–Haise').replace('Blaney-Criddle','Blaney–Criddle')
    return nm.get(k, ('O: ' if k.startswith('orig') else 'R: ')+base)
def perf(tg,keys):
    out=[]
    for k in keys:
        row=[lab(k)]
        for s in 'YP':
            r=O[f'{s}|{tg}'][k]; row+= [f"{r['RMSE']:.3f} ({r['CI']['RMSE'][0]:.3f}–{r['CI']['RMSE'][1]:.3f})",f"{r['KGE']:.3f}"]
        if k in P[tg]: row+=[f"{P[tg][k]['all']['RMSE']:.3f}",f"{P[tg][k]['all']['KGE']:.3f}"]
        else:
            a,b=pooled_orig(tg,k); row+=[f'{a:.3f}',f'{b:.3f}']
        out.append([row[0],row[1],row[3],row[5],row[2],row[4],row[6]])
    return out
T['t4']=perf('ETd',['M1','M2','M3','M3-H','orig FAO-56 Penman-Monteith','orig Hargreaves-Samani','orig Priestley-Taylor','orig Turc','orig Irmak (Rs,T)','recal PT','recal Turc','recal Irmak','recal Makkink'])
T['t5']=perf('ETpm',['M1','M2','M3','M3-H','orig Hargreaves-Samani','orig Priestley-Taylor','orig Turc','orig Irmak (Rs,T)','recal PT','recal Turc','recal Irmak','recal Makkink'])
# T6 pairwise
t6=[]
for lab_,key in [('M2 − M1','_M2_vs_M1'),('M3 − M2','_M3_vs_M2'),('M3-H − M3','_M3-H_vs_M3'),('M2 − best R','_M2_vs_best')]:
    for s in 'YP':
        for tg,tn in [('ETd','Console'),('ETpm','FAO-56 PM')]:
            r=O[f'{s}|{tg}'][key]; nmx=lab_+(" ("+r['best'].replace('recal ','')+")" if key=='_M2_vs_best' else '')
            p=r['DM_p']; t6.append([nmx,'Yarada' if s=='Y' else 'Pichones',tn,f"{r['dRMSE']:+.3f}",f"{r['CI'][0]:+.3f}; {r['CI'][1]:+.3f}",('<0.001' if p<0.001 else f'{p:.3f}')])
for tg,tn in [('ETd','Console'),('ETpm','FAO-56 PM')]:
    r=P[tg]['_M2_vs_best']; p=r['DM_p']; t6.append(["M2 − best R ("+r['best'].replace('recal ','')+")",'Combined',tn,f"{r['dRMSE']:+.3f}",f"{r['CI'][0]:+.3f}; {r['CI'][1]:+.3f}",('<0.001' if p<0.001 else f'{p:.3f}')])
T['t6']=t6
# T7 robustness
t7=[]
for tg,tn in [('ETd','Console'),('ETpm','FAO-56 PM')]:
    for m in ['M1','M2','M3','M3-H']:
        r=ROB[f'{tg}|{m}']; t7.append([tn,m]+[f'{r[c]:.3f}' for c in ['LOYO Y','LOYO P','Y→P','P→Y','Forward']]+[f"{P[tg][m]['all']['RMSE']:.3f}"])
T['t7']=t7
# T8 diagnostics
t8=[]
for s in 'YP':
    for m in ['M1','M2','M3']:
        d=O[f'{s}|ETd']['_diag'][m]; t8.append(['Yarada' if s=='Y' else 'Pichones',m,f"{d['lag1']:.2f}",f"{d['DW']:.2f}",('<0.001' if d['BP_p']<0.001 else f"{d['BP_p']:.2f}"),f"{d['skew']:.2f}",f"{d['kurt']:.1f}",f"{d['BA_lo']:.2f}; {d['BA_hi']:.2f}"])
T['t8']=t8
# T9 trends
D_=S['DR']
def tr(n,k,u):
    r=D_[k]; return [n,f"{r['tau']:.2f}",('<0.001' if r['p']<0.001 else f"{r['p']:.3f}"),f"{r['sen']:.3f} ({r['lo']:.3f}; {r['hi']:.3f})",u]
T['t9']=[tr('T (°C)','MK_T','°C año⁻¹'),tr('Rs (MJ m⁻² d⁻¹)','MK_Rs','MJ m⁻² d⁻¹ año⁻¹'),tr('u (km h⁻¹)','MK_u','km h⁻¹ año⁻¹'),tr('ET0 consola/M1','MK_ratio','año⁻¹'),tr('ET0 FAO-56 PM/M1','MK_ratio_pm','año⁻¹')]
T['drift']=dict(pet=D_['pettitt_year'],pp=D_['pettitt_p'],early=D_['early'],late=D_['late'],mw=D_['mw'],y0=D_['years'][0],y1=D_['years'][-1])
# T10 sensitivity
SS=F['S']; t10=[]
for pert in ['Rs-10%','Rs-20%','u-50%','HR+7.5']:
    t10.append([{'Rs-10%':'Rs −10 %','Rs-20%':'Rs −20 %','u-50%':'u −50 %','HR+7.5':'HR +7.5 puntos / points'}[pert]]+[f"{SS[f'{s}|{m}'][pert]:+.1f}" for m in ['M1','M2','M3'] for s in 'YP'])
T['t10']=t10
T['seas']={s:O[f'{s}|ETd']['_seasonal']['M2'] for s in 'YP'}
json.dump(T,open(OUTDIR/'tabs.json','w'),ensure_ascii=False,default=float); print(T['ver']); print(T['t6'][:2],T['chow'],T['t7'][:2])
