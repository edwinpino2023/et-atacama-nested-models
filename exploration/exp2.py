# Autor: Edwin M. Pino Vargas · Universidad Nacional Jorge Basadre Grohmann, Tacna, Perú
# ORCID: https://orcid.org/0000-0001-7432-4364 · epinov@unjbg.edu.pe
# Proyecto: Modelos anidados de evapotranspiración de referencia derivados de datos en el desierto de Atacama
# Licencia: MIT
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'src'))
from config import *
import numpy as np, pandas as pd, json
from models import *
from sklearn.ensemble import GradientBoostingRegressor
def m1c(th,d):  # HS estacional x factor de aridez (DPV medio)
    return th[0]*(d['T']+17.8)*d['Ra']*0.408*d['dT']**th[1]*(1+th[2]*d['cosd']+th[3]*d['sind'])*(d['vpd'].clip(lower=0.05))**th[4]
def m1d(th,d):  # solo T y RH sin dT: Ra*(T+17.8)*vpd^k
    return th[0]*(d['T']+17.8)*d['Ra']*0.408*(d['vpd'].clip(lower=0.05))**th[1]*(1+th[2]*d['cosd']+th[3]*d['sind'])
MODELS['M1c']=(m1c,[0.002,0.4,0.0,0.0,0.3],True)
MODELS['M1d']=(m1d,[0.002,0.5,0.0,0.0],True)
res={}
D={s:prepvars(pd.read_pickle(PROCDIR/f'daily_{s}.pkl')).dropna(subset=['vpdT']) for s in 'YP'}
for st,d in D.items():
    for y in ['ETpm','ETd']:
        for n in ['M1c','M1d']:
            p,th=loyo(n,d,y); m=met(d[y],p); print(st,y,n,{k:round(v,3) for k,v in m.items()},np.round(th,4),flush=True); res[f'{st}|{y}|{n}']=dict(m,th=[float(x) for x in th])
# ---- transferencia entre estaciones (calibrar en una, aplicar en la otra)
print('--- transferencia')
for y in ['ETpm','ETd']:
    for n in ['HS cal','M1','M1c','PT cal','M2','M2b','M3','M3b']:
        f,th0,cal=MODELS[n]
        for a,b in [('Y','P'),('P','Y')]:
            th=fit(f,th0,D[a],D[a][y].values); p=np.asarray(f(th,D[b])); m=met(D[b][y],p)
            print('cal',a,'->',b,y,n,{k:round(v,3) for k,v in m.items() if k in('RMSE','PBIAS','NSE')},flush=True)
            res[f'T|{a}>{b}|{y}|{n}']=m
# ---- hibrido M3 + residuo GBM (LOYO), objetivo ETd
print('--- hibrido')
for st,d in D.items():
    y='ETd'; yrs=d.index.year.values; pred=np.zeros(len(d)); pbase=np.zeros(len(d))
    d=d.copy(); d['kt']=d.Rs/d.Ra
    feats=['cosd','sind','dT','RH','u2','kt','T','vpd']
    f,th0,_=MODELS['M3']
    for yr in np.unique(yrs):
        tr=yrs!=yr; th=fit(f,th0,d[tr],d[y].values[tr]); b_tr=np.asarray(f(th,d[tr])); b_te=np.asarray(f(th,d[~tr]))
        g=GradientBoostingRegressor(n_estimators=150,max_depth=3,learning_rate=0.05,subsample=0.8,random_state=1).fit(d.loc[tr,feats],d[y].values[tr]-b_tr)
        pbase[~tr]=b_te; pred[~tr]=b_te+g.predict(d.loc[~tr,feats])
    print(st,'M3',{k:round(v,3) for k,v in met(d[y],pbase).items()},'M3+GBM',{k:round(v,3) for k,v in met(d[y],pred).items()})
    res[f'H|{st}|M3']=met(d[y],pbase); res[f'H|{st}|M3GBM']=met(d[y],pred)
    # GBM puro todas las variables
    pg=np.zeros(len(d)); ff=feats+['Ra','Tmax','Tmin','Rs']
    for yr in np.unique(yrs):
        tr=yrs!=yr; g=GradientBoostingRegressor(n_estimators=300,max_depth=4,learning_rate=0.05,subsample=0.8,random_state=1).fit(d.loc[tr,ff],d[y].values[tr]); pg[~tr]=g.predict(d.loc[~tr,ff])
    print(st,'GBM puro',{k:round(v,3) for k,v in met(d[y],pg).items()}); res[f'H|{st}|GBM']=met(d[y],pg)
json.dump(res,open(OUTDIR/'res2.json','w'))
