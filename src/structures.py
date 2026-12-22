# Autor: Edwin M. Pino Vargas · Universidad Nacional Jorge Basadre Grohmann, Tacna, Perú
# ORCID: https://orcid.org/0000-0001-7432-4364 · epinov@unjbg.edu.pe
# Proyecto: Modelos anidados de evapotranspiración de referencia derivados de datos en el desierto de Atacama
# Licencia: MIT
from config import *
import numpy as np, pandas as pd, json, warnings
from derive import D, terms, greedy
from models import met
from fao56 import es, delta
warnings.filterwarnings('ignore')
lam=2.45
STR={ 'M1':{'M1a  HS':['HS'],'M1b  HS+Tm·ΔT':['HS','Tm·ΔT'],'M1c  HS+Ra·vpdT':['HS','Ra·vpdT'],'M1d  5 términos (Pichones)':['Ra·vpdT','Ra','Ra·√ΔT','Ra·ΔT','Tm·ΔT']},
 'M2':{'M2a  W·Rs+HR':['W·Rs','HR'],'M2b  W·Rs+vpd':['W·Rs','vpd'],'M2c  W·Rs+HR+Ra·Tm':['W·Rs','HR','Ra·Tm'],'M2d  5 términos (Yarada)':['W·Rs','kt=Rs/Ra','vpd','W·Rn','W·Rn·vpd']},
 'M3':{'M3a  W·Rs+√u·vpd':['W·Rs','√u·vpd'],'M3b  Rs+√u·vpd':['Rs','√u·vpd'],'M3c  W·Rs+√u·vpd+W·Rn·vpd':['W·Rs','√u·vpd','W·Rn·vpd'],'M3d  W·Rs+HR+√u·vpd':['W·Rs','HR','√u·vpd']}}
TIER={'M1':1,'M2':2,'M3':3}
def A(X,cols): return np.column_stack([np.ones(len(X)),X[cols].values])
def loyo(X,y,yrs,cols):
    p=np.zeros(len(y)); 
    for u in np.unique(yrs):
        tr=yrs!=u; b=np.linalg.lstsq(A(X[tr],cols),y[tr],rcond=None)[0]; p[~tr]=A(X[~tr],cols)@b
    return p
XS={(s,t):terms(D[s],t) for s in 'YP' for t in (1,2,3)}
def main():
    res={}
    for tier,ss in STR.items():
        t=TIER[tier]
        for name,cols in ss.items():
            for y in ['ETd','ETpm']:
                row={}
                for s in 'YP':
                    yy=D[s][y].values; yrs=D[s].index.year.values
                    row[f'loyo_{s}']=met(yy,loyo(XS[(s,t)],yy,yrs,cols))
                # transferencia: ajustar en a, probar en b
                for a,b in [('Y','P'),('P','Y')]:
                    bco=np.linalg.lstsq(A(XS[(a,t)],cols),D[a][y].values,rcond=None)[0]
                    row[f'tr_{a}{b}']=met(D[b][y].values,A(XS[(b,t)],cols)@bco)
                # validacion temporal en Yarada: 2005-2014 -> 2015-2020
                d=D['Y']; tr=d.index.year<=2014; X=XS[('Y',t)]
                bco=np.linalg.lstsq(A(X[tr],cols),d[y].values[tr],rcond=None)[0]
                row['time_Y']=met(d[y].values[~tr],A(X[~tr],cols)@bco)
                res[f'{name}|{y}']=row
                print(name,y,'LOYO Y/P',round(row['loyo_Y']['RMSE'],3),round(row['loyo_P']['RMSE'],3),'| transf Y>P',round(row['tr_YP']['RMSE'],3),'P>Y',round(row['tr_PY']['RMSE'],3),'| temporal',round(row['time_Y']['RMSE'],3),flush=True)
    json.dump(res,open(OUTDIR/'eval_res.json','w'))

if __name__=='__main__': main()
