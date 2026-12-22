# Autor: Edwin M. Pino Vargas · Universidad Nacional Jorge Basadre Grohmann, Tacna, Perú
# ORCID: https://orcid.org/0000-0001-7432-4364 · epinov@unjbg.edu.pe
# Proyecto: Modelos anidados de evapotranspiración de referencia derivados de datos en el desierto de Atacama
# Licencia: MIT
from config import *
import numpy as np, pandas as pd, json, warnings
from scipy.optimize import least_squares
from fao56 import es, delta
warnings.filterwarnings('ignore')
def met(o,p):
    o=np.asarray(o);p=np.asarray(p);e=p-o
    return dict(RMSE=float(np.sqrt(np.mean(e**2))),MAE=float(np.mean(abs(e))),PBIAS=float(100*e.sum()/o.sum()),
      NSE=float(1-np.sum(e**2)/np.sum((o-o.mean())**2)),r2=float(np.corrcoef(o,p)[0,1]**2))
def prepvars(d):
    d=d.copy(); d['dT']=(d.Tmax-d.Tmin).clip(lower=0.5)
    d['vpdT']=es(d['T'])-es(d['Tmin']); d['cosd']=np.cos(2*np.pi*(d.doy-15)/365); d['sind']=np.sin(2*np.pi*(d.doy-15)/365)
    d['Rnl']=d['Rn']; return d
# ---- model functions: f(theta, d) -> ET
lam=2.45
def hs(th,d): return th[0]*(d['T']+17.8)*d['Ra']*d['dT']**th[1]*0.408
def m1(th,d):  # HS estacional + proxy de DPV por Tmin
    return th[0]*(d['T']+17.8)*d['Ra']*0.408*d['dT']**th[1]*(1+th[2]*d['cosd']+th[3]*d['sind'])
def m1b(th,d):  # + proxy de aridez de Tmin
    return th[0]*(d['T']+17.8)*d['Ra']*0.408*d['dT']**th[1]*(1+th[2]*d['cosd']+th[3]*d['sind'])*(d['vpdT'].clip(lower=0.05))**th[4]
def pt(th,d): return th[0]*d['W']*d['Rn']/lam
def m2(th,d): return d['W']*d['Rn']/lam*(th[0]+th[1]*d['vpd'])
def m2b(th,d): return d['W']*d['Rn']/lam*(th[0]+th[1]*d['vpd']+th[2]*d['T']) 
def turc(th,d): return th[0]*(d['T']/(d['T']+15))*(23.8856*d['Rs']+50)*np.where(d['RH']<50,1+(50-d['RH'])/70,1)*0.0 + th[0]*(d['T']/(d['T']+15))*(23.8856*d['Rs']+50)
def m3(th,d):  # PM regional: Cn, Cd, u0
    u=np.maximum(d['u2'],th[2])
    return (0.408*d['Dl']*d['Rn']+d['gam']*th[0]/(d['T']+273)*u*d['vpd'])/(d['Dl']+d['gam']*(1+th[1]*u))
def m3b(th,d):  # + escala de Rn
    u=np.maximum(d['u2'],th[2])
    return (th[3]*0.408*d['Dl']*d['Rn']+d['gam']*th[0]/(d['T']+273)*u*d['vpd'])/(d['Dl']+d['gam']*(1+th[1]*u))
MODELS={'HS orig':(hs,[0.0023/0.408*0.408,0.5],False),
 'HS cal':(hs,[0.0023,0.5],True),'M1':(m1,[0.0023,0.5,0.0,0.0],True),'M1b':(m1b,[0.0023,0.5,0.0,0.0,0.0],True),
 'PT orig':(pt,[1.26],False),'PT cal':(pt,[1.1],True),'M2':(m2,[1.0,0.1],True),'M2b':(m2b,[1.0,0.1,0.0],True),
 'PM orig':(m3,[900,0.34,0.0],False),'M3':(m3,[900,0.34,0.1],True),'M3b':(m3b,[900,0.34,0.1,1.0],True)}
def fit(f,th0,d,y):
    r=least_squares(lambda t:f(t,d)-y,th0,method='lm',max_nfev=400); return r.x
def loyo(name,d,ycol):
    f,th0,cal=MODELS[name]; y=d[ycol].values
    if not cal: return f(th0,d).values if hasattr(f(th0,d),'values') else f(th0,d), th0
    pred=np.zeros(len(d)); yrs=d.index.year.values
    for yr in np.unique(yrs):
        tr=yrs!=yr; th=fit(f,th0,d[tr],y[tr]); pred[~tr]=np.asarray(f(th,d[~tr]))
    return pred, fit(f,th0,d,y)
if __name__=='__main__':
    out={}
    for st in ['Y','P']:
        d=prepvars(pd.read_pickle(f'daily_{st}.pkl')); d=d.dropna(subset=['vpdT'])
        for ycol in ['ETpm','ETd']:
            for name in MODELS:
                if name.startswith('HS orig') or name=='PT orig' or name=='PM orig':
                    pass
                try:
                    p,th=loyo(name,d,ycol); m=met(d[ycol],p); m['th']=[round(float(x),5) for x in th]
                except Exception as e: m={'err':str(e)}
                out[f'{st}|{ycol}|{name}']=m
                print(st,ycol,name,{k:(round(v,3) if isinstance(v,float) else v) for k,v in m.items()},flush=True)
    json.dump(out,open(OUTDIR/'res1.json','w'))
