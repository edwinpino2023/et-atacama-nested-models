# Autor: Edwin M. Pino Vargas · Universidad Nacional Jorge Basadre Grohmann, Tacna, Perú
# ORCID: https://orcid.org/0000-0001-7432-4364 · epinov@unjbg.edu.pe
# Proyecto: Modelos anidados de evapotranspiración de referencia derivados de datos en el desierto de Atacama
# Licencia: MIT
from config import *
import numpy as np, pandas as pd, json, itertools, warnings
from fao56 import es, delta
from models import prepvars, met
warnings.filterwarnings('ignore')
lam=2.45
D={s:prepvars(pd.read_pickle(PROCDIR/f'daily_{s}.pkl')).dropna(subset=['vpdT']) for s in 'YP'}
def terms(d,tier):
    Tm=d['T']; dT=d.dT; Ra=d.Ra; W=d.W; Rn=d.Rn; vpd=d.vpd; u=d.u2
    t={}
    t['Ra']=Ra; t['Ra·Tm']=Ra*Tm; t['Ra·√ΔT']=Ra*np.sqrt(dT); t['HS']=0.408*Ra*(Tm+17.8)*np.sqrt(dT); t['Ra·ΔT']=Ra*dT
    t['Tm']=Tm; t['ΔT']=dT; t['Tmax']=d.Tmax; t['Tmin']=d.Tmin; t['cos(doy)']=d.cosd; t['sen(doy)']=d.sind
    t['Ra·cos']=Ra*d.cosd; t['Tm·ΔT']=Tm*dT; t['Ra·vpdT']=Ra*d.vpdT; t['vpdT']=d.vpdT
    if tier>=2:
        kt=d.Rs/Ra
        t.update({'Rs':d.Rs,'Rn':Rn,'W·Rn':W*Rn,'W·Rs':W*d.Rs,'Rn·Tm':Rn*Tm,'W·Rn·vpd':W*Rn*vpd,'vpd':vpd,'Rs·vpd':d.Rs*vpd,'HR':d.RH,'Rs·Tm':d.Rs*Tm,
                  'kt=Rs/Ra':kt,'Rn·vpd':Rn*vpd,'W·Rn·Tm':W*Rn*Tm,'Rs·HR':d.Rs*d.RH/100})
    if tier>=3:
        a=d.gam/(d.Dl+d.gam)
        t.update({'u':u,'u·vpd':u*vpd,'PMaero':a*900/(Tm+273)*u*vpd,'√u·vpd':np.sqrt(u)*vpd,'u·Rn':u*Rn,'a·u·vpd':a*u*vpd,'Rn/(1+0.34u)':Rn/(1+0.34*u),'W·Rn/(1+0.34u)':W*Rn/(1+0.34*u)})
    X=pd.DataFrame(t); 
    if tier==1: X=X[[c for c in X.columns]]
    return X
def cv_select(X,y,yrs,kmax=5,keep=None):
    cols=list(X.columns); Xv=X.values; n=len(y); uy=np.unique(yrs); best={}
    folds=[(yrs!=u,yrs==u) for u in uy]
    def cvrmse(idx):
        A=np.column_stack([np.ones(n),Xv[:,idx]]); se=0
        for tr,te in folds:
            b=np.linalg.lstsq(A[tr],y[tr],rcond=None)[0]; se+=np.sum((A[te]@b-y[te])**2)
        return np.sqrt(se/n)
    # preseleccion: forward greedy para limitar combinatoria a 14 candidatos
    for k in range(1,kmax+1):
        res=[]
        # busqueda exhaustiva sobre los 14 terminos con mejor R2 univariado + los ya elegidos
        for comb in itertools.combinations(range(len(cols)),k):
            res.append((cvrmse(list(comb)),comb))
            if len(res)>20000: break
        r=min(res); best[k]=(r[0],[cols[i] for i in r[1]])
    return best

def greedy(X,y,yrs,kmax=6):
    cols=list(X.columns); Xv=X.values; n=len(y); uy=np.unique(yrs); folds=[(yrs!=u,yrs==u) for u in uy]
    def cv(idx):
        A=np.column_stack([np.ones(n),Xv[:,idx]]); se=0
        for tr,te in folds:
            b=np.linalg.lstsq(A[tr],y[tr],rcond=None)[0]; se+=np.sum((A[te]@b-y[te])**2)
        return np.sqrt(se/n)
    sel=[]; path=[]
    for k in range(1,kmax+1):
        cand=[(cv(sel+[j]),j) for j in range(len(cols)) if j not in sel]
        r,j=min(cand); sel=sel+[j]
        # swap refinement
        improved=True
        while improved:
            improved=False
            for pos in range(len(sel)):
                for j2 in range(len(cols)):
                    if j2 in sel: continue
                    trial=sel.copy(); trial[pos]=j2; r2=cv(trial)
                    if r2<r-1e-6: sel,r=trial,r2; improved=True
        path.append((k,r,[cols[i] for i in sel]))
    return path
def pick(path,tol=0.03):
    best=min(p[1] for p in path)
    for k,r,c in path:
        if r<=best*(1+tol): return k,r,c
if __name__=='__main__':
    out={}
    for st in 'YP':
        d=D[st]; yrs=d.index.year.values
        for tier in (1,2,3):
            X=terms(d,tier); y=d.ETd.values
            path=greedy(X,y,yrs,kmax=6); k,r,c=pick(path)
            print(st,'T',tier,'k elegido',k,'CVRMSE',round(r,3),c,flush=True)
            for kk,rr,cc in path: print('    ',kk,round(rr,3),cc)
            out[f'{st}|{tier}']={'path':[(kk,float(rr),cc) for kk,rr,cc in path],'pick':(k,float(r),c)}
    json.dump(out,open(OUTDIR/'derive_res.json','w'),ensure_ascii=False)
