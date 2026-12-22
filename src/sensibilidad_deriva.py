# Sensibilidad de la calibración a la deriva de La Yarada y conteo de días excluidos (ejecutar desde src/)
import pandas as pd, numpy as np
from pathlib import Path
R=str(Path(__file__).resolve().parents[1]/'data')+'/'
def load(n):
    d=pd.read_csv(R+f'processed/daily_{n}.csv',parse_dates=[0],index_col=0)
    d['HS']=0.408*d.Ra*(d['T']+17.8)*np.sqrt((d.Tmax-d.Tmin).clip(lower=.5))
    d['a']=d.W*d.Rs; d['b']=d.RH; d['c']=d.Ra*d['T']; d['e']=np.sqrt(d.u2)*d.vpd
    return d
Y,P=load('yarada'),load('pichones')
M={'M1':['HS'],'M2':['a','b','c'],'M3':['a','b','c','e']}
A=lambda d,c:np.column_stack([np.ones(len(d)),d[c].values])
fit=lambda d,c,y:np.linalg.lstsq(A(d,c),d[y].values,rcond=None)[0]
rm=lambda o,p:np.sqrt(np.mean((o-p)**2))
def loyo(d,c,y):
    p=np.zeros(len(d))
    for u in np.unique(d.index.year):
        tr=d.index.year!=u; p[~tr]=A(d[~tr],c)@fit(d[tr],c,y)
    return rm(d[y],p)
sets={'todo':Y,'2005-2011':Y[Y.index.year<=2011],'2005-2014':Y[Y.index.year<=2014],'2012-2020':Y[Y.index.year>=2012]}
for y in ['ETd','ETpm']:
    for k,d in sets.items():
        for m,c in M.items():
            b=fit(d,c,y)
            print(y,k,m,len(d),'loyo %.3f Y>P %.3f P>Y(sub) %.3f'%(loyo(d,c,y),rm(P[y],A(P,c)@b),rm(d[y],A(d,c)@fit(P,c,y))),np.round(b,5))
print('dif consola-PM mm/año')
for k,d in list(sets.items())+[('P',P)]:
    print(k,len(d),((d.ETd-d.ETpm).mean()*365).round(1), d.u2.mean().round(2), d.RH.mean().round(1), d.Rs.mean().round(2), ((d.ETd-d.ETpm).mean()/d.ETd.mean()*100).round(1))
# combinado sin periodo con deriva
for y in ['ETd','ETpm']:
    for k in ['todo','2005-2011']:
        C=pd.concat([sets[k],P]); 
        for m,c in M.items(): print('comb',y,k,m,np.round(fit(C,c,y),5),'en P %.3f en Ytodo %.3f'%(rm(P[y],A(P,c)@fit(C,c,y)),rm(Y[y],A(Y,c)@fit(C,c,y))))
for f,sh in [('Y','estacion_yarada'),('P','estacion_pichones')]:
    cm={'Y':[0,1,2,19,29],'P':[0,1,2,19,33]}[f]
    x=pd.read_excel(R+'raw/datos_estacion.xlsx',sheet_name=sh,header=None,usecols=cm)
    x.columns=['D','Tm','T','Rs','E']; x=x[x.D.astype(str).str.match(r'^\d{1,2}/\d{1,2}/\d{2}')].copy()
    for c in ['T','Rs','E']: x[c]=pd.to_numeric(x[c],errors='coerce')
    x['d']=pd.to_datetime(x.D.astype(str),format='%d/%m/%y',errors='coerce'); g=x.groupby('d')
    a=pd.DataFrame({'n':g['T'].count(),'Rs':g.Rs.mean(),'E':g.E.sum()})
    span=(a.index.max()-a.index.min()).days+1
    ok=a[a.n>=44]; print(f,'span',span,'con datos',len(a),'<44',(a.n<44).sum(),'Rs/E nulas',((ok.Rs.fillna(0)<=0)|(ok.E<=0)).sum(),'Rs<=0',(ok.Rs.fillna(0)<=0).sum(),'E<=0',(ok.E<=0).sum(),'final',len(Y if f=='Y' else P))
