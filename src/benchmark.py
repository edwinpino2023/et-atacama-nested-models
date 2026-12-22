# Autor: Edwin M. Pino Vargas · Universidad Nacional Jorge Basadre Grohmann, Tacna, Perú
# ORCID: https://orcid.org/0000-0001-7432-4364 · epinov@unjbg.edu.pe
# Proyecto: Modelos anidados de evapotranspiración de referencia derivados de datos en el desierto de Atacama
# Licencia: MIT
"""Evaluación de M1/M2/M3/M3-H frente a modelos universales originales y recalibrados.

Protocolos: LOYO (un año fuera), transferencia entre estaciones (Y→P, P→Y), validación hacia adelante en
La Yarada (entrena ≤2014, prueba 2015–2020), coeficientes (por estación y agrupados) y sensibilidad a
deriva de sensores. Escribe outputs/final.json.
"""
from config import *
import numpy as np, pandas as pd, json, warnings
from derive import D, terms
from models import met
from structures import A, loyo, XS
from universal import univ
from fao56 import es
from sklearn.ensemble import GradientBoostingRegressor
warnings.filterwarnings('ignore')

# Estructuras finales (términos de la biblioteca de derive.terms). M3 = M2 + √u2·DPV (anidado).
F={'M1':['HS'],'M2':['W·Rs','HR','Ra·Tm'],'M3':['W·Rs','HR','Ra·Tm','√u·vpd']}
TI={'M1':1,'M2':2,'M3':3}
HF=['Tmax','Tmin','kt','cos(doy)','sen(doy)','Tm','u','HR','Rs','vpd','Ra']   # predictores del corrector

def hybrid(Xtr,ytr,Xte,core):
    """Núcleo lineal (mínimos cuadrados) + gradient boosting sobre los residuos."""
    b=np.linalg.lstsq(A(Xtr,core),ytr,rcond=None)[0]; r=ytr-A(Xtr,core)@b
    g=GradientBoostingRegressor(n_estimators=150,max_depth=3,learning_rate=0.05,subsample=0.8,random_state=1).fit(Xtr[HF],r)
    return A(Xte,core)@b+g.predict(Xte[HF])

def X3(s):
    X=terms(D[s],3).copy(); d=D[s]; X['kt']=d.Rs/d.Ra; X['Tmax']=d.Tmax; X['Tmin']=d.Tmin; X['Tm']=d['T']; X['Ra']=d.Ra
    X['Rs']=d.Rs; X['vpd']=d.vpd; X['HR']=d.RH; return X
XH={s:X3(s) for s in 'YP'}

def pert(d,s,kind):
    """Perturba un sensor y recalcula ea, DPV y Rn (altitud de cada estación para Rso)."""
    d=d.copy()
    if kind=='Rs-10%': d['Rs']*=0.9
    if kind=='Rs-20%': d['Rs']*=0.8
    if kind=='u-50%': d['u2']*=0.5; d['u']*=0.5
    if kind=='HR+7.5': d['RH']=(d.RH+7.5).clip(upper=100)
    z=STATIONS[s]['z']
    d['ea']=d.RH/100*es(d['T']); d['vpd']=es(d['T'])-d['ea']
    Rso=(0.75+2e-5*z)*d.Ra
    d['Rn']=0.77*d.Rs-4.903e-9*(((d.Tmax+273.16)**4+(d.Tmin+273.16)**4)/2)*(0.34-0.14*np.sqrt(d.ea.clip(lower=0.01)))*(1.35*np.minimum(d.Rs/Rso,1)-0.35)
    return d

def feats(d):
    Tm=d['T']
    return {'Hargreaves-Samani':0.408*d.Ra*(Tm+17.8)*np.sqrt(d.dT),'Makkink':d.W*d.Rs/2.45,'Priestley-Taylor':d.W*d.Rn/2.45,
            'Turc':(Tm/(Tm+15))*(23.8846*d.Rs+50)*np.where(d.RH<50,1+(50-d.RH)/70,1),'Abtew':d.Rs/2.45}

def main():
    R={}
    # 1) universales originales
    for s in 'YP':
        U=univ(D[s])
        for y in ['ETd','ETpm']:
            for c in U.columns:
                if c=='FAO-56 Penman-Monteith' and y=='ETpm': continue
                R[f'U0|{s}|{y}|{c}']=met(D[s][y],U[c])
    # 2) universales recalibrados (regresión lineal con intercepto sobre la característica de cada método; LOYO)
    for s in 'YP':
        d=D[s]; yrs=d.index.year.values; Fd=feats(d)
        for y in ['ETd','ETpm']:
            for c,f in Fd.items():
                X=pd.DataFrame({'f':f}); R[f'U1|{s}|{y}|{c}']=met(d[y],loyo(X,d[y].values,yrs,['f']))
            X=pd.DataFrame({'Rs':d.Rs,'T':d['T']}); R[f'U1|{s}|{y}|Irmak (Rs,T)']=met(d[y],loyo(X,d[y].values,yrs,['Rs','T']))
    # 3) modelos derivados: LOYO / transferencia / temporal
    for y in ['ETd','ETpm']:
        for m,cols in list(F.items())+[('M3h',F['M3'])]:
            t=3 if m=='M3h' else TI[m]; row={}
            XX=(lambda s:XH[s]) if m=='M3h' else (lambda s:XS[(s,t)])
            for s in 'YP':
                yy=D[s][y].values; yrs=D[s].index.year.values
                if m=='M3h':
                    p=np.zeros(len(yy))
                    for u_ in np.unique(yrs):
                        tr=yrs!=u_; p[~tr]=hybrid(XX(s)[tr],yy[tr],XX(s)[~tr],cols)
                else: p=loyo(XX(s),yy,yrs,cols)
                row[f'loyo_{s}']=met(yy,p)
            for a,b in [('Y','P'),('P','Y')]:
                ya=D[a][y].values;yb=D[b][y].values
                if m=='M3h': p=hybrid(XX(a),ya,XX(b),cols)
                else:
                    bco=np.linalg.lstsq(A(XX(a),cols),ya,rcond=None)[0]; p=A(XX(b),cols)@bco
                row[f'tr_{a}{b}']=met(yb,p)
            d=D['Y']; tr=d.index.year<=2014; yy=d[y].values
            if m=='M3h': p=hybrid(XX('Y')[tr],yy[tr],XX('Y')[~tr],cols)
            else:
                bco=np.linalg.lstsq(A(XX('Y')[tr],cols),yy[tr],rcond=None)[0]; p=A(XX('Y')[~tr],cols)@bco
            row['time_Y']=met(yy[~tr],p); R[f'M|{m}|{y}']=row
            print(m,y,{k:round(v['RMSE'],3) for k,v in row.items()},flush=True)
    # 4) coeficientes (Yarada, Pichones, agrupado)
    C={}
    for m,cols in F.items():
        t=TI[m]
        for y in ['ETd','ETpm']:
            for lab,ss in [('Y','Y'),('P','P'),('pool','YP')]:
                Xs=pd.concat([XS[(s,t)] for s in ss]); ys=np.concatenate([D[s][y].values for s in ss])
                b=np.linalg.lstsq(A(Xs,cols),ys,rcond=None)[0]; C[f'{m}|{y}|{lab}']=[float(v) for v in b]
    # 5) sensibilidad a deriva de sensores (modelos ajustados a ETd por estación)
    S={}
    for s in 'YP':
        for m,cols in F.items():
            t=TI[m]; b=np.linalg.lstsq(A(XS[(s,t)],cols),D[s]['ETd'].values,rcond=None)[0]; base=(A(XS[(s,t)],cols)@b).mean(); r={}
            for k in ['Rs-10%','Rs-20%','u-50%','HR+7.5']:
                dd=pert(D[s],s,k); Xp=terms(dd,t); r[k]=round(float(100*((A(Xp,cols)@b).mean()/base-1)),1)
            S[f'{s}|{m}']=r; print(s,m,r)
    json.dump({'R':R,'C':C,'S':S},open(OUTDIR/'final.json','w'),ensure_ascii=False)

if __name__=='__main__': main()
