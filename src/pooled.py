# Autor: Edwin M. Pino Vargas · Universidad Nacional Jorge Basadre Grohmann, Tacna, Perú
# ORCID: https://orcid.org/0000-0001-7432-4364 · epinov@unjbg.edu.pe
# Proyecto: Modelos anidados de evapotranspiración de referencia derivados de datos en el desierto de Atacama
# Licencia: MIT
from config import *
import numpy as np, pandas as pd, json, warnings
from scipy import stats as st
warnings.filterwarnings('ignore')
from derive import D, terms
from structures import A, XS
from sklearn.ensemble import GradientBoostingRegressor
rng=np.random.default_rng(7)
F={'M1':['HS'],'M2':['W·Rs','HR','Ra·Tm'],'M3':['W·Rs','HR','Ra·Tm','√u·vpd']}
HF=['Tmax','Tmin','kt','cos(doy)','sen(doy)','Tm','u','HR','Rs','vpd','Ra']
def X3(s):
    X=terms(D[s],3).copy(); d=D[s]; X['kt']=d.Rs/d.Ra; X['Tmax']=d.Tmax; X['Tmin']=d.Tmin; X['Tm']=d['T']; X['Ra']=d.Ra
    X['Rs']=d.Rs; X['vpd']=d.vpd; X['HR']=d.RH; return X
def feats(d):
    Tm=d['T']; return {'PT':d.W*d.Rn/2.45,'Turc':(Tm/(Tm+15))*(23.8846*d.Rs+50)*np.where(d.RH<50,1+(50-d.RH)/70,1),'Makkink':d.W*d.Rs/2.45}
st_=np.concatenate([np.repeat('Y',len(D['Y'])),np.repeat('P',len(D['P']))])
yr=np.concatenate([D['Y'].index.year.values,D['P'].index.year.values]); grp=np.array([f'{a}{b}' for a,b in zip(st_,yr)])
XA={t:pd.concat([XS[('Y',t)],XS[('P',t)]],ignore_index=True) for t in (1,2,3)}
XHh=pd.concat([X3('Y'),X3('P')],ignore_index=True)
FE={k:np.concatenate([feats(D['Y'])[k].values,feats(D['P'])[k].values]) for k in ['PT','Turc','Makkink']}
Irm=pd.DataFrame({'Rs':np.concatenate([D['Y'].Rs,D['P'].Rs]),'T':np.concatenate([D['Y']['T'],D['P']['T']])})
def met(o,p):
    e=p-o; r=np.corrcoef(o,p)[0,1]; a=p.std()/o.std(); b=p.mean()/o.mean()
    return dict(RMSE=float(np.sqrt(np.mean(e**2))),MAE=float(np.mean(abs(e))),PBIAS=float(100*e.sum()/o.sum()),NSE=float(1-np.sum(e**2)/np.sum((o-o.mean())**2)),KGE=float(1-np.sqrt((r-1)**2+(a-1)**2+(b-1)**2)))
def cvblock(X,y,cols):
    p=np.zeros(len(y))
    for g in np.unique(grp):
        te=grp==g; b=np.linalg.lstsq(A(X[~te],cols),y[~te],rcond=None)[0]; p[te]=A(X[te],cols)@b
    return p
def cvh(y,core):
    p=np.zeros(len(y)); X=XA[3]
    for g in np.unique(grp):
        te=grp==g; b=np.linalg.lstsq(A(X[~te],core),y[~te],rcond=None)[0]; r=y[~te]-A(X[~te],core)@b
        gb=GradientBoostingRegressor(n_estimators=150,max_depth=3,learning_rate=0.05,subsample=0.8,random_state=1).fit(XHh.loc[~te,HF],r); p[te]=A(X[te],core)@b+gb.predict(XHh.loc[te,HF])
    return p
def nw(d,lag=10):
    n=len(d); dc=d-d.mean(); g=[np.sum(dc[k:]*dc[:n-k])/n for k in range(lag+1)]
    v=g[0]+2*sum((1-k/(lag+1))*g[k] for k in range(1,lag+1)); t=d.mean()/np.sqrt(v/n); return float(t),float(2*(1-st.norm.cdf(abs(t))))
OUT={}; PP={}
for tg in ['ETd','ETpm']:
    y=np.concatenate([D['Y'][tg].values,D['P'][tg].values]); P={}
    P['M1']=cvblock(XA[1],y,F['M1']); P['M2']=cvblock(XA[2],y,F['M2']); P['M3']=cvblock(XA[3],y,F['M3']); P['M3-H']=cvh(y,F['M3'])
    for k,f in FE.items(): P['recal '+k]=cvblock(pd.DataFrame({'f':f}),y,['f'])
    P['recal Irmak']=cvblock(Irm,y,['Rs','T']); PP[tg]=P
    res={}
    nb=int(np.ceil(len(y)/30)); idx=(rng.integers(0,len(y)-30,(500,nb))[:,:,None]+np.arange(30)).reshape(500,-1)[:,:len(y)]
    for k,p in P.items():
        r={'all':met(y,p),'Y':met(y[st_=='Y'],p[st_=='Y']),'P':met(y[st_=='P'],p[st_=='P'])}
        r['CI']=[float(np.percentile(np.sqrt(((p[idx]-y[idx])**2).mean(1)),2.5)),float(np.percentile(np.sqrt(((p[idx]-y[idx])**2).mean(1)),97.5))]; res[k]=r
    bu=min([k for k in P if k.startswith('recal')],key=lambda k:res[k]['all']['RMSE'])
    e2=P['M2']-y; eu=P[bu]-y; t,pv=nw(e2**2-eu**2); dr=np.sqrt(((P['M2'][idx]-y[idx])**2).mean(1))-np.sqrt(((P[bu][idx]-y[idx])**2).mean(1))
    res['_M2_vs_best']=dict(best=bu,dRMSE=float(np.sqrt(np.mean(e2**2))-np.sqrt(np.mean(eu**2))),CI=[float(np.percentile(dr,2.5)),float(np.percentile(dr,97.5))],DM_p=pv)
    # Chow (agrupabilidad) + coeficientes agrupados + efecto estacion
    chow={}
    for m,t_ in [('M1',1),('M2',2),('M3',3)]:
        cols=F[m]; X=XA[t_]; k=len(cols)+1; n=len(y)
        rss=lambda msk:(lambda b:np.sum((y[msk]-A(X[msk],cols)@b)**2))(np.linalg.lstsq(A(X[msk],cols),y[msk],rcond=None)[0])
        allm=np.ones(n,bool); Rp=rss(allm); Ru=rss(st_=='Y')+rss(st_=='P'); Fv=((Rp-Ru)/k)/(Ru/(n-2*k)); pF=float(1-st.f.cdf(Fv,k,n-2*k))
        b=np.linalg.lstsq(A(X,cols),y,rcond=None)[0]; Z=np.column_stack([A(X,cols),(st_=='P').astype(float)]); b2=np.linalg.lstsq(Z,y,rcond=None)[0]
        bs=[]
        for i in idx[:300]: bs.append(np.linalg.lstsq(A(X.iloc[i],cols),y[i],rcond=None)[0])
        bs=np.array(bs); bd=[]
        for i in idx[:300]:
            Zi=Z[i]; bd.append(np.linalg.lstsq(Zi,y[i],rcond=None)[0][-1])
        chow[m]=dict(F=float(Fv),p=pF,k=k,b=b.tolist(),lo=np.percentile(bs,2.5,0).tolist(),hi=np.percentile(bs,97.5,0).tolist(),dummyP=float(b2[-1]),dummy_ci=[float(np.percentile(bd,2.5)),float(np.percentile(bd,97.5))],R2=float(1-np.sum((y-A(X,cols)@b)**2)/np.sum((y-y.mean())**2)))
    res['_chow']=chow; OUT[tg]=res
    print(tg,{k:round(v['all']['RMSE'],3) for k,v in res.items() if not k.startswith('_')},res['_M2_vs_best'],{m:(round(c['F'],1),round(c['p'],4)) for m,c in chow.items()})
json.dump(OUT,open(OUTDIR/'pooled.json','w'))
import pickle; pickle.dump((PP,st_,grp),open(OUTDIR/'pooled_pred.pkl','wb'))
