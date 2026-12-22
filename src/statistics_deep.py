# Autor: Edwin M. Pino Vargas · Universidad Nacional Jorge Basadre Grohmann, Tacna, Perú
# ORCID: https://orcid.org/0000-0001-7432-4364 · epinov@unjbg.edu.pe
# Proyecto: Modelos anidados de evapotranspiración de referencia derivados de datos en el desierto de Atacama
# Licencia: MIT
from config import *
import numpy as np, pandas as pd, json, warnings
from scipy import stats as st
warnings.filterwarnings('ignore')
from derive import D, terms
from structures import A, loyo, XS
from universal import univ
from sklearn.ensemble import GradientBoostingRegressor
rng=np.random.default_rng(2026)
F={'M1':['HS'],'M2':['W·Rs','HR','Ra·Tm'],'M3':['W·Rs','HR','Ra·Tm','√u·vpd']}
HF=['Tmax','Tmin','kt','cos(doy)','sen(doy)','Tm','u','HR','Rs','vpd','Ra']
def X3(s):
    X=terms(D[s],3).copy(); d=D[s]; X['kt']=d.Rs/d.Ra; X['Tmax']=d.Tmax; X['Tmin']=d.Tmin; X['Tm']=d['T']; X['Ra']=d.Ra
    X['Rs']=d.Rs; X['vpd']=d.vpd; X['HR']=d.RH; return X
XH={s:X3(s) for s in 'YP'}
def feats(d):
    Tm=d['T']
    return {'HS':0.408*d.Ra*(Tm+17.8)*np.sqrt(d.dT),'Makkink':d.W*d.Rs/2.45,'PT':d.W*d.Rn/2.45,
        'Turc':(Tm/(Tm+15))*(23.8846*d.Rs+50)*np.where(d.RH<50,1+(50-d.RH)/70,1),'Abtew':d.Rs/2.45}
def hyb(Xtr,ytr,Xte,core):
    b=np.linalg.lstsq(A(Xtr,core),ytr,rcond=None)[0]; r=ytr-A(Xtr,core)@b
    g=GradientBoostingRegressor(n_estimators=150,max_depth=3,learning_rate=0.05,subsample=0.8,random_state=1).fit(Xtr[HF],r)
    return A(Xte,core)@b+g.predict(Xte[HF])
def kge(o,p):
    r=np.corrcoef(o,p)[0,1]; a=p.std()/o.std(); b=p.mean()/o.mean(); return 1-np.sqrt((r-1)**2+(a-1)**2+(b-1)**2)
def wd(o,p): return 1-np.sum((p-o)**2)/np.sum((abs(p-o.mean())+abs(o-o.mean()))**2)
def M(o,p):
    e=p-o; return dict(RMSE=np.sqrt(np.mean(e**2)),MAE=np.mean(abs(e)),PBIAS=100*e.sum()/o.sum(),NSE=1-np.sum(e**2)/np.sum((o-o.mean())**2),KGE=kge(o,p),d=wd(o,p),r=np.corrcoef(o,p)[0,1])
def blocks(n,B=600,b=30):
    nb=int(np.ceil(n/b)); st_=rng.integers(0,n-b+1,(B,nb)); idx=(st_[:,:,None]+np.arange(b)).reshape(B,-1)[:,:n]; return idx
def ci(o,p,idx):
    out={}
    O=o[idx]; P=p[idx]; E=P-O
    out['RMSE']=np.sqrt((E**2).mean(1)); out['MAE']=abs(E).mean(1); out['PBIAS']=100*E.sum(1)/O.sum(1)
    out['NSE']=1-(E**2).sum(1)/((O-O.mean(1,keepdims=True))**2).sum(1)
    r=np.array([np.corrcoef(a,b)[0,1] for a,b in zip(O,P)]); al=P.std(1)/O.std(1); be=P.mean(1)/O.mean(1)
    out['KGE']=1-np.sqrt((r-1)**2+(al-1)**2+(be-1)**2)
    return {k:[float(np.percentile(v,2.5)),float(np.percentile(v,97.5))] for k,v in out.items()}
def nw_dm(e1,e2,lag=10):
    d=e1**2-e2**2; n=len(d); dm=d.mean(); dc=d-dm
    g=[np.sum(dc[k:]*dc[:n-k])/n for k in range(lag+1)]
    var=g[0]+2*sum((1-k/(lag+1))*g[k] for k in range(1,lag+1))
    t=dm/np.sqrt(var/n); return float(t),float(2*(1-st.norm.cdf(abs(t))))
OUT={}; PRED={}
for s in 'YP':
    d=D[s]; yrs=d.index.year.values; U=univ(d); Fd=feats(d)
    for tg in ['ETd','ETpm']:
        y=d[tg].values; P={}
        P['M1']=loyo(XS[(s,1)],y,yrs,F['M1']); P['M2']=loyo(XS[(s,2)],y,yrs,F['M2']); P['M3']=loyo(XS[(s,3)],y,yrs,F['M3'])
        p=np.zeros(len(y))
        for u_ in np.unique(yrs):
            tr=yrs!=u_; p[~tr]=hyb(XH[s][tr],y[tr],XH[s][~tr],F['M3'])
        P['M3-H']=p
        for c,f in Fd.items():
            X=pd.DataFrame({'f':f}); P['recal '+c]=loyo(X,y,yrs,['f'])
        X=pd.DataFrame({'Rs':d.Rs,'T':d['T']}); P['recal Irmak']=loyo(X,y,yrs,['Rs','T'])
        for c in U.columns:
            if tg=='ETpm' and c.startswith('FAO'): continue
            P['orig '+c]=U[c].values
        PRED[(s,tg)]=P
        idx=blocks(len(y)); res={}
        for k,p in P.items():
            m=M(y,p); m['CI']=ci(y,p,idx); res[k]=m
        # decomposicion Willmott
        for k in ['M1','M2','M3','M3-H']:
            p=P[k]; b=np.polyfit(y,p,1); ph=np.polyval(b,y)
            res[k]['RMSEs']=float(np.sqrt(np.mean((ph-y)**2))); res[k]['RMSEu']=float(np.sqrt(np.mean((p-ph)**2)))
        # mejor universal recalibrado
        rec=[k for k in P if k.startswith('recal') and k!='recal HS']; bu=min(rec,key=lambda k:res[k]['RMSE'])
        res['_best_univ']=bu
        e2=P['M2']-y; eu=P[bu]-y
        t,pv=nw_dm(e2,eu)
        # bootstrap pareado de ΔRMSE
        dr=np.sqrt(((P['M2'][idx]-y[idx])**2).mean(1))-np.sqrt(((P[bu][idx]-y[idx])**2).mean(1))
        res['_M2_vs_best']=dict(best=bu,dRMSE=float(np.sqrt(np.mean(e2**2))-np.sqrt(np.mean(eu**2))),CI=[float(np.percentile(dr,2.5)),float(np.percentile(dr,97.5))],DM_t=t,DM_p=pv)
        for a,b_ in [('M3','M2'),('M2','M1'),('M3-H','M3')]:
            ea=P[a]-y; eb=P[b_]-y; t,pv=nw_dm(ea,eb)
            dr=np.sqrt(((P[a][idx]-y[idx])**2).mean(1))-np.sqrt(((P[b_][idx]-y[idx])**2).mean(1))
            res[f'_{a}_vs_{b_}']=dict(dRMSE=float(np.sqrt(np.mean(ea**2))-np.sqrt(np.mean(eb**2))),CI=[float(np.percentile(dr,2.5)),float(np.percentile(dr,97.5))],DM_t=t,DM_p=pv)
        # errores anuales Wilcoxon M2 vs mejor universal
        ay=lambda p:np.array([np.sqrt(np.mean((p[yrs==u]-y[yrs==u])**2)) for u in np.unique(yrs)])
        a2=ay(P['M2']); au=ay(P[bu]); 
        try: w=st.wilcoxon(a2,au); res['_wilcoxon_annual']=dict(n=int(len(a2)),M2_better=int((a2<au).sum()),p=float(w.pvalue))
        except Exception as e: res['_wilcoxon_annual']=dict(n=int(len(a2)),M2_better=int((a2<au).sum()),p=None)
        # diagnostico de residuos
        diag={}
        for k in ['M1','M2','M3']:
            e=P[k]-y; r1=np.corrcoef(e[1:],e[:-1])[0,1]; dw=np.sum(np.diff(e)**2)/np.sum(e**2)
            Z=np.column_stack([np.ones(len(e)),P[k]]); b=np.linalg.lstsq(Z,e**2,rcond=None)[0]; r2=1-np.sum((e**2-Z@b)**2)/np.sum((e**2-np.mean(e**2))**2)
            bp=len(e)*r2; jb=st.jarque_bera(e)
            diag[k]=dict(lag1=float(r1),DW=float(dw),BP=float(bp),BP_p=float(1-st.chi2.cdf(bp,1)),JB=float(jb.statistic),skew=float(st.skew(e)),kurt=float(st.kurtosis(e)),
                         BA_bias=float(e.mean()),BA_lo=float(e.mean()-1.96*e.std()),BA_hi=float(e.mean()+1.96*e.std()))
        res['_diag']=diag
        # estacional
        seas={}
        mo=d.index.month.values; S={'DEF':[12,1,2],'MAM':[3,4,5],'JJA':[6,7,8],'SON':[9,10,11]}
        for k in ['M1','M2','M3','M3-H']+[bu,'orig FAO-56 Penman-Monteith'] if tg=='ETd' else ['M1','M2','M3','M3-H',bu]:
            seas[k]={n:float(np.sqrt(np.mean((P[k][np.isin(mo,m)]-y[np.isin(mo,m)])**2))) for n,m in S.items()}
        res['_seasonal']=seas
        OUT[f'{s}|{tg}']=res
# ---- coeficientes con IC bootstrap en bloques (todo el registro) y VIF / importancia
def fitc(X,y,cols): return np.linalg.lstsq(A(X,cols),y,rcond=None)[0]
COEF={}
for s in 'YP':
    d=D[s]; y=d['ETd'].values
    for m,t in [('M1',1),('M2',2),('M3',3)]:
        X=XS[(s,t)]; cols=F[m]; b=fitc(X,y,cols); idx=blocks(len(y),400)
        bs=np.array([fitc(X.iloc[i],y[i],cols) for i in idx])
        Z=X[cols].values; Zs=(Z-Z.mean(0))/Z.std(0); bstd=np.linalg.lstsq(np.column_stack([np.ones(len(y)),Zs]),y,rcond=None)[0][1:]*1.0
        vif=[]
        if len(cols)>1:
            for j in range(len(cols)):
                o=[i for i in range(len(cols)) if i!=j]; Zo=np.column_stack([np.ones(len(y)),Zs[:,o]]); r=Zs[:,j]-Zo@np.linalg.lstsq(Zo,Zs[:,j],rcond=None)[0]
                vif.append(float(1/(np.sum(r**2)/np.sum((Zs[:,j]-Zs[:,j].mean())**2))))
        # importancia LMG (promedio de R2 incremental sobre permutaciones)
        import itertools
        def R2(sub):
            if not sub: return 0.0
            Zs_=np.column_stack([np.ones(len(y)),Z[:,list(sub)]]); b_=np.linalg.lstsq(Zs_,y,rcond=None)[0]; return 1-np.sum((y-Zs_@b_)**2)/np.sum((y-y.mean())**2)
        k=len(cols); lmg=np.zeros(k)
        for perm in itertools.permutations(range(k)):
            cur=[]
            for j in perm: lmg[j]+=R2(cur+[j])-R2(cur); cur.append(j)
        import math  # LMG = promedio sobre las k! permutaciones del R2 incremental
        COEF[f'{s}|{m}']=dict(cols=['a0']+cols,b=b.tolist(),lo=np.percentile(bs,2.5,0).tolist(),hi=np.percentile(bs,97.5,0).tolist(),std=bstd.tolist(),vif=vif,lmg=(lmg/ math.factorial(k)).tolist(),R2=R2(range(k)))
# ---- deriva (centinela) en Yarada
d=D['Y']; hs=feats(d)['HS']; m1=0.0267+0.00225*hs
yr=d.index.year
rat=(d.ETd.groupby(yr).mean()/m1.groupby(yr).mean()); ratp=(d.ETpm.groupby(yr).mean()/m1.groupby(yr).mean())
cnt=d.ETd.groupby(yr).count(); ok=cnt[cnt>=200].index; ok=[y_ for y_ in ok if y_<=2019]
rr=rat.loc[ok]; rp=ratp.loc[ok]; x=np.array(ok,float)
def mk(x,y):
    tau,p=st.kendalltau(x,y); sl,ic,lo,hi=st.theilslopes(y,x); return dict(tau=float(tau),p=float(p),sen=float(sl),lo=float(lo),hi=float(hi))
def pettitt(y):
    n=len(y); U=[abs(sum(np.sign(y[i]-y[j]) for i in range(k+1) for j in range(k+1,n))) for k in range(n-1)]
    K=max(U); k=int(np.argmax(U)); p=2*np.exp(-6*K**2/(n**3+n**2)); return k,float(min(p,1))
kp,pp=pettitt(rr.values)
DR=dict(years=ok,ratio=rr.tolist(),ratio_pm=rp.tolist(),ETd=d.ETd.groupby(yr).mean().loc[ok].tolist(),T=d['T'].groupby(yr).mean().loc[ok].tolist(),
        Rs=d.Rs.groupby(yr).mean().loc[ok].tolist(),u=d.u.groupby(yr).mean().loc[ok].tolist(),
        MK_ratio=mk(x,rr.values),MK_ratio_pm=mk(x,rp.values),MK_T=mk(x,d['T'].groupby(yr).mean().loc[ok].values),MK_Rs=mk(x,d.Rs.groupby(yr).mean().loc[ok].values),MK_u=mk(x,d.u.groupby(yr).mean().loc[ok].values),
        pettitt_year=int(ok[kp]),pettitt_p=pp,early=float(rr.loc[[o for o in ok if o<=2008]].mean()),late=float(rr.loc[[o for o in ok if o>=2017]].mean()),
        mw=float(st.mannwhitneyu(rr.loc[[o for o in ok if o<=2008]],rr.loc[[o for o in ok if o>=2015]]).pvalue))
json.dump(dict(OUT=OUT,COEF=COEF,DR=DR),open(OUTDIR/'stats.json','w'),default=float)
import pickle; pickle.dump(PRED,open(OUTDIR/'pred.pkl','wb'))
print(DR['MK_ratio'],DR['pettitt_year'],DR['pettitt_p'],DR['early'],DR['late'])
for k,v in OUT.items(): print(k,{m:round(v[m]['RMSE'],3) for m in ['M1','M2','M3','M3-H']},v['_M2_vs_best'])
