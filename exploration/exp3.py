# Autor: Edwin M. Pino Vargas · Universidad Nacional Jorge Basadre Grohmann, Tacna, Perú
# ORCID: https://orcid.org/0000-0001-7432-4364 · epinov@unjbg.edu.pe
# Proyecto: Modelos anidados de evapotranspiración de referencia derivados de datos en el desierto de Atacama
# Licencia: MIT
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'src'))
from config import *
import numpy as np, pandas as pd, json
from models import *
D={s:prepvars(pd.read_pickle(PROCDIR/f'daily_{s}.pkl')).dropna(subset=['vpdT']) for s in 'YP'}
out={}
# climatologia
for s,d in D.items():
    mm=d.groupby(d.index.month)[['T','Tmax','Tmin','RH','u','Rs','ETpm','ETd']].mean().round(2)
    out[f'clim_{s}']=mm.reset_index().to_dict('list')
    yr=d.groupby(d.index.year)[['ETpm','ETd','Rain']].agg({'ETpm':'mean','ETd':'mean','Rain':'sum'})
    print(s,'media diaria ETpm,ETd',d.ETpm.mean().round(2),d.ETd.mean().round(2),'T',d['T'].mean().round(1),'RH',d.RH.mean().round(0),'Rs',d.Rs.mean().round(1),'u',d.u2.mean().round(2),'n',len(d), d.index.min().date(), d.index.max().date())
    print(' lluvia total mm / dias',d.Rain.sum().round(1),(d.Rain>0).sum(),'anios',round(len(d)/365.25,1))
# sensibilidad a deriva de sensores (modelos calibrados con todo el registro, objetivo ETd)
for s,d in D.items():
    base={}
    for n in ['HS cal','M1','M2b','M3']:
        f,th0,_=MODELS[n]; th=fit(f,th0,d,d['ETd'].values); b=np.asarray(f(th,d)).mean()
        res={}
        for lab,chg in [('Rs-10%',{'Rs':0.9}),('Rs-20%',{'Rs':0.8}),('u-50%',{'u2':0.5,'u':0.5}),('u x2',{'u2':2,'u':2}),('RH+7.5pt',None)]:
            dd=d.copy()
            if chg is None:
                dd['RH']=(dd.RH+7.5).clip(upper=100); dd['ea']=dd.RH/100*es(dd['T']); dd['vpd']=es(dd['T'])-dd['ea']
            else:
                for k,v in chg.items(): dd[k]=dd[k]*v
                if 'Rs' in chg: 
                    from fao56 import prep
                    Rso=(0.75+2e-5*STATIONS[s]['z'])*dd.Ra
                    dd['Rn']=0.77*dd.Rs-4.903e-9*(((dd.Tmax+273.16)**4+(dd.Tmin+273.16)**4)/2)*(0.34-0.14*np.sqrt(dd.ea.clip(lower=0.01)))*(1.35*np.minimum(dd.Rs/Rso,1)-0.35)
            res[lab]=round(100*(np.asarray(f(th,dd)).mean()/b-1),1)
        out[f'sens_{s}_{n}']=res; print(s,n,res)
json.dump(out,open(OUTDIR/'res3.json','w'))
