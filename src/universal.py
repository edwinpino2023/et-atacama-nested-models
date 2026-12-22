# Autor: Edwin M. Pino Vargas · Universidad Nacional Jorge Basadre Grohmann, Tacna, Perú
# ORCID: https://orcid.org/0000-0001-7432-4364 · epinov@unjbg.edu.pe
# Proyecto: Modelos anidados de evapotranspiración de referencia derivados de datos en el desierto de Atacama
# Licencia: MIT
from config import *
import numpy as np, pandas as pd, json, warnings
from derive import D, terms
from models import met
from structures import A, loyo, XS
from fao56 import es
from sklearn.ensemble import GradientBoostingRegressor
warnings.filterwarnings('ignore'); lam=2.45
def univ(d):
    Tm=d['T']; W=d.W; Rs=d.Rs; Rn=d.Rn
    u={}
    u['Hargreaves-Samani']=0.0023*0.408*d.Ra*(Tm+17.8)*np.sqrt(d.dT)
    ld=d.N/12; rho=216.7*es(Tm)*10/(Tm+273.3); u["Hamon"]=0.1651*ld*rho*1.2
    p=d.N/43.8; u['Blaney-Criddle']=p*(0.46*Tm+8.13)
    u['Makkink']=0.61*W*Rs/lam-0.12
    u['Priestley-Taylor']=1.26*W*Rn/lam
    u['Turc']=0.013*(Tm/(Tm+15))*(23.8846*Rs+50)*np.where(d.RH<50,1+(50-d.RH)/70,1)
    u['Jensen-Haise']=Rs/lam*(0.025*Tm+0.078)
    u['Abtew']=0.53*Rs/lam
    u['Irmak (Rs,T)']=-0.611+0.149*Rs+0.079*Tm
    u['FAO-56 Penman-Monteith']=d.ETpm
    return pd.DataFrame(u)
def main():
    out={}
    for s in 'YP':
        d=D[s]; U=univ(d)
        print(s,'Hamon media',U['Hamon'].mean().round(2),'BC',U['Blaney-Criddle'].mean().round(2),'ETd',d.ETd.mean().round(2))
        for y in ['ETd','ETpm']:
            for c in U.columns:
                if c=='FAO-56 Penman-Monteith' and y=='ETpm': continue
                out[f'U|{s}|{y}|{c}']=met(d[y],U[c])
    json.dump(out,open(OUTDIR/'bench_res.json','w'))
    for k,v in out.items(): print(k,round(v['RMSE'],3),round(v['PBIAS'],1),round(v['NSE'],3))

if __name__=='__main__': main()
