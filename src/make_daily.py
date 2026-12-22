# Autor: Edwin M. Pino Vargas · Universidad Nacional Jorge Basadre Grohmann, Tacna, Perú
# ORCID: https://orcid.org/0000-0001-7432-4364 · epinov@unjbg.edu.pe
# Proyecto: Modelos anidados de evapotranspiración de referencia derivados de datos en el desierto de Atacama
# Licencia: MIT
from config import *
import pandas as pd, numpy as np
from fao56 import prep
Y=prep(pd.read_pickle(PROCDIR/'yarada.pkl'),STATIONS['Y']['lat'],STATIONS['Y']['z'],use_meas_p=STATIONS['Y']['use_meas_p'])
P=prep(pd.read_pickle(PROCDIR/'pichones.pkl'),STATIONS['P']['lat'],STATIONS['P']['z'],use_meas_p=STATIONS['P']['use_meas_p'])
for n,d in [('Y',Y),('P',P)]:
    d=d.dropna(subset=['T','Tmax','Tmin','RH','u','Rs','ETd','ETpm'])
    d=d[(d.ETd>0)&(d.Rs>0)]
    print(n,len(d),d.ETd.mean().round(2),d.ETpm.mean().round(2),np.corrcoef(d.ETd,d.ETpm)[0,1]**2)
    d.to_pickle(PROCDIR/f'daily_{n}.pkl')
    d.to_csv(PROCDIR/f"daily_{ {'Y':'yarada','P':'pichones'}[n]}.csv",float_format='%.5g')
