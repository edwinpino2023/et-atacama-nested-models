# Autor: Edwin M. Pino Vargas · Universidad Nacional Jorge Basadre Grohmann, Tacna, Perú
# ORCID: https://orcid.org/0000-0001-7432-4364 · epinov@unjbg.edu.pe
# Proyecto: Modelos anidados de evapotranspiración de referencia derivados de datos en el desierto de Atacama
# Licencia: MIT
"""FAO-56 Penman–Monteith diario a partir de registros de 30 min (ETpm) y utilidades de vapor.
Se agrega a diario (≥44 de 48 registros), Rs en MJ m-2 d-1, u (km/h)→m/s a 2 m, albedo 0.23 (Rns = 0.77 Rs)."""
from config import *
import numpy as np, pandas as pd
def es(T): return 0.6108*np.exp(17.27*T/(T+237.3))
def delta(T): return 4098*es(T)/(T+237.3)**2
def prep(df,lat,z,use_meas_p=False):
    df=df.copy()
    df['es']=es(df['T']); df['ea']=df['es']*df['RH']/100; df['vpd']=df['es']-df['ea']
    df['d']=df.dt.dt.floor('D')
    g=df.groupby('d')
    n=g['T'].count()
    d=pd.DataFrame({
     'T':g['T'].mean(),'Tmax':g['Thi'].max(),'Tmin':g['Tlo'].min(),
     'RH':g['RH'].mean(),'u':g['u'].mean(),'Rs':g['Rs'].mean()*0.0864, # MJ/m2/d
     'vpd':g['vpd'].mean(),'ea':g['ea'].mean(),'P':g['P'].mean(),
     'ETd':g['ETd'].sum()*1.0,'n':n,'Rain':g['Rain'].sum()})
    d=d[d.n>=44]  # >=44/48 registros
    d['ETd']=d['ETd'] # mm (consola en mm?) verificar
    doy=d.index.dayofyear.values; phi=np.deg2rad(lat)
    dr=1+0.033*np.cos(2*np.pi*doy/365); dec=0.409*np.sin(2*np.pi*doy/365-1.39)
    ws=np.arccos(-np.tan(phi)*np.tan(dec))
    d['Ra']=24*60/np.pi*0.0820*dr*(ws*np.sin(phi)*np.sin(dec)+np.cos(phi)*np.cos(dec)*np.sin(ws))
    d['N']=24/np.pi*ws
    d['doy']=doy
    Pz=101.3*((293-0.0065*z)/293)**5.26
    d['Pz']=Pz
    P=Pz if not use_meas_p else d['P']/10
    d['gam']=0.000665*(P if np.isscalar(P) else P)
    d['Dl']=delta(d['T'])
    Rso=(0.75+2e-5*z)*d['Ra']
    Rns=0.77*d['Rs']
    d['Rn']=Rns-4.903e-9*(((d['Tmax']+273.16)**4+(d['Tmin']+273.16)**4)/2)*(0.34-0.14*np.sqrt(d['ea'].clip(lower=0.01)))*(1.35*np.minimum(d['Rs']/Rso,1)-0.35)
    d['W']=d['Dl']/(d['Dl']+d['gam'])
    u2=d['u']/3.6  # km/h -> m/s, anemometro a 2 m
    d['u2']=u2
    d['ETpm']=(0.408*d['Dl']*d['Rn']+d['gam']*900/(d['T']+273)*u2*d['vpd'])/(d['Dl']+d['gam']*(1+0.34*u2))
    return d
