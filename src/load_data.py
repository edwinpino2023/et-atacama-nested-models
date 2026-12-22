# Autor: Edwin M. Pino Vargas · Universidad Nacional Jorge Basadre Grohmann, Tacna, Perú
# ORCID: https://orcid.org/0000-0001-7432-4364 · epinov@unjbg.edu.pe
# Proyecto: Modelos anidados de evapotranspiración de referencia derivados de datos en el desierto de Atacama
# Licencia: MIT
from config import *
import pandas as pd, numpy as np, sys
"""Lee el Excel original (30 min) de ambas estaciones y lo guarda como pickle ordenado.
Columnas Davis: T, Thi, Tlo, RH, Td, u (km/h), Rain, P (hPa), Rs (W/m2), ETd (mm, consola)."""
f=XLSX
cols_y={0:'Date',1:'Time',2:'T',3:'Thi',4:'Tlo',5:'RH',6:'Td',7:'u',17:'Rain',16:'P',19:'Rs',29:'ETd'}
cols_p={0:'Date',1:'Time',2:'T',3:'Thi',4:'Tlo',5:'RH',6:'Td',7:'u',17:'Rain',16:'P',19:'Rs',33:'ETd'}
for sh,cm,out in [('estacion_yarada',cols_y,'yarada'),('estacion_pichones',cols_p,'pichones')]:
    df=pd.read_excel(f,sheet_name=sh,header=None,usecols=list(cm.keys()))
    df=df.rename(columns=cm)
    df=df[df['Date'].astype(str).str.match(r'^\d{1,2}/\d{1,2}/\d{2}')].copy()
    for c in df.columns:
        if c not in('Date','Time'): df[c]=pd.to_numeric(df[c],errors='coerce')
    df['dt']=pd.to_datetime(df['Date'].astype(str)+' '+df['Time'].astype(str),format='%d/%m/%y %H:%M',errors='coerce')
    df=df.dropna(subset=['dt']).drop(columns=['Date','Time']).sort_values('dt')
    df.to_pickle(PROCDIR/(out+'.pkl')); print(out,df.shape,df.dt.min(),df.dt.max(),flush=True)
