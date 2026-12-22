# Autor: Edwin M. Pino Vargas · Universidad Nacional Jorge Basadre Grohmann, Tacna, Perú
# ORCID: https://orcid.org/0000-0001-7432-4364 · epinov@unjbg.edu.pe
# Proyecto: Modelos anidados de evapotranspiración de referencia derivados de datos en el desierto de Atacama
# Licencia: MIT
"""Resume el RMSE de M1, M2, M3 y M3-H bajo los cinco protocolos de validación (Tabla 7, Figura 5).
Lee outputs/final.json (benchmark.py) y escribe outputs/rob.json."""
from config import *
import json
F=json.load(open(OUTDIR/'final.json'))['R']
ROB={}
for tg in ['ETd','ETpm']:
    for m,key in [('M1','M1'),('M2','M2'),('M3','M3'),('M3-H','M3h')]:
        r=F[f'M|{key}|{tg}']
        ROB[f'{tg}|{m}']={'LOYO Y':r['loyo_Y']['RMSE'],'LOYO P':r['loyo_P']['RMSE'],'Y→P':r['tr_YP']['RMSE'],'P→Y':r['tr_PY']['RMSE'],'Forward':r['time_Y']['RMSE']}
json.dump(ROB,open(OUTDIR/'rob.json','w'),ensure_ascii=False)
print({k:{c:round(v,3) for c,v in r.items()} for k,r in ROB.items()})
