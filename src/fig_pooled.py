# Autor: Edwin M. Pino Vargas · Universidad Nacional Jorge Basadre Grohmann, Tacna, Perú
# ORCID: https://orcid.org/0000-0001-7432-4364 · epinov@unjbg.edu.pe
# Proyecto: Modelos anidados de evapotranspiración de referencia derivados de datos en el desierto de Atacama
# Licencia: MIT
from config import *
import numpy as np, json, pickle
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':['Verdana','DejaVu Sans'],'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':600})
BL='#0072B2';VM='#D55E00';GR='#009E73';GY='#6B7780'
P=json.load(open(OUTDIR/'pooled.json')); S=json.load(open(OUTDIR/'stats.json'))['OUT']
fig,axs=plt.subplots(1,2,figsize=(6.3,3.4),sharey=False)
for ax,tg,tt in zip(axs,['ETd','ETpm'],['vs consola / console','vs FAO-56 PM']):
    ms=['M1','M2','M3','M3-H']; x=np.arange(4); w=0.26
    for k,(lab,c,get) in enumerate([('Yarada (propio)',BL,lambda m:S[f'Y|{tg}'][m]['RMSE']),('Pichones (propio)',VM,lambda m:S[f'P|{tg}'][m]['RMSE']),('Combinado / Pooled',GR,lambda m:P[tg][m]['all']['RMSE'])]):
        v=[get(m) for m in ms]; ax.bar(x+(k-1)*w,v,w*0.92,color=c,label=lab)
        for xi,vi in zip(x+(k-1)*w,v): 
            if vi<0.4: ax.text(xi,vi+0.008,f'{vi:.2f}',ha='center',fontsize=10,rotation=90,va='bottom')
    ax.set_xticks(x); ax.set_xticklabels(ms); ax.set_ylabel('RMSE (mm d$^{-1}$)'); ax.set_title(tt,fontsize=10); ax.set_ylim(0,0.62)
axs[0].legend(frameon=False,fontsize=10,loc='upper right')
fig.tight_layout(); fig.savefig(FIGDIR/'F9_combinado.png',dpi=300,bbox_inches='tight',facecolor='white'); fig.savefig(FIGDIR/'F9_combinado.jpg',dpi=300,bbox_inches='tight',facecolor='white')
