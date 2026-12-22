#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Autor: Dr. Edwin M. Pino Vargas (UNJBG, Tacna, Peru) | ORCID 0000-0001-7432-4364 | epinov@unjbg.edu.pe
Figura-resumen compacta del analisis estadistico de los datos originales (ambas estaciones).
Requiere haber ejecutado stats_chapter.py. Salida: figures/F10_estadistica_resumen.png
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats as st
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
ROOT=Path(__file__).resolve().parents[1]; PROC,OUT,FIG=ROOT/"data/processed",ROOT/"outputs",ROOT/"figures"
S=json.load(open(OUT/"stats_chapter.json"))
D={k:pd.read_csv(PROC/f,parse_dates=["d"]).set_index("d") for k,f in [("Y","daily_yarada.csv"),("P","daily_pichones.csv")]}
C={"Y":"#b3261e","P":"#0b5394"}; NM={"Y":"La Yarada","P":"Pichones"}
plt.rcParams.update({"font.size":8,"axes.spines.top":False,"axes.spines.right":False,"axes.titlesize":8.8,"axes.titleweight":"bold"})
fig=plt.figure(figsize=(9.0,6.5),dpi=600); gs=fig.add_gridspec(2,3,left=.06,right=.985,top=.90,bottom=.09,wspace=.6,hspace=.55)
# (a) cajas
ax=fig.add_subplot(gs[0,0]); data=[];pos=[];col=[];lab=[]
for i,(v,l) in enumerate([("ETpm","ET0,PM"),("ETd","ET0 consola")]):
    for j,k in enumerate("YP"):
        data.append(D[k][v].dropna()); pos.append(i*3+j); col.append(C[k])
bp=ax.boxplot(data,positions=pos,widths=.8,patch_artist=True,showfliers=True,flierprops=dict(ms=2,mfc="#666",mec="none"),medianprops=dict(color="k",lw=1.2),whis=1.5)
for b,c in zip(bp["boxes"],col): b.set_facecolor(c); b.set_alpha(.45); b.set_edgecolor(c)
ax.set_xticks([.5,3.5]); ax.set_xticklabels(["ET0,PM","ET0 consola"]); ax.set_ylabel("mm d$^{-1}$")
for k,c in C.items(): ax.plot([],[],"s",color=c,alpha=.5,label=NM[k])
ax.legend(frameon=False,fontsize=7,loc="upper left"); ax.set_title("(a) Distribución diaria")
for j,k in enumerate("YP"): ax.text(pos[j],ax.get_ylim()[0]+.1,f"n={len(data[j]):,}",ha="center",fontsize=6,color=C[k])
# (b) Spearman: triangulo inferior Y, superior P
ax=fig.add_subplot(gs[0,1]); vs=["T","RH","u","Rs","vpd","ETd","ETpm"]; ln=["T","HR","u","Rs","DPV","ET0c","ET0PM"]
M=np.full((7,7),np.nan)
for i in range(7):
    for j in range(7):
        k="Y" if i>j else "P" if i<j else None
        if k: M[i,j]=S[k]["spearman"][vs[j]][vs[i]]
im=ax.imshow(M,cmap="RdBu_r",norm=TwoSlopeNorm(0,-1,1))
for i in range(7):
    for j in range(7):
        if i!=j: ax.text(j,i,f"{M[i,j]:.2f}",ha="center",va="center",fontsize=6.4,color="w" if abs(M[i,j])>.6 else "k")
ax.set_xticks(range(7)); ax.set_xticklabels(ln,rotation=45,ha="right"); ax.set_yticks(range(7)); ax.set_yticklabels(ln)
for s in ax.spines.values(): s.set_visible(False)
ax.set_title("(b) Spearman (inf.: Yarada; sup.: Pichones)")
# (c) QQ normal ET0,PM
ax=fig.add_subplot(gs[0,2])
for k in "YP":
    x=np.sort(D[k]["ETpm"].dropna().values); (osm,osr),(sl,ic,r)=st.probplot(x,dist="norm")
    ax.plot(osm,osr,".",ms=1.5,color=C[k],alpha=.5,label=f"{NM[k]} (r={r:.3f})"); ax.plot(osm,sl*osm+ic,color=C[k],lw=1)
ax.set_xlabel("Cuantiles normales teóricos"); ax.set_ylabel("ET0,PM (mm d$^{-1}$)"); ax.legend(frameon=False,fontsize=7)
ax.set_title("(c) Gráfico Q–Q de ET0,PM")
# (d) promedio anual: viento y ET0,PM
ax=fig.add_subplot(gs[1,0]); ax2=ax.twinx(); ax2.spines["right"].set_visible(True)
for k in "YP":
    a=D[k].groupby(D[k].index.year)[["u","ETpm"]].mean(); a=a[D[k].groupby(D[k].index.year).size()>=240]
    ax.plot(a.index,a.u,"o-",ms=3,color=C[k],label=f"u {NM[k]}"); ax2.plot(a.index,a.ETpm,"s--",ms=3,color=C[k],alpha=.55)
ax.set_ylabel("Viento (m s$^{-1}$)"); ax2.set_ylabel("ET0,PM (mm d$^{-1}$)"); ax.legend(frameon=False,fontsize=7,loc="lower left"); ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True,nbins=6))
ax.set_title("(d) Medias anuales")
# (e) tendencias y homogeneidad
ax=fig.add_subplot(gs[1,1]); vv=["T","RH","u","Rs","ETd","ETpm"]; lv=["T","HR","u","Rs","ET0c","ET0PM"]
Z=np.array([[S[k]["tendencias"][v]["z_hr"] for v in vv] for k in "YP"])
im=ax.imshow(Z,cmap="RdBu_r",norm=TwoSlopeNorm(0,-3,3),aspect="auto")
for i,k in enumerate("YP"):
    for j,v in enumerate(vv):
        t=S[k]["tendencias"][v]; ax.text(j,i,f"{t['sen_per_year']:+.3f}"+("\n*" if t["significativa"] else ""),ha="center",va="center",fontsize=6.4,fontweight="bold" if t["significativa"] else "normal")
ax.set_xticks(range(6)); ax.set_xticklabels(lv); ax.set_yticks([0,1]); ax.set_yticklabels(["La Yarada","Pichones"])
hc={k:{v:S[k]["homogeneidad"][v]["clase"][0] for v in ["T","RH","Rs","ETpm"]} for k in "YP"}
ax.set_xlabel("Pendiente de Sen (unid./año); * = significativa (ambas p<0.05); color = z de MK-HR\nHomogeneidad Y: T "+hc["Y"]["T"]+", HR "+hc["Y"]["RH"]+", Rs "+hc["Y"]["Rs"]+", ET0PM "+hc["Y"]["ETpm"]+" | P: "+" ".join(f"{a} {hc['P'][b]}" for a,b in [("T","T"),("HR","RH"),("Rs","Rs"),("ET0PM","ETpm")]),fontsize=6)
for s in ax.spines.values(): s.set_visible(False)
ax.set_title("(e) Tendencias y homogeneidad")
# (f) ETd vs ETpm
ax=fig.add_subplot(gs[1,2])
for k in "YP":
    x=D[k][["ETpm","ETd"]].dropna(); ax.scatter(x.ETpm,x.ETd,s=2,color=C[k],alpha=.25,rasterized=True)
    r=S[k]["ETd_vs_ETpm"]; ax.plot([],[],"o",color=C[k],label=f"{NM[k]}: r={r['r']:.3f}; sesgo {r['bias']:+.2f}; RMSE {r['rmse']:.2f}")
ax.plot([0,8],[0,8],"k--",lw=.8); ax.set_xlim(0,8); ax.set_ylim(0,8); ax.set_xlabel("ET0,PM (mm d$^{-1}$)"); ax.set_ylabel("ET0 consola (mm d$^{-1}$)")
ax.set_ylim(0,9.2); ax.legend(frameon=False,fontsize=6,loc="upper left",handletextpad=0.1,borderpad=0.1); ax.set_title("(f) ET0 consola vs ET0,PM")
fig.suptitle("Resumen estadístico de los datos originales: La Yarada (2005–2020) y Pichones (2019–2025)",fontsize=10,fontweight="bold",y=.995)
fig.savefig(FIG/"F10_estadistica_resumen.png",dpi=600,facecolor="white"); print("OK")
