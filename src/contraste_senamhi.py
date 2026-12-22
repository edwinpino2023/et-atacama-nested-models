# Contraste de Pichones con la estacion MAP Jorge Basadre del SENAMHI (000901)
# Uso: python src/contraste_senamhi.py data/raw/SENAMHI_Yarada_Basadre_2017_2026.csv
import sys, numpy as np, pandas as pd
from pathlib import Path
s = pd.read_csv(sys.argv[1], encoding="utf-8-sig", dtype={"estacion": str}, parse_dates=["fecha"])
s = s[s.estacion.str.zfill(6) == "000901"].set_index("fecha")
p = pd.read_csv(Path("data/processed/daily_pichones.csv"), parse_dates=["d"]).set_index("d")
j = p.join(s[["Tmax", "Tmin"]].rename(columns={"Tmax": "tx", "Tmin": "tn"}), how="inner")
for a, b in (("Tmax", "tx"), ("Tmin", "tn")):
    x = j[[a, b]].dropna(); e = x[a] - x[b]
    print(a, "n=%d r=%.4f MAE=%.3f sesgo=%.3f" % (len(x), x[a].corr(x[b]), e.abs().mean(), e.mean()),
          x.index.min().date(), x.index.max().date())
def m1(T, tx, tn): return 0.027 + 0.00225 * 0.408 * j.Ra * (T + 17.8) * np.sqrt(tx - tn)
x = pd.DataFrame({"sen": m1((j.tx + j.tn) / 2, j.tx, j.tn), "est": m1(j["T"], j.Tmax, j.Tmin),
                  "ref": j.ETd, "pm": j.ETpm}).dropna()
for k in ("sen", "est"):
    e = x[k] - x.ref
    print("M1", k, "n=%d RMSE=%.3f sesgo=%.3f" % (len(x), np.sqrt((e**2).mean()), e.mean()))
