#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Autor: Dr. Edwin M. Pino Vargas (UNJBG, Tacna, Peru)
       ORCID 0000-0001-7432-4364 | epinov@unjbg.edu.pe

Contraste externo de los modelos M1, M2 y M3 con la informacion publicada en
  * Machaca-Pillaca et al. (2022), IDESIA 40(2):55-65 (METRIC con dron, olivar
    de La Yarada; vuelos 7-ago-2019 y 6-mar-2020).
  * Huanuqueno-Murillo et al. (2025), Agriculture 15(23):2423 (METRIC Landsat 8/9,
    AquaCrop y FAO-56 en un olivar de La Yarada-Los Palos; 16 escenas 2021-2024).

Alcance y limites (se declaran en el manuscrito):
  - METRIC escala la ET con una ET de referencia; por eso la comparacion limpia
    es la ET0 implicita (ETc/ETrF) frente a la ET0 de cada modelo, y no la ETa.
  - De Huanuqueno-Murillo et al. (2025) solo se dispone de estadisticos por
    temporada (Kc mensual FAO-56, sesgo FAO-56 vs METRIC, medianas de ETa); por
    ello se comprueba la coherencia de ETc = Kc x ET0(modelo) con esos valores.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PROC, OUT, FIG = ROOT / "data" / "processed", ROOT / "outputs", ROOT / "figures"

KC = {1: .65, 2: .66, 3: .62, 4: .58, 5: .54, 6: .48, 7: .47, 8: .48, 9: .52, 10: .62, 11: .80, 12: .64}
# METRIC ETc y ETrF (sin estres) de Machaca-Pillaca et al. (2022), Tabla 4 y texto
MACHACA = {"2019-08-07": dict(ETc=2.94, ETrF=1.23, ETc_estres=2.87, ETrF_estres=1.20),
           "2020-03-06": dict(ETc=4.53, ETrF=1.13, ETc_estres=4.02, ETrF_estres=1.00)}
SCENES = {"2021-22": ["2021-11-11", "2021-12-04", "2022-03-02", "2022-03-18", "2022-04-03", "2022-04-19",
                      "2022-04-27", "2022-05-05"],
          "2023-24": ["2023-10-15", "2024-01-11", "2024-01-27", "2024-02-04", "2024-02-20", "2024-03-03",
                      "2024-04-16", "2024-04-24"]}
# Huanuqueno-Murillo et al. (2025): FAO-56 por debajo de METRIC (mm/d) y medianas ROI de METRIC
OFFSET = {"2021-22": 0.81, "2023-24": 0.56}
MED = {"2021-22": (3.0, 3.8), "2023-24": (2.5, 4.5)}
FEAT = {"M1": ["HS"], "M2": ["WRs", "RH", "RaT"], "M3": ["WRs", "RH", "RaT", "sqrtu_vpd"]}


def load(f):
    d = pd.read_csv(PROC / f, parse_dates=["d"]).set_index("d")
    d["dT"] = (d.Tmax - d.Tmin).clip(lower=0.5)
    d["HS"] = 0.408 * d.Ra * (d["T"] + 17.8) * np.sqrt(d.dT)
    d["WRs"] = d.W * d.Rs
    d["RaT"] = d.Ra * d["T"]
    d["sqrtu_vpd"] = np.sqrt(d.u2) * d.vpd
    return d


def fit_models(d):
    co = {}
    for m, cols in FEAT.items():
        A = np.column_stack([np.ones(len(d))] + [d[c] for c in cols])
        b = np.linalg.lstsq(A, d.ETpm.values, rcond=None)[0]
        co[m] = (cols, b)
    return co


def predict(co, d):
    out = {}
    for m, (cols, b) in co.items():
        A = np.column_stack([np.ones(len(d))] + [d[c] for c in cols])
        out[m] = A @ b
    return pd.DataFrame(out, index=d.index)


def near(d, dt, tol=3):
    t = pd.Timestamp(dt)
    if t in d.index:
        return t, 0
    c = d.index[(abs((d.index - t).days) <= tol)]
    if len(c) == 0:
        return None, None
    j = c[np.argmin(abs((c - t).days))]
    return j, int((j - t).days)


def main():
    Y, P = load("daily_yarada.csv"), load("daily_pichones.csv")
    coY, coP = fit_models(Y), fit_models(P)
    pY, pP = predict(coY, Y), predict(coP, P)
    R = {}
    # ---------------- A. Machaca-Pillaca et al. (2022): ET0 implicita
    A = []
    for dt, v in MACHACA.items():
        j, lag = near(Y, dt)
        eto_imp = v["ETc"] / v["ETrF"]
        row = dict(fecha=dt, fecha_estacion=str(j.date()) if j is not None else None, desfase_dias=lag,
                   ETc_METRIC=v["ETc"], ETrF=v["ETrF"], ET0_implicita=round(eto_imp, 2))
        if j is not None:
            row.update(ETpm=float(Y.loc[j, "ETpm"]), ETd=float(Y.loc[j, "ETd"]),
                       **{m: float(pY.loc[j, m]) for m in FEAT})
            # ventana +-3 d para amortiguar el ruido diario
            w = Y.loc[j - pd.Timedelta(days=3): j + pd.Timedelta(days=3)]
            row["ETpm_ventana7d"] = float(w.ETpm.mean())
            row["ETc_estacion"] = float(Y.loc[j, "ETpm"]) * v["ETrF"]
        A.append(row)
    R["machaca2022"] = A
    # ---------------- B. Huanuqueno-Murillo et al. (2025): coherencia con FAO-56 y METRIC
    B = {}
    for ss, dates in SCENES.items():
        rows = []
        for dt in dates:
            t = pd.Timestamp(dt)
            if t not in P.index:
                continue
            kc = KC[t.month]
            rows.append(dict(fecha=dt, Kc=kc, ETpm=float(P.loc[t, "ETpm"]), ETd=float(P.loc[t, "ETd"]),
                             **{m: float(pP.loc[t, m]) for m in FEAT}))
        df = pd.DataFrame(rows)
        if df.empty:
            continue
        s = dict(n_escenas_con_dato=int(len(df)))
        for c in ["ETpm", "ETd"] + list(FEAT):
            s[f"ETc_FAO56_{c}"] = float((df.Kc * df[c]).mean())
        s["ETc_FAO56_reportado_menos_METRIC"] = OFFSET[ss]
        # METRIC esperado = ETc_FAO56 + sesgo reportado
        s["METRIC_esperado_con_ETpm"] = s["ETc_FAO56_ETpm"] + OFFSET[ss]
        s["METRIC_esperado_con_M3"] = s["ETc_FAO56_M3"] + OFFSET[ss]
        s["mediana_METRIC_reportada"] = list(MED[ss])
        s["dentro_rango_ETpm"] = bool(MED[ss][0] <= s["METRIC_esperado_con_ETpm"] <= MED[ss][1])
        s["dentro_rango_M3"] = bool(MED[ss][0] <= s["METRIC_esperado_con_M3"] <= MED[ss][1])
        s["tabla"] = rows
        B[ss] = s
    R["huanuqueno2025"] = B
    # ---------------- C. coherencia climatologica Yarada (2005-2020) en los meses de las escenas
    C = {}
    for ss, dates in SCENES.items():
        ms = sorted({pd.Timestamp(x).month for x in dates})
        sub = Y[Y.index.month.isin(ms)]
        C[ss] = dict(meses=ms, ETpm_media=float(sub.ETpm.mean()),
                     ETc_Kc_ETpm=float(np.mean([KC[m] * Y[Y.index.month == m].ETpm.mean() for m in ms])),
                     **{f"ETc_Kc_{m}": float(np.mean([KC[k] * pY[pY.index.month == k][m].mean() for k in ms]))
                        for m in FEAT})
    R["climatologia_yarada"] = C
    # sesgo global de cada modelo contra ETpm (entrenamiento) para contexto
    R["sesgo_entrenamiento"] = {s: {m: float((p[m] - d.ETpm).mean()) for m in FEAT}
                                for s, d, p in [("Y", Y, pY), ("P", P, pP)]}
    json.dump(R, open(OUT / "validation_external.json", "w"), indent=1, ensure_ascii=False)
    figure(R)
    print(json.dumps({k: R[k] for k in ["machaca2022"]}, indent=1)[:2500])
    for ss, s in B.items():
        print(ss, {k: round(v, 2) if isinstance(v, float) else v for k, v in s.items() if k != "tabla"})
    print(C)


def figure(R):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(2, 1, figsize=(6.3, 6.4), dpi=600)
    a = ax[0]
    labs = ["Invierno\n7-ago-2019", "Verano\n6-mar-2020"]
    x = np.arange(2)
    keys = [("ET0_implicita", "ET$_0$ implícita en METRIC (ETc/ETrF)", "#444"), ("ETpm", "FAO-56 PM (estación)", "#b3261e"),
            ("M1", "M1", "#8e6bbf"), ("M2", "M2", "#2e8b57"), ("M3", "M3", "#0b5394")]
    w = 0.16
    for i, (k, lab, c) in enumerate(keys):
        a.bar(x + (i - 2) * w, [r.get(k, np.nan) for r in R["machaca2022"]], w, color=c, label=lab)
    a.set_xticks(x)
    a.set_xticklabels(labs)
    a.set_ylabel("ET$_0$ (mm d$^{-1}$)")
    a.set_title("(a) Machaca-Pillaca et al. (2022)", fontsize=9, fontweight="bold", loc="left")
    a.legend(frameon=False, fontsize=8, loc="upper left")
    b = ax[1]
    ss = [s for s in R["huanuqueno2025"]]
    xs = np.arange(len(ss))
    series = [("METRIC_esperado_con_ETpm", "FAO-56 (ET$_{0,PM}$) + sesgo", "#b3261e"),
              ("METRIC_esperado_con_M3", "FAO-56 (M3) + sesgo", "#0b5394")]
    for i, (k, lab, c) in enumerate(series):
        b.bar(xs + (i - .5) * .3, [R["huanuqueno2025"][s][k] for s in ss], .3, color=c, label=lab)
    for i, s in enumerate(ss):
        lo, hi = R["huanuqueno2025"][s]["mediana_METRIC_reportada"]
        b.plot([i - .4, i + .4], [lo, lo], color="k", lw=1)
        b.plot([i - .4, i + .4], [hi, hi], color="k", lw=1)
        b.plot([i, i], [lo, hi], color="k", lw=1)
    b.plot([], [], color="k", label="Rango de medianas METRIC reportado")
    b.set_xticks(xs)
    b.set_xticklabels(ss)
    b.set_ylabel("ETc (mm d$^{-1}$)")
    b.set_ylim(0, 6.2)
    b.set_title("(b) Huanuqueño-Murillo et al. (2025)", fontsize=9, fontweight="bold", loc="left")
    b.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "F11_validacion_externa.png", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
