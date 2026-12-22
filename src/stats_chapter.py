#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Autor: Dr. Edwin M. Pino Vargas (UNJBG, Tacna, Peru)
       ORCID 0000-0001-7432-4364 | epinov@unjbg.edu.pe

Capitulo de analisis estadistico de los datos originales (series diarias) de las
estaciones La Yarada y Pichones. Metodologia equivalente al informe estadistico
del autor: control de calidad, estadistica descriptiva, valores atipicos
(Tukey, MAD, ESD generalizado), ajuste de 9 distribuciones (ML, AIC, KS),
normalidad, homogeneidad (Pettitt, SNHT, Buishand, von Neumann con p-valores
Monte Carlo), tendencias (Mann-Kendall estacional de Hirsch, correccion de
Hamed-Rao, pendiente de Sen), correlaciones, climatologia mensual.
Salidas: outputs/stats_chapter.json y figures/F10_estadistica_*.png
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PROC, OUT, FIG = ROOT / "data" / "processed", ROOT / "outputs", ROOT / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
rng = np.random.default_rng(20250101)

ST = {"Y": ("La Yarada", "daily_yarada.csv"), "P": ("Pichones", "daily_pichones.csv")}
VARS = {"T": "T media (°C)", "Tmax": "T máx (°C)", "Tmin": "T mín (°C)", "RH": "HR (%)",
        "u": "Viento u (m/s)", "Rs": "Rs (MJ/m²/d)", "vpd": "DPV (kPa)", "ETd": "ET Davis (mm/d)",
        "ETpm": "ET0 PM-FAO56 (mm/d)"}
LIM = {"T": (-5, 45), "Tmax": (-5, 50), "Tmin": (-10, 40), "RH": (0, 100), "u": (0, 40), "Rs": (0, 45),
       "vpd": (0, 8), "ETd": (0, 15), "ETpm": (0, 15)}


def load(k):
    d = pd.read_csv(PROC / ST[k][1], parse_dates=["d"])
    return d.set_index("d").sort_index()


# ------------------------------------------------------------------ utilidades
def dist_fits(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    pos = x.min() > 0
    cands = {"Normal": st.norm, "Skew-normal": st.skewnorm, "GEV": st.genextreme, "Gumbel máx": st.gumbel_r,
             "Gumbel mín": st.gumbel_l, "Logística": st.logistic}
    if pos:
        cands.update({"Lognormal": st.lognorm, "Gamma": st.gamma, "Weibull": st.weibull_min})
    res = []
    for nm, d in cands.items():
        try:
            p = d.fit(x)
            ll = np.sum(d.logpdf(x, *p))
            if not np.isfinite(ll):
                continue
            k = len(p)
            ks = st.kstest(x, d.cdf, args=p)
            res.append(dict(dist=nm, aic=float(2 * k - 2 * ll), ks_D=float(ks.statistic), ks_p=float(ks.pvalue)))
        except Exception:
            pass
    res.sort(key=lambda r: r["aic"])
    return res


def normality(x):
    x = np.asarray(x, float)
    xs = rng.choice(x, 5000, replace=False) if len(x) > 5000 else x
    return dict(shapiro_p=float(st.shapiro(xs).pvalue), dagostino_p=float(st.normaltest(x).pvalue),
                jb_p=float(st.jarque_bera(x).pvalue), skew=float(st.skew(x)), kurt=float(st.kurtosis(x)))


def outliers(s):
    x = s.dropna()
    q1, q3 = x.quantile([.25, .75])
    i = q3 - q1
    t15 = ((x < q1 - 1.5 * i) | (x > q3 + 1.5 * i)).sum()
    t30 = ((x < q1 - 3 * i) | (x > q3 + 3 * i)).sum()
    med = x.median()
    mad = (x - med).abs().median()
    mz = 0.6745 * (x - med) / (mad if mad > 0 else np.nan)
    madn = int((mz.abs() > 3.5).sum())
    # ESD generalizado sobre anomalias respecto a la media mensual (alpha 0.05)
    an = (x - x.groupby(x.index.month).transform("mean")).values
    esd = gen_esd(an, max_out=max(10, int(0.01 * len(an))))
    return dict(n=int(len(x)), tukey15=int(t15), tukey30=int(t30), mad35=madn, esd=int(esd))


def gen_esd(x, max_out=20, alpha=0.05):
    x = np.asarray(x, float).copy()
    n = len(x)
    idx = np.arange(n)
    R, lam = [], []
    for i in range(1, max_out + 1):
        if len(x) < 3:
            break
        z = np.abs(x - x.mean()) / x.std(ddof=1)
        j = int(np.argmax(z))
        R.append(z[j])
        nn = n - i + 1
        p = 1 - alpha / (2 * nn)
        t = st.t.ppf(p, nn - 2)
        lam.append((nn - 1) * t / np.sqrt((nn - 2 + t ** 2) * nn))
        x = np.delete(x, j)
    k = 0
    for i, (r, l) in enumerate(zip(R, lam), 1):
        if r > l:
            k = i
    return k


def pettitt(x):
    n = len(x)
    r = st.rankdata(x)
    U = np.array([2 * r[:k + 1].sum() - (k + 1) * (n + 1) for k in range(n)])
    K = np.abs(U).max()
    return float(K), int(np.argmax(np.abs(U)))


def snht(x):
    z = (x - x.mean()) / x.std(ddof=1)
    n = len(x)
    T = [(k * z[:k].mean() ** 2 + (n - k) * z[k:].mean() ** 2) for k in range(1, n)]
    return float(max(T)), int(np.argmax(T)) + 1


def buishand(x):
    S = np.cumsum(x - x.mean())
    return float((S.max() - S.min()) / x.std(ddof=1) / np.sqrt(len(x)))


def vonneumann(x):
    return float(np.sum(np.diff(x) ** 2) / np.sum((x - x.mean()) ** 2))


def mc_homog(x, nsim=2000):
    """p-valores Monte Carlo con ruido AR(1) de igual autocorrelacion que la serie."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    r1 = np.clip(np.corrcoef(x[:-1], x[1:])[0, 1], -0.95, 0.95)
    obs = dict(pettitt=pettitt(x)[0], snht=snht(x)[0], buishand=buishand(x), vn=vonneumann(x))
    sims = {k: [] for k in obs}
    for _ in range(nsim):
        e = rng.standard_normal(n)
        y = np.empty(n)
        y[0] = e[0]
        for i in range(1, n):
            y[i] = r1 * y[i - 1] + np.sqrt(1 - r1 ** 2) * e[i]
        sims["pettitt"].append(pettitt(y)[0])
        sims["snht"].append(snht(y)[0])
        sims["buishand"].append(buishand(y))
        sims["vn"].append(vonneumann(y))
    p = {k: float(np.mean(np.array(sims[k]) >= obs[k])) if k != "vn" else float(np.mean(np.array(sims[k]) <= obs[k]))
         for k in obs}
    return dict(r1=float(r1), stat=obs, p=p, pettitt_idx=pettitt(x)[1], snht_idx=snht(x)[1])


def sen_slope(y):
    n = len(y)
    return float(np.median([(y[j] - y[i]) / (j - i) for i in range(n - 1) for j in range(i + 1, n)
                            if np.isfinite(y[i]) and np.isfinite(y[j])]))


def mk_stat(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    s = sum(np.sign(x[j] - x[i]) for i in range(n - 1) for j in range(i + 1, n))
    return s, n


def seasonal_mk(m):
    """m: serie mensual con indice datetime. Mann-Kendall estacional (Hirsch) con
    correccion de varianza de Hamed-Rao sobre los residuos (Sen) de cada mes."""
    S, V = 0.0, 0.0
    slopes = []
    for mo in range(1, 13):
        v = m[m.index.month == mo].dropna()
        if len(v) < 4:
            continue
        s, n = mk_stat(v.values)
        tie = pd.Series(v.values).value_counts()
        var = (n * (n - 1) * (2 * n + 5) - np.sum(tie * (tie - 1) * (2 * tie + 5))) / 18
        S += s
        V += var
        slopes += [(v.values[j] - v.values[i]) / (v.index[j].year - v.index[i].year)
                   for i in range(len(v) - 1) for j in range(i + 1, len(v)) if v.index[j].year != v.index[i].year]
    # factor Hamed-Rao con autocorrelacion de la serie desestacionalizada
    an = (m - m.groupby(m.index.month).transform("mean")).dropna()
    nn = len(an)
    acf = [np.corrcoef(an.values[:-k], an.values[k:])[0, 1] for k in range(1, min(13, nn // 3))]
    lim = 1.96 / np.sqrt(nn)
    corr = 1 + 2 / (nn * (nn - 1) * (nn - 2)) * sum((nn - k) * (nn - k - 1) * (nn - k - 2) * r
                                                    for k, r in enumerate(acf, 1) if abs(r) > lim)
    corr = max(corr, 1.0)
    z = (S - np.sign(S)) / np.sqrt(V) if S != 0 else 0.0
    zc = (S - np.sign(S)) / np.sqrt(V * corr) if S != 0 else 0.0
    return dict(S=float(S), z=float(z), p=float(2 * (1 - st.norm.cdf(abs(z)))),
                z_hr=float(zc), p_hr=float(2 * (1 - st.norm.cdf(abs(zc)))), corr=float(corr),
                sen_per_year=float(np.median(slopes)) if slopes else float("nan"))


# ------------------------------------------------------------------ analisis
def main():
    R = {}
    D = {k: load(k) for k in ST}
    for k, d in D.items():
        r = {}
        # --- cobertura y QC fisico
        full = pd.date_range(d.index.min(), d.index.max(), freq="D")
        r["periodo"] = [str(d.index.min().date()), str(d.index.max().date())]
        r["n_dias"] = int(len(d))
        r["n_esperados"] = int(len(full))
        r["completitud_pct"] = float(100 * len(d) / len(full))
        qc = {}
        for v, (lo, hi) in LIM.items():
            if v in d:
                qc[v] = int(((d[v] < lo) | (d[v] > hi)).sum())
        qc["Tmax<Tmin"] = int((d["Tmax"] < d["Tmin"]).sum())
        r["qc_fuera_rango"] = qc
        # huecos mensuales
        mc = d["T"].resample("MS").count()
        dim = d["T"].resample("MS").size()
        r["meses_validos_80pct"] = int((mc / mc.index.days_in_month >= 0.8).sum())
        r["meses_total"] = int(len(mc))
        # --- descriptiva
        desc = {}
        for v in VARS:
            x = d[v].dropna()
            desc[v] = dict(n=int(len(x)), mean=float(x.mean()), sd=float(x.std()), cv=float(x.std() / x.mean() * 100) if x.mean() else None,
                           min=float(x.min()), p5=float(x.quantile(.05)), p25=float(x.quantile(.25)),
                           median=float(x.median()), p75=float(x.quantile(.75)), p95=float(x.quantile(.95)),
                           max=float(x.max()), skew=float(st.skew(x)), kurt=float(st.kurtosis(x)))
        r["descriptiva"] = desc
        # --- atipicos
        r["atipicos"] = {v: outliers(d[v]) for v in VARS}
        # --- distribuciones y normalidad
        r["distribuciones"] = {v: dist_fits(d[v].dropna()) for v in ["T", "RH", "u", "Rs", "ETpm"]}
        r["normalidad"] = {v: normality(d[v].dropna().values) for v in ["T", "RH", "u", "Rs", "ETpm"]}
        # --- mensual
        mth = d[["T", "RH", "u", "Rs", "ETd", "ETpm"]].resample("MS").mean()
        mth = mth[(mc / mc.index.days_in_month) >= 0.8]
        r["n_meses_analisis"] = int(len(mth))
        # --- homogeneidad
        r["homogeneidad"] = {}
        for v in ["T", "RH", "Rs", "ETpm"]:
            an = (mth[v] - mth[v].groupby(mth.index.month).transform("mean")).dropna()
            h = mc_homog(an.values, 2000)
            h["fecha_pettitt"] = str(an.index[h["pettitt_idx"]].date())
            h["fecha_snht"] = str(an.index[min(h["snht_idx"], len(an) - 1)].date())
            n_rej = sum(p < 0.05 for p in h["p"].values())
            h["clase"] = "A (útil)" if n_rej <= 1 else ("B (dudosa)" if n_rej == 2 else "C (sospechosa)")
            r["homogeneidad"][v] = h
        # --- tendencias
        r["tendencias"] = {}
        for v in ["T", "RH", "u", "Rs", "ETd", "ETpm"]:
            t = seasonal_mk(mth[v])
            yrs = (mth.index - mth.index[0]).days / 365.25
            ok = mth[v].notna()
            lr = st.linregress(yrs[ok], mth[v][ok])
            t["ols_per_year"] = float(lr.slope)
            t["ols_p"] = float(lr.pvalue)
            t["significativa"] = bool(t["p_hr"] < 0.05 and lr.pvalue < 0.05)
            r["tendencias"][v] = t
        # --- correlaciones
        cm = d[["T", "RH", "u", "Rs", "vpd", "ETd", "ETpm"]].corr(method="spearman")
        r["spearman"] = cm.round(3).to_dict()
        # --- climatologia mensual
        clim = d[["T", "Tmax", "Tmin", "RH", "u", "Rs", "ETd", "ETpm"]].groupby(d.index.month).mean()
        r["climatologia"] = clim.round(3).to_dict()
        # --- acuerdo ETd vs ETpm
        x = d[["ETd", "ETpm"]].dropna()
        r["ETd_vs_ETpm"] = dict(n=int(len(x)), r=float(np.corrcoef(x.ETd, x.ETpm)[0, 1]),
                                rmse=float(np.sqrt(((x.ETd - x.ETpm) ** 2).mean())),
                                bias=float((x.ETd - x.ETpm).mean()))
        R[k] = r
    # --- comparacion entre estaciones (periodo comun)
    a, b = D["Y"], D["P"]
    ov = a.index.intersection(b.index)
    cmp = {"n_dias_comunes": int(len(ov))}
    if len(ov) > 30:
        cmp["periodo_comun"] = [str(ov.min().date()), str(ov.max().date())]
        for v in ["T", "RH", "u", "Rs", "ETpm"]:
            x, y = a.loc[ov, v], b.loc[ov, v]
            ok = x.notna() & y.notna()
            w = st.wilcoxon(x[ok], y[ok])
            cmp[v] = dict(mean_Y=float(x[ok].mean()), mean_P=float(y[ok].mean()),
                          r=float(np.corrcoef(x[ok], y[ok])[0, 1]), wilcoxon_p=float(w.pvalue))
    # Mann-Whitney sobre todo el registro por mes de anio
    R["comparacion"] = cmp
    json.dump(R, open(OUT / "stats_chapter.json", "w"), indent=1, ensure_ascii=False)
    figures(D)
    print("OK stats_chapter.json")


def figures(D):
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    col = {"Y": "#b3261e", "P": "#0b5394"}
    # F10a: climatologia mensual
    fig, ax = plt.subplots(2, 3, figsize=(10, 5.2), dpi=600)
    for a_, (v, lab) in zip(ax.ravel(), [("T", "T media (°C)"), ("RH", "HR (%)"), ("u", "Viento (m/s)"),
                                          ("Rs", "Rs (MJ/m²/d)"), ("ETpm", "ET0 PM (mm/d)"), ("ETd", "ET Davis (mm/d)")]):
        for k, d in D.items():
            g = d[v].groupby(d.index.month)
            m, sd = g.mean(), g.std()
            a_.plot(m.index, m, color=col[k], marker="o", ms=3, label=ST[k][0])
            a_.fill_between(m.index, m - sd, m + sd, color=col[k], alpha=0.12, lw=0)
        a_.set_xticks(range(1, 13))
        a_.set_xticklabels(list("ENEFMAMJJASOND"[:0]) or ["E", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
        a_.set_ylabel(lab)
        a_.grid(alpha=.25)
    ax[0, 0].legend(frameon=False)
    fig.suptitle("Climatología mensual (media ± 1 DE de los valores diarios)", fontsize=9, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "F10_estadistica_climatologia.png", dpi=600)
    plt.close(fig)
    # F10b: histogramas + mejor ajuste ET0
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2), dpi=600)
    for a_, k in zip(ax, D):
        x = D[k]["ETpm"].dropna()
        a_.hist(x, bins=40, density=True, color=col[k], alpha=.35)
        best = dist_fits(x)[0]["dist"]
        m = {"Normal": st.norm, "Skew-normal": st.skewnorm, "GEV": st.genextreme, "Gumbel máx": st.gumbel_r,
             "Gumbel mín": st.gumbel_l, "Logística": st.logistic, "Lognormal": st.lognorm, "Gamma": st.gamma,
             "Weibull": st.weibull_min}[best]
        xs = np.linspace(x.min(), x.max(), 300)
        a_.plot(xs, m.pdf(xs, *m.fit(x)), color="k", lw=1.2, label=f"Mejor AIC: {best}")
        a_.set_title(ST[k][0], fontsize=8)
        a_.set_xlabel("ET0 PM-FAO56 (mm/d)")
        a_.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "F10_estadistica_distribucion.png", dpi=600)
    plt.close(fig)
    # F10c: series mensuales de anomalias con tendencia de Sen
    fig, ax = plt.subplots(2, 2, figsize=(10, 5), dpi=600)
    for a_, v in zip(ax.ravel(), ["T", "RH", "Rs", "ETpm"]):
        for k, d in D.items():
            m = d[v].resample("MS").mean()
            n = d["T"].resample("MS").count()
            m = m[n / n.index.days_in_month >= .8]
            an = m - m.groupby(m.index.month).transform("mean")
            a_.plot(an.index, an, color=col[k], lw=.8, label=ST[k][0])
            a_.plot(an.index, an.rolling(12, center=True, min_periods=8).mean(), color=col[k], lw=2, alpha=.5)
        a_.axhline(0, color="k", lw=.5)
        a_.set_ylabel({"T":"Anomalía de T (°C)","RH":"Anomalía de HR (puntos %)","Rs":"Anomalía de Rs (MJ m$^{-2}$ d$^{-1}$)","ETpm":"Anomalía de ET$_{0,PM}$ (mm d$^{-1}$)"}[v], fontsize=8)
        a_.tick_params(labelsize=8)
        a_.grid(alpha=.25)
    ax[0, 0].legend(frameon=False)
    fig.suptitle("Anomalías mensuales y media móvil de 12 meses", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "F10_estadistica_anomalias.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
