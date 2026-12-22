#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Autor: Edwin Pino-Vargas (UNJBG, Tacna, Peru)
       ORCID 0000-0001-7432-4364 | epinov@unjbg.edu.pe

Figura 1 del articulo: mapa de ubicacion en UTM 19S (WGS84) con localizadores
de Peru en Sudamerica y de Tacna en Peru.

Datos (data/geo): Natural Earth (dominio publico) y (c) colaboradores de
OpenStreetMap (ODbL). Coordenadas de las estaciones aproximadas.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
GEO = ROOT / "data" / "geo"
OUT = ROOT / "figures" / "Articulo_Fig1.png"

# (lon, lat, altitud m). Aproximadas: CONFIRMAR con GPS.
ST = {"La Yarada": (-70.400, -18.259, 40), "Pichones": (-70.251, -18.027, 550)}

SEA, LAND, CHILE, PERU, HI = "#d8e8f4", "#f2ecdc", "#e6e1d3", "#e3d3a8", "#c0504d"
FARM, EDGE, ROAD = "#79a757", "#7b6f57", "#8c5a2b"


def ring(text):
    return [tuple(map(float, p.split(","))) for p in text.split()]


def main(font=None, out=OUT):
    if font is None:
        names = {f.name for f in fm.fontManager.ttflist}
        font = "Verdana" if "Verdana" in names else "DejaVu Sans"
    osm = json.loads((GEO / "local_osm.json").read_text(encoding="utf-8"))
    sam = json.loads((GEO / "south_america_ne50m.json").read_text(encoding="utf-8"))
    sam = {k: v for k, v in sam.items() if not k.startswith("_")}
    dep = json.loads((GEO / "peru_departamentos_sur.json").read_text(encoding="utf-8"))

    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32719", always_xy=True)

    def u1(lon, lat):
        return to_utm.transform(lon, lat)

    def utm(pts):
        a = np.array(pts, float)
        x, y = to_utm.transform(a[:, 0], a[:, 1])
        return np.c_[x, y]

    east = {k: u1(v[0], v[1]) for k, v in ST.items()}
    dist = np.hypot(*np.subtract(east["La Yarada"], east["Pichones"])) / 1000

    with plt.rc_context({"font.family": font, "font.size": 8}):
        x0, x1, y0, y1 = 300000, 385000, 7949000, 8025000
        fig = plt.figure(figsize=(6.3, 5.8))
        w = 0.875
        ax = fig.add_axes([0.11, 0.09, w, w * 6.3 / 5.8 * (y1 - y0) / (x1 - x0)])
        ax.set_facecolor(LAND)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal", adjustable="datalim")

        # mar, Chile y limite internacional (aproximado)
        coast = ring(osm["coast"][0])
        cu = utm(coast)
        sea = np.vstack([cu, [cu[-1, 0], y0 - 20000], [x0 - 20000, y0 - 20000], [x0 - 20000, cu[0, 1]]])
        ax.add_patch(Polygon(sea, fc=SEA, ec="none", zorder=1.5))
        ax.plot(*cu.T, color="#4f7fa0", lw=0.9, zorder=4)
        border = [(-70.378, -18.350), (-70.20, -18.30), (-70.05, -18.26), (-69.95, -18.22)]
        i0 = min(range(len(coast)), key=lambda i: abs(coast[i][1] + 18.350))
        south, bu = utm(coast[i0:]), utm(border)
        chile = np.vstack([bu[0], south, [south[-1, 0], y0 - 20000], [x1 + 20000, y0 - 20000],
                           [x1 + 20000, bu[-1, 1]], bu[::-1][:-1]])
        ax.add_patch(Polygon(chile, fc=CHILE, ec="none", zorder=1.8))
        ax.plot(*bu.T, color="#333", lw=1.0, ls=(0, (5, 2, 1, 2)), zorder=6)

        halo = [pe.withStroke(linewidth=2.2, foreground="white")]
        ax.text(*u1(-70.165, -18.262), "PERÚ", fontsize=8, fontweight="bold", color="#5b4a1e",
                zorder=7, va="bottom", ha="center", path_effects=halo)
        ax.text(*u1(-70.175, -18.325), "CHILE", fontsize=8, fontweight="bold", color="#555",
                zorder=7, va="top", ha="center")

        for r in osm["farm"]:
            ax.add_patch(Polygon(utm(ring(r)), fc=FARM, ec="#4c7a33", lw=0.25, zorder=3))
        for road in osm["roads"]:
            ax.plot(*utm(ring(road["g"])).T, color=ROAD, lw=0.9, zorder=5, solid_capstyle="round")

        places = {p[0]: p for p in osm["places"]}
        offsets = {"Tacna": (1300, -2600, "left"), "Arica": (-1200, 300, "right"),
                   "Los Palos": (-900, -2000, "right"), "Boca del Rio": (1200, 900, "left"),
                   "Calana": (900, -200, "left"), "Pachia": (-900, 500, "right"),
                   "Magollo": (-900, 0, "right")}
        labels = {"Boca del Rio": "Boca del Río", "Pachia": "Pachía"}
        for name, (dx, dy, ha) in offsets.items():
            p = places.get(name)
            if not p:
                continue
            px, py = u1(p[2], p[3])
            city = p[1] == "city"
            ax.plot(px, py, marker="s" if city else "o", ms=4 if city else 2.6,
                    mfc="#222", mec="w", mew=0.5, zorder=8)
            ax.text(px + dx, py + dy, labels.get(name, name), fontsize=8 if city else 7,
                    fontweight="bold" if city else "normal", ha=ha, va="center",
                    zorder=9, path_effects=halo)

        ax.text(*u1(-70.44, -18.140), "Irrigación La Yarada", fontsize=9, fontweight="bold",
                style="italic", color="#24480f", ha="center", zorder=9, path_effects=halo)
        ax.text(313000, 7990500, "Océano Pacífico", fontsize=9, style="italic", color="#2f5d7e",
                ha="center", rotation=-33, zorder=7)

        ax.plot(*np.array([east["La Yarada"], east["Pichones"]]).T, color="#222", lw=0.8,
                ls=(0, (3, 2)), zorder=10)
        mx, my = np.mean([east["La Yarada"], east["Pichones"]], axis=0)
        ax.text(mx + 1000, my + 200, f"{dist:.0f} km", fontsize=7, zorder=12, path_effects=halo)

        stations = {"La Yarada": ("#b3261e", "o", (322000, 7980000)),
                    "Pichones": ("#0b5394", "^", (346000, 8014000))}
        for k, (c, mk, xyt) in stations.items():
            ax.plot(*east[k], marker=mk, ms=9, mfc=c, mec="w", mew=1.1, zorder=11, ls="none")
            ax.annotate(f"Estación {k} ({ST[k][2]} m)", xy=east[k], xytext=xyt, fontsize=8,
                        fontweight="bold", color=c, ha="center", va="center", zorder=12,
                        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=c, lw=0.8),
                        arrowprops=dict(arrowstyle="-", color=c, lw=0.8))

        # cuadricula UTM
        fmt = FuncFormatter(lambda v, p: f"{int(v):,}".replace(",", " "))
        ax.xaxis.set_major_locator(FixedLocator(range(300000, 385001, 20000)))
        ax.yaxis.set_major_locator(FixedLocator(range(7960000, 8025001, 20000)))
        ax.xaxis.set_major_formatter(fmt)
        ax.yaxis.set_major_formatter(fmt)
        ax.tick_params(direction="out", top=True, right=True, labelsize=7, length=3)
        plt.setp(ax.get_yticklabels(), rotation=90, va="center")
        ax.grid(True, color="#8d9aa6", lw=0.35, ls=(0, (2, 3)), zorder=1)
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_linewidth(0.9)
        ax.set_xlabel("Este (m) — UTM zona 19S, WGS84", fontsize=8)
        ax.set_ylabel("Norte (m)", fontsize=8)

        # escala y norte
        sx, sy = 370000, 7951500
        for i in range(2):
            ax.add_patch(Rectangle((sx + i * 5000, sy), 5000, 700, fc="k" if i == 0 else "w",
                                   ec="k", lw=0.7, zorder=13))
        for v, t in [(0, "0"), (5000, "5"), (10000, "10 km")]:
            ax.text(sx + v, sy + 1200, t, fontsize=7, ha="center", va="bottom", zorder=13)
        ax.add_patch(FancyArrowPatch((379000, 7955500), (379000, 7961000), arrowstyle="-|>",
                                     mutation_scale=11, lw=1.2, color="k", zorder=13))
        ax.text(379000, 7961300, "N", ha="center", va="bottom", fontsize=9, fontweight="bold", zorder=13)

        handles = [Rectangle((0, 0), 1, 1, fc=FARM, ec="#4c7a33", label="Áreas agrícolas"),
                   Line2D([], [], color=ROAD, lw=1.1, label="Carretera principal"),
                   Line2D([], [], color="#333", lw=1, ls=(0, (5, 2, 1, 2)), label="Límite internacional")]
        ax.legend(handles=handles, loc="upper left", fontsize=7, frameon=True, framealpha=1,
                  edgecolor="#999").set_zorder(20)

        # localizadores dentro del marco, sobre el oceano
        def draw(a, rings, fc, z=2):
            for r in rings:
                a.add_patch(Polygon(ring(r), fc=fc, ec=EDGE, lw=0.3, zorder=z))

        def inset(pos, title):
            a = ax.inset_axes(pos)
            a.set_facecolor(SEA)
            a.set_xticks([])
            a.set_yticks([])
            a.set_zorder(15)
            for s in a.spines.values():
                s.set_visible(True)
                s.set_linewidth(0.8)
            a.set_title(title, fontsize=7, fontweight="bold", pad=5,
                        bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
            return a

        a1 = inset([0.018, 0.022, 0.22, 0.29], "Perú en Sudamérica")
        for n, r in sam.items():
            draw(a1, r, HI if n == "Peru" else LAND)
        a1.set_xlim(-83, -33)
        a1.set_ylim(-56, 14)
        a1.set_aspect("equal", adjustable="datalim")
        a1.text(-75.3, -9.5, "PERÚ", fontsize=7, fontweight="bold", color="white", ha="center",
                zorder=5, path_effects=[pe.withStroke(linewidth=1.6, foreground="#5a1d1b")])

        a2 = inset([0.262, 0.022, 0.22, 0.29], "Tacna en Perú")
        for n, r in sam.items():
            draw(a2, r, PERU if n == "Peru" else CHILE)
        draw(a2, dep["Tacna"], HI, z=3)
        a2.set_xlim(-82, -68)
        a2.set_ylim(-19.6, 0.6)
        a2.set_aspect(1 / np.cos(np.radians(10)), adjustable="datalim")
        a2.text(-75.3, -8.5, "PERÚ", fontsize=7, fontweight="bold", color="#4a3c14", ha="center", zorder=5)
        a2.annotate("Tacna", xy=(-70.35, -17.75), xytext=(-75.6, -17.4), fontsize=7, fontweight="bold",
                    color="#8a2320", ha="center", va="center", zorder=6,
                    arrowprops=dict(arrowstyle="->", color="#8a2320", lw=0.8))

        fig.savefig(out, dpi=800, facecolor="white", bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)
    return out


if __name__ == "__main__":
    print(main())
