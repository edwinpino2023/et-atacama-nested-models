#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Autor: Dr. Edwin M. Pino Vargas (UNJBG, Tacna, Peru)
       ORCID 0000-0001-7432-4364 | epinov@unjbg.edu.pe

Figura 1 (mapa de ubicacion): America del Sur -> sur del Peru (Tacna) ->
irrigacion La Yarada / valle de Tacna con las dos estaciones meteorologicas.

Datos cartograficos (carpeta data/geo, todos de uso libre):
  * Natural Earth 1:50m paises y 1:10m departamentos (dominio publico).
  * OpenStreetMap contributors (ODbL): costa, rutas troncales, poligonos agricolas.
Las coordenadas de las estaciones son aproximadas y se declaran en STATIONS_XY.
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib import font_manager as fm

ROOT = Path(__file__).resolve().parents[1]
GEO = ROOT / "data" / "geo"
FIGDIR = ROOT / "figures"
FIGDIR.mkdir(exist_ok=True)

# Coordenadas aproximadas (lon, lat) de las estaciones. CONFIRMAR con GPS.
STATIONS_XY = {
    "La Yarada (40 m)": (-70.400, -18.259),
    "Pichones (550 m)": (-70.251, -18.027),
}

for fam in ("Liberation Sans", "Arial", "DejaVu Sans"):
    if any(f.name == fam for f in fm.fontManager.ttflist):
        plt.rcParams["font.family"] = fam
        break

SEA = "#d6e6f2"
LAND = "#f1ead9"
PERU = "#e2d3ae"
TACNA = "#c97b3d"
NEIGH = "#e6d6ae"
FARM = "#6f9f4f"
EDGE = "#7b6f57"
ROAD = "#8c5a2b"


def ring(s):
    return [tuple(map(float, p.split(","))) for p in s.split()]


def load(name):
    with open(GEO / name, encoding="utf-8") as f:
        return json.load(f)


SA = {k: v for k, v in load("south_america_ne50m.json").items() if not k.startswith("_")}
PD = {k: v for k, v in load("peru_departamentos_sur.json").items() if not k.startswith("_")}
OSM = load("local_osm.json")


def draw_rings(ax, rings, fc, ec=EDGE, lw=0.4, z=2):
    for r in rings:
        ax.add_patch(Polygon(ring(r), closed=True, fc=fc, ec=ec, lw=lw, zorder=z))


def graticule(ax, xt, yt, fmt_lon, fmt_lat, size=6):
    ax.set_xticks(xt)
    ax.set_yticks(yt)
    ax.set_xticklabels([fmt_lon(x) for x in xt], fontsize=size)
    ax.set_yticklabels([fmt_lat(y) for y in yt], fontsize=size)
    ax.grid(True, color="#9aa7b2", lw=0.3, ls=(0, (2, 3)), zorder=1)
    ax.tick_params(length=2, width=0.5, pad=1.5)
    for s in ax.spines.values():
        s.set_linewidth(0.8)


def dm(v, pos, neg):
    h = pos if v >= 0 else neg
    return f"{abs(v):.0f}°{h}" if abs(v - round(v)) < 1e-6 else f"{abs(v):.1f}°{h}"


lon_f = lambda v: dm(v, "E", "W")
lat_f = lambda v: dm(v, "N", "S")


def haversine(a, b):
    R = 6371.0
    p1, p2 = math.radians(a[1]), math.radians(b[1])
    dp, dl = p2 - p1, math.radians(b[0] - a[0])
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(h))


def scalebar(ax, lon0, lat0, km, label=None):
    dlon = km / (111.32 * math.cos(math.radians(lat0)))
    ax.plot([lon0, lon0 + dlon], [lat0, lat0], color="k", lw=2.2, solid_capstyle="butt", zorder=12)
    ax.plot([lon0, lon0 + dlon / 2], [lat0, lat0], color="w", lw=1.0, solid_capstyle="butt", zorder=13)
    ax.text(lon0 + dlon / 2, lat0 + 0.012 * (ax.get_ylim()[1] - ax.get_ylim()[0]) * 1.2,
            label or f"{km:g} km", ha="center", va="bottom", fontsize=7.8, zorder=13)


def north_arrow(ax, x, y, h):
    ax.add_patch(FancyArrowPatch((x, y), (x, y + h), arrowstyle="-|>", mutation_scale=11,
                                 lw=1.2, color="k", zorder=13))
    ax.text(x, y + h * 1.08, "N", ha="center", va="bottom", fontsize=9.6, fontweight="bold", zorder=13)


def main():
    fig = plt.figure(figsize=(7.4, 5.4), dpi=600)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.85], height_ratios=[1, 1],
                          left=0.045, right=0.985, top=0.955, bottom=0.07, wspace=0.10, hspace=0.20)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[1, 0])
    axC = fig.add_subplot(gs[:, 1])

    # ------------------------------------------------------------ (a) America del Sur
    axA.set_facecolor(SEA)
    for nm, rs in SA.items():
        draw_rings(axA, rs, PERU if nm == "Peru" else LAND, lw=0.35)
    axA.set_xlim(-82, -34)
    axA.set_ylim(-56, 13)
    axA.set_aspect("equal")
    graticule(axA, [-80, -60, -40], [-50, -30, -10, 10], lon_f, lat_f, 5.5)
    boxB = (-77.5, -68.0, -19.5, -12.0)
    axA.add_patch(Rectangle((boxB[0], boxB[2]), boxB[1] - boxB[0], boxB[3] - boxB[2],
                            fc="none", ec="#b3261e", lw=1.0, zorder=6))
    axA.text(-71.5, -4.5, "PERÚ", fontsize=8.4, fontweight="bold", color="#5b4a1e", ha="center", zorder=7)
    axA.text(-55, -12, "BRASIL", fontsize=7.8, color="#7b6f57", ha="center", style="italic", zorder=7)
    axA.text(-64, -38, "ARGENTINA", fontsize=7.2, color="#7b6f57", ha="center", style="italic", zorder=7)
    axA.text(-71.2, -33, "CHILE", fontsize=6.6, color="#7b6f57", ha="center", rotation=82, style="italic", zorder=7)
    axA.text(-60, 2.4, "", fontsize=6.0)
    axA.text(-79.5, -46, "Océano\nPacífico", fontsize=7.2, color="#3a6a8c", style="italic", ha="center", zorder=7)
    axA.text(-38, -40, "Océano\nAtlántico", fontsize=7.2, color="#3a6a8c", style="italic", ha="center", zorder=7)
    axA.set_title("(a) América del Sur", fontsize=9.6, fontweight="bold", loc="left", pad=3)

    # ------------------------------------------------------------ (b) sur del Peru
    axB.set_facecolor(SEA)
    draw_rings(axB, SA["Peru"], NEIGH, lw=0.4)
    draw_rings(axB, SA["Chile"][:1], LAND, lw=0.4)
    draw_rings(axB, SA["Bolivia"], LAND, lw=0.4)
    for nm, rs in PD.items():
        draw_rings(axB, rs, TACNA if nm == "Tacna" else NEIGH, lw=0.5, z=3)
    axB.set_xlim(*boxB[:2])
    axB.set_ylim(*boxB[2:])
    axB.set_aspect(1 / math.cos(math.radians(16)))
    graticule(axB, [-77, -74, -71], [-19, -17, -15, -13], lon_f, lat_f, 5.5)
    for nm, (x, y) in {"Arequipa": (-73.6, -15.9), "Puno": (-69.9, -14.6), "Moquegua": (-71.3, -16.45),
                       "BOLIVIA": (-67.9, -16.4), "CHILE": (-69.1, -19.1)}.items():
        up = nm.isupper()
        axB.text(x, y, nm, fontsize=7.0 if not up else 5.8, color="#6b5d3a" if not up else "#8a7f68",
                 ha="center", style="italic" if up else "normal", zorder=8)
    axB.text(-70.0, -18.4, "", fontsize=6.0)
    axB.annotate("TACNA", xy=(-70.1, -17.6), xytext=(-73.2, -18.45), fontsize=8.4, fontweight="bold",
                 color="#8a3b0f", ha="center", zorder=9,
                 arrowprops=dict(arrowstyle="-", lw=0.7, color="#8a3b0f"))
    axB.text(-76.6, -17.4, "Océano Pacífico", fontsize=7.2, color="#3a6a8c", style="italic", zorder=8)
    # recuadro del panel (c)
    boxC = (-70.78, -70.10, -18.50, -17.86)
    axB.add_patch(Rectangle((boxC[0], boxC[2]), boxC[1] - boxC[0], boxC[3] - boxC[2],
                            fc="none", ec="#b3261e", lw=1.0, zorder=10))
    axB.set_title("(b) Sur del Perú – región Tacna", fontsize=9.6, fontweight="bold", loc="left", pad=3)
    scalebar(axB, -76.8, -18.75, 200)
    north_arrow(axB, -68.5, -14.0, 0.8)

    # ------------------------------------------------------------ (c) La Yarada - Tacna
    axC.set_facecolor(LAND)
    axC.set_xlim(boxC[0], boxC[1])
    axC.set_ylim(boxC[2], boxC[3])
    axC.set_aspect(1 / math.cos(math.radians(18.2)))
    # mar a partir de la linea de costa OSM
    coast = ring(OSM["coast"][0])
    sea = coast + [(coast[-1][0], -18.60), (-70.95, -18.60), (-70.95, coast[0][1])]
    axC.add_patch(Polygon(sea, closed=True, fc=SEA, ec="none", zorder=1.5))
    axC.plot(*zip(*coast), color="#4f7fa0", lw=0.9, zorder=4)
    # Chile (al sur de la frontera): sombreado ligero
    border = [(-70.378, -18.350), (-70.20, -18.30), (-70.05, -18.26), (-69.95, -18.22)]
    chile = [(-70.378, -18.350)] + border[1:] + [(boxC[1] + 0.2, -18.22), (boxC[1] + 0.2, -18.7),
                                                   (-70.2, -18.7), (-70.2, -18.6),
                                                   (coast[-1][0], -18.60), (coast[-1][0], coast[-1][1])]
    chile_poly = [(-70.378, -18.350)] + coast[coast.index(min(coast, key=lambda p: abs(p[1] + 18.350))):] + \
                 [(coast[-1][0], -18.60), (boxC[1] + 0.2, -18.60), (boxC[1] + 0.2, -18.22)] + border[::-1][:-1]
    axC.add_patch(Polygon(chile_poly, closed=True, fc="#e8e1ce", ec="none", zorder=1.8))
    axC.plot(*zip(*border), color="#444", lw=0.9, ls=(0, (5, 2, 1, 2)), zorder=6)
    axC.text(-70.19, -18.292, "límite Perú–Chile (aprox.)", fontsize=6.6, color="#444", rotation=8,
             ha="center", va="bottom", zorder=7)
    # agricola
    for r in OSM["farm"]:
        axC.add_patch(Polygon(ring(r), closed=True, fc=FARM, ec="#4c7a33", lw=0.25, alpha=0.9, zorder=3))
    # carreteras
    for rd in OSM["roads"]:
        xy = ring(rd["g"])
        axC.plot(*zip(*xy), color=ROAD, lw=1.1, zorder=5, solid_capstyle="round")
    # localidades
    pts = {p[0]: p for p in OSM["places"]}
    for nm, (dx, dy, ha) in {"Tacna": (0.014, -0.030, "left"), "Arica": (0.012, -0.012, "left"),
                             "Los Palos": (0.012, -0.012, "left"), "Boca del Rio": (0.0, -0.022, "center"),
                             "Calana": (0.01, 0.005, "left"), "Pachia": (0.012, 0.01, "left"),
                             "Magollo": (-0.012, -0.004, "right")}.items():
        p = pts.get(nm)
        if not p:
            continue
        city = p[1] == "city"
        axC.plot(p[2], p[3], marker="s" if city else "o", ms=4.0 if city else 2.6, mfc="#222" if city else "#555",
                 mec="w", mew=0.5, zorder=8)
        txt = nm if nm != "Boca del Rio" else "Boca del Río"
        axC.text(p[2] + dx, p[3] + dy, txt, fontsize=8.6 if city else 6, fontweight="bold" if city else "normal",
                 ha=ha, color="#222", zorder=9,
                 path_effects=[__import__("matplotlib.patheffects", fromlist=["x"]).withStroke(linewidth=1.8, foreground="#ffffffcc")])
    # rotulos de areas
    axC.text(-70.435, -18.185, "Irrigación\nLa Yarada", fontsize=10.8, fontweight="bold", color="#2f5a1a",
             ha="center", zorder=9, style="italic")
    axC.text(-70.30, -18.20, "Quebrada / pampa\ndesértica", fontsize=7.2, color="#8a7f68", ha="center",
             style="italic", zorder=7)
    axC.text(-70.62, -18.40, "Océano Pacífico", fontsize=9.6, color="#3a6a8c", style="italic", ha="center", zorder=7)
    # estaciones
    sty = {"La Yarada (40 m)": ("#b3261e", "o", (-0.045, -0.050)),
           "Pichones (550 m)": ("#0b5394", "^", (-0.035, 0.042))}
    for nm, (x, y) in STATIONS_XY.items():
        c, mk, (dx, dy) = sty[nm]
        axC.plot(x, y, marker=mk, ms=10, mfc=c, mec="w", mew=1.2, zorder=11)
        axC.annotate(f"Estación {nm}", xy=(x, y), xytext=(x + dx, y + dy), fontsize=8.9, fontweight="bold",
                     color=c, zorder=12, ha="left" if dx > 0 else "right",
                     bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=c, lw=0.7, alpha=0.95),
                     arrowprops=dict(arrowstyle="-", color=c, lw=0.8))
    d = haversine(*STATIONS_XY.values())
    axC.plot([STATIONS_XY["La Yarada (40 m)"][0], STATIONS_XY["Pichones (550 m)"][0]],
             [STATIONS_XY["La Yarada (40 m)"][1], STATIONS_XY["Pichones (550 m)"][1]],
             color="#333", lw=0.8, ls=(0, (3, 2)), zorder=10)
    mx = sum(v[0] for v in STATIONS_XY.values()) / 2
    my = sum(v[1] for v in STATIONS_XY.values()) / 2
    axC.text(mx + 0.015, my, f"{d:.0f} km", fontsize=7.8, color="#333", ha="left", zorder=12,
             bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
    graticule(axC, [-70.7, -70.6, -70.5, -70.4, -70.3, -70.2], [-18.4, -18.2, -18.0], lon_f, lat_f, 6.5)
    axC.set_title("(c) Irrigación La Yarada y valle de Tacna: ubicación de las estaciones",
                  fontsize=9.6, fontweight="bold", loc="left", pad=3)
    scalebar(axC, -70.74, -18.475, 10)
    north_arrow(axC, -70.14, -18.40, 0.07)
    # leyenda
    handles = [Rectangle((0, 0), 1, 1, fc=FARM, ec="#4c7a33", label="Áreas agrícolas (OSM)"),
               Line2D([], [], color=ROAD, lw=1.2, label="Carretera troncal / primaria"),
               Line2D([], [], color="#4f7fa0", lw=1.0, label="Línea de costa"),
               Line2D([], [], color="#444", lw=0.9, ls=(0, (5, 2, 1, 2)), label="Límite internacional (aprox.)")]
    leg = axC.legend(handles=handles, loc="upper left", fontsize=7.0, frameon=True, framealpha=0.95,
                     edgecolor="#999", borderpad=0.6, handlelength=1.6)
    leg.set_zorder(20)
    # atribucion
    fig.text(0.045, 0.012,
             "Datos base: Natural Earth (dominio público); © colaboradores de OpenStreetMap (ODbL).\n"
             "Sistema de referencia geográfico WGS84. Coordenadas de las estaciones aproximadas.",
             fontsize=7.2, color="#444", ha="left")
    out = FIGDIR / "F0_mapa_ubicacion"
    fig.savefig(str(out) + ".png", dpi=600, facecolor="white")
    print("OK", out, f"distancia entre estaciones = {d:.1f} km")


if __name__ == "__main__":
    main()
