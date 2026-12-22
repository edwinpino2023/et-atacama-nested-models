# Autor: Edwin M. Pino Vargas · Universidad Nacional Jorge Basadre Grohmann, Tacna, Perú
# ORCID: https://orcid.org/0000-0001-7432-4364 · epinov@unjbg.edu.pe
# Proyecto: Modelos anidados de evapotranspiración de referencia derivados de datos en el desierto de Atacama
# Licencia: MIT
"""Ejecuta el pipeline completo, en orden. Uso:  python src/run_all.py [--from N] [--only N]
Pasos (tiempos aproximados en un PC de escritorio):
 1 load_data        Excel (30 min) → pickles                         ~3-6 min (lectura del xlsx de 63 MB)
 2 make_daily       QC, agregación diaria y FAO-56 PM (ETpm)         <1 min
 3 derive           selección hacia adelante de términos (LOYO)      ~5-15 min
 4 structures       candidatos de estructura M1/M2/M3                ~1-3 min
 5 universal        10 modelos universales originales                <1 min
 6 benchmark        LOYO, transferencia, forward, coeficientes, sensibilidad ~3-8 min
 7 robustness       resumen de robustez                              <1 s
 8 statistics_deep  bootstrap en bloques, Diebold–Mariano, residuos, deriva  ~3-8 min
 9 pooled           modelo combinado, prueba de Chow                 ~2-5 min
10 make_tables      tablas del manuscrito (outputs/tabs.json)        <1 min
11 make_figures     Figuras 1–8                                      ~1 min
12 fig_pooled       Figura 9                                         <1 min
13 make_map         Figura 10 (mapa de ubicacion)                    <1 min
14 stats_chapter    Capitulo estadistico, Figuras 11-13, Tablas 11-13  <1 min
16 validate_external Contraste con METRIC, Figura 14, Tabla 14        <1 min
"""
import subprocess, sys, time, argparse
from pathlib import Path
STEPS=['load_data','make_daily','derive','structures','universal','benchmark','robustness','statistics_deep','pooled','make_tables','make_figures','fig_pooled','make_map','stats_chapter','fig_stats_summary','validate_external','make_single']
ap=argparse.ArgumentParser(); ap.add_argument('--from',dest='start',type=int,default=1); ap.add_argument('--only',type=int)
a=ap.parse_args(); here=Path(__file__).resolve().parent
for i,s in enumerate(STEPS,1):
    if (a.only and i!=a.only) or i<a.start: continue
    t0=time.time(); print(f'\n=== [{i}/{len(STEPS)}] {s} ===',flush=True)
    r=subprocess.run([sys.executable,str(here/f'{s}.py')],cwd=here)
    if r.returncode: sys.exit(f'Falló el paso {s}')
    print(f'--- {s}: {time.time()-t0:.0f} s',flush=True)
