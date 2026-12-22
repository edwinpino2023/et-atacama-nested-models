# Autor: Edwin M. Pino Vargas · Universidad Nacional Jorge Basadre Grohmann, Tacna, Perú
# ORCID: https://orcid.org/0000-0001-7432-4364 · epinov@unjbg.edu.pe
# Proyecto: Modelos anidados de evapotranspiración de referencia derivados de datos en el desierto de Atacama
# Licencia: MIT
"""Rutas y metadatos de estación compartidos por todos los scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAWDIR = ROOT / 'data' / 'raw'
PROCDIR = ROOT / 'data' / 'processed'
OUTDIR = ROOT / 'outputs'
FIGDIR = ROOT / 'figures'
for _p in (PROCDIR, OUTDIR, FIGDIR):
    _p.mkdir(parents=True, exist_ok=True)

XLSX = RAWDIR / 'datos_estacion.xlsx'

# lat: grados (negativo = sur); z: altitud (m s.n.m.).
# Pichones usa la presión medida por el sensor.
STATIONS = {
    'Y': dict(name='La Yarada', sheet='estacion_yarada', lat=-18.2, z=40, use_meas_p=False),
    'P': dict(name='Pichones', sheet='estacion_pichones', lat=-18.0, z=550, use_meas_p=True),
}
