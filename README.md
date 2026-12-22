# Modelos anidados de evapotranspiración en La Yarada, Desierto de Atacama, Perú

Código, datos y figuras del artículo **«Modelos anidados de evapotranspiración en La Yarada, Desierto de Atacama, Perú»**
(*Nested evapotranspiration models in La Yarada, Atacama Desert, Peru*), con datos de las estaciones
**La Yarada** (40 m) y **Pichones** (550 m), región Tacna, Perú.

> Nota: la numeración de figuras y tablas de este README es la de los archivos del repositorio; el artículo incluye una selección y las numera de otra forma.

Autores: Edwin Pino-Vargas · Departamento de Ingeniería Civil, Universidad Nacional Jorge Basadre Grohmann · [ORCID 0000-0001-7432-4364](https://orcid.org/0000-0001-7432-4364) · epinov@unjbg.edu.pe  
Edgar Taya-Acosta · Departamento Académico de Ingeniería en Informática y Sistemas, Universidad Nacional Jorge Basadre Grohmann · [ORCID 0000-0002-1822-5414](https://orcid.org/0000-0002-1822-5414) · etayaa@unjbg.edu.pe

## Qué hace

Deriva tres modelos de ET₀ **anidados** a partir de los registros de la estación y los valida contra modelos universales:

| Modelo | Entradas | Forma | Familia que emula |
|---|---|---|---|
| **M1** | Tmax, Tmin | `a₀ + a₁·HS`, con `HS = 0.408·Ra·(Tm+17.8)·√(Tmax−Tmin)` | Hargreaves–Samani |
| **M2** | + Rs, HR | `c₀ + c₁·W·Rs + c₂·HR + c₃·Ra·Tm`, con `W = Δ/(Δ+γ)` | Priestley–Taylor / Turc |
| **M3** | + u₂ | M2 `+ c₄·√u₂·DPV` | Penman–Monteith |
| **M3-H** | igual que M3 | M3 + *gradient boosting* sobre los residuos (150 árboles, profundidad 3) | híbrido |

Los términos salen de una biblioteca de términos físicos por selección hacia adelante con validación un-año-fuera (LOYO).
Se comparan con 10 modelos universales (Hargreaves–Samani, Hamon, Blaney–Criddle, Makkink, Priestley–Taylor, Turc,
Jensen–Haise, Abtew, Irmak y FAO-56 Penman–Monteith), originales y recalibrados.

**Protocolos de validación:** LOYO dentro de la estación · transferencia entre estaciones (Yarada→Pichones y al revés) ·
validación hacia adelante (entrena ≤ 2014, prueba 2015–2020, Yarada) · modelo combinado con un-par-estación-año-fuera.

**Estadística:** bootstrap en bloques móviles (30 d, 600 réplicas) · Diebold–Mariano con Newey–West (rezago 10) · Wilcoxon sobre
RMSE anual · RMSE, MAE, PBIAS, NSE, KGE, d de Willmott · diagnóstico de residuos (rezago 1, Durbin–Watson, Breusch–Pagan,
asimetría, curtosis, Bland–Altman) · VIF · importancia relativa LMG · prueba de Chow y efecto de estación ·
Kendall, pendiente de Sen y Pettitt para la deriva · sensibilidad a la deriva de sensores.

## Estructura

```
data/raw/datos_estacion.xlsx        datos originales, 30 min, ambas estaciones
data/processed/daily_*.csv          datos diarios con control de calidad y ET₀ FAO-56 PM
data/raw/SENAMHI_*.csv              datos diarios del SENAMHI, estaciones 000899 y 000901 (2017–2026)
docs/DATOS.md                       diccionario de datos y supuestos
src/                                pipeline de análisis (ver tabla)
exploration/                        exploración de la etapa de diseño (modelos no lineales; no necesaria para el artículo)
outputs/                            resultados numéricos (JSON) que alimentan tablas y figuras
figures/                            Articulo_Fig1–7 (figuras del artículo) y figuras complementarias F0–F11
```

| Paso | Script | Qué hace | Salida |
|---|---|---|---|
| 1 | `src/load_data.py` | lee el Excel original | `data/processed/*.pkl` |
| 2 | `src/make_daily.py` (+ `fao56.py`) | control de calidad, agregación diaria, ET₀ FAO-56 PM | `daily_*.csv/pkl` |
| 3 | `src/derive.py` | biblioteca de términos y selección hacia adelante (LOYO) | `derive_res.json` |
| 4 | `src/structures.py` | variantes de estructura de M1/M2/M3 | `eval_res.json` |
| 5 | `src/universal.py` | 10 modelos universales originales | `bench_res.json` |
| 6 | `src/benchmark.py` | M1–M3-H frente a universales recalibrados; transferencia; hacia adelante; coeficientes; sensibilidad | `final.json` |
| 7 | `src/robustness.py` | resumen de robustez (Tabla 7, Fig. 5) | `rob.json` |
| 8 | `src/statistics_deep.py` | IC bootstrap, DM, residuos, VIF, LMG, deriva | `stats.json`, `pred.pkl` |
| 9 | `src/pooled.py` | modelo combinado y prueba de Chow | `pooled.json` |
| 10 | `src/make_tables.py` | tablas de resultados | `tabs.json` |
| 11 | `src/make_figures.py` | Figuras 1–8 | `figures/F1…F8` |
| 12 | `src/fig_pooled.py` | Figura 9 (combinado) | `figures/F9_combinado.*` |
| 13 | `src/make_map.py` | Figura 10: mapa de ubicación (Sudamérica, sur del Perú, La Yarada–Tacna) | `figures/F0_mapa_ubicacion.*` |
| 14 | `src/stats_chapter.py` | Capítulo de análisis estadístico de los datos originales (QC, atípicos, distribuciones, homogeneidad, tendencias) | `outputs/stats_chapter.json`, `figures/F10_estadistica_*` |
| 15 | `src/fig_stats_summary.py` | Figura 12: resumen estadístico compacto de ambas estaciones | `figures/F10_estadistica_resumen.png` |
| 16 | `src/validate_external.py` | Contraste con METRIC (Machaca-Pillaca et al., 2022; Huanuqueño-Murillo et al., 2025) | `outputs/validation_external.json`, `figures/F11_validacion_externa.*` |

**Análisis complementarios** (se ejecutan aparte de `run_all.py`):

- `python src/sensibilidad_deriva.py`: sensibilidad de M2 y M3 al período de calibración en La Yarada.
- `python src/contraste_senamhi.py data/raw/SENAMHI_Yarada_Basadre_2017_2026.csv`: contraste de las temperaturas de Pichones con la estación MAP Jorge Basadre del SENAMHI.

**Datos del SENAMHI:** fuente: Servicio Nacional de Meteorología e Hidrología del Perú, https://observatorio.senamhi.gob.pe/investigadores/datos (descargados el 22 de diciembre de 2026). Se publican sin control de calidad. El CSV une las descargas; `S/D` (sin dato) queda vacío y la precipitación en trazas (`T`) queda como 0. Las columnas `ET0_M1` (M1 combinado, mm d⁻¹) y `nota` (datos dudosos) se añadieron en este estudio.

Los geodatos del mapa están en `data/geo/` (Natural Earth, dominio público; © colaboradores de OpenStreetMap, ODbL). Las coordenadas de las estaciones (`STATIONS_XY` en `make_map.py`) son aproximadas y deben confirmarse con GPS.

**Reproducibilidad:** con scikit-learn 1.9.1, numpy 2.5.3 y pandas 3.0.5, los resultados de M1, M2 y M3 coinciden con los publicados; los del modelo híbrido M3-H pueden variar en el tercer decimal.

**Figuras del artículo:** `python src/make_single.py` (después de los pasos anteriores) genera `figures/Articulo_Fig1.png` … `Articulo_Fig7.png`, las siete figuras de un solo panel del manuscrito, a 600 dpi: 1 mapa de ubicación en UTM 19S con localizadores (`src/fig1_utm.py`) · 2 flujo de derivación · 3 climatología de ET₀ · 4 RMSE frente a la consola · 5 M2 frente a la consola · 6 Bland–Altman de M2 · 7 deriva de sensores. Las demás figuras del repositorio son material complementario. El script usa Verdana si está instalada; si no, DejaVu Sans.

## Cómo reproducir

```bash
git clone https://github.com/edwinpino2023/et-atacama-nested-models.git
cd et-atacama-nested-models
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/run_all.py                     # pipeline completo (≈ 20–45 min; el paso 1 lee un xlsx de 63 MB)
# Tras una primera ejecución completa en su copia, puede repetir pasos sueltos (cada paso usa los resultados de los anteriores):
python src/run_all.py --from 8            # reanudar desde un paso
python src/make_single.py                   # figuras del artículo
python src/run_all.py --only 11           # figuras complementarias (requiere haber corrido antes los pasos 1-9)
```

Las semillas están fijas (`default_rng(2026)` y `default_rng(7)` para los bootstrap; `random_state=1` en el *boosting*), de modo que
los resultados son reproducibles con las mismas versiones de librerías (ver `outputs/tabs.json → ver`).
Las figuras usan Liberation Sans (compatible con Arial); si no está instalada, matplotlib usa Arial o DejaVu Sans.


## Limitaciones que conviene conocer

- ET₀ de la consola (`ETd`) y FAO-56 PM (`ETpm`) se calculan con los **mismos sensores**: no son una validación independiente.
  Falta contrastar con ETa de METRIC o covarianza de torbellinos.
- Solo dos estaciones de un desierto: la extrapolación a otros desiertos no está probada.
- Los residuos tienen autocorrelación y colas pesadas; los valores p son aproximados (se complementan con bootstrap en bloques).
- El Excel solo trae las latitudes; faltan las longitudes de las estaciones.

## Licencia

Código: MIT (`LICENSE`). Para los datos se sugiere CC BY 4.0; confirme la licencia que prefiera antes de publicar.
