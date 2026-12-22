# Exploración de la etapa de diseño

`exp2.py` y `exp3.py` (con `src/models.py`) corresponden a la primera fase: modelos **no lineales** calibrados por mínimos cuadrados
(HS estacional, Priestley–Taylor con DPV, Penman regional), transferencia entre estaciones, un híbrido preliminar y la sensibilidad a sensores.
Esa fase motivó la biblioteca de términos y los modelos lineales anidados de `src/` (M1–M3-H), que son los del artículo.
No se necesitan para reproducir tablas ni figuras. Escriben `outputs/res2.json` y `outputs/res3.json`.
Los resultados de esta fase son preliminares y no coinciden con los del artículo (otra estructura de M3 y otros protocolos).

Ejecución (desde esta carpeta, tras correr los pasos 1–2 de `src/run_all.py`): `python exp2.py` y `python exp3.py`.
