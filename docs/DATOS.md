# Diccionario de datos

## Original: `data/raw/datos_estacion.xlsx`
Exportación de consola Davis (registros cada 30 min), dos hojas:

| Hoja | Estación | Periodo | Registros |
|---|---|---|---|
| `estacion_yarada` | La Yarada (18.2° S, 40 m) | 2005-06-02 a 2020-03-06 | 253,141 |
| `estacion_pichones` | Pichones (18.0° S, 550 m) | 2019-10-16 a 2025-01-14 | 78,205 |

Columnas usadas (índice base 0 en el Excel) y su nombre interno:

| Índice | Variable Davis | Nombre | Unidad original |
|---|---|---|---|
| 0, 1 | Date, Time | `dt` | dd/mm/aa, hh:mm |
| 2 | Temp Out | `T` | °C |
| 3 / 4 | Hi Temp / Low Temp | `Thi` / `Tlo` | °C |
| 5 | Out Hum | `RH` | % |
| 6 | Dew Pt. | `Td` | °C |
| 7 | Wind Speed | `u` | km h⁻¹ (anemómetro a 2 m) |
| 16 | Bar | `P` | hPa |
| 17 | Rain | `Rain` | mm |
| 19 | Solar Rad. | `Rs` | W m⁻² |
| 29 (Yarada) / 33 (Pichones) | ET | `ETd` | mm por intervalo (ET0 calculada por la consola) |

## Derivado: `data/processed/daily_yarada.csv`, `daily_pichones.csv`
Un día por fila (se exige ≥ 44 de 48 registros; se descartan días con `ETd ≤ 0` o `Rs ≤ 0`).

| Columna | Descripción | Unidad |
|---|---|---|
| `d` (índice) | fecha | |
| `T`, `Tmax`, `Tmin` | temperatura media, máxima (Thi) y mínima (Tlo) | °C |
| `RH` | humedad relativa media | % |
| `u`, `u2` | viento medio (km/h) y a 2 m (m/s) | km h⁻¹, m s⁻¹ |
| `Rs` | radiación solar | MJ m⁻² d⁻¹ |
| `vpd`, `ea` | déficit de presión de vapor y presión real de vapor | kPa |
| `P` | presión media (hPa), `Pz` presión estándar a la altitud (kPa), `gam` γ | |
| `ETd` | ET0 de la consola (suma diaria) | mm d⁻¹ |
| `ETpm` | ET0 FAO-56 Penman–Monteith calculada con los sensores | mm d⁻¹ |
| `Ra`, `N` | radiación extraterrestre y fotoperiodo | MJ m⁻² d⁻¹, h |
| `Rn` | radiación neta (albedo 0.23) | MJ m⁻² d⁻¹ |
| `Dl`, `W` | pendiente Δ de la curva de vapor y Δ/(Δ+γ) | kPa °C⁻¹, – |
| `Rain` | lluvia diaria | mm |

Supuestos declarados: albedo 0.23; anemómetro a 2 m; Pichones a 550 m, con la presión medida por el sensor en γ.
Advertencia: `ETd` y `ETpm` se calculan con los mismos sensores, por lo que no son una validación independiente.
