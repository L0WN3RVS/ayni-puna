# Validación del GFS en vivo (Open-Meteo) contra el GFS de entrenamiento

Generado por `scripts/validar_gfs.py` el 08/12/2026 20:00 UTC (15:00 del 08/12, hora de Perú).

El entrenamiento cubre febrero a junio de 2024 (fin de la temporada de lluvias e inicio de la seca) y el pronóstico en vivo es de diciembre (temporada de lluvias): las medias pueden diferir por la estación. Aquí solo se marca lo que indicaría un error de unidades, orientación, signo u hora.

## Resumen

| Revisión | Estado | Detalle |
|---|---|---|
| Unidades (RH %, T K, viento m/s) | **OK** | rangos físicos correctos; T media 290.11 K vs 288.38 K |
| Grilla (valores y fila 0 = norte, columna 0 = oeste) | **OK** | diferencia máx. 0.0000°; fila 0 = norte: sí; columna 0 = oeste: sí |
| Orientación del mapa de T (vivo vs entrenamiento y vs relieve) | **OK** | r = 0.97 (mejor volteado: 0.23); r(T, DEM) = -0.84 vivo / -0.83 entrenamiento |
| Orientación del mapa de RH | **OK** | r = 0.63 (mejor volteado: 0.34); puede bajar por la estación, lo importante es que gane la versión tal cual |
| Horas en UTC (ciclo diario de T sin desfase) | **OK** | desfase -1 h; máximo de T a las 19 UTC (14 h Perú) |
| Horas continuas y cobertura ~ahora-30 h a ~ahora+72 h | **OK** | 102 h, de -30 h a +71 h de la descarga; sin huecos |
| Signo de U y V | **OK** | U: mapa r = 0.96, ciclo r = 0.69; V: mapa r = 0.99, ciclo r = 0.96 |

**Conclusión:** sin señales de errores de unidades, orientación, signo u hora: el GFS en vivo tiene el mismo formato que el de entrenamiento.

## Datos comparados

| | Entrenamiento (`data/train.npz`) | En vivo (Open-Meteo, GFS) |
|---|---|---|
| Forma de X | (2935, 17, 13, 4) | (102, 17, 13, 4) |
| Periodo (UTC) | 2024021800 a 2024063023 | 2026120714 a 2026121119 |
| Horas | 2935 | 102 |
| Origen | data oficial de la competencia | `open-meteo`, descargado el 08/12/2026 20:00 UTC (15:00 del 08/12, hora de Perú) |

## 1. Estadísticas por variable (unidades)

| Variable | Fuente | media | desv. est. | mín | máx | p1 | p99 |
|---|---|---:|---:|---:|---:|---:|---:|
| RH (%) | entrenamiento | 79.25 | 15.79 | 10.00 | 100.00 | 33.00 | 99.00 |
| RH (%) | en vivo | 82.35 | 11.99 | 34.00 | 100.00 | 49.00 | 99.00 |
| T (K) | entrenamiento | 288.38 | 7.35 | 263.55 | 308.85 | 272.25 | 302.85 |
| T (K) | en vivo | 290.11 | 7.84 | 268.95 | 309.05 | 274.35 | 302.75 |
| U (m/s) | entrenamiento | -0.44 | 1.82 | -8.09 | 9.03 | -4.34 | 4.20 |
| U (m/s) | en vivo | -0.23 | 1.79 | -9.00 | 5.69 | -4.20 | 3.90 |
| V (m/s) | entrenamiento | 1.06 | 2.42 | -6.99 | 10.59 | -3.02 | 7.53 |
| V (m/s) | en vivo | 1.16 | 2.53 | -6.29 | 9.31 | -3.01 | 7.72 |

Diferencia de medias (vivo - entrenamiento): RH 3.09 %, T 1.73 K, U 0.21 m/s, V 0.10 m/s.

## 2. Grilla y orientación

| | gfs_forecast.py (en vivo) | static.npz (entrenamiento) |
|---|---|---|
| Latitudes (17) | -7.25 … -11.25 | -7.25 … -11.25 |
| Longitudes (13) | -79.00 … -76.00 | -79.00 … -76.00 |
| Fila 0 | norte | norte |
| Columna 0 | oeste | oeste |

Diferencia máxima: latitudes 0.0000°, longitudes 0.0000°. (Como referencia, el WRF/DEM 70x35 tiene fila 0 = sur.)

## 3. Patrón espacial (orientación)

Correlación de Pearson entre el mapa medio en el tiempo (17x13) en vivo y el de entrenamiento. Como control, también contra el mapa en vivo volteado: si la orientación estuviera mal, alguna versión volteada correlacionaría mejor que la original.

| Variable | tal cual | volteado N-S | volteado E-O | girado 180° |
|---|---:|---:|---:|---:|
| RH | 0.63 | -0.02 | -0.20 | 0.34 |
| T | 0.97 | 0.07 | -0.15 | 0.23 |
| U | 0.96 | -0.24 | 0.11 | -0.38 |
| V | 0.99 | 0.15 | -0.33 | -0.34 |

Relieve: correlación del mapa medio de T con el DEM promediado a la grilla GFS (31 celdas cubiertas por el WRF): entrenamiento -0.83, en vivo -0.84 (en vivo volteado N-S: 0.07). Debe ser fuertemente negativa: más alto, más frío.

## 4. Horas (UTC, continuidad y cobertura)

- En vivo: 102 horas de 2026120714 a 2026121119 UTC; horas continuas, sin huecos.
- Cobertura respecto a la hora de descarga (2026120820 UTC): desde -30 h hasta +71 h (se pidió 30 h atrás y 72 h adelante; Open-Meteo cuenta la hora actual dentro de las horas futuras).
- Respecto a ahora (2026120820 UTC): desde -30 h hasta +71 h.
- Último instante en hora de Perú: 11/12 14:00.
- Entrenamiento: pasos de 1 h en 2921 de 2934 casos (faltan 281 horas en total; es conocido).
- Ciclo diario de T (media del dominio por hora UTC): máximo a las 18 UTC en entrenamiento y 19 UTC en vivo; mínimo a las 11 y 11 UTC. El desfase que mejor alinea ambos ciclos es -1 h (r = 1.00). Si las horas en vivo estuvieran en hora de Perú y no en UTC, saldría unas 5 h.

## 5. Viento: convención de signo de U y V

La plantilla convierte velocidad y dirección (de dónde viene el viento) con U = -vel·sen(dir) y V = -vel·cos(dir): U > 0 sopla hacia el este y V > 0 hacia el norte (convención meteorológica estándar).

| | U media (m/s) | V media (m/s) | rapidez media (m/s) | dirección del viento medio | dirección más frecuente (rapidez > 0.5 m/s) |
|---|---:|---:|---:|---|---|
| entrenamiento | -0.44 | 1.06 | 2.56 | del sureste (157°) | del noreste (18 % de los casos) |
| en vivo | -0.23 | 1.16 | 2.59 | del sur (169°) | del sur (19 % de los casos) |

Consistencia del signo (vivo vs entrenamiento): mapa medio de U r = 0.96, de V r = 0.99; ciclo diario medio de U r = 0.69, de V r = 0.96. Un signo invertido daría correlaciones claramente negativas.

