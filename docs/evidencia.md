# Evidencia: nuestra IA frente al GFS crudo

Generado por `scripts/evidencia.py` el 09/12/2026 03:25 UTC.

**Periodo de prueba:** 16 jun 2024 – 30 jun 2024 (fuera de muestra): 336 horas, 12 noches completas, 70 × 35 celdas de 3 km. **Juez:** el WRF real de la competencia.

**Por qué es honesto:** las U-Nets de esta prueba se entrenaron *sin* estas dos semanas (pliegue A del notebook final v5, `pesos_v5/val_A_unets.npy`). No se entrenó nada nuevo. El KRR (la otra mitad del motor) no se incluye porque el del producto ya vio junio; el motor completo se mide en el test oculto de Kaggle (score público **0.51212**).

## 1. Error por variable (todas las horas y celdas)

| Fuente | Score Kaggle ↑ | RMSE RH (%) | RMSE T (°C) | RMSE U (m/s) | RMSE V (m/s) | Error medio T (°C) |
|---|---:|---:|---:|---:|---:|---:|
| GFS crudo | -0.164 | 15.44 | 3.76 | 2.55 | 2.66 | 2.93 |
| GFS + corrección horaria simple | 0.299 | 12.10 | 1.34 | 2.07 | 1.89 | 0.96 |
| Nuestra IA (U-Nets) | 0.473 | 8.76 | 0.86 | 1.63 | 1.54 | 0.64 |

## 2. «¿Hiela esta noche?» por franja de altura

Por celda y noche: hiela si la mínima entre 6 pm y 7 am (hora de Perú) baja de 0 °C.

| Franja | Celdas | Casos (celda-noche) | Noches con helada real | Aciertos GFS | Aciertos IA | Mejora | Error mínima GFS (°C) | Error mínima IA (°C) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,500–3,500 m | 570 | 6840 | 0 % | 96.1 % | 100.0 % | +3.9 pts | 2.55 | 0.63 |
| 3,500–4,000 m | 436 | 5232 | 1 % | 88.3 % | 98.9 % | +10.6 pts | 2.55 | 0.72 |
| 4,000–4,500 m | 669 | 8028 | 18 % | 72.5 % | 87.6 % | +15.1 pts | 2.55 | 0.70 |
| ≥ 4,500 m | 334 | 4008 | 69 % | 50.7 % | 82.1 % | +31.3 pts | 3.06 | 0.72 |

## 3. La puna (≥ 3,800 m), donde pastan las alpacas

| | Aciertos | Detección de heladas | Falsas alarmas | Heladas no avisadas | Avisos de más | Error de la mínima (°C) |
|---|---:|---:|---:|---:|---:|---:|
| GFS crudo | 68.5 % | 38.4 % | 53.1 % | 2626 | 1847 | 2.70 |
| Nuestra IA | 87.7 % | 74.2 % | 17.0 % | 1101 | 649 | 0.71 |

Casos: 14220 celda-noches, 4260 con helada real.

## Límites de esta prueba

- Son 2 semanas de fin de junio (temporada seca); no cubre la temporada de lluvias.
- Las U-Nets de esta prueba usan una sola semilla y la época se eligió mirando este mismo periodo, así que el número puede ser algo optimista.
- El juez es el WRF (un modelo de alta resolución), no estaciones en el campo.
