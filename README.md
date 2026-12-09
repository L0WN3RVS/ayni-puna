# Ayni Puna · Alerta de frío para la puna

**¿Encierro y abrigo a las crías esta noche?** Ayni Puna responde esa pregunta para los criadores de alpacas, ovejas y vacunos de la puna de la Cordillera Blanca (Áncash, Perú), con un mapa de 3 km en lugar de uno de 28 km.

Toma el pronóstico global GFS de hoy (Open-Meteo, ~28 km), lo pasa por **nuestra IA** (el mismo modelo de nuestro envío final en Kaggle, score público **0.51212**) y entrega, para cada estancia sobre los 3,800 m:

- un **semáforo de la noche** (verde, ámbar, rojo) según la sensación térmica mínima (frío + viento),
- la **hora más fría** y la curva hora por hora,
- un **mensaje listo para WhatsApp**, para que el promotor o la comunidad lo reenvíe,
- una **alerta que paga (simulación)**: un índice de frío por zona que podría activar un fondo comunal o un seguro paramétrico.

Hackathon IA PUCP 2026 · DSC PUCP × IA-PUCP.

| | |
|---|---|
| **Integrantes** | _[Nombre 1], [Nombre 2], [Nombre 3], [Nombre 4]_ |
| **Video pitch** | _[link al video]_ |
| **Producto** | se ejecuta en local (ver abajo) |

---

## Capturas

**Esta noche:** el semáforo de la puna a 3 km con el GFS de hoy.

![Esta noche](docs/capturas/1_esta_noche.jpg)

**Mi estancia:** en el punto más frío, nuestra IA da rojo (−8 °C de sensación térmica) y el GFS crudo da verde (4 °C).

![Mi estancia](docs/capturas/2_mi_estancia.jpg)

**La alerta que paga (simulación):** índice de frío por zona y pago simulado, con IA y con GFS.

![La alerta que paga](docs/capturas/3_alerta_que_paga.jpg)

---

## Por qué importa: la evidencia

En la puna, unos grados de diferencia en la mínima de la noche son la diferencia entre perder crías o no. El GFS crudo ve la cordillera "aplanada" a 28 km: **en las partes altas pronostica unos 2 °C más de calor que los que hace en realidad, y por eso no avisa la mayoría de las heladas.**

Prueba **fuera de muestra** (16 al 30 de junio de 2024, fechas que nuestras U-Nets no vieron al entrenar; juez: el WRF real de la competencia). Detalle en [docs/evidencia.md](docs/evidencia.md), generado por `scripts/evidencia.py`.

| En la puna (≥ 3,800 m) | GFS crudo | Nuestra IA |
|---|---:|---:|
| Aciertos a «¿hiela esta noche?» | 68.5 % | **87.7 %** |
| Heladas reales que sí avisa | 38.4 % | **74.2 %** |
| Avisos que sobraban (falsas alarmas) | 53.1 % | **17.0 %** |
| Error de la temperatura mínima de la noche | 2.7 °C | **0.7 °C** |

| Toda la región, todas las horas | GFS crudo | GFS + corrección horaria simple | Nuestra IA |
|---|---:|---:|---:|
| Score de la competencia (↑) | −0.164 | 0.299 | **0.473** |
| Error de temperatura (RMSE) | 3.76 °C | 1.34 °C | **0.86 °C** |
| Error de humedad (RMSE) | 15.4 % | 12.1 % | **8.8 %** |

Sobre los 4,500 m, donde hiela 7 de cada 10 noches, el GFS crudo acierta la mitad de las veces (51 %) y nuestra IA, el 82 %.

---

## Cómo ejecutarlo

Requisitos: Python 3.12 y unos 3 GB libres (la caché del modelo pesa ~2.4 GB).

**1. Instala las dependencias**

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Mac / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

**2. Baja la data oficial** desde la pestaña *Data* de la competencia de Kaggle y pon `train.npz`, `test.npz` y `static.npz` en `data/`. El motor la necesita: el kernel ridge se ajusta con `train.npz` la primera vez que corre.

**3. Abre la app**

```bash
streamlit run app/app.py
```

Abre http://localhost:8501 y pulsa **Actualizar pronóstico (GFS de hoy)**.

- **La primera vez** el motor prepara el kernel ridge (unos 5 min en CPU) y lo guarda en `cache/krr_x3/`. Después la app carga el motor en unos 45 s, y cada pronóstico nuevo (102 horas) toma unos 100 s en CPU.
- **Sin internet:** activa *Demo sin internet* en la barra lateral y la app usa el último pronóstico guardado en `cache/gfs/`.

**4. (Opcional) Comprobaciones**

```bash
python -m pytest -q              # 76 pruebas: descarga y caché del GFS, riesgo y la app
python scripts/evidencia.py      # números fuera de muestra -> docs/evidencia.md y docs/evidencia.json
python scripts/prueba_oro.py     # el motor reproduce el CSV del envío final de Kaggle
python scripts/validar_gfs.py    # el GFS en vivo tiene las mismas unidades, grilla y horas que el de entrenamiento
```

---

## Cómo funciona

```text
GFS de hoy (Open-Meteo, 17×13, ~28 km)
   │   app/gfs_vivo.py: caché, reintentos, control de calidad (unidades, huecos, horas UTC)
   ▼
Nuestra IA · app/modelo.py (70×35, 3 km)
   0.25 × 6 U-Nets v3  +  0.25 × 6 U-Nets v5  +  0.50 × kernel ridge regional x3
   │
   ▼
Riesgo · app/riesgo.py
   sensación térmica (Environment Canada) → mínima de la noche (6 pm a 7 am) → semáforo por celda
   índice de horas-grado de frío por zona de 9 km → pago simulado
   │
   ▼
App · app/app.py (Streamlit)
   Esta noche · Mi estancia · La alerta que paga · Evidencia · Cómo funciona y límites
```

**El modelo.** Cada pieza parte del GFS interpolado a 3 km más el sesgo medio GFS → WRF de cada hora, y aprende la corrección:

- **U-Nets** (12 en total: variantes D y G del v3 y D_oh_day y G_oh_day del v5, 3 semillas cada una). Entradas: 9 horas de GFS alrededor de la hora pedida (de t−6 a t+2), la hora UTC, 9 capas de relieve (altura, pendientes, relieve local, latitud y longitud) y, en el v5, 4 "fotos" del GFS del inicio del día. Pérdida MSE sobre la corrección normalizada.
- **Kernel ridge regional x3**: 3 familias de pesos de variables × (6 particiones del dominio + 1 global).
- **Mezcla final:** 0.25 · U-Nets v3 + 0.25 · U-Nets v5 + 0.5 · KRR, con la humedad recortada entre 0 y 100 %.
- **Validación:** corte temporal, últimas 2 semanas de junio de 2024 (nunca un split aleatorio).

**Los mismos pesos que en Kaggle.** `models/v3/` y `models/v5/` son los pesos del envío final. Sus huellas SHA-256 están en [models/PESOS_SHA256.txt](models/PESOS_SHA256.txt) y la app las muestra en la pestaña *Cómo funciona y límites*. `scripts/prueba_oro.py` comprueba que el motor del producto reproduce el CSV enviado.

## Estructura

```text
app/
  app.py            la app (Streamlit)
  modelo.py         el motor de IA (U-Nets + KRR), copia fiel de los notebooks de Kaggle
  gfs_forecast.py   descarga del GFS desde Open-Meteo (de la plantilla oficial)
  gfs_vivo.py       caché, respaldo sin internet y control de calidad del GFS
  riesgo.py         sensación térmica, noches, semáforo, zonas, índice y pago simulado
  servicio.py       une todo para la app
  mapas.py          mapas de celdas y zonas
models/             pesos v3 y v5 + PESOS_SHA256.txt
scripts/            evidencia, prueba de oro, validación del GFS en vivo
tests/              76 pruebas con pytest (sin internet)
docs/               evidencia.md, validacion_gfs.md y la figura GFS vs IA vs WRF
data/               data oficial de Kaggle (no se sube al repositorio)
cache/              GFS descargados y caché del kernel ridge (no se sube al repositorio)
```

## Límites

- **No predice nieve, granizo ni lluvia**: solo humedad, temperatura y viento.
- **El juez es el WRF**, un modelo de alta resolución, no estaciones en el campo.
- **La evidencia cubre 2 semanas de fin de junio** (temporada seca). En la temporada de lluvias el modelo no tiene datos de entrenamiento.
- **Mide la exposición al frío**, no la mortalidad de los animales.
- **El pago es una simulación**: no es un seguro ni un pago real.
- **El pastor decide.** Ayni Puna solo ayuda a decidir a tiempo.

## Referencia

Carhuancho, C., Villanueva, E., Yarlequé, C., Principe, R. E., & Castromonte, M. (2025). *Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model.* Artificial Intelligence in Geosciences, 6, 100143. https://doi.org/10.1016/j.aiig.2025.100143
