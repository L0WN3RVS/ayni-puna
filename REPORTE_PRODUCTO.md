# Reporte del producto · Ayni Puna

**Integrantes:** _[Nombre 1], [Nombre 2], [Nombre 3], [Nombre 4]_
**Producto:** se ejecuta en local, ver [README](README.md) (`streamlit run app/app.py`)
**Video pitch:** _[link]_

---

## 1. ¿Qué modelo o arquitectura usaron?

Un **híbrido de redes U-Net y kernel ridge** que corrige el GFS. Todas las piezas parten de la misma base: el GFS interpolado (bilineal) a la malla de 3 km más el sesgo medio GFS → WRF de cada hora, y aprenden la corrección.

- **12 U-Nets** (4 variantes × 3 semillas). Entradas: 9 horas de GFS alrededor de la hora pedida (t−6 a t+2), la hora UTC (seno/coseno o one-hot), 9 capas de terreno sacadas del DEM oficial (altura, pendientes, relieve local a 3 escalas, latitud, longitud) y, en las variantes v5, 4 "fotos" del GFS del inicio del día. Las variantes G añaden un contexto global de todo el dominio. Pérdida: MSE sobre la corrección normalizada.
- **Kernel ridge regional x3**: kernel RBF por bloques (6 particiones del dominio + 1 global) con 3 juegos de pesos por variable.
- **Mezcla final:** 0.25 · U-Nets v3 + 0.25 · U-Nets v5 + 0.5 · KRR, con la humedad recortada entre 0 y 100 %.
- **Validación:** corte temporal, del 16 al 30 de junio de 2024 (nunca un split aleatorio). Luego los modelos finales se entrenan con toda la data.

| | |
|---|---|
| Arquitectura | 12 U-Nets (BASE = 48) + kernel ridge regional x3 |
| Parámetros / tamaño de los pesos | 69.2 M parámetros en las 12 U-Nets · 288 MB en `models/` (huellas SHA-256 en `models/PESOS_SHA256.txt`) |
| Score en el leaderboard público | **0.51212** |
| Score en tu validación local | 0.473 solo con las U-Nets, fuera de muestra (16–30 jun 2024). El GFS crudo da −0.164 en el mismo periodo |
| Tiempo de inferencia (24 horas de pronóstico) y hardware | ~25 s en CPU (laptop con Windows, sin GPU); las 102 horas que baja la app, ~100 s. El primer arranque ajusta el kernel ridge (~5 min) y lo guarda en caché |

## 2. ¿Para quién es y qué problema le resuelve?

Para las **familias pastoras de la puna de la Cordillera Blanca** (alpacas, ovejas y vacunos sobre los 3,800 m), y para los promotores de las agencias agrarias y las comunidades que les avisan.

Hoy deciden con el pronóstico de la radio o de apps globales, hechas con modelos de ~28 km que "aplanan" la cordillera. En la puna ese pronóstico sale unos 2 °C más caliente de lo real y **no avisa la mayoría de las heladas**. Con Ayni Puna, la familia sabe en la tarde si esa noche su estancia pasa a rojo y **encierra y abriga a las crías antes de las 6 pm**.

## 3. ¿Cuál es la propuesta de valor del producto?

Un aviso de helada **para tu estancia**, no para tu provincia: el semáforo de la noche a 3 km y un mensaje listo para WhatsApp. En la prueba fuera de muestra, en la puna avisa **74 de cada 100 heladas reales (el GFS crudo, 38)** y baja las falsas alarmas del 53 % al 17 %.

## 4. ¿Por qué tu producto es diferente a algo usual?

- **Responde una decisión, no muestra un mapa del clima.** Dice "rojo: encierra y abriga a las crías antes de las 6 pm", con la sensación térmica (frío + viento) y la hora más fría.
- **3 km, hechos para la cordillera.** Una app común usa 25–30 km; nosotros corregimos el GFS con el relieve real.
- **Muestra la diferencia.** Con un interruptor se ve cómo cambia la decisión entre nuestra IA y el GFS crudo, y la pestaña *Evidencia* enseña cuánto acierta cada uno.
- **Llega a donde no hay internet.** El promotor copia el mensaje y lo reenvía por WhatsApp. La app también funciona sin conexión con el último pronóstico guardado.
- **Abre la puerta a una alerta que paga.** Un índice de horas-grado de frío por zona de 9 km podría activar un fondo comunal o un seguro paramétrico (en la app es una simulación).

## 5. ¿Cómo usa el producto la salida de tu modelo?

1. **GFS de hoy:** `app/gfs_vivo.py` baja de Open-Meteo el GFS (17×13) de las últimas 30 h y las próximas 72 h, revisa unidades, huecos y horas UTC, y lo guarda en `cache/gfs/`. Si Open-Meteo falla, usa la última descarga y lo dice en pantalla.
2. **Nuestra IA:** `app/modelo.py` corre el mismo modelo del envío final, con los mismos pesos, y devuelve RH, T, U y V a 3 km (70×35) hora por hora.
3. **Riesgo:** `app/riesgo.py` calcula la sensación térmica (fórmula de Environment Canada), toma la mínima de cada noche (6 pm a 7 am, hora de Perú) en cada celda de puna, la pinta en un semáforo (umbrales editables) y suma un índice de horas-grado por zona de 3×3 celdas.
4. **App (Streamlit):** cinco pestañas: *Esta noche* (mapa y resumen), *Mi estancia* (recomendación, curva hora por hora y mensaje de WhatsApp), *La alerta que paga* (simulación), *Evidencia* y *Cómo funciona y límites*. Todo se calcula también con el GFS crudo para comparar.

No usamos LLMs ni otras fuentes de datos: todo sale del GFS y de nuestro modelo.

## 6. Limitaciones y próximos pasos

**Limitaciones**
- No predice nieve, granizo ni lluvia; solo humedad, temperatura y viento.
- La referencia es el WRF (un modelo), no estaciones en el campo.
- Se entrenó con febrero a junio. La temporada de lluvias (diciembre a marzo) está poco representada y la evidencia cubre solo 2 semanas de la temporada seca.
- Sobre los 4,500 m, donde más hiela, todavía falla 1 de cada 5 noches.
- Mide la exposición al frío, no la mortalidad de los animales. El pago es una simulación.

**Próximos pasos**
- Validar con estaciones del SENAMHI y con registros de pérdidas de crías de las comunidades.
- Mandar la alerta sola, por WhatsApp o SMS, a cada familia inscrita, sin que tenga que abrir la app.
- Ajustar los umbrales por especie y edad de los animales, junto con veterinarios y las propias comunidades.
- Publicar la app en un servidor y reentrenar con datos de todo el año.
