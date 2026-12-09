# Video pitch · 6 tomas

Duración objetivo: **unos 3 minutos** (~30 s por toma). Graba la pantalla a 1920×1080 con el navegador a pantalla completa en http://localhost:8501.

**Antes de grabar**

- Abre la app y pulsa **Actualizar pronóstico (GFS de hoy)** una vez para que la IA ya esté calculada (así no hay esperas de 100 s en cámara).
- Ten a mano el respaldo: si falla internet durante la grabación, activa **Demo sin internet** en la barra lateral.
- Deja los umbrales por defecto (botón *Volver a los valores por defecto*).

---

## Toma 1 · El problema (0:00–0:30)

**En pantalla:** foto o video de alpacas en la puna o una helada al amanecer; luego la figura `docs/comparacion_gfs_ia_wrf.png` (pestaña *Evidencia*, abajo).

**Voz:** «En la puna de la Cordillera Blanca, sobre los 3,800 metros, una noche de helada puede matar a las crías de alpaca. El pronóstico global, el GFS, ve la cordillera en cuadros de 28 km: aplana los cerros y, en las partes altas, pronostica unos 2 °C más de calor de los que hace en realidad. Por eso no avisa la mayoría de las heladas.»

## Toma 2 · Esta noche (0:30–1:00)

**En pantalla:** pestaña **Esta noche**. Muestra la línea "Pronóstico GFS descargado a las…" (es el pronóstico real de hoy), el mapa de semáforo de 3 km y el número de zonas en rojo y ámbar. Cambia entre **Nuestra IA** y **GFS crudo** para que se vea cómo cambia el mapa.

**Voz:** «Ayni Puna toma el GFS de hoy, lo pasa por nuestra IA y lo convierte en un mapa de 3 km. Cada cuadro es una pregunta simple: ¿encierro y abrigo a las crías esta noche? Verde, ámbar o rojo, según la sensación térmica mínima de la noche, frío más viento. Miren la diferencia con el GFS crudo.»

## Toma 3 · Mi estancia (1:00–1:30)

**En pantalla:** pestaña **Mi estancia**. Elige una estancia de puna (o toca una celda del mapa). Muestra la recomendación, la hora más fría, la curva hora por hora (IA en azul y GFS en gris) y el **mensaje listo para WhatsApp**; pulsa el botón de copiar.

**Voz:** «Cada familia busca su estancia y ve a qué hora hará más frío. Y como en la puna casi no hay internet, el promotor copia este mensaje y lo reenvía por WhatsApp a la comunidad.»

## Toma 4 · La alerta que paga (1:30–2:00)

**En pantalla:** pestaña **La alerta que paga**. Muestra las zonas que disparan con la IA frente al GFS, el monto total simulado y la frase "con el GFS crudo, N zonas … se quedarían sin pago" (si aparece). Señala el cartel **SIMULACIÓN**.

**Voz:** «Además, el índice de frío por zona podría activar un pago automático de un fondo comunal o de un seguro paramétrico. Esto es una simulación, pero muestra que con un pronóstico grueso muchas zonas que sí pasan frío se quedarían sin ayuda.»

## Toma 5 · La evidencia (2:00–2:30)

**En pantalla:** pestaña **Evidencia**: el gráfico de barras por franja de altura (GFS gris contra IA azul) y la lista de referencia.

**Voz:** «¿Funciona? Lo probamos con dos semanas de junio de 2024 que la IA no vio al entrenar, contra el WRF de alta resolución. En la puna, el GFS crudo avisa 38 de cada 100 heladas; nuestra IA, 74. El error de la mínima de la noche baja de 2.7 °C a 0.7 °C. Sobre los 4,500 metros pasamos de acertar la mitad de las noches al 82 %.»

## Toma 6 · Cómo funciona y cierre (2:30–3:00)

**En pantalla:** pestaña **Cómo funciona y límites**: el flujo GFS → IA → mapas de 3 km → riesgo, las huellas SHA-256 de los pesos y la lista de límites. Termina con el logo o el nombre del equipo.

**Voz:** «Por dentro corre exactamente el modelo de nuestro envío en Kaggle, con score 0.512: 12 U-Nets y un kernel ridge regional; las huellas de los pesos lo comprueban. No predecimos nieve ni reemplazamos al pastor: lo ayudamos a decidir a tiempo. Ayni Puna: ayuda mutua contra el frío.»
