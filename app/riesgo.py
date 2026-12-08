"""
Ayni Puna · Lógica de riesgo por frío en la puna (Cordillera Blanca, Áncash).

Pregunta que responde: "¿encierro y abrigo a las crías esta noche?"

A partir de mapas a 3 km (salida del modelo IA o GFS crudo interpolado a la grilla WRF):
  1. Máscara de puna: celdas con altura >= 3800 m (ovejas, vacunos y alpacas).
  2. Sensación térmica (ST) con la fórmula de enfriamiento por viento de Environment Canada.
  3. La noche: de 18:00 a 07:00 hora de Perú, ambas incluidas (14 horas).
  4. Por celda: ST mínima de la noche, semáforo (verde / ámbar / rojo) y horas-grado de frío.
  5. Zonas de ~9 km (bloques de 3x3 celdas) con un índice de frío y un PAGO SIMULADO
     (demostración de un seguro paramétrico; no es un seguro real ni un compromiso de pago).
  6. Serie por hora de un punto ("Mi estancia") y mensajes listos para WhatsApp.

Convenciones (iguales a la data de la competencia):
  - Y: arreglo (n, 70, 35, 4) con [RH %, T K, U m/s, V m/s]. FILA 0 = SUR, columna 0 = oeste.
  - times: textos 'YYYYMMDDHH' en UTC, alineados con Y. Hora de Perú = UTC − 5 (sin horario de verano).
  - Fuentes: "ia" (nuestro modelo) y "gfs" (GFS crudo interpolado). El mismo código sirve para ambas.

Solo usa numpy y pandas. Para recalcular la calibración del disparador:
    python app/riesgo.py
"""
from __future__ import annotations

import datetime as dt
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Parámetros editables (valores por defecto)
# ---------------------------------------------------------------------------
PUNA_MIN_M = 3800        # m. Una celda es puna si su altura (dem) es >= este valor.
UMBRAL_VERDE = 0.0       # °C. ST mínima de la noche > 0 °C          -> verde
UMBRAL_ROJO = -5.0       # °C. ST mínima <= -5 °C -> rojo; en (-5, 0] -> ámbar
UMBRAL_HGF = 0.0         # °C. Horas-grado de frío = suma de max(0, UMBRAL_HGF - ST) en la noche.

# Calibración del disparador del pago simulado (función calibrar_disparador, `python app/riesgo.py`):
#   Datos: data/train.npz, Y = WRF real (no el modelo), 18 feb a 30 jun 2024.
#   Para cada noche con sus 14 horas (18:00 a 07:00 hora de Perú; 111 de 127 noches están
#   completas) se calculan las horas-grado de frío por celda (umbral 0 °C, sobre la sensación
#   térmica) y el índice de cada zona de 3x3 celdas (promedio sobre sus celdas de puna,
#   dem >= 3800 m: 1185 celdas en 202 zonas). Percentiles del índice (°C·h) por zona-noche:
#     Todas: 111 noches x 202 zonas = 22 422 zona-noches -> p50 = 0.77, p75 = 7.43, p90 = 21.35, p95 = 34.22
#     Junio:  27 noches x 202 zonas =  5 454 zona-noches -> p50 = 5.05, p75 = 17.13, p90 = 32.34, p95 = 47.22
#   DISPARADOR_POR_DEFECTO = p90 de todas las zona-noches, redondeado a 1 decimal = 21.4.
#   Con este valor activa el pago el 10.0 % de las zona-noches (19 % en junio; 6-7 % de marzo
#   a mayo), unas 20 zonas por noche en promedio (mínimo 2, máximo 77). Ojo: las zonas más
#   altas (altura media de 4700 a 5200 m, casi glaciar) lo superan en más de la mitad de las
#   noches (14 de 202 zonas) y 96 zonas nunca lo superan.
DISPARADOR_POR_DEFECTO = 21.4
MONTO_POR_ZONA = 1000    # S/ por zona que activa el pago (PAGO SIMULADO).

# ---------------------------------------------------------------------------
# Constantes fijas
# ---------------------------------------------------------------------------
TAMANO_ZONA = 3              # celdas por lado de una zona (3 x 3 celdas de 3 km ≈ 9 km)
DESFASE_PERU_H = 5           # hora de Perú = UTC − 5
HORA_INICIO_NOCHE = 18       # 18:00 hora de Perú (incluida)
HORA_FIN_NOCHE = 7           # 07:00 hora de Perú (incluida)
HORAS_POR_NOCHE = (24 - HORA_INICIO_NOCHE) + (HORA_FIN_NOCHE + 1)   # = 14
ST_T_MAX_C = 10.0            # el enfriamiento por viento solo aplica si T <= 10 °C ...
ST_VIENTO_MIN_KMH = 4.8      # ... y si el viento es >= 4.8 km/h
VIENTO_MIN_TEXTO_KMH = 5.0   # desde aquí el mensaje dice "con viento"
VIENTO_FUERTE_KMH = 30.0     # desde aquí el mensaje dice "con viento fuerte"

SIN_DATO, VERDE, AMBAR, ROJO = -1, 0, 1, 2
NOMBRES_SEMAFORO = {VERDE: "verde", AMBAR: "ámbar", ROJO: "rojo", SIN_DATO: "sin dato"}
COLORES_SEMAFORO = {VERDE: "#2e7d32", AMBAR: "#f9a825", ROJO: "#c62828", SIN_DATO: "#9e9e9e"}
FUENTES = ("ia", "gfs")

RECOMENDACIONES = {
    VERDE: "Sin frío peligroso esta noche: manejo normal y atentos al próximo aviso.",
    AMBAR: "Frío fuerte: encierra y abriga a las crías antes de las 6 pm.",
    ROJO: ("Frío peligroso: encierra y abriga a todas las crías antes de las 6 pm, "
           "con cama seca y agua que no se congele."),
    SIN_DATO: "Sin pronóstico para esta noche.",
}

_DIAS = ("lun", "mar", "mié", "jue", "vie", "sáb", "dom")
_MENOS = "−"   # signo menos tipográfico (−), más claro en WhatsApp que el guion (-)


# ---------------------------------------------------------------------------
# 1-2. Puna, unidades y sensación térmica
# ---------------------------------------------------------------------------
def mascara_puna(dem, min_m=PUNA_MIN_M, max_m=None):
    """Máscara booleana (misma forma que dem): True donde dem >= min_m (y <= max_m si se da)."""
    d = np.asarray(dem, dtype=float)
    m = d >= min_m
    if max_m is not None:
        m &= d <= max_m
    return m


def kelvin_a_celsius(t_k):
    """Temperatura en °C a partir de K."""
    return np.asarray(t_k, dtype=float) - 273.15


def viento_kmh(u, v):
    """Rapidez del viento en km/h a partir de U y V en m/s."""
    return np.hypot(np.asarray(u, dtype=float), np.asarray(v, dtype=float)) * 3.6


def sensacion_termica(t_c, v_kmh, t_max_c=ST_T_MAX_C, viento_min_kmh=ST_VIENTO_MIN_KMH):
    """
    Sensación térmica (°C), fórmula de enfriamiento por viento de Environment Canada:
        ST = 13.12 + 0.6215*T - 11.37*V**0.16 + 0.3965*T*V**0.16   (T en °C, V en km/h)
    Solo se aplica donde T <= 10 °C y V >= 4.8 km/h; en el resto, ST = T.
    Acepta escalares o arreglos (devuelve float o arreglo).
    """
    t = np.asarray(t_c, dtype=float)
    v = np.asarray(v_kmh, dtype=float)
    v016 = np.power(np.maximum(v, 0.0), 0.16)
    enfriado = 13.12 + 0.6215 * t - 11.37 * v016 + 0.3965 * t * v016
    st = np.where((t <= t_max_c) & (v >= viento_min_kmh), enfriado, t)
    return float(st) if st.ndim == 0 else st


def variables_frio(Y):
    """De Y (..., 4) = [RH, T K, U, V] devuelve (T en °C, viento en km/h, ST en °C)."""
    Y = np.asarray(Y)
    t_c = kelvin_a_celsius(Y[..., 1])
    v = viento_kmh(Y[..., 2], Y[..., 3])
    return t_c, v, sensacion_termica(t_c, v)


# ---------------------------------------------------------------------------
# 3-4. Tiempos y noches (18:00 a 07:00 hora de Perú)
# ---------------------------------------------------------------------------
def tiempos_utc(times):
    """
    Convierte times ('YYYYMMDDHH' en UTC; también acepta enteros, bytes o datetime64)
    a un arreglo numpy datetime64[h] en UTC.
    """
    arr = np.atleast_1d(np.asarray(times))
    if np.issubdtype(arr.dtype, np.datetime64):
        return arr.astype("datetime64[h]")
    s = arr.astype(str)
    if s.size and not np.all(np.char.str_len(s) == 10):
        raise ValueError("Los tiempos deben tener el formato 'YYYYMMDDHH' (UTC).")
    try:
        iso = [f"{x[0:4]}-{x[4:6]}-{x[6:8]}T{x[8:10]}" for x in s.ravel()]
        return np.array(iso, dtype="datetime64[h]").reshape(s.shape)
    except ValueError as e:
        raise ValueError(f"Hay tiempos que no son fechas válidas 'YYYYMMDDHH': {e}") from None


def texto_utc(t):
    """datetime64 (arreglo) -> lista de textos 'YYYYMMDDHH' (UTC)."""
    s = np.datetime_as_string(np.atleast_1d(np.asarray(t, dtype="datetime64[h]")), unit="h")
    return [x.replace("-", "").replace("T", "") for x in s]


def hora_peru(times):
    """Hora de Perú (UTC − 5) como datetime64[h] sin zona horaria."""
    return tiempos_utc(times) - np.timedelta64(DESFASE_PERU_H, "h")


def noche_de_cada_hora(times):
    """
    Para cada tiempo, la fecha D (datetime64[D]) de la noche a la que pertenece, o NaT si cae
    fuera de la noche (08:00 a 17:00 hora de Perú). La noche D va de D 18:00 a D+1 07:00.
    """
    loc = hora_peru(times)
    dia = loc.astype("datetime64[D]")
    h = (loc - dia).astype(np.int64)
    noche = np.where(h >= HORA_INICIO_NOCHE, dia, dia - np.timedelta64(1, "D")).astype("datetime64[D]")
    noche[(h > HORA_FIN_NOCHE) & (h < HORA_INICIO_NOCHE)] = np.datetime64("NaT")
    return noche


def _a_fecha(noche) -> dt.date:
    """Acepta datetime.date, datetime, pd.Timestamp, np.datetime64 o texto 'YYYY-MM-DD' / 'YYYYMMDD'."""
    if isinstance(noche, dt.datetime):
        return noche.date()
    if isinstance(noche, dt.date):
        return noche
    if isinstance(noche, np.datetime64):
        return noche.astype("datetime64[D]").tolist()
    if isinstance(noche, str):
        for fmt in ("%Y-%m-%d", "%Y%m%d", "%d/%m/%Y"):
            try:
                return dt.datetime.strptime(noche.strip(), fmt).date()
            except ValueError:
                pass
    raise ValueError(f"No entiendo la fecha de la noche: {noche!r}. Usa datetime.date o 'YYYY-MM-DD'.")


def horas_utc_noche(noche):
    """Las 14 horas UTC ('YYYYMMDDHH') de la noche D: de D 23:00 UTC a D+1 12:00 UTC."""
    d = np.datetime64(_a_fecha(noche), "D")
    inicio = d + np.timedelta64(HORA_INICIO_NOCHE + DESFASE_PERU_H, "h")
    return texto_utc(inicio + np.arange(HORAS_POR_NOCHE) * np.timedelta64(1, "h"))


def indices_noche(times, noche):
    """
    Índices (en times) de las horas de la noche D, ordenados en el tiempo.
    Si una hora se repite en times, se usa su primera aparición. Arreglo vacío si no hay horas.
    """
    t = tiempos_utc(times)
    d = np.datetime64(_a_fecha(noche), "D")
    idx = np.flatnonzero(noche_de_cada_hora(t) == d)
    if idx.size == 0:
        return idx
    idx = idx[np.argsort(t[idx], kind="stable")]
    _, primeros = np.unique(t[idx], return_index=True)
    return idx[np.sort(primeros)]


def etiqueta_noche(noche, horas_presentes=None):
    """Texto corto para la interfaz, p. ej. 'Noche del lun 10/06 al mar 11/06/2024'."""
    d = _a_fecha(noche)
    d2 = d + dt.timedelta(days=1)
    txt = f"Noche del {_DIAS[d.weekday()]} {d:%d/%m} al {_DIAS[d2.weekday()]} {d2:%d/%m/%Y}"
    if horas_presentes is not None and horas_presentes < HORAS_POR_NOCHE:
        txt += f" ({horas_presentes} de {HORAS_POR_NOCHE} h)"
    return txt


def listar_noches(times):
    """
    Noches cubiertas por times (al menos 1 hora). DataFrame ordenado por fecha, con columnas:
      noche (datetime.date, fecha local de inicio D), horas_presentes (0-14),
      completa (bool, las 14 horas), etiqueta (texto para la interfaz).
    """
    t = tiempos_utc(times)
    noches = noche_de_cada_hora(t)
    ok = ~np.isnat(noches)
    pares = set(zip(noches[ok].tolist(), t[ok].tolist()))   # (fecha, hora) sin repetidos
    conteo = Counter(d for d, _ in pares)
    filas = [{"noche": d, "horas_presentes": n, "completa": n == HORAS_POR_NOCHE,
              "etiqueta": etiqueta_noche(d, n)} for d, n in sorted(conteo.items())]
    return pd.DataFrame(filas, columns=["noche", "horas_presentes", "completa", "etiqueta"])


# ---------------------------------------------------------------------------
# 5-7. Semáforo y horas-grado de frío
# ---------------------------------------------------------------------------
def clasificar_semaforo(st, umbral_verde=UMBRAL_VERDE, umbral_rojo=UMBRAL_ROJO):
    """
    Código del semáforo: VERDE=0 si st > umbral_verde, ROJO=2 si st <= umbral_rojo,
    ÁMBAR=1 en (umbral_rojo, umbral_verde], SIN_DATO=-1 si st es NaN.
    Escalar -> int; arreglo -> arreglo int8.
    """
    x = np.asarray(st, dtype=float)
    cod = np.where(x > umbral_verde, VERDE, AMBAR)
    cod = np.where(x <= umbral_rojo, ROJO, cod)
    cod = np.where(np.isnan(x), SIN_DATO, cod).astype(np.int8)
    return int(cod) if cod.ndim == 0 else cod


def nombre_semaforo(codigo):
    """Código -> 'verde' / 'ámbar' / 'rojo' / 'sin dato'. Escalar -> str; arreglo -> arreglo de textos."""
    c = np.asarray(codigo)
    if c.ndim == 0:
        return NOMBRES_SEMAFORO.get(int(c), "sin dato")
    return np.array([NOMBRES_SEMAFORO.get(int(k), "sin dato") for k in c.ravel()], dtype=object).reshape(c.shape)


def recomendacion(semaforo):
    """Recomendación de una línea para la interfaz, según el código del semáforo."""
    return RECOMENDACIONES.get(int(semaforo), RECOMENDACIONES[SIN_DATO])


def horas_grado_frio(st_horas, umbral=UMBRAL_HGF, eje=0):
    """Suma sobre las horas (eje 0) de max(0, umbral - ST). Las horas sin dato (NaN) no suman."""
    st = np.asarray(st_horas, dtype=float)
    return np.nansum(np.maximum(0.0, umbral - st), axis=eje)


def _mapas_desde_indices(Y, t, idx, umbral_verde, umbral_rojo, umbral_hgf):
    """Mapas por celda de una fuente para las horas idx de una noche."""
    t_c, v, st = variables_frio(np.asarray(Y[idx], dtype=float))           # (h, filas, cols)
    k = np.argmin(np.where(np.isnan(st), np.inf, st), axis=0)[None]        # hora de la ST mínima
    st_min = np.take_along_axis(st, k, axis=0)[0]
    return {
        "disponible": True,
        "motivo": "",
        "horas_presentes": int(idx.size),
        "completa": int(idx.size) == HORAS_POR_NOCHE,
        "horas_utc": texto_utc(t[idx]),
        "st_min": st_min,
        "semaforo": clasificar_semaforo(st_min, umbral_verde, umbral_rojo),
        "horas_grado": horas_grado_frio(st, umbral_hgf),
        "t_min": np.fmin.reduce(t_c, axis=0),
        "viento_max": np.fmax.reduce(v, axis=0),
        "viento_en_st_min": np.take_along_axis(v, k, axis=0)[0],
    }


def mapas_noche(Y, times, noche, *, umbral_verde=UMBRAL_VERDE, umbral_rojo=UMBRAL_ROJO,
                umbral_hgf=UMBRAL_HGF):
    """
    Mapas por celda de UNA fuente para la noche D. Devuelve un dict con:
      st_min (filas, cols) ST mínima de la noche en °C · semaforo (int8, códigos 0/1/2)
      horas_grado (°C·h) · t_min (°C) · viento_max (km/h) · viento_en_st_min (km/h, a la hora
      de la ST mínima) · horas_presentes · completa · horas_utc · disponible · motivo.
    Error (ValueError) si times no tiene ninguna hora de esa noche.
    """
    Y = _validar_Y(Y, times, "Y")
    t = tiempos_utc(times)
    idx = indices_noche(t, noche)
    if idx.size == 0:
        raise ValueError(f"No hay horas de la noche {_a_fecha(noche)} en times.")
    return _mapas_desde_indices(Y, t, idx, umbral_verde, umbral_rojo, umbral_hgf)


def _mapas_vacios(forma, motivo):
    vacio = np.full(forma, np.nan)
    return {
        "disponible": False, "motivo": motivo, "horas_presentes": 0, "completa": False,
        "horas_utc": [], "st_min": vacio, "semaforo": np.full(forma, SIN_DATO, dtype=np.int8),
        "horas_grado": vacio.copy(), "t_min": vacio.copy(), "viento_max": vacio.copy(),
        "viento_en_st_min": vacio.copy(),
    }


def _validar_Y(Y, times, nombre):
    Y = np.asarray(Y)
    if Y.ndim != 4 or Y.shape[-1] != 4:
        raise ValueError(f"{nombre} debe tener forma (n, filas, columnas, 4); tiene {Y.shape}.")
    n_t = np.atleast_1d(np.asarray(times)).shape[0]
    if Y.shape[0] != n_t:
        raise ValueError(f"{nombre} tiene {Y.shape[0]} horas, pero sus times tienen {n_t}.")
    return Y


# ---------------------------------------------------------------------------
# 8. Zonas de 3x3 celdas (~9 km)
# ---------------------------------------------------------------------------
def forma_grilla_zonas(forma=(70, 35), tam_zona=TAMANO_ZONA):
    """Forma de la grilla de zonas: (ceil(filas/3), ceil(cols/3)) = (24, 12) para 70x35."""
    return (-(-int(forma[0]) // tam_zona), -(-int(forma[1]) // tam_zona))


def ids_zona_por_celda(forma=(70, 35), tam_zona=TAMANO_ZONA):
    """Arreglo (filas, cols) con el id de zona de cada celda: zona_fila * n_zonas_col + zona_col."""
    _, zc = forma_grilla_zonas(forma, tam_zona)
    filas = np.arange(forma[0]) // tam_zona
    cols = np.arange(forma[1]) // tam_zona
    return filas[:, None] * zc + cols[None, :]


def expandir_zonas(grilla, forma=(70, 35), tam_zona=TAMANO_ZONA):
    """Pasa un arreglo por zona (24, 12) a la grilla de celdas (70, 35), para pintarlo en un mapa."""
    g = np.asarray(grilla)
    return np.repeat(np.repeat(g, tam_zona, axis=0), tam_zona, axis=1)[: forma[0], : forma[1]]


def _bloques(a, tam_zona, relleno=np.nan):
    """(filas, cols) -> (zonas_fila, zonas_col, tam*tam), rellenando los bloques incompletos."""
    a = np.asarray(a, dtype=float)
    zf, zc = forma_grilla_zonas(a.shape, tam_zona)
    p = np.full((zf * tam_zona, zc * tam_zona), relleno, dtype=float)
    p[: a.shape[0], : a.shape[1]] = a
    return p.reshape(zf, tam_zona, zc, tam_zona).swapaxes(1, 2).reshape(zf, zc, tam_zona * tam_zona)


def agregar_por_zona(valores, mascara, tam_zona=TAMANO_ZONA):
    """
    Agrega un mapa por celda en zonas, usando SOLO las celdas con mascara True.
    Devuelve (media, minimo, n) con forma (zonas_fila, zonas_col); NaN donde no hay celdas.
    """
    v = np.where(np.asarray(mascara, dtype=bool), np.asarray(valores, dtype=float), np.nan)
    b = _bloques(v, tam_zona)
    n = np.sum(~np.isnan(b), axis=-1)
    media = np.divide(np.nansum(b, axis=-1), n, out=np.full(n.shape, np.nan), where=n > 0)
    return media, np.fmin.reduce(b, axis=-1), n


def _bordes(c):
    """Bordes de las celdas a partir de sus centros (n -> n + 1)."""
    c = np.asarray(c, dtype=float).ravel()
    if c.size < 2:
        return np.array([c[0], c[0]])
    medio = (c[:-1] + c[1:]) / 2
    return np.concatenate([[c[0] - (c[1] - c[0]) / 2], medio, [c[-1] + (c[-1] - c[-2]) / 2]])


def geometria_zonas(dem, wrf_lats, wrf_lons, mascara=None, tam_zona=TAMANO_ZONA):
    """
    Datos fijos de cada zona, como arreglos (zonas_fila, zonas_col): zona_fila, zona_col,
    n_celdas_puna, altura_media (solo celdas de puna), lat y lon del centro del bloque, y los
    bordes lat_sur, lat_norte, lon_oeste, lon_este (para dibujar el rectángulo de la zona).
    """
    dem = np.asarray(dem, dtype=float)
    if mascara is None:
        mascara = mascara_puna(dem)
    lats = np.asarray(wrf_lats, dtype=float).ravel()
    lons = np.asarray(wrf_lons, dtype=float).ravel()
    nf, nc = dem.shape
    if lats.size != nf or lons.size != nc:
        raise ValueError(f"wrf_lats ({lats.size}) y wrf_lons ({lons.size}) no calzan con dem {dem.shape}.")
    zf, zc = forma_grilla_zonas(dem.shape, tam_zona)
    n_puna = _bloques(np.asarray(mascara, dtype=float), tam_zona, 0.0).sum(axis=-1).astype(int)
    altura, _, _ = agregar_por_zona(dem, mascara, tam_zona)

    def centros(c, nz):
        p = np.full(nz * tam_zona, np.nan)
        p[: c.size] = c
        return np.nanmean(p.reshape(nz, tam_zona), axis=1)

    def limites(c, nz):
        b = _bordes(c)
        k = np.arange(nz)
        a, z = b[k * tam_zona], b[np.minimum((k + 1) * tam_zona, c.size)]
        return np.minimum(a, z), np.maximum(a, z)

    lat_c, lon_c = centros(lats, zf), centros(lons, zc)
    (lat_s, lat_n), (lon_o, lon_e) = limites(lats, zf), limites(lons, zc)
    fila, col = np.meshgrid(np.arange(zf), np.arange(zc), indexing="ij")
    ancho = (zf, zc)
    return {
        "zona_fila": fila, "zona_col": col, "n_celdas_puna": n_puna, "altura_media": altura,
        "lat": np.broadcast_to(lat_c[:, None], ancho).copy(),
        "lon": np.broadcast_to(lon_c[None, :], ancho).copy(),
        "lat_sur": np.broadcast_to(lat_s[:, None], ancho).copy(),
        "lat_norte": np.broadcast_to(lat_n[:, None], ancho).copy(),
        "lon_oeste": np.broadcast_to(lon_o[None, :], ancho).copy(),
        "lon_este": np.broadcast_to(lon_e[None, :], ancho).copy(),
    }


_COLS_GEO = ["zona_fila", "zona_col", "n_celdas_puna", "altura_media", "lat", "lon",
             "lat_sur", "lat_norte", "lon_oeste", "lon_este"]


def tabla_zonas(dem, wrf_lats, wrf_lons, puna_min_m=PUNA_MIN_M, tam_zona=TAMANO_ZONA, puna_max_m=None):
    """DataFrame con la geometría de las zonas que tienen al menos una celda de puna."""
    mascara = mascara_puna(dem, puna_min_m, puna_max_m)
    geo = geometria_zonas(dem, wrf_lats, wrf_lons, mascara, tam_zona)
    return _tabla_base(geo, geo["n_celdas_puna"] > 0)


def _tabla_base(geo, sel):
    df = pd.DataFrame({c: geo[c][sel] for c in _COLS_GEO})
    df.insert(0, "zona", [f"Z{a:02d}-{b:02d}" for a, b in zip(df["zona_fila"], df["zona_col"])])
    return df


# ---------------------------------------------------------------------------
# 9. Pago SIMULADO (demostración de seguro paramétrico, no es un pago real)
# ---------------------------------------------------------------------------
def pago_simulado(indice, disparador=DISPARADOR_POR_DEFECTO, monto_por_zona=MONTO_POR_ZONA):
    """
    PAGO SIMULADO: una zona activa el pago si su índice (horas-grado de frío) > disparador.
    Devuelve (activa, monto): monto = monto_por_zona si activa, si no 0. Índice NaN -> no activa.
    Escalar -> (bool, float); arreglo -> (arreglo bool, arreglo float).
    """
    ind = np.asarray(indice, dtype=float)
    activa = ind > disparador
    monto = np.where(activa, float(monto_por_zona), 0.0)
    if ind.ndim == 0:
        return bool(activa), float(monto)
    return activa, monto


def _zonas_de_fuente(mapas, mascara, tam_zona, umbral_verde, umbral_rojo, disparador, monto_por_zona):
    indice, _, _ = agregar_por_zona(mapas["horas_grado"], mascara, tam_zona)
    st_media, st_peor, _ = agregar_por_zona(mapas["st_min"], mascara, tam_zona)
    activa, monto = pago_simulado(indice, disparador, monto_por_zona)
    return {"indice": indice, "st_min_media": st_media, "st_min_peor": st_peor,
            "semaforo": clasificar_semaforo(st_media, umbral_verde, umbral_rojo),
            "dispara": activa, "monto": monto}


# ---------------------------------------------------------------------------
# 10. Evaluación de una noche para las dos fuentes (IA y GFS) con el mismo código
# ---------------------------------------------------------------------------
def evaluar_noche(Y_ia, Y_gfs, times, noche, dem, wrf_lats, wrf_lons, *, times_gfs=None,
                  puna_min_m=PUNA_MIN_M, puna_max_m=None, umbral_verde=UMBRAL_VERDE,
                  umbral_rojo=UMBRAL_ROJO, umbral_hgf=UMBRAL_HGF,
                  disparador=DISPARADOR_POR_DEFECTO, monto_por_zona=MONTO_POR_ZONA,
                  tam_zona=TAMANO_ZONA):
    """
    Evalúa la noche D (18:00 a 07:00 hora de Perú) para la salida IA y/o el GFS interpolado.

    Y_ia, Y_gfs: (n, 70, 35, 4) [RH, T K, U, V], fila 0 = sur. Cualquiera puede ser None (no ambas).
    times: 'YYYYMMDDHH' UTC alineados con Y_ia (y con Y_gfs si times_gfs es None).
    times_gfs: opcional, si Y_gfs tiene su propio eje de tiempo.

    Devuelve un dict con:
      noche (datetime.date), etiqueta_noche, parametros (dict), mascara_puna (70, 35) bool,
      fuentes_disponibles (lista: "ia" y/o "gfs"),
      mapas: {"ia": {...}, "gfs": {...}}, cada uno con los mapas por celda (70, 35):
             st_min, semaforo, horas_grado, t_min, viento_max, viento_en_st_min; y por zona
             (24, 12): indice_zona, semaforo_zona, dispara_zona; más disponible, motivo,
             horas_presentes, completa, horas_utc. Si la fuente no está: mapas NaN, semáforo -1.
      zonas: DataFrame, una fila por zona con puna, columnas: zona, zona_fila, zona_col,
             n_celdas_puna, altura_media, lat, lon, lat_sur, lat_norte, lon_oeste, lon_este y,
             para cada fuente s en (ia, gfs): indice_s, st_min_media_s, st_min_peor_s,
             semaforo_s (código 0/1/2, -1 sin dato), semaforo_nombre_s, dispara_s, monto_s
             (PAGO SIMULADO); y diferencia_indice (ia − gfs).
      resumen: {"ia": {...}, "gfs": {...}} con disponible, motivo, horas_presentes, completa,
             zonas_total, zonas_en_rojo, zonas_en_ambar, zonas_en_verde, zonas_que_disparan,
             monto_total_simulado, celdas_puna, celdas_puna_en_rojo, st_min_puna, indice_max.
             Si una fuente no está, disponible=False y los conteos en 0.
    """
    if Y_ia is None and Y_gfs is None:
        raise ValueError("Falta la salida: entrega Y_ia, Y_gfs o ambas.")
    d = _a_fecha(noche)
    dem = np.asarray(dem, dtype=float)
    forma = dem.shape
    mascara = mascara_puna(dem, puna_min_m, puna_max_m)
    geo = geometria_zonas(dem, wrf_lats, wrf_lons, mascara, tam_zona)
    sel = geo["n_celdas_puna"] > 0
    forma_z = sel.shape

    entradas = {"ia": (Y_ia, times), "gfs": (Y_gfs, times if times_gfs is None else times_gfs)}
    mapas, zonas = {}, {}
    for s, (Y, t) in entradas.items():
        if Y is None:
            mapas[s] = _mapas_vacios(forma, "no se entregó esta fuente")
            continue
        Y = _validar_Y(Y, t, f"Y_{s}")
        if Y.shape[1:3] != forma:
            raise ValueError(f"Y_{s} tiene grilla {Y.shape[1:3]} y dem {forma}.")
        tu = tiempos_utc(t)
        idx = indices_noche(tu, d)
        if idx.size == 0:
            mapas[s] = _mapas_vacios(forma, "no hay horas de esta noche en esta fuente")
        else:
            mapas[s] = _mapas_desde_indices(Y, tu, idx, umbral_verde, umbral_rojo, umbral_hgf)
    disponibles = [s for s in FUENTES if mapas[s]["disponible"]]
    if not disponibles:
        raise ValueError(f"Ninguna fuente tiene horas de la noche {d}.")

    for s in FUENTES:
        if mapas[s]["disponible"]:
            zonas[s] = _zonas_de_fuente(mapas[s], mascara, tam_zona, umbral_verde, umbral_rojo,
                                        disparador, monto_por_zona)
        else:
            nan_z = np.full(forma_z, np.nan)
            zonas[s] = {"indice": nan_z, "st_min_media": nan_z.copy(), "st_min_peor": nan_z.copy(),
                        "semaforo": np.full(forma_z, SIN_DATO, dtype=np.int8),
                        "dispara": np.zeros(forma_z, dtype=bool), "monto": np.zeros(forma_z)}
        mapas[s]["indice_zona"] = zonas[s]["indice"]
        mapas[s]["semaforo_zona"] = zonas[s]["semaforo"]
        mapas[s]["dispara_zona"] = zonas[s]["dispara"]

    df = _tabla_base(geo, sel)
    for nombre in ("indice", "st_min_media", "st_min_peor", "semaforo", "semaforo_nombre", "dispara", "monto"):
        for s in FUENTES:
            if nombre == "semaforo_nombre":
                df[f"{nombre}_{s}"] = nombre_semaforo(zonas[s]["semaforo"][sel])
            else:
                df[f"{nombre}_{s}"] = zonas[s][nombre][sel]
    df["diferencia_indice"] = df["indice_ia"] - df["indice_gfs"]

    resumen = {s: _resumen_fuente(mapas[s], zonas[s], sel, mascara) for s in FUENTES}
    parametros = {"puna_min_m": puna_min_m, "puna_max_m": puna_max_m, "umbral_verde": umbral_verde,
                  "umbral_rojo": umbral_rojo, "umbral_hgf": umbral_hgf, "disparador": disparador,
                  "monto_por_zona": monto_por_zona, "tam_zona": tam_zona}
    return {
        "noche": d,
        "etiqueta_noche": etiqueta_noche(d, max(mapas[s]["horas_presentes"] for s in disponibles)),
        "parametros": parametros,
        "mascara_puna": mascara,
        "fuentes_disponibles": disponibles,
        "mapas": mapas,
        "zonas": df,
        "resumen": resumen,
    }


def _resumen_fuente(m, z, sel, mascara):
    n_celdas = int(mascara.sum())
    base = {"disponible": m["disponible"], "motivo": m["motivo"], "horas_presentes": m["horas_presentes"],
            "completa": m["completa"], "zonas_total": int(sel.sum()), "celdas_puna": n_celdas}
    if not m["disponible"]:
        return {**base, "zonas_en_rojo": 0, "zonas_en_ambar": 0, "zonas_en_verde": 0,
                "zonas_que_disparan": 0, "monto_total_simulado": 0.0, "celdas_puna_en_rojo": 0,
                "st_min_puna": float("nan"), "indice_max": float("nan")}
    sem = z["semaforo"][sel]
    st_puna = m["st_min"][mascara]
    ind = z["indice"][sel]
    return {
        **base,
        "zonas_en_rojo": int(np.sum(sem == ROJO)),
        "zonas_en_ambar": int(np.sum(sem == AMBAR)),
        "zonas_en_verde": int(np.sum(sem == VERDE)),
        "zonas_que_disparan": int(np.sum(z["dispara"][sel])),
        "monto_total_simulado": float(np.sum(z["monto"][sel])),
        "celdas_puna_en_rojo": int(np.sum(m["semaforo"][mascara] == ROJO)),
        "st_min_puna": float(np.nanmin(st_puna)) if np.any(np.isfinite(st_puna)) else float("nan"),
        "indice_max": float(np.nanmax(ind)) if np.any(np.isfinite(ind)) else float("nan"),
    }


# ---------------------------------------------------------------------------
# 11. "Mi estancia": serie por hora de un punto
# ---------------------------------------------------------------------------
def celda_mas_cercana(lat, lon, wrf_lats, wrf_lons):
    """(i, j) de la celda WRF más cercana a (lat, lon). i = fila (0 = sur), j = columna (0 = oeste)."""
    i = int(np.argmin(np.abs(np.asarray(wrf_lats, dtype=float).ravel() - float(lat))))
    j = int(np.argmin(np.abs(np.asarray(wrf_lons, dtype=float).ravel() - float(lon))))
    return i, j


def en_dominio(lat, lon, wrf_lats, wrf_lons):
    """True si (lat, lon) cae dentro de la grilla WRF (hasta media celda fuera del borde)."""
    bl, bo = _bordes(wrf_lats), _bordes(wrf_lons)
    return bool(bl.min() <= float(lat) <= bl.max() and bo.min() <= float(lon) <= bo.max())


def serie_punto(i, j, times, Y_ia=None, Y_gfs=None, *, times_gfs=None, noche=None):
    """
    Serie por hora de la celda (i, j) para cada fuente. DataFrame ordenado en el tiempo con:
      hora_utc ('YYYYMMDDHH'), hora_peru (datetime sin zona, UTC − 5), noche (datetime.date o
      None si la hora cae de día), y para s en (ia, gfs): T_c_s (°C), viento_kmh_s, ST_s (°C).
    Las columnas de una fuente que no se entregó quedan en NaN. Con noche=D, solo esas horas.
    """
    partes = []
    for s, Y, t in (("ia", Y_ia, times), ("gfs", Y_gfs, times if times_gfs is None else times_gfs)):
        if Y is None:
            continue
        Y = _validar_Y(Y, t, f"Y_{s}")
        t_c, v, st = variables_frio(np.asarray(Y[:, i, j, :], dtype=float))
        indice = pd.DatetimeIndex(tiempos_utc(t).astype("datetime64[ns]"), name="t")
        df = pd.DataFrame({f"T_c_{s}": t_c, f"viento_kmh_{s}": v, f"ST_{s}": st}, index=indice)
        partes.append(df[~df.index.duplicated(keep="first")])
    if not partes:
        raise ValueError("Falta la salida: entrega Y_ia, Y_gfs o ambas.")
    df = pd.concat(partes, axis=1).sort_index()
    t = df.index.values.astype("datetime64[h]")
    noches = noche_de_cada_hora(t)
    out = pd.DataFrame({
        "hora_utc": texto_utc(t),
        "hora_peru": pd.to_datetime(t - np.timedelta64(DESFASE_PERU_H, "h")),
        "noche": [None if np.isnat(x) else x.tolist() for x in noches],
    })
    for s in FUENTES:
        for c in (f"T_c_{s}", f"viento_kmh_{s}", f"ST_{s}"):
            out[c] = df[c].to_numpy() if c in df.columns else np.nan
    if noche is not None:
        out = out[noches == np.datetime64(_a_fecha(noche), "D")]
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 12. Mensajes (WhatsApp y una línea para la interfaz)
# ---------------------------------------------------------------------------
def texto_temperatura(x):
    """'−7 °C' / '3 °C' (entero, con el signo menos tipográfico)."""
    n = int(round(float(x)))
    return f"{_MENOS}{abs(n)} °C" if n < 0 else f"{n} °C"


def _texto_viento(v):
    if v is None or not np.isfinite(float(v)) or float(v) < VIENTO_MIN_TEXTO_KMH:
        return ""
    return " con viento fuerte" if float(v) >= VIENTO_FUERTE_KMH else " con viento"


def mensaje_whatsapp(st_min, viento_kmh=None, semaforo=None, *, lugar="tu zona", remitente="Ayni Puna",
                     umbral_verde=UMBRAL_VERDE, umbral_rojo=UMBRAL_ROJO):
    """
    Mensaje corto y simple para WhatsApp, a partir de la ST mínima de la noche en el punto (°C),
    el viento (km/h, idealmente a la hora de la mínima) y el semáforo (si es None, se calcula).
    Ejemplo (ámbar): 'Ayni Puna: Esta noche hasta −3 °C con viento en tu zona. Encierra y abriga
    a las crías antes de las 6 pm.'
    """
    if st_min is None or not np.isfinite(float(st_min)):
        semaforo = SIN_DATO
    elif semaforo is None:
        semaforo = clasificar_semaforo(st_min, umbral_verde, umbral_rojo)
    semaforo = int(semaforo)
    if semaforo == SIN_DATO:
        cuerpo = f"No tenemos pronóstico para {lugar} esta noche. Sigue atento al próximo aviso."
    else:
        temp, viento = texto_temperatura(st_min), _texto_viento(viento_kmh)
        if semaforo == ROJO:
            cuerpo = (f"ALERTA DE FRÍO. Esta noche hasta {temp}{viento} en {lugar}. "
                      "Encierra y abriga a todas las crías antes de las 6 pm. "
                      "Pon cama seca (paja o pellejos) y deja agua que no se congele.")
        elif semaforo == AMBAR:
            cuerpo = (f"Esta noche hasta {temp}{viento} en {lugar}. "
                      "Encierra y abriga a las crías antes de las 6 pm.")
        else:
            cuerpo = (f"Esta noche la mínima será de {temp}{viento} en {lugar}. "
                      "No se espera frío peligroso: manejo normal. Sigue atento al próximo aviso.")
    return f"{remitente}: {cuerpo}" if remitente else cuerpo


def mensaje_celda(resultado, i, j, fuente="ia", *, lugar="tu zona", remitente="Ayni Puna"):
    """Mensaje de WhatsApp para la celda (i, j) usando el resultado de evaluar_noche."""
    m = resultado["mapas"][fuente]
    return mensaje_whatsapp(m["st_min"][i, j], m["viento_en_st_min"][i, j], m["semaforo"][i, j],
                            lugar=lugar, remitente=remitente)


# ---------------------------------------------------------------------------
# 13. Calibración del disparador con el WRF real (train)
# ---------------------------------------------------------------------------
def indices_por_noche(Y, times, dem, *, puna_min_m=PUNA_MIN_M, puna_max_m=None, umbral_hgf=UMBRAL_HGF,
                      tam_zona=TAMANO_ZONA, solo_completas=True):
    """
    Índice de cada zona con puna en cada noche (por defecto solo noches con sus 14 horas).
    DataFrame con columnas: noche (datetime.date), zona, zona_fila, zona_col, indice.
    """
    Y = _validar_Y(Y, times, "Y")
    t = tiempos_utc(times)
    mascara = mascara_puna(dem, puna_min_m, puna_max_m)
    n_puna = _bloques(mascara.astype(float), tam_zona, 0.0).sum(axis=-1)
    zf_idx, zc_idx = np.nonzero(n_puna > 0)
    nombres = [f"Z{a:02d}-{b:02d}" for a, b in zip(zf_idx, zc_idx)]
    noches = listar_noches(t)
    if solo_completas:
        noches = noches[noches["completa"]]
    partes = []
    for d in noches["noche"]:
        idx = indices_noche(t, d)
        _, _, st = variables_frio(np.asarray(Y[idx], dtype=float))
        indice, _, _ = agregar_por_zona(horas_grado_frio(st, umbral_hgf), mascara, tam_zona)
        partes.append(pd.DataFrame({"noche": d, "zona": nombres, "zona_fila": zf_idx,
                                    "zona_col": zc_idx, "indice": indice[zf_idx, zc_idx]}))
    if not partes:
        return pd.DataFrame(columns=["noche", "zona", "zona_fila", "zona_col", "indice"])
    return pd.concat(partes, ignore_index=True)


def calibrar_disparador(Y, times, dem, *, percentiles=(50, 75, 90, 95), mes=6, **opciones):
    """
    Percentiles del índice de zona sobre todas las zona-noches completas y solo para el mes `mes`
    (junio por defecto). El disparador sugerido es el p90 de todas, redondeado a 1 decimal.
    Devuelve dict: percentiles_todas, percentiles_mes, n_noches, n_noches_mes, n_zonas,
    n_zona_noches, n_zona_noches_mes, disparador_sugerido, tabla (DataFrame de indices_por_noche).
    """
    tabla = indices_por_noche(Y, times, dem, **opciones)
    if tabla.empty:
        raise ValueError("No hay noches completas para calibrar.")
    del_mes = np.array([d.month == mes for d in tabla["noche"]])

    def pct(x):
        return {int(p): float(v) for p, v in zip(percentiles, np.percentile(x, percentiles))} if len(x) else {}

    todas = pct(tabla["indice"].to_numpy())
    return {
        "percentiles_todas": todas,
        "percentiles_mes": pct(tabla["indice"].to_numpy()[del_mes]),
        "n_noches": int(tabla["noche"].nunique()),
        "n_noches_mes": int(tabla.loc[del_mes, "noche"].nunique()),
        "n_zonas": int(tabla["zona"].nunique()),
        "n_zona_noches": int(len(tabla)),
        "n_zona_noches_mes": int(del_mes.sum()),
        "disparador_sugerido": round(float(np.percentile(tabla["indice"], 90)), 1),
        "tabla": tabla,
    }


def _main():
    raiz = Path(__file__).resolve().parents[1]
    tren = np.load(raiz / "data" / "train.npz")
    estatico = np.load(raiz / "data" / "static.npz")
    res = calibrar_disparador(tren["Y"], tren["times"], estatico["dem"])
    print(f"Zonas con puna: {res['n_zonas']}")
    print(f"Todas: {res['n_noches']} noches completas, {res['n_zona_noches']} zona-noches")
    print("  " + ", ".join(f"p{p} = {v:.2f}" for p, v in res["percentiles_todas"].items()))
    print(f"Junio: {res['n_noches_mes']} noches completas, {res['n_zona_noches_mes']} zona-noches")
    print("  " + ", ".join(f"p{p} = {v:.2f}" for p, v in res["percentiles_mes"].items()))
    print(f"Disparador sugerido (p90 de todas, 1 decimal): {res['disparador_sugerido']}")


if __name__ == "__main__":
    _main()
