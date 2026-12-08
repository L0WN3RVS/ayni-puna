"""
Ayni Puna · Pronóstico GFS en vivo, con caché en disco y respaldo.

Envuelve la herramienta oficial de la hackathon (gfs_forecast.py, que baja el GFS
de Open-Meteo) y le agrega lo que necesita un producto que se usa de verdad:

  * Caché en disco: cada descarga buena se guarda en
    cache/gfs/gfs_<AAAAMMDD>_<HHMM>utc.npz (hora UTC de la descarga).
    Se conservan los 30 archivos más nuevos y se borran los demás.
  * Cuida el límite de Open-Meteo: cada descarga de la grilla completa son ~221
    llamadas (5,000 por hora en el plan gratis). En modo "auto" se reusa la caché
    si tiene menos de una hora.
  * Respaldo: si Open-Meteo falla (sin internet, error HTTP, demora o datos malos),
    se usa el último pronóstico guardado y se avisa desde qué hora es.
  * Modo demo sin internet ("cache"): usa solo la caché y nunca toca la red.
  * Revisa cada descarga: forma (H, 17, 13, 4), sin NaN, horas continuas,
    rangos físicos y T en kelvin (si llega en °C, se convierte).

Formato (igual que data/train.npz):
    X     : float32 (H, 17, 13, 4) -> RH (%), T (K), U (m/s), V (m/s)
            fila 0 = norte, columna 0 = oeste
    times : str (H,) 'AAAAMMDDHH' en UTC (hora de Perú = UTC - 5, sin horario de verano)

Uso:
    from gfs_vivo import obtener_gfs, a_hora_peru
    res = obtener_gfs()                      # modo "auto"
    X, times = res["X"], res["times"]
    if res["aviso"]:
        st.warning(res["aviso"])
"""
import logging
import os
import re
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

import gfs_forecast

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# Configuración
# --------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parents[1]          # raíz del proyecto (app/..)
CARPETA_CACHE = RAIZ / "cache" / "gfs"              # se puede cambiar (p. ej. en las pruebas)
MAX_ARCHIVOS_CACHE = 30                             # archivos de caché que se conservan
HORAS_FUTURAS = 72                                  # hoy, mañana y pasado mañana hasta las 07:00
HORAS_PASADAS = 30                                  # para los rezagos del modelo y el inicio del día
TIEMPO_MAX_S = 90.0                                 # demora máxima de una descarga antes del respaldo

VARIABLES = ("RH", "T", "U", "V")
FORMA_GRILLA = (17, 13, 4)
ZONA_PERU = timezone(timedelta(hours=-5), "PET")    # Perú: UTC-5 todo el año
MODOS = ("auto", "forzar", "cache")

AVISO_RESPALDO = ("Open-Meteo no respondió: usando el pronóstico descargado a las "
                  "{hora} (hora de Perú) del {dia}")
AVISO_DEMO = ("Modo demo sin internet: usando el pronóstico descargado a las "
              "{hora} (hora de Perú) del {dia}")

_PATRON_NOMBRE = re.compile(r"^gfs_(\d{8})_(\d{4})utc\.npz$")
_CANDADO = threading.Lock()      # evita dos descargas a la vez (varias sesiones de Streamlit)
_hilo_descarga = None            # descarga en curso (puede seguir viva tras una demora)


class ErrorDatosGFS(ValueError):
    """Los datos del GFS no pasaron la revisión (forma, NaN, unidades o fechas)."""


# --------------------------------------------------------------------------
# Horas: UTC <-> Perú
# --------------------------------------------------------------------------
def _ahora_utc():
    return datetime.now(timezone.utc)


def _como_utc(dt):
    """Datetime con zona UTC. Si viene sin zona, se asume que ya está en UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _un_instante_a_peru(t):
    if isinstance(t, datetime):
        return _como_utc(t).astimezone(ZONA_PERU).replace(tzinfo=None)
    if isinstance(t, bytes):
        t = t.decode()
    return datetime.strptime(str(t).strip(), "%Y%m%d%H") - timedelta(hours=5)


def a_hora_peru(times_utc):
    """
    Pasa horas UTC a hora de Perú (UTC-5). Devuelve datetimes "naive" (sin zona).

      times_utc: un texto 'AAAAMMDDHH' (o un datetime) -> un datetime
                 una lista o arreglo de ellos           -> np.ndarray (dtype object) de datetimes
    Ejemplo: a_hora_peru(["2026120812"]) -> [datetime(2026, 12, 8, 7, 0)]
    """
    if isinstance(times_utc, (str, bytes, datetime)):
        return _un_instante_a_peru(times_utc)
    arr = np.asarray(times_utc)
    if arr.ndim == 0:
        return _un_instante_a_peru(arr.item())
    peru = [_un_instante_a_peru(t) for t in arr.ravel()]
    return np.array(peru, dtype=object).reshape(arr.shape)


def formatear_hora_peru(dt_utc):
    """Texto 'HH:MM del DD/MM' en hora de Perú. Ej.: 19:26 UTC del 08/12 -> '14:26 del 08/12'."""
    return _un_instante_a_peru(dt_utc).strftime("%H:%M del %d/%m")


def _texto_aviso(plantilla, dt_utc):
    peru = _un_instante_a_peru(dt_utc)
    return plantilla.format(hora=peru.strftime("%H:%M"), dia=peru.strftime("%d/%m"))


# --------------------------------------------------------------------------
# Revisión de los datos
# --------------------------------------------------------------------------
def buscar_huecos(times):
    """
    Horas que faltan en una serie horaria ordenada.
    Devuelve [(hora_antes, hora_despues, horas_faltantes), ...] con horas 'AAAAMMDDHH' UTC.
    """
    times = [str(t) for t in np.asarray(times).ravel()]
    huecos = []
    for antes, despues in zip(times[:-1], times[1:]):
        paso = (datetime.strptime(despues, "%Y%m%d%H")
                - datetime.strptime(antes, "%Y%m%d%H")).total_seconds() / 3600
        if paso > 1:
            huecos.append((antes, despues, int(round(paso)) - 1))
    return huecos


def revisar_gfs(X, times, ahora_utc=None, tolerancia_h=3):
    """
    Revisa que el pronóstico tenga sentido antes de usarlo. Nunca acepta datos malos
    en silencio: si algo falla, lanza ErrorDatosGFS (y así se activa el respaldo).

      * forma (H, 17, 13, 4) con H >= 1 y tantas horas como 'times'
      * sin NaN ni infinitos
      * horas 'AAAAMMDDHH' en orden y sin repetir (los huecos se informan, no se rechazan)
      * T en kelvin: si la media es < 100 se asume °C y se convierte (+273.15)
      * rangos físicos: RH en %, T en K, viento < 80 m/s, ninguna variable constante
      * si se da ahora_utc: la serie debe incluir la hora actual (± tolerancia_h)

    Devuelve (X float32, times str, huecos).
    """
    X = np.asarray(X)
    times = np.asarray(times)
    if X.ndim != 4 or X.shape[1:] != FORMA_GRILLA:
        raise ErrorDatosGFS(f"Forma inesperada del GFS: {X.shape}; se esperaba (H, 17, 13, 4).")
    if X.shape[0] == 0:
        raise ErrorDatosGFS("El pronóstico GFS llegó vacío (0 horas).")
    if times.ndim != 1 or len(times) != X.shape[0]:
        raise ErrorDatosGFS(f"Hay {X.shape[0]} horas de datos pero {times.size} fechas.")
    if not np.issubdtype(X.dtype, np.number):
        raise ErrorDatosGFS(f"Los datos del GFS no son numéricos (tipo {X.dtype}).")
    X = X.astype(np.float32)          # copia: no se modifica el arreglo original

    n_malos = int((~np.isfinite(X)).sum())
    if n_malos:
        raise ErrorDatosGFS(f"El pronóstico trae {n_malos} valores NaN o infinitos.")

    # Fechas: 'AAAAMMDDHH', en orden y sin repetir
    try:
        times = np.array([t.decode() if isinstance(t, bytes) else str(t) for t in times])
        horas = [datetime.strptime(t, "%Y%m%d%H") for t in times]
    except ValueError as error:
        raise ErrorDatosGFS(f"Fechas con formato inesperado (se esperaba 'AAAAMMDDHH'): {error}") from error
    if any(len(t) != 10 for t in times):
        raise ErrorDatosGFS("Fechas con formato inesperado (se esperaba 'AAAAMMDDHH').")
    pasos = [(b - a).total_seconds() / 3600 for a, b in zip(horas[:-1], horas[1:])]
    if any(p <= 0 for p in pasos):
        raise ErrorDatosGFS("Las horas del pronóstico están desordenadas o repetidas.")
    huecos = buscar_huecos(times)
    if huecos:
        faltan = sum(h[2] for h in huecos)
        log.warning("Al pronóstico GFS le faltan %d horas: %s", faltan,
                    ", ".join(f"{a}->{b}" for a, b, _ in huecos))

    # Guardia de unidades: T en °C en vez de K
    t_media = float(X[..., 1].mean())
    if t_media < 100:
        log.warning("La temperatura parece estar en °C (media %.1f): se pasa a kelvin.", t_media)
        X[..., 1] += 273.15

    # Rangos físicos (atrapan errores de unidades o datos basura)
    rh, t, uv = X[..., 0], X[..., 1], X[..., 2:]
    if rh.min() < -1 or rh.max() > 105:
        raise ErrorDatosGFS(f"Humedad relativa fuera de rango: {rh.min():.1f} a {rh.max():.1f} %.")
    if rh.max() <= 1.0:
        raise ErrorDatosGFS("La humedad relativa parece estar en fracción (0-1) y no en %.")
    if t.min() < 190 or t.max() > 335:
        raise ErrorDatosGFS(f"Temperatura fuera de rango: {t.min():.1f} a {t.max():.1f} K.")
    if np.abs(uv).max() > 80:
        raise ErrorDatosGFS(f"Viento fuera de rango: hasta {np.abs(uv).max():.1f} m/s.")
    for c, nombre in enumerate(VARIABLES):
        if float(X[..., c].std()) < 1e-3:
            raise ErrorDatosGFS(f"La variable {nombre} es constante en todo el pronóstico (¿datos vacíos?).")

    # La serie debe incluir la hora actual (solo para descargas recién hechas)
    if ahora_utc is not None:
        ahora = _como_utc(ahora_utc).replace(tzinfo=None)
        margen = timedelta(hours=tolerancia_h)
        if ahora < horas[0] - margen or ahora > horas[-1] + margen:
            raise ErrorDatosGFS(f"El pronóstico va de {times[0]} a {times[-1]} UTC y no incluye "
                                f"la hora actual ({ahora:%Y%m%d%H} UTC).")
    return X, times, huecos


# --------------------------------------------------------------------------
# Caché en disco
# --------------------------------------------------------------------------
def _carpeta(carpeta=None):
    """Carpeta de caché: la que se pida o CARPETA_CACHE (leída en el momento, para poder cambiarla)."""
    return Path(carpeta) if carpeta is not None else Path(CARPETA_CACHE)


def _fecha_de_nombre(ruta):
    """Hora UTC (con zona) escrita en el nombre gfs_AAAAMMDD_HHMMutc.npz, o None si no calza."""
    m = _PATRON_NOMBRE.match(Path(ruta).name)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def nombre_cache(descargado_utc):
    """Nombre del archivo de caché para una hora de descarga: gfs_AAAAMMDD_HHMMutc.npz (UTC)."""
    return f"gfs_{_como_utc(descargado_utc):%Y%m%d_%H%M}utc.npz"


def listar_cache(carpeta=None):
    """Archivos de caché (por el nombre), del más nuevo al más antiguo."""
    carpeta = _carpeta(carpeta)
    if not carpeta.is_dir():
        return []
    encontrados = []
    for ruta in carpeta.iterdir():
        fecha = _fecha_de_nombre(ruta)
        if fecha is not None and ruta.is_file():
            encontrados.append((fecha, ruta))
    encontrados.sort(key=lambda par: par[0], reverse=True)
    return [ruta for _, ruta in encontrados]


def ultimo_cache(carpeta=None):
    """Ruta (Path) del archivo de caché más nuevo según la hora de su nombre, o None si no hay."""
    archivos = listar_cache(carpeta)
    return archivos[0] if archivos else None


def podar_cache(carpeta=None, max_archivos=None):
    """Deja solo los max_archivos más nuevos (por defecto 30). Devuelve la lista de borrados."""
    max_archivos = MAX_ARCHIVOS_CACHE if max_archivos is None else int(max_archivos)
    borrados = []
    for ruta in listar_cache(carpeta)[max(max_archivos, 1):]:
        try:
            ruta.unlink()
            borrados.append(ruta)
        except FileNotFoundError:
            pass
        except OSError as error:
            log.warning("No se pudo borrar la caché vieja %s: %s", ruta.name, error)
    return borrados


def guardar_cache(X, times, descargado_utc, horas_pasadas, horas_futuras, carpeta=None,
                  max_archivos=None):
    """
    Guarda un pronóstico en carpeta/gfs_AAAAMMDD_HHMMutc.npz con X (float32), times (str),
    descargado_utc (texto ISO), horas_pasadas y horas_futuras. Luego poda la caché.
    Escribe primero un archivo temporal y lo renombra, para no dejar archivos a medias.
    Devuelve la ruta (Path).
    """
    carpeta = _carpeta(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    descargado_utc = _como_utc(descargado_utc)
    ruta = carpeta / nombre_cache(descargado_utc)
    temporal = carpeta / f".{ruta.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(temporal, "wb") as f:
            np.savez_compressed(
                f,
                X=np.asarray(X, dtype=np.float32),
                times=np.asarray(times).astype(str),
                descargado_utc=np.array(descargado_utc.isoformat(timespec="seconds")),
                horas_pasadas=np.int32(horas_pasadas),
                horas_futuras=np.int32(horas_futuras),
            )
        os.replace(temporal, ruta)
    finally:
        temporal.unlink(missing_ok=True)
    podar_cache(carpeta, max_archivos)
    return ruta


def leer_cache(ruta):
    """
    Lee y revisa un archivo de caché. Devuelve un dict con X, times, descargado_utc
    (datetime UTC con zona), horas_pasadas, horas_futuras, archivo y huecos.
    Lanza una excepción si el archivo está dañado o sus datos no pasan la revisión.
    """
    ruta = Path(ruta)
    with np.load(ruta, allow_pickle=False) as d:
        X = np.array(d["X"])
        times = np.array(d["times"]).astype(str)
        iso = str(d["descargado_utc"].item()) if "descargado_utc" in d.files else None
        horas_pasadas = int(d["horas_pasadas"]) if "horas_pasadas" in d.files else None
        horas_futuras = int(d["horas_futuras"]) if "horas_futuras" in d.files else None
    descargado = _como_utc(datetime.fromisoformat(iso)) if iso else _fecha_de_nombre(ruta)
    if descargado is None:
        raise ErrorDatosGFS(f"No se sabe cuándo se descargó {ruta.name}.")
    X, times, huecos = revisar_gfs(X, times)
    return {"X": X, "times": times, "descargado_utc": descargado, "horas_pasadas": horas_pasadas,
            "horas_futuras": horas_futuras, "archivo": ruta, "huecos": huecos}


def _cache_mas_nuevo_valido(carpeta):
    """El archivo de caché más nuevo que se pueda leer (salta los dañados), o None."""
    for ruta in listar_cache(carpeta):
        try:
            return leer_cache(ruta)
        except Exception as error:      # archivo dañado o a medio borrar: se prueba el siguiente
            log.warning("Se ignora la caché %s: %s", ruta.name, error)
    return None


def _edad_h(descargado_utc):
    return (_ahora_utc() - _como_utc(descargado_utc)).total_seconds() / 3600


def _cache_reciente(carpeta, max_edad_h, horas_futuras, horas_pasadas):
    """La caché más nueva si tiene menos de max_edad_h horas y cubre las horas pedidas; si no, None."""
    if not max_edad_h or max_edad_h <= 0:
        return None
    cache = _cache_mas_nuevo_valido(carpeta)
    if cache is None:
        return None
    edad = _edad_h(cache["descargado_utc"])
    cubre = (cache["horas_pasadas"] is not None and cache["horas_pasadas"] >= horas_pasadas
             and cache["horas_futuras"] is not None and cache["horas_futuras"] >= horas_futuras)
    if -0.25 <= edad < max_edad_h and cubre:
        return cache
    return None


# --------------------------------------------------------------------------
# Descarga
# --------------------------------------------------------------------------
def _descargar_y_guardar(horas_futuras, horas_pasadas, carpeta):
    """Descarga con la herramienta oficial (sin su cache_path), revisa y guarda en la caché."""
    X, times = gfs_forecast.get_gfs_forecast(forecast_hours=int(horas_futuras),
                                             past_hours=int(horas_pasadas))
    ahora = _ahora_utc().replace(microsecond=0)
    X, times, huecos = revisar_gfs(X, times, ahora_utc=ahora)
    ruta = None
    try:
        ruta = guardar_cache(X, times, ahora, horas_pasadas, horas_futuras, carpeta)
    except OSError as error:        # sin permiso de escritura, disco lleno...: se usa igual
        log.warning("No se pudo guardar la caché del GFS (%s); se usa la descarga igual.", error)
    return {"X": X, "times": times, "descargado_utc": ahora, "horas_pasadas": int(horas_pasadas),
            "horas_futuras": int(horas_futuras), "archivo": ruta, "huecos": huecos}


def descargar_gfs(horas_futuras=HORAS_FUTURAS, horas_pasadas=HORAS_PASADAS, carpeta=None):
    """
    Descarga el GFS actual de Open-Meteo (gfs_forecast.get_gfs_forecast), lo revisa y lo
    guarda en la caché. Devuelve (X, times):
      X     : float32 (H, 17, 13, 4) RH (%), T (K), U, V (m/s); fila 0 = norte
      times : str (H,) 'AAAAMMDDHH' en UTC, desde ~ahora-horas_pasadas hasta ~ahora+horas_futuras
    Lanza una excepción si la descarga falla o los datos no pasan la revisión.
    """
    res = _descargar_y_guardar(horas_futuras, horas_pasadas, _carpeta(carpeta))
    return res["X"], res["times"]


def _descargar_con_limite(horas_futuras, horas_pasadas, carpeta, tiempo_max_s):
    """
    Corre la descarga en un hilo y espera como máximo tiempo_max_s segundos. Si se pasa,
    lanza TimeoutError (y el llamador usa el respaldo). El hilo sigue solo: si termina
    bien más tarde, deja su resultado en la caché para la próxima vez.
    """
    global _hilo_descarga
    if not tiempo_max_s or tiempo_max_s <= 0:
        return _descargar_y_guardar(horas_futuras, horas_pasadas, carpeta)
    if _hilo_descarga is not None and _hilo_descarga.is_alive():
        raise TimeoutError("Una descarga anterior del GFS sigue en curso (Open-Meteo está lento).")
    caja = {}

    def trabajo():
        try:
            caja["datos"] = _descargar_y_guardar(horas_futuras, horas_pasadas, carpeta)
        except Exception as error:
            caja["error"] = error

    hilo = threading.Thread(target=trabajo, name="descarga-gfs", daemon=True)
    _hilo_descarga = hilo
    hilo.start()
    hilo.join(tiempo_max_s)
    if hilo.is_alive():
        raise TimeoutError(f"Open-Meteo tardó más de {tiempo_max_s:.0f} s en responder.")
    if "error" in caja:
        raise caja["error"]
    return caja["datos"]


def _resultado(datos, origen, plantilla_aviso=None, error=None):
    descargado = datos["descargado_utc"]
    return {
        "X": datos["X"],
        "times": datos["times"],
        "origen": origen,
        "descargado_utc": descargado,
        "descargado_peru_txt": formatear_hora_peru(descargado),
        "aviso": _texto_aviso(plantilla_aviso, descargado) if plantilla_aviso else None,
        "archivo": str(datos["archivo"]) if datos["archivo"] is not None else None,
        # Extras (informativos)
        "edad_h": round(_edad_h(descargado), 2),
        "huecos": datos["huecos"],
        "error": f"{type(error).__name__}: {error}" if error is not None else None,
    }


def obtener_gfs(modo="auto", max_edad_h=1.0, horas_futuras=HORAS_FUTURAS,
                horas_pasadas=HORAS_PASADAS, carpeta=None, tiempo_max_s=TIEMPO_MAX_S):
    """
    Devuelve el pronóstico GFS listo para el modelo, con caché y respaldo.

    modo:
      "auto"   : si la caché más nueva tiene menos de max_edad_h horas, la usa
                 (origen "cache-reciente"). Si no, descarga (origen "open-meteo").
      "forzar" : siempre intenta descargar primero.
      "cache"  : modo demo sin internet: nunca toca la red, usa la caché más nueva
                 (origen "cache-demo").
    En "auto" y "forzar", si la descarga falla por CUALQUIER motivo (red, HTTP, demora
    de más de tiempo_max_s segundos, datos malos), se usa la caché más nueva
    (origen "cache-respaldo") con un aviso. Si no hay ninguna caché, lanza RuntimeError.

    Devuelve un dict:
      X                   : float32 (H, 17, 13, 4) RH (%), T (K), U, V (m/s); fila 0 = norte
      times               : str (H,) 'AAAAMMDDHH' en UTC
      origen              : "open-meteo" | "cache-reciente" | "cache-respaldo" | "cache-demo"
      descargado_utc      : datetime UTC (con zona) de la descarga
      descargado_peru_txt : 'HH:MM del DD/MM' en hora de Perú
      aviso               : texto para mostrar al usuario, o None si todo está al día
      archivo             : ruta (str) del archivo de caché usado o recién guardado (o None)
      edad_h              : horas desde la descarga
      huecos              : horas faltantes [(antes, despues, n_horas), ...]
      error               : texto del error de la descarga (solo en "cache-respaldo"), o None
    """
    modo = str(modo).strip().lower()
    if modo not in MODOS:
        raise ValueError(f"Modo desconocido: {modo!r}. Usa 'auto', 'forzar' o 'cache'.")
    carpeta = _carpeta(carpeta)

    if modo == "cache":
        cache = _cache_mas_nuevo_valido(carpeta)
        if cache is None:
            raise RuntimeError(
                f"Modo demo sin internet: no hay ningún pronóstico GFS guardado en {carpeta}. "
                "Abre la app una vez con internet (modo normal) para guardar uno.")
        return _resultado(cache, "cache-demo", AVISO_DEMO)

    if modo == "auto":
        reciente = _cache_reciente(carpeta, max_edad_h, horas_futuras, horas_pasadas)
        if reciente is not None:
            return _resultado(reciente, "cache-reciente")

    try:
        espera = (float(tiempo_max_s) + 10) if tiempo_max_s and tiempo_max_s > 0 else -1
        if not _CANDADO.acquire(timeout=espera):
            raise TimeoutError("Otra descarga del GFS está en curso y no terminó a tiempo.")
        try:
            if modo == "auto":        # quizá otra sesión ya descargó mientras esperábamos
                reciente = _cache_reciente(carpeta, max_edad_h, horas_futuras, horas_pasadas)
                if reciente is not None:
                    return _resultado(reciente, "cache-reciente")
            datos = _descargar_con_limite(horas_futuras, horas_pasadas, carpeta, tiempo_max_s)
        finally:
            _CANDADO.release()
        return _resultado(datos, "open-meteo")
    except Exception as error:
        log.warning("Falló la descarga del GFS (%s: %s); se intenta usar la caché.",
                    type(error).__name__, error)
        respaldo = _cache_mas_nuevo_valido(carpeta)
        if respaldo is None:
            raise RuntimeError(
                "No se pudo descargar el pronóstico GFS de Open-Meteo y no hay ningún pronóstico "
                f"guardado en {carpeta} para usar de respaldo. Revisa la conexión a internet y "
                f"vuelve a intentarlo. (Detalle: {type(error).__name__}: {error})") from error
        return _resultado(respaldo, "cache-respaldo", AVISO_RESPALDO, error=error)
