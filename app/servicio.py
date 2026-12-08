"""
Ayni Puna · Servicio: GFS de hoy -> nuestra IA -> riesgo de frío.

No usa Streamlit, así que se puede probar solo. La app (app.py) lo envuelve con
st.cache_resource / st.cache_data para no repetir cálculos pesados.

Pasos (cada uno mide su tiempo en segundos):
  1. descarga : gfs_vivo.obtener_gfs (Open-Meteo, con caché y respaldo; modo "cache" = sin internet)
  2. ia       : modelo.predecir (12 U-Nets + kernel ridge) y modelo.gfs_crudo (GFS sin IA, para comparar)
  3. riesgo   : riesgo.evaluar_noche en cada noche del pronóstico (IA y GFS con el mismo código)

Convenciones: Y (H, 70, 35, 4) = [RH %, T K, U m/s, V m/s], FILA 0 = SUR; times 'AAAAMMDDHH' en UTC.
En pantalla todo va en hora de Perú (UTC-5).
"""
from __future__ import annotations

import importlib
import json
import re
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import gfs_vivo
import mapas
import riesgo

RAIZ = Path(__file__).resolve().parents[1]
RUTA_ESTATICOS = RAIZ / "data" / "static.npz"
RUTA_EVIDENCIA = RAIZ / "docs" / "evidencia.json"
RUTA_IMAGEN_EVIDENCIA = RAIZ / "docs" / "comparacion_gfs_ia_wrf.png"
RUTA_HUELLAS = RAIZ / "models" / "PESOS_SHA256.txt"

ZONA_PERU = timezone(timedelta(hours=-5), "PET")
MIN_HORAS_NOCHE = 10          # una noche con menos horas no se ofrece (de 14 posibles)
MAX_NOCHES = 3                # hoy, mañana y pasado mañana
FORMA_WRF = (70, 35)

DIAS = ("lun", "mar", "mié", "jue", "vie", "sáb", "dom")
MESES = ("ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "set", "oct", "nov", "dic")
NOMBRE_FUENTE = {"ia": "Nuestra IA", "gfs": "GFS crudo"}

# Lugares de referencia (coordenadas aproximadas)
LUGARES = [
    {"nombre": "Laguna Conococha", "lat": -10.12, "lon": -77.29},
    {"nombre": "Laguna Querococha", "lat": -9.725, "lon": -77.33},
    {"nombre": "Lagunas de Llanganuco", "lat": -9.07, "lon": -77.64},
    {"nombre": "Glaciar Pastoruri", "lat": -9.92, "lon": -77.19},
    {"nombre": "Catac", "lat": -9.80, "lon": -77.43},
    {"nombre": "Huaraz", "lat": -9.53, "lon": -77.53, "nota": "ciudad, para contrastar"},
]


class ErrorIA(RuntimeError):
    """El modelo de IA no pudo cargarse o no devolvió mapas válidos."""


# ---------------------------------------------------------------------------
# Horas y textos
# ---------------------------------------------------------------------------
def ahora_peru():
    """Hora actual de Perú (datetime sin zona)."""
    return datetime.now(timezone.utc).astimezone(ZONA_PERU).replace(tzinfo=None)


def fecha_corta(d):
    """date -> 'mar 8 dic'."""
    return f"{DIAS[d.weekday()]} {d.day} {MESES[d.month - 1]}"


def hora_corta(dt_peru):
    """datetime (hora de Perú) -> '05:00'."""
    return pd.Timestamp(dt_peru).strftime("%H:%M")


def texto_fuente(descargado_utc):
    """'Pronóstico GFS descargado a las 14:26 (hora de Perú) del 08/12'."""
    peru = gfs_vivo.a_hora_peru(descargado_utc)
    return f"Pronóstico GFS descargado a las {peru:%H:%M} (hora de Perú) del {peru:%d/%m}"


def rango_pronostico(times):
    """Texto con el rango cubierto, en hora de Perú: 'del lun 7 dic 08:00 al vie 11 dic 14:00'."""
    peru = gfs_vivo.a_hora_peru(np.asarray(times))
    a, b = peru[0], peru[-1]
    return f"del {fecha_corta(a.date())} {a:%H:%M} al {fecha_corta(b.date())} {b:%H:%M}"


def texto_edad(edad_h):
    """Edad de la descarga en palabras simples."""
    if edad_h is None or not np.isfinite(edad_h):
        return ""
    minutos = int(round(edad_h * 60))
    if minutos < 60:
        return f"hace {max(minutos, 0)} min"
    horas = edad_h
    if horas < 48:
        return f"hace {horas:.0f} h"
    return f"hace {horas / 24:.0f} días"


# ---------------------------------------------------------------------------
# Datos fijos (relieve, puna) y lecturas de archivos
# ---------------------------------------------------------------------------
def cargar_estaticos(ruta=None, factor=mapas.FACTOR):
    """
    Datos fijos del dominio: dem (70, 35) m, lats (70,), lons (35,), puna (máscara dem >= 3800 m),
    sombreado (relieve 0-1, fila 0 = norte), relieve (imagen RGB), url_relieve (imagen lista para el
    mapa), limites (sur, norte, oeste, este), poligonos (celdas para el mapa) y factor.
    """
    with np.load(ruta or RUTA_ESTATICOS) as d:
        dem = d["dem"].astype(np.float32)
        lats = d["wrf_lats"].astype(float)
        lons = d["wrf_lons"].astype(float)
    puna = riesgo.mascara_puna(dem)
    sombra, dem_grande = mapas.sombreado(dem, lats, lons, factor)
    relieve = mapas.imagen_relieve(sombra, dem_grande)
    return {
        "dem": dem, "lats": lats, "lons": lons, "puna": puna,
        "sombreado": sombra, "relieve": relieve,
        "url_relieve": mapas.a_data_url(relieve, "JPEG"),
        "limites": mapas.limites(lats, lons),
        "poligonos": mapas.poligonos_celdas(lats, lons),
        "factor": factor,
    }


def leer_evidencia(ruta=None):
    """Lee docs/evidencia.json. None si no existe; dict con 'error' si no se puede leer."""
    ruta = Path(ruta or RUTA_EVIDENCIA)
    if not ruta.exists():
        return None
    try:
        datos = json.loads(ruta.read_text(encoding="utf-8"))
        franjas = datos.get("franjas")
        if not isinstance(franjas, list) or not franjas:
            raise ValueError("no trae la lista 'franjas'")
        for f in franjas:
            for clave in ("franja", "acierto_gfs", "acierto_ia"):
                if clave not in f:
                    raise ValueError(f"a una franja le falta '{clave}'")
        return datos
    except Exception as error:      # archivo a medio escribir o con otro formato
        return {"error": f"{type(error).__name__}: {error}"}


def tabla_evidencia(datos):
    """DataFrame largo (franja, fuente, acierto en %) para el gráfico, y la tabla ancha para mostrar."""
    filas, ancha = [], []
    for f in datos["franjas"]:
        gfs = 100 * float(f["acierto_gfs"])
        ia = 100 * float(f["acierto_ia"])
        filas.append({"franja": f["franja"], "fuente": "GFS crudo", "acierto": gfs})
        filas.append({"franja": f["franja"], "fuente": "Nuestra IA", "acierto": ia})
        ancha.append({
            "Franja de altura": f["franja"],
            "Celdas": f.get("n_celdas"),
            "Casos (celda-noche)": f.get("n_casos"),
            "Aciertos GFS (%)": round(gfs, 1),
            "Aciertos IA (%)": round(ia, 1),
            "Mejora (puntos)": round(ia - gfs, 1),
        })
    return pd.DataFrame(filas), pd.DataFrame(ancha)


def leer_huellas(ruta=None):
    """
    Huellas SHA-256 de los pesos (models/PESOS_SHA256.txt, formato de shasum: 'hash  ruta').
    Devuelve lista de dicts {archivo, sha256}, o None si el archivo no existe.
    """
    ruta = Path(ruta or RUTA_HUELLAS)
    if not ruta.exists():
        return None
    filas = []
    for linea in ruta.read_text(encoding="utf-8", errors="replace").splitlines():
        linea = linea.strip()
        if not linea or linea.startswith("#"):
            continue
        partes = linea.split(None, 1)
        if len(partes) == 2 and re.fullmatch(r"[0-9a-fA-F]{64}", partes[0]):
            filas.append({"archivo": partes[1].strip().lstrip("*"), "sha256": partes[0].lower()})
    return filas


# ---------------------------------------------------------------------------
# Paso 1: GFS
# ---------------------------------------------------------------------------
def clave_pronostico(res):
    """Clave única de un pronóstico: archivo de caché + hora de descarga (para guardar la IA)."""
    descargado = res.get("descargado_utc")
    iso = descargado.isoformat() if hasattr(descargado, "isoformat") else str(descargado)
    t = np.asarray(res["times"])
    return f"{res.get('archivo') or 'memoria'}|{iso}|{len(t)}|{t[0]}-{t[-1]}"


def paso_descarga(modo="auto", carpeta=None, **opciones):
    """
    Paso 1. Trae el GFS con gfs_vivo.obtener_gfs (modo "auto", "forzar" o "cache").
    Devuelve el dict de gfs_vivo más: segundos, modo, clave, texto_fuente.
    """
    t0 = time.perf_counter()
    res = dict(gfs_vivo.obtener_gfs(modo=modo, carpeta=carpeta, **opciones))
    res["segundos"] = time.perf_counter() - t0
    res["modo"] = modo
    res["clave"] = clave_pronostico(res)
    res["texto_fuente"] = texto_fuente(res["descargado_utc"])
    return res


def meta_de(res):
    """Datos del pronóstico para mostrar (sin los arreglos)."""
    claves = ("origen", "descargado_utc", "descargado_peru_txt", "aviso", "archivo", "edad_h",
              "huecos", "error", "modo", "clave", "texto_fuente")
    meta = {k: res.get(k) for k in claves}
    meta["rango"] = rango_pronostico(res["times"])
    meta["n_horas"] = int(len(res["times"]))
    return meta


# ---------------------------------------------------------------------------
# Paso 2: nuestra IA
# ---------------------------------------------------------------------------
def modulo_modelo():
    """app/modelo.py (nuestra IA). Se importa recién al usarlo porque carga PyTorch."""
    try:
        return importlib.import_module("modelo")
    except Exception as error:
        raise ErrorIA(f"No se pudo importar el modelo de IA (app/modelo.py): "
                      f"{type(error).__name__}: {error}") from error


def cargar_motor():
    """Carga los pesos de la IA (la primera vez puede tardar minutos). Devuelve los segundos."""
    t0 = time.perf_counter()
    modulo_modelo().cargar_motor()
    return time.perf_counter() - t0


def _revisar_Y(Y, n_horas, nombre):
    Y = np.asarray(Y, dtype=np.float32)
    if Y.shape != (n_horas,) + FORMA_WRF + (4,):
        raise ErrorIA(f"{nombre} devolvió forma {Y.shape}; se esperaba ({n_horas}, 70, 35, 4).")
    if not np.isfinite(Y).any():
        raise ErrorIA(f"{nombre} devolvió solo valores vacíos (NaN).")
    return Y


def paso_ia(X, times):
    """
    Paso 2. Corre nuestra IA (modelo.predecir) y el GFS crudo interpolado (modelo.gfs_crudo).
    Devuelve dict: Y_ia, Y_gfs (H, 70, 35, 4) float32, segundos (IA) y segundos_gfs.
    """
    m = modulo_modelo()
    times = np.asarray(times).astype(str)
    t0 = time.perf_counter()
    Y_ia = _revisar_Y(m.predecir(X, times), len(times), "La IA (modelo.predecir)")
    t1 = time.perf_counter()
    Y_gfs = _revisar_Y(m.gfs_crudo(X, times), len(times), "El GFS crudo (modelo.gfs_crudo)")
    t2 = time.perf_counter()
    return {"Y_ia": Y_ia, "Y_gfs": Y_gfs, "segundos": t1 - t0, "segundos_gfs": t2 - t1}


# ---------------------------------------------------------------------------
# Paso 3: riesgo
# ---------------------------------------------------------------------------
def umbrales_por_defecto():
    """Umbrales editables con los valores por defecto de riesgo.py."""
    return {
        "umbral_verde": float(riesgo.UMBRAL_VERDE),
        "umbral_rojo": float(riesgo.UMBRAL_ROJO),
        "umbral_hgf": float(riesgo.UMBRAL_HGF),
        "disparador": float(riesgo.DISPARADOR_POR_DEFECTO),
        "monto_por_zona": float(riesgo.MONTO_POR_ZONA),
    }


def umbrales_completos(umbrales=None):
    u = umbrales_por_defecto()
    if umbrales:
        u.update({k: float(v) for k, v in dict(umbrales).items() if k in u and v is not None})
    return u


def hoy_para_noches(ahora=None):
    """Fecha de 'esta noche': antes de las 07:00 sigue siendo la noche que empezó ayer."""
    ahora = ahora or ahora_peru()
    return (ahora - timedelta(hours=riesgo.HORA_FIN_NOCHE)).date()


def opciones_noches(times, ahora=None, min_horas=MIN_HORAS_NOCHE, max_noches=MAX_NOCHES):
    """
    Noches para el selector, desde 'esta noche' (según la fecha de Perú), con al menos min_horas.
    Lista de dicts: fecha (date), etiqueta ('Esta noche · mar 8 dic'), horas (presentes), dias (desde hoy).
    Si el pronóstico es viejo y no tiene noches desde hoy, devuelve sus últimas noches con fecha.
    """
    hoy = hoy_para_noches(ahora)
    df = riesgo.listar_noches(times)
    df = df[df["horas_presentes"] >= min_horas]
    relativas = {0: "Esta noche", 1: "Mañana", 2: "Pasado mañana"}
    opciones = []
    for d, horas in zip(df["noche"], df["horas_presentes"]):
        dias = (d - hoy).days
        if dias < 0:
            continue
        rel = relativas.get(dias)
        etiqueta = f"{rel} · {fecha_corta(d)}" if rel else f"Noche del {fecha_corta(d)}"
        opciones.append({"fecha": d, "etiqueta": etiqueta, "horas": int(horas), "dias": dias})
    if not opciones:
        for d, horas in zip(list(df["noche"])[-max_noches:], list(df["horas_presentes"])[-max_noches:]):
            opciones.append({"fecha": d, "etiqueta": f"Noche del {fecha_corta(d)}", "horas": int(horas),
                             "dias": (d - hoy).days})
    return opciones[:max_noches]


def evaluar(Y_ia, Y_gfs, times, noche, est, umbrales=None):
    """riesgo.evaluar_noche para una noche, con los umbrales elegidos en la app."""
    u = umbrales_completos(umbrales)
    return riesgo.evaluar_noche(
        Y_ia, Y_gfs, times, noche, est["dem"], est["lats"], est["lons"],
        umbral_verde=u["umbral_verde"], umbral_rojo=u["umbral_rojo"], umbral_hgf=u["umbral_hgf"],
        disparador=u["disparador"], monto_por_zona=u["monto_por_zona"],
    )


def paso_riesgo(Y_ia, Y_gfs, times, est, umbrales=None, ahora=None):
    """Paso 3. Evalúa todas las noches del selector. Devuelve dict: noches, evaluaciones, segundos."""
    t0 = time.perf_counter()
    noches = opciones_noches(times, ahora)
    evaluaciones = {o["fecha"]: evaluar(Y_ia, Y_gfs, times, o["fecha"], est, umbrales) for o in noches}
    return {"noches": noches, "evaluaciones": evaluaciones, "segundos": time.perf_counter() - t0}


def correr_pronostico(modo="auto", carpeta=None, estaticos=None, umbrales=None, ahora=None):
    """
    Todo el camino: GFS -> IA -> riesgo. Devuelve dict con:
      X, times, Y_ia, Y_gfs, meta (origen, aviso, texto_fuente, ...),
      tiempos {descarga, ia, riesgo} en segundos, y riesgo {noches, evaluaciones}.
    """
    est = estaticos or cargar_estaticos()
    gfs = paso_descarga(modo, carpeta)
    ia = paso_ia(gfs["X"], gfs["times"])
    rie = paso_riesgo(ia["Y_ia"], ia["Y_gfs"], gfs["times"], est, umbrales, ahora)
    return {
        "X": gfs["X"], "times": gfs["times"], "Y_ia": ia["Y_ia"], "Y_gfs": ia["Y_gfs"],
        "meta": meta_de(gfs),
        "tiempos": {"descarga": gfs["segundos"], "ia": ia["segundos"], "riesgo": rie["segundos"]},
        "riesgo": rie,
    }


# ---------------------------------------------------------------------------
# Lecturas para la interfaz
# ---------------------------------------------------------------------------
def info_celda(i, j, est):
    """Datos de la celda (i, j): lat, lon, altura (m) y si es puna."""
    return {"i": int(i), "j": int(j), "lat": float(est["lats"][i]), "lon": float(est["lons"][j]),
            "altura": float(est["dem"][i, j]), "es_puna": bool(est["puna"][i, j])}


def poligono_celda(i, j, est):
    """Polígono [[lon, lat], ...] de la celda (i, j), para resaltarla en el mapa."""
    return est["poligonos"][int(i) * len(est["lons"]) + int(j)][2]


def hora_de_minima(i, j, times, Y, noche, fuente):
    """Hora de Perú (Timestamp) en que la ST de la celda (i, j) es mínima en la noche."""
    kw = {"Y_ia": Y} if fuente == "ia" else {"Y_gfs": Y}
    serie = riesgo.serie_punto(i, j, times, noche=noche, **kw)
    col = f"ST_{fuente}"
    if serie.empty or not serie[col].notna().any():
        return None
    return serie.loc[serie[col].idxmin(), "hora_peru"]


def punto_mas_frio(ev, fuente, est, Y, times):
    """Celda de puna con la ST mínima más baja de la noche: dict con i, j, lat, lon, altura, st_min, hora."""
    m = ev["mapas"][fuente]
    st_puna = np.where(est["puna"], m["st_min"], np.nan)
    if not np.isfinite(st_puna).any():
        return None
    i, j = np.unravel_index(int(np.nanargmin(st_puna)), st_puna.shape)
    info = info_celda(i, j, est)
    info.update(st_min=float(st_puna[i, j]), viento=float(m["viento_en_st_min"][i, j]),
                hora=hora_de_minima(i, j, times, Y, ev["noche"], fuente))
    return info


def zonas_mas_frias(ev, est, fuente="ia", n=3):
    """
    Las n zonas con mayor índice de frío. Para cada una, su celda de puna más fría:
    lista de dicts {nombre, zona, i, j, lat, lon}.
    """
    z = ev["zonas"]
    col = f"indice_{fuente}"
    if col not in z or not z[col].notna().any():
        return []
    st_min = ev["mapas"][fuente]["st_min"]
    tam = riesgo.TAMANO_ZONA
    salida = []
    for k, fila in enumerate(z.sort_values(col, ascending=False).head(n).itertuples(), start=1):
        f0, c0 = int(fila.zona_fila) * tam, int(fila.zona_col) * tam
        bloque = np.full(st_min.shape, np.nan)
        sub = np.s_[f0:f0 + tam, c0:c0 + tam]
        bloque[sub] = np.where(est["puna"][sub], st_min[sub], np.nan)
        if not np.isfinite(bloque).any():
            continue
        i, j = np.unravel_index(int(np.nanargmin(bloque)), bloque.shape)
        salida.append({"nombre": f"Zona más fría n.º {k} ({fila.zona})", "zona": fila.zona,
                       "i": int(i), "j": int(j), "lat": float(est["lats"][i]), "lon": float(est["lons"][j])})
    return salida


def serie_larga(serie):
    """
    Serie de riesgo.serie_punto en formato largo para el gráfico:
    columnas hora (hora de Perú), fuente ('Nuestra IA'/'GFS crudo'), variable
    ('Temperatura'/'Sensación térmica'), valor (°C).
    """
    partes = []
    for s in riesgo.FUENTES:
        for col, var in ((f"T_c_{s}", "Temperatura"), (f"ST_{s}", "Sensación térmica")):
            if col in serie:
                partes.append(pd.DataFrame({"hora": serie["hora_peru"], "fuente": NOMBRE_FUENTE[s],
                                            "variable": var, "valor": serie[col].astype(float)}))
    if not partes:
        return pd.DataFrame(columns=["hora", "fuente", "variable", "valor"])
    df = pd.concat(partes, ignore_index=True)
    return df[np.isfinite(df["valor"])]


def tabla_alerta(ev):
    """Tabla de 'La alerta que paga' (una fila por zona), ordenada por índice IA de mayor a menor."""
    z = ev["zonas"]
    df = pd.DataFrame({
        "Zona": z["zona"],
        "Lat": z["lat"].astype(float).round(3),
        "Lon": z["lon"].astype(float).round(3),
        "Altura (m)": z["altura_media"].astype(float).round(0),
        "Índice IA (°C·h)": z["indice_ia"].astype(float).round(1),
        "Índice GFS (°C·h)": z["indice_gfs"].astype(float).round(1),
        "¿Paga con IA?": np.where(z["dispara_ia"].astype(bool), "Sí", "No"),
        "¿Paga con GFS?": np.where(z["dispara_gfs"].astype(bool), "Sí", "No"),
        "Monto IA (S/)": z["monto_ia"].astype(float).round(0),
        "Monto GFS (S/)": z["monto_gfs"].astype(float).round(0),
    })
    return df.sort_values(["Índice IA (°C·h)", "Zona"], ascending=[False, True],
                          na_position="last").reset_index(drop=True)
