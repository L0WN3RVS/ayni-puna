"""
Ayni Puna · Alerta de frío para la puna de la Cordillera Blanca (Áncash, Perú).

Convierte el pronóstico GFS de hoy (Open-Meteo, 28 km) en mapas de 3 km con nuestra IA
y responde una pregunta: "¿encierro y abrigo a las crías esta noche?".

Ejecutar desde la raíz del repositorio:
    streamlit run app/app.py

Pestañas: Esta noche · Mi estancia · La alerta que paga (SIMULACIÓN) · Evidencia · Cómo funciona y límites.
Todas las horas en pantalla están en hora de Perú (UTC-5).
"""
from __future__ import annotations

import sys
import time
from functools import partial
from pathlib import Path

CARPETA_APP = Path(__file__).resolve().parent
if str(CARPETA_APP) not in sys.path:
    sys.path.insert(0, str(CARPETA_APP))

import altair as alt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import gfs_vivo  # noqa: E402
import mapas  # noqa: E402
import riesgo  # noqa: E402
import servicio  # noqa: E402

st.set_page_config(
    page_title="Ayni Puna · Alerta de frío para la puna",
    page_icon=":material/ac_unit:",
    layout="wide",
)

AZUL_IA = "#1b64be"       # nuestra IA (azul fuerte)
GRIS_GFS = "#8a8f98"      # GFS crudo (gris)
TINTA = "#16202c"
COLOR_SEM = {
    riesgo.ROJO: ("#c62828", "#ffffff"),
    riesgo.AMBAR: ("#f9a825", "#1f1300"),
    riesgo.VERDE: ("#2e7d32", "#ffffff"),
    riesgo.SIN_DATO: ("#9e9e9e", "#111111"),
}
TITULO_SEM = {
    riesgo.ROJO: "Rojo · frío peligroso",
    riesgo.AMBAR: "Ámbar · frío fuerte",
    riesgo.VERDE: "Verde · sin frío peligroso",
    riesgo.SIN_DATO: "Sin dato",
}
OPCION_MAPA = "Punto que tocaste en el mapa"
PESTANAS = ["Esta noche", "Mi estancia", "La alerta que paga", "Evidencia", "Cómo funciona y límites"]
ALTO_MAPA = 560
ALTO_MAPA_CHICO = 430

CSS = """
<style>
.block-container {max-width: 1220px; padding-top: 2.4rem; padding-bottom: 3rem;}
div.ap-titulo {font-size: 2.7rem; font-weight: 800; letter-spacing: -0.02em; line-height: 1.05;
               color: #10233f; margin: 0;}
div.ap-sub {font-size: 1.12rem; color: #3f4a59; margin: .35rem 0 0 0;}
div.ap-fuente {font-size: 1rem; color: #16202c; margin: .8rem 0 .3rem 0; line-height: 1.5;}
.ap-chip {display: inline-block; padding: 1px 10px; border-radius: 999px; font-size: .8rem;
          font-weight: 700; margin-left: 6px; vertical-align: 1px; border: 1px solid transparent;}
.ap-chip-ok {background: #e6f4ea; color: #1e5c2b; border-color: #b7dfc2;}
.ap-chip-info {background: #e8f0fb; color: #174a8c; border-color: #bcd2f2;}
.ap-chip-aviso {background: #fff4d6; color: #6b4600; border-color: #f0d48a;}
.ap-tarjeta {border: 1px solid rgba(11,11,11,.10); border-radius: 16px; padding: 16px 18px;
             background: #ffffff; margin-bottom: 10px;}
.ap-etiqueta {font-size: .9rem; color: #4a5565; font-weight: 600; text-transform: none;}
.ap-grande {font-size: clamp(3rem, 12vw, 4.4rem); font-weight: 800; line-height: 1; margin: 6px 0 2px;}
.ap-grande-txt {font-size: 1.25rem; font-weight: 700; color: #16202c;}
.ap-mini {font-size: .95rem; color: #3f4a59; margin-top: 6px;}
.ap-compara {font-size: 1.1rem; color: #16202c; padding: 10px 14px; border-radius: 12px;
             background: #f2f5f9; margin: 6px 0 10px;}
.ap-compara b {font-size: 1.25rem;}
.ap-leyenda {display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: .9rem; color: #2b3441;
             margin: 2px 0 8px;}
.ap-ley {display: inline-flex; align-items: center; gap: 6px;}
.ap-cuadro {width: 14px; height: 14px; border-radius: 3px; display: inline-block;}
.ap-vacio {border: 1.5px dashed #8a8f98; background: transparent; box-sizing: border-box;}
.ap-reco {border-radius: 18px; padding: 18px 20px; margin: 4px 0 10px;}
.ap-reco .t {font-size: clamp(1.5rem, 6vw, 2.1rem); font-weight: 800; line-height: 1.15;}
.ap-reco .c {font-size: 1.15rem; margin-top: 6px; line-height: 1.4;}
.ap-cifras {display: flex; flex-wrap: wrap; gap: 10px; margin: 6px 0 8px;}
.ap-cifra {flex: 1 1 140px; border: 1px solid rgba(11,11,11,.10); border-radius: 12px; padding: 10px 12px;}
.ap-cifra .v {font-size: 1.7rem; font-weight: 800; line-height: 1.1; color: #16202c;}
.ap-cifra .n {font-size: .85rem; color: #4a5565;}
.ap-sim {background: #fff4d6; border: 2px solid #b7791f; color: #4a3200; border-radius: 14px;
         padding: 12px 16px; font-size: clamp(1.1rem, 4.5vw, 1.45rem); font-weight: 800;
         text-align: center; letter-spacing: .01em; margin: 4px 0 12px;}
.ap-flujo {display: flex; flex-wrap: wrap; align-items: stretch; gap: 8px; margin: 6px 0 14px;}
.ap-paso {flex: 1 1 180px; border-radius: 14px; padding: 12px 14px; background: #f2f5f9;
          border: 1px solid rgba(11,11,11,.08);}
.ap-paso .t {font-weight: 800; font-size: 1.05rem; color: #10233f;}
.ap-paso .d {font-size: .92rem; color: #3f4a59; margin-top: 4px; line-height: 1.35;}
.ap-paso.ia {background: #e8f0fb; border-color: #bcd2f2;}
.ap-flecha {align-self: center; font-size: 1.4rem; color: #8a8f98; font-weight: 700;}
.ap-huella {font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: .8rem;
            word-break: break-all; color: #2b3441;}
@media (max-width: 640px) {
  .block-container {padding-left: .9rem; padding-right: .9rem; padding-top: 1.6rem;}
  div.ap-titulo {font-size: 2.15rem;}
  .ap-flecha {display: none;}
}
</style>
"""


# ---------------------------------------------------------------------------
# Recursos en caché (se calculan una vez y se reusan)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def estaticos():
    """Relieve, puna y grilla (data/static.npz)."""
    return servicio.cargar_estaticos()


@st.cache_resource(show_spinner=False)
def motor_ia():
    """Carga los pesos de nuestra IA una sola vez por proceso (modelo.cargar_motor)."""
    return servicio.cargar_motor()


@st.cache_data(show_spinner=False, max_entries=6)
def ia_cacheada(clave, _X, _times):
    """Nuestra IA y el GFS crudo para un pronóstico. Clave = archivo de caché del GFS + hora de descarga."""
    motor_ia()
    return servicio.paso_ia(_X, _times)


@st.cache_data(show_spinner=False, max_entries=128)
def riesgo_cacheado(clave, noche_iso, umbrales_t, _Y_ia, _Y_gfs, _times):
    """Riesgo de una noche (IA y GFS) para un pronóstico y unos umbrales."""
    return servicio.evaluar(_Y_ia, _Y_gfs, _times, noche_iso, estaticos(), dict(umbrales_t))


# ---------------------------------------------------------------------------
# Utilidades de interfaz
# ---------------------------------------------------------------------------
def tt(x):
    """Temperatura con signo menos tipográfico ('−7 °C') o 'sin dato'."""
    return riesgo.texto_temperatura(x) if x is not None and np.isfinite(x) else "sin dato"


def soles(x):
    return f"S/ {x:,.0f}"


def plural(n, uno, varios):
    return uno if n == 1 else varios


def html(texto):
    st.markdown(texto, unsafe_allow_html=True)


def selector(etiqueta, opciones, clave, formato=str):
    """Selector de una opción que nunca queda vacío (control segmentado; radio si no hay)."""
    if st.session_state.get(clave) not in opciones:
        st.session_state[clave] = opciones[0]
    try:
        valor = st.segmented_control(etiqueta, opciones, format_func=formato, key=clave,
                                     selection_mode="single", required=True, wrap=True)
    except (AttributeError, TypeError):      # Streamlit viejo, sin segmented_control(required=...)
        valor = st.radio(etiqueta, opciones, format_func=formato, key=clave, horizontal=True)
    return valor if valor in opciones else opciones[0]


def iniciar_estado():
    for clave, valor in valores_por_defecto().items():
        st.session_state.setdefault(clave, valor)
    st.session_state.setdefault("demo", False)


def valores_por_defecto():
    u = servicio.umbrales_por_defecto()
    return {"u_verde": u["umbral_verde"], "u_rojo": u["umbral_rojo"], "u_hgf": u["umbral_hgf"],
            "u_disparador": u["disparador"], "u_monto": u["monto_por_zona"]}


def restablecer():
    for clave, valor in valores_por_defecto().items():
        st.session_state[clave] = valor


def objeto_tocado(estado, capa="celdas"):
    """Objeto elegido en un mapa pydeck (estado de la selección), o None."""
    try:
        objetos = estado["selection"]["objects"].get(capa) or []
    except Exception:
        return None
    return objetos[0] if objetos else None


def al_tocar_mapa(clave_mapa):
    """Al tocar una celda del mapa: se guarda como punto de 'Mi estancia'."""
    obj = objeto_tocado(st.session_state.get(clave_mapa))
    if obj is None:
        return
    try:
        st.session_state["punto_mapa"] = {"i": int(obj["fila"]), "j": int(obj["col"])}
        st.session_state["lugar_sel"] = OPCION_MAPA
    except (KeyError, TypeError, ValueError):
        pass


# ---------------------------------------------------------------------------
# Barra lateral
# ---------------------------------------------------------------------------
def barra_lateral():
    with st.sidebar:
        st.markdown("### Ajustes")
        demo = st.toggle("Demo sin internet", key="demo",
                         help="Usa solo el último pronóstico guardado en cache/gfs y nunca toca la red. "
                              "Sirve para presentar sin depender del Wi-Fi.")
        if demo:
            st.caption("Modo demo: el botón de actualizar usa el pronóstico guardado. "
                       "El mapa se dibuja sin internet.")
        st.markdown("#### Semáforo de la noche")
        st.caption("Según la sensación térmica mínima de la noche (frío + viento).")
        u_verde = st.number_input("Verde si es mayor que (°C)", key="u_verde", step=0.5, format="%.1f")
        u_rojo = st.number_input("Rojo si es menor o igual a (°C)", key="u_rojo", step=0.5, format="%.1f")
        ok = u_rojo < u_verde
        if not ok:
            st.error("El umbral rojo debe ser menor que el verde. Se usan los valores por defecto.")
        st.markdown("#### La alerta que paga (simulación)")
        u_hgf = st.number_input("Base de las horas-grado (°C)", key="u_hgf", step=0.5, format="%.1f",
                                help="Se suman los grados que la sensación térmica estuvo por debajo "
                                     "de esta base, hora por hora.")
        disparador = st.number_input("Disparador (horas-grado de frío)", key="u_disparador",
                                     min_value=0.0, step=1.0, format="%.1f",
                                     help="Una zona activa el pago simulado si su índice supera este valor.")
        monto = st.number_input("Monto por zona (S/)", key="u_monto", min_value=0.0, step=100.0,
                                format="%.0f")
        st.button("Volver a los valores por defecto", on_click=restablecer, width="stretch")
        st.divider()
        st.caption("Ayni Puna · Hackathon IA PUCP 2026. Datos: GFS (NOAA) vía Open-Meteo; "
                   "relieve del dominio WRF de la competencia.")
    umbrales = servicio.umbrales_completos({
        "umbral_verde": u_verde if ok else None, "umbral_rojo": u_rojo if ok else None,
        "umbral_hgf": u_hgf, "disparador": disparador, "monto_por_zona": monto,
    })
    return demo, umbrales


# ---------------------------------------------------------------------------
# Encabezado y origen del pronóstico
# ---------------------------------------------------------------------------
def encabezado():
    html('<div class="ap-titulo">Ayni Puna</div>'
         '<div class="ap-sub">Alerta de frío para la puna de la Cordillera Blanca · IA de 3 km</div>')


def mostrar_fuente(demo):
    pron = st.session_state.get("pron")
    if pron is None:
        return
    meta = pron["meta"]
    origen = meta.get("origen")
    chips = {
        "open-meteo": ("ap-chip-ok", "recién descargado"),
        "cache-reciente": ("ap-chip-ok", "copia de la última hora"),
        "cache-respaldo": ("ap-chip-aviso", "respaldo guardado"),
        "cache-demo": ("ap-chip-info", "guardado"),
    }
    clase, texto = chips.get(origen, ("ap-chip-info", "guardado"))
    edad = servicio.texto_edad(meta.get("edad_h_actual", meta.get("edad_h")))
    html(f'<div class="ap-fuente"><b>{meta["texto_fuente"]}</b>'
         f'<span class="ap-chip {clase}">{texto}</span><br/>'
         f'<span style="color:#4a5565">Cubre {meta["rango"]} · {edad}</span></div>')
    if origen == "cache-respaldo":
        st.warning(meta.get("aviso") or "Open-Meteo no respondió: se usa el último pronóstico guardado.")
    elif demo:
        peru = gfs_vivo.a_hora_peru(meta["descargado_utc"])
        st.info(gfs_vivo.AVISO_DEMO.format(hora=f"{peru:%H:%M}", dia=f"{peru:%d/%m}"))
    elif pron.get("motivo") == "arranque":
        st.info("Se muestra el último pronóstico guardado. Pulsa **Actualizar pronóstico (GFS de hoy)** "
                "para traer el GFS más nuevo.")
    edad_h = meta.get("edad_h_actual", meta.get("edad_h"))
    if edad_h is not None and edad_h > 12 and origen != "cache-respaldo":
        st.warning(f"Este pronóstico tiene {servicio.texto_edad(edad_h).replace('hace ', '')}. "
                   "Conviene actualizarlo con internet.")


# ---------------------------------------------------------------------------
# Cargar un pronóstico (los 3 pasos, con sus tiempos)
# ---------------------------------------------------------------------------
def cargar_pronostico(modo, motivo, demo):
    titulo = ("Actualizando el pronóstico…" if motivo == "boton"
              else "Cargando el último pronóstico guardado…")
    previo = st.session_state.get("pron")
    with st.status(titulo, expanded=True) as estado:
        p1, p2, p3 = st.empty(), st.empty(), st.empty()
        nombre1 = "Pronóstico guardado (sin internet)" if modo == "cache" else "Descarga del GFS (Open-Meteo)"
        p1.markdown(f"**1. {nombre1}…**")
        try:
            gfs = servicio.paso_descarga(modo)
        except Exception as error:
            estado.update(label="No se pudo traer el pronóstico", state="error", expanded=True)
            p1.error(f"{error}")
            return False
        detalle = {
            "open-meteo": "descargado ahora",
            "cache-reciente": "ya había una descarga de la última hora: se reusa (cuida el límite de Open-Meteo)",
            "cache-respaldo": "Open-Meteo no respondió: se usa el último guardado",
            "cache-demo": "último pronóstico guardado",
        }.get(gfs.get("origen"), "")
        p1.markdown(f"**1. {nombre1}** · {gfs['segundos']:.1f} s · {detalle}")

        p2.markdown("**2. Nuestra IA (U-Nets + KRR)…** La primera vez carga los pesos y puede tardar unos minutos.")
        t0 = time.perf_counter()
        try:
            t_motor0 = time.perf_counter()
            motor_ia()
            t_motor = time.perf_counter() - t_motor0
            ia = ia_cacheada(gfs["clave"], gfs["X"], gfs["times"])
        except Exception as error:
            estado.update(label="La IA no pudo correr", state="error", expanded=True)
            p2.error(f"La IA no pudo correr: {type(error).__name__}: {error}")
            return False
        t_ia = time.perf_counter() - t0
        extra = ""
        if t_motor > 1:
            extra = f" (incluye {t_motor:.0f} s de carga de los pesos)"
        elif t_ia < 0.5 * ia["segundos"]:
            extra = f" (ya estaba calculada para este pronóstico; la primera vez tomó {ia['segundos']:.1f} s)"
        p2.markdown(f"**2. Nuestra IA (U-Nets + KRR)** · {t_ia:.1f} s{extra}")

        p3.markdown("**3. Riesgo de frío por zona…**")
        t0 = time.perf_counter()
        try:
            noches = servicio.opciones_noches(gfs["times"])
            for o in noches:
                riesgo_cacheado(gfs["clave"], o["fecha"].isoformat(), tupla_umbrales(),
                                ia["Y_ia"], ia["Y_gfs"], gfs["times"])
        except Exception as error:
            estado.update(label="No se pudo calcular el riesgo", state="error", expanded=True)
            p3.error(f"{type(error).__name__}: {error}")
            return False
        t_r = time.perf_counter() - t0
        p3.markdown(f"**3. Riesgo de frío por zona** · {t_r:.1f} s · {len(noches)} "
                    f"{plural(len(noches), 'noche', 'noches')}")
        total = gfs["segundos"] + t_ia + t_r
        estado.update(label=f"Pronóstico listo en {total:.1f} s", state="complete", expanded=False)

    st.session_state["pron"] = {
        "clave": gfs["clave"], "X": gfs["X"], "times": gfs["times"], "meta": servicio.meta_de(gfs),
        "motivo": motivo,
        "tiempos": {"descarga": gfs["segundos"], "ia": t_ia, "riesgo": t_r, "ia_primera": ia["segundos"]},
    }
    if previo is None or previo["clave"] != gfs["clave"]:
        st.session_state.pop("punto_mapa", None)
    return True


def tupla_umbrales():
    return tuple(sorted(st.session_state["umbrales"].items()))


# ---------------------------------------------------------------------------
# Mapa
# ---------------------------------------------------------------------------
def mapa_semaforo(ev, fuente, est, *, clave, alto, demo, marca=None, celda=None):
    m = ev["mapas"][fuente]
    otra = "gfs" if fuente == "ia" else "ia"
    url = mapas.a_data_url(mapas.imagen_semaforo(m["semaforo"], est["puna"], est["factor"]))
    nombre_otra = "Con el GFS crudo" if otra == "gfs" else "Con nuestra IA"
    celdas = mapas.datos_celdas(est["dem"], est["puna"], m["st_min"], m["semaforo"],
                                ev["mapas"][otra]["st_min"], nombre_otra)
    deck = mapas.construir_mapa(lims=est["limites"], url_relieve=est["url_relieve"], url_semaforo=url,
                                celdas=celdas, forma=est["dem"].shape, lugares=servicio.LUGARES, marca=marca,
                                celda_elegida=celda, alto_px=alto, mapa_base=not demo)
    st.pydeck_chart(deck, width="stretch", height=alto, key=clave, on_select=partial(al_tocar_mapa, clave),
                    selection_mode="single-object",
                    alt="Mapa de la puna con el semáforo de frío de cada celda de 3 km")


# ---------------------------------------------------------------------------
# Pestaña 1: Esta noche
# ---------------------------------------------------------------------------
def texto_cuando(dias):
    return {0: "esta noche", 1: "mañana por la noche", 2: "pasado mañana por la noche"}.get(dias, "esa noche")


def pestana_noche(est, demo):
    pulsado = st.button("Actualizar pronóstico (GFS de hoy)", type="primary", key="btn_actualizar",
                        icon=":material/refresh:")
    st.caption("Modo demo: usa el pronóstico guardado, sin internet." if demo else
               "Trae el GFS más nuevo de Open-Meteo (se actualiza 4 veces al día) y lo pasa por nuestra IA.")

    if pulsado:
        cargar_pronostico("cache" if demo else "auto", "boton", demo)
    elif "pron" not in st.session_state:
        if gfs_vivo.ultimo_cache() is not None:
            cargar_pronostico("cache", "arranque", demo)
        else:
            st.info("Todavía no hay ningún pronóstico guardado. "
                    + ("Desactiva «Demo sin internet» y pulsa " if demo else "Pulsa ")
                    + "**Actualizar pronóstico (GFS de hoy)** para descargar el GFS de hoy (necesita internet).")

    pron = st.session_state.get("pron")
    if pron is None:
        return None
    pron["meta"]["edad_h_actual"] = (time.time() - pron["meta"]["descargado_utc"].timestamp()) / 3600
    tiempos = pron["tiempos"]
    st.caption(f"Tiempos del último cálculo: GFS {tiempos['descarga']:.1f} s · "
               f"IA {tiempos['ia']:.1f} s · riesgo {tiempos['riesgo']:.1f} s")

    try:
        ia = ia_cacheada(pron["clave"], pron["X"], pron["times"])
    except Exception as error:
        st.error(f"La IA no pudo correr: {type(error).__name__}: {error}")
        return None
    opciones = servicio.opciones_noches(pron["times"])
    if not opciones:
        st.warning("Este pronóstico no trae ninguna noche completa (18:00 a 07:00). Actualízalo.")
        return None
    por_clave = {o["fecha"].isoformat(): o for o in opciones}
    claves = list(por_clave)

    noche_iso = selector("Noche (de 6 pm a 7 am)", claves, "noche_sel", lambda k: por_clave[k]["etiqueta"])
    fuente = selector("Pronóstico: cambia la fuente y mira cómo cambia la decisión", ["ia", "gfs"],
                      "fuente_sel", servicio.NOMBRE_FUENTE.get)
    noche = por_clave[noche_iso]
    if noche["horas"] < riesgo.HORAS_POR_NOCHE:
        st.caption(f"Esta noche tiene {noche['horas']} de {riesgo.HORAS_POR_NOCHE} horas en el pronóstico.")

    ev = riesgo_cacheado(pron["clave"], noche_iso, tupla_umbrales(), ia["Y_ia"], ia["Y_gfs"], pron["times"])
    otra = "gfs" if fuente == "ia" else "ia"
    Y_sel = ia["Y_ia"] if fuente == "ia" else ia["Y_gfs"]
    r, r_otra = ev["resumen"][fuente], ev["resumen"][otra]
    umb = st.session_state["umbrales"]

    c_res, c_mapa = st.columns([1, 1.45], gap="large")
    with c_res:
        n = r["zonas_en_rojo"]
        html(f'<div class="ap-tarjeta"><div class="ap-etiqueta">{noche["etiqueta"]} · '
             f'{servicio.NOMBRE_FUENTE[fuente]}</div>'
             f'<div class="ap-grande" style="color:{COLOR_SEM[riesgo.ROJO][0]}">{n}</div>'
             f'<div class="ap-grande-txt">{plural(n, "zona", "zonas")} en rojo {texto_cuando(noche["dias"])}</div>'
             f'<div class="ap-mini">Ámbar: <b>{r["zonas_en_ambar"]}</b> · Verde: <b>{r["zonas_en_verde"]}</b> · '
             f'de {r["zonas_total"]} zonas de puna (~9 km cada una)</div></div>')
        n_otra = r_otra["zonas_en_rojo"]
        quien = "Con el GFS crudo" if otra == "gfs" else "Con nuestra IA"
        zonas = ev["zonas"]
        cambian = int((zonas["semaforo_ia"] != zonas["semaforo_gfs"]).sum())
        html(f'<div class="ap-compara">{quien}: <b>{n_otra}</b> {plural(n_otra, "zona", "zonas")} en rojo.<br/>'
             f'<span style="font-size:.95rem;color:#3f4a59">El color cambia en {cambian} '
             f'{plural(cambian, "zona", "zonas")} entre nuestra IA y el GFS crudo.</span></div>')
        nivel = riesgo.ROJO if n else (riesgo.AMBAR if r["zonas_en_ambar"] else riesgo.VERDE)
        fondo, letra = COLOR_SEM[nivel]
        html(f'<div class="ap-reco" style="background:{fondo};color:{letra}">'
             f'<div class="t">{TITULO_SEM[nivel]}</div>'
             f'<div class="c">{riesgo.recomendacion(nivel)}</div></div>')
        pf = servicio.punto_mas_frio(ev, fuente, est, Y_sel, pron["times"])
        if pf is not None:
            hora = f" a las {servicio.hora_corta(pf['hora'])}" if pf["hora"] is not None else ""
            html(f'<div class="ap-tarjeta"><div class="ap-etiqueta">Punto más frío de la puna</div>'
                 f'<div style="font-size:1.6rem;font-weight:800;margin-top:4px">{tt(pf["st_min"])}{hora}</div>'
                 f'<div class="ap-mini">Sensación térmica · lat {pf["lat"]:.3f}, lon {pf["lon"]:.3f} · '
                 f'{pf["altura"]:,.0f} m</div></div>')
        st.caption("Zona: bloque de 3 × 3 celdas (~9 km). Se pinta según la sensación térmica mínima "
                   "promedio de su puna.")
    with c_mapa:
        html(mapas.html_leyenda(umb["umbral_verde"], umb["umbral_rojo"]))
        marca = None
        if pf is not None:
            marca = {"nombre": f"Más frío {tt(pf['st_min'])}", "lat": pf["lat"], "lon": pf["lon"]}
        celda = None
        pm = st.session_state.get("punto_mapa")
        if pm:
            celda = servicio.poligono_celda(pm["i"], pm["j"], est)
        mapa_semaforo(ev, fuente, est, clave="mapa_noche", alto=ALTO_MAPA, demo=demo, marca=marca, celda=celda)
        st.caption("Cada cuadro es una celda de 3 km de puna (3,800 m o más). Pasa el dedo o el mouse "
                   "para ver su valor; tócala para verla en «Mi estancia».")
        if pm:
            info = servicio.info_celda(pm["i"], pm["j"], est)
            st.caption(f"Celda elegida: lat {info['lat']:.3f}, lon {info['lon']:.3f} · "
                       f"{info['altura']:,.0f} m. Mírala en la pestaña «Mi estancia».")

    return {"pron": pron, "ia": ia, "ev": ev, "noche": noche, "fuente": fuente, "otra": otra}


# ---------------------------------------------------------------------------
# Pestaña 2: Mi estancia
# ---------------------------------------------------------------------------
def opciones_lugares(ev, est):
    """Lugares para elegir: zonas más frías (IA), lugares de referencia y el punto tocado en el mapa."""
    opciones = {}
    for k, z in enumerate(servicio.zonas_mas_frias(ev, est, "ia", n=3), start=1):
        opciones[f"Zona más fría n.º {k} (IA)"] = {"i": z["i"], "j": z["j"], "lugar": "tu zona",
                                                   "detalle": f"zona {z['zona']}"}
    for l in servicio.LUGARES:
        i, j = riesgo.celda_mas_cercana(l["lat"], l["lon"], est["lats"], est["lons"])
        nombre = l["nombre"] + (f" ({l['nota']})" if l.get("nota") else "")
        opciones[nombre] = {"i": i, "j": j, "lugar": f"la zona de {l['nombre']}",
                            "detalle": f"cerca de lat {l['lat']:.3f}, lon {l['lon']:.3f}"}
    pm = st.session_state.get("punto_mapa")
    if pm:
        opciones[OPCION_MAPA] = {"i": pm["i"], "j": pm["j"], "lugar": "tu zona", "detalle": "elegido en el mapa"}
    return opciones


def grafico_horas(df, umb, sombrear_noches=False):
    """Líneas por hora: T (continua) y sensación térmica (discontinua); IA azul, GFS gris."""
    df = df.copy()
    df["hora_txt"] = [f"{servicio.fecha_corta(h.date())} {h:%H:%M}" for h in pd.to_datetime(df["hora"])]
    colores = alt.Scale(domain=["Nuestra IA", "GFS crudo"], range=[AZUL_IA, GRIS_GFS])
    trazos = alt.Scale(domain=["Temperatura", "Sensación térmica"], range=[[1, 0], [6, 4]])
    cerca = alt.selection_point(nearest=True, on="mouseover", fields=["hora"], empty=False, clear="mouseout")
    eje_x = alt.X("hora:T", title="Hora de Perú",
                  axis=alt.Axis(format="%d/%m %Hh" if sombrear_noches else "%H:%M", labelAngle=0,
                                tickCount=6 if sombrear_noches else 8, grid=False))
    base = alt.Chart(df).encode(
        x=eje_x,
        y=alt.Y("valor:Q", title="°C", scale=alt.Scale(zero=False, nice=True),
                axis=alt.Axis(gridColor="#e7e7e7")),
        color=alt.Color("fuente:N", scale=colores, legend=alt.Legend(title=None, orient="top")),
        strokeDash=alt.StrokeDash("variable:N", scale=trazos, legend=alt.Legend(title=None, orient="top")),
    )
    lineas = base.mark_line(strokeWidth=2.4, interpolate="monotone")
    puntos = base.mark_circle(size=60).encode(
        opacity=alt.condition(cerca, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("hora_txt:N", title="Hora"), alt.Tooltip("fuente:N", title="Fuente"),
                 alt.Tooltip("variable:N", title="Variable"), alt.Tooltip("valor:Q", title="°C", format=".1f")],
    ).add_params(cerca)
    regla = alt.Chart(df).mark_rule(color="#9aa3ad", strokeWidth=1).encode(x="hora:T").transform_filter(cerca)
    capas = []
    for valor, nombre, color in ((umb["umbral_rojo"], f"rojo ≤ {tt(umb['umbral_rojo'])}", COLOR_SEM[riesgo.ROJO][0]),
                                 (umb["umbral_verde"], f"verde > {tt(umb['umbral_verde'])}", COLOR_SEM[riesgo.VERDE][0])):
        dato = pd.DataFrame({"valor": [valor], "nombre": [nombre]})
        capas.append(alt.Chart(dato).mark_rule(strokeWidth=1, opacity=0.8, color=color).encode(y="valor:Q"))
        capas.append(alt.Chart(dato).mark_text(align="left", dx=4, dy=-6, fontSize=11, color=color).encode(
            y="valor:Q", x=alt.value(0), text="nombre:N"))
    capas += [lineas, puntos, regla]
    if sombrear_noches:
        horas = pd.to_datetime(df["hora"])
        dias = pd.date_range(horas.min().normalize() - pd.Timedelta(days=1), horas.max().normalize(), freq="D")
        noches = pd.DataFrame({"inicio": dias + pd.Timedelta(hours=18), "fin": dias + pd.Timedelta(hours=31)})
        noches["inicio"] = noches["inicio"].clip(lower=horas.min())
        noches["fin"] = noches["fin"].clip(upper=horas.max())
        noches = noches[noches["fin"] > noches["inicio"]]
        sombra = alt.Chart(noches).mark_rect(color="#e8edf4", opacity=0.7).encode(x="inicio:T", x2="fin:T")
        capas.insert(0, sombra)
    return alt.layer(*capas).properties(height=320)


def pestana_estancia(ctx, est, demo):
    if ctx is None:
        st.info("Primero carga un pronóstico en la pestaña «Esta noche».")
        return
    ev, fuente, otra, noche, pron, ia = ctx["ev"], ctx["fuente"], ctx["otra"], ctx["noche"], ctx["pron"], ctx["ia"]
    umb = st.session_state["umbrales"]
    opciones = opciones_lugares(ev, est)
    claves = list(opciones)
    if st.session_state.get("lugar_sel") not in claves:
        st.session_state["lugar_sel"] = claves[0]

    c1, c2 = st.columns([1, 1.15], gap="large")
    with c1:
        sel = st.selectbox("Elige tu estancia (o toca una celda del mapa)", claves, key="lugar_sel")
        punto = opciones[sel]
        i, j = punto["i"], punto["j"]
        info = servicio.info_celda(i, j, est)
        mapa_semaforo(ev, fuente, est, clave="mapa_estancia", alto=ALTO_MAPA_CHICO, demo=demo,
                      celda=servicio.poligono_celda(i, j, est))
    with c2:
        tipo = "puna" if info["es_puna"] else "bajo la puna"
        st.markdown(f"**{sel}** · celda de 3 km más cercana: lat {info['lat']:.3f}, lon {info['lon']:.3f} · "
                    f"**{info['altura']:,.0f} m** ({tipo}) · {noche['etiqueta']}")
        m = ev["mapas"][fuente]
        sem = int(m["semaforo"][i, j])
        st_min, t_min = float(m["st_min"][i, j]), float(m["t_min"][i, j])
        v_max, v_st = float(m["viento_max"][i, j]), float(m["viento_en_st_min"][i, j])
        Y_sel = ia["Y_ia"] if fuente == "ia" else ia["Y_gfs"]
        hora = servicio.hora_de_minima(i, j, pron["times"], Y_sel, noche["fecha"], fuente)
        fondo, letra = COLOR_SEM[sem]
        html(f'<div class="ap-reco" style="background:{fondo};color:{letra}">'
             f'<div class="t">{TITULO_SEM[sem]}</div>'
             f'<div class="c">{riesgo.recomendacion(sem)}</div>'
             f'<div style="font-size:.9rem;margin-top:8px;opacity:.95">Según {servicio.NOMBRE_FUENTE[fuente].lower()}'
             f' · {texto_cuando(noche["dias"])}</div></div>')
        hora_txt = f" ({servicio.hora_corta(hora)})" if hora is not None else ""
        html('<div class="ap-cifras">'
             f'<div class="ap-cifra"><div class="v">{tt(st_min)}</div><div class="n">sensación térmica mínima{hora_txt}</div></div>'
             f'<div class="ap-cifra"><div class="v">{tt(t_min)}</div><div class="n">temperatura mínima</div></div>'
             f'<div class="ap-cifra"><div class="v">{v_max:.0f} km/h</div><div class="n">viento máximo</div></div>'
             '</div>')
        m2 = ev["mapas"][otra]
        sem2 = int(m2["semaforo"][i, j])
        quien = "Con el GFS crudo" if otra == "gfs" else "Con nuestra IA"
        html(f'<div class="ap-compara">{quien}: <b>{str(riesgo.nombre_semaforo(sem2)).capitalize()}</b> '
             f'({tt(float(m2["st_min"][i, j]))} de sensación térmica mínima)</div>')
        if not info["es_puna"]:
            st.caption(f"Este punto está a {info['altura']:,.0f} m, bajo la puna (< {riesgo.PUNA_MIN_M:,} m): "
                       "se muestra para contrastar.")
        msg = riesgo.mensaje_whatsapp(st_min, v_st, sem, lugar=punto["lugar"],
                                      umbral_verde=umb["umbral_verde"], umbral_rojo=umb["umbral_rojo"])
        cuando = {1: "Mañana en la noche", 2: "Pasado mañana en la noche"}.get(noche["dias"])
        if cuando is None and noche["dias"] != 0:
            cuando = f"La noche del {servicio.fecha_corta(noche['fecha'])}"
        if cuando:
            msg = msg.replace("Esta noche", cuando, 1).replace(" esta noche", f" {cuando.lower()}", 1)
        st.markdown("**Mensaje listo para WhatsApp** · cópialo con el botón de la esquina")
        st.code(msg, language=None, wrap_lines=True)

    st.markdown(f"#### Hora por hora: temperatura y sensación térmica · {noche['etiqueta']}")
    ver_todo = st.toggle("Ver todo el pronóstico (no solo esta noche)", key="ver_todo")
    serie = riesgo.serie_punto(i, j, pron["times"], ia["Y_ia"], ia["Y_gfs"],
                               noche=None if ver_todo else noche["fecha"])
    df = servicio.serie_larga(serie)
    if df.empty:
        st.info("No hay horas para mostrar en este punto.")
    else:
        st.altair_chart(grafico_horas(df, umb, sombrear_noches=ver_todo), width="stretch")
        st.caption("Azul: nuestra IA · gris: GFS crudo. Línea continua: temperatura; discontinua: "
                   "sensación térmica (frío + viento). Hora de Perú." + (" Fondo celeste: noche." if ver_todo else ""))


# ---------------------------------------------------------------------------
# Pestaña 3: La alerta que paga (SIMULACIÓN)
# ---------------------------------------------------------------------------
def pestana_alerta(ctx):
    html('<div class="ap-sim">SIMULACIÓN: no es un seguro real ni un pago real</div>')
    if ctx is None:
        st.info("Primero carga un pronóstico en la pestaña «Esta noche».")
        return
    ev, noche = ctx["ev"], ctx["noche"]
    umb = st.session_state["umbrales"]
    st.markdown(f"**{noche['etiqueta']}** (cámbiala en «Esta noche»). Un fondo comunal o un seguro "
                "paramétrico podría pagar automáticamente a las zonas donde el frío pasa un límite.")
    st.markdown(f"**Índice de frío de una zona:** suma, en la noche, de cuántos grados bajo "
                f"{tt(umb['umbral_hgf'])} estuvo la sensación térmica, hora por hora (promedio de su puna). "
                f"Se mide en horas-grado (°C·h).")
    st.markdown(f"**Regla del pago simulado:** si el índice supera **{umb['disparador']:.1f} °C·h**, la zona "
                f"recibe **{soles(umb['monto_por_zona'])}**. Los valores se cambian en la barra lateral.")
    r_ia, r_gfs = ev["resumen"]["ia"], ev["resumen"]["gfs"]
    z = ev["zonas"]
    solo_ia = int((z["dispara_ia"] & ~z["dispara_gfs"]).sum())
    html('<div class="ap-cifras">'
         f'<div class="ap-cifra"><div class="v" style="color:{AZUL_IA}">{r_ia["zonas_que_disparan"]}</div>'
         '<div class="n">zonas que disparan con nuestra IA</div></div>'
         f'<div class="ap-cifra"><div class="v" style="color:#5f6670">{r_gfs["zonas_que_disparan"]}</div>'
         '<div class="n">zonas que disparan con el GFS crudo</div></div>'
         f'<div class="ap-cifra"><div class="v" style="color:{AZUL_IA}">{soles(r_ia["monto_total_simulado"])}</div>'
         '<div class="n">monto total simulado con IA</div></div>'
         f'<div class="ap-cifra"><div class="v" style="color:#5f6670">{soles(r_gfs["monto_total_simulado"])}</div>'
         '<div class="n">monto total simulado con GFS</div></div>'
         '</div>')
    if solo_ia:
        st.markdown(f"Con el GFS crudo, **{solo_ia} {plural(solo_ia, 'zona', 'zonas')}** que sí pasan ese frío "
                    "según nuestra IA se quedarían sin pago.")
    tabla = servicio.tabla_alerta(ev)
    formato_num = {c: st.column_config.NumberColumn(format="%.1f") for c in ("Índice IA (°C·h)", "Índice GFS (°C·h)")}
    st.dataframe(
        tabla, hide_index=True, width="stretch", height=440,
        column_config={
            "Lat": st.column_config.NumberColumn(format="%.3f"),
            "Lon": st.column_config.NumberColumn(format="%.3f"),
            "Altura (m)": st.column_config.NumberColumn(format="%d"),
            "Monto IA (S/)": st.column_config.NumberColumn(format="%d"),
            "Monto GFS (S/)": st.column_config.NumberColumn(format="%d"),
            **formato_num,
        },
    )
    st.caption(f"{len(tabla)} zonas con puna, ordenadas de mayor a menor índice con nuestra IA. "
               "Zona = bloque de 3 × 3 celdas de 3 km (~9 km). SIMULACIÓN: no es un seguro real ni un pago real.")


# ---------------------------------------------------------------------------
# Pestaña 4: Evidencia
# ---------------------------------------------------------------------------
def grafico_evidencia(largo):
    orden = list(dict.fromkeys(largo["franja"]))
    largo = largo.copy()
    largo["texto"] = largo["acierto"].map(lambda v: f"{v:.0f}%")
    colores = alt.Scale(domain=["GFS crudo", "Nuestra IA"], range=[GRIS_GFS, AZUL_IA])
    base = alt.Chart(largo).encode(
        y=alt.Y("franja:N", sort=orden, title=None, axis=alt.Axis(labelFontSize=12, labelLimit=140)),
        yOffset=alt.YOffset("fuente:N", sort=["GFS crudo", "Nuestra IA"]),
        x=alt.X("acierto:Q", title="% de aciertos «¿hiela esta noche?»", scale=alt.Scale(domain=[0, 105]),
                axis=alt.Axis(gridColor="#e7e7e7", values=[0, 25, 50, 75, 100])),
        color=alt.Color("fuente:N", scale=colores, legend=alt.Legend(title=None, orient="top")),
        tooltip=[alt.Tooltip("franja:N", title="Franja"), alt.Tooltip("fuente:N", title="Fuente"),
                 alt.Tooltip("acierto:Q", title="% de aciertos", format=".1f")],
    )
    barras = base.mark_bar(cornerRadiusEnd=4)
    textos = base.mark_text(align="left", dx=4, fontSize=12, color=TINTA).encode(text="texto:N")
    return alt.layer(barras, textos).properties(height=alt.Step(22))


def pestana_evidencia():
    st.markdown("#### ¿Acierta el pronóstico a la pregunta «¿hiela esta noche?»")
    datos = servicio.leer_evidencia()
    if datos is None:
        st.info("La evidencia se está calculando: corre `python scripts/evidencia.py`")
    elif "error" in datos:
        st.warning(f"No se pudo leer docs/evidencia.json ({datos['error']}). "
                   "Vuelve a correr `python scripts/evidencia.py`.")
    else:
        largo, ancha = servicio.tabla_evidencia(datos)
        partes = [p for p in (
            f"Periodo: {datos['periodo']}" if datos.get("periodo") else "",
            f"{datos['n_noches']} noches" if datos.get("n_noches") else "",
            f"Criterio: {datos['criterio']}" if datos.get("criterio") else "",
        ) if p]
        st.markdown("Juez: el **WRF real** de la competencia (3 km). Por celda y noche se compara si el "
                    "pronóstico dice que hiela (mínima bajo 0 °C) con lo que pasó en el WRF.")
        if partes:
            st.caption(" · ".join(partes))
        st.altair_chart(grafico_evidencia(largo), width="stretch")
        st.dataframe(ancha, hide_index=True, width="stretch")
        ref = datos.get("referencia_usuario")
        if isinstance(ref, dict) and ref:
            st.markdown("**Referencia**")
            st.markdown("\n".join(f"- **{k}**: {v}" for k, v in ref.items()))
        elif isinstance(ref, str) and ref:
            st.markdown(f"**Referencia:** {ref}")
        if datos.get("generado"):
            st.caption(f"Generado: {datos['generado']}")
    if servicio.RUTA_IMAGEN_EVIDENCIA.exists():
        st.image(str(servicio.RUTA_IMAGEN_EVIDENCIA),
                 caption="Una hora real (25 jun 2024, 07:00 hora de Perú). Izquierda: GFS de entrada (~28 km). "
                         "Centro: nuestra IA (3 km). Derecha: el WRF real (3 km). Arriba temperatura, "
                         "abajo humedad. El error medio baja de 2.8 °C a 0.7 °C.",
                 width="stretch")


# ---------------------------------------------------------------------------
# Pestaña 5: Cómo funciona y límites
# ---------------------------------------------------------------------------
def pestana_como_funciona():
    st.markdown("#### Cómo funciona")
    pasos = [
        ("", "GFS de 28 km", "Pronóstico global de Open-Meteo, actualizado 4 veces al día."),
        ("ia", "Nuestra IA", "12 U-Nets + kernel ridge regional: el mismo modelo del envío final en Kaggle "
                             "(score 0.51212)."),
        ("", "Mapas de 3 km", "Humedad, temperatura y viento, hora por hora, en 70 × 35 celdas."),
        ("", "Riesgo por zona", "Sensación térmica, semáforo de la noche y la alerta que paga (simulada)."),
    ]
    bloques = []
    for k, (clase, titulo, desc) in enumerate(pasos):
        if k:
            bloques.append('<div class="ap-flecha">→</div>')
        bloques.append(f'<div class="ap-paso {clase}"><div class="t">{k + 1}. {titulo}</div>'
                       f'<div class="d">{desc}</div></div>')
    html('<div class="ap-flujo">' + "".join(bloques) + "</div>")
    st.markdown(
        f"- **Puna:** celdas a {riesgo.PUNA_MIN_M:,} m o más (ovejas, vacunos y alpacas).\n"
        "- **Sensación térmica:** fórmula de enfriamiento por viento de Environment Canada (temperatura + viento).\n"
        "- **Noche:** de 6 pm a 7 am, hora de Perú. Se toma la sensación térmica más baja de la noche.\n"
        "- **Semáforo:** verde, ámbar o rojo según los umbrales de la barra lateral.")

    st.markdown("#### Huellas de los pesos (SHA-256)")
    huellas = servicio.leer_huellas()
    if huellas is None:
        st.info("Todavía no está models/PESOS_SHA256.txt: no hay huellas que mostrar.")
    elif not huellas:
        st.warning("models/PESOS_SHA256.txt está vacío o no tiene el formato 'hash  ruta'.")
    else:
        st.caption("Sirven para comprobar que la app usa exactamente los pesos del envío final. "
                   "Compáralas con: shasum -a 256 <archivo>")
        filas = "".join(f'<div style="margin:6px 0"><b>{h["archivo"]}</b><br/>'
                        f'<span class="ap-huella">{h["sha256"]}</span></div>' for h in huellas)
        html(f'<div class="ap-tarjeta">{filas}</div>')

    st.markdown("#### Límites")
    st.markdown(
        "- **No predice nieve, granizo ni lluvia.** Solo humedad, temperatura y viento.\n"
        "- **La referencia es el WRF**, un modelo de alta resolución; no son estaciones en el campo.\n"
        "- **Mide la exposición al frío, no la muerte de animales.**\n"
        "- **El pago es una simulación:** no es un seguro real ni un pago real.\n"
        "- **El pastor decide.** Ayni Puna solo ayuda a decidir a tiempo.")


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
def main():
    html(CSS)
    iniciar_estado()
    demo, umbrales = barra_lateral()
    st.session_state["umbrales"] = umbrales
    encabezado()
    caja_fuente = st.container()
    try:
        est = estaticos()
    except Exception as error:
        st.error(f"No se pudo leer data/static.npz: {type(error).__name__}: {error}")
        st.stop()
    pestanas = st.tabs(PESTANAS)
    with pestanas[0]:
        ctx = pestana_noche(est, demo)
    with caja_fuente:
        mostrar_fuente(demo)
    with pestanas[1]:
        pestana_estancia(ctx, est, demo)
    with pestanas[2]:
        pestana_alerta(ctx)
    with pestanas[3]:
        pestana_evidencia()
    with pestanas[4]:
        pestana_como_funciona()


main()
