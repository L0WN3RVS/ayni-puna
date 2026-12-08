"""
Ayni Puna · Mapas: relieve hecho con el DEM y capas del semáforo de frío.

Todo se dibuja en la computadora, sin internet:
  * El relieve (sombreado + tinte por altura) sale del DEM de data/static.npz.
  * El semáforo de cada celda de 3 km se pinta como una imagen PNG transparente.
  * El mapa usa deck.gl (pydeck), que ya viene dentro de Streamlit: no necesita
    descargar nada para dibujarse. Con internet se puede poner debajo el mapa
    base de Carto (no pide clave).

Convenciones: las grillas del WRF vienen con la FILA 0 = SUR. Las imágenes van con
la fila 0 = NORTE (arriba), así que aquí se voltean las filas antes de dibujarlas.
"""
from __future__ import annotations

import base64
import io
import json

import numpy as np

import riesgo

# Colores del semáforo (los mismos de riesgo.py, para que todo el producto hable igual)
COLORES = {
    riesgo.VERDE: riesgo.COLORES_SEMAFORO[riesgo.VERDE],
    riesgo.AMBAR: riesgo.COLORES_SEMAFORO[riesgo.AMBAR],
    riesgo.ROJO: riesgo.COLORES_SEMAFORO[riesgo.ROJO],
}
NOMBRES = {riesgo.VERDE: "Verde", riesgo.AMBAR: "Ámbar", riesgo.ROJO: "Rojo", riesgo.SIN_DATO: "Sin dato"}

FACTOR = 8            # cada celda de 3 km se dibuja con FACTOR x FACTOR píxeles
ALFA_SEMAFORO = 0.78  # opacidad de las celdas pintadas (deja ver un poco el relieve)

# Tinte del relieve por altura (m): tonos suaves para que resalte el semáforo
_TINTE_ALTURAS = np.array([0, 1500, 3000, 3800, 4600, 5000, 6000], dtype=float)
_TINTE_COLORES = np.array([
    (228, 224, 206),   # costa y valles bajos
    (224, 221, 202),
    (216, 216, 198),
    (208, 212, 199),   # inicio de la puna
    (214, 215, 214),
    (243, 245, 249),   # nieve y glaciar
    (255, 255, 255),
], dtype=float)


# ---------------------------------------------------------------------------
# Geometría de la grilla
# ---------------------------------------------------------------------------
def hex_a_rgb(color):
    """'#c62828' -> (198, 40, 40)."""
    c = color.lstrip("#")
    return tuple(int(c[k:k + 2], 16) for k in (0, 2, 4))


def bordes(centros):
    """Bordes de las celdas a partir de sus centros (n centros -> n + 1 bordes)."""
    c = np.asarray(centros, dtype=float).ravel()
    medio = (c[:-1] + c[1:]) / 2
    return np.concatenate([[c[0] - (c[1] - c[0]) / 2], medio, [c[-1] + (c[-1] - c[-2]) / 2]])


def limites(lats, lons):
    """Límites del dominio en grados: dict con sur, norte, oeste, este (bordes de las celdas)."""
    bl, bo = bordes(lats), bordes(lons)
    return {"sur": float(bl.min()), "norte": float(bl.max()),
            "oeste": float(bo.min()), "este": float(bo.max())}


def tamano_celda_m(lats, lons):
    """Tamaño aproximado de una celda en metros (dy, dx)."""
    lat_media = float(np.mean(lats))
    dy = float(np.mean(np.abs(np.diff(lats)))) * 111_320.0
    dx = float(np.mean(np.abs(np.diff(lons)))) * 111_320.0 * np.cos(np.deg2rad(lat_media))
    return dy, dx


# ---------------------------------------------------------------------------
# Relieve (sombreado) a partir del DEM
# ---------------------------------------------------------------------------
def _ampliar_suave(a, factor):
    """Amplía un arreglo 2D con interpolación suave (scipy si está; si no, bilineal con numpy)."""
    try:
        from scipy.ndimage import zoom
        return zoom(a, factor, order=3, mode="nearest", grid_mode=True)
    except Exception:
        filas, cols = a.shape
        y = (np.arange(filas * factor) + 0.5) / factor - 0.5
        x = (np.arange(cols * factor) + 0.5) / factor - 0.5
        y = np.clip(y, 0, filas - 1)
        x = np.clip(x, 0, cols - 1)
        y0 = np.minimum(np.floor(y).astype(int), filas - 2)
        x0 = np.minimum(np.floor(x).astype(int), cols - 2)
        dy = (y - y0)[:, None]
        dx = (x - x0)[None, :]
        a00 = a[y0][:, x0]
        a01 = a[y0][:, x0 + 1]
        a10 = a[y0 + 1][:, x0]
        a11 = a[y0 + 1][:, x0 + 1]
        return (a00 * (1 - dx) + a01 * dx) * (1 - dy) + (a10 * (1 - dx) + a11 * dx) * dy


def sombreado(dem, lats, lons, factor=FACTOR, azimut=315.0, altura_sol=40.0, exageracion=3.0):
    """
    Relieve sombreado (0 = sombra, 1 = luz) con luz desde el noroeste.
    Devuelve (sombra, dem_ampliado), ambos con FILA 0 = NORTE y tamaño (70*factor, 35*factor).
    """
    dem_n = np.asarray(dem, dtype=float)[::-1]              # fila 0 = norte
    grande = _ampliar_suave(dem_n, factor)
    dy, dx = tamano_celda_m(lats, lons)
    dzdy, dzdx = np.gradient(grande * exageracion, dy / factor, dx / factor)  # dzdy: hacia el sur
    pendiente = np.arctan(np.hypot(dzdx, dzdy))
    orientacion = np.arctan2(dzdy, -dzdx)
    zenit = np.deg2rad(90.0 - altura_sol)
    azimut_mat = np.deg2rad((360.0 - azimut + 90.0) % 360.0)
    luz = (np.cos(zenit) * np.cos(pendiente)
           + np.sin(zenit) * np.sin(pendiente) * np.cos(azimut_mat - orientacion))
    return np.clip(luz, 0.0, 1.0), grande


def imagen_relieve(sombra, dem_grande):
    """Imagen RGB (uint8) del relieve: tinte suave por altura multiplicado por el sombreado."""
    tinte = np.stack([np.interp(dem_grande, _TINTE_ALTURAS, _TINTE_COLORES[:, k]) for k in range(3)], axis=-1)
    luz = 0.42 + 0.70 * sombra[..., None]
    return np.clip(tinte * luz, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Semáforo como imagen
# ---------------------------------------------------------------------------
def imagen_semaforo(semaforo, mascara, factor=FACTOR, alfa=ALFA_SEMAFORO):
    """
    Imagen RGBA (uint8) con FILA 0 = NORTE: cada celda de puna con el color de su semáforo,
    el resto transparente. semaforo y mascara vienen con fila 0 = sur (como el WRF).
    """
    sem = np.asarray(semaforo)[::-1]
    mas = np.asarray(mascara, dtype=bool)[::-1]
    rgba = np.zeros(sem.shape + (4,), dtype=np.uint8)
    for codigo, color in COLORES.items():
        sel = (sem == codigo) & mas
        rgba[sel, :3] = hex_a_rgb(color)
        rgba[sel, 3] = int(round(255 * alfa))
    return np.repeat(np.repeat(rgba, factor, axis=0), factor, axis=1)


def a_data_url(imagen, formato="PNG", calidad=88):
    """Imagen numpy (RGB o RGBA, uint8) -> 'data:image/...;base64,...' para usarla dentro del mapa."""
    from PIL import Image

    buf = io.BytesIO()
    img = Image.fromarray(np.asarray(imagen, dtype=np.uint8))
    if formato.upper() in ("JPG", "JPEG"):
        img.convert("RGB").save(buf, format="JPEG", quality=calidad, optimize=True)
        tipo = "jpeg"
    else:
        img.save(buf, format="PNG", optimize=True)
        tipo = "png"
    return f"data:image/{tipo};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


# ---------------------------------------------------------------------------
# Datos de las celdas para el mapa interactivo
# ---------------------------------------------------------------------------
def poligonos_celdas(lats, lons, decimales=4):
    """Lista (fila, col, polígono [[lon, lat], ...]) de todas las celdas (fila 0 = sur)."""
    bl, bo = bordes(lats), bordes(lons)
    salida = []
    for i in range(len(lats)):
        s, n = round(float(bl[i]), decimales), round(float(bl[i + 1]), decimales)
        for j in range(len(lons)):
            o, e = round(float(bo[j]), decimales), round(float(bo[j + 1]), decimales)
            salida.append((i, j, [[o, s], [e, s], [e, n], [o, n]]))
    return salida


def _txt_temp(x):
    return riesgo.texto_temperatura(x) if np.isfinite(x) else "sin dato"


def datos_celdas(dem, mascara, st_min, semaforo, st_min_otra, nombre_otra):
    """
    Filas cortas para la capa de celdas (clic y tooltip), una por celda:
      fila, col (0 = sur / oeste), n (semáforo o 'Bajo la puna'), alt (m), st (ST mínima) y
      cmp (línea con la otra fuente, solo en la puna).
    st_min / semaforo son de la fuente que se ve; st_min_otra es de la otra fuente.
    El polígono de cada celda lo arma deck.gl con fila y col (ver expresion_poligono).
    """
    filas = []
    n_filas, n_cols = np.shape(dem)
    for i in range(n_filas):
        for j in range(n_cols):
            if mascara[i, j]:
                n = NOMBRES.get(int(semaforo[i, j]), "Sin dato")
                cmp = f"<br/>{nombre_otra}: {_txt_temp(float(st_min_otra[i, j]))}"
            else:
                n, cmp = "Bajo la puna", ""
            filas.append({"fila": i, "col": j, "n": n, "alt": f"{float(dem[i, j]):,.0f}",
                          "st": _txt_temp(float(st_min[i, j])), "cmp": cmp})
    return filas


def expresion_poligono(lims, forma):
    """
    Expresión de deck.gl que arma el cuadrado de cada celda a partir de 'fila' y 'col'
    (la grilla es regular en lat/lon). Así no se mandan miles de coordenadas al navegador.
    """
    n_filas, n_cols = forma
    dy = (lims["norte"] - lims["sur"]) / n_filas
    dx = (lims["este"] - lims["oeste"]) / n_cols
    s = f"({lims['sur']:.6f}+fila*{dy:.8f})"
    n = f"({lims['sur']:.6f}+(fila+1)*{dy:.8f})"
    o = f"({lims['oeste']:.6f}+col*{dx:.8f})"
    e = f"({lims['oeste']:.6f}+(col+1)*{dx:.8f})"
    return f"[[{o},{s}],[{e},{s}],[{e},{n}],[{o},{n}]]"


# ---------------------------------------------------------------------------
# Mapa (pydeck / deck.gl)
# ---------------------------------------------------------------------------
FUENTE_TEXTO = "Helvetica Neue, Helvetica, Arial, sans-serif"


def literal(texto):
    """
    Texto que pydeck debe pasar tal cual. pydeck convierte los textos en expresiones de
    JavaScript, salvo si van entre comillas iguales; usamos acentos graves (`), que no
    aparecen en una URL base64 ni en un nombre de fuente.
    """
    return f"`{texto}`"


def vista_inicial(lims, alto_px=560):
    """Centro y zoom para que el dominio entre a lo alto del mapa."""
    import pydeck as pdk

    lat_c = (lims["sur"] + lims["norte"]) / 2
    lon_c = (lims["oeste"] + lims["este"]) / 2
    alto_grados = lims["norte"] - lims["sur"]
    # píxeles por grado a zoom z = 256 * 2**z / 360  ->  despejamos z con 8% de margen
    zoom = float(np.log2(alto_px * 0.92 * 360.0 / (256.0 * alto_grados)))
    return pdk.ViewState(latitude=lat_c, longitude=lon_c, zoom=round(zoom, 2),
                         min_zoom=6, max_zoom=12, pitch=0, bearing=0)


def _clase_deck_compacta():
    """Deck de pydeck que se manda al navegador sin sangrías (pydeck usa indent=2: pesa ~3 veces más)."""
    import pydeck as pdk

    class DeckCompacto(pdk.Deck):
        def to_json(self):
            try:
                from pydeck.bindings.json_tools import default_serialize
                return json.dumps(self, sort_keys=True, default=default_serialize, separators=(",", ":"))
            except Exception:
                return super().to_json()

    return DeckCompacto


def construir_mapa(*, lims, url_relieve, url_semaforo, celdas, forma=(70, 35), lugares=None, marca=None,
                   celda_elegida=None, alto_px=560, mapa_base=False):
    """
    Arma el mapa deck.gl con estas capas (de abajo hacia arriba):
      relieve (imagen) -> semáforo (imagen) -> celdas (invisibles, para clic y tooltip)
      -> celda elegida (borde) -> lugares de referencia -> marca (p. ej. el punto más frío).
    celdas: filas de datos_celdas. forma: (filas, columnas) de la grilla.
    lugares: lista de dicts {nombre, lat, lon}. marca: dict {nombre, lat, lon} o None.
    celda_elegida: polígono [[lon, lat], ...] o None. mapa_base: True para el mapa de Carto (internet).
    """
    import pydeck as pdk

    caja = [lims["oeste"], lims["sur"], lims["este"], lims["norte"]]
    capas = [
        pdk.Layer("BitmapLayer", id="relieve", image=literal(url_relieve), bounds=caja, opacity=1.0),
        pdk.Layer("BitmapLayer", id="semaforo", image=literal(url_semaforo), bounds=caja, opacity=1.0),
        pdk.Layer(
            "PolygonLayer", id="celdas", data=celdas, get_polygon=expresion_poligono(lims, forma),
            get_fill_color=[255, 255, 255, 1], stroked=False, filled=True,
            pickable=True, auto_highlight=True, highlight_color=[20, 20, 20, 70],
        ),
    ]
    if celda_elegida is not None:
        capas.append(pdk.Layer(
            "PolygonLayer", id="elegida", data=[{"poligono": celda_elegida}], get_polygon="poligono",
            filled=False, stroked=True, get_line_color=[17, 17, 17, 255], line_width_min_pixels=3,
            pickable=False,
        ))
    if lugares:
        datos = [{"nombre": l["nombre"], "pos": [float(l["lon"]), float(l["lat"])]} for l in lugares]
        capas.append(pdk.Layer(
            "ScatterplotLayer", id="lugares", data=datos, get_position="pos", get_radius=900,
            radius_min_pixels=4, radius_max_pixels=8, get_fill_color=[255, 255, 255, 255],
            stroked=True, get_line_color=[30, 30, 30, 255], line_width_min_pixels=1.5, pickable=False,
        ))
        capas.append(pdk.Layer(
            "TextLayer", id="nombres", data=datos, get_position="pos", get_text="nombre",
            get_size=12, get_color=[25, 25, 25, 255], get_text_anchor="'start'",
            get_alignment_baseline="'center'", get_pixel_offset=[9, 0], background=True,
            get_background_color=[255, 255, 255, 215], background_padding=[4, 2, 4, 2],
            font_family=literal(FUENTE_TEXTO), character_set=literal("auto"), pickable=False,
        ))
    if marca is not None:
        dato = [{"nombre": marca["nombre"], "pos": [float(marca["lon"]), float(marca["lat"])]}]
        capas.append(pdk.Layer(
            "ScatterplotLayer", id="marca", data=dato, get_position="pos", get_radius=1500,
            radius_min_pixels=9, radius_max_pixels=14, filled=False, stroked=True,
            get_line_color=[27, 100, 190, 255], line_width_min_pixels=3, pickable=False,
        ))
        capas.append(pdk.Layer(
            "TextLayer", id="marca_txt", data=dato, get_position="pos", get_text="nombre",
            get_size=12, get_color=[255, 255, 255, 255], get_text_anchor="'middle'",
            get_alignment_baseline="'bottom'", get_pixel_offset=[0, -16], background=True,
            get_background_color=[27, 100, 190, 235], background_padding=[5, 3, 5, 3],
            font_family=literal(FUENTE_TEXTO), font_weight=700, character_set=literal("auto"),
            pickable=False,
        ))

    tooltip = {
        "html": "<b>{n}</b> · {alt} m<br/>Sensación térmica mínima: <b>{st}</b>{cmp}",
        "style": {"backgroundColor": "#ffffff", "color": "#191919", "fontSize": "13px",
                  "lineHeight": "1.35", "padding": "8px 10px", "borderRadius": "8px",
                  "boxShadow": "0 2px 8px rgba(0,0,0,.18)", "maxWidth": "260px"},
    }
    opciones = {"map_provider": "carto", "map_style": "light"} if mapa_base else {"map_provider": None, "map_style": None}
    Deck = _clase_deck_compacta()
    return Deck(layers=capas, initial_view_state=vista_inicial(lims, alto_px), tooltip=tooltip, **opciones)


def html_leyenda(umbral_verde, umbral_rojo):
    """Leyenda HTML del semáforo (con texto, no solo color)."""
    ttxt = riesgo.texto_temperatura
    items = [
        (COLORES[riesgo.ROJO], "Rojo", f"sensación térmica mínima ≤ {ttxt(umbral_rojo)}"),
        (COLORES[riesgo.AMBAR], "Ámbar", f"entre {ttxt(umbral_rojo)} y {ttxt(umbral_verde)}"),
        (COLORES[riesgo.VERDE], "Verde", f"más de {ttxt(umbral_verde)}"),
    ]
    partes = [
        f'<span class="ap-ley"><span class="ap-cuadro" style="background:{c}"></span>'
        f'<b>{n}</b>&nbsp;{t}</span>' for c, n, t in items
    ]
    partes.append('<span class="ap-ley"><span class="ap-cuadro ap-vacio"></span>'
                  f'Sin color: bajo la puna (&lt; {riesgo.PUNA_MIN_M:,} m)</span>')
    return '<div class="ap-leyenda">' + "".join(partes) + "</div>"
