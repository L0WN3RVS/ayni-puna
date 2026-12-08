"""Pruebas de app/riesgo.py (lógica de riesgo por frío de Ayni Puna)."""
import datetime as dt
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import riesgo as r

RAIZ = Path(__file__).resolve().parents[1]
STATIC = RAIZ / "data" / "static.npz"
TRAIN = RAIZ / "data" / "train.npz"


# ---------------------------------------------------------------------------
# Utilidades de prueba
# ---------------------------------------------------------------------------
def horas_seguidas(inicio, n):
    """n horas UTC seguidas ('YYYYMMDDHH') desde `inicio`."""
    t0 = np.datetime64(f"{inicio[:4]}-{inicio[4:6]}-{inicio[6:8]}T{inicio[8:10]}", "h")
    return [str(x).replace("-", "").replace("T", "") for x in t0 + np.arange(n) * np.timedelta64(1, "h")]


def Y_constante(n, t_c, viento=0.0, forma=(70, 35)):
    """Y sintética (n, filas, cols, 4) con T y viento (km/h, todo en U) constantes."""
    Y = np.zeros((n, *forma, 4), dtype=np.float32)
    Y[..., 0] = 80.0
    Y[..., 1] = t_c + 273.15
    Y[..., 2] = viento / 3.6
    return Y


@pytest.fixture(scope="module")
def estatico():
    if not STATIC.exists():
        pytest.skip("Falta data/static.npz")
    s = np.load(STATIC)
    return {k: s[k] for k in ("dem", "wrf_lats", "wrf_lons")}


# ---------------------------------------------------------------------------
# Sensación térmica
# ---------------------------------------------------------------------------
def test_sensacion_termica_valor_conocido():
    assert abs(r.sensacion_termica(-2.0, 15.0) - (-6.9)) < 0.05


def test_sensacion_termica_no_aplica_fuera_de_condiciones():
    assert r.sensacion_termica(12.0, 20.0) == 12.0      # T > 10 °C
    assert r.sensacion_termica(-2.0, 3.0) == -2.0       # viento < 4.8 km/h
    assert r.sensacion_termica(10.01, 30.0) == 10.01
    assert r.sensacion_termica(5.0, 0.0) == 5.0
    assert r.sensacion_termica(10.0, 4.8) < 10.0        # bordes incluidos: sí aplica
    st = r.sensacion_termica(np.array([12.0, -2.0, -2.0]), np.array([20.0, 3.0, 15.0]))
    assert st.shape == (3,)
    np.testing.assert_allclose(st[:2], [12.0, -2.0])
    assert st[2] < -6.8


def test_conversiones_de_unidades():
    assert r.kelvin_a_celsius(273.15) == pytest.approx(0.0)
    assert r.viento_kmh(3.0, 4.0) == pytest.approx(18.0)
    t_c, v, st = r.variables_frio(np.array([[50.0, 271.15, 15 / 3.6, 0.0]]))
    assert t_c[0] == pytest.approx(-2.0) and v[0] == pytest.approx(15.0)
    assert st[0] == pytest.approx(r.sensacion_termica(-2.0, 15.0))


# ---------------------------------------------------------------------------
# Noches (18:00 a 07:00 hora de Perú)
# ---------------------------------------------------------------------------
def test_horas_utc_de_una_noche_exactas():
    esperado = ["2024061023"] + [f"20240611{h:02d}" for h in range(13)]
    assert r.horas_utc_noche(dt.date(2024, 6, 10)) == esperado
    assert len(esperado) == r.HORAS_POR_NOCHE == 14
    assert r.horas_utc_noche("2024-06-10") == esperado


def test_noche_cruza_medianoche_y_fin_de_anio():
    h = r.horas_utc_noche(dt.date(2024, 12, 31))
    assert h[0] == "2024123123" and h[1] == "2025010100" and h[-1] == "2025010112"


def test_indices_noche_con_tiempos_sinteticos():
    times = horas_seguidas("2024061018", 46)          # 10/06 18 UTC a 12/06 15 UTC
    idx = r.indices_noche(times, dt.date(2024, 6, 10))
    assert [times[k] for k in idx] == r.horas_utc_noche(dt.date(2024, 6, 10))
    horas_locales = r.hora_peru([times[k] for k in idx]).astype(object)
    assert [x.hour for x in horas_locales] == [18, 19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6, 7]
    # 17:00 y 08:00 hora de Perú quedan fuera
    assert "2024061022" not in [times[k] for k in idx] and "2024061113" not in [times[k] for k in idx]
    # noche que no está en times
    assert r.indices_noche(times, dt.date(2024, 6, 20)).size == 0


def test_indices_noche_desordenados_y_repetidos():
    times = horas_seguidas("2024061023", 14)
    mezclados = times[::-1] + [times[0]]
    idx = r.indices_noche(mezclados, "2024-06-10")
    assert [mezclados[k] for k in idx] == times


def test_listar_noches_con_horas_faltantes():
    times = horas_seguidas("2024061018", 46)
    faltan = {"2024061102", "2024061103"}
    times = [t for t in times if t not in faltan]
    noches = r.listar_noches(times)
    assert list(noches["noche"]) == [dt.date(2024, 6, 10), dt.date(2024, 6, 11)]
    assert list(noches["horas_presentes"]) == [12, 14]
    assert list(noches["completa"]) == [False, True]
    assert "12 de 14" in noches["etiqueta"].iloc[0]


def test_listar_noches_en_train():
    if not TRAIN.exists():
        pytest.skip("Falta data/train.npz")
    times = np.load(TRAIN)["times"]
    noches = r.listar_noches(times)
    assert noches["completa"].sum() > 100
    assert noches["horas_presentes"].max() == 14


# ---------------------------------------------------------------------------
# Semáforo y horas-grado
# ---------------------------------------------------------------------------
def test_semaforo_bordes():
    assert r.clasificar_semaforo(0.0) == r.AMBAR == 1
    assert r.clasificar_semaforo(-5.0) == r.ROJO == 2
    assert r.clasificar_semaforo(0.01) == r.VERDE == 0
    assert r.clasificar_semaforo(-4.99) == r.AMBAR
    assert r.clasificar_semaforo(float("nan")) == r.SIN_DATO
    cod = r.clasificar_semaforo(np.array([0.01, 0.0, -4.99, -5.0, -12.0]))
    assert cod.tolist() == [0, 1, 1, 2, 2]
    assert r.nombre_semaforo(cod).tolist() == ["verde", "ámbar", "ámbar", "rojo", "rojo"]
    assert r.nombre_semaforo(2) == "rojo"
    # umbrales editables
    assert r.clasificar_semaforo(-1.0, umbral_verde=-2.0, umbral_rojo=-8.0) == r.VERDE


def test_horas_grado_ejemplo_pequenio():
    st = np.array([[[-2.0, 3.0]], [[1.0, -1.0]], [[-3.5, np.nan]]])   # (3 horas, 1, 2)
    np.testing.assert_allclose(r.horas_grado_frio(st), [[5.5, 1.0]])
    np.testing.assert_allclose(r.horas_grado_frio(st, umbral=-1.0), [[3.5, 0.0]])


# ---------------------------------------------------------------------------
# Zonas y máscara de puna
# ---------------------------------------------------------------------------
def test_grilla_de_zonas_cubre_todo():
    assert r.forma_grilla_zonas((70, 35)) == (24, 12)
    ids = r.ids_zona_por_celda((70, 35))
    assert ids.shape == (70, 35)
    valores, cuentas = np.unique(ids, return_counts=True)
    assert valores.tolist() == list(range(24 * 12)) and cuentas.sum() == 70 * 35
    assert cuentas.max() == 9
    # última fila de zonas: 1 fila de celdas; última columna: 2 columnas
    assert (ids == 23 * 12 + 0).sum() == 1 * 3 and (ids == 0 * 12 + 11).sum() == 3 * 2
    grilla = np.arange(24 * 12).reshape(24, 12)
    np.testing.assert_array_equal(r.expandir_zonas(grilla), ids)
    media, minimo, n = r.agregar_por_zona(np.ones((70, 35)), np.ones((70, 35), bool))
    assert media.shape == minimo.shape == n.shape == (24, 12) and n.sum() == 70 * 35


def test_agregar_por_zona_usa_solo_celdas_marcadas():
    v = np.arange(36, dtype=float).reshape(6, 6)
    m = np.zeros((6, 6), bool)
    m[0, 0] = m[1, 1] = True                  # zona (0, 0): valores 0 y 7
    media, minimo, n = r.agregar_por_zona(v, m)
    assert media[0, 0] == 3.5 and minimo[0, 0] == 0.0 and n[0, 0] == 2
    assert np.isnan(media[1, 1]) and n[1, 1] == 0


def test_mascara_puna_en_dem_real(estatico):
    dem = estatico["dem"]
    m = r.mascara_puna(dem)
    assert m.shape == (70, 35) and m.sum() > 0
    assert (dem[m] >= 3800).all() and (dem[~m] < 3800).all()
    assert r.mascara_puna(dem, 4200).sum() < m.sum()


# ---------------------------------------------------------------------------
# Pago simulado
# ---------------------------------------------------------------------------
def test_pago_simulado_solo_si_supera_disparador():
    activa, monto = r.pago_simulado(np.array([1.0, 2.0, 2.0001, np.nan]), disparador=2.0, monto_por_zona=1000)
    assert activa.tolist() == [False, False, True, False]
    assert monto.tolist() == [0.0, 0.0, 1000.0, 0.0]
    assert r.pago_simulado(5.0, disparador=5.0) == (False, 0.0)
    assert r.pago_simulado(5.1, disparador=5.0, monto_por_zona=250) == (True, 250.0)


def test_disparador_por_defecto_calibrado():
    assert r.DISPARADOR_POR_DEFECTO > 0
    assert round(r.DISPARADOR_POR_DEFECTO, 1) == r.DISPARADOR_POR_DEFECTO


# ---------------------------------------------------------------------------
# Evaluación de una noche (IA y GFS con el mismo código)
# ---------------------------------------------------------------------------
NOCHE = dt.date(2024, 6, 10)
TIMES = horas_seguidas("2024061020", 20)             # cubre las 14 horas de la noche del 10/06


def test_evaluar_noche_solo_ia(estatico):
    dem = estatico["dem"]
    Y = Y_constante(len(TIMES), -10.0)               # sin viento: ST = T = -10 °C -> rojo
    res = r.evaluar_noche(Y, None, TIMES, NOCHE, dem, estatico["wrf_lats"], estatico["wrf_lons"],
                          disparador=100.0)
    df, mascara = res["zonas"], dem >= 3800
    zonas_con_puna = np.unique(r.ids_zona_por_celda(dem.shape)[mascara])
    assert len(df) == len(zonas_con_puna) and df["zona"].is_unique
    for c in ["zona", "n_celdas_puna", "altura_media", "lat", "lon", "indice_ia", "indice_gfs",
              "st_min_media_ia", "st_min_peor_ia", "semaforo_ia", "semaforo_gfs", "dispara_ia",
              "dispara_gfs", "monto_ia", "monto_gfs", "diferencia_indice"]:
        assert c in df.columns
    assert df["n_celdas_puna"].between(1, 9).all() and df["n_celdas_puna"].sum() == mascara.sum()
    assert (df["altura_media"] >= 3800).all()
    np.testing.assert_allclose(df["indice_ia"], 14 * 10.0, atol=1e-3)   # Y en float32
    np.testing.assert_allclose(df["st_min_media_ia"], -10.0, atol=1e-4)
    assert (df["semaforo_ia"] == r.ROJO).all() and (df["semaforo_nombre_ia"] == "rojo").all()
    assert df["dispara_ia"].all() and (df["monto_ia"] == 1000).all()
    assert df["indice_gfs"].isna().all() and not df["dispara_gfs"].any() and (df["semaforo_gfs"] == -1).all()

    ia, gfs = res["resumen"]["ia"], res["resumen"]["gfs"]
    assert ia["disponible"] and not gfs["disponible"] and res["fuentes_disponibles"] == ["ia"]
    assert ia["horas_presentes"] == 14 and ia["completa"]
    assert ia["zonas_en_rojo"] == ia["zonas_que_disparan"] == ia["zonas_total"] == len(df)
    assert ia["monto_total_simulado"] == 1000 * len(df)
    assert ia["celdas_puna_en_rojo"] == ia["celdas_puna"] == mascara.sum()
    assert gfs["zonas_que_disparan"] == 0 and gfs["monto_total_simulado"] == 0

    m = res["mapas"]["ia"]
    assert m["st_min"].shape == m["semaforo"].shape == m["horas_grado"].shape == (70, 35)
    assert m["indice_zona"].shape == (24, 12)
    assert m["horas_utc"] == r.horas_utc_noche(NOCHE)
    assert np.isnan(res["mapas"]["gfs"]["st_min"]).all()


def test_evaluar_noche_dos_fuentes(estatico):
    dem, lats, lons = estatico["dem"], estatico["wrf_lats"], estatico["wrf_lons"]
    Y_ia = Y_constante(len(TIMES), -10.0)
    Y_gfs = Y_constante(len(TIMES), 5.0, viento=20.0)  # ST ≈ 1.1 °C -> verde, 0 horas-grado
    res = r.evaluar_noche(Y_ia, Y_gfs, TIMES, NOCHE, dem, lats, lons, disparador=100.0, monto_por_zona=500)
    df = res["zonas"]
    assert res["fuentes_disponibles"] == ["ia", "gfs"]
    np.testing.assert_allclose(df["st_min_media_gfs"], r.sensacion_termica(5.0, 20.0), atol=1e-4)
    assert (df["semaforo_gfs"] == r.VERDE).all() and (df["indice_gfs"] == 0).all()
    assert not df["dispara_gfs"].any() and df["dispara_ia"].all()
    np.testing.assert_allclose(df["diferencia_indice"], 140.0, atol=1e-3)
    ia, gfs = res["resumen"]["ia"], res["resumen"]["gfs"]
    assert ia["monto_total_simulado"] == 500 * len(df) and gfs["monto_total_simulado"] == 0
    assert gfs["zonas_en_verde"] == len(df) and gfs["celdas_puna_en_rojo"] == 0

    # GFS con su propio eje de tiempo (más horas, empieza antes)
    times_gfs = horas_seguidas("2024061012", 30)
    Y_gfs2 = Y_constante(len(times_gfs), -3.0)         # ámbar
    res2 = r.evaluar_noche(Y_ia, Y_gfs2, TIMES, NOCHE, dem, lats, lons, times_gfs=times_gfs)
    assert (res2["zonas"]["semaforo_gfs"] == r.AMBAR).all()
    np.testing.assert_allclose(res2["zonas"]["indice_gfs"], 14 * 3.0, atol=1e-3)

    # disparador editable: con 150 ya no dispara la IA (índice 140)
    res3 = r.evaluar_noche(Y_ia, None, TIMES, NOCHE, dem, lats, lons, disparador=150.0)
    assert res3["resumen"]["ia"]["zonas_que_disparan"] == 0


def test_evaluar_noche_errores(estatico):
    dem, lats, lons = estatico["dem"], estatico["wrf_lats"], estatico["wrf_lons"]
    with pytest.raises(ValueError):
        r.evaluar_noche(None, None, TIMES, NOCHE, dem, lats, lons)
    with pytest.raises(ValueError):
        r.evaluar_noche(Y_constante(5, 0.0), None, TIMES, NOCHE, dem, lats, lons)   # n != len(times)
    with pytest.raises(ValueError):
        r.evaluar_noche(Y_constante(len(TIMES), 0.0), None, TIMES, dt.date(2024, 1, 1), dem, lats, lons)


def test_evaluar_noche_rapido(estatico):
    times = horas_seguidas("2024061000", 48)
    rng = np.random.default_rng(0)
    Y = Y_constante(48, 0.0) + rng.normal(0, 3, (48, 70, 35, 4)).astype(np.float32)
    args = (times, NOCHE, estatico["dem"], estatico["wrf_lats"], estatico["wrf_lons"])
    r.evaluar_noche(Y, Y, *args)                      # calentamiento
    t0 = time.perf_counter()
    r.evaluar_noche(Y, Y, *args)
    assert time.perf_counter() - t0 < 1.0             # objetivo real: < 0.2 s


# ---------------------------------------------------------------------------
# Mi estancia: punto, serie y mensajes
# ---------------------------------------------------------------------------
def test_celda_mas_cercana_y_serie_punto(estatico):
    lats, lons = estatico["wrf_lats"], estatico["wrf_lons"]
    assert r.celda_mas_cercana(lats[10] + 0.001, lons[20] - 0.001, lats, lons) == (10, 20)
    assert r.en_dominio(lats[10], lons[20], lats, lons)
    assert not r.en_dominio(lats.max() + 1.0, lons[20], lats, lons)

    Y_ia = Y_constante(len(TIMES), -2.0, viento=15.0)
    serie = r.serie_punto(10, 20, TIMES, Y_ia, None, noche=NOCHE)
    assert len(serie) == 14
    assert [h.hour for h in serie["hora_peru"]] == [18, 19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6, 7]
    assert serie["hora_peru"].dt.tz is None
    assert list(serie["hora_utc"]) == r.horas_utc_noche(NOCHE)
    for c in ["T_c_ia", "viento_kmh_ia", "ST_ia", "T_c_gfs", "viento_kmh_gfs", "ST_gfs"]:
        assert c in serie.columns
    np.testing.assert_allclose(serie["T_c_ia"], -2.0, atol=1e-4)
    np.testing.assert_allclose(serie["viento_kmh_ia"], 15.0, atol=1e-4)
    np.testing.assert_allclose(serie["ST_ia"], r.sensacion_termica(-2.0, 15.0), atol=1e-3)
    assert serie["ST_gfs"].isna().all()

    completa = r.serie_punto(10, 20, TIMES, Y_ia, Y_constante(len(TIMES), 5.0))
    assert len(completa) == len(TIMES)
    assert completa["noche"].isna().sum() == len(TIMES) - 14       # horas de día: sin noche
    np.testing.assert_allclose(completa["T_c_gfs"], 5.0, atol=1e-4)


def test_mensajes_whatsapp():
    rojo = r.mensaje_whatsapp(-8.4, 20.0, r.ROJO)
    assert "−8 °C" in rojo and "-8" not in rojo
    assert "6 pm" in rojo and "cama seca" in rojo and "agua que no se congele" in rojo
    assert "todas las crías" in rojo and "con viento" in rojo

    ambar = r.mensaje_whatsapp(-3.2, 12.0)             # semáforo calculado: ámbar
    assert ambar == ("Ayni Puna: Esta noche hasta −3 °C con viento en tu zona. "
                     "Encierra y abriga a las crías antes de las 6 pm.")

    verde = r.mensaje_whatsapp(4.0, 2.0, lugar="Huaripampa", remitente=None)
    assert "−" not in verde and "Huaripampa" in verde and "atento" in verde
    assert len({rojo, ambar, verde}) == 3
    assert "viento fuerte" in r.mensaje_whatsapp(-6.0, 40.0)
    assert "pronóstico" in r.mensaje_whatsapp(float("nan"), 10.0)
    for c in (r.VERDE, r.AMBAR, r.ROJO, r.SIN_DATO):
        linea = r.recomendacion(c)
        assert isinstance(linea, str) and linea and "\n" not in linea
    assert r.texto_temperatura(-0.4) == "0 °C" and r.texto_temperatura(-5.0) == "−5 °C"


def test_mensaje_celda_desde_resultado(estatico):
    dem, lats, lons = estatico["dem"], estatico["wrf_lats"], estatico["wrf_lons"]
    res = r.evaluar_noche(Y_constante(len(TIMES), -2.0, viento=15.0), None, TIMES, NOCHE, dem, lats, lons)
    i, j = np.argwhere(res["mascara_puna"])[0]
    msg = r.mensaje_celda(res, i, j)
    assert "−7 °C con viento" in msg and "crías" in msg


# ---------------------------------------------------------------------------
# Calibración (con datos sintéticos, rápida)
# ---------------------------------------------------------------------------
def test_calibracion_sintetica():
    times = horas_seguidas("2024053118", 60)          # noches 31/05 y 01/06 completas
    Y = Y_constante(len(times), -2.0, forma=(6, 6))   # sin viento: 14 h x 2 °C = 28 horas-grado
    dem = np.full((6, 6), 4000.0)
    dem[0, :] = 3000.0
    res = r.calibrar_disparador(Y, times, dem)
    assert res["n_noches"] == 2 and res["n_zonas"] == 4 and res["n_zona_noches"] == 8
    assert res["n_noches_mes"] == 1 and res["n_zona_noches_mes"] == 4
    assert sorted(res["percentiles_todas"]) == [50, 75, 90, 95]
    np.testing.assert_allclose(list(res["percentiles_todas"].values()), 28.0, atol=1e-3)
    np.testing.assert_allclose(list(res["percentiles_mes"].values()), 28.0, atol=1e-3)
    assert res["disparador_sugerido"] == 28.0
    assert isinstance(res["tabla"], pd.DataFrame)
