"""
Pruebas de humo de la app (Streamlit AppTest, sin navegador y sin internet).

El modelo se inyecta como sys.modules["modelo"]:
  * Si existe la variable AYNI_PUNA_MODELO_PRUEBA (ruta a un .py con la misma API que
    app/modelo.py: cargar_motor, predecir, gfs_crudo), se usa ese módulo. Así se prueba la
    app rápido sin poner un modelo falso dentro del repositorio.
  * Si no, se usa el modelo real (app/modelo.py). Si no carga, las pruebas de la app se saltan.

El GFS sale de una caché temporal con datos sintéticos y la red queda bloqueada.

Uso (desde la raíz):
    .venv/bin/python -m pytest -q tests/test_app.py
    AYNI_PUNA_MODELO_PRUEBA=/ruta/a/shim/modelo.py .venv/bin/python -m pytest -q tests/test_app.py
"""
import importlib
import importlib.util
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[1]
RUTA_APP = RAIZ / "app" / "app.py"
PESTANAS = ["Esta noche", "Mi estancia", "La alerta que paga", "Evidencia", "Cómo funciona y límites"]

st = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

import gfs_forecast  # noqa: E402  (app/ está en sys.path por conftest.py)
import gfs_vivo  # noqa: E402
import servicio  # noqa: E402


# ---------------------------------------------------------------------------
# Datos de prueba
# ---------------------------------------------------------------------------
def gfs_sintetico(horas_pasadas=30, horas_futuras=72):
    """GFS sintético (H, 17, 13, 4) con ciclo diario: más frío al este (cordillera) y de madrugada."""
    ahora = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    horas = [ahora + timedelta(hours=h) for h in range(-horas_pasadas, horas_futuras + 1)]
    times = np.array([h.strftime("%Y%m%d%H") for h in horas])
    hora_peru = np.array([(h - timedelta(hours=5)).hour for h in horas], dtype=float)
    ciclo = np.cos(2 * np.pi * (hora_peru - 15) / 24)[:, None, None]       # máximo 15 h, mínimo 3 h
    fila = np.arange(17, dtype=float)[None, :, None]
    col = np.arange(13, dtype=float)[None, None, :]
    T = 291.0 - 1.5 * col - 0.1 * fila + 6.0 * ciclo                       # K
    RH = np.clip(65 + 20 * np.sin(col / 3 + fila / 5) - 10 * ciclo, 5, 100) + 0 * T
    U = 3.0 + 2.0 * np.sin(fila / 4 + ciclo) + 0 * T
    V = -1.5 + 1.0 * np.cos(col / 4) + 0 * T
    X = np.stack([RH, T, U, V], axis=-1).astype(np.float32)
    return X, times


def _sin_internet(*args, **kwargs):
    raise ConnectionError("Prueba: sin internet")


def _cargar_desde_ruta(ruta):
    spec = importlib.util.spec_from_file_location("modelo", ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def modelo_prueba():
    ruta = os.environ.get("AYNI_PUNA_MODELO_PRUEBA")
    if ruta:
        mod = _cargar_desde_ruta(ruta)
    else:
        try:
            mod = importlib.import_module("modelo")
        except Exception as error:
            pytest.skip(f"app/modelo.py no carga ({type(error).__name__}: {error}). "
                        "Define AYNI_PUNA_MODELO_PRUEBA con un módulo de la misma API.")
    for nombre in ("cargar_motor", "predecir", "gfs_crudo"):
        if not hasattr(mod, nombre):
            pytest.skip(f"El módulo de modelo no tiene {nombre}().")
    return mod


@pytest.fixture
def entorno(modelo_prueba, tmp_path, monkeypatch):
    """Modelo inyectado, caché temporal con un GFS sintético y red bloqueada."""
    monkeypatch.setitem(sys.modules, "modelo", modelo_prueba)
    carpeta = tmp_path / "gfs"
    X, times = gfs_sintetico()
    gfs_vivo.guardar_cache(X, times, datetime.now(timezone.utc), 30, 72, carpeta=carpeta)
    monkeypatch.setattr(gfs_vivo, "CARPETA_CACHE", carpeta)
    monkeypatch.setattr(gfs_forecast, "get_gfs_forecast", _sin_internet)
    st.cache_data.clear()
    return {"carpeta": carpeta, "times": times}


def _correr(at, timeout=None):
    at.run(timeout=timeout or float(os.environ.get("AYNI_PUNA_TIMEOUT_S", "300")))
    assert not at.exception, [e.value for e in at.exception]
    return at


def _textos(at):
    partes = []
    for tipo in ("markdown", "caption", "info", "warning", "error", "success"):
        partes += [str(e.value) for e in getattr(at, tipo)]
    return "\n".join(partes)


def _nueva_app():
    return AppTest.from_file(str(RUTA_APP), default_timeout=300)


# ---------------------------------------------------------------------------
# Pruebas de la app
# ---------------------------------------------------------------------------
def test_arranca_con_la_cache_y_tiene_5_pestanas(entorno):
    at = _correr(_nueva_app())
    assert [t.label for t in at.tabs] == PESTANAS
    texto = _textos(at)
    assert "Ayni Puna" in texto
    assert "Alerta de frío para la puna de la Cordillera Blanca" in texto
    assert "Pronóstico GFS descargado a las" in texto and "(hora de Perú)" in texto
    assert "en rojo" in texto
    assert "SIMULACIÓN: no es un seguro real ni un pago real" in texto
    assert "pron" in at.session_state
    assert at.session_state["pron"]["meta"]["origen"] == "cache-demo"


def test_cambiar_fuente_y_noche(entorno):
    at = _correr(_nueva_app())
    assert "Con el GFS crudo:" in _textos(at)

    t0 = time.perf_counter()
    at.session_state["fuente_sel"] = "gfs"
    _correr(at)
    dt_fuente = time.perf_counter() - t0
    texto = _textos(at)
    assert "Con nuestra IA:" in texto
    assert "GFS crudo" in texto

    opciones = servicio.opciones_noches(entorno["times"])
    assert len(opciones) >= 2
    t0 = time.perf_counter()
    at.session_state["noche_sel"] = opciones[1]["fecha"].isoformat()
    _correr(at)
    dt_noche = time.perf_counter() - t0
    assert opciones[1]["etiqueta"] in _textos(at)
    # Cambiar de fuente o de noche no vuelve a correr la IA (todo sale de la caché)
    assert dt_fuente < 5 and dt_noche < 5, (dt_fuente, dt_noche)


def test_boton_en_demo_sin_internet(entorno):
    at = _correr(_nueva_app())
    at.toggle(key="demo").set_value(True)
    at.button(key="btn_actualizar").click()
    _correr(at)
    texto = _textos(at)
    assert "Modo demo sin internet" in texto
    assert at.session_state["pron"]["meta"]["origen"] == "cache-demo"


def test_boton_sin_internet_usa_respaldo(entorno, tmp_path, monkeypatch):
    # Caché de hace 3 horas: el botón intenta descargar, falla (sin red) y usa el respaldo con aviso
    vieja = tmp_path / "vieja"
    X, times = gfs_sintetico()
    gfs_vivo.guardar_cache(X, times, datetime.now(timezone.utc) - timedelta(hours=3), 30, 72, carpeta=vieja)
    monkeypatch.setattr(gfs_vivo, "CARPETA_CACHE", vieja)
    at = _correr(_nueva_app())
    at.button(key="btn_actualizar").click()
    _correr(at)
    assert at.session_state["pron"]["meta"]["origen"] == "cache-respaldo"
    assert any("Open-Meteo no respondió" in str(w.value) for w in at.warning)


def test_sin_cache_invita_a_actualizar(entorno, tmp_path, monkeypatch):
    vacia = tmp_path / "vacia"
    vacia.mkdir()
    monkeypatch.setattr(gfs_vivo, "CARPETA_CACHE", vacia)
    at = _correr(_nueva_app())
    assert [t.label for t in at.tabs] == PESTANAS
    assert "Todavía no hay ningún pronóstico guardado" in _textos(at)


def test_umbrales_editables(entorno):
    at = _correr(_nueva_app())
    at.number_input(key="u_rojo").set_value(-1.0)
    _correr(at)
    at.button(key="btn_actualizar")   # sigue ahí
    at.number_input(key="u_rojo").set_value(5.0)   # mayor que el verde: se avisa y no se rompe
    _correr(at)
    assert "El umbral rojo debe ser menor que el verde" in _textos(at)


# ---------------------------------------------------------------------------
# Pruebas del servicio (sin Streamlit)
# ---------------------------------------------------------------------------
def test_servicio_correr_pronostico(entorno):
    res = servicio.correr_pronostico(modo="cache", carpeta=entorno["carpeta"])
    H = len(res["times"])
    assert res["Y_ia"].shape == (H, 70, 35, 4)
    assert res["Y_gfs"].shape == (H, 70, 35, 4)
    assert set(res["tiempos"]) == {"descarga", "ia", "riesgo"}
    assert res["meta"]["texto_fuente"].startswith("Pronóstico GFS descargado a las")
    noches = res["riesgo"]["noches"]
    assert noches and noches[0]["etiqueta"].startswith("Esta noche · ")
    ev = res["riesgo"]["evaluaciones"][noches[0]["fecha"]]
    assert {"ia", "gfs"} <= set(ev["resumen"])


def test_lecturas_de_archivos(tmp_path):
    assert servicio.leer_evidencia(tmp_path / "no_existe.json") is None
    ruta = tmp_path / "evidencia.json"
    ruta.write_text(json.dumps({"generado": "hoy", "periodo": "jun 2024", "n_noches": 10, "criterio": "Tmin < 0",
                                "franjas": [{"franja": "≥ 4,500 m", "n_celdas": 5, "n_casos": 50,
                                             "acierto_gfs": 0.6, "acierto_ia": 0.9}]}), encoding="utf-8")
    datos = servicio.leer_evidencia(ruta)
    largo, ancha = servicio.tabla_evidencia(datos)
    assert len(largo) == 2 and ancha["Mejora (puntos)"].iloc[0] == pytest.approx(30.0)
    huellas = tmp_path / "PESOS_SHA256.txt"
    huellas.write_text("a" * 64 + "  models/u1.pt\n" + "b" * 64 + " *models/u2.pt\nbasura\n", encoding="utf-8")
    assert servicio.leer_huellas(huellas) == [{"archivo": "models/u1.pt", "sha256": "a" * 64},
                                              {"archivo": "models/u2.pt", "sha256": "b" * 64}]
    assert servicio.leer_huellas(tmp_path / "no.txt") is None


def test_etiquetas_de_noches():
    from datetime import date
    ahora = datetime(2026, 12, 8, 15, 0)
    times = [(datetime(2026, 12, 8, 13) + timedelta(hours=h)).strftime("%Y%m%d%H") for h in range(0, 75)]
    opciones = servicio.opciones_noches(times, ahora=ahora)
    assert [o["etiqueta"] for o in opciones] == ["Esta noche · mar 8 dic", "Mañana · mié 9 dic",
                                                "Pasado mañana · jue 10 dic"]
    assert opciones[0]["fecha"] == date(2026, 12, 8)
    # De madrugada, "esta noche" sigue siendo la que empezó ayer
    assert servicio.hoy_para_noches(datetime(2026, 12, 9, 3, 0)) == date(2026, 12, 8)
