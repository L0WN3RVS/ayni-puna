"""
Pruebas de app/gfs_vivo.py SIN internet: la descarga se reemplaza por una falsa y la red
queda bloqueada a nivel de socket (cualquier intento de conexión se registra y falla).

Cubre: nombre y poda de la caché, respaldo cuando falla la descarga, modo demo sin
internet, reuso de la caché reciente, demora máxima, guardia °C -> K y horas de Perú.
"""
import os
import re
import socket
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
import requests

import gfs_forecast
import gfs_vivo

UTC = timezone.utc
CARPETA_ORIGINAL = gfs_vivo.CARPETA_CACHE      # antes de que las pruebas la cambien
NOMBRE_VALIDO = re.compile(r"^gfs_\d{8}_\d{4}utc\.npz$")

# Descarga vieja y fija: 03:07 UTC del 01/12 = 22:07 (hora de Perú) del 30/11
DESCARGA_VIEJA = datetime(2026, 12, 1, 3, 7, 0, tzinfo=UTC)
AVISO_RESPALDO_VIEJO = ("Open-Meteo no respondió: usando el pronóstico descargado a las "
                        "22:07 (hora de Perú) del 30/11")
AVISO_DEMO_VIEJO = ("Modo demo sin internet: usando el pronóstico descargado a las "
                    "22:07 (hora de Perú) del 30/11")


# --------------------------------------------------------------------------
# Datos falsos y ayudas
# --------------------------------------------------------------------------
def gfs_sintetico(inicio_utc, horas, en_celsius=False, semilla=0):
    """Pronóstico falso pero físicamente razonable: X (horas, 17, 13, 4) y times 'AAAAMMDDHH'."""
    rng = np.random.default_rng(semilla)
    h = np.arange(horas)[:, None, None]
    filas = np.arange(17)[None, :, None]
    cols = np.arange(13)[None, None, :]
    ciclo = np.sin(2 * np.pi * h / 24)
    X = np.empty((horas, 17, 13, 4), dtype=np.float32)
    X[..., 0] = np.clip(65 - 15 * ciclo + 2 * cols + rng.normal(0, 3, (horas, 17, 13)), 5, 100)
    X[..., 1] = 288 - 1.2 * cols + 0.2 * filas + 5 * ciclo + rng.normal(0, 0.3, (horas, 17, 13))
    X[..., 2] = -2 + 0.1 * cols + rng.normal(0, 1, (horas, 17, 13))
    X[..., 3] = 1 + 0.1 * filas + rng.normal(0, 1, (horas, 17, 13))
    if en_celsius:
        X[..., 1] -= 273.15
    times = np.array([(inicio_utc + timedelta(hours=i)).strftime("%Y%m%d%H") for i in range(horas)])
    return X, times


def serie_actual(horas_pasadas=30, horas_futuras=72, en_celsius=False):
    """Serie como la de Open-Meteo: de ahora-horas_pasadas a ahora+horas_futuras-1 (horas UTC)."""
    hora = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    return gfs_sintetico(hora - timedelta(hours=horas_pasadas), horas_pasadas + horas_futuras,
                         en_celsius=en_celsius)


class DescargaFalsa:
    """Reemplaza a gfs_forecast.get_gfs_forecast: registra las llamadas y devuelve o lanza."""

    def __init__(self, resultado=None, error=None, esperar=None):
        self.resultado, self.error, self.esperar = resultado, error, esperar
        self.llamadas = []

    def __call__(self, *args, **kwargs):
        self.llamadas.append(kwargs)
        if self.esperar is not None:
            self.esperar.wait(10)
        if self.error is not None:
            raise self.error
        return self.resultado() if callable(self.resultado) else self.resultado


def guardar_falso(carpeta, descargado_utc, horas_pasadas=30, horas_futuras=72, horas=12, semilla=0):
    X, times = gfs_sintetico(descargado_utc.replace(minute=0, second=0, tzinfo=None), horas,
                             semilla=semilla)
    ruta = gfs_vivo.guardar_cache(X, times, descargado_utc, horas_pasadas, horas_futuras, carpeta)
    return ruta, X, times


@pytest.fixture(autouse=True)
def red_bloqueada(monkeypatch):
    """Ninguna prueba usa internet: todo intento de conexión se registra y falla."""
    intentos = []

    def bloquear(*args, **kwargs):
        intentos.append(args)
        raise OSError("Prueba sin internet: red bloqueada")

    monkeypatch.setattr(socket.socket, "connect", bloquear)
    monkeypatch.setattr(socket, "create_connection", bloquear)
    monkeypatch.setattr(socket, "getaddrinfo", bloquear)
    yield intentos
    hilo = gfs_vivo._hilo_descarga                # no dejar descargas falsas vivas entre pruebas
    if hilo is not None:
        hilo.join(10)


@pytest.fixture
def carpeta(tmp_path, monkeypatch):
    """Caché temporal: se cambia CARPETA_CACHE para no tocar la caché real del proyecto."""
    c = tmp_path / "cache" / "gfs"
    monkeypatch.setattr(gfs_vivo, "CARPETA_CACHE", c)
    return c


def usar_descarga(monkeypatch, falsa):
    monkeypatch.setattr(gfs_forecast, "get_gfs_forecast", falsa)
    return falsa


# --------------------------------------------------------------------------
# Carpeta, nombre y poda de la caché
# --------------------------------------------------------------------------
def test_carpeta_por_defecto_es_cache_gfs_en_la_raiz_del_proyecto():
    raiz = Path(gfs_vivo.__file__).resolve().parents[1]
    assert Path(CARPETA_ORIGINAL) == raiz / "cache" / "gfs"
    assert Path(CARPETA_ORIGINAL).is_absolute()     # no depende de la carpeta actual


def test_nombre_de_cache_usa_hora_utc():
    peru = timezone(timedelta(hours=-5))
    assert gfs_vivo.nombre_cache(datetime(2026, 12, 8, 19, 26, 59, tzinfo=UTC)) == "gfs_20261208_1926utc.npz"
    # una hora de Perú se pasa a UTC antes de nombrar
    assert gfs_vivo.nombre_cache(datetime(2026, 12, 8, 21, 5, tzinfo=peru)) == "gfs_20261209_0205utc.npz"


def test_guardar_cache_nombre_y_contenido(carpeta):
    descargado = datetime(2026, 12, 8, 19, 26, 45, tzinfo=UTC)
    ruta, X, times = guardar_falso(carpeta, descargado, horas_pasadas=30, horas_futuras=72)
    assert ruta == carpeta / "gfs_20261208_1926utc.npz"
    with np.load(ruta, allow_pickle=False) as d:
        assert set(d.files) >= {"X", "times", "descargado_utc", "horas_pasadas", "horas_futuras"}
        assert d["X"].dtype == np.float32 and d["X"].shape == X.shape
        assert d["times"].dtype.kind == "U" and list(d["times"]) == list(times)
        assert d["descargado_utc"].item() == "2026-12-08T19:26:45+00:00"
        assert int(d["horas_pasadas"]) == 30 and int(d["horas_futuras"]) == 72
    assert not list(carpeta.glob(".*.tmp"))          # sin temporales a medias


def test_poda_deja_solo_los_30_mas_nuevos(carpeta):
    base = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    orden = np.random.default_rng(1).permutation(35)    # se guardan en desorden
    for i in orden:
        guardar_falso(carpeta, base + timedelta(hours=int(i)), horas=2)
    (carpeta / "notas.txt").write_text("no tocar")
    (carpeta / "gfs_otro_nombre.npz").write_bytes(b"no tocar")

    quedan = gfs_vivo.listar_cache(carpeta)
    assert len(quedan) == 30
    esperados = [gfs_vivo.nombre_cache(base + timedelta(hours=i)) for i in range(34, 4, -1)]
    assert [r.name for r in quedan] == esperados        # del más nuevo al más antiguo
    assert gfs_vivo.ultimo_cache(carpeta).name == "gfs_20261202_1000utc.npz"
    assert (carpeta / "notas.txt").exists() and (carpeta / "gfs_otro_nombre.npz").exists()

    borrados = gfs_vivo.podar_cache(carpeta, max_archivos=3)
    assert len(borrados) == 27 and len(gfs_vivo.listar_cache(carpeta)) == 3


def test_ultimo_cache_usa_la_hora_del_nombre_no_la_del_archivo(carpeta):
    vieja, _, _ = guardar_falso(carpeta, datetime(2026, 12, 7, 10, 0, tzinfo=UTC))
    nueva, _, _ = guardar_falso(carpeta, datetime(2026, 12, 8, 10, 0, tzinfo=UTC))
    hace_un_dia = datetime.now().timestamp() - 86400
    os.utime(nueva, (hace_un_dia, hace_un_dia))         # la más nueva por nombre, la más vieja en disco
    assert gfs_vivo.ultimo_cache(carpeta) == nueva
    assert gfs_vivo.ultimo_cache() == nueva             # sin parámetro: usa CARPETA_CACHE


def test_ultimo_cache_none_si_no_hay_archivos(tmp_path):
    assert gfs_vivo.ultimo_cache(tmp_path / "no_existe") is None
    assert gfs_vivo.ultimo_cache(tmp_path) is None


# --------------------------------------------------------------------------
# Descarga exitosa
# --------------------------------------------------------------------------
def test_descarga_exitosa_guarda_en_cache(carpeta, monkeypatch):
    falsa = usar_descarga(monkeypatch, DescargaFalsa(resultado=serie_actual))
    res = gfs_vivo.obtener_gfs(modo="forzar")

    assert falsa.llamadas == [{"forecast_hours": 72, "past_hours": 30}]   # sin cache_path
    assert res["origen"] == "open-meteo" and res["aviso"] is None and res["error"] is None
    assert res["X"].shape == (102, 17, 13, 4) and res["X"].dtype == np.float32
    assert len(res["times"]) == 102 and res["huecos"] == []

    d = res["descargado_utc"]
    assert d.tzinfo is not None and d.utcoffset() == timedelta(0)
    assert res["descargado_peru_txt"] == (d - timedelta(hours=5)).strftime("%H:%M del %d/%m")
    assert re.fullmatch(r"\d{2}:\d{2} del \d{2}/\d{2}", res["descargado_peru_txt"])

    archivo = Path(res["archivo"])
    assert archivo.parent == carpeta and archivo.exists()
    assert NOMBRE_VALIDO.match(archivo.name) and archivo.name == gfs_vivo.nombre_cache(d)
    with np.load(archivo) as z:
        assert np.array_equal(z["X"], res["X"])
        assert datetime.fromisoformat(z["descargado_utc"].item()) == d


def test_descargar_gfs_devuelve_X_y_times_y_guarda(carpeta, monkeypatch):
    falsa = usar_descarga(monkeypatch, DescargaFalsa(resultado=lambda: serie_actual(6, 24)))
    X, times = gfs_vivo.descargar_gfs(horas_futuras=24, horas_pasadas=6)
    assert falsa.llamadas == [{"forecast_hours": 24, "past_hours": 6}]
    assert X.shape == (30, 17, 13, 4) and times.dtype.kind == "U"
    ruta = gfs_vivo.ultimo_cache(carpeta)
    with np.load(ruta) as z:
        assert int(z["horas_pasadas"]) == 6 and int(z["horas_futuras"]) == 24


# --------------------------------------------------------------------------
# Respaldo cuando falla la descarga
# --------------------------------------------------------------------------
@pytest.mark.parametrize("error", [
    requests.ConnectionError("sin internet"),
    requests.HTTPError("500 Server Error"),
    requests.Timeout("Open-Meteo tardó demasiado"),
    RuntimeError("Open-Meteo no respondió después de varios intentos (¿límite de la API?)."),
    KeyError("hourly"),                      # JSON sin el campo esperado
    ValueError("respuesta malformada"),
])
@pytest.mark.parametrize("modo", ["auto", "forzar"])
def test_falla_de_descarga_usa_la_cache_de_respaldo(carpeta, monkeypatch, error, modo):
    ruta, X, times = guardar_falso(carpeta, DESCARGA_VIEJA)
    falsa = usar_descarga(monkeypatch, DescargaFalsa(error=error))

    res = gfs_vivo.obtener_gfs(modo=modo)

    assert len(falsa.llamadas) == 1
    assert res["origen"] == "cache-respaldo"
    assert res["aviso"] == AVISO_RESPALDO_VIEJO
    assert res["descargado_peru_txt"] == "22:07 del 30/11"
    assert res["descargado_utc"] == DESCARGA_VIEJA
    assert res["archivo"] == str(ruta)
    assert np.array_equal(res["X"], X) and list(res["times"]) == list(times)
    assert type(error).__name__ in res["error"]


@pytest.mark.parametrize("caso", ["nan", "grilla_traspuesta", "vacio", "horas_repetidas",
                                  "no_incluye_ahora", "rh_en_fraccion", "todo_ceros"])
def test_datos_malos_no_se_aceptan_y_se_usa_el_respaldo(carpeta, monkeypatch, caso):
    guardar_falso(carpeta, DESCARGA_VIEJA)
    X, times = serie_actual()
    if caso == "nan":
        X[5, 3, 4, 1] = np.nan
    elif caso == "grilla_traspuesta":
        X = np.ascontiguousarray(X.transpose(0, 2, 1, 3))          # (H, 13, 17, 4)
    elif caso == "vacio":
        X, times = X[:0], times[:0]
    elif caso == "horas_repetidas":
        times = times.copy()
        times[10] = times[9]
    elif caso == "no_incluye_ahora":
        X, times = gfs_sintetico(datetime(2024, 3, 1), 102)
    elif caso == "rh_en_fraccion":
        X[..., 0] /= 100.0
    elif caso == "todo_ceros":
        X = np.zeros_like(X)
    usar_descarga(monkeypatch, DescargaFalsa(resultado=(X, times)))

    res = gfs_vivo.obtener_gfs(modo="forzar")

    assert res["origen"] == "cache-respaldo"
    assert res["aviso"] == AVISO_RESPALDO_VIEJO
    assert "ErrorDatosGFS" in res["error"]
    assert len(gfs_vivo.listar_cache(carpeta)) == 1          # los datos malos no se guardan


def test_sin_cache_y_sin_descarga_lanza_runtimeerror(carpeta, monkeypatch):
    usar_descarga(monkeypatch, DescargaFalsa(error=requests.ConnectionError("sin internet")))
    with pytest.raises(RuntimeError, match="No se pudo descargar el pronóstico GFS") as info:
        gfs_vivo.obtener_gfs()
    assert "respaldo" in str(info.value)
    assert isinstance(info.value.__cause__, requests.ConnectionError)


def test_cache_danada_se_salta_y_se_usa_la_anterior(carpeta, monkeypatch):
    buena, X, _ = guardar_falso(carpeta, DESCARGA_VIEJA)
    danada = carpeta / gfs_vivo.nombre_cache(DESCARGA_VIEJA + timedelta(hours=5))
    danada.write_bytes(b"esto no es un npz")
    assert gfs_vivo.ultimo_cache(carpeta) == danada

    usar_descarga(monkeypatch, DescargaFalsa(error=requests.ConnectionError("sin internet")))
    res = gfs_vivo.obtener_gfs()
    assert res["origen"] == "cache-respaldo" and res["archivo"] == str(buena)
    assert np.array_equal(res["X"], X)


def test_demora_maxima_activa_el_respaldo_y_la_descarga_tardia_queda_en_cache(carpeta, monkeypatch):
    guardar_falso(carpeta, DESCARGA_VIEJA)
    soltar = threading.Event()
    usar_descarga(monkeypatch, DescargaFalsa(resultado=serie_actual, esperar=soltar))

    res = gfs_vivo.obtener_gfs(modo="forzar", tiempo_max_s=0.2)
    assert res["origen"] == "cache-respaldo" and "TimeoutError" in res["error"]
    assert res["aviso"] == AVISO_RESPALDO_VIEJO

    # Mientras la descarga lenta sigue viva, no se lanza otra: respaldo inmediato
    res2 = gfs_vivo.obtener_gfs(modo="forzar", tiempo_max_s=0.2)
    assert res2["origen"] == "cache-respaldo" and "sigue en curso" in res2["error"]

    soltar.set()                                     # la descarga lenta termina...
    gfs_vivo._hilo_descarga.join(10)
    assert len(gfs_vivo.listar_cache(carpeta)) == 2  # ...y su resultado queda en la caché
    res3 = gfs_vivo.obtener_gfs(modo="auto")
    assert res3["origen"] == "cache-reciente" and res3["aviso"] is None


# --------------------------------------------------------------------------
# Modo demo sin internet y modo auto
# --------------------------------------------------------------------------
def test_modo_cache_nunca_toca_la_red(carpeta, monkeypatch, red_bloqueada):
    ruta, X, _ = guardar_falso(carpeta, DESCARGA_VIEJA)
    falsa = usar_descarga(monkeypatch, DescargaFalsa(resultado=serie_actual))

    res = gfs_vivo.obtener_gfs(modo="cache")

    assert falsa.llamadas == [] and red_bloqueada == []
    assert res["origen"] == "cache-demo"
    assert res["aviso"] == AVISO_DEMO_VIEJO
    assert res["archivo"] == str(ruta) and np.array_equal(res["X"], X)


def test_modo_cache_usa_la_mas_nueva_aunque_sea_reciente(carpeta, monkeypatch, red_bloqueada):
    guardar_falso(carpeta, DESCARGA_VIEJA)
    reciente = datetime.now(UTC).replace(microsecond=0) - timedelta(minutes=5)
    ruta, _, _ = guardar_falso(carpeta, reciente, semilla=3)
    falsa = usar_descarga(monkeypatch, DescargaFalsa(resultado=serie_actual))

    res = gfs_vivo.obtener_gfs(modo="cache")
    assert res["archivo"] == str(ruta) and res["aviso"].startswith("Modo demo sin internet:")
    assert falsa.llamadas == [] and red_bloqueada == []


def test_modo_cache_sin_archivos_lanza_runtimeerror(carpeta, monkeypatch, red_bloqueada):
    falsa = usar_descarga(monkeypatch, DescargaFalsa(resultado=serie_actual))
    with pytest.raises(RuntimeError, match="Modo demo sin internet"):
        gfs_vivo.obtener_gfs(modo="cache")
    assert falsa.llamadas == [] and red_bloqueada == []


def test_auto_reusa_la_cache_reciente_sin_descargar(carpeta, monkeypatch):
    hace_10_min = datetime.now(UTC).replace(microsecond=0) - timedelta(minutes=10)
    ruta, _, _ = guardar_falso(carpeta, hace_10_min)
    falsa = usar_descarga(monkeypatch, DescargaFalsa(resultado=serie_actual))

    res = gfs_vivo.obtener_gfs(modo="auto", max_edad_h=1.0)

    assert falsa.llamadas == []
    assert res["origen"] == "cache-reciente" and res["aviso"] is None
    assert res["archivo"] == str(ruta) and 0.1 <= res["edad_h"] < 1.0


def test_auto_descarga_si_la_cache_es_vieja(carpeta, monkeypatch):
    guardar_falso(carpeta, datetime.now(UTC).replace(microsecond=0) - timedelta(hours=2))
    falsa = usar_descarga(monkeypatch, DescargaFalsa(resultado=serie_actual))

    res = gfs_vivo.obtener_gfs(modo="auto", max_edad_h=1.0)

    assert len(falsa.llamadas) == 1 and res["origen"] == "open-meteo"
    assert len(gfs_vivo.listar_cache(carpeta)) == 2


def test_auto_descarga_si_la_cache_reciente_no_cubre_las_horas_pedidas(carpeta, monkeypatch):
    hace_5_min = datetime.now(UTC).replace(microsecond=0) - timedelta(minutes=5)
    guardar_falso(carpeta, hace_5_min, horas_pasadas=2, horas_futuras=24)
    falsa = usar_descarga(monkeypatch, DescargaFalsa(resultado=serie_actual))
    res = gfs_vivo.obtener_gfs(modo="auto")
    assert len(falsa.llamadas) == 1 and res["origen"] == "open-meteo"


def test_forzar_descarga_aunque_haya_cache_reciente(carpeta, monkeypatch):
    guardar_falso(carpeta, datetime.now(UTC).replace(microsecond=0) - timedelta(minutes=5))
    falsa = usar_descarga(monkeypatch, DescargaFalsa(resultado=serie_actual))
    res = gfs_vivo.obtener_gfs(modo="forzar")
    assert len(falsa.llamadas) == 1 and res["origen"] == "open-meteo"


def test_modo_desconocido_lanza_valueerror(carpeta):
    with pytest.raises(ValueError, match="Modo desconocido"):
        gfs_vivo.obtener_gfs(modo="internet")


# --------------------------------------------------------------------------
# Guardia de unidades, huecos y horas de Perú
# --------------------------------------------------------------------------
def test_guardia_celsius_a_kelvin_en_revisar():
    X_c, times = gfs_sintetico(datetime(2026, 12, 8), 24, en_celsius=True)
    assert X_c[..., 1].mean() < 100
    X_k, _, _ = gfs_vivo.revisar_gfs(X_c, times)
    np.testing.assert_allclose(X_k[..., 1], X_c[..., 1] + 273.15, rtol=0, atol=1e-3)
    np.testing.assert_array_equal(X_k[..., [0, 2, 3]], X_c[..., [0, 2, 3]])
    assert X_c[..., 1].mean() < 100                  # el arreglo original no se modifica


def test_guardia_celsius_a_kelvin_en_la_descarga(carpeta, monkeypatch):
    usar_descarga(monkeypatch, DescargaFalsa(resultado=lambda: serie_actual(en_celsius=True)))
    res = gfs_vivo.obtener_gfs(modo="forzar")
    assert res["origen"] == "open-meteo"
    assert 250 < res["X"][..., 1].mean() < 320
    with np.load(res["archivo"]) as z:               # en la caché también queda en kelvin
        assert 250 < z["X"][..., 1].mean() < 320


def test_kelvin_no_se_toca():
    X, times = gfs_sintetico(datetime(2026, 12, 8), 24)
    X2, _, _ = gfs_vivo.revisar_gfs(X, times)
    np.testing.assert_array_equal(X2, X)


def test_huecos_se_informan_sin_rechazar(carpeta, monkeypatch):
    X, times = serie_actual()
    quitar = [40, 41, 60]                            # faltan 2 h seguidas y luego 1 h
    X, times = np.delete(X, quitar, axis=0), np.delete(times, quitar)
    _, _, huecos = gfs_vivo.revisar_gfs(X, times)
    assert [h[2] for h in huecos] == [2, 1]
    assert gfs_vivo.buscar_huecos(times) == huecos

    usar_descarga(monkeypatch, DescargaFalsa(resultado=(X, times)))
    res = gfs_vivo.obtener_gfs(modo="forzar")
    assert res["origen"] == "open-meteo" and res["huecos"] == huecos


def test_a_hora_peru_y_formato():
    assert gfs_vivo.a_hora_peru("2026120812") == datetime(2026, 12, 8, 7, 0)
    peru = gfs_vivo.a_hora_peru(np.array(["2026120805", "2027010103"]))
    assert isinstance(peru, np.ndarray) and peru.dtype == object
    assert list(peru) == [datetime(2026, 12, 8, 0, 0), datetime(2026, 12, 31, 22, 0)]
    assert all(d.tzinfo is None for d in peru)
    assert list(gfs_vivo.a_hora_peru(["2026120900"])) == [datetime(2026, 12, 8, 19, 0)]
    assert gfs_vivo.formatear_hora_peru(datetime(2026, 12, 8, 19, 26, tzinfo=UTC)) == "14:26 del 08/12"
    assert gfs_vivo.formatear_hora_peru(datetime(2026, 12, 9, 3, 7, tzinfo=UTC)) == "22:07 del 08/12"
