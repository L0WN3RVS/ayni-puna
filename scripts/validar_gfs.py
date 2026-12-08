"""
Ayni Puna · Valida el GFS en vivo (Open-Meteo) contra el GFS de entrenamiento.

Compara el pronóstico que usa el producto (gfs_vivo.obtener_gfs) con data/train.npz['X']
y busca solo lo que indicaría un error de UNIDADES, ORIENTACIÓN, SIGNO u HORA:

  1. Estadísticas por variable (media, desv. est., mín, máx, p1, p99), entrenamiento vs vivo.
  2. Grilla: gfs_forecast.LATS/LONS vs static.npz (valores y orientación: fila 0 = norte,
     columna 0 = oeste).
  3. Patrón espacial: correlación de Pearson del mapa medio de T y RH (17x13), vivo vs
     entrenamiento, y contra versiones volteadas del mapa (control de orientación).
     Además, correlación de T con el relieve (DEM promediado a la grilla GFS).
  4. Horas: en UTC, continuas y cubriendo ~ahora-30 h a ~ahora+72 h; el ciclo diario de T
     debe calzar con el del entrenamiento sin desfase.
  5. Viento: U y V medios, dirección dominante y consistencia del signo.

Hace como máximo UNA descarga real: obtener_gfs(modo="auto") reusa la caché si tiene menos
de una hora. Escribe docs/validacion_gfs.md (en castellano) y lo imprime.

Uso (desde la raíz del proyecto):
    python scripts/validar_gfs.py                 # modo auto (descarga solo si hace falta)
    python scripts/validar_gfs.py --modo cache    # sin internet: usa la última caché
"""
import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "app"))

import gfs_forecast  # noqa: E402  (después de agregar app/ al path)
import gfs_vivo      # noqa: E402

VARIABLES = ["RH", "T", "U", "V"]
UNIDADES = {"RH": "%", "T": "K", "U": "m/s", "V": "m/s"}
SECTORES = ["N", "NE", "E", "SE", "S", "SO", "O", "NO"]
NOMBRE_SECTOR = {"N": "norte", "NE": "noreste", "E": "este", "SE": "sureste", "S": "sur",
                 "SO": "suroeste", "O": "oeste", "NO": "noroeste"}


# --------------------------------------------------------------------------
# Cálculos
# --------------------------------------------------------------------------
def resumen(a):
    a = np.asarray(a, dtype=np.float64).ravel()
    p1, p99 = np.percentile(a, [1, 99])
    return {"media": a.mean(), "desv": a.std(), "min": a.min(), "max": a.max(), "p1": p1, "p99": p99}


def pearson(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float("nan")


def horas_utc(times):
    return [datetime.strptime(str(t), "%Y%m%d%H").replace(tzinfo=timezone.utc) for t in times]


def ciclo_diario(X, times, c):
    """Media del dominio por hora UTC del día (24 valores)."""
    hora = np.array([int(str(t)[8:10]) for t in times])
    serie = X[..., c].mean(axis=(1, 2))
    return np.array([serie[hora == h].mean() if (hora == h).any() else np.nan for h in range(24)])


def mejor_desfase(ref, otro):
    """Desfase k (h) que maximiza corr(ref, otro corrido k horas). 0 = misma referencia horaria."""
    return max((pearson(ref, np.roll(otro, k)), k) for k in range(-11, 13))


def direccion_desde(u, v):
    """Dirección meteorológica (de dónde viene el viento), en grados: 0 = norte, 90 = este."""
    return (np.degrees(np.arctan2(-np.asarray(u), -np.asarray(v))) + 360) % 360


def sector(grados):
    return SECTORES[int(((grados + 22.5) % 360) // 45)]


def resumen_viento(X):
    U, V = X[..., 2].astype(np.float64), X[..., 3].astype(np.float64)
    um, vm = U.mean(), V.mean()
    vel = np.hypot(U, V)
    d = direccion_desde(U, V)[vel > 0.5]
    cuenta = np.bincount((((d + 22.5) % 360) // 45).astype(int), minlength=8)
    dom = int(cuenta.argmax())
    dir_vec = float(direccion_desde(um, vm))
    return {"u": um, "v": vm, "vel": vel.mean(), "dir_vector": dir_vec, "sector_vector": sector(dir_vec),
            "sector_dominante": SECTORES[dom], "frac_dominante": cuenta[dom] / max(cuenta.sum(), 1)}


def dem_en_grilla_gfs(static, min_pixeles=40):
    """Relieve medio (m) del WRF dentro de cada celda GFS de 0.25°; NaN si la celda no está cubierta."""
    wl, wo, dem = static["wrf_lats"], static["wrf_lons"], static["dem"].astype(np.float64)
    salida = np.full((len(static["gfs_lats"]), len(static["gfs_lons"])), np.nan)
    for r, la in enumerate(static["gfs_lats"]):
        filas = np.abs(wl - la) <= 0.125
        for c, lo in enumerate(static["gfs_lons"]):
            cols = np.abs(wo - lo) <= 0.125
            if filas.sum() * cols.sum() >= min_pixeles:
                salida[r, c] = dem[np.ix_(filas, cols)].mean()
    return salida


# --------------------------------------------------------------------------
# Reporte
# --------------------------------------------------------------------------
def f2(x):
    return f"{x:.2f}"


def validar(res, train_X, train_times, static, ahora_utc):
    Xv, tv = res["X"], res["times"]
    revisiones = []          # (tema, estado, detalle)
    md = []

    # ---------------- Datos comparados
    t_train = horas_utc(train_times)
    t_vivo = horas_utc(tv)
    descargado = res["descargado_utc"]
    md += ["## Datos comparados", "",
           "| | Entrenamiento (`data/train.npz`) | En vivo (Open-Meteo, GFS) |", "|---|---|---|",
           f"| Forma de X | {tuple(train_X.shape)} | {tuple(Xv.shape)} |",
           f"| Periodo (UTC) | {train_times[0]} a {train_times[-1]} | {tv[0]} a {tv[-1]} |",
           f"| Horas | {len(train_times)} | {len(tv)} |",
           f"| Origen | data oficial de la competencia | `{res['origen']}`, descargado el "
           f"{descargado:%d/%m/%Y %H:%M} UTC ({res['descargado_peru_txt']}, hora de Perú) |", ""]
    if res.get("aviso"):
        md += [f"> Aviso de gfs_vivo: {res['aviso']}", ""]

    # ---------------- 1. Estadísticas (unidades)
    md += ["## 1. Estadísticas por variable (unidades)", "",
           "| Variable | Fuente | media | desv. est. | mín | máx | p1 | p99 |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    est = {}
    for c, v in enumerate(VARIABLES):
        et, ev = resumen(train_X[..., c]), resumen(Xv[..., c])
        est[v] = (et, ev)
        for fuente, e in (("entrenamiento", et), ("en vivo", ev)):
            md.append(f"| {v} ({UNIDADES[v]}) | {fuente} | {f2(e['media'])} | {f2(e['desv'])} | "
                      f"{f2(e['min'])} | {f2(e['max'])} | {f2(e['p1'])} | {f2(e['p99'])} |")
    md.append("")
    problemas = []
    rh_t, rh_v = est["RH"]
    if not (rh_v["min"] >= 0 and rh_v["max"] <= 100.5 and rh_v["media"] > 5):
        problemas.append(f"RH fuera de 0-100 % (mín {f2(rh_v['min'])}, máx {f2(rh_v['max'])})")
    t_t, t_v = est["T"]
    if not (250 < t_v["media"] < 310 and abs(t_v["media"] - t_t["media"]) < 8):
        problemas.append(f"T media {f2(t_v['media'])} K vs {f2(t_t['media'])} K (¿°C en vez de K?)")
    for v in ("U", "V"):
        et, ev = est[v]
        razon = ev["desv"] / et["desv"]
        if not (abs(ev["media"]) < 10 and max(abs(ev["p1"]), abs(ev["p99"])) < 30 and 0.33 < razon < 3):
            problemas.append(f"{v}: desv. est. vivo/entrenamiento = {f2(razon)} (¿km/h en vez de m/s?)")
    dif = (f"Diferencia de medias (vivo - entrenamiento): RH {f2(rh_v['media'] - rh_t['media'])} %, "
           f"T {f2(t_v['media'] - t_t['media'])} K, U {f2(est['U'][1]['media'] - est['U'][0]['media'])} m/s, "
           f"V {f2(est['V'][1]['media'] - est['V'][0]['media'])} m/s.")
    md += [dif, ""]
    revisiones.append(("Unidades (RH %, T K, viento m/s)", "REVISAR" if problemas else "OK",
                       "; ".join(problemas) if problemas else
                       f"rangos físicos correctos; T media {f2(t_v['media'])} K vs {f2(t_t['media'])} K"))

    # ---------------- 2. Grilla
    la_p, lo_p = np.asarray(gfs_forecast.LATS, float), np.asarray(gfs_forecast.LONS, float)
    la_s, lo_s = np.asarray(static["gfs_lats"], float), np.asarray(static["gfs_lons"], float)
    misma_forma = la_p.shape == la_s.shape and lo_p.shape == lo_s.shape
    dif_la = float(np.abs(la_p - la_s).max()) if misma_forma else float("inf")
    dif_lo = float(np.abs(lo_p - lo_s).max()) if misma_forma else float("inf")
    norte = la_p[0] > la_p[-1] and la_s[0] > la_s[-1] and np.all(np.diff(la_p) < 0)
    oeste = lo_p[0] < lo_p[-1] and lo_s[0] < lo_s[-1] and np.all(np.diff(lo_p) > 0)
    wrf_sur = static["wrf_lats"][0] < static["wrf_lats"][-1]
    md += ["## 2. Grilla y orientación", "",
           "| | gfs_forecast.py (en vivo) | static.npz (entrenamiento) |", "|---|---|---|",
           f"| Latitudes (17) | {la_p[0]:.2f} … {la_p[-1]:.2f} | {la_s[0]:.2f} … {la_s[-1]:.2f} |",
           f"| Longitudes (13) | {lo_p[0]:.2f} … {lo_p[-1]:.2f} | {lo_s[0]:.2f} … {lo_s[-1]:.2f} |",
           f"| Fila 0 | {'norte' if la_p[0] > la_p[-1] else 'sur'} | {'norte' if la_s[0] > la_s[-1] else 'sur'} |",
           f"| Columna 0 | {'oeste' if lo_p[0] < lo_p[-1] else 'este'} | {'oeste' if lo_s[0] < lo_s[-1] else 'este'} |",
           "",
           f"Diferencia máxima: latitudes {dif_la:.4f}°, longitudes {dif_lo:.4f}°. "
           f"(Como referencia, el WRF/DEM 70x35 tiene fila 0 = {'sur' if wrf_sur else 'norte'}.)", ""]
    grilla_ok = misma_forma and dif_la < 1e-3 and dif_lo < 1e-3 and norte and oeste
    revisiones.append(("Grilla (valores y fila 0 = norte, columna 0 = oeste)", "OK" if grilla_ok else "REVISAR",
                       f"diferencia máx. {max(dif_la, dif_lo):.4f}°; fila 0 = norte: {'sí' if norte else 'NO'}; "
                       f"columna 0 = oeste: {'sí' if oeste else 'NO'}"))

    # ---------------- 3. Patrón espacial
    md += ["## 3. Patrón espacial (orientación)", "",
           "Correlación de Pearson entre el mapa medio en el tiempo (17x13) en vivo y el de entrenamiento. "
           "Como control, también contra el mapa en vivo volteado: si la orientación estuviera mal, "
           "alguna versión volteada correlacionaría mejor que la original.", "",
           "| Variable | tal cual | volteado N-S | volteado E-O | girado 180° |", "|---|---:|---:|---:|---:|"]
    corr = {}
    for c, v in enumerate(VARIABLES):
        mt, mv = train_X[..., c].mean(axis=0), Xv[..., c].mean(axis=0)
        variantes = {"tal cual": mv, "N-S": mv[::-1, :], "E-O": mv[:, ::-1], "180": mv[::-1, ::-1]}
        corr[v] = {k: pearson(mt, m) for k, m in variantes.items()}
        md.append(f"| {v} | {f2(corr[v]['tal cual'])} | {f2(corr[v]['N-S'])} | {f2(corr[v]['E-O'])} | "
                  f"{f2(corr[v]['180'])} |")
    md.append("")
    dem_g = dem_en_grilla_gfs(static)
    celdas = int(np.isfinite(dem_g).sum())
    r_dem_t = pearson(train_X[..., 1].mean(axis=0), dem_g)
    r_dem_v = pearson(Xv[..., 1].mean(axis=0), dem_g)
    r_dem_v_ns = pearson(Xv[..., 1].mean(axis=0)[::-1, :], dem_g)
    md += [f"Relieve: correlación del mapa medio de T con el DEM promediado a la grilla GFS "
           f"({celdas} celdas cubiertas por el WRF): entrenamiento {f2(r_dem_t)}, en vivo {f2(r_dem_v)} "
           f"(en vivo volteado N-S: {f2(r_dem_v_ns)}). Debe ser fuertemente negativa: más alto, más frío.", ""]
    otras_t = max(corr["T"][k] for k in ("N-S", "E-O", "180"))
    t_ok = corr["T"]["tal cual"] >= 0.8 and corr["T"]["tal cual"] > otras_t and r_dem_v < -0.5
    revisiones.append(("Orientación del mapa de T (vivo vs entrenamiento y vs relieve)",
                       "OK" if t_ok else "REVISAR",
                       f"r = {f2(corr['T']['tal cual'])} (mejor volteado: {f2(otras_t)}); "
                       f"r(T, DEM) = {f2(r_dem_v)} vivo / {f2(r_dem_t)} entrenamiento"))
    otras_rh = max(corr["RH"][k] for k in ("N-S", "E-O", "180"))
    rh_ok = corr["RH"]["tal cual"] > otras_rh
    revisiones.append(("Orientación del mapa de RH", "OK" if rh_ok else "REVISAR",
                       f"r = {f2(corr['RH']['tal cual'])} (mejor volteado: {f2(otras_rh)}); "
                       "puede bajar por la estación, lo importante es que gane la versión tal cual"))

    # ---------------- 4. Horas
    huecos = gfs_vivo.buscar_huecos(tv)
    hora_desc = descargado.replace(minute=0, second=0, microsecond=0)
    ini_h = (t_vivo[0] - hora_desc).total_seconds() / 3600
    fin_h = (t_vivo[-1] - hora_desc).total_seconds() / 3600
    ahora_h = ahora_utc.replace(minute=0, second=0, microsecond=0)
    ini_ahora = (t_vivo[0] - ahora_h).total_seconds() / 3600
    fin_ahora = (t_vivo[-1] - ahora_h).total_seconds() / 3600
    ct, cv = ciclo_diario(train_X, train_times, 1), ciclo_diario(Xv, tv, 1)
    r_lag, lag = mejor_desfase(ct, cv)
    hmax_t, hmax_v = int(np.nanargmax(ct)), int(np.nanargmax(cv))
    hmin_t, hmin_v = int(np.nanargmin(ct)), int(np.nanargmin(cv))
    pasos_train = np.diff([d.timestamp() for d in t_train]) / 3600
    md += ["## 4. Horas (UTC, continuidad y cobertura)", "",
           f"- En vivo: {len(tv)} horas de {tv[0]} a {tv[-1]} UTC; "
           + ("horas continuas, sin huecos." if not huecos else
              "huecos: " + ", ".join(f"{a}→{b} ({n} h)" for a, b, n in huecos) + "."),
           f"- Cobertura respecto a la hora de descarga ({hora_desc:%Y%m%d%H} UTC): desde {ini_h:+.0f} h "
           f"hasta {fin_h:+.0f} h (se pidió {gfs_vivo.HORAS_PASADAS} h atrás y {gfs_vivo.HORAS_FUTURAS} h adelante; "
           f"Open-Meteo cuenta la hora actual dentro de las horas futuras).",
           f"- Respecto a ahora ({ahora_h:%Y%m%d%H} UTC): desde {ini_ahora:+.0f} h hasta {fin_ahora:+.0f} h.",
           f"- Último instante en hora de Perú: {gfs_vivo.a_hora_peru(tv[-1]):%d/%m %H:%M}.",
           f"- Entrenamiento: pasos de 1 h en {int((pasos_train == 1).sum())} de {len(pasos_train)} casos "
           f"(faltan {int(pasos_train[pasos_train > 1].sum() - (pasos_train > 1).sum())} horas en total; "
           "es conocido).",
           f"- Ciclo diario de T (media del dominio por hora UTC): máximo a las {hmax_t:02d} UTC en "
           f"entrenamiento y {hmax_v:02d} UTC en vivo; mínimo a las {hmin_t:02d} y {hmin_v:02d} UTC. "
           f"El desfase que mejor alinea ambos ciclos es {lag:+d} h (r = {f2(r_lag)}). "
           "Si las horas en vivo estuvieran en hora de Perú y no en UTC, saldría unas 5 h.", ""]
    cobertura_ok = -32 <= ini_h <= -28 and 68 <= fin_h <= 73
    revisiones.append(("Horas en UTC (ciclo diario de T sin desfase)", "OK" if abs(lag) <= 1 else "REVISAR",
                       f"desfase {lag:+d} h; máximo de T a las {hmax_v:02d} UTC ({(hmax_v - 5) % 24:02d} h Perú)"))
    revisiones.append(("Horas continuas y cobertura ~ahora-30 h a ~ahora+72 h",
                       "OK" if (cobertura_ok and not huecos) else "REVISAR",
                       f"{len(tv)} h, de {ini_h:+.0f} h a {fin_h:+.0f} h de la descarga; "
                       f"{'sin huecos' if not huecos else f'{len(huecos)} huecos'}"))

    # ---------------- 5. Viento
    wt, wv = resumen_viento(train_X), resumen_viento(Xv)
    cu_t, cu_v = ciclo_diario(train_X, train_times, 2), ciclo_diario(Xv, tv, 2)
    cv_t, cv_v = ciclo_diario(train_X, train_times, 3), ciclo_diario(Xv, tv, 3)
    r_ciclo_u, r_ciclo_v = pearson(cu_t, cu_v), pearson(cv_t, cv_v)
    md += ["## 5. Viento: convención de signo de U y V", "",
           "La plantilla convierte velocidad y dirección (de dónde viene el viento) con "
           "U = -vel·sen(dir) y V = -vel·cos(dir): U > 0 sopla hacia el este y V > 0 hacia el norte "
           "(convención meteorológica estándar).", "",
           "| | U media (m/s) | V media (m/s) | rapidez media (m/s) | dirección del viento medio | "
           "dirección más frecuente (rapidez > 0.5 m/s) |", "|---|---:|---:|---:|---|---|"]
    for nombre, w in (("entrenamiento", wt), ("en vivo", wv)):
        md.append(f"| {nombre} | {f2(w['u'])} | {f2(w['v'])} | {f2(w['vel'])} | "
                  f"del {NOMBRE_SECTOR[w['sector_vector']]} ({w['dir_vector']:.0f}°) | "
                  f"del {NOMBRE_SECTOR[w['sector_dominante']]} ({100 * w['frac_dominante']:.0f} % de los casos) |")
    md += ["",
           f"Consistencia del signo (vivo vs entrenamiento): mapa medio de U r = {f2(corr['U']['tal cual'])}, "
           f"de V r = {f2(corr['V']['tal cual'])}; ciclo diario medio de U r = {f2(r_ciclo_u)}, "
           f"de V r = {f2(r_ciclo_v)}. Un signo invertido daría correlaciones claramente negativas.", ""]
    signos = {}
    for v, r_mapa, r_ciclo in (("U", corr["U"]["tal cual"], r_ciclo_u), ("V", corr["V"]["tal cual"], r_ciclo_v)):
        if r_mapa > 0 and r_ciclo > 0:
            signos[v] = "OK"
        elif r_mapa < -0.3 and r_ciclo < -0.3:
            signos[v] = "REVISAR"
        else:
            signos[v] = "INFO"
    estado_viento = ("REVISAR" if "REVISAR" in signos.values() else
                     "OK" if all(s == "OK" for s in signos.values()) else "INFO")
    revisiones.append(("Signo de U y V", estado_viento,
                       f"U: mapa r = {f2(corr['U']['tal cual'])}, ciclo r = {f2(r_ciclo_u)}; "
                       f"V: mapa r = {f2(corr['V']['tal cual'])}, ciclo r = {f2(r_ciclo_v)}"))

    # ---------------- Resumen al inicio
    n_rev = sum(e == "REVISAR" for _, e, _ in revisiones)
    cabecera = ["# Validación del GFS en vivo (Open-Meteo) contra el GFS de entrenamiento", "",
                f"Generado por `scripts/validar_gfs.py` el {ahora_utc:%d/%m/%Y %H:%M} UTC "
                f"({gfs_vivo.formatear_hora_peru(ahora_utc)}, hora de Perú).", "",
                "El entrenamiento cubre febrero a junio de 2024 (fin de la temporada de lluvias e inicio "
                "de la seca) y el pronóstico en vivo es de diciembre (temporada de lluvias): las medias "
                "pueden diferir por la estación. Aquí solo se marca lo que indicaría un error de unidades, "
                "orientación, signo u hora.", "",
                "## Resumen", "", "| Revisión | Estado | Detalle |", "|---|---|---|"]
    cabecera += [f"| {tema} | **{estado}** | {detalle} |" for tema, estado, detalle in revisiones]
    cabecera += ["", ("**Conclusión:** sin señales de errores de unidades, orientación, signo u hora: el GFS "
                      "en vivo tiene el mismo formato que el de entrenamiento." if n_rev == 0 else
                      f"**Conclusión:** {n_rev} revisión(es) para mirar con cuidado (ver detalle abajo)."), ""]
    return "\n".join(cabecera + md) + "\n", revisiones


def main():
    parser = argparse.ArgumentParser(description="Valida el GFS en vivo contra el de entrenamiento.")
    parser.add_argument("--modo", default="auto", choices=list(gfs_vivo.MODOS),
                        help="auto (por defecto): descarga solo si la caché tiene más de 1 h")
    parser.add_argument("--carpeta", default=None, help="carpeta de caché (por defecto cache/gfs)")
    parser.add_argument("--salida", default=str(RAIZ / "docs" / "validacion_gfs.md"))
    args = parser.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    try:
        res = gfs_vivo.obtener_gfs(modo=args.modo, carpeta=args.carpeta)
    except RuntimeError as error:
        print(f"No hay pronóstico GFS para validar: {error}")
        return 1
    print(f"GFS en vivo: origen {res['origen']}, {res['X'].shape[0]} horas, descargado "
          f"{res['descargado_peru_txt']} (hora de Perú). Archivo: {res['archivo']}")

    with np.load(RAIZ / "data" / "train.npz") as d:
        train_X, train_times = d["X"], d["times"].astype(str)
    with np.load(RAIZ / "data" / "static.npz") as s:
        static = {k: s[k] for k in s.files}

    md, _ = validar(res, train_X, train_times, static, datetime.now(timezone.utc))
    salida = Path(args.salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(md, encoding="utf-8")
    print(md)
    print(f"Reporte guardado en {salida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
