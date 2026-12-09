"""
EVIDENCIA: ¿cuánto mejora nuestra IA al GFS crudo? Números para la app, el README y el video.

Evaluación honesta, FUERA DE MUESTRA (ninguna pieza vio las fechas de prueba):
  * Periodo de prueba: "pliegue A" del notebook final v5 = 16 al 30 de junio de 2024
    (las últimas 336 horas de data/train.npz, con el WRF real como juez).
  * Nuestra IA = la misma mezcla del motor: 0.5 · U-Nets + 0.5 · KRR x3, con la RH recortada a [0, 100].
      - U-Nets: predicciones guardadas en pesos_v5/val_A_unets.npy (variantes D, G, D_oh_day y
        G_oh_day entrenadas SIN esas dos semanas), promediadas con el mismo peso que en el motor.
      - KRR x3: el mismo código de app/modelo.py (KRRx3), ajustado SIN esas dos semanas.
        Es un ajuste cerrado (una solución lineal, sin redes); la primera vez tarda unos minutos y
        queda en cache/krr_x3_sin_pliegue_A/. Solo se incluye con --con-krr; por defecto se evalúan
        solo las U-Nets (así se generaron los números de docs/evidencia.md).
  * GFS crudo: el GFS interpolado a 3 km (lo mismo que muestra la app como "GFS crudo").
  * Referencia extra: GFS + corrección horaria simple (sesgo medio por hora, calculado SIN junio 16-30).

Salidas:
  docs/evidencia.json   lo lee la pestaña "Evidencia" de la app
  docs/evidencia.md     tabla legible para el README y el jurado

Uso (desde la raíz del repositorio):
    .venv/Scripts/python scripts/evidencia.py        (Windows)
    .venv/bin/python scripts/evidencia.py            (Mac/Linux)
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "app"))
sys.path.insert(0, str(RAIZ / "scripts"))

import metricas_helada as mh  # noqa: E402

VARS = ["RH", "T", "U", "V"]
UNIDADES = {"RH": "%", "T": "°C", "U": "m/s", "V": "m/s"}
DEN = np.array([25.360, 2.0652, 2.6776, 2.0876], np.float32)   # normalización del score de Kaggle
INICIO_PLIEGUE_A = "2024061600"                                  # igual que FOLDS['A_finjun'] del notebook v5
SCORE_KAGGLE_PUBLICO = 0.51212                                   # envío final (motor completo), test oculto
HORA_FIGURA = "2024062512"                                       # la hora de docs/comparacion_gfs_ia_wrf.png
MESES = ["", "ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]


def score_kaggle(P, Y):
    """Score de la competencia: 1 - promedio(RMSE / DEN). Más alto es mejor. Devuelve (score, rmse por variable)."""
    r = np.sqrt(((P.astype(np.float64) - Y) ** 2).mean(axis=(0, 1, 2)))
    return float(1 - (r / DEN).mean()), r


def climatologia_sesgo(Y, I, horas):
    """Sesgo medio WRF - GFS interpolado por hora UTC: (24, 70, 35, 4)."""
    return np.stack([(Y[horas == h] - I[horas == h]).mean(0) for h in range(24)]).astype(np.float32)


def tabla_contingencia(real, pred):
    """Aciertos, detección y falsas alarmas de la pregunta binaria «¿hiela?»."""
    tp = int((real & pred).sum())
    fn = int((real & ~pred).sum())
    fp = int((~real & pred).sum())
    tn = int((~real & ~pred).sum())
    n = tp + fn + fp + tn
    return {
        "acierto": (tp + tn) / n if n else float("nan"),
        "deteccion": tp / (tp + fn) if tp + fn else float("nan"),          # de las heladas reales, cuántas avisó
        "falsa_alarma": fp / (tp + fp) if tp + fp else float("nan"),       # de sus avisos, cuántos sobraron
        "heladas_reales": tp + fn,
        "heladas_no_avisadas": fn,
        "avisos_de_mas": fp,
        "casos": n,
    }


def fecha_corta(t):
    return f"{int(t[6:8])} {MESES[int(t[4:6])]} {t[:4]}"


def main():
    ap = argparse.ArgumentParser(description="Evidencia fuera de muestra: nuestra IA vs GFS crudo")
    ap.add_argument("--val", default=str(RAIZ / "pesos_v5" / "val_A_unets.npy"))
    ap.add_argument("--salida-json", default=str(RAIZ / "docs" / "evidencia.json"))
    ap.add_argument("--salida-md", default=str(RAIZ / "docs" / "evidencia.md"))
    ap.add_argument("--con-krr", action="store_true",
                    help="incluir el KRR x3 ajustado sin el pliegue A (mezcla completa; tarda unos minutos)")
    a = ap.parse_args()
    a.sin_krr = not a.con_krr

    import modelo  # app/modelo.py (solo para interpolar el GFS igual que la app; no carga el motor)

    tr = np.load(RAIZ / "data" / "train.npz")
    X, Y, t = tr["X"].astype(np.float32), tr["Y"].astype(np.float32), tr["times"].astype(str)
    dem = np.load(RAIZ / "data" / "static.npz")["dem"].astype(np.float32)
    if not (np.sort(t) == t).all():
        raise SystemExit("data/train.npz no está ordenado por tiempo: no se puede alinear el pliegue A.")

    enA = t >= INICIO_PLIEGUE_A
    idxA = np.where(enA)[0]
    tA, YA = t[idxA], Y[idxA]

    ruta_val = Path(a.val)
    if not ruta_val.exists():
        raise SystemExit(f"Falta {ruta_val}: es la salida del notebook v5 (predicciones fuera de muestra).")
    val = np.load(ruta_val).astype(np.float32)                 # (4 variantes, horas, 70, 35, 4)
    if val.shape[1:] != YA.shape:
        raise SystemExit(f"{ruta_val.name} tiene forma {val.shape}, se esperaba (4,) + {YA.shape}.")
    U = val.mean(axis=0)                                       # U-Nets fuera de muestra

    I_todo = modelo.gfs_crudo(X)                               # GFS interpolado a 3 km (fila 0 = sur)
    GFS = I_todo[idxA]
    horas = np.array([int(k[-2:]) for k in t])
    sesgo = climatologia_sesgo(Y[~enA], I_todo[~enA], horas[~enA])
    GFSc = GFS + sesgo[horas[idxA]]
    GFSc[..., 0] = np.clip(GFSc[..., 0], 0, 100)

    fuentes = {"GFS crudo": GFS, "GFS + corrección horaria simple": GFSc}
    if a.sin_krr:
        IA = U.copy()
        nombre_ia = "Nuestra IA (solo U-Nets)"
    else:
        import torch
        est = modelo.Estaticos(torch.device("cpu"))
        krr = modelo.KRRx3(est, X, Y, t, I_todo, mascara=~enA,
                           carpeta_cache=RAIZ / "cache" / "krr_x3_sin_pliegue_A",
                           huella="sin_pliegue_A_" + modelo._sha256(RAIZ / "data" / "train.npz")[:16])
        W = modelo.ventanas(X, t)[idxA]                        # rezagos con el GFS completo (sin cortar en el borde)
        K = krr.predecir(W, GFS, modelo.horas(tA))
        IA = modelo.mezclar(U, U, K)                           # 0.25·U + 0.25·U + 0.5·K = 0.5·U + 0.5·K
        Uc, Kc = U.copy(), K.copy()
        Uc[..., 0] = np.clip(Uc[..., 0], 0, 100)
        Kc[..., 0] = np.clip(Kc[..., 0], 0, 100)
        fuentes.update({"Solo U-Nets": Uc, "Solo KRR x3": Kc})
        nombre_ia = "Nuestra IA (mezcla del motor)"
    IA[..., 0] = np.clip(IA[..., 0], 0, 100)
    fuentes[nombre_ia] = IA

    # --- 1. Error por variable (todas las horas y celdas del periodo) ---
    errores = {}
    for nombre, P in fuentes.items():
        sc, rmse = score_kaggle(P, YA)
        mae_T = float(np.abs(P[..., 1] - YA[..., 1]).mean())
        errores[nombre] = {"score": sc, "rmse": dict(zip(VARS, map(float, rmse))), "mae_T": mae_T}

    # Hora de la figura docs/comparacion_gfs_ia_wrf.png (25 jun 2024, 07:00 hora de Perú = 12 UTC)
    hora_fig = None
    if HORA_FIGURA in set(tA):
        k = int(np.where(tA == HORA_FIGURA)[0][0])
        hora_fig = {"hora_utc": HORA_FIGURA,
                    "error_medio_T_gfs_c": round(float(np.abs(GFS[k, ..., 1] - YA[k, ..., 1]).mean()), 2),
                    "error_medio_T_ia_c": round(float(np.abs(IA[k, ..., 1] - YA[k, ..., 1]).mean()), 2)}

    # --- 2. «¿Hiela esta noche?» por franja de altura (mínima de la noche < 0 °C, como la app) ---
    noches = mh.noches_completas(tA)
    tmin_real = mh.tmin_por_noche(YA[..., 1], noches)
    tmin_gfs = mh.tmin_por_noche(GFS[..., 1], noches)
    tmin_ia = mh.tmin_por_noche(IA[..., 1], noches)
    f_gfs = mh.aciertos_por_franja(tmin_real, tmin_gfs, dem)
    f_ia = mh.aciertos_por_franja(tmin_real, tmin_ia, dem)
    franjas = []
    for (_, lo, hi), g, i in zip(mh.FRANJAS, f_gfs, f_ia):
        m = (dem >= lo) & (dem < hi)
        franjas.append({
            "franja": g["franja"],
            "n_celdas": g["n_celdas"],
            "n_casos": g["n_casos"],
            "acierto_gfs": round(g["acierto"], 4),
            "acierto_ia": round(i["acierto"], 4),
            "noches_con_helada_real": round(g["frac_noches_con_helada_real"], 4),
            "error_minima_gfs_c": round(float(np.abs(tmin_gfs[:, m] - tmin_real[:, m]).mean()), 2),
            "error_minima_ia_c": round(float(np.abs(tmin_ia[:, m] - tmin_real[:, m]).mean()), 2),
        })

    puna = dem >= 3800
    real_p, gfs_p, ia_p = tmin_real[:, puna] < 0, tmin_gfs[:, puna] < 0, tmin_ia[:, puna] < 0
    cont = {"GFS crudo": tabla_contingencia(real_p, gfs_p), "Nuestra IA": tabla_contingencia(real_p, ia_p)}
    err_min_puna = {
        "GFS crudo": float(np.abs(tmin_gfs[:, puna] - tmin_real[:, puna]).mean()),
        "Nuestra IA": float(np.abs(tmin_ia[:, puna] - tmin_real[:, puna]).mean()),
    }

    periodo = f"{fecha_corta(tA[0])} – {fecha_corta(tA[-1])} (fuera de muestra)"
    generado = datetime.now(timezone.utc).strftime("%d/%m/%Y %H:%M UTC")
    sc_g, sc_i = errores["GFS crudo"]["score"], errores[nombre_ia]["score"]
    rm_g, rm_i = errores["GFS crudo"]["rmse"]["T"], errores[nombre_ia]["rmse"]["T"]
    como = ("U-Nets entrenadas y KRR ajustado sin esas 2 semanas, con la mezcla del motor (0.5 · U-Nets + "
            "0.5 · KRR); juez: WRF real de la competencia") if not a.sin_krr else \
           "U-Nets entrenadas sin esas 2 semanas (sin el KRR); juez: WRF real de la competencia"

    datos = {
        "periodo": periodo,
        "n_noches": len(noches),
        "n_horas": int(len(tA)),
        "criterio": "hiela si la mínima de la noche (6 pm a 7 am) baja de 0 °C",
        "franjas": franjas,
        "referencia_usuario": {
            "Score Kaggle en estas 2 semanas": f"GFS crudo {sc_g:.3f} → nuestra IA {sc_i:.3f}",
            "Error de temperatura (RMSE)": f"{rm_g:.2f} °C → {rm_i:.2f} °C ({100 * (1 - rm_i / rm_g):.0f} % menos)",
            "Error de la mínima de la noche en la puna (≥ 3,800 m)":
                f"{err_min_puna['GFS crudo']:.1f} °C → {err_min_puna['Nuestra IA']:.1f} °C",
            "Heladas no avisadas en la puna":
                f"{cont['GFS crudo']['heladas_no_avisadas']} → {cont['Nuestra IA']['heladas_no_avisadas']} "
                f"(de {cont['GFS crudo']['heladas_reales']} celda-noches con helada real)",
            "Motor completo en el test oculto de Kaggle": f"score público {SCORE_KAGGLE_PUBLICO}",
            "Cómo se midió": como,
        },
        "fuente_ia": nombre_ia,
        "errores_por_variable": errores,
        "puna_3800m": {"contingencia": cont, "error_minima_c": err_min_puna},
        "hora_figura": hora_fig,
        "generado": generado,
        "fuente": "scripts/evidencia.py",
    }
    Path(a.salida_json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.salida_json).write_text(json.dumps(datos, ensure_ascii=False, indent=2), encoding="utf-8")

    # --- Reporte legible ---
    L = [
        "# Evidencia: nuestra IA frente al GFS crudo",
        "",
        f"Generado por `scripts/evidencia.py` el {generado}.",
        "",
        f"**Periodo de prueba:** {periodo}: {len(tA)} horas, {len(noches)} noches completas, "
        "70 × 35 celdas de 3 km. **Juez:** el WRF real de la competencia.",
        "",
        "**Por qué es honesto:** ninguna pieza vio estas dos semanas. Las U-Nets son las del pliegue A "
        "del notebook final v5 (`pesos_v5/val_A_unets.npy`, entrenadas sin estas fechas) y el KRR x3 se "
        "ajustó con el mismo código del motor (`app/modelo.py`) sin estas fechas. Se mezclan igual que en "
        "el producto: 0.5 · U-Nets + 0.5 · KRR. "
        f"El motor del producto, entrenado con todo, se mide en el test oculto de Kaggle "
        f"(score público **{SCORE_KAGGLE_PUBLICO}**)."
        if not a.sin_krr else
        "**Por qué es honesto:** las U-Nets de esta prueba se entrenaron *sin* estas dos semanas "
        "(`pesos_v5/val_A_unets.npy`). No se entrenó nada nuevo. Esta corrida no incluye el KRR "
        "(se agrega con `--con-krr`).",
        "",
        "## 1. Error por variable (todas las horas y celdas)",
        "",
        "| Fuente | Score Kaggle ↑ | RMSE RH (%) | RMSE T (°C) | RMSE U (m/s) | RMSE V (m/s) | Error medio T (°C) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for nombre, e in errores.items():
        r = e["rmse"]
        L.append(f"| {nombre} | {e['score']:.3f} | {r['RH']:.2f} | {r['T']:.2f} | {r['U']:.2f} | "
                 f"{r['V']:.2f} | {e['mae_T']:.2f} |")
    L += [
        "",
        "## 2. «¿Hiela esta noche?» por franja de altura",
        "",
        "Por celda y noche: hiela si la mínima entre 6 pm y 7 am (hora de Perú) baja de 0 °C.",
        "",
        "| Franja | Celdas | Casos (celda-noche) | Noches con helada real | Aciertos GFS | Aciertos IA | "
        "Mejora | Error mínima GFS (°C) | Error mínima IA (°C) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for f in franjas:
        L.append(f"| {f['franja']} | {f['n_celdas']} | {f['n_casos']} | {100 * f['noches_con_helada_real']:.0f} % | "
                 f"{100 * f['acierto_gfs']:.1f} % | {100 * f['acierto_ia']:.1f} % | "
                 f"{100 * (f['acierto_ia'] - f['acierto_gfs']):+.1f} pts | {f['error_minima_gfs_c']:.2f} | "
                 f"{f['error_minima_ia_c']:.2f} |")
    L += [
        "",
        "## 3. La puna (≥ 3,800 m), donde pastan las alpacas",
        "",
        "| | Aciertos | Detección de heladas | Falsas alarmas | Heladas no avisadas | Avisos de más | "
        "Error de la mínima (°C) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for nombre, c in cont.items():
        L.append(f"| {nombre} | {100 * c['acierto']:.1f} % | {100 * c['deteccion']:.1f} % | "
                 f"{100 * c['falsa_alarma']:.1f} % | {c['heladas_no_avisadas']} | {c['avisos_de_mas']} | "
                 f"{err_min_puna[nombre]:.2f} |")
    L += [
        "",
        f"Casos: {cont['GFS crudo']['casos']} celda-noches, {cont['GFS crudo']['heladas_reales']} con helada real.",
        "",
    ]
    if hora_fig:
        L += [
            "## 4. La hora de la figura (25 jun 2024, 07:00 hora de Perú)",
            "",
            f"Error medio de temperatura en las 70 × 35 celdas, fuera de muestra: GFS crudo "
            f"**{hora_fig['error_medio_T_gfs_c']:.2f} °C** → nuestra IA **{hora_fig['error_medio_T_ia_c']:.2f} °C**.",
            "",
        ]
    L += [
        "## Límites de esta prueba",
        "",
        "- Son 2 semanas de fin de junio (temporada seca); no cubre la temporada de lluvias.",
        "- Las U-Nets de esta prueba usan una sola semilla (el producto usa 3) y su época se eligió "
        "mirando este mismo periodo, así que el número puede ser algo optimista.",
        "- El juez es el WRF (un modelo de alta resolución), no estaciones en el campo.",
        "",
    ]
    Path(a.salida_md).write_text("\n".join(L), encoding="utf-8")

    # --- Consola ---
    print("\n".join(L))
    print(f"Guardado: {a.salida_json}\nGuardado: {a.salida_md}")


if __name__ == "__main__":
    main()
