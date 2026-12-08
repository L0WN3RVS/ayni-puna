"""
Métrica de la pestaña "Evidencia": ¿acierta el pronóstico a la pregunta "¿hiela esta noche?"?

Para cada celda de 3 km y cada noche (18:00 a 07:00, hora de Perú):
    hiela = (temperatura mínima de la noche < 0 °C)
Se compara la respuesta del GFS crudo y la de nuestra IA contra el WRF real (el juez),
y se cuenta el porcentaje de aciertos por franja de altura.
"""
from datetime import datetime, timedelta

import numpy as np

FRANJAS = [
    ("2,500–3,500 m", 2500, 3500),
    ("3,500–4,000 m", 3500, 4000),
    ("4,000–4,500 m", 4000, 4500),
    ("≥ 4,500 m", 4500, 99999),
]


def noches_completas(tiempos_utc, min_horas=14):
    """Devuelve {fecha_local_de_inicio: [índices]} de las noches 18:00–07:00 (hora de Perú, ambos extremos)."""
    loc = [datetime.strptime(str(t), "%Y%m%d%H") - timedelta(hours=5) for t in tiempos_utc]
    noches = {}
    for i, d in enumerate(loc):
        if d.hour >= 18:
            clave = d.date()
        elif d.hour <= 7:
            clave = (d - timedelta(days=1)).date()
        else:
            continue
        noches.setdefault(clave, []).append(i)
    return {k: v for k, v in sorted(noches.items()) if len(v) >= min_horas}


def tmin_por_noche(T_kelvin, noches):
    """T_kelvin: (n, 70, 35). Devuelve (noches, 70, 35) con la mínima de cada noche en °C."""
    return np.stack([T_kelvin[idx].min(axis=0) for idx in noches.values()]) - 273.15


def aciertos_por_franja(tmin_real, tmin_pred, dem, umbral_c=0.0):
    """Porcentaje de (celda, noche) donde el pronóstico acierta si hiela o no, por franja de altura."""
    real = tmin_real < umbral_c
    pred = tmin_pred < umbral_c
    ok = real == pred                                    # (noches, 70, 35)
    filas = []
    for nombre, lo, hi in FRANJAS:
        m = (dem >= lo) & (dem < hi)
        casos = ok[:, m]
        filas.append({
            "franja": nombre,
            "n_celdas": int(m.sum()),
            "n_casos": int(casos.size),
            "acierto": float(casos.mean()) if casos.size else float("nan"),
            "frac_noches_con_helada_real": float(real[:, m].mean()) if casos.size else float("nan"),
        })
    return filas
