"""
PRUEBA DE ORO: el motor del producto (app/modelo.py) debe reproducir EXACTAMENTE
el envío final de Kaggle.

1. Corre `predecir` sobre data/test.npz (el mismo GFS del test de Kaggle).
2. Arma el CSV con el formato de data/sample_submission.csv.
3. Lo compara, fila por fila, con el CSV del envío final (por defecto
   pesos_v5/submission_Uv3new_K3.csv).

Pasa si la diferencia máxima es < 0.05 en las 4 variables.

Uso (desde la raíz del repositorio):
    .venv/bin/python scripts/prueba_oro.py
    .venv/bin/python scripts/prueba_oro.py --ref otra_ruta.csv --tol 0.05
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "app"))

VARS = ["RH", "T", "U", "V"]


def armar_csv(P, tiempos, sample):
    """P: (horas, 70, 35, 4) alineado con `tiempos`. Devuelve un DataFrame con el formato de Kaggle."""
    pos = {k: i for i, k in enumerate(tiempos)}
    partes = sample["id"].str.split("_", expand=True)
    ti = partes[0].map(pos).values
    if np.isnan(ti.astype(float)).any():
        raise ValueError("Hay horas del sample_submission que no están en los tiempos predichos.")
    ti = ti.astype(int)
    r = partes[1].astype(int).values   # fila 0 = sur
    c = partes[2].astype(int).values   # columna 0 = oeste
    sub = pd.DataFrame({"id": sample["id"]})
    for k, v in enumerate(VARS):
        sub[v] = P[ti, r, c, k].round(3)
    return sub


def comparar(sub, ref, tol):
    """Tabla de diferencias por variable entre nuestro CSV y el de referencia."""
    ref = ref.set_index("id").loc[sub["id"]].reset_index()
    filas = []
    for v in VARS:
        d = np.abs(sub[v].values - ref[v].values)
        filas.append({
            "variable": v,
            "dif_max": float(d.max()),
            "dif_media": float(d.mean()),
            "p99.9": float(np.quantile(d, 0.999)),
            "filas_>tol": int((d >= tol).sum()),
            "pasa": bool(d.max() < tol),
        })
    return pd.DataFrame(filas)


def main():
    ap = argparse.ArgumentParser(description="Prueba de oro del motor contra el envío final de Kaggle")
    ap.add_argument("--ref", default=str(RAIZ / "pesos_v5" / "submission_Uv3new_K3.csv"))
    ap.add_argument("--salida", default=str(RAIZ / "cache" / "submission_motor_producto.csv"))
    ap.add_argument("--tol", type=float, default=0.05)
    a = ap.parse_args()

    import modelo  # app/modelo.py

    te = np.load(RAIZ / "data" / "test.npz")
    X, tiempos = te["X"], te["times"].astype(str)
    sample = pd.read_csv(RAIZ / "data" / "sample_submission.csv")

    t0 = time.time()
    modelo.cargar_motor()
    t1 = time.time()
    P = modelo.predecir(X, tiempos)
    t2 = time.time()
    print(f"Carga del motor: {t1 - t0:.1f} s · predicción de {len(X)} horas: {t2 - t1:.1f} s")

    sub = armar_csv(P, tiempos, sample)
    Path(a.salida).parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(a.salida, index=False)
    print("CSV del producto guardado en", a.salida)

    ref = pd.read_csv(a.ref)
    tabla = comparar(sub, ref, a.tol)
    print("\nDiferencias contra", Path(a.ref).name)
    print(tabla.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    ok = bool(tabla["pasa"].all())
    print("\nRESULTADO:", "PASA ✅ (dif. máx < %.2f en las 4 variables)" % a.tol if ok else "NO PASA ❌")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
