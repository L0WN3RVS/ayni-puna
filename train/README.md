# Entrenamiento: de la data oficial al envío final

Los dos notebooks son los mismos que corrimos en Kaggle (con sus salidas guardadas). Solo usan la data oficial de la competencia, con semillas fijas y rutas relativas (buscan `train.npz`, `test.npz`, `static.npz` y `sample_submission.csv` en `/kaggle/input/` o en `data/`).

| Orden | Notebook | Qué hace | Salidas que usa el producto |
|---|---|---|---|
| 1 | `notebook_v3_unets.ipynb` | Valida en las últimas 2 semanas de junio y entrena con toda la data 6 U-Nets (variantes D y G, 3 semillas). | `models/unet_{D,G}_seed{0,1,2}.pt` + `_stats.npz`, `models/config.npz` y `submission.csv` (→ `models/v3/`) |
| 2 | `submission_notebook.ipynb` | Valida en el mismo corte (pliegue A, desde `2024061600`), entrena con toda la data 6 U-Nets nuevas (D_oh_day y G_oh_day, 3 semillas) y el kernel ridge regional x3. Agregando la salida del notebook 1 como input, escribe la mezcla final. | `submission_Uv3new_K3.csv` (**el envío final, score público 0.51212**), `models/unet_*_oh_day_seed*.pt` + `_stats.npz` (→ `models/v5/`) y `val_A_unets.npy` (predicciones fuera de muestra que usa `scripts/evidencia.py`) |

**Mezcla final:** 0.25 · U-Nets v3 + 0.25 · U-Nets v5 + 0.5 · KRR x3, con la humedad recortada entre 0 y 100 %.

En Kaggle corren con GPU T4. Con `QUICK=1` como variable de entorno hacen una corrida corta de prueba.

`app/modelo.py` es una copia fiel de este código para inferencia en CPU o MPS. `scripts/prueba_oro.py` comprueba que reproduce `submission_Uv3new_K3.csv`.
