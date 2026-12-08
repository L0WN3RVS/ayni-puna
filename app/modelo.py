"""
Motor de IA de Ayni Puna: EL MISMO modelo del envío final de Kaggle
("Final v5 UNet hora dia KRR x3", submission_Uv3new_K3.csv, score público 0.51212).

    predicción = 0.25 · promedio de 6 U-Nets v3   (variantes D y G, 3 semillas c/u)
               + 0.25 · promedio de 6 U-Nets v5   (variantes D_oh_day y G_oh_day, 3 semillas c/u)
               + 0.50 · KRR regional x3           (kernel ridge RBF: 3 familias × (6 particiones + global))
    y la humedad relativa se recorta entre 0 y 100 %.

Cada pieza parte de la misma "base": el GFS interpolado (bilineal) a la malla de 3 km
más el sesgo horario GFS→WRF aprendido en el entrenamiento; los modelos predicen la corrección.

El código de las redes, de las entradas y del KRR es copia fiel de los notebooks de Kaggle
(codigo_v3/ y codigo_v5/), adaptado solo para correr en CPU o en MPS (Mac) y con datos nuevos.

Uso:
    import modelo
    modelo.cargar_motor()                  # carga 12 U-Nets y el KRR (la 1.ª vez ajusta el KRR: unos minutos)
    Y = modelo.predecir(X_gfs, tiempos)    # X_gfs (H,17,13,4) RH %, T K, U, V m/s · tiempos 'YYYYMMDDHH' UTC
    Yc = modelo.gfs_crudo(X_gfs, tiempos)  # el GFS sin IA, solo interpolado (para comparar)
"""
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

RAIZ = Path(__file__).resolve().parents[1]
DIR_DATA = RAIZ / "data"
DIR_MODELOS = RAIZ / "models"
DIR_CACHE_KRR = RAIZ / "cache" / "krr_x3"

VARS = ["RH", "T", "U", "V"]
LAGS = [6, 5, 4, 3, 2, 1, 0, -1, -2]        # horas de GFS alrededor de t (negativo = futuro del pronóstico)
HORAS_DIA = (0, 6, 12, 18)                  # "fotos" del GFS del inicio del día (UTC), solo U-Nets v5
BASE = 48
PESO_UV3, PESO_UV5, PESO_KRR = 0.25, 0.25, 0.50
SEMILLAS = (0, 1, 2)
VERSION_KRR = "krr_x3_v1"


def _log(msg):
    print(f"[motor] {msg}", flush=True)


def dispositivo():
    """MPS en Mac con Apple Silicon; si no, CPU. Se puede forzar con AYNI_DISPOSITIVO=cpu."""
    forzado = os.environ.get("AYNI_DISPOSITIVO")
    if forzado:
        return torch.device(forzado)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Datos fijos: relieve, malla y pistas del terreno (idénticos a los notebooks)
# ---------------------------------------------------------------------------
class Estaticos:
    def __init__(self, dev):
        st = np.load(DIR_DATA / "static.npz")
        self.dem = st["dem"].astype(np.float32)
        self.wrf_lats, self.wrf_lons = st["wrf_lats"], st["wrf_lons"]
        self.glat, self.glon = st["gfs_lats"], st["gfs_lons"]
        dem = self.dem

        def box_mean(a, k):
            t = torch.tensor(a, dtype=torch.float32)[None, None]
            t = F.pad(t, (k // 2,) * 4, mode="replicate")
            return F.avg_pool2d(t, k, stride=1)[0, 0].numpy()

        def zs(a):
            return ((a - a.mean()) / (a.std() + 1e-6)).astype(np.float32)

        dzdy, dzdx = np.gradient(dem, 3000.0)
        LATg, LONg = np.meshgrid(self.wrf_lats, self.wrf_lons, indexing="ij")
        self.STATIC = np.stack([zs(dem), zs(dzdx), zs(dzdy), zs(np.hypot(dzdx, dzdy)),
                                zs(dem - box_mean(dem, 5)), zs(dem - box_mean(dem, 11)),
                                zs(dem - box_mean(dem, 21)), zs(LATg), zs(LONg)])
        gy = (LATg - self.glat[0]) / (self.glat[-1] - self.glat[0]) * 2 - 1
        gx = (LONg - self.glon[0]) / (self.glon[-1] - self.glon[0]) * 2 - 1
        self.GRID = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32, device=dev)
        self.STAT = torch.tensor(self.STATIC[None], dtype=torch.float32, device=dev)


# ---------------------------------------------------------------------------
# Arquitectura U-Net (copia de los notebooks; la v3 es la misma red con hora seno/coseno)
# ---------------------------------------------------------------------------
PAD = (0, 5, 0, 2)


def block(ci, co, p=0.0):
    g = 8 if co % 8 == 0 else 1
    L = [nn.Conv2d(ci, co, 3, padding=1), nn.GroupNorm(g, co), nn.GELU(),
         nn.Conv2d(co, co, 3, padding=1), nn.GroupNorm(g, co), nn.GELU()]
    if p > 0:
        L.append(nn.Dropout2d(p))
    return nn.Sequential(*L)


class Up(nn.Module):
    def __init__(self, ci, cs, co, p):
        super().__init__()
        self.conv = block(ci + cs, co, p)

    def forward(self, x, s):
        return self.conv(torch.cat([F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False), s], 1))


class UNet(nn.Module):
    """cin_c: canales gruesos (GFS normalizado); onehot: hora en one-hot (v5) o seno/coseno (v3); glob: contexto global."""

    def __init__(self, cin_c, grid, stat, c=48, w=64, p=0.1, glob=False, onehot=False):
        super().__init__()
        self.onehot = onehot
        nh = 24 if onehot else 2
        self.register_buffer("grid", grid, persistent=False)
        self.register_buffer("stat", stat, persistent=False)
        self.coarse = nn.Sequential(nn.Conv2d(cin_c + nh, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU())
        self.glob = nn.Sequential(nn.Linear(cin_c * 17 * 13 + nh, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 32)) if glob else None
        cin = w + cin_c + nh + 9 + (32 if glob else 0)
        self.e1, self.e2, self.e3, self.e4 = block(cin, c), block(c, 2 * c), block(2 * c, 4 * c, p), block(4 * c, 8 * c, p)
        self.u3, self.u2, self.u1 = Up(8 * c, 4 * c, 4 * c, p), Up(4 * c, 2 * c, 2 * c, 0), Up(2 * c, c, c, 0)
        self.head = nn.Conv2d(c, 4, 1)

    def forward(self, x, h):          # x: (B, C, 17, 13) ya normalizado; h: (B,) hora UTC
        B = x.shape[0]
        if self.onehot:
            hh = F.one_hot(h.long(), 24).float()
        else:
            ang = 2 * np.pi * h.float() / 24
            hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)
        nh = hh.shape[1]
        hm = hh[..., None, None]
        g = self.grid.expand(B, -1, -1, -1)
        parts = [F.grid_sample(self.coarse(torch.cat([x, hm.expand(B, nh, 17, 13)], 1)), g, align_corners=True),
                 F.grid_sample(x, g, align_corners=True), hm.expand(B, nh, 70, 35), self.stat.expand(B, -1, -1, -1)]
        if self.glob is not None:
            parts.append(self.glob(torch.cat([x.reshape(B, -1), hh], 1))[..., None, None].expand(B, 32, 70, 35))
        f = F.pad(torch.cat(parts, 1), PAD, mode="replicate")
        e1 = self.e1(f)
        e2 = self.e2(F.avg_pool2d(e1, 2))
        e3 = self.e3(F.avg_pool2d(e2, 2))
        e4 = self.e4(F.avg_pool2d(e3, 2))
        return self.head(self.u1(self.u2(self.u3(e4, e3), e2), e1))[..., :70, :35].permute(0, 2, 3, 1)


# ---------------------------------------------------------------------------
# Entradas (copia de los notebooks)
# ---------------------------------------------------------------------------
def horas(t):
    return np.array([int(str(k)[-2:]) for k in t])


def ventanas(X, t, lags=LAGS):
    """(n, len(lags), 17, 13, 4): GFS en t - lag. Si falta esa hora, se repite la hora t."""
    ts = pd.to_datetime(np.asarray(t).astype(str), format="%Y%m%d%H")
    pos = {k: i for i, k in enumerate(ts)}
    out = np.empty((len(X), len(lags)) + X.shape[1:], np.float32)
    for i, k in enumerate(ts):
        for j, lag in enumerate(lags):
            idx = pos.get(k - pd.Timedelta(hours=lag), None)
            out[i, j] = X[idx] if idx is not None else X[i]
    return out


def fotos_del_dia(X, t, hours=HORAS_DIA):
    """(n, 4, 17, 13, 4): GFS de las 00, 06, 12 y 18 UTC del mismo día (o la hora más cercana ±3 h)."""
    ts = pd.to_datetime(np.asarray(t).astype(str), format="%Y%m%d%H")
    pos = {k: i for i, k in enumerate(ts)}
    out = np.empty((len(X), len(hours)) + X.shape[1:], np.float32)
    for i, k in enumerate(ts):
        d0 = k.normalize()
        for j, hh in enumerate(hours):
            idx = None
            for dh in (0, 1, -1, 2, -2, 3, -3):
                c = d0 + pd.Timedelta(hours=hh + dh)
                if c.normalize() == d0 and c in pos:
                    idx = pos[c]
                    break
            out[i, j] = X[idx] if idx is not None else X[i]
    return out


def climatologia(Y, t):
    h = horas(t)
    return np.stack([Y[h == k].mean(0) for k in range(24)]).astype(np.float32)


# ---------------------------------------------------------------------------
# Interpolación bilineal del GFS a 3 km (la misma que usan los modelos como base)
# ---------------------------------------------------------------------------
_EST_CPU = None


def interpolar(X, est=None, dev=None):
    """(n, 17, 13, 4) GFS físico -> (n, 70, 35, 4) en la malla WRF (fila 0 = sur), bilineal."""
    global _EST_CPU
    if est is None:
        if _EST_CPU is None:
            _EST_CPU = Estaticos(torch.device("cpu"))
        est, dev = _EST_CPU, torch.device("cpu")
    out = []
    with torch.no_grad():
        for s in range(0, len(X), 256):
            x = torch.tensor(np.asarray(X[s:s + 256], np.float32), device=dev).permute(0, 3, 1, 2)
            out.append(F.grid_sample(x, est.GRID.expand(len(x), -1, -1, -1), align_corners=True)
                       .permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 70, 35, 4), np.float32)


def gfs_crudo(X_gfs, tiempos_utc=None):
    """El GFS sin IA: solo interpolado a 3 km. Sirve para comparar con nuestra IA."""
    return interpolar(np.asarray(X_gfs, np.float32))


# ---------------------------------------------------------------------------
# U-Nets v3 y v5 con sus estadísticas de normalización
# ---------------------------------------------------------------------------
def _cargar_estado(ruta):
    return torch.load(ruta, map_location="cpu", weights_only=True)


class GrupoUNets:
    """Un grupo de U-Nets que se promedian. version='v3' (D, G) o 'v5' (D_oh_day, G_oh_day)."""

    def __init__(self, version, est, dev):
        self.version, self.est, self.dev = version, est, dev
        carpeta = DIR_MODELOS / version
        variantes = ("D", "G") if version == "v3" else ("D_oh_day", "G_oh_day")
        self.modelos = []
        for var in variantes:
            for sd in SEMILLAS:
                nombre = f"unet_{var}_seed{sd}"
                S = dict(np.load(carpeta / f"{nombre}_stats.npz"))
                glob = var.startswith("G")
                if version == "v3":
                    cin_c, onehot = 4 * len(LAGS), False
                else:
                    cin_c, onehot = 4 * (len(LAGS) + len(HORAS_DIA)), True
                m = UNet(cin_c, est.GRID, est.STAT, c=BASE, glob=glob, onehot=onehot)
                m.load_state_dict(_cargar_estado(carpeta / f"{nombre}.pt"), strict=True)
                m.to(dev).eval()
                self.modelos.append((nombre, m, S))

    def _entrada(self, W, D, S):
        if self.version == "v3":
            A = (W - S["mu_x"]) / S["sd_x"]                       # normalización por variable
        else:
            A = (np.concatenate([W, D], 1) - S["mu"]) / S["sd"]    # normalización por rezago y variable
        n, L = A.shape[:2]
        return A.transpose(0, 1, 4, 2, 3).reshape(n, L * 4, 17, 13).astype(np.float32)

    def predecir_cada_una(self, W, D, I, h, bs=64):
        """Lista de predicciones (n, 70, 35, 4), una por U-Net."""
        res = []
        with torch.no_grad():
            for nombre, m, S in self.modelos:
                sdy = S["sd"] if self.version == "v3" else S["sd_y"]
                SD = torch.tensor(sdy, dtype=torch.float32, device=self.dev)
                out = []
                for s in range(0, len(W), bs):
                    x = torch.tensor(self._entrada(W[s:s + bs], None if D is None else D[s:s + bs], S), device=self.dev)
                    hb = torch.tensor(h[s:s + bs], dtype=torch.float32, device=self.dev)
                    o = m(x, hb).float()
                    out.append(I[s:s + bs] + S["bias"][h[s:s + bs]] + (o * SD).cpu().numpy())
                res.append(np.concatenate(out))
        return res

    def predecir(self, W, D, I, h):
        return np.mean(self.predecir_cada_una(W, D, I, h), 0)


# ---------------------------------------------------------------------------
# KRR regional x3 (copia del notebook v5, celda "familia KRR regional x3")
# ---------------------------------------------------------------------------
WLC = [0.5, 0.6, 0.7, 0.85, 1, 1.2, 1.4, 1.2, 1]
PARTS = [(3, 2, 0.5), (5, 2, 0.5), (7, 2, 0.5), (5, 3, 0.5), (7, 3, 0.5), (7, 3, 0.75)]
FAMILIAS = {"mix": (0.7, 0.7, 1.5, 1.5), "bal": (1, 1, 1, 1), "wind": (0.5, 0.5, 2, 2)}
KRR_LAM, KRR_GAM = 0.2, 1.5


def _kernel(a, b, gam):
    d = (a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * a @ b.T
    return torch.exp(-d.clamp_min(0) / (gam * a.shape[1] * 2))


class _Rasgos:
    """feats_sub del notebook: GFS de una ventana regional, normalizado y ponderado, + hora."""

    def __init__(self, Wref, rows=None, cols=None, wvar=(0.7, 0.7, 1.5, 1.5), oh=40.0):
        self.rows, self.cols, self.oh = rows, cols, oh
        Ws = Wref if rows is None else Wref[:, :, rows][:, :, :, cols]
        self.mu, self.sd = Ws.mean((0, 2, 3), keepdims=True), Ws.std((0, 2, 3), keepdims=True)
        self.wv = np.asarray(wvar, np.float32).reshape(1, 1, 1, 1, 4)
        self.wl = np.asarray(WLC, np.float32).reshape(1, -1, 1, 1, 1)

    def __call__(self, W, h):
        Ws = W if self.rows is None else W[:, :, self.rows][:, :, :, self.cols]
        Z = ((Ws - self.mu) / self.sd) * self.wv * self.wl
        return np.concatenate([Z.reshape(len(W), -1),
                               np.stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)], 1) * 10.0,
                               np.eye(24)[h] * self.oh], 1).astype(np.float64)


class KRRx3:
    """
    Ajusta (o lee de la caché en disco) las 3 familias de KRR regional.
    Cada familia = 0.75 · promedio de 6 particiones regionales + 0.25 · KRR global.
    Para predecir con GFS nuevo se guardan los coeficientes alfa de cada bloque (float32).
    """

    def __init__(self, est, Xtr, Ytr, ttr, Itr, mascara=None, carpeta_cache=DIR_CACHE_KRR, huella=""):
        self.est = est
        m = np.ones(len(ttr), bool) if mascara is None else mascara
        self.Wtr = ventanas(Xtr, ttr)[m]
        self.htr = horas(ttr)[m]
        self.bias = climatologia((Ytr - Itr)[m], ttr[m])
        self.carpeta = Path(carpeta_cache)
        self.huella = huella
        self.bloques = self._definir_bloques()
        if not self._leer_cache():
            R = (Ytr - Itr)[m] - self.bias[self.htr]
            self._ajustar(R)

    def _ventana_gfs(self, r0, r1, c0, c1, margin):
        la, lo = self.est.wrf_lats[r0:r1], self.est.wrf_lons[c0:c1]
        g, o = self.est.glat, self.est.glon
        return (np.where((g >= la.min() - margin) & (g <= la.max() + margin))[0],
                np.where((o >= lo.min() - margin) & (o <= lo.max() + margin))[0])

    def _definir_bloques(self):
        """Lista de (familia, partición, r0, r1, c0, c1, rows, cols). Partición 0 = global."""
        bl = []
        for fam in FAMILIAS:
            bl.append((fam, 0, 0, 70, 0, 35, None, None))
            for p, (nr, nc, mg) in enumerate(PARTS, start=1):
                rb = np.linspace(0, 70, nr + 1).astype(int)
                cb = np.linspace(0, 35, nc + 1).astype(int)
                for i in range(nr):
                    for j in range(nc):
                        rows, cols = self._ventana_gfs(rb[i], rb[i + 1], cb[j], cb[j + 1], mg)
                        bl.append((fam, p, rb[i], rb[i + 1], cb[j], cb[j + 1], rows, cols))
        return bl

    def _ruta(self, fam, p):
        return self.carpeta / f"alfa_{fam}_p{p}.npy"

    def _leer_cache(self):
        meta = self.carpeta / "meta.json"
        if not meta.exists():
            return False
        info = json.loads(meta.read_text())
        if info.get("version") != VERSION_KRR or info.get("huella") != self.huella:
            return False
        self.alfa, self.ym = {}, {}
        ym = np.load(self.carpeta / "ym.npz")
        for fam in FAMILIAS:
            for p in range(len(PARTS) + 1):
                self.alfa[(fam, p)] = np.load(self._ruta(fam, p), mmap_mode="r")
                self.ym[(fam, p)] = ym[f"{fam}_p{p}"]
        self._preparar_rasgos()
        return True

    def _preparar_rasgos(self):
        self.rasgos, self.A = [], []
        for (fam, p, r0, r1, c0, c1, rows, cols) in self.bloques:
            f = _Rasgos(self.Wtr, rows, cols, wvar=FAMILIAS[fam])
            self.rasgos.append(f)
            self.A.append(torch.tensor(f(self.Wtr, self.htr), dtype=torch.float64))

    def _ajustar(self, R):
        t0 = time.time()
        torch.set_num_threads(os.cpu_count() or 4)
        self.carpeta.mkdir(parents=True, exist_ok=True)
        self._preparar_rasgos()
        n = len(R)
        alfa = {(fam, p): np.zeros((n, 70, 35, 4), np.float32) for fam in FAMILIAS for p in range(len(PARTS) + 1)}
        ym = {(fam, p): np.zeros((70, 35, 4), np.float32) for fam in FAMILIAS for p in range(len(PARTS) + 1)}
        for k, (fam, p, r0, r1, c0, c1, rows, cols) in enumerate(self.bloques):
            A = self.A[k]
            Kaa = _kernel(A, A, KRR_GAM)
            l = KRR_LAM * Kaa.diagonal().mean()
            Yt = torch.tensor(R[:, r0:r1, c0:c1].reshape(n, -1), dtype=torch.float64)
            m = Yt.mean(0, keepdim=True)
            a = torch.linalg.solve(Kaa + l * torch.eye(n, dtype=torch.float64), Yt - m)
            alfa[(fam, p)][:, r0:r1, c0:c1] = a.numpy().reshape(n, r1 - r0, c1 - c0, 4)
            ym[(fam, p)][r0:r1, c0:c1] = m.numpy().reshape(r1 - r0, c1 - c0, 4)
            if k % 20 == 0:
                _log(f"KRR bloque {k + 1}/{len(self.bloques)} · {time.time() - t0:.0f} s")
        for key, a in alfa.items():
            np.save(self._ruta(*key), a)
        np.savez(self.carpeta / "ym.npz", **{f"{fam}_p{p}": v for (fam, p), v in ym.items()})
        (self.carpeta / "meta.json").write_text(json.dumps(
            {"version": VERSION_KRR, "huella": self.huella, "n_train": int(n), "segundos_ajuste": round(time.time() - t0, 1)}))
        self.alfa = {key: np.load(self._ruta(*key), mmap_mode="r") for key in alfa}
        self.ym = ym
        _log(f"KRR x3 ajustado y guardado en caché en {time.time() - t0:.0f} s")

    def predecir(self, W, I, h):
        """K3 (n, 70, 35, 4) = promedio de las 3 familias."""
        n = len(W)
        b0 = I + self.bias[h]
        sal = {key: np.zeros((n, 70, 35, 4), np.float64) for key in self.alfa}
        for k, (fam, p, r0, r1, c0, c1, rows, cols) in enumerate(self.bloques):
            P = torch.tensor(self.rasgos[k](W, h), dtype=torch.float64)
            Kp = _kernel(P, self.A[k], KRR_GAM)
            a = torch.tensor(np.ascontiguousarray(self.alfa[(fam, p)][:, r0:r1, c0:c1]).reshape(len(self.Wtr), -1),
                             dtype=torch.float64)
            out = (Kp @ a).numpy().reshape(n, r1 - r0, c1 - c0, 4) + self.ym[(fam, p)][r0:r1, c0:c1]
            sal[(fam, p)][:, r0:r1, c0:c1] = out
        fams = []
        for fam in FAMILIAS:
            regs = np.mean([sal[(fam, p)] for p in range(1, len(PARTS) + 1)], 0)
            fams.append(b0 + 0.75 * regs + 0.25 * sal[(fam, 0)])
        return np.mean(fams, 0).astype(np.float32)


# ---------------------------------------------------------------------------
# El motor completo
# ---------------------------------------------------------------------------
def _sha256(ruta, bloque=1 << 22):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        while True:
            b = f.read(bloque)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class Motor:
    def __init__(self, dev=None):
        t0 = time.time()
        self.dev = dev or dispositivo()
        self.est = Estaticos(self.dev)
        self.uv3 = GrupoUNets("v3", self.est, self.dev)
        self.uv5 = GrupoUNets("v5", self.est, self.dev)
        _log(f"12 U-Nets cargadas en {self.dev} · {time.time() - t0:.1f} s")
        tr = np.load(DIR_DATA / "train.npz")
        Xtr, Ytr, ttr = tr["X"].astype(np.float32), tr["Y"].astype(np.float32), tr["times"].astype(str)
        Itr = interpolar(Xtr, self.est, self.dev)
        huella = _sha256(DIR_DATA / "train.npz")[:16]
        t1 = time.time()
        self.krr = KRRx3(self.est, Xtr, Ytr, ttr, Itr, huella=huella)
        self.segundos_carga = time.time() - t0
        _log(f"KRR x3 listo en {time.time() - t1:.1f} s · motor listo en {self.segundos_carga:.1f} s")

    def componentes(self, X_gfs, tiempos_utc):
        """Devuelve (U3, Un, K3, I): U-Nets v3, U-Nets v5, KRR x3 y GFS interpolado, cada uno (n, 70, 35, 4)."""
        X = np.asarray(X_gfs, np.float32)
        t = np.asarray(tiempos_utc).astype(str)
        W = ventanas(X, t)
        D = fotos_del_dia(X, t)
        I = interpolar(X, self.est, self.dev)
        h = horas(t)
        U3 = self.uv3.predecir(W, None, I, h)
        Un = self.uv5.predecir(W, D, I, h)
        K3 = self.krr.predecir(W, I, h)
        return U3, Un, K3, I

    def predecir(self, X_gfs, tiempos_utc):
        U3, Un, K3, _ = self.componentes(X_gfs, tiempos_utc)
        return mezclar(U3, Un, K3)


def mezclar(U3, Un, K3):
    """La mezcla final del envío de Kaggle: 0.25·U3 + 0.25·Un + 0.5·K3, con RH recortada a [0, 100]."""
    P = (PESO_UV3 * U3 + PESO_UV5 * Un + PESO_KRR * K3).astype(np.float32)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


_MOTOR = None


def cargar_motor():
    """Carga (una sola vez por proceso) las 12 U-Nets y el KRR x3."""
    global _MOTOR
    if _MOTOR is None:
        _MOTOR = Motor()
    return _MOTOR


def predecir(X_gfs, tiempos_utc):
    """
    X_gfs: (H, 17, 13, 4) GFS con RH (%), T (K), U, V (m/s), fila 0 = norte.
    tiempos_utc: (H,) 'YYYYMMDDHH' en UTC.
    Devuelve (H, 70, 35, 4) a 3 km, fila 0 = sur, alineado con tiempos_utc.
    """
    return cargar_motor().predecir(X_gfs, tiempos_utc)


def info_pesos():
    """Lista de dicts {archivo, sha256} leída de models/PESOS_SHA256.txt (formato shasum)."""
    ruta = DIR_MODELOS / "PESOS_SHA256.txt"
    if not ruta.exists():
        return []
    filas = []
    for linea in ruta.read_text().splitlines():
        partes = linea.split()
        if len(partes) >= 2 and len(partes[0]) == 64:
            filas.append({"archivo": partes[-1], "sha256": partes[0]})
    return filas
