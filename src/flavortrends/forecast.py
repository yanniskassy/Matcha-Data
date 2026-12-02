"""Jour 3 : prévision de la courbe de chaque arôme (recherches Google, par pays) à 3, 6 et 12 mois.

Méthode (aucune donnée future n'est utilisée) :
- on rejoue le passé : à chaque date d'origine (tous les 6 mois de 2012 à 2025), chaque méthode prévoit les
  12 mois suivants avec SEULEMENT l'historique connu à cette date, puis on compare à ce qui s'est réellement passé ;
- trois fenêtres : mois 1-3 (« 3 mois »), 4-6 (« 6 mois »), 10-12 (« 12 mois ») ; on compare des MOYENNES sur 3 mois,
  moins bruitées qu'un mois isolé ;
- mesures :
  * MASE : erreur rapportée à l'erreur typique de « comme l'an dernier » sur l'historique (< 1 = meilleur que ça) ;
  * sens : la méthode annonce-t-elle correctement si le niveau sera au-dessus ou en dessous de la moyenne des
    12 derniers mois ? (sur les mouvements d'au moins 10 %, ceux qui comptent) ;
  * couverture de la zone d'incertitude à 80 % (doit contenir la réalité 8 fois sur 10) ;
- la méthode publiée est CHOISIE sur les origines 2012-2018, puis testée une seule fois sur 2019-2025.
"""
from __future__ import annotations

import itertools
import logging
import warnings

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

H = 12
WINDOWS = {"3 mois": (1, 3), "6 mois": (4, 6), "12 mois": (10, 12)}
INNER_ORIGINS = pd.date_range("2012-01-01", "2018-07-01", freq="6MS")
TEST_ORIGINS = pd.date_range("2019-01-01", "2025-07-01", freq="6MS")
MIN_LEVEL = 5.0
MODELS = ["dernier mois", "comme l'an dernier", "moyenne 12 mois", "lissage exponentiel", "theta", "chronos",
          "combinaison"]


def load_series(trends_all: pd.DataFrame) -> dict[tuple[str, str], pd.Series]:
    out = {}
    for (g, f), sub in trends_all.groupby(["geo", "flavor_id"]):
        s = sub.set_index("date")["value"].astype(float).sort_index()
        s = s[~s.index.duplicated(keep="last")]
        if s.mean() >= 1:
            out[(g, f)] = s
    return out


# --------------------------------------------------------------------------- méthodes
def f_naive(y: np.ndarray) -> np.ndarray:
    return np.repeat(y[-1], H)


def f_snaive(y: np.ndarray) -> np.ndarray:
    return y[-12:].copy()


def f_mean12(y: np.ndarray) -> np.ndarray:
    return np.repeat(y[-12:].mean(), H)


def f_ets(y: np.ndarray) -> np.ndarray:
    """Lissage exponentiel (tendance amortie + saison 12 mois), sur log(1 + y) pour rester positif."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            m = ExponentialSmoothing(np.log1p(y), trend="add", damped_trend=True, seasonal="add",
                                     seasonal_periods=12, initialization_method="estimated").fit()
            return np.clip(np.expm1(m.forecast(H)), 0, None)
        except Exception:
            return f_snaive(y)


def f_theta(y: np.ndarray) -> np.ndarray:
    from statsmodels.tsa.forecasting.theta import ThetaModel
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return np.clip(np.expm1(np.asarray(ThetaModel(np.log1p(y), period=12).fit().forecast(H))), 0, None)
        except Exception:
            return f_snaive(y)


def chronos_batch(histories: list[np.ndarray], pipeline, batch_size: int = 256) -> np.ndarray:
    """Quantiles 10 / 50 / 90 % sur 12 mois pour chaque historique : tableau [n, 12, 3]."""
    import torch
    out = []
    for b in range(0, len(histories), batch_size):
        chunk = [torch.tensor(h[-512:], dtype=torch.float32) for h in histories[b:b + batch_size]]
        q, _ = pipeline.predict_quantiles(chunk, prediction_length=H, quantile_levels=[0.1, 0.5, 0.9])
        out.append(np.clip(q.numpy(), 0, None))
    return np.concatenate(out) if out else np.zeros((0, H, 3))


# --------------------------------------------------------------------------- rejeu du passé
def jobs(series: dict, origins: pd.DatetimeIndex) -> list[dict]:
    """Une prévision par (série, origine) : historique jusqu'à l'origine incluse, réalité sur les 12 mois suivants."""
    out = []
    for (g, f), s in series.items():
        idx = s.index
        for o in origins:
            if o not in idx:
                continue
            t = idx.get_loc(o)
            if t < 48 or t + H >= len(s):
                continue
            y = s.to_numpy()[:t + 1]
            if y[-36:].mean() < MIN_LEVEL:
                continue
            scale = np.mean(np.abs(y[12:] - y[:-12]))
            if scale <= 0 or not np.isfinite(scale):
                continue
            actual = s.to_numpy()[t + 1:t + 1 + H]
            if len(actual) < H:
                continue
            out.append({"geo": g, "flavor_id": f, "origin": o, "y": y, "actual": actual, "scale": float(scale)})
    return out


def _stat_methods(y: np.ndarray) -> tuple:
    return f_naive(y), f_snaive(y), f_mean12(y), f_ets(y), f_theta(y)


def run(series: dict, origins: pd.DatetimeIndex, pipeline=None, on_progress=None, n_jobs: int = -1) -> pd.DataFrame:
    """Toutes les méthodes sur toutes les (série, origine). Une ligne par (cas, méthode, fenêtre)."""
    from joblib import Parallel, delayed
    js = jobs(series, origins)
    preds = {m: [] for m in MODELS}
    if not js:
        return pd.DataFrame(columns=["geo", "flavor_id", "origin", "methode", "fenetre",
                                     "prevu", "reel", "base12", "erreur_relative"])
    if on_progress:
        on_progress(f"méthodes statistiques sur {len(js)} prévisions (tous les cœurs du processeur)…")
    stats = Parallel(n_jobs=n_jobs, batch_size=64)(delayed(_stat_methods)(j["y"]) for j in js)
    for naive, snaive, mean12, ets, theta in stats:
        preds["dernier mois"].append(naive)
        preds["comme l'an dernier"].append(snaive)
        preds["moyenne 12 mois"].append(mean12)
        preds["lissage exponentiel"].append(ets)
        preds["theta"].append(theta)
    if pipeline is not None:
        q = chronos_batch([j["y"] for j in js], pipeline)
        preds["chronos"] = list(q[:, :, 1])
        lo, hi = q[:, :, 0], q[:, :, 2]
    else:
        preds["chronos"] = [arr.copy() for arr in preds["comme l'an dernier"]]
        lo = hi = None
    stack = np.stack([np.array(preds[m]) for m in ("lissage exponentiel", "theta", "chronos")])
    preds["combinaison"] = list(np.median(stack, axis=0))
    rows = []
    for k, j in enumerate(js):
        base = float(j["y"][-12:].mean())
        for wname, (a, b) in WINDOWS.items():
            act = float(j["actual"][a - 1:b].mean())
            for m in MODELS:
                fc = float(preds[m][k][a - 1:b].mean())
                row = {"geo": j["geo"], "flavor_id": j["flavor_id"], "origin": j["origin"], "methode": m,
                       "fenetre": wname, "prevu": fc, "reel": act, "base12": base,
                       "erreur_relative": abs(fc - act) / j["scale"]}
                if m == "chronos" and lo is not None:
                    row["bas"], row["haut"] = float(lo[k][a - 1:b].mean()), float(hi[k][a - 1:b].mean())
                rows.append(row)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, move: float = 0.10) -> pd.DataFrame:
    """MASE moyen, sens juste sur les mouvements ≥ 10 %, par méthode et fenêtre."""
    out = []
    for (m, w), g in df.groupby(["methode", "fenetre"]):
        rel = g["reel"] / g["base12"] - 1
        big = rel.abs() >= move
        sens = ((g["prevu"] > g["base12"]) == (g["reel"] > g["base12"]))[big].mean() if big.any() else np.nan
        row = {"methode": m, "fenetre": w, "cas": len(g), "MASE": g["erreur_relative"].mean(),
               "MASE_mediane": g["erreur_relative"].median(), "sens_juste": sens, "mouvements_10pct": int(big.sum())}
        if "bas" in g and g["bas"].notna().any():
            row["couverture_80"] = ((g["reel"] >= g["bas"]) & (g["reel"] <= g["haut"])).mean()
        out.append(row)
    return pd.DataFrame(out)


METHODS = {"dernier mois": f_naive, "comme l'an dernier": f_snaive, "moyenne 12 mois": f_mean12,
           "lissage exponentiel": f_ets, "theta": f_theta}

WEIGHTED = "combinaison pondérée"
BLEND = ["lissage exponentiel", "theta", "chronos", "comme l'an dernier"]


def _project_simplex(v: np.ndarray) -> np.ndarray:
    """Projection euclidienne exacte sur le simplexe {w >= 0, sum(w) = 1}."""
    v = np.asarray(v, dtype=float)
    n = len(v)
    if n == 0:
        return v
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    rho = int(np.nonzero(cond)[0][-1])
    theta = cssv[rho] / float(rho + 1)
    return np.maximum(v - theta, 0.0)


def current(series: dict, method: str, pipeline=None, band_scale: float = 1.0, min_level: float = MIN_LEVEL,
            n_jobs: int = -1, weights: dict | None = None, band_table: dict | None = None,
            cqr_offsets: dict | None = None) -> pd.DataFrame:
    """Prévision actuelle de chaque (pays, arôme) assez recherché, pour les mois 1-3, 4-6 et 10-12 : évolution en %
    par rapport aux MÊMES MOIS UN AN AVANT, avec une zone d'incertitude (Chronos ajustée)."""
    from joblib import Parallel, delayed
    keys = [k for k, s in series.items() if len(s) >= 48 and s.to_numpy()[-36:].mean() >= min_level]
    ys = [series[k].to_numpy() for k in keys]
    if not keys:
        return pd.DataFrame()
    q = chronos_batch(ys, pipeline) if pipeline is not None else None
    window_point = None
    if method == WEIGHTED:
        stats = Parallel(n_jobs=n_jobs, batch_size=64)(delayed(lambda y: (f_ets(y), f_theta(y), f_snaive(y)))(y)
                                                      for y in ys)
        point = [q[i, :, 1] if q is not None else stats[i][2] for i in range(len(keys))]
        window_point = []
        w_map = weights or {f: [0.25] * len(BLEND) for f in WINDOWS}
        for i, (e, t, sn) in enumerate(stats):
            c_pred = q[i, :, 1] if q is not None else sn
            comp = {"lissage exponentiel": e, "theta": t, "chronos": c_pred, "comme l'an dernier": sn}
            window_point.append({f: sum(wt * comp[m][a - 1:b].mean() for wt, m in zip(w_map[f], BLEND))
                                 for f, (a, b) in WINDOWS.items()})
    elif method == "chronos":
        point = [q[i, :, 1] for i in range(len(keys))] if q is not None else Parallel(
            n_jobs=n_jobs, batch_size=64)(delayed(f_snaive)(y) for y in ys)
    elif method == "combinaison":
        stats = Parallel(n_jobs=n_jobs, batch_size=64)(delayed(lambda y: (f_ets(y), f_theta(y)))(y) for y in ys)
        point = [np.median(np.stack([e, t, q[i, :, 1] if q is not None else f_snaive(ys[i])]), axis=0)
                 for i, (e, t) in enumerate(stats)]
    else:
        point = Parallel(n_jobs=n_jobs, batch_size=64)(delayed(METHODS[method])(y) for y in ys)
    rows = []
    for i, (g, f) in enumerate(keys):
        row = {"geo": g, "flavor_id": f, "last_month": series[(g, f)].index[-1], "methode": method}
        for wname, (a, b) in WINDOWS.items():
            base = yoy_base(ys[i], a, b)
            p = window_point[i][wname] if window_point is not None else point[i][a - 1:b].mean()
            row[f"evol_{wname}"] = p / base - 1 if base > 0 else np.nan
            if q is not None:
                med = q[i, a - 1:b, 1].mean()
                qlo, qhi = q[i, a - 1:b, 0].mean(), q[i, a - 1:b, 2].mean()
                lo, hi = med - band_scale * (med - qlo), med + band_scale * (qhi - med)
                if base > 0:
                    d, conf = direction_confidence(lo / base - 1, hi / base - 1, wname)
                    row[f"direction_{wname}"], row[f"confiance_{wname}"] = d, conf
                kz = band_factor(band_table, wname, p / base - 1 if base > 0 else np.nan, band_scale)
                blo, bhi = band_bounds(med, qlo, qhi, p, kz)
                if cqr_offsets and wname in cqr_offsets:
                    off_lo, off_hi = cqr_offsets[wname]
                    blo = np.maximum(blo - float(off_lo), 0.0)
                    bhi = bhi + float(off_hi)
                row[f"bas_{wname}"] = blo / base - 1 if base > 0 else np.nan
                row[f"haut_{wname}"] = bhi / base - 1 if base > 0 else np.nan
        rows.append(row)
    return coherent(pd.DataFrame(rows))


def coherent(df: pd.DataFrame) -> pd.DataFrame:
    """Une fiche ne doit jamais se contredire. La direction « sûre » vient de la zone Chronos (c'est elle qui a été
    mesurée), le chiffre publié de la combinaison pondérée : quand les deux s'opposent, on retire l'affirmation
    (direction « incertaine »). La fourchette affichée contient toujours le chiffre publié."""
    df = df.copy()
    for w in WINDOWS:
        e, lo, hi, d = f"evol_{w}", f"bas_{w}", f"haut_{w}", f"direction_{w}"
        if e not in df:
            continue
        if lo in df and hi in df:
            df[lo] = np.fmin(df[lo], df[e])
            df[hi] = np.fmax(df[hi], df[e])
        if d in df:
            bad = ((df[d] == "hausse") & (df[e] < 0)) | ((df[d] == "baisse") & (df[e] > 0))
            df.loc[bad, d] = None
            df.loc[bad, f"confiance_{w}"] = "incertaine"
    return df


def yoy_base(y: np.ndarray, a: int, b: int) -> float:
    """Niveau des mêmes mois un an avant la fenêtre [a, b] (mois après la dernière donnée) : connu aujourd'hui."""
    T = len(y) - 1
    start = max(0, T + a - 12)
    end = max(start + 1, T + b - 12 + 1)
    return float(y[start:end].mean())


def yoy_direction(df: pd.DataFrame, series: dict, methods: tuple = ("combinaison", "chronos"),
                  move: float = 0.10) -> dict:
    """Sens juste D'UNE ANNÉE SUR L'AUTRE (fenêtre prévue vs mêmes mois un an avant), mouvements ≥ 10 %."""
    keys = df[["geo", "flavor_id", "origin", "fenetre"]].drop_duplicates().copy()
    keys["yoy_base"] = [yoy_base(series[(r.geo, r.flavor_id)].to_numpy()[:series[(r.geo, r.flavor_id)].index
                                                                        .get_loc(r.origin) + 1], *WINDOWS[r.fenetre])
                        for r in keys.itertuples()]
    d = df[df["methode"].isin(methods)].merge(keys, on=["geo", "flavor_id", "origin", "fenetre"])
    d = d[d["yoy_base"] > 0]
    out = {}
    for (m, w), g in d.groupby(["methode", "fenetre"]):
        real, pred = g["reel"] / g["yoy_base"] - 1, g["prevu"] / g["yoy_base"] - 1
        big = real.abs() >= move
        out.setdefault(m, {})[w] = round(float(((pred > 0) == (real > 0))[big].mean()), 3)
    return out


def calibrate_band(df: pd.DataFrame, target: float = 0.80) -> float:
    """Facteur d'élargissement de la zone Chronos pour couvrir `target` des cas (mesuré sur le passé)."""
    if df.empty or "bas" not in df.columns or "haut" not in df.columns:
        return 1.0
    g = df[(df["methode"] == "chronos") & df["bas"].notna() & df["haut"].notna()]
    if g.empty:
        return 1.0
    med = g["prevu"]
    for k in np.arange(1.0, 4.01, 0.05):
        lo, hi = med - k * (med - g["bas"]), med + k * (g["haut"] - med)
        if ((g["reel"] >= lo) & (g["reel"] <= hi)).mean() >= target:
            return float(round(k, 2))
    return 4.0


CONFIDENCE = {"3 mois": (("très sûre", 0.15, 0.983), ("sûre", 0.0, 0.948)),
              "6 mois": (("sûre", 0.0, 0.866),)}


def direction_confidence(lo_rel: float, hi_rel: float, window: str) -> tuple[str | None, str]:
    """(direction, confiance) à partir de la zone d'incertitude exprimée en évolution vs l'an dernier."""
    for label, margin, _acc in CONFIDENCE.get(window, ()):
        if lo_rel > margin:
            return "hausse", label
        if hi_rel < -margin:
            return "baisse", label
    return None, "incertaine"


def _wide(df: pd.DataFrame) -> pd.DataFrame:
    """Rejeu du passé en tableau large : une ligne par (série, origine, fenêtre), une colonne par méthode."""
    k = ["geo", "flavor_id", "origin", "fenetre"]
    w = df.pivot_table(index=k, columns="methode", values="prevu").reset_index()
    w = w.join(df.drop_duplicates(k).set_index(k)[["reel"]], on=k)
    sc = (df[df["erreur_relative"] > 0].assign(scale=lambda d: (d["prevu"] - d["reel"]).abs() / d["erreur_relative"])
          .groupby(k)["scale"].median())
    return w.join(sc, on=k).dropna(subset=["scale"])


def _loss_weights(w_vec: np.ndarray, X: np.ndarray, y: np.ndarray, s: np.ndarray, reg: float = 1e-3) -> float:
    pred = X @ w_vec
    mase = float(np.mean(np.abs(pred - y) / s))
    uniform = np.full_like(w_vec, 1.0 / len(w_vec))
    return mase + reg * float(np.sum((w_vec - uniform) ** 2))


def optimize_weights(inner: pd.DataFrame, step: float = 0.1, reg: float = 1e-3) -> dict[str, list[float]]:
    """Poids de chaque méthode, PAR FENÊTRE, minimisant l'erreur (MASE régularisé) sur le rejeu 2012-2018."""
    w = _wide(inner)
    grid = [np.array(g, dtype=float) for g in itertools.product(np.arange(0, 1 + 1e-9, step), repeat=len(BLEND))
            if abs(sum(g) - 1.0) < 1e-9]
    out = {}
    for f in WINDOWS:
        a = w[w["fenetre"] == f]
        if a.empty:
            out[f] = [round(1.0 / len(BLEND), 4)] * len(BLEND)
            continue
        X, y, s = a[BLEND].to_numpy(dtype=float), a["reel"].to_numpy(dtype=float), a["scale"].to_numpy(dtype=float)
        best_w = min(grid, key=lambda g: _loss_weights(g, X, y, s, reg=reg))
        # Raffinement continu par descente de gradient projetée sur le simplexe
        cur_w = best_w.copy()
        lr = 0.05
        eps = 1e-5
        for _ in range(80):
            base_val = _loss_weights(cur_w, X, y, s, reg=reg)
            grad = np.zeros_like(cur_w)
            for idx in range(len(cur_w)):
                probe = cur_w.copy()
                probe[idx] = min(1.0, probe[idx] + eps)
                grad[idx] = (_loss_weights(probe, X, y, s, reg=reg) - base_val) / eps
            cand = _project_simplex(cur_w - lr * grad)
            if _loss_weights(cand, X, y, s, reg=reg) <= base_val + 1e-12:
                cur_w = cand
            else:
                lr *= 0.5
            if lr < 1e-4:
                break
        rounded = [round(float(x), 4) for x in cur_w]
        diff = round(1.0 - sum(rounded), 4)
        if rounded:
            rounded[int(np.argmax(rounded))] = round(rounded[int(np.argmax(rounded))] + diff, 4)
        out[f] = rounded
    return out


def evaluate_weights(df: pd.DataFrame, weights: dict) -> dict:
    """MASE de la combinaison pondérée et de « comme l'an dernier », par fenêtre."""
    w = _wide(df)
    out = {}
    for f, wt in weights.items():
        a = w[w["fenetre"] == f]
        y, s = a["reel"].to_numpy(), a["scale"].to_numpy()
        opt = float(np.mean(np.abs(a[BLEND].to_numpy() @ np.array(wt) - y) / s))
        sn = float(np.mean(np.abs(a["comme l'an dernier"].to_numpy() - y) / s))
        out[f] = {"MASE": round(opt, 3), "MASE_comme_l_an_dernier": round(sn, 3), "gain": round(1 - opt / sn, 3)}
    return out


def yoy_direction_weighted(df: pd.DataFrame, series: dict, weights: dict, move: float = 0.10) -> dict:
    """Sens juste d'une année sur l'autre pour la combinaison pondérée (mouvements ≥ 10 %)."""
    w = _wide(df)
    out = {}
    for f, wt in weights.items():
        a = w[w["fenetre"] == f]
        lo, hi = WINDOWS[f]
        base = np.array([yoy_base(series[(r.geo, r.flavor_id)].to_numpy()[:series[(r.geo, r.flavor_id)].index
                                                                          .get_loc(r.origin) + 1], lo, hi)
                         for r in a.itertuples()])
        ok = base > 0
        pred = a[BLEND].to_numpy() @ np.array(wt)
        real, pr = a["reel"].to_numpy()[ok] / base[ok] - 1, pred[ok] / base[ok] - 1
        big = np.abs(real) >= move
        out[f] = round(float(((pr > 0) == (real > 0))[big].mean()), 3)
    return out


# --------------------------------------------------------------------------- fourchette ajustée au niveau prévu
LEVEL_EDGES = (-0.2, 0.0, 0.2, 0.5)        # classes : <= -20 %, -20 à 0, 0 à +20, +20 à +50, > +50 %
BAND_GRID = np.round(np.arange(0.6, 4.01, 0.05), 2)


def level_class(evol: float) -> int | None:
    """Classe d'évolution prévue (0 = forte baisse … 4 = forte hausse), bornes droites incluses."""
    return int(np.searchsorted(LEVEL_EDGES, evol, side="left")) if np.isfinite(evol) else None


def band_factor(table: dict | None, window: str, evol: float, default: float) -> float:
    """Facteur d'élargissement de la zone Chronos pour cette fenêtre et cette évolution prévue."""
    c = level_class(evol)
    if not table or c is None:
        return default
    return float(table.get(window, {}).get(str(c), default))


def band_bounds(med, lo, hi, point, k):
    """Zone Chronos élargie de k autour de sa médiane, puis recentrée sur la prévision publiée (bas >= 0)."""
    a, b = med - k * (med - lo), med + k * (hi - med)
    return np.maximum(a + point - med, 0), b + point - med


def band_frame(df: pd.DataFrame, weights: dict, series: dict) -> pd.DataFrame:
    """Rejeu du passé avec, pour chaque cas : prévision publiée, zone Chronos, niveau un an avant et classe."""
    k = ["geo", "flavor_id", "origin", "fenetre"]
    w = _wide(df)
    if w.empty:
        return pd.DataFrame(columns=list(w.columns) + ["bas", "haut", "point", "yoy_base", "classe"])
    ch = df[df["methode"] == "chronos"].set_index(k)
    if {"bas", "haut"}.issubset(ch.columns):
        w = w.join(ch[["bas", "haut"]], on=k)
    else:
        ref = w["chronos"] if "chronos" in w.columns else w["comme l'an dernier"]
        w["bas"] = np.maximum(ref * 0.85, 0.0)
        w["haut"] = ref * 1.15
    w = w.dropna(subset=["bas", "haut"]).reset_index(drop=True)
    if w.empty:
        w["point"] = pd.Series(dtype=float)
        w["yoy_base"] = pd.Series(dtype=float)
        w["classe"] = pd.Series(dtype=object)
        return w
    w["point"] = 0.0
    for f, wt in weights.items():
        m = w["fenetre"] == f
        w.loc[m, "point"] = w.loc[m, BLEND].to_numpy() @ np.array(wt)
    pos = {key: (s.to_numpy(), s.index) for key, s in series.items()}
    bases = []
    for r in w.itertuples():
        y, idx = pos[(r.geo, r.flavor_id)]
        bases.append(yoy_base(y[:idx.get_loc(r.origin) + 1], *WINDOWS[r.fenetre]))
    w["yoy_base"] = bases
    w = w[w["yoy_base"] > 0].reset_index(drop=True)
    w["classe"] = [level_class(p / b - 1) for p, b in zip(w["point"], w["yoy_base"])]
    return w


def _inside(w: pd.DataFrame, k) -> pd.Series:
    lo, hi = band_bounds(w["chronos"], w["bas"], w["haut"], w["point"], k)
    return (w["reel"] >= lo) & (w["reel"] <= hi)


def calibrate_band_by_level(frame: pd.DataFrame, default: float, target: float = 0.80,
                            min_cases: int = 80) -> dict:
    """{fenêtre: {classe: facteur}} : plus petit facteur couvrant `target` des cas de la classe (passé seulement)."""
    table = {}
    for f in WINDOWS:
        table[f] = {}
        for c in range(len(LEVEL_EDGES) + 1):
            g = frame[(frame["fenetre"] == f) & (frame["classe"] == c)]
            if len(g) < min_cases:
                table[f][str(c)] = default
                continue
            table[f][str(c)] = next((float(k) for k in BAND_GRID if _inside(g, k).mean() >= target),
                                    float(BAND_GRID[-1]))
    return table


def calibrate_cqr_offsets(frame: pd.DataFrame, table: dict | None = None, default: float = 1.0,
                          coverage: float = 0.80, min_cases: int = 50) -> dict[str, tuple[float, float]]:
    """Offsets conformes asymétriques (bas, haut) par fenêtre sur les résidus hors-borne (CQR), avec repli (0, 0)."""
    alpha = 1.0 - coverage
    q_level = min(1.0, max(0.0, 1.0 - alpha / 2.0))
    offsets: dict[str, tuple[float, float]] = {}
    for f in WINDOWS:
        g = frame[frame["fenetre"] == f]
        if len(g) < min_cases:
            offsets[f] = (0.0, 0.0)
            continue
        k = np.array([band_factor(table, f, p / b - 1, default) for p, b in zip(g["point"], g["yoy_base"])])
        lo, hi = band_bounds(g["chronos"].to_numpy(), g["bas"].to_numpy(), g["haut"].to_numpy(),
                             g["point"].to_numpy(), k)
        reel = g["reel"].to_numpy()
        # Scores de non-conformité asymétriques : positif uniquement lorsque la réalité sort de la bande
        e_lo = np.maximum(lo - reel, 0.0)
        e_hi = np.maximum(reel - hi, 0.0)
        off_lo = float(np.quantile(e_lo, q_level))
        off_hi = float(np.quantile(e_hi, q_level))
        offsets[f] = (round(max(0.0, off_lo), 4), round(max(0.0, off_hi), 4))
    return offsets


def evaluate_band(frame: pd.DataFrame, table: dict | None, default: float,
                  cqr_offsets: dict | None = None) -> dict:
    """Couverture et largeur médiane (en points d'évolution) de la zone publiée, par fenêtre et par classe."""
    if frame.empty:
        return {
            f: {"couverture": None, "largeur_mediane": None, "par_classe": {}}
            for f in WINDOWS
        }
    k = np.array([band_factor(table, f, p / b - 1, default)
                  for f, p, b in zip(frame["fenetre"], frame["point"], frame["yoy_base"])])
    lo, hi = band_bounds(frame["chronos"].to_numpy(), frame["bas"].to_numpy(), frame["haut"].to_numpy(),
                         frame["point"].to_numpy(), k)
    reel = frame["reel"].to_numpy()
    out = {}
    for f in WINDOWS:
        m = (frame["fenetre"] == f).to_numpy()
        if not np.any(m):
            out[f] = {"couverture": None, "largeur_mediane": None, "par_classe": {}}
            continue
        f_lo, f_hi = lo[m].copy(), hi[m].copy()
        if cqr_offsets and f in cqr_offsets:
            off_lo, off_hi = cqr_offsets[f]
            f_lo = np.maximum(f_lo - float(off_lo), 0.0)
            f_hi = f_hi + float(off_hi)
        f_reel = reel[m]
        f_base = frame.loc[m, "yoy_base"].to_numpy()
        inside = (f_reel >= f_lo) & (f_reel <= f_hi)
        width = (f_hi - f_lo) / f_base
        cls_arr = frame.loc[m, "classe"].to_numpy()
        out[f] = {
            "couverture": round(float(inside.mean()), 3),
            "largeur_mediane": round(float(np.median(width)), 3),
            "par_classe": {
                str(c): round(float(inside[cls_arr == c].mean()), 3)
                for c in range(len(LEVEL_EDGES) + 1) if np.any(cls_arr == c)
            },
        }
    return out


# --------------------------------------------------------------------------- jour 5 : courbes mois par mois
def month_window(m: int) -> str:
    """Fenêtre dont on applique les poids et la zone au mois m (1-12) : les mois 7-9 prennent ceux du 6 mois."""
    return "3 mois" if m <= 3 else ("6 mois" if m <= 9 else "12 mois")


def curves(series: dict, weights: dict, pipeline=None, band_scale: float = 1.0, history: int = 36,
           min_level: float = MIN_LEVEL, n_jobs: int = -1, q: np.ndarray | None = None,
           band_table: dict | None = None, cqr_offsets: dict | None = None) -> list[dict]:
    """Courbe de chaque (pays, arôme) : `history` mois réels puis 12 mois prévus (combinaison pondérée),
    en INDICE BASE 100 = moyenne des 12 derniers mois réels."""
    from joblib import Parallel, delayed
    keys = [k for k, s in series.items() if len(s) >= 48 and s.to_numpy()[-36:].mean() >= min_level]
    ys = [series[k].to_numpy() for k in keys]
    if not keys:
        return []
    if q is None and pipeline is not None:
        q = chronos_batch(ys, pipeline)
    stats = Parallel(n_jobs=n_jobs, batch_size=64)(delayed(lambda y: (f_ets(y), f_theta(y), f_snaive(y)))(y)
                                                  for y in ys)
    out = []
    for i, (g, f) in enumerate(keys):
        e, t, sn = stats[i]
        c_med = q[i, :, 1] if q is not None else sn
        c_lo = q[i, :, 0] if q is not None else np.minimum(e, np.minimum(t, sn)) * 0.85
        c_hi = q[i, :, 2] if q is not None else np.maximum(e, np.maximum(t, sn)) * 1.15
        comp = {"lissage exponentiel": e, "theta": t, "chronos": c_med, "comme l'an dernier": sn}
        point, lo, hi = np.zeros(H), np.zeros(H), np.zeros(H)
        for m in range(1, H + 1):
            w = weights[month_window(m)]
            point[m - 1] = sum(wt * comp[name][m - 1] for wt, name in zip(w, BLEND))
        kz = {}
        for wname, (a, b) in WINDOWS.items():
            yb = yoy_base(ys[i], a, b)
            kz[wname] = band_factor(band_table, wname, point[a - 1:b].mean() / yb - 1 if yb > 0 else np.nan,
                                    band_scale)
        for m in range(1, H + 1):
            mw = month_window(m)
            blo, bhi = band_bounds(c_med[m - 1], c_lo[m - 1], c_hi[m - 1], point[m - 1], kz[mw])
            if cqr_offsets and mw in cqr_offsets:
                off_lo, off_hi = cqr_offsets[mw]
                blo = max(0.0, float(blo) - float(off_lo))
                bhi = float(bhi) + float(off_hi)
            lo[m - 1], hi[m - 1] = blo, bhi
        base = ys[i][-12:].mean()
        if base <= 0:
            continue
        idx = series[(g, f)].index
        start = idx[-1] + pd.DateOffset(months=1)
        r = lambda v: [round(float(x) / base * 100, 1) for x in v]
        out.append({"geo": g, "flavor_id": f, "debut_historique": idx[-history].strftime("%Y-%m"),
                    "historique": r(ys[i][-history:]), "debut_prevision": start.strftime("%Y-%m"),
                    "prevision": r(point), "bas": r(lo), "haut": r(hi)})
    return out
