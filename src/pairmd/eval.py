"""Canonical evaluation metrics, cluster-bootstrap 95% CIs, and binary/distributional scores.

Always reports PR AUC, ROC AUC, and balanced MCC for binary contact/stability classification,
per-target and global Pearson r / Spearman rho for RMSF and kinetics, pairwise distance JSD,
and physical validity rates (VAL-CA, clashes, bond breaks, blow-ups).
"""

from __future__ import annotations

import numpy as np

from collections.abc import Callable, Sequence
from scipy.spatial.distance import jensenshannon
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score


def balanced_mcc(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> float:
    """Compute class-balanced Matthews Correlation Coefficient (MCC) invariant to class prevalence."""
    y_t = (np.asarray(y_true) > 0.5).astype(np.int64)
    y_p = (np.asarray(y_score) >= threshold).astype(np.int64)
    pos = y_t == 1
    neg = y_t == 0
    if not np.any(pos) or not np.any(neg):
        return 0.0
    tpr = float(np.mean(y_p[pos] == 1))
    fnr = 1.0 - tpr
    tnr = float(np.mean(y_p[neg] == 0))
    fpr = 1.0 - tnr
    denom = np.sqrt((tpr + fpr) * (tpr + fnr) * (tnr + fpr) * (tnr + fnr))
    if denom < 1e-12:
        return 0.0
    return float((tpr * tnr - fpr * fnr) / denom)


def binary_classification_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Always report PR AUC, ROC AUC, and balanced MCC (plus standard MCC)."""
    y_t = (np.asarray(y_true) > 0.5).astype(np.int64)
    y_s = np.asarray(y_score, dtype=np.float64)
    if len(np.unique(y_t)) < 2:
        return {"pr_auc": 0.0, "roc_auc": 0.5, "balanced_mcc": 0.0, "mcc": 0.0}
    return {
        "pr_auc": float(average_precision_score(y_t, y_s)),
        "roc_auc": float(roc_auc_score(y_t, y_s)),
        "balanced_mcc": balanced_mcc(y_t, y_s, threshold=threshold),
        "mcc": float(matthews_corrcoef(y_t, (y_s >= threshold).astype(np.int64))),
    }


def safe_correlations(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute Pearson r, Spearman rho, MAE, and RMSE safely for finite 1D arrays."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    valid = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[valid], yp[valid]
    if len(yt) < 3 or np.std(yt) < 1e-12 or np.std(yp) < 1e-12:
        return {"pearson_r": 0.0, "spearman_rho": 0.0, "mae": float(np.mean(np.abs(yt - yp))) if len(yt) else 0.0, "rmse": float(np.sqrt(np.mean((yt - yp) ** 2))) if len(yt) else 0.0}
    return {
        "pearson_r": float(pearsonr(yt, yp)[0]),
        "spearman_rho": float(spearmanr(yt, yp)[0]),
        "mae": float(np.mean(np.abs(yt - yp))),
        "rmse": float(np.sqrt(np.mean((yt - yp) ** 2))),
    }


def pairwise_distance_jsd(
    pred_traj: np.ndarray,
    ref_traj: np.ndarray,
    bins: int = 40,
    max_dist: float = 40.0,
) -> float:
    """Mean Jensen-Shannon divergence (base 2, in [0, 1]) over non-local pairwise C_alpha distance distributions."""
    p = np.asarray(pred_traj, dtype=np.float32)  # (f1, l, 3)
    r = np.asarray(ref_traj, dtype=np.float32)  # (f2, l, 3)
    l_res = p.shape[1]
    ii, jj = np.triu_indices(l_res, k=4)
    if len(ii) == 0:
        return 0.0
    # Subsample up to 256 pairs deterministically for fast evaluation on long chains.
    if len(ii) > 256:
        step = len(ii) // 256
        ii, jj = ii[::step][:256], jj[::step][:256]
    dp = np.linalg.norm(p[:, ii] - p[:, jj], axis=-1)  # (f1, m)
    dr = np.linalg.norm(r[:, ii] - r[:, jj], axis=-1)  # (f2, m)
    edges = np.linspace(0.0, max_dist, bins + 1)
    jsds: list[float] = []
    for k in range(dp.shape[1]):
        hp, _ = np.histogram(dp[:, k], bins=edges)
        hr, _ = np.histogram(dr[:, k], bins=edges)
        hp = hp.astype(np.float64) + 1e-8
        hr = hr.astype(np.float64) + 1e-8
        hp /= hp.sum()
        hr /= hr.sum()
        jsds.append(float(jensenshannon(hp, hr, base=2.0) ** 2))
    return float(np.mean(jsds))


def cluster_bootstrap_ci(
    values: Sequence[float],
    clusters: Sequence[str],
    *,
    statistic: Callable[[np.ndarray], float] = np.median,
    n_resamples: int = 500,
    seed: int = 42,
) -> dict[str, float]:
    """Compute point estimate and 95% cluster-bootstrap confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    point = float(statistic(arr))
    unique_clusters = sorted(set(clusters))
    if len(unique_clusters) < 2:
        return {"point": point, "ci_low": point, "ci_high": point}

    by_cluster: dict[str, list[float]] = {c: [] for c in unique_clusters}
    for v, c in zip(arr.tolist(), clusters, strict=True):
        by_cluster[c].append(v)

    rng = np.random.default_rng(seed)
    draws = np.empty(n_resamples, dtype=np.float64)
    n_c = len(unique_clusters)
    for b in range(n_resamples):
        chosen = rng.integers(0, n_c, size=n_c)
        sample: list[float] = []
        for idx in chosen.tolist():
            sample.extend(by_cluster[unique_clusters[idx]])
        draws[b] = float(statistic(np.asarray(sample, dtype=np.float64)))

    return {
        "point": point,
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
    }
