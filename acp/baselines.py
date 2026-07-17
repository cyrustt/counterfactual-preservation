"""Interpretable feature-selection baselines (subset-returning only).

PCA, LDA, and random projection are explicitly OUT of scope: they return
mixed components, not an original-feature subset, so they cannot express an
actionable counterfactual and are not comparable rho competitors. Every
ranking here is deterministic given a seed, and orders features best -> worst
so that `subset_from_ranking(ranking, m)` gives the top-m subset.
"""

from __future__ import annotations

import numpy as np

from .core import Precomputed


def rank_anova_f(pc: Precomputed) -> list[int]:
    """Univariate ANOVA F-statistic per feature (between/within class variance)."""
    from sklearn.feature_selection import f_classif

    f_stats, _ = f_classif(pc.X, pc.y)
    f_stats = np.nan_to_num(f_stats, nan=0.0)
    order = np.argsort(-f_stats)
    return order.tolist()


def rank_relieff(pc: Precomputed, n_neighbors: int = 10) -> list[int]:
    """ReliefF margin weights using nearest hits (same class) and nearest
    misses (opposite class), from the precomputed full distance matrix. The
    nearest miss is exactly the counterfactual notion this engine targets,
    making this the most-aligned baseline."""
    X, opp, full_sqdist, n, d = pc.X, pc.opp, pc.full_sqdist, pc.n, pc.d

    ranges = X.max(axis=0) - X.min(axis=0)
    ranges[ranges == 0] = 1.0

    same = ~opp
    weights = np.zeros(d)

    for i in range(n):
        same_i = same[i].copy()
        same_i[i] = False
        same_idx = np.where(same_i)[0]
        opp_idx = np.where(opp[i])[0]

        k_same = min(n_neighbors, len(same_idx))
        k_opp = min(n_neighbors, len(opp_idx))

        nearest_same = same_idx[np.argsort(full_sqdist[i, same_idx])[:k_same]] if k_same else np.array([], dtype=int)
        nearest_opp = opp_idx[np.argsort(full_sqdist[i, opp_idx])[:k_opp]] if k_opp else np.array([], dtype=int)

        for j in range(d):
            diff_hit = np.abs(X[i, j] - X[nearest_same, j]).mean() if len(nearest_same) else 0.0
            diff_miss = np.abs(X[i, j] - X[nearest_opp, j]).mean() if len(nearest_opp) else 0.0
            weights[j] += (-diff_hit + diff_miss) / ranges[j]

    weights /= n
    order = np.argsort(-weights)
    return order.tolist()


def rank_variance(pc: Precomputed, on_raw: bool = True) -> list[int]:
    """Top-variance filter on the original (pre-standardization) scale."""
    if on_raw and pc.standardize and pc.scaler:
        X_raw = pc.X * pc.scaler["std"] + pc.scaler["mean"]
    else:
        X_raw = pc.X
    var = X_raw.var(axis=0)
    order = np.argsort(-var)
    return order.tolist()


def rank_mrmr(pc: Precomputed, seed: int = 0) -> list[int]:
    """Minimum-redundancy-maximum-relevance: mutual-information relevance
    (sklearn `mutual_info_classif`) minus mean pairwise |correlation| with
    already-selected features. Explicitly penalizes the redundant-duplicate
    trap (e.g. income / income_copy)."""
    from sklearn.feature_selection import mutual_info_classif

    X, y, d = pc.X, pc.y, pc.d
    relevance = mutual_info_classif(X, y, random_state=seed)

    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.abs(np.corrcoef(X.T))
    corr = np.nan_to_num(corr, nan=0.0)
    if corr.ndim == 0:
        corr = corr.reshape(1, 1)

    selected = [int(np.argmax(relevance))]
    remaining = [j for j in range(d) if j != selected[0]]

    while remaining:
        scores = [relevance[f] - np.mean(corr[f, selected]) for f in remaining]
        best = remaining[int(np.argmax(scores))]
        selected.append(best)
        remaining.remove(best)

    return selected


def rank_l1(pc: Precomputed, seed: int = 0, C: float = 1.0) -> list[int]:
    """L1-penalized logistic regression coefficient magnitudes (embedded selector).

    NOTE (re: CHANGE_SPEC l1 caveat): on sklearn >= 1.8 the `penalty` argument
    is deprecated and a standalone `l1_ratio=1.0` selects a *pure L1* penalty
    (verified: exact-zero coefficients, identical to penalty="elasticnet",
    l1_ratio=1.0, and distinct from L2). On older sklearn the equivalent is
    `penalty="l1", solver="saga"`. This baseline is not in the default active
    set; if re-enabling on an older sklearn, switch to the explicit penalty="l1".
    """
    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(solver="saga", l1_ratio=1.0, C=C, max_iter=5000,
                              random_state=seed)
    clf.fit(pc.X, pc.y)
    coef = np.abs(clf.coef_)
    importance = coef.max(axis=0) if coef.ndim == 2 else np.abs(coef)
    order = np.argsort(-importance)
    return order.tolist()


def subset_from_ranking(ranking: list[int], m: int) -> frozenset:
    """Top-m features from a best-to-worst ranking."""
    return frozenset(ranking[:m])
