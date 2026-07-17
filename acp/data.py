"""Synthetic generators and real-dataset loaders for ACP experiments.

Every generator/loader returns (X, y, feature_names, meta) where `meta` is a
dict recording any planted ground truth (e.g. the minimal preserving subset
S*, informative feature indices, etc.) where applicable. All generators are
deterministic given `seed`.
"""

from __future__ import annotations

import numpy as np

from .core import standardize as _standardize  # re-export for reuse

__all__ = [
    "standardize",
    "make_loan_toy",
    "make_planted_subset",
    "make_nonmonotone",
    "make_exact_size_nonmonotone",
    "make_correlated_signal",
    "load_iris",
    "load_wine",
    "load_breast_cancer",
    "load_pima",
]


def standardize(X: np.ndarray):
    return _standardize(X)


def make_loan_toy(n: int = 160, seed: int = 0):
    """Interpretable reference dataset.

    Features: income, debt_ratio (informative -- label depends only on
    these), savings (correlated with income), income_copy (near-duplicate of
    income), region_code (constant), age (weak signal), noise_a, noise_b
    (pure noise).
    """
    rng = np.random.default_rng(seed)

    income = rng.normal(50_000, 15_000, n)
    debt_ratio = rng.uniform(0.0, 1.0, n)
    savings = 0.3 * income + rng.normal(0, 2_000, n)
    income_copy = income + rng.normal(0, 100, n)
    region_code = np.full(n, 3.0)
    age = rng.integers(18, 70, n).astype(float)
    noise_a = rng.normal(0, 1, n)
    noise_b = rng.normal(0, 1, n)

    income_z = (income - income.mean()) / income.std()
    debt_z = (debt_ratio - debt_ratio.mean()) / debt_ratio.std()
    score = income_z - debt_z
    y = (score > 0).astype(int)

    X = np.column_stack([income, debt_ratio, savings, income_copy, region_code, age, noise_a, noise_b])
    feature_names = ["income", "debt_ratio", "savings", "income_copy", "region_code", "age", "noise_a", "noise_b"]
    meta = {
        "informative": ["income", "debt_ratio"],
        "S_star": frozenset([0, 1]),
        "correlated": ["savings"],
        "near_duplicate": ["income_copy"],
        "constant": ["region_code"],
        "weak": ["age"],
        "noise": ["noise_a", "noise_b"],
    }
    return X, y, feature_names, meta


def make_planted_subset(n: int, d: int, m_informative: int, noise: float = 0.0, seed: int = 0):
    """Synthetic dataset with a known minimal preserving subset S* = first
    `m_informative` features. `noise` is the label-flip probability,
    controlling how cleanly the informative features separate the classes.
    """
    if m_informative > d:
        raise ValueError("m_informative cannot exceed d")
    rng = np.random.default_rng(seed)

    X = rng.normal(0, 1, size=(n, d))
    signal = X[:, :m_informative].sum(axis=1)
    y = (signal > 0).astype(int)

    if noise > 0:
        flip = rng.random(n) < noise
        y = np.where(flip, 1 - y, y)

    feature_names = [f"x{j}" for j in range(d)]
    meta = {
        "S_star": frozenset(range(m_informative)),
        "m_informative": m_informative,
        "noise": noise,
    }
    return X, y, feature_names, meta


def make_nonmonotone(depth: int, seed: int = 0):
    """Constructs a small dataset whose per-feature gaps (for one query)
    alternate in sign with decreasing magnitude, forcing the running gap-sum
    to flip sign repeatedly as features are removed one at a time. This
    stresses beam width (Proposition 2: rho(S) is not monotone in S).

    Layout (query index 0, label 0):
      - point 1 (label 1) is the full-space counterfactual c_full[0]
      - point 2 (label 1) is the competitor whose gaps vs point 1 follow the
        alternating sequence delta_j = (-1)^j * (depth - j + 1), j=0..depth-1
      - points 3,4,5 are far away in every dimension and never compete
    """
    if depth < 1:
        raise ValueError("depth must be >= 1")
    rng = np.random.default_rng(seed)

    d = depth + 2  # depth "active" dims + 2 padding dims
    n = 6
    eps = 0.1

    X = np.zeros((n, d))
    # query (0) is label 0; BOTH the designed counterfactual (point 1) and the
    # competitor (point 2) must be opposite-label (1) so the competitor is
    # actually in O_query and can take over the projected argmin. Fillers 3-5
    # are far away, so their labels are immaterial.
    y = np.array([0, 1, 1, 1, 0, 1])

    deltas = np.array([(-1) ** j * (depth - j + 1) for j in range(depth)], dtype=float)

    for j, delta in enumerate(deltas):
        if delta >= 0:
            X[1, j] = 0.0
            X[2, j] = np.sqrt(delta)
        else:
            X[1, j] = np.sqrt(-delta)
            X[2, j] = 0.0

    # padding dims: small nonzero distance from query to point 1 so D(0,c)>0
    X[1, depth] = eps
    X[1, depth + 1] = 0.0
    X[2, depth] = 0.0
    X[2, depth + 1] = 0.0

    # far-away filler points, never nearest under any projection
    X[3, :] = 100.0
    X[4, :] = -100.0
    X[5, :] = 100.0 + rng.normal(0, 0.01, d)

    feature_names = [f"f{j}" for j in range(d)]
    meta = {
        "depth": depth,
        "deltas": deltas.tolist(),
        "query": 0,
        "c_full": 1,
        "competitor": 2,
        "removal_order": list(range(depth)),
    }
    return X, y, feature_names, meta


def make_exact_size_nonmonotone(seed: int = 0):
    """Tiny reference instance whose EXACT exact-size frontier rises then falls.

    Construction (1 query at the origin, 3 features, 3 opposite-label
    competitors plus the counterfactual). With the per-feature gaps below, the
    single feature f1 alone already preserves the counterfactual (rho = 1),
    every *pair* of features is broken by some competitor (rho > 1), and the
    full set preserves again -- so the best rho using EXACTLY m features is
    [1.0, ~1.02, 1.0] (rises at m=2, falls at m=3), while the cumulative
    "best with <= m features" stays flat at 1.0. This is the smallest clean
    witness that the exact-size frontier is non-monotone (Prop. 3) and is NOT
    the cumulative line. The rise survives z-score standardization.

    Gaps vs the counterfactual c=(2,2,2), realized as competitor coordinates
    w_j = sqrt(c_j^2 + delta_{w,j}) since the query is at the origin:
      A delta=(+1,-3,+3)  breaks {f1,f2}
      B delta=(+1,+3,-3)  breaks {f1,f3}
      C delta=(+2,+2,-3)  breaks {f2,f3}
    All three competitors share full distance sqrt(13) > sqrt(12) = ||c||, so
    any broken projection retrieves a competitor at rho = sqrt(13/12).
    """
    q = (0.0, 0.0, 0.0)
    c = (2.0, 2.0, 2.0)
    A = (np.sqrt(5.0), 1.0, np.sqrt(7.0))   # gaps (+1, -3, +3)
    B = (np.sqrt(5.0), np.sqrt(7.0), 1.0)   # gaps (+1, +3, -3)
    C = (np.sqrt(6.0), np.sqrt(6.0), 1.0)   # gaps (+2, +2, -3)
    X = np.array([q, c, A, B, C])
    y = np.array([0, 1, 1, 1, 1])
    feature_names = ["f1", "f2", "f3"]
    meta = {
        "query": 0,
        "c_full": 1,
        "competitors": [2, 3, 4],
        "exact_size_rho_unstd": [1.0, np.sqrt(13.0 / 12.0), 1.0],
        "note": "exact-size frontier rises at m=2 then falls at m=3",
    }
    return X, y, feature_names, meta


def make_correlated_signal(n: int, d: int, seed: int = 0, m_signal: int = 4):
    """Discriminative signal spread across `m_signal` correlated features
    (the case where generic univariate filters should struggle most),
    plus `d - m_signal` pure-noise features.
    """
    if m_signal > d:
        raise ValueError("m_signal cannot exceed d")
    rng = np.random.default_rng(seed)

    z = rng.normal(0, 1, n)
    y = (z > 0).astype(int)

    X = np.empty((n, d))
    for j in range(m_signal):
        X[:, j] = z + rng.normal(0, 0.5, n)
    for j in range(m_signal, d):
        X[:, j] = rng.normal(0, 1, n)

    feature_names = [f"x{j}" for j in range(d)]
    meta = {
        "signal_features": frozenset(range(m_signal)),
        "m_signal": m_signal,
    }
    return X, y, feature_names, meta


def load_iris():
    from sklearn.datasets import load_iris as _load
    data = _load()
    return data.data, data.target, list(data.feature_names), {"source": "sklearn.load_iris"}


def load_wine():
    from sklearn.datasets import load_wine as _load
    data = _load()
    return data.data, data.target, list(data.feature_names), {"source": "sklearn.load_wine"}


def load_breast_cancer():
    from sklearn.datasets import load_breast_cancer as _load
    data = _load()
    return data.data, data.target, list(data.feature_names), {"source": "sklearn.load_breast_cancer"}


def load_pima():
    """Optional UCI Pima Indians Diabetes dataset, via OpenML. Requires
    network access on first call (sklearn caches locally afterwards)."""
    from sklearn.datasets import fetch_openml
    data = fetch_openml(name="diabetes", version=1, as_frame=True)
    X = data.data.to_numpy(dtype=float)
    y = (data.target.to_numpy() == "tested_positive").astype(int)
    names = list(data.data.columns)
    return X, y, names, {"source": "openml:diabetes"}
