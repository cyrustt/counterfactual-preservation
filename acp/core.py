"""ACP engine: precompute, rho evaluation, incremental gap updates.

Implements the formulation:
  - Full-space counterfactual c_i = argmin_{k in O_i} D(x_i, x_k)
  - Projected counterfactual c_i(S) = argmin_{k in O_i} Delta_S(x_i, x_k)
  - Per-query ratio rho_i(S) = D(x_i, c_i(S)) / D(x_i, c_i)  (both in FULL metric)
  - Aggregate ratio rho(S) = AGG_i rho_i(S)

Gap identity (Proposition 1):
  delta_{i,k,j} = (x_ij - x_kj)^2 - (x_ij - c_ij)^2
  Competitor k is no closer than c_i under S iff sum_{j in S} delta_{i,k,j} >= 0.
  Removing/adding a feature f updates every gap-sum by -+ delta_{i,k,f} in O(1)
  per (i,k) pair. argmin of the gap-sum over k in O_i for fixed i gives c_i(S),
  because Delta_S(i,k)^2 = Delta_S(i,c_i)^2 + gapsum_S(i,k), and the first term
  is constant over k.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np

# Memory guard threshold: above this many (n*n*d) entries, do not materialize
# the (n,n,d) tensors -- use a chunked / streaming path instead.
LOW_MEMORY_THRESHOLD = 5e7


@dataclass
class Precomputed:
    X: np.ndarray            # (n,d) standardized (or raw if standardize=False)
    y: np.ndarray            # (n,)
    n: int
    d: int
    opp: np.ndarray          # (n,n) bool, True where labels differ
    full_sqdist: np.ndarray  # (n,n) full squared distances
    c_full: np.ndarray       # (n,) index of full-space counterfactual per query
    full_cf_dist: np.ndarray  # (n,) D(x_i, c_i)
    gaps: Optional[np.ndarray]  # (n,n,d) delta_{i,k,j}, or None if low_memory
    sq: Optional[np.ndarray]    # (n,n,d) per-feature squared diffs, or None if low_memory
    low_memory: bool = False
    standardize: bool = True
    scaler: dict = field(default_factory=dict)
    tie_break: str = "smallest_index"


def standardize(X: np.ndarray) -> tuple[np.ndarray, dict]:
    """Z-score each column. Columns with zero std are left unscaled
    (mean 0, std 1) so we never divide by zero."""
    X = np.asarray(X, dtype=float)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    zero = std == 0
    mean_eff = mean.copy()
    std_eff = std.copy()
    mean_eff[zero] = 0.0
    std_eff[zero] = 1.0
    Xs = (X - mean_eff) / std_eff
    scaler = {"mean": mean_eff, "std": std_eff, "zero_std_columns": np.where(zero)[0].tolist()}
    return Xs, scaler


def _feature_gap(pc: Precomputed, f: int) -> np.ndarray:
    """gaps[:, :, f] -- computed on the fly if not cached (low-memory path)."""
    if pc.gaps is not None:
        return pc.gaps[:, :, f]
    Xf = pc.X[:, f]
    sq_f = (Xf[:, None] - Xf[None, :]) ** 2  # (n,n)
    cf_sq_f = (Xf - Xf[pc.c_full]) ** 2  # (n,)
    return sq_f - cf_sq_f[:, None]


def _tol_argmin(arr: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """argmin along the last axis, but resolves near-ties (within a relative
    tolerance of the true minimum) toward the smallest index -- avoids
    floating-point noise breaking the documented smallest-index tie rule."""
    min_val = arr.min(axis=-1, keepdims=True)
    thresh = min_val + tol * (1.0 + np.abs(min_val))
    near = arr <= thresh
    return near.argmax(axis=-1)


def _aggregate(values: np.ndarray, agg: str, q: float) -> float:
    if agg == "max":
        return float(np.max(values))
    if agg == "mean":
        return float(np.mean(values))
    if agg == "quantile":
        return float(np.quantile(values, q))
    raise ValueError(f"Unknown aggregation: {agg!r}")


def precompute(X: np.ndarray, y: np.ndarray, standardize_: bool = True) -> Precomputed:
    """Precompute all engine quantities for the dataset (X, y).

    If standardize_ is True, columns are z-scored (zero-std columns left
    unscaled). The (n,n,d) tensors `sq` and `gaps` are materialized unless
    n*n*d exceeds LOW_MEMORY_THRESHOLD, in which case a chunked/streaming
    path is used and `low_memory=True` is set (sq=gaps=None).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    n, d = X.shape

    scaler: dict = {}
    if standardize_:
        X, scaler = standardize(X)

    opp = y[:, None] != y[None, :]

    low_memory = (n * n * d) > LOW_MEMORY_THRESHOLD

    if not low_memory:
        diff = X[:, None, :] - X[None, :, :]  # (n,n,d)
        sq = diff ** 2
        full_sqdist = sq.sum(axis=2)
    else:
        sq = None
        full_sqdist = np.empty((n, n), dtype=float)
        for i in range(n):
            full_sqdist[i, :] = ((X[i, :] - X) ** 2).sum(axis=1)

    masked = np.where(opp, full_sqdist, np.inf)
    c_full = _tol_argmin(masked)  # smallest-index tie-break
    full_cf_dist = np.sqrt(full_sqdist[np.arange(n), c_full])

    if not low_memory:
        gaps = sq - sq[np.arange(n), c_full, :][:, None, :]
    else:
        gaps = None

    return Precomputed(
        X=X, y=y, n=n, d=d,
        opp=opp, full_sqdist=full_sqdist,
        c_full=c_full, full_cf_dist=full_cf_dist,
        gaps=gaps, sq=sq,
        low_memory=low_memory, standardize=standardize_, scaler=scaler,
    )


def per_query_ratios(pc: Precomputed, S: Iterable[int]) -> np.ndarray:
    """rho_i(S) for every query i. Empty S -> all +inf."""
    S_list = sorted(set(int(j) for j in S))
    n = pc.n
    if not S_list:
        return np.full(n, np.inf)

    if not pc.low_memory:
        proj = pc.sq[:, :, S_list].sum(axis=2)  # (n,n)
        proj_masked = np.where(pc.opp, proj, np.inf)
        cf_idx = _tol_argmin(proj_masked)
    else:
        cf_idx = np.empty(n, dtype=int)
        Xs = pc.X[:, S_list]
        for i in range(n):
            proj_i = ((Xs[i, :] - Xs) ** 2).sum(axis=1)
            proj_i = np.where(pc.opp[i], proj_i, np.inf)
            cf_idx[i] = _tol_argmin(proj_i)

    ratios = np.sqrt(pc.full_sqdist[np.arange(n), cf_idx]) / pc.full_cf_dist
    return ratios


def rho(pc: Precomputed, S: Iterable[int], agg: str = "max", q: float = 0.95) -> float:
    """Aggregate ratio rho(S). Empty S -> +inf."""
    S_list = sorted(set(int(j) for j in S))
    if not S_list:
        return float("inf")
    ratios = per_query_ratios(pc, S_list)
    return _aggregate(ratios, agg, q)


class IncrementalEvaluator:
    """O(1)-per-update gap-sum tracker for beam descent (Proposition 1).

    Maintains, for every query i and competitor k, the current gap-sum
    gapsum_S(i,k) = sum_{j in S} delta_{i,k,j}. Since
    Delta_S(i,k)^2 = Delta_S(i,c_i)^2 + gapsum_S(i,k) and the first term is
    constant over k for fixed i, c_i(S) = argmin_{k in O_i} gapsum_S(i,k).
    """

    def __init__(self, pc: Precomputed, agg: str = "max", q: float = 0.95):
        self.pc = pc
        self.agg = agg
        self.q = q
        self.S: set[int] = set()
        self.gapsum: Optional[np.ndarray] = None  # (n,n)

    def start_full(self) -> None:
        """Initialize gap sums for S = F (all features).

        Same-label competitors are masked to +inf ONCE here. Per-feature gaps
        are finite, and inf +- finite == inf, so the in-place updates in
        remove/add preserve the mask without re-applying np.where every call.
        """
        pc = self.pc
        self.S = set(range(pc.d))
        # gapsum_F(i,k) = full_sqdist[i,k] - full_sqdist[i,c_full[i]]
        gapsum = pc.full_sqdist - (pc.full_cf_dist ** 2)[:, None]
        gapsum[~pc.opp] = np.inf
        self.gapsum = gapsum

    def _ensure_started(self) -> None:
        if self.gapsum is None:
            self.start_full()

    def remove(self, f: int) -> None:
        """Remove feature f from S: gapsum -= gaps[:, :, f], in place.

        Masked (+inf) entries stay +inf since the feature gap is finite, so no
        re-masking and no (n,n) result array are allocated (the dense feature
        gap is a view)."""
        self._ensure_started()
        if f not in self.S:
            raise ValueError(f"feature {f} not in current S")
        self.gapsum -= _feature_gap(self.pc, f)
        self.S.discard(f)

    def add(self, f: int) -> None:
        """Add feature f to S: gapsum += gaps[:, :, f], in place (see remove)."""
        self._ensure_started()
        if f in self.S:
            raise ValueError(f"feature {f} already in current S")
        self.gapsum += _feature_gap(self.pc, f)
        self.S.add(f)

    def current_ratios(self) -> np.ndarray:
        self._ensure_started()
        pc = self.pc
        if not self.S:
            return np.full(pc.n, np.inf)
        cf_idx = _tol_argmin(self.gapsum)
        return np.sqrt(pc.full_sqdist[np.arange(pc.n), cf_idx]) / pc.full_cf_dist

    def current_rho(self) -> float:
        if not self.S:
            return float("inf")
        ratios = self.current_ratios()
        return _aggregate(ratios, self.agg, self.q)
