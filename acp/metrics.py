"""rho frontier, optimality gap, non-monotonicity counters, runtime scaling."""

from __future__ import annotations

import itertools
import time
from typing import Callable, Iterable, Optional

import numpy as np
import pandas as pd

from . import algorithms, baselines, core

_BASELINE_RANKERS: dict[str, Callable] = {
    "anova_f": baselines.rank_anova_f,
    "relieff": baselines.rank_relieff,
    "variance": baselines.rank_variance,
    "mrmr": baselines.rank_mrmr,
    "l1": baselines.rank_l1,
}


def _exact_at_size_frontier(pc: core.Precomputed, budgets: list[int], agg: str, q: float) -> list[float]:
    """Best rho using EXACTLY m features (no cumulative <= m collapse). Non-monotone
    in m by design -- companion to _exact_frontier, which returns the running min."""
    out = []
    for m in budgets:
        out.append(min(
            (core.rho(pc, combo, agg, q) for combo in itertools.combinations(range(pc.d), m)),
            default=float("inf"),
        ))
    return out


def _exact_frontier(pc: core.Precomputed, budgets: list[int], agg: str, q: float) -> list[float]:
    """Best rho reachable with AT MOST m features (running min over sizes <= m)."""
    at_size = _exact_at_size_frontier(pc, budgets, agg, q)
    best_by_size = dict(zip(budgets, at_size))

    cum: dict[int, float] = {}
    running = float("inf")
    for m in sorted(set(budgets)):
        running = min(running, best_by_size[m])
        cum[m] = running
    return [cum[m] for m in budgets]


def _beam_cum_frontier(pc: core.Precomputed, budgets: list[int], agg: str, q: float, k: int) -> list[float]:
    bf = algorithms.beam_frontier(pc, agg, q, k=k)
    cum: dict[int, float] = {}
    running = float("inf")
    for m in sorted(set(budgets) | set(bf.keys())):
        if m in bf:
            running = min(running, bf[m])
        cum[m] = running
    return [cum[m] for m in budgets]


def _beam_at_size_frontier(pc: core.Precomputed, budgets: list[int], agg: str, q: float, k: int) -> list[float]:
    """Best rho the width-k beam finds using EXACTLY m features (the raw per-size
    record from the descent, no cumulative <= m collapse). Non-monotone in m."""
    bf = algorithms.beam_frontier(pc, agg, q, k=k)
    return [bf.get(m, float("inf")) for m in budgets]


def frontier(pc: core.Precomputed, methods: list[str], budgets: Optional[list[int]] = None,
              agg: str = "max", q: float = 0.95, beam_k: int = 4) -> pd.DataFrame:
    """rows = budget m, cols = method, values = best rho at size m.

    EXACT and BEAM columns are cumulative minima over sizes <= m (you may
    always spend a larger budget to do at least as well as a smaller one).
    Each baseline emits TWO columns for a fair comparison: the `method` column
    is the cumulative-minimum rho (the same "best rho with budget <= m"
    question EXACT/BEAM answer), and `method__raw` is the un-cumulative top-m
    rho, which can bounce because rho is non-monotone in S. The line is the
    fair comparison; the raw points preserve the non-monotonicity evidence.
    """
    if budgets is None:
        budgets = list(range(1, pc.d + 1))

    data: dict[str, list[float]] = {}
    ranking_cache: dict[str, list[int]] = {}

    for method in methods:
        if method == "EXACT":
            data[method] = _exact_frontier(pc, budgets, agg, q)
        elif method == "BEAM":
            data[method] = _beam_cum_frontier(pc, budgets, agg, q, beam_k)
        elif method == "greedy":
            data[method] = _beam_cum_frontier(pc, budgets, agg, q, k=1)
        elif method in _BASELINE_RANKERS:
            if method not in ranking_cache:
                ranking_cache[method] = _BASELINE_RANKERS[method](pc)
            ranking = ranking_cache[method]
            raw = {m: core.rho(pc, baselines.subset_from_ranking(ranking, m), agg, q) for m in budgets}
            # cumulative minimum over increasing budget, matching EXACT/BEAM (fair comparison line)
            cum, running = {}, float("inf")
            for m in sorted(set(budgets)):
                running = min(running, raw[m])
                cum[m] = running
            data[method] = [cum[m] for m in budgets]
            data[f"{method}__raw"] = [raw[m] for m in budgets]  # faint scatter: shows non-monotonicity
        else:
            raise ValueError(f"Unknown method: {method!r}")

    # Beam search is non-monotone in width, so an independent width-`beam_k`
    # frontier can sit above the width-1 (greedy) frontier at some m. When both
    # are present, report BEAM as "best reachable with width <= beam_k" (min
    # with greedy), matching the <=k convention in frontier_beamwidths and
    # guaranteeing BEAM <= greedy at every budget.
    if "BEAM" in data and "greedy" in data:
        data["BEAM"] = np.minimum(np.asarray(data["BEAM"]), np.asarray(data["greedy"])).tolist()

    df = pd.DataFrame(data)
    df.insert(0, "m", budgets)
    return df


def frontier_by_convention(pc: core.Precomputed, ks: Iterable[int], budgets: Optional[list[int]] = None,
                           agg: str = "max", q: float = 0.95, include_exact: bool = True,
                           baseline_names: Optional[list[str]] = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (cumulative_df, exact_df) for one (dataset, aggregation).

    Both frames have the same columns -- `m`, then one per methodology: `EXACT`
    (the brute-force ground-truth method, if `include_exact`), `greedy (k=1)`,
    `BEAM k=<k>` for each k in `ks`, and each baseline name. The two frames
    differ only in the frontier *convention*:

    - `exact_df[col][m]`      = best rho that method achieves using EXACTLY m
      features. Non-monotone in m by design (rho is non-monotone in S, Prop. 3),
      so a curve can rise then fall.
    - `cumulative_df[col][m]` = the running minimum of the exact-size series over
      sizes <= m ("best achievable with AT MOST m features"), monotone
      non-increasing by construction.

    cumulative is exactly the running min of exact, so the two coincide wherever
    the per-size optimum is also the running optimum (always at m = d). Note
    `exact` here is the per-size convention, NOT the `EXACT` ground-truth method
    -- every method appears in both frames."""
    if budgets is None:
        budgets = list(range(1, pc.d + 1))
    budgets = sorted(budgets)  # running min over increasing m
    ks = sorted(ks)

    exact: dict[str, list[float]] = {}
    if include_exact:
        exact["EXACT"] = _exact_at_size_frontier(pc, budgets, agg, q)
    for k in ks:
        col = "greedy (k=1)" if k == 1 else f"BEAM k={k}"
        exact[col] = _beam_at_size_frontier(pc, budgets, agg, q, k)
    for name in (baseline_names or []):
        ranking = _BASELINE_RANKERS[name](pc)
        exact[name] = [core.rho(pc, baselines.subset_from_ranking(ranking, m), agg, q) for m in budgets]

    cum = {col: np.minimum.accumulate(np.asarray(v, dtype=float)).tolist()
           for col, v in exact.items()}

    exact_df = pd.DataFrame(exact)
    exact_df.insert(0, "m", budgets)
    cum_df = pd.DataFrame(cum)
    cum_df.insert(0, "m", budgets)
    return cum_df, exact_df


def frontier_beamwidths(pc: core.Precomputed, ks: Iterable[int], budgets: Optional[list[int]] = None,
                         agg: str = "max", q: float = 0.95, include_exact: bool = True) -> pd.DataFrame:
    """Frontier (rho vs budget m) traced per beam width k, plus an optional
    EXACT column.

    Each width-k column is the best rho reachable with beam width *<= k*: we
    take a running element-wise minimum across increasing k. Beam search is
    genuinely non-monotone in width (a wider beam can diverge from the narrow
    beam's spine and miss a good deep subset), so the raw per-k frontiers can
    cross; the <=k convention makes the reported curves nested (wider never
    worse), matching how a practitioner would compare widths (cheaply running
    all narrower widths too). The dedicated nonmonotonicity_trace figure is the
    unconfounded demonstration of rho's non-monotonicity."""
    if budgets is None:
        budgets = list(range(1, pc.d + 1))
    ks = sorted(ks)
    data = {}
    if include_exact:
        data["EXACT"] = _exact_frontier(pc, budgets, agg, q)
    running = None
    for k in ks:
        raw = np.asarray(_beam_cum_frontier(pc, budgets, agg, q, k), dtype=float)
        running = raw if running is None else np.minimum(running, raw)
        col = "greedy (k=1)" if k == 1 else f"BEAM k={k}"
        data[col] = running.tolist()
    df = pd.DataFrame(data)
    df.insert(0, "m", budgets)
    return df


def optimality_gap(result: algorithms.Result, exact_result: algorithms.Result) -> dict:
    """Size gap and rho gap of `result` vs `exact_result`."""
    return {
        "size_gap": result.size - exact_result.size,
        "rho_gap": result.rho - exact_result.rho,
    }


def count_nonmonotonicity(pc: core.Precomputed, agg: str = "max", q: float = 0.95,
                            n_paths: int = 50, seed: int = 0) -> int:
    """Along `n_paths` random feature-removal paths (F down to a single
    feature), count direction reversals in rho(S) -- empirical evidence for
    Proposition 2 (non-monotonicity)."""
    rng = np.random.default_rng(seed)
    total = 0

    for _ in range(n_paths):
        order = rng.permutation(pc.d)
        ev = core.IncrementalEvaluator(pc, agg, q)
        ev.start_full()
        rhos = [ev.current_rho()]
        for f in order:
            if len(ev.S) == 1:
                break
            ev.remove(int(f))
            rhos.append(ev.current_rho())

        diffs = np.diff(rhos)
        signs = np.sign(diffs)
        signs = signs[signs != 0]
        total += int(np.sum(signs[:-1] != signs[1:])) if len(signs) > 1 else 0

    return total


def runtime_scaling(make_data_fn: Callable, ns: Iterable[int], ds: Iterable[int],
                      ks: Iterable[int] = (4,), agg: str = "max", q: float = 0.95,
                      ell: float = 1.10, seed: int = 0) -> pd.DataFrame:
    """Wall-clock vs n, d, k for precompute (O(n^2 d)) and beam descent
    (O(k d^2 sum|O_i|))."""
    rows = []
    for n in ns:
        for d in ds:
            X, y, *_ = make_data_fn(n, d, seed)
            t0 = time.perf_counter()
            pc = core.precompute(X, y)
            t1 = time.perf_counter()
            for k in ks:
                t2 = time.perf_counter()
                algorithms.solve_beam(pc, ell, agg, q, k=k, record_frontier=False)
                t3 = time.perf_counter()
                rows.append({
                    "n": n, "d": d, "k": k,
                    "precompute_s": t1 - t0,
                    "descent_s": t3 - t2,
                })
    return pd.DataFrame(rows)


def weighted_bound(*args, **kwargs):
    """Out-of-scope extension stub (Build Spec §9): test whether a
    per-feature weighting yields a monotone bound on rho that could restore
    safe branch-and-bound pruning. Not implemented."""
    raise NotImplementedError("weighted_bound is an out-of-scope extension stub (see Build Spec §9)")
