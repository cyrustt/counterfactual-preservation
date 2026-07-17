"""Experiment orchestration driven by configs/default.yaml.

Each `exp_*` function writes a CSV to `results/` and returns the dataframe.
All experiments are deterministic given `config["seed"]`.
"""

from __future__ import annotations

import inspect
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from . import algorithms, baselines, core, data, metrics

# Registry of all available baseline rankers. Entries stay selectable via the
# config's `baselines:` list even when not active by default.
_BASELINE_RANKERS = {
    "anova_f": baselines.rank_anova_f,
    "relieff": baselines.rank_relieff,
    "variance": baselines.rank_variance,
    "mrmr": baselines.rank_mrmr,
    "l1": baselines.rank_l1,
}

DEFAULT_BEAM_K = 4


def _active_baselines(config: dict) -> dict:
    """Return {name: ranker_fn} filtered by config['baselines'] (order preserved).
    Falls back to all registered rankers if the key is absent."""
    names = config.get("baselines")
    if not names:
        return dict(_BASELINE_RANKERS)
    missing = [n for n in names if n not in _BASELINE_RANKERS]
    if missing:
        raise ValueError(f"Unknown baseline(s) in config: {missing}. "
                         f"Available: {sorted(_BASELINE_RANKERS)}")
    return {n: _BASELINE_RANKERS[n] for n in names}


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def _parse_agg(entry: Any) -> tuple[str, float, str]:
    """Returns (agg_name, q, label) for an entry of `aggregations`,
    e.g. "max" -> ("max", 0.95, "max"); {"quantile": 0.95} -> ("quantile", 0.95, "quantile_0.95")."""
    if isinstance(entry, str):
        return entry, 0.95, entry
    if isinstance(entry, dict):
        name, val = next(iter(entry.items()))
        return name, float(val), f"{name}_{val}"
    raise ValueError(f"Unrecognized aggregation spec: {entry!r}")


def _build_dataset(ds_cfg: dict, seed: int):
    loader = getattr(data, ds_cfg["loader"])
    args = dict(ds_cfg.get("args", {}))
    params = inspect.signature(loader).parameters
    if "seed" in params and "seed" not in args:
        args["seed"] = seed
    return loader(**args)


def _build_pc(config: dict, ds_cfg: dict) -> tuple[core.Precomputed, list[str], dict]:
    X, y, names, meta = _build_dataset(ds_cfg, config.get("seed", 0))
    pc = core.precompute(X, y, standardize_=config.get("standardize", True))
    return pc, names, meta


def _subset_names(subset, names: list[str]) -> str:
    return ";".join(names[j] for j in sorted(subset))


def _ensure_dir(out_dir: str | Path) -> Path:
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------
# 1. Engine sanity
# ---------------------------------------------------------------------------

def _canonical_example_a():
    X = np.array([[0.0, 9.0], [1.0, 9.0], [5.0, 9.0], [6.0, 9.0]])
    y = np.array([0, 1, 0, 1])
    pc = core.precompute(X, y, standardize_=False)
    checks = []
    checks.append(("A: gap on f2 is 0 for all pairs", bool(np.allclose(pc.gaps[:, :, 1], 0.0))))
    rho_full = core.rho(pc, [0, 1])
    rho_drop_f2 = core.rho(pc, [0])
    checks.append(("A: dropping f2 leaves rho unchanged", bool(np.isclose(rho_full, rho_drop_f2))))
    exact = algorithms.solve_exact(pc, ell=1.0, max_d=20)
    checks.append(("A: smallest preserving set is {f1}", exact.subset == frozenset({0}) and exact.size == 1))
    return checks


def _canonical_example_b():
    X = np.array([
        [0.0, 0.0, 0.0],
        [0.0, np.sqrt(3.0), 0.0],
        [1.0, 0.0, np.sqrt(3.0)],
        [100.0, 100.0, 100.0],
    ])
    y = np.array([0, 1, 1, 0])
    pc = core.precompute(X, y, standardize_=False)
    checks = []
    checks.append(("B: {f1,f2,f3} preserved (rho=1)", np.isclose(core.rho(pc, [0, 1, 2]), 1.0)))
    checks.append(("B: {f1,f2} broken (rho=2/sqrt(3))", np.isclose(core.rho(pc, [0, 1]), 2.0 / np.sqrt(3.0))))
    checks.append(("B: {f1} restored (rho=1)", np.isclose(core.rho(pc, [0]), 1.0)))
    return checks


def _canonical_example_c():
    P = (4.0, 4.0, 4.0)
    A = (np.sqrt(13.0), np.sqrt(19.0), np.sqrt(19.0))
    B = (np.sqrt(19.0), np.sqrt(13.0), np.sqrt(19.0))
    C = (np.sqrt(18.0), np.sqrt(18.0), np.sqrt(13.0))
    X = np.array([(0.0, 0.0, 0.0), P, A, B, C])
    y = np.array([0, 1, 1, 1, 1])
    pc = core.precompute(X, y, standardize_=False)

    expected = {
        frozenset({2}): 1.010,
        frozenset({0}): 1.031,
        frozenset({1}): 1.031,
        frozenset({0, 1}): 1.000,
        frozenset({0, 2}): 1.010,
        frozenset({1, 2}): 1.010,
    }
    checks = []
    for S, exp_val in expected.items():
        got = core.rho(pc, S)
        checks.append((f"C: rho({sorted(S)})={exp_val:.3f}", np.isclose(got, exp_val, atol=1e-3)))

    exact = algorithms.solve_exact(pc, ell=1.0, max_d=20)
    checks.append(("C: unique size-2 optimum is {f1,f2}", exact.subset == frozenset({0, 1}) and exact.size == 2))
    return checks


def exp_engine_sanity(config: dict, out_dir: str | Path = "results") -> pd.DataFrame:
    rows = []

    for ds_cfg in config["datasets"]:
        pc, names, meta = _build_pc(config, ds_cfg)
        r_full = core.rho(pc, range(pc.d))
        rows.append({
            "check": f"rho(F)==1 ({ds_cfg['name']})",
            "result": "pass" if np.isclose(r_full, 1.0) else "fail",
            "detail": f"rho(F)={r_full:.6f}",
        })

    for name, fn in [("A", _canonical_example_a), ("B", _canonical_example_b), ("C", _canonical_example_c)]:
        for check, ok in fn():
            rows.append({"check": check, "result": "pass" if ok else "fail", "detail": ""})

    df = pd.DataFrame(rows)
    out = _ensure_dir(out_dir)
    df.to_csv(out / "engine_sanity.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# 2. Method comparison
# ---------------------------------------------------------------------------

def _smallest_feasible_baseline(pc, ranking, ell, agg, q):
    for m in range(1, pc.d + 1):
        S = baselines.subset_from_ranking(ranking, m)
        r = core.rho(pc, S, agg, q)
        if r <= ell:
            return S, m, r
    S = baselines.subset_from_ranking(ranking, pc.d)
    return S, pc.d, core.rho(pc, S, agg, q)


def exp_method_comparison(config: dict, out_dir: str | Path = "results") -> pd.DataFrame:
    rows = []
    exact_max_d = config.get("exact_max_d", 18)

    for ds_cfg in config["datasets"]:
        pc, names, meta = _build_pc(config, ds_cfg)
        exact_ok = pc.d <= exact_max_d

        for agg_entry in config["aggregations"]:
            agg, q, agg_label = _parse_agg(agg_entry)

            for ell in config["tolerances"]:
                exact = None
                if exact_ok:
                    exact = algorithms.solve_exact(pc, ell, agg, q, max_d=exact_max_d)

                beam = algorithms.solve_beam(pc, ell, agg, q, k=DEFAULT_BEAM_K)
                greedy = algorithms.solve_greedy(pc, ell, agg, q)

                method_results = [("EXACT", exact), (f"BEAM k={DEFAULT_BEAM_K}", beam), ("greedy", greedy)]

                for bname, ranker in _active_baselines(config).items():
                    t0 = time.perf_counter()
                    ranking = ranker(pc)
                    S, size, r = _smallest_feasible_baseline(pc, ranking, ell, agg, q)
                    runtime_s = time.perf_counter() - t0
                    method_results.append((bname, algorithms.Result(frozenset(S), size, r, bname, runtime_s, None)))

                for method, res in method_results:
                    if res is None:
                        continue
                    if exact is not None:
                        gap = metrics.optimality_gap(res, exact)
                        size_gap, rho_gap = gap["size_gap"], gap["rho_gap"]
                    else:
                        size_gap, rho_gap = np.nan, np.nan

                    rows.append({
                        "dataset": ds_cfg["name"],
                        "agg": agg_label,
                        "ell": ell,
                        "method": method,
                        "size": res.size,
                        "rho": res.rho,
                        "runtime_s": res.runtime_s,
                        "size_gap_vs_exact": size_gap,
                        "rho_gap_vs_exact": rho_gap,
                        "subset": _subset_names(res.subset, names),
                    })

    df = pd.DataFrame(rows)
    out = _ensure_dir(out_dir)
    df.to_csv(out / "method_comparison.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# 3. Budget frontier
# ---------------------------------------------------------------------------

def exp_budget_frontier(config: dict, out_dir: str | Path = "results") -> dict[str, pd.DataFrame]:
    exact_max_d = config.get("exact_max_d", 18)
    out = _ensure_dir(out_dir)
    results = {}

    ks = config.get("beam_widths", [1, 2, 4, 8])
    baseline_names = list(_active_baselines(config).keys())

    for ds_cfg in config["datasets"]:
        pc, names, meta = _build_pc(config, ds_cfg)
        exact_ok = pc.d <= exact_max_d

        for agg_entry in config["aggregations"]:
            agg, q, agg_label = _parse_agg(agg_entry)

            # two frontiers per (dataset, aggregation): every methodology under
            # the cumulative (<= m) and exact-size (= m) conventions
            cum_df, exact_df = metrics.frontier_by_convention(
                pc, ks=ks, budgets=list(range(1, pc.d + 1)), agg=agg, q=q,
                include_exact=exact_ok, baseline_names=baseline_names)
            if not exact_ok:
                # keep the schema stable across datasets even when EXACT is skipped
                cum_df.insert(1, "EXACT", np.nan)
                exact_df.insert(1, "EXACT", np.nan)

            for conv, df in (("cumulative", cum_df), ("exact", exact_df)):
                key = f"frontier_{ds_cfg['name']}_{agg_label}_{conv}"
                df.to_csv(out / f"{key}.csv", index=False)
                results[key] = df

    return results


# ---------------------------------------------------------------------------
# 4. Beam-width stress study (RETIRED -- see CHANGE_SPEC Part 3; kept unregistered)
# ---------------------------------------------------------------------------

def exp_beamwidth(config: dict, out_dir: str | Path = "results") -> pd.DataFrame:
    stress = config["stress"]
    n_instances, n, d, ell = stress["n_instances"], stress["n"], stress["d"], stress["ell"]
    base_seed = config.get("seed", 0)
    agg, q = "max", 0.95
    exact_max_d = config.get("exact_max_d", 18)

    methods_k = [1, 2, 4, 8]
    size_gaps: dict[int, list[int]] = {k: [] for k in methods_k}

    for i in range(n_instances):
        seed = base_seed * 100_000 + i
        m_informative = (i % (d - 1)) + 1
        X, y, _, _ = data.make_planted_subset(n=n, d=d, m_informative=m_informative, noise=0.05, seed=seed)
        pc = core.precompute(X, y, standardize_=config.get("standardize", True))

        exact = algorithms.solve_exact(pc, ell, agg, q, max_d=exact_max_d)
        for k in methods_k:
            beam = algorithms.solve_beam(pc, ell, agg, q, k=k, record_frontier=False)
            size_gaps[k].append(beam.size - exact.size)

    rows = []
    for k in methods_k:
        gaps = np.array(size_gaps[k])
        method = "GREEDY (k=1)" if k == 1 else f"BEAM k={k}"
        rows.append({
            "method": method,
            "pct_optimal": float(np.mean(gaps == 0) * 100.0),
            "avg_size_gap": float(np.mean(gaps)),
            "worst_size_gap": int(np.max(gaps)),
        })

    df = pd.DataFrame(rows)
    out = _ensure_dir(out_dir)
    df.to_csv(out / "beamwidth_stress.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# 5. Planted recovery
# ---------------------------------------------------------------------------

def exp_planted_recovery(config: dict, out_dir: str | Path = "results") -> pd.DataFrame:
    pr = config["planted_recovery"]
    ds_list, ms, noises, n = pr["ds"], pr["m_informatives"], pr["noises"], pr["n"]
    base_seed = config.get("seed", 0)
    agg, q = "max", 0.95
    ell = config["tolerances"][2] if len(config["tolerances"]) > 2 else 1.10
    n_seeds = 5

    rows = []
    for d in ds_list:
        for m in ms:
            if m > d:
                continue
            for noise in noises:
                for k in config["beam_widths"]:
                    recovered = []
                    size_gaps = []
                    for s in range(n_seeds):
                        seed = base_seed * 1000 + s
                        X, y, _, meta = data.make_planted_subset(n=n, d=d, m_informative=m, noise=noise, seed=seed)
                        pc = core.precompute(X, y, standardize_=config.get("standardize", True))
                        beam = algorithms.solve_beam(pc, ell, agg, q, k=k, record_frontier=False)
                        S_star = meta["S_star"]
                        recovered.append(beam.subset == S_star)
                        size_gaps.append(beam.size - len(S_star))

                    rows.append({
                        "d": d,
                        "m_informative": m,
                        "noise": noise,
                        "k": k,
                        "recovery_rate": float(np.mean(recovered)),
                        "mean_size_gap": float(np.mean(size_gaps)),
                    })

    df = pd.DataFrame(rows)
    out = _ensure_dir(out_dir)
    df.to_csv(out / "planted_recovery.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# 6. Runtime scaling
# ---------------------------------------------------------------------------

def exp_runtime(config: dict, out_dir: str | Path = "results") -> pd.DataFrame:
    rt = config["runtime"]
    ns, ds = rt["ns"], rt["ds"]
    ks = config["beam_widths"]
    seed = config.get("seed", 0)
    ell = config["tolerances"][2] if len(config["tolerances"]) > 2 else 1.10

    def make_data_fn(n, d, s):
        X, y, _, _ = data.make_planted_subset(n=n, d=d, m_informative=min(3, d), noise=0.05, seed=s)
        return X, y

    df = metrics.runtime_scaling(make_data_fn, ns, ds, ks=ks, agg="max", q=0.95, ell=ell, seed=seed)
    out = _ensure_dir(out_dir)
    df.to_csv(out / "runtime.csv", index=False)
    return df


def exp_runtime_exact_vs_beam(config: dict, out_dir: str | Path = "results") -> pd.DataFrame:
    """Exact vs beam wall-clock as a function of d (fixed n), for the right
    panel of runtime.png. EXACT is NaN once d exceeds exact_max_d."""
    rt = config["runtime"]
    n = max(rt["ns"])
    ds = sorted(set(rt["ds"]) | {8, 12, 14, 16})
    ks = config["beam_widths"]
    seed = config.get("seed", 0)
    ell = config["tolerances"][2] if len(config["tolerances"]) > 2 else 1.10
    exact_max_d = config.get("exact_max_d", 18)
    rows = []
    for d in ds:
        X, y, _, _ = data.make_planted_subset(n=n, d=d, m_informative=min(3, d), noise=0.05, seed=seed)
        pc = core.precompute(X, y, standardize_=config.get("standardize", True))
        te = np.nan
        if d <= exact_max_d:
            t0 = time.perf_counter()
            algorithms.solve_exact(pc, ell, "max", max_d=exact_max_d)
            te = time.perf_counter() - t0
        rec = {"d": d, "n": n, "exact_s": te}
        for k in ks:
            t0 = time.perf_counter()
            algorithms.solve_beam(pc, ell, "max", k=k, record_frontier=False)
            rec[f"beam_k{k}_s"] = time.perf_counter() - t0
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(_ensure_dir(out_dir) / "runtime_exact_vs_beam.csv", index=False)
    return df


def exp_runtime_summary(method_df: pd.DataFrame,
                        out_dir: str | Path = "results") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ballpark solver wall-clock (ms) aggregated from method_comparison's
    per-instance runtime_s. Returns (per_method, per_dataset).

    The per-method `mean_ms` is right-skewed by the one large dataset
    (breast_cancer, d=30) where BEAM legitimately costs seconds; `median_ms` is
    the representative number. The per-dataset breakdown shows BEAM's cost
    concentrates on breast_cancer, the regime where EXACT cannot run."""
    out = _ensure_dir(out_dir)
    ms = method_df.assign(ms=method_df["runtime_s"] * 1000.0)

    per_method = (ms.groupby("method")["ms"]
                  .agg(n="count", mean_ms="mean", median_ms="median",
                       p90_ms=lambda s: s.quantile(0.90), max_ms="max")
                  .reset_index().sort_values("median_ms"))
    per_method.to_csv(out / "runtime_summary.csv", index=False)

    per_dataset = (ms.groupby(["dataset", "method"])["ms"]
                   .agg(median_ms="median", max_ms="max")
                   .reset_index().sort_values(["dataset", "median_ms"]))
    per_dataset.to_csv(out / "runtime_by_dataset.csv", index=False)

    return per_method, per_dataset


# ---------------------------------------------------------------------------
# 7. Diagnostic figure data (non-monotonicity trace, retention, ratio CDF)
# ---------------------------------------------------------------------------

def build_nonmonotonicity_traces(config: dict) -> dict[str, list[float]]:
    """Build >=1 rho-vs-removals trace that rises then falls (Prop. 3).

    The planted `make_nonmonotone` instance is removed in its meta removal
    order (gaps alternate in sign with decreasing magnitude, so the query's
    preservation breaks then recovers). A wine trace under a fixed random
    permutation is added as a real-data illustration.
    """
    traces: dict[str, list[float]] = {}

    X, y, names, meta = data.make_nonmonotone(depth=6, seed=config.get("seed", 0))
    pc = core.precompute(X, y, standardize_=False)
    query = meta["query"]  # the constructed query whose gaps alternate in sign
    ev = core.IncrementalEvaluator(pc, "max", 0.95)
    ev.start_full()
    # track this query's per-query ratio: aggregating with max over all queries
    # would mask the designed flip, so we follow the constructed query directly.
    rhos = [float(ev.current_ratios()[query])]
    for f in meta["removal_order"]:
        ev.remove(int(f))
        rhos.append(float(ev.current_ratios()[query]))
    traces["synthetic (constructed to be non-monotone)"] = rhos

    Xw, yw, *_ = data.load_wine()
    pcw = core.precompute(Xw, yw, standardize_=config.get("standardize", True))
    rng = np.random.default_rng(config.get("seed", 0))
    order = rng.permutation(pcw.d)
    evw = core.IncrementalEvaluator(pcw, "max", 0.95)
    evw.start_full()
    rhos_w = [evw.current_rho()]
    for f in order:
        if len(evw.S) == 1:
            break
        evw.remove(int(f))
        rhos_w.append(evw.current_rho())
    traces["wine (real dataset)"] = rhos_w

    return traces


def build_feature_retention(config: dict, dataset: str = "loan"):
    """For each tolerance, the BEAM-retained feature set on `dataset`, as a
    (n_features x n_tolerances) 0/1 keep matrix."""
    ds_cfg = next((d for d in config["datasets"] if d["name"] == dataset),
                  {"name": dataset, "loader": "make_loan_toy", "args": {"n": 160}})
    X, y, names, meta = _build_dataset(ds_cfg, config.get("seed", 0))
    pc = core.precompute(X, y, standardize_=config.get("standardize", True))
    tolerances = config["tolerances"]
    keep = np.zeros((pc.d, len(tolerances)), dtype=int)
    for j, ell in enumerate(tolerances):
        S = algorithms.solve_beam(pc, ell, "max", k=DEFAULT_BEAM_K).subset
        for f in S:
            keep[f, j] = 1
    return keep, names, tolerances


def build_ratio_cdf(config: dict, dataset: str = "loan", ell: float = 1.30):
    """Per-query rho_i vector for the BEAM subset at a chosen tolerance on
    `dataset` (used for the max-vs-quantile CDF figure)."""
    ds_cfg = next((d for d in config["datasets"] if d["name"] == dataset),
                  {"name": dataset, "loader": "make_loan_toy", "args": {"n": 160}})
    X, y, names, meta = _build_dataset(ds_cfg, config.get("seed", 0))
    pc = core.precompute(X, y, standardize_=config.get("standardize", True))
    S = algorithms.solve_beam(pc, ell, "max", k=DEFAULT_BEAM_K).subset
    return core.per_query_ratios(pc, S)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run_all(config: dict, out_dir: str | Path = "results") -> dict[str, Any]:
    results: dict[str, Any] = {}
    results["engine_sanity"] = exp_engine_sanity(config, out_dir)
    results["method_comparison"] = exp_method_comparison(config, out_dir)
    results["runtime_summary"], results["runtime_by_dataset"] = exp_runtime_summary(
        results["method_comparison"], out_dir)
    results["budget_frontier"] = exp_budget_frontier(config, out_dir)
    results["runtime"] = exp_runtime(config, out_dir)
    results["runtime_exact_vs_beam"] = exp_runtime_exact_vs_beam(config, out_dir)
    return results
