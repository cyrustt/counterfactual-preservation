"""`python -m acp.cli <command> ...`

Commands:
  run      --config configs/default.yaml   -- run all experiments, write results/ + figures/ + reports/summary.md
  compare  --dataset loan --agg quantile --ell 1.1 --k 4  -- single comparison, prints table
  frontier --dataset wine --agg quantile   -- write one frontier CSV+PNG
  test     -- alias for pytest

compare/frontier use the config's `baselines:` list by default; pass
`--baselines mrmr relieff ...` to override for a single run.

All commands accept --seed (default 0) and are deterministic.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import algorithms, baselines, core, data, experiments, metrics, plotting

_BASELINE_RANKERS = {
    "anova_f": baselines.rank_anova_f,
    "relieff": baselines.rank_relieff,
    "variance": baselines.rank_variance,
    "mrmr": baselines.rank_mrmr,
    "l1": baselines.rank_l1,
}

_BASELINE_LABELS = {
    "anova_f": "ANOVA-F",
    "relieff": "ReliefF",
    "variance": "Variance",
    "mrmr": "mRMR",
    "l1": "L1-logreg",
}

_DEFAULT_LOADERS = {
    "loan": ("make_loan_toy", {"n": 160}),
    "iris": ("load_iris", {}),
    "wine": ("load_wine", {}),
    "breast_cancer": ("load_breast_cancer", {}),
}


def _resolve_dataset(name: str, config: dict, seed: int):
    for ds_cfg in config.get("datasets", []):
        if ds_cfg["name"] == name:
            return experiments._build_dataset(ds_cfg, seed)
    if name in _DEFAULT_LOADERS:
        loader_name, args = _DEFAULT_LOADERS[name]
        ds_cfg = {"loader": loader_name, "args": args}
        return experiments._build_dataset(ds_cfg, seed)
    raise ValueError(f"Unknown dataset: {name!r}")


def _resolve_baselines(args: argparse.Namespace, config: dict) -> dict:
    """Active {name: ranker_fn} for compare/frontier. A --baselines flag
    overrides; otherwise honor config['baselines'] (falling back to all
    registered rankers if absent)."""
    override = getattr(args, "baselines", None)
    if override:
        cfg = dict(config)
        cfg["baselines"] = override
        return experiments._active_baselines(cfg)
    return experiments._active_baselines(config)


def _parse_agg_arg(agg: str, q: float) -> tuple[str, float]:
    if agg == "quantile":
        return "quantile", q
    return agg, q


def cmd_run(args: argparse.Namespace) -> None:
    config = experiments.load_config(args.config)
    config["seed"] = args.seed

    out_results = Path(args.out) / "results"
    out_figures = Path(args.out) / "figures"
    out_reports = Path(args.out) / "reports"
    for p in (out_results, out_figures, out_reports):
        p.mkdir(parents=True, exist_ok=True)

    print("Running experiments...")
    results = experiments.run_all(config, out_dir=out_results)

    print("Generating figures...")
    method_df = results["method_comparison"]
    for ds_cfg in config["datasets"]:
        name = ds_cfg["name"]
        sub = method_df[method_df["dataset"] == name]
        if len(sub):
            plotting.plot_size_vs_tolerance(sub, out_figures / f"size_vs_tolerance_{name}.png")

        # four frontier figures per dataset: {cumulative, exact} x {max, quantile}
        for agg_entry in config["aggregations"]:
            _, _, agg_label = experiments._parse_agg(agg_entry)
            for conv in ("cumulative", "exact"):
                key = f"frontier_{name}_{agg_label}_{conv}"
                if key in results["budget_frontier"]:
                    plotting.plot_frontier(results["budget_frontier"][key],
                                           out_figures / f"{key}.png", convention=conv)
                    plotting.plot_frontier_log_excess(results["budget_frontier"][key],
                                                      out_figures / f"{key}_logexcess.png")

    # Runtime: single two-panel figure (precompute-vs-n + exact-vs-beam-vs-d)
    plotting.plot_runtime(results["runtime"], results["runtime_exact_vs_beam"], out_figures / "runtime.png")
    plotting.plot_quality_vs_cost(results["method_comparison"], out_figures / "quality_vs_cost.png")

    # Diagnostic figures (Prop. 3 trace, interpretability retention map, ratio CDF)
    plotting.plot_nonmonotonicity_trace(experiments.build_nonmonotonicity_traces(config),
                                        out_figures / "nonmonotonicity_trace.png")
    keep, feat_names, tols = experiments.build_feature_retention(config, dataset="loan")
    plotting.plot_feature_retention(keep, feat_names, tols, out_figures / "feature_retention_loan.png")
    ratios = experiments.build_ratio_cdf(config, dataset="loan")
    plotting.plot_ratio_cdf(ratios, out_figures / "ratio_cdf.png")

    print("Writing report...")
    _write_summary(config, results, out_figures, out_reports)

    print(f"Done. See {out_results}/, {out_figures}/, {out_reports}/summary.md")


BACKGROUND = """
## Background & definitions

For each query point we define its **counterfactual** as the nearest opposite-label
point in the full feature space. We ask how many of the original named features can be
removed while feature-space retrieval still points to (essentially) the same
counterfactual.

Notation: dataset `D = {(x_i, y_i)}`, opposite-label set `O_i = {k : y_k != y_i}`.
- Full distance `D(x_i,x_k) = ||x_i - x_k||_2`; full-space counterfactual
  `c_i = argmin_{k in O_i} D(x_i,x_k)`.
- For a retained feature subset `S`, projected distance `Delta_S(x_i,x_k)` uses only the
  features in `S`; the projected counterfactual is `c_i(S) = argmin_{k in O_i} Delta_S`.
- **Per-query ratio** `rho_i(S) = D(x_i, c_i(S)) / D(x_i, c_i)` (both distances in the
  FULL metric): how much farther the counterfactual retrieved using only `S` is than the
  true nearest one. Always `>= 1`; `= 1` iff `S` preserves that query exactly.
- **Aggregate** `rho(S)` collapses the per-query ratios via `max` (worst query) or
  `quantile_0.95` (95th percentile; ignores the worst 5% of queries).
- **Tolerance `ell`**: a subset is feasible if `rho(S) <= ell` (1.0 = exact preservation,
  1.1 = allow 10% degradation, ...).
- **Problem solved:** minimize `|S|` subject to `rho(S) <= ell`.
- `rho` is NOT monotone in `S` (Prop. 3): removing a feature can worsen then improve it,
  which is why a multi-candidate beam is needed.

**Methods.** EXACT = brute-force optimum (only for d <= 18). BEAM = backward beam descent
keeping k candidate chains (default k=4); the practical solver. greedy = BEAM with k=1
(ablation). mRMR = one interpretable off-the-shelf baseline (redundancy-aware feature
ranking); it does not optimize `rho`. PCA/LDA/random projections are excluded by design
(they produce feature combinations, not actionable named-feature subsets).

**How to read the per-dataset tables.** `size` = features kept (the objective; smaller is
better). `rho` = achieved aggregate ratio (<= ell). `size_gap_vs_exact` = size minus
EXACT's. `rho_gap_vs_exact`: treat with care -- EXACT and a baseline may report different
sizes, so a negative value usually just means the baseline kept MORE features; `size` is
the real quality measure.

**How to read the frontier figures.** x = subset size `m`, y = best `rho` achievable with
`m` features. At `m = d` all methods sit at `rho = 1`. Each method has one curve: EXACT
(bold black) is the ground-truth lower bound; the **viridis curves are the beam at
increasing width** (light = greedy/k=1, darker = wider beams k=2/4/8); the dotted line is
the mRMR baseline.

**Two conventions, two figures per aggregation.** For every methodology we plot the
frontier two ways:

- **cumulative (`<= m`)** -- best `rho` using **at most** `m` features (a running minimum
  over sizes `<= m`). Monotone non-increasing by construction: spending a larger budget can
  never hurt. This answers "how good can I get if I'm allowed up to `m` features?"
- **exact size (`= m`)** -- best `rho` using **exactly** `m` features. Because `rho` is
  non-monotone in `S` (Prop. 3), this curve can rise then fall: adding a feature does not
  always help, so the best size-`(m+1)` subset can be worse than the best size-`m` one.

The cumulative curve is exactly the running minimum of the exact-size curve, so the two
coincide wherever the per-size optimum is also the running optimum (always at `m = d`).
Comparing them shows where "more features available" diverges from "use this exact count."

**Companion log-excess panel (`_logexcess`).** Each frontier figure has a sibling that
replots the same curves with `rho - 1` (the excess distortion above perfect preservation)
on a log y-axis. A straight line there means the distortion decays exponentially toward
perfect preservation as the budget grows, and the fitted slope `-c` is a single-number
"reducibility rate per feature" (`rho - 1 ~ exp(-c m)`). The `-1` matters: a plain `log
rho` axis bends near the floor because `rho` approaches 1, not 0, so subtracting the floor
first is what linearizes the decay. The `rho = 1` endpoints (typically at `m = d`) are
dropped since `log(rho - 1)` is `-inf` there.
"""


def _write_summary(config, results, figures_dir: Path, reports_dir: Path) -> None:
    lines = ["# ACP Toolkit -- Summary Report", "",
             "_This is Part A (method + real-data validation). For a controlled study of how "
             "the data-generating mechanism shapes the frontier -- including the "
             "stochastic-block-model detectability result -- see "
             "`../frontier_study/REPORT.md` (Part B)._", "",
             BACKGROUND]

    # Claims check
    lines += ["## Claims check", ""]
    sanity = results["engine_sanity"]
    n_pass = (sanity["result"] == "pass").sum()
    n_total = len(sanity)
    lines.append(f"- Engine sanity: {n_pass}/{n_total} checks passed "
                  f"(rho(F)=1 for every dataset; canonical examples A/B/C reproduce to the digit).")

    method_df = results["method_comparison"]
    beam_rows = method_df[method_df["method"].str.startswith("BEAM")]
    over = beam_rows[beam_rows["rho"] > beam_rows["ell"] + 1e-9]
    lines.append(f"- Beam soundness: {len(beam_rows) - len(over)}/{len(beam_rows)} BEAM results satisfy rho(S) <= ell.")

    exact_rows = method_df[method_df["method"] == "EXACT"]
    if len(exact_rows):
        nonmono_counts = []
        for ds_cfg in config["datasets"]:
            X, y, names, meta = experiments._build_dataset(ds_cfg, config.get("seed", 0))
            pc = core.precompute(X, y, standardize_=config.get("standardize", True))
            nonmono_counts.append(metrics.count_nonmonotonicity(pc, n_paths=30, seed=config.get("seed", 0)))
        lines.append(f"- Non-monotonicity observed: {sum(nonmono_counts)} direction reversals "
                      f"across random removal paths (sum over datasets) -- evidence for Proposition 2.")

        size_gaps = beam_rows.merge(
            exact_rows[["dataset", "agg", "ell", "size", "rho"]],
            on=["dataset", "agg", "ell"], suffixes=("", "_exact"))
        avg_gap = (size_gaps["size"] - size_gaps["size_exact"]).mean()
        lines.append(f"- Beam approximation gap: avg size gap vs EXACT = {avg_gap:.3f} "
                      f"across {len(size_gaps)} (dataset, agg, ell) instances with d <= {config.get('exact_max_d', 18)}.")

    lines.append("")

    # Per-dataset headline numbers
    for ds_cfg in config["datasets"]:
        name = ds_cfg["name"]
        lines += [f"## Dataset: {name}", ""]
        sub = method_df[method_df["dataset"] == name]
        if len(sub):
            cols = ["agg", "ell", "method", "size", "rho", "size_gap_vs_exact", "rho_gap_vs_exact"]
            present = [c for c in cols if c in sub.columns]
            lines.append(sub[present].round(4).to_markdown(index=False))
            lines.append("")

        # four frontiers per dataset: the cumulative (<= m) and exact-size (= m)
        # convention, for each aggregation. Both carry every methodology.
        for agg_entry in config["aggregations"]:
            _, _, agg_label = experiments._parse_agg(agg_entry)
            for conv in ("cumulative", "exact"):
                fig_path = figures_dir / f"frontier_{name}_{agg_label}_{conv}.png"
                if fig_path.exists():
                    lines.append(f"![frontier {name} {agg_label} {conv}](../figures/{fig_path.name})")
                    lines.append("")
                log_path = figures_dir / f"frontier_{name}_{agg_label}_{conv}_logexcess.png"
                if log_path.exists():
                    lines.append(f"![frontier {name} {agg_label} {conv} log-excess](../figures/{log_path.name})")
                    lines.append("")

        fig_path = figures_dir / f"size_vs_tolerance_{name}.png"
        if fig_path.exists():
            lines.append(f"![size vs tolerance {name}](../figures/{fig_path.name})")
            lines.append("")

    # Log-excess fit-quality table: decay rate c and R^2 for the BEAM (widest beam)
    # and EXACT log-excess fits, per (dataset, aggregation), on the cumulative frontier.
    # Documents every R^2 in the report itself, not only on the _logexcess figures.
    frontiers = results.get("budget_frontier", {})

    def _logexcess_cR2(df, col):
        if col is None or col not in df.columns or not df[col].notna().any():
            return None
        m = df["m"].to_numpy(float)
        excess = df[col].to_numpy(float) - 1.0
        keep = excess > 1e-9                       # drop rho=1 endpoint(s)
        if keep.sum() < 2:
            return None
        fit = plotting._fit_log_excess(m[keep], excess[keep])
        if fit is None:
            return None
        slope, _, r2 = fit
        return (-slope, r2)                         # c = -slope (per-feature decay rate)

    fit_rows = []
    for ds_cfg in config["datasets"]:
        name = ds_cfg["name"]
        for agg_entry in config["aggregations"]:
            _, _, agg_label = experiments._parse_agg(agg_entry)
            df = frontiers.get(f"frontier_{name}_{agg_label}_cumulative")
            if df is None:
                continue
            beam_cols = [c for c in df.columns if c == "greedy (k=1)" or c.startswith("BEAM k=")]
            beam_col = beam_cols[-1] if beam_cols else None     # widest beam
            beam = _logexcess_cR2(df, beam_col)
            exact = _logexcess_cR2(df, "EXACT")
            fit_rows.append({
                "dataset": name, "agg": agg_label,
                "BEAM curve": beam_col or "-",
                "BEAM c": f"{beam[0]:.3f}" if beam else "-",
                "BEAM R^2": f"{beam[1]:.3f}" if beam else "-",
                "EXACT c": f"{exact[0]:.3f}" if exact else "-",
                "EXACT R^2": f"{exact[1]:.3f}" if exact else "-",
            })
    if fit_rows:
        lines += ["## Log-excess fit quality", ""]
        lines.append("Fitted exponential decay `rho - 1 ~ exp(-c m)` of the cumulative frontier "
                     "on a log axis (the `_logexcess` panels). `c` is the per-feature reducibility "
                     "rate; `R^2` is the straight-line fit quality in log-excess space. A high "
                     "`R^2` means the distortion decays cleanly toward perfect preservation. "
                     "The synthetic study `../frontier_study/REPORT.md` (EXP7) dissects what "
                     "governs this same rate `c` -- it falls with the number of noise features "
                     "and is roughly flat in class separation.")
        lines.append("")
        lines.append(pd.DataFrame(fit_rows).to_markdown(index=False))
        lines.append("")

    # Runtime ballpark tables
    if "runtime_summary" in results:
        lines += ["## Runtime (ballpark, ms per solve)", ""]
        lines.append("Ballpark solver wall-clock per method (ms), aggregated over all "
                     "dataset x aggregation x tolerance solves. NOTE: `mean_ms` is "
                     "right-skewed by the one large dataset (breast_cancer, d=30, n=569) "
                     "where BEAM legitimately costs seconds; `median_ms` is the "
                     "representative number.")
        lines.append("")
        lines.append(results["runtime_summary"].round(2).to_markdown(index=False))
        lines.append("")

        if "runtime_by_dataset" in results:
            lines += ["### Per dataset", ""]
            lines.append("BEAM's cost concentrates on breast_cancer (d=30), the regime "
                         "where EXACT cannot run; on the smaller datasets every method "
                         "is milliseconds.")
            lines.append("")
            lines.append(results["runtime_by_dataset"].round(2).to_markdown(index=False))
            lines.append("")

    # Diagnostic figures, each with an explanatory lead-in before the embed.
    lines += ["## Runtime & diagnostics", ""]
    diag_figs = [
        ("runtime.png",
         "Left panel: one-time precompute cost O(n^2 d) vs n. Right panel: solver "
         "wall-clock vs d (log scale) -- EXACT grows exponentially and stops at the "
         "largest d <= 18, while BEAM stays cheap."),
        ("quality_vs_cost.png",
         "Each method as one point: median runtime (x, log) vs median subset size (y); "
         "medians so the one large dataset does not skew the typical cost. Lower-left is "
         "better; BEAM aims to match EXACT's size at a fraction of the cost."),
        ("nonmonotonicity_trace.png",
         "rho as features are removed one at a time. 'synthetic' is a constructed "
         "instance designed to make rho zigzag; 'wine' is the real dataset. Both show "
         "rho is non-monotone (Prop. 3)."),
        ("feature_retention_loan.png",
         "Which named loan features BEAM keeps (dark) vs drops (light) as ell loosens. "
         "NOTE: features are standardized to equal scale, so even noise features affect "
         "the distance geometry and are often retained -- counterfactual preservation is "
         "not the same as predictive importance."),
        ("ratio_cdf.png",
         "Distribution of per-query ratios rho_i for one subset, with max and 95th "
         "percentile marked -- shows why the 'max' and 'quantile_0.95' aggregations differ."),
    ]
    for fig_name, lead_in in diag_figs:
        if (figures_dir / fig_name).exists():
            lines.append(lead_in)
            lines.append("")
            lines.append(f"![{fig_name}](../figures/{fig_name})")
            lines.append("")

    (reports_dir / "summary.md").write_text("\n".join(lines))


def cmd_compare(args: argparse.Namespace) -> None:
    config = experiments.load_config(args.config)
    X, y, names, meta = _resolve_dataset(args.dataset, config, args.seed)
    pc = core.precompute(X, y, standardize_=not args.no_standardize)
    agg, q = _parse_agg_arg(args.agg, args.q)
    exact_max_d = config.get("exact_max_d", 18)

    rows = []

    if pc.d <= exact_max_d:
        exact = algorithms.solve_exact(pc, args.ell, agg, q, max_d=exact_max_d)
        rows.append(("EXACT (optimal)", exact))

    beam = algorithms.solve_beam(pc, args.ell, agg, q, k=args.k)
    rows.append((f"BEAM k={args.k}", beam))

    greedy = algorithms.solve_greedy(pc, args.ell, agg, q)
    rows.append(("greedy", greedy))

    for bname, ranker in _resolve_baselines(args, config).items():
        t0 = time.perf_counter()
        ranking = ranker(pc)
        S, size, r = experiments._smallest_feasible_baseline(pc, ranking, args.ell, agg, q)
        runtime_s = time.perf_counter() - t0
        label = _BASELINE_LABELS.get(bname, bname)
        rows.append((label, algorithms.Result(frozenset(S), size, r, bname, runtime_s, None)))

    header = f"{'method':<18}{'size':<6}{'rho':<9}{'runtime':<10}subset"
    print(header)
    for method, res in rows:
        subset_str = "{" + ", ".join(names[j] for j in sorted(res.subset)) + "}"
        print(f"{method:<18}{res.size:<6}{res.rho:<9.4f}{res.runtime_s * 1000:>6.0f}ms   {subset_str}")


def cmd_frontier(args: argparse.Namespace) -> None:
    config = experiments.load_config(args.config)
    X, y, names, meta = _resolve_dataset(args.dataset, config, args.seed)
    pc = core.precompute(X, y, standardize_=not args.no_standardize)
    agg, q = _parse_agg_arg(args.agg, args.q)
    agg_label = agg if agg == "max" else f"quantile_{q}"
    exact_max_d = config.get("exact_max_d", 18)
    exact_ok = pc.d <= exact_max_d

    ks = config.get("beam_widths", [1, 2, 4, 8])
    cum_df, exact_df = metrics.frontier_by_convention(
        pc, ks=ks, budgets=list(range(1, pc.d + 1)), agg=agg, q=q,
        include_exact=exact_ok, baseline_names=list(_resolve_baselines(args, config).keys()))
    if not exact_ok:
        cum_df.insert(1, "EXACT", np.nan)
        exact_df.insert(1, "EXACT", np.nan)

    out_results = Path(args.out) / "results"
    out_figures = Path(args.out) / "figures"
    out_results.mkdir(parents=True, exist_ok=True)
    out_figures.mkdir(parents=True, exist_ok=True)

    written = []
    for conv, df in (("cumulative", cum_df), ("exact", exact_df)):
        key = f"frontier_{args.dataset}_{agg_label}_{conv}"
        csv_path = out_results / f"{key}.csv"
        png_path = out_figures / f"{key}.png"
        df.to_csv(csv_path, index=False)
        plotting.plot_frontier(df, png_path, convention=conv)
        logexcess_path = out_figures / f"{key}_logexcess.png"
        plotting.plot_frontier_log_excess(df, logexcess_path)
        written += [str(png_path), str(logexcess_path)]
    print("Wrote " + ", ".join(written))


def cmd_test(args: argparse.Namespace) -> None:
    import pytest
    raise SystemExit(pytest.main(["-q"] + args.pytest_args))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m acp.cli")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="run all experiments")
    p_run.add_argument("--config", default="configs/default.yaml")
    p_run.add_argument("--out", default=".")
    p_run.add_argument("--seed", type=int, default=0)
    p_run.set_defaults(func=cmd_run)

    p_compare = sub.add_parser("compare", help="single dataset comparison")
    p_compare.add_argument("--config", default="configs/default.yaml")
    p_compare.add_argument("--dataset", required=True)
    p_compare.add_argument("--agg", default="max", choices=["max", "quantile", "mean"])
    p_compare.add_argument("--q", type=float, default=0.95)
    p_compare.add_argument("--ell", type=float, default=1.10)
    p_compare.add_argument("--k", type=int, default=4)
    p_compare.add_argument("--seed", type=int, default=0)
    p_compare.add_argument("--no-standardize", action="store_true")
    p_compare.add_argument("--baselines", nargs="*", default=None,
                            help="override config baselines, e.g. --baselines mrmr relieff")
    p_compare.set_defaults(func=cmd_compare)

    p_frontier = sub.add_parser("frontier", help="single dataset frontier")
    p_frontier.add_argument("--config", default="configs/default.yaml")
    p_frontier.add_argument("--dataset", required=True)
    p_frontier.add_argument("--agg", default="max", choices=["max", "quantile", "mean"])
    p_frontier.add_argument("--q", type=float, default=0.95)
    p_frontier.add_argument("--k", type=int, default=4)
    p_frontier.add_argument("--out", default=".")
    p_frontier.add_argument("--seed", type=int, default=0)
    p_frontier.add_argument("--no-standardize", action="store_true")
    p_frontier.add_argument("--baselines", nargs="*", default=None,
                             help="override config baselines, e.g. --baselines mrmr relieff")
    p_frontier.set_defaults(func=cmd_frontier)

    p_test = sub.add_parser("test", help="run pytest")
    p_test.add_argument("pytest_args", nargs=argparse.REMAINDER)
    p_test.set_defaults(func=cmd_test)

    return parser


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
