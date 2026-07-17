"""Figure generation. Each function reads a results dataframe and writes a
PNG to `figures/`. Uses the non-interactive Agg backend."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_BASELINE_COLORS = {
    "anova_f": "tab:orange",
    "relieff": "tab:green",
    "variance": "tab:purple",
    "mrmr": "tab:red",
    "l1": "tab:brown",
}


def _ensure_parent(out: str | Path) -> Path:
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


_CONVENTION_LABEL = {
    "cumulative": "cumulative: best rho with <= m features (monotone)",
    "exact": "exact size: best rho with exactly m features (non-monotone)",
}


def plot_frontier(df: pd.DataFrame, out: str | Path, convention: str = "cumulative") -> Path:
    """Frontier (rho vs budget m) for one (dataset, aggregation) under a single
    convention. Every methodology gets one curve: EXACT (bold black, the
    ground-truth method), every beam width along a viridis ramp (light =
    greedy/k=1, dark = widest), and each baseline as a dotted colored line.

    `convention` selects which frame this is -- "cumulative" (<= m, monotone) or
    "exact" (= m exact size, can rise then fall). It only affects the title; the
    caller passes the matching dataframe."""
    out = _ensure_parent(out)
    fig, ax = plt.subplots(figsize=(7, 5))
    m = df["m"]

    beam_cols = [c for c in df.columns if c == "greedy (k=1)" or c.startswith("BEAM k=")]
    cmap = matplotlib.colormaps["viridis"]
    for i, col in enumerate(beam_cols):
        frac = i / max(1, len(beam_cols) - 1)
        ax.plot(m, df[col], color=cmap(0.15 + 0.7 * frac), linewidth=1.8,
                marker="o", markersize=3, zorder=3, label=col)

    if "EXACT" in df.columns and df["EXACT"].notna().any():
        ax.plot(m, df["EXACT"], color="black", linewidth=2.5, zorder=4, label="EXACT")

    handled = set(beam_cols) | {"m", "EXACT"}
    for col in df.columns:
        if col in handled:
            continue
        ax.plot(m, df[col], color=_BASELINE_COLORS.get(col, None), linewidth=1.2,
                linestyle=":", marker="o", markersize=3, zorder=2, label=col)

    ax.axhline(1.0, color="gray", linewidth=1, alpha=0.6, label="rho=1")
    ax.set_xlabel("subset size (budget m)")
    ax.set_ylabel("rho(S)")
    ax.set_title("Preservation ratio vs budget\n(" + _CONVENTION_LABEL.get(convention, convention) + ")")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _fit_log_excess(mvals: np.ndarray, excess: np.ndarray):
    """Fit log(excess) ~ a + b*m (model: rho - 1 ~ exp(b*m), so the per-feature
    decay rate is c = -b). Returns (slope b, intercept a, R^2) or None when
    there are fewer than two points to fit."""
    if mvals.size < 2:
        return None
    y = np.log(excess)
    b, a = np.polyfit(mvals, y, 1)
    yhat = a + b * mvals
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return float(b), float(a), r2


def plot_frontier_log_excess(df: pd.DataFrame, out: str | Path) -> Path:
    """Companion to `plot_frontier`: the SAME frontier curves but with the
    *excess* distortion `rho - 1` on a log y-axis. On a linear-rho axis the
    decay toward perfect preservation flattens against the floor of 1; a plain
    `log rho` axis bends too (rho asymptotes to 1, not 0). Subtracting that
    floor first straightens an exponential decay `rho - 1 ~ exp(-c m)` into a
    line whose slope `-c` is a per-feature reducibility rate.

    The `rho = 1` points (typically at `m = d`) are masked out because
    `log(rho - 1) = -inf` there. Reuses the exact color/label scheme of
    `plot_frontier` (bold black EXACT, viridis beam ramp, dotted baselines) so
    the two figures are directly comparable. For the EXACT and beam curves a
    fitted decay line is overlaid (dotted) and its slope/R^2 folded into the
    legend label."""
    out = _ensure_parent(out)
    fig, ax = plt.subplots(figsize=(7, 5))
    m = df["m"].to_numpy(dtype=float)
    tol = 1e-9

    def _excess(col):
        e = df[col].to_numpy(dtype=float) - 1.0
        keep = e > tol  # drop rho=1 (log(rho-1) = -inf) and any numerical noise
        return e, keep

    beam_cols = [c for c in df.columns if c == "greedy (k=1)" or c.startswith("BEAM k=")]
    cmap = matplotlib.colormaps["viridis"]
    for i, col in enumerate(beam_cols):
        frac = i / max(1, len(beam_cols) - 1)
        color = cmap(0.15 + 0.7 * frac)
        e, keep = _excess(col)
        fit = _fit_log_excess(m[keep], e[keep])
        label = col if fit is None else f"{col} (slope {fit[0]:.2f}, R2 {fit[2]:.2f})"
        ax.plot(m[keep], e[keep], color=color, linewidth=1.8, marker="o",
                markersize=3, zorder=3, label=label)
        if fit is not None:
            ax.plot(m[keep], np.exp(fit[1] + fit[0] * m[keep]), color=color,
                    linewidth=1.0, linestyle=":", zorder=3)

    if "EXACT" in df.columns and df["EXACT"].notna().any():
        e, keep = _excess("EXACT")
        fit = _fit_log_excess(m[keep], e[keep])
        label = "EXACT" if fit is None else f"EXACT (slope {fit[0]:.2f}, R2 {fit[2]:.2f})"
        ax.plot(m[keep], e[keep], color="black", linewidth=2.5, zorder=4, label=label)
        if fit is not None:
            ax.plot(m[keep], np.exp(fit[1] + fit[0] * m[keep]), color="black",
                    linewidth=1.0, linestyle=":", zorder=4)

    handled = set(beam_cols) | {"m", "EXACT"}
    for col in df.columns:
        if col in handled:
            continue
        e, keep = _excess(col)
        ax.plot(m[keep], e[keep], color=_BASELINE_COLORS.get(col, None), linewidth=1.2,
                linestyle=":", marker="o", markersize=3, zorder=2, label=col)

    ax.set_yscale("log")
    ax.set_xlabel("subset size m")
    ax.set_ylabel("rho - 1  (log)")
    ax.set_title("Excess preservation ratio (log) vs budget")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_size_vs_tolerance(df: pd.DataFrame, out: str | Path) -> Path:
    """Subset size vs ell, methods vs exact, side-by-side panels for max vs
    quantile aggregation. Expects `df` to be `method_comparison.csv` filtered
    to a single dataset."""
    out = _ensure_parent(out)
    aggs = sorted(df["agg"].unique())
    fig, axes = plt.subplots(1, len(aggs), figsize=(6 * len(aggs), 4.5), squeeze=False)
    axes = axes[0]

    for ax, agg in zip(axes, aggs):
        sub = df[df["agg"] == agg]
        for method in sub["method"].unique():
            msub = sub[sub["method"] == method].sort_values("ell")
            style = "-" if method == "EXACT" else "--" if method.startswith("BEAM") else ":"
            color = "black" if method == "EXACT" else None
            label = "greedy (k=1)" if method == "greedy" else method
            ax.plot(msub["ell"], msub["size"], style, marker="o", markersize=3, label=label, color=color)
        ax.set_xlabel("tolerance (ell)")
        ax.set_ylabel("subset size")
        ax.set_title(f"agg = {agg}")
        ax.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_frontier_beamwidth(df: pd.DataFrame, out: str | Path) -> Path:
    """Frontier (rho vs budget m) traced once per beam width, EXACT overlaid.
    Beam widths colored along a viridis ramp (light=greedy -> dark=widest)."""
    out = _ensure_parent(out)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    m = df["m"]
    beam_cols = [c for c in df.columns if c == "greedy (k=1)" or c.startswith("BEAM k=")]
    cmap = matplotlib.colormaps["viridis"]
    for i, col in enumerate(beam_cols):
        frac = i / max(1, len(beam_cols) - 1)
        ax.plot(m, df[col], color=cmap(0.15 + 0.7 * frac), linewidth=1.8, marker="o", markersize=3, label=col)
    if "EXACT" in df.columns and df["EXACT"].notna().any():
        ax.plot(m, df["EXACT"], color="black", linewidth=2.5, label="EXACT")
    ax.axhline(1.0, color="gray", linewidth=1, alpha=0.6, label="rho=1")
    ax.set_xlabel("subset size (budget m)")
    ax.set_ylabel("rho(S)")
    ax.set_title("Preservation ratio vs budget, by beam width")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_beamwidth(df: pd.DataFrame, out: str | Path) -> Path:
    """% optimal and avg size gap vs beam width k (bar).

    DEPRECATED (CHANGE_SPEC Part 3): the beamwidth-stress figure was retired
    because ~95% of stress instances were trivially non-reducible so all k tie
    at 100%. Kept (unregistered) for reference; `plot_frontier_beamwidth` is
    the live beam-width figure."""
    out = _ensure_parent(out)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    axes[0].bar(df["method"], df["pct_optimal"], color="tab:blue")
    axes[0].set_ylabel("% optimal (size matches exact)")
    axes[0].set_title("Beam width vs optimality")
    axes[0].tick_params(axis="x", rotation=30)

    axes[1].bar(df["method"], df["avg_size_gap"], color="tab:orange", label="avg size gap")
    axes[1].plot(df["method"], df["worst_size_gap"], "k^-", label="worst size gap")
    axes[1].set_ylabel("size gap vs exact")
    axes[1].set_title("Beam width vs size gap")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_planted_recovery(df: pd.DataFrame, out: str | Path) -> Path:
    """Recovery-rate heatmap over (d, noise), faceted by k (averaged over
    m_informative).

    DEPRECATED (CHANGE_SPEC Part 3): retired because the planted S* is not
    counterfactual-preserving under rho, so recovery is trivially 0. Kept
    (unregistered) for reference."""
    out = _ensure_parent(out)
    ks = sorted(df["k"].unique())
    fig, axes = plt.subplots(1, len(ks), figsize=(4.5 * len(ks), 4), squeeze=False)
    axes = axes[0]

    ds = sorted(df["d"].unique())
    noises = sorted(df["noise"].unique())

    for ax, k in zip(axes, ks):
        sub = df[df["k"] == k]
        grid = np.full((len(noises), len(ds)), np.nan)
        for i, noise in enumerate(noises):
            for j, d in enumerate(ds):
                cell = sub[(sub["noise"] == noise) & (sub["d"] == d)]
                if len(cell):
                    grid[i, j] = cell["recovery_rate"].mean()

        im = ax.imshow(grid, vmin=0, vmax=1, cmap="viridis", aspect="auto", origin="lower")
        ax.set_xticks(range(len(ds)))
        ax.set_xticklabels(ds)
        ax.set_yticks(range(len(noises)))
        ax.set_yticklabels(noises)
        ax.set_xlabel("d")
        ax.set_ylabel("noise")
        ax.set_title(f"k={k}")
        fig.colorbar(im, ax=ax, label="recovery rate")

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_runtime(rt_df: pd.DataFrame, evb_df: pd.DataFrame, out: str | Path) -> Path:
    """Two-panel runtime figure. Left: precompute time vs n (largest d) with an
    O(n^2) slope guide. Right: exact vs beam wall-clock vs d on a log-y axis,
    showing exact's combinatorial blow-up against the far-flatter beam curves."""
    out = _ensure_parent(out)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Left: precompute scaling vs n (largest d), with O(n^2) guide
    d_max = rt_df["d"].max()
    sub = rt_df[rt_df["d"] == d_max].groupby("n", as_index=False)["precompute_s"].mean()
    axes[0].loglog(sub["n"], sub["precompute_s"], "o-", label=f"measured (d={d_max})")
    if len(sub) >= 2 and sub["n"].iloc[0] > 0 and sub["precompute_s"].iloc[0] > 0:
        n0, t0 = sub["n"].iloc[0], sub["precompute_s"].iloc[0]
        axes[0].loglog(sub["n"], t0 * (sub["n"] / n0) ** 2, "k--", label="O(n^2) guide")
    axes[0].set_xlabel("n")
    axes[0].set_ylabel("precompute time (s)")
    axes[0].set_title("Precompute scaling")
    axes[0].legend(fontsize=8)

    # Right: exact vs beam wall-clock vs d (log-y)
    axes[1].semilogy(evb_df["d"], evb_df["exact_s"], "k-o", linewidth=2.5, label="EXACT")
    for col in [c for c in evb_df.columns if c.startswith("beam_k")]:
        k = col.replace("beam_k", "").replace("_s", "")
        axes[1].semilogy(evb_df["d"], evb_df[col], "--o", markersize=3, label=f"BEAM k={k}")
    axes[1].set_xlabel("d (number of features)")
    axes[1].set_ylabel("wall-clock (s, log)")
    axes[1].set_title("Exact vs beam scaling")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_quality_vs_cost(method_df: pd.DataFrame, out: str | Path, agg: str = "max") -> Path:
    """Quality-vs-cost Pareto: each method placed by median runtime (x, log ms)
    vs median subset size (y, smaller = more reduction), pooled over the chosen
    aggregation's instances.

    Median (not mean) so the one large dataset (breast_cancer, d=30) where BEAM
    legitimately costs 8-12 s does not skew the typical cost. Pooled only over
    (dataset, ell) instances where EXACT ran (d <= exact_max_d), so every method
    is summarized over identical instances -- otherwise EXACT's summary would
    exclude the large-d datasets that inflate the heuristics', an
    apples-to-oranges comparison."""
    out = _ensure_parent(out)
    sub = method_df[method_df["agg"] == agg]
    exact_keys = set(map(tuple, sub[sub["method"] == "EXACT"][["dataset", "ell"]].values))
    if exact_keys:
        mask = sub.apply(lambda r: (r["dataset"], r["ell"]) in exact_keys, axis=1)
        sub = sub[mask]
    g = sub.groupby("method").agg(size=("size", "median"), runtime_s=("runtime_s", "median")).reset_index()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for _, r in g.iterrows():
        ax.scatter(r["runtime_s"] * 1000, r["size"], s=60)
        ax.annotate(r["method"], (r["runtime_s"] * 1000, r["size"]), fontsize=8,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("median runtime (ms)")
    ax.set_ylabel("median subset size (smaller = more reduction)")
    ax.set_title(f"Quality vs cost (agg={agg}, pooled, median)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_nonmonotonicity_trace(traces: dict, out: str | Path) -> Path:
    """One line per trace: rho(S) as features are removed one at a time.
    A rise-then-fall demonstrates non-monotonicity of rho (Prop. 3)."""
    out = _ensure_parent(out)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for label, rhos in traces.items():
        ax.plot(range(len(rhos)), rhos, "-o", markersize=3, label=label)
    ax.axhline(1.0, color="gray", alpha=0.6, linewidth=1)
    ax.set_xlabel("number of features removed")
    ax.set_ylabel("rho(S)")
    ax.set_title("Non-monotonicity of rho under feature removal (Prop. 3)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_feature_retention(keep_matrix, feature_names, tolerances, out: str | Path) -> Path:
    """Heatmap of which features BEAM retains (1) vs drops (0) across tolerances."""
    out = _ensure_parent(out)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    im = ax.imshow(keep_matrix, aspect="auto", cmap="Greens", vmin=0, vmax=1)
    ax.set_xticks(range(len(tolerances)))
    ax.set_xticklabels(tolerances)
    ax.set_yticks(range(len(feature_names)))
    ax.set_yticklabels(feature_names)
    ax.set_xlabel("tolerance (ell)")
    ax.set_title("Features retained by BEAM (loan)")
    fig.colorbar(im, ax=ax, label="kept (1) / dropped (0)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_ratio_cdf(ratios, out: str | Path, q: float = 0.95) -> Path:
    """CDF of per-query rho_i for a fixed subset, with vertical markers at the
    max and the q-th quantile -- explains the max-vs-quantile aggregation gap."""
    out = _ensure_parent(out)
    ratios = np.sort(np.asarray(ratios, dtype=float))
    cdf = np.arange(1, len(ratios) + 1) / len(ratios)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.step(ratios, cdf, where="post")
    qv = float(np.quantile(ratios, q))
    mx = float(ratios[-1])
    ax.axvline(qv, color="tab:orange", linestyle="--", label=f"quantile_{q} = {qv:.3f}")
    ax.axvline(mx, color="tab:red", linestyle=":", label=f"max = {mx:.3f}")
    ax.set_xlabel("per-query ratio rho_i")
    ax.set_ylabel("CDF")
    ax.set_title("Per-query preservation ratio CDF")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
