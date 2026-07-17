import numpy as np
import pytest

from acp import algorithms, metrics
from acp.core import precompute
from acp.data import make_loan_toy, make_planted_subset


@pytest.fixture(scope="module")
def pc():
    X, y, _, _ = make_loan_toy(n=120, seed=0)
    return precompute(X, y)


def test_frontier_exact_and_beam_monotone_in_budget(pc):
    df = metrics.frontier(pc, ["EXACT", "BEAM"], budgets=list(range(1, pc.d + 1)))
    # cumulative-min columns must be non-increasing as budget grows
    assert (df["EXACT"].diff().dropna() <= 1e-9).all()
    assert (df["BEAM"].diff().dropna() <= 1e-9).all()
    # EXACT is always <= BEAM
    assert (df["EXACT"] <= df["BEAM"] + 1e-9).all()


def test_frontier_includes_baselines(pc):
    df = metrics.frontier(pc, ["EXACT", "BEAM", "anova_f", "variance"], budgets=[1, 2, 3])
    # each baseline now emits a cumulative-min line column plus a __raw overlay
    assert set(df.columns) == {
        "m", "EXACT", "BEAM",
        "anova_f", "anova_f__raw",
        "variance", "variance__raw",
    }
    assert (df["m"] == [1, 2, 3]).all()


def test_frontier_baseline_line_is_cumulative_min(pc):
    df = metrics.frontier(pc, ["mrmr"], budgets=list(range(1, pc.d + 1)))
    # the comparison line is non-increasing in budget (fair vs EXACT/BEAM)...
    assert (df["mrmr"].diff().dropna() <= 1e-9).all()
    # ...and never exceeds the raw top-m value at the same budget
    assert (df["mrmr"] <= df["mrmr__raw"] + 1e-9).all()


def test_frontier_by_convention_columns_and_relation(pc):
    ks = [1, 2, 4, 8]
    cum_df, exact_df = metrics.frontier_by_convention(
        pc, ks=ks, budgets=list(range(1, pc.d + 1)), baseline_names=["mrmr"])
    expected = {"m", "EXACT", "greedy (k=1)", "BEAM k=2", "BEAM k=4", "BEAM k=8", "mrmr"}
    assert set(cum_df.columns) == expected
    assert set(exact_df.columns) == expected

    methods = ["EXACT", "greedy (k=1)", "BEAM k=2", "BEAM k=4", "BEAM k=8", "mrmr"]
    for col in methods:
        # exact-size is never below the cumulative running min, pointwise...
        assert (exact_df[col] >= cum_df[col] - 1e-12).all()
        # ...the cumulative column IS the running min of the exact-size one...
        assert np.allclose(cum_df[col].values, np.minimum.accumulate(exact_df[col].values))
        # ...cumulative is monotone non-increasing...
        assert (cum_df[col].diff().dropna() <= 1e-9).all()
        # ...and they coincide at m = d (full feature set).
        assert exact_df[col].iloc[-1] == pytest.approx(cum_df[col].iloc[-1])


def test_exact_size_demo_frontier_rises_then_falls():
    """The make_exact_size_nonmonotone reference instance: the EXACT method's
    exact-size (= m) curve rises (m=1 -> m=2) then falls (m=2 -> m=3), while its
    cumulative (<= m) curve stays flat -- so the two conventions differ."""
    from acp.data import make_exact_size_nonmonotone

    X, y, names, meta = make_exact_size_nonmonotone()
    pc = precompute(X, y)  # standardized (pipeline default); rise survives it
    cum_df, exact_df = metrics.frontier_by_convention(pc, ks=[1, 2], budgets=[1, 2, 3])
    es = exact_df["EXACT"].values
    cum = cum_df["EXACT"].values
    assert es[1] > es[0] + 1e-6        # exact-size rises at m=2
    assert es[2] < es[1] - 1e-6        # exact-size falls at m=3
    assert es[1] > cum[1] + 1e-6       # exact-size strictly above cumulative at m=2
    assert (es >= cum - 1e-12).all()   # never below the cumulative min
    assert es[-1] == pytest.approx(cum[-1])  # coincide at m = d
    assert cum == pytest.approx([1.0, 1.0, 1.0])  # cumulative stays flat at rho=1


def test_frontier_beamwidths_monotone_in_k(pc):
    ks = [1, 2, 4, 8]
    df = metrics.frontier_beamwidths(pc, ks=ks, budgets=list(range(1, pc.d + 1)))
    cols = ["greedy (k=1)", "BEAM k=2", "BEAM k=4", "BEAM k=8"]
    assert "EXACT" in df.columns
    assert all(c in df.columns for c in cols)
    # at each budget, wider beams are no worse than narrower ones, and EXACT
    # is the floor (allow tiny float slack)
    for a, b in zip(cols, cols[1:]):
        assert (df[a] >= df[b] - 1e-6).all()
    assert (df["BEAM k=8"] >= df["EXACT"] - 1e-6).all()


def test_optimality_gap_arithmetic(pc):
    exact = algorithms.solve_exact(pc, ell=1.1, max_d=20)
    beam = algorithms.solve_beam(pc, ell=1.1, k=1)
    gap = metrics.optimality_gap(beam, exact)
    assert gap["size_gap"] == beam.size - exact.size
    assert gap["rho_gap"] == pytest.approx(beam.rho - exact.rho)


def test_count_nonmonotonicity_nonnegative(pc):
    count = metrics.count_nonmonotonicity(pc, n_paths=10, seed=0)
    assert count >= 0


def test_runtime_scaling_shape():
    def make_data_fn(n, d, seed):
        X, y, _, _ = make_planted_subset(n=n, d=d, m_informative=2, noise=0.0, seed=seed)
        return X, y

    df = metrics.runtime_scaling(make_data_fn, ns=[10, 20], ds=[4], ks=[1, 2], seed=0)
    assert set(df.columns) == {"n", "d", "k", "precompute_s", "descent_s"}
    assert len(df) == 2 * 1 * 2


def test_weighted_bound_is_unimplemented_stub():
    with pytest.raises(NotImplementedError):
        metrics.weighted_bound()
