import numpy as np
import pytest

from acp import core
from acp.core import IncrementalEvaluator, precompute, rho


# ---------------------------------------------------------------------------
# Canonical regression examples (Build Spec §7)
# ---------------------------------------------------------------------------

def test_example_a_redundant_constant_feature():
    """4 points, 2 features, f2 == 9 (constant)."""
    X = np.array([[0.0, 9.0], [1.0, 9.0], [5.0, 9.0], [6.0, 9.0]])
    y = np.array([0, 1, 0, 1])
    pc = precompute(X, y, standardize_=False)

    # gap on f2 is exactly 0 for all pairs
    assert np.allclose(pc.gaps[:, :, 1], 0.0)

    # dropping f2 leaves rho unchanged
    rho_full = rho(pc, [0, 1])
    rho_drop_f2 = rho(pc, [0])
    assert rho_full == pytest.approx(rho_drop_f2)

    # smallest preserving set is {f1} (size 1)
    from acp.algorithms import solve_exact
    result = solve_exact(pc, ell=1.0, max_d=20)
    assert result.subset == frozenset({0})
    assert result.size == 1


def test_example_b_non_monotone_flip():
    """One query with per-feature gaps delta = (+1, -3, +3) over 3 features.

    {f1,f2,f3} -> +1 preserved (rho=1)
    {f1,f2}    -> -2 broken   (rho = 2/sqrt(3))
    {f1}       -> +1 restored (rho=1)
    """
    X = np.array([
        [0.0, 0.0, 0.0],                 # query (label 0)
        [0.0, np.sqrt(3.0), 0.0],        # c_full (label 1)
        [1.0, 0.0, np.sqrt(3.0)],        # competitor (label 1)
        [100.0, 100.0, 100.0],           # filler (label 0)
    ])
    y = np.array([0, 1, 1, 0])
    pc = precompute(X, y, standardize_=False)

    # sanity: c_full[0] is point 1, gaps match the stated delta
    assert pc.c_full[0] == 1
    assert np.allclose(pc.gaps[0, 2, :], [1.0, -3.0, 3.0])

    assert rho(pc, [0, 1, 2]) == pytest.approx(1.0)
    assert rho(pc, [0, 1]) == pytest.approx(2.0 / np.sqrt(3.0))
    assert rho(pc, [0]) == pytest.approx(1.0)

    # greedy (k=1) can fail to reach {f1} while beam (k>=2) reaches it
    from acp.algorithms import solve_beam, solve_greedy
    greedy = solve_greedy(pc, ell=1.0)
    beam2 = solve_beam(pc, ell=1.0, k=2)

    # both reach an optimal size-1 set with rho == 1 ...
    assert greedy.size == 1 and greedy.rho == pytest.approx(1.0)
    assert beam2.size == 1 and beam2.rho == pytest.approx(1.0)

    # ... but greedy never visits {f1} (feature 0), while beam k=2's final
    # beam (replicated here via the same incremental mechanism) does.
    assert greedy.subset != frozenset({0})

    final_beam_sets = _final_beam_sets(pc, ell=1.0, k=2)
    assert frozenset({0}) in final_beam_sets


def _final_beam_sets(pc, ell, k):
    """Minimal re-implementation of one beam-descent path, used only to
    confirm {f1} is reachable for k>=2 (Example B)."""
    from acp.algorithms import _clone_evaluator

    F = frozenset(range(pc.d))
    ev0 = IncrementalEvaluator(pc, "max", 0.95)
    ev0.start_full()
    beam = [(F, ev0)]
    visited = {F}

    while any(len(S) > 1 for S, _ in beam):
        candidates = []
        for S, ev in beam:
            if len(S) <= 1:
                continue
            for f in sorted(S):
                ev.remove(f)
                r2 = ev.current_rho()
                ev.add(f)
                S2 = S - {f}
                if S2 in visited:
                    continue
                visited.add(S2)
                candidates.append((S2, r2, ev, f))

        if not candidates:
            break
        candidates.sort(key=lambda c: c[1])
        new_beam = []
        for S2, r2, ev, f in candidates[:k]:
            ev2 = _clone_evaluator(ev)
            ev2.remove(f)
            new_beam.append((S2, ev2))
        beam = new_beam

    return {S for S, _ in beam}


def test_example_c_forward_style_decoy():
    """Query at origin, counterfactual P=(4,4,4), competitors A,B,C with
    gaps A=(-3,3,3), B=(3,-3,3), C=(2,2,-3)."""
    P = (4.0, 4.0, 4.0)
    A = (np.sqrt(13.0), np.sqrt(19.0), np.sqrt(19.0))
    B = (np.sqrt(19.0), np.sqrt(13.0), np.sqrt(19.0))
    C = (np.sqrt(18.0), np.sqrt(18.0), np.sqrt(13.0))
    X = np.array([(0.0, 0.0, 0.0), P, A, B, C])
    y = np.array([0, 1, 1, 1, 1])
    pc = precompute(X, y, standardize_=False)

    assert pc.c_full[0] == 1  # P is the full-space counterfactual

    expected = {
        frozenset({2}): 1.010,
        frozenset({0}): 1.031,
        frozenset({1}): 1.031,
        frozenset({0, 1}): 1.000,
        frozenset({0, 2}): 1.010,
        frozenset({1, 2}): 1.010,
    }
    for S, exp_val in expected.items():
        assert rho(pc, S) == pytest.approx(exp_val, abs=1e-3)

    from acp.algorithms import solve_beam, solve_exact
    exact = solve_exact(pc, ell=1.0, max_d=20)
    assert exact.subset == frozenset({0, 1})
    assert exact.size == 2

    beam = solve_beam(pc, ell=1.0, k=4)
    assert beam.subset == frozenset({0, 1})
    assert beam.size == 2


# ---------------------------------------------------------------------------
# Correctness / acceptance criteria
# ---------------------------------------------------------------------------

def _make_dataset(n=40, d=6, seed=0):
    from acp.data import make_planted_subset
    X, y, _, _ = make_planted_subset(n=n, d=d, m_informative=3, noise=0.05, seed=seed)
    return X, y


def test_rho_full_set_is_one():
    X, y = _make_dataset()
    pc = precompute(X, y)
    assert rho(pc, range(pc.d)) == pytest.approx(1.0)


def test_rho_empty_set_is_inf():
    X, y = _make_dataset()
    pc = precompute(X, y)
    assert rho(pc, []) == float("inf")


def test_incremental_matches_from_scratch():
    X, y = _make_dataset(n=30, d=8, seed=1)
    pc = precompute(X, y)
    rng = np.random.default_rng(0)

    for _ in range(1000):
        size = rng.integers(1, pc.d + 1)
        S = rng.choice(pc.d, size=size, replace=False)

        ev = IncrementalEvaluator(pc, "max", 0.95)
        ev.start_full()
        for f in range(pc.d):
            if f not in S:
                ev.remove(f)

        got = ev.current_rho()
        want = rho(pc, S, "max", 0.95)
        assert got == pytest.approx(want, abs=1e-9)


def test_ties_resolve_to_smallest_index():
    """Two points equidistant from the query; argmin should pick the
    smaller index (c_full tie-break)."""
    X = np.array([
        [0.0, 0.0],
        [1.0, 0.0],   # label 1, dist^2 = 1
        [0.0, 1.0],   # label 1, dist^2 = 1 (tie)
        [5.0, 5.0],   # label 0
    ])
    y = np.array([0, 1, 1, 0])
    pc = precompute(X, y, standardize_=False)
    assert pc.c_full[0] == 1  # smallest index among the tied competitors


def test_memory_guard_low_memory_matches_dense():
    X, y = _make_dataset(n=20, d=5, seed=2)
    pc_dense = precompute(X, y)
    assert not pc_dense.low_memory

    pc_low = precompute(X, y)
    pc_low.low_memory = True
    pc_low.gaps = None
    pc_low.sq = None

    for S in ([0], [0, 1], [1, 2, 3], list(range(pc_dense.d))):
        assert rho(pc_low, S) == pytest.approx(rho(pc_dense, S), abs=1e-9)

    ev_dense = IncrementalEvaluator(pc_dense, "max", 0.95)
    ev_dense.start_full()
    ev_low = IncrementalEvaluator(pc_low, "max", 0.95)
    ev_low.start_full()
    for f in [4, 3]:
        ev_dense.remove(f)
        ev_low.remove(f)
    assert ev_low.current_rho() == pytest.approx(ev_dense.current_rho(), abs=1e-9)


def test_standardize_leaves_zero_std_columns_unscaled():
    X = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
    Xs, scaler = core.standardize(X)
    assert np.allclose(Xs[:, 1], 5.0)
    assert 1 in scaler["zero_std_columns"]
