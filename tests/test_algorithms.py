import itertools

import numpy as np
import pytest

from acp.algorithms import answer_acp, solve_beam, solve_exact, solve_greedy
from acp.core import precompute, rho
from acp.data import make_loan_toy, make_planted_subset


def _brute_force_rho(X, y, S, agg="max", q=0.95):
    """Independent, from-raw-arrays reimplementation of rho(), used to
    validate the engine against the formulation directly."""
    n = X.shape[0]
    ratios = []
    S = sorted(S)
    for i in range(n):
        opp = np.where(y != y[i])[0]
        full_d = np.sqrt(((X[i] - X[opp]) ** 2).sum(axis=1))
        d_full = full_d.min()
        if not S:
            ratios.append(np.inf)
            continue
        proj_d = np.sqrt(((X[i, S] - X[opp][:, S]) ** 2).sum(axis=1))
        c_proj_idx = opp[np.argmin(proj_d)]
        d_proj_full = np.sqrt(((X[i] - X[c_proj_idx]) ** 2).sum())
        ratios.append(d_proj_full / d_full)
    ratios = np.array(ratios)
    if agg == "max":
        return ratios.max()
    if agg == "mean":
        return ratios.mean()
    if agg == "quantile":
        return np.quantile(ratios, q)
    raise ValueError(agg)


@pytest.fixture
def small_pc():
    X, y, _, _ = make_planted_subset(n=25, d=8, m_informative=3, noise=0.05, seed=0)
    pc = precompute(X, y)
    # use the standardized X so the brute-force reimplementation operates on
    # the same coordinates the engine does
    return pc, pc.X, y


def test_exact_equals_brute_force(small_pc):
    pc, X, y = small_pc
    ell = 1.20
    result = solve_exact(pc, ell, agg="max", q=0.95, max_d=20)

    # independent brute force over the same search
    for m in range(1, pc.d + 1):
        best = None
        for combo in itertools.combinations(range(pc.d), m):
            r = _brute_force_rho(X, y, combo, "max", 0.95)
            if r <= ell and (best is None or r < best):
                best = r
        if best is not None:
            assert m == result.size
            assert best == pytest.approx(result.rho, abs=1e-9)
            break


def test_exact_matches_core_rho_everywhere(small_pc):
    pc, X, y = small_pc
    for combo in itertools.islice(itertools.combinations(range(pc.d), 3), 20):
        assert rho(pc, combo) == pytest.approx(_brute_force_rho(X, y, combo), abs=1e-9)


def test_exact_refuses_large_d():
    X, y, _, _ = make_planted_subset(n=10, d=25, m_informative=3, noise=0.0, seed=0)
    pc = precompute(X, y)
    with pytest.raises(ValueError):
        solve_exact(pc, ell=1.1, max_d=20)


def test_beam_soundness():
    X, y, _, _ = make_loan_toy(n=120, seed=1)
    pc = precompute(X, y)
    for ell in (1.0, 1.05, 1.1, 1.3, 1.5):
        for k in (1, 2, 4, 8):
            result = solve_beam(pc, ell, agg="max", q=0.95, k=k)
            if result.rho <= ell:
                # re-verify with a from-scratch rho() call
                assert rho(pc, result.subset) == pytest.approx(result.rho, abs=1e-9)
                assert rho(pc, result.subset) <= ell + 1e-9


def test_beam_size_le_greedy_size():
    X, y, _, _ = make_loan_toy(n=120, seed=2)
    pc = precompute(X, y)
    for ell in (1.0, 1.05, 1.1, 1.3, 1.5):
        greedy = solve_greedy(pc, ell, agg="max", q=0.95)
        beam = solve_beam(pc, ell, agg="max", q=0.95, k=4)
        assert beam.size <= greedy.size


def test_answer_acp_yes_when_full_set_within_budget():
    X, y, _, _ = make_planted_subset(n=20, d=6, m_informative=2, noise=0.0, seed=3)
    pc = precompute(X, y)
    answer, witness = answer_acp(pc, c=pc.d, ell=1.0, k=4)
    assert answer == "yes"
    assert witness.size <= pc.d


def test_answer_acp_no_when_definitively_infeasible():
    X, y, _, _ = make_planted_subset(n=20, d=6, m_informative=2, noise=0.0, seed=4)
    pc = precompute(X, y)
    # c=0 is never achievable (empty set => rho = inf), and d is small
    # enough for an exhaustive check.
    answer, witness = answer_acp(pc, c=0, ell=1.0, k=4)
    assert answer == "no"
