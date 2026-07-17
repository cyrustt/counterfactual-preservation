import numpy as np
import pytest

from acp import baselines
from acp.core import precompute
from acp.data import make_loan_toy

_RANKERS = {
    "anova_f": baselines.rank_anova_f,
    "relieff": baselines.rank_relieff,
    "variance": baselines.rank_variance,
    "mrmr": baselines.rank_mrmr,
    "l1": baselines.rank_l1,
}


@pytest.fixture(scope="module")
def pc():
    X, y, _, _ = make_loan_toy(n=120, seed=0)
    return precompute(X, y)


@pytest.mark.parametrize("name", list(_RANKERS.keys()))
def test_ranking_is_valid_permutation(pc, name):
    ranking = _RANKERS[name](pc)
    assert sorted(ranking) == list(range(pc.d))
    assert len(set(ranking)) == pc.d


@pytest.mark.parametrize("name", list(_RANKERS.keys()))
def test_ranking_is_deterministic(pc, name):
    r1 = _RANKERS[name](pc)
    r2 = _RANKERS[name](pc)
    assert r1 == r2


@pytest.mark.parametrize("name", list(_RANKERS.keys()))
def test_subset_from_ranking_is_valid(pc, name):
    ranking = _RANKERS[name](pc)
    for m in range(1, pc.d + 1):
        S = baselines.subset_from_ranking(ranking, m)
        assert isinstance(S, frozenset)
        assert len(S) == m
        assert S.issubset(set(range(pc.d)))
