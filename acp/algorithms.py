"""Solvers for the ACP decision/optimization problem.

minimize |S|  s.t.  rho(S) <= ell

`solve_exact` is ground truth (brute force, refuses for d > max_d).
`solve_beam` ("Backward Beam Descent") is the practical candidate: because
rho(S) is NOT monotone in S (Proposition 2), greedy removal can get stuck,
so we keep a beam of the k most-promising chains.
"""

from __future__ import annotations

import copy
import itertools
import time
from dataclasses import dataclass
from typing import Optional

from . import core


@dataclass
class Result:
    subset: frozenset
    size: int
    rho: float
    method: str
    runtime_s: float
    trace: Optional[list] = None  # list of (size, rho) visited, for frontier plots


def solve_exact(pc: core.Precomputed, ell: float, agg: str = "max", q: float = 0.95,
                 max_d: int = 20, max_size: Optional[int] = None) -> Result:
    """Brute-force ground truth: minimize |S| s.t. rho(S) <= ell.

    Searches sizes m = 1..d (or up to max_size if given) and enumerates all
    C(d,m) subsets, returning the smallest feasible size with the lowest rho
    as a tie-break. Refuses if d > max_d (combinatorial blow-up).
    """
    d = pc.d
    if d > max_d:
        raise ValueError(f"d={d} exceeds max_d={max_d}; exact search refused")

    limit = d if max_size is None else min(max_size, d)
    t0 = time.perf_counter()

    for m in range(1, limit + 1):
        best: Optional[tuple] = None
        for combo in itertools.combinations(range(d), m):
            r = core.rho(pc, combo, agg, q)
            if r <= ell and (best is None or r < best[1]):
                best = (combo, r)
        if best is not None:
            return Result(frozenset(best[0]), m, best[1], "EXACT", time.perf_counter() - t0, None)

    # nothing feasible within the searched range -- fall back to full set
    F = frozenset(range(d))
    return Result(F, d, core.rho(pc, F, agg, q), "EXACT", time.perf_counter() - t0, None)


def _clone_evaluator(ev: core.IncrementalEvaluator) -> core.IncrementalEvaluator:
    clone = core.IncrementalEvaluator(ev.pc, ev.agg, ev.q)
    clone.S = set(ev.S)
    clone.gapsum = ev.gapsum.copy()
    return clone


def solve_beam(pc: core.Precomputed, ell: float, agg: str = "max", q: float = 0.95,
                k: int = 4, record_frontier: bool = True, method: str = "BEAM") -> Result:
    """Backward Beam Descent (the candidate solver).

    1. Beam B = {F}. Incumbent = best feasible set seen (start: F if
       rho(F) <= ell, else None).
    2. Expand: for each S in B and each f in S, evaluate rho(S \\ {f}) via the
       incremental evaluator.
    3. Keep the k successor sets with the smallest resulting rho (the safest
       removals).
    4. Track incumbent + size -> best-rho frontier.
    5. Iterate until all chains reach a single feature.
    6. Return incumbent (or F if nothing smaller feasible).
    """
    t0 = time.perf_counter()
    d = pc.d
    F = frozenset(range(d))

    rho_F = core.rho(pc, F, agg, q)
    incumbent: Optional[tuple] = None  # (subset, size, rho)
    if rho_F <= ell:
        incumbent = (F, d, rho_F)

    frontier: dict[int, float] = {d: rho_F}
    visited: set[frozenset] = {F}

    ev0 = core.IncrementalEvaluator(pc, agg, q)
    ev0.start_full()

    beam: list[tuple[frozenset, core.IncrementalEvaluator]] = [(F, ev0)]

    def _better(size_a, rho_a, size_b, rho_b) -> bool:
        """Is (size_a, rho_a) a strictly better incumbent than (size_b, rho_b)?"""
        if size_a != size_b:
            return size_a < size_b
        return rho_a < rho_b

    while any(len(S) > 1 for S, _ in beam):
        candidates: list[tuple[frozenset, float, core.IncrementalEvaluator, int]] = []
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

                size2 = len(S2)
                if r2 < frontier.get(size2, float("inf")):
                    frontier[size2] = r2

                if r2 <= ell:
                    if incumbent is None or _better(size2, r2, incumbent[1], incumbent[2]):
                        incumbent = (S2, size2, r2)

                candidates.append((S2, r2, ev, f))

        if not candidates:
            break

        candidates.sort(key=lambda c: c[1])
        new_beam: list[tuple[frozenset, core.IncrementalEvaluator]] = []
        for S2, r2, ev, f in candidates[:k]:
            ev2 = _clone_evaluator(ev)
            ev2.remove(f)
            new_beam.append((S2, ev2))
        beam = new_beam

    if incumbent is None:
        incumbent = (F, d, rho_F)

    trace = sorted(frontier.items())
    return Result(
        subset=incumbent[0], size=incumbent[1], rho=incumbent[2],
        method=method, runtime_s=time.perf_counter() - t0,
        trace=trace if record_frontier else None,
    )


def solve_greedy(pc: core.Precomputed, ell: float, agg: str = "max", q: float = 0.95) -> Result:
    """Thin wrapper: solve_beam with beam width k=1, labeled 'greedy'."""
    return solve_beam(pc, ell, agg, q, k=1, record_frontier=True, method="greedy")


def beam_frontier(pc: core.Precomputed, agg: str = "max", q: float = 0.95, k: int = 4) -> dict[int, float]:
    """Best achievable rho at each subset size m, from the beam descent trace."""
    result = solve_beam(pc, float("inf"), agg, q, k=k, record_frontier=True)
    return dict(result.trace) if result.trace else {}


def answer_acp(pc: core.Precomputed, c: int, ell: float, agg: str = "max", q: float = 0.95,
                k: int = 4, exact_max_d: int = 18) -> tuple[str, Result]:
    """ACP decision: does S exist with |S| <= c and rho(S) <= ell?

    Returns ("yes", witness) if a feasible set of size <= c is found (sound).
    Returns ("no", witness) only when exhaustive search at size <= c (d small
    enough) found nothing -- a definitive no.
    Returns ("no-found", witness) when the beam found nothing of size <= c but
    d is too large for an exhaustive check -- NOT a proof of nonexistence.
    """
    beam = solve_beam(pc, ell, agg, q, k=k, record_frontier=False)
    if beam.size <= c:
        return "yes", beam

    if pc.d <= exact_max_d:
        exact = solve_exact(pc, ell, agg, q, max_d=exact_max_d, max_size=c)
        if exact.size <= c:
            return "yes", exact
        return "no", exact

    return "no-found", beam
