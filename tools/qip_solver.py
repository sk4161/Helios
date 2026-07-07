"""QIP solver, group-inference compliant.

Primary: group-inference's own gurobi_solver (imported verbatim from the group-inference repo,
pip-bundled restricted Gurobi license covers our sizes, n <= 2000).
Fallbacks (license/import failure): exhaustive enumeration when C(n,k) is small, else
multi-restart greedy ((1-1/e) guarantee).
"""
import itertools, math, sys
from pathlib import Path
import numpy as np

_GI = Path(__file__).resolve().parent.parent / "group-inference" / "src"
EXACT_LIMIT = 2_000_000


def solve_qip(u: np.ndarray, D: np.ndarray, k: int, lam: float):
    """maximize sum u_i x_i + lam * sum_{i<j} D_ij x_i x_j, sum x = k. Returns (indices, how)."""
    u = np.asarray(u, dtype=float).copy()
    D = np.asarray(D, dtype=float).copy()
    # non-finite descriptors (e.g. empty subject mask -> NaN Eo/Ed) crash gurobi and
    # poison the fallbacks; treat them as "no signal": worst unary, zero diversity credit
    if not (np.isfinite(u).all() and np.isfinite(D).all()):
        n_bad = int((~np.isfinite(u)).sum() + (~np.isfinite(D)).sum())
        fin = u[np.isfinite(u)]
        u[~np.isfinite(u)] = fin.min() if fin.size else 0.0
        D[~np.isfinite(D)] = 0.0
        print(f"[qip_solver] sanitized {n_bad} non-finite entries (u->min, D->0)")
    idx, how = _solve(u, D, k, lam)
    if len(idx) != k:  # a solver returning short output must never silently shrink the pool
        print(f"[qip_solver] solver returned {len(idx)} != k={k}; filling by top-u")
        rest = [i for i in np.argsort(-u) if i not in idx]
        idx = sorted(list(idx) + [int(i) for i in rest[: k - len(idx)]])
        how += "+fill"
    return idx, how


def _solve(u, D, k, lam):
    try:
        if str(_GI) not in sys.path:
            sys.path.insert(0, str(_GI))
        from my_utils.solvers import gurobi_solver
        idx = gurobi_solver(np.asarray(u, dtype=float), np.triu(np.asarray(D, dtype=float), 1),
                            k, lam=lam)
        return sorted(int(i) for i in idx), "gurobi"
    except Exception as e:  # no license / import failure
        print(f"[qip_solver] gurobi unavailable ({type(e).__name__}: {e}); falling back")
    n = len(u)
    if math.comb(n, k) <= EXACT_LIMIT:
        combos = np.array(list(itertools.combinations(range(n), k)))
        F = u[combos].sum(1) + lam * np.triu(D[combos[:, :, None], combos[:, None, :]], 1).sum((1, 2))
        return sorted(int(i) for i in combos[int(np.argmax(F))]), "exhaustive"
    from select_diverse_videos import qip_greedy
    return sorted(qip_greedy(u, D, k, lam)), "greedy"
