"""Known LP/QP solutions through the solver protocol (spec 10 §8, spec 17 V10.20)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from active_subspaces import solvers
from active_subspaces.errors import SolverError

F8 = 1e-8
BOX5 = np.tile([-1.0, 1.0], (5, 1))


@pytest.fixture(params=["slsqp", "trust-constr"])
def backend(request):
    return solvers.ScipyBackend(qp_method=request.param)


def test_2016_qp_problems(backend):
    # 2016 linear_program_ineq: min 1^T x s.t. A x >= b.
    A = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    b = np.array([0.1, 0.1, 0.1])
    out = solvers.solve_lp(np.ones(2), A_ub=-A, b_ub=-b, backend=backend)
    np.testing.assert_allclose(out.x, [0.1, 0.1], rtol=F8, atol=F8)
    assert out.status == "optimal"
    assert abs(out.objective - 0.2) <= F8

    # 2016 linear_program_eq: min 1^T x s.t. A x = b, -1 <= x <= 1.
    A = np.array([[2.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 2.0, 1.0, 0.0]])
    b = np.array([0.5, 0.5])
    out = solvers.solve_lp(np.ones(5), A_eq=A, b_eq=b, bounds=BOX5, backend=backend)
    np.testing.assert_allclose(out.x, [0.75, -1.0, 0.75, -1.0, -1.0], rtol=F8, atol=F8)

    # 2016 quadratic_program_bnd: min c^T x + x^T Q x (no 1/2), so H = 2 Q in the v1 form.
    out = solvers.solve_qp(2 * np.eye(5), np.ones(5), bounds=BOX5, backend=backend)
    np.testing.assert_allclose(out.objective, -1.25, rtol=F8)
    np.testing.assert_allclose(
        out.x, -0.5 * np.ones(5), atol=F8 if backend.qp_method == "slsqp" else 1e-5
    )

    # 2016 quadratic_program_ineq: min c^T x + x^T Q x s.t. A x >= b.
    A = np.array([[1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0]])
    b = np.array([-1.0, -1.0])
    out = solvers.solve_qp(2 * np.eye(5), np.ones(5), A_ub=-A, b_ub=-b, backend=backend)
    np.testing.assert_allclose(out.objective, -1.25, rtol=F8)
    np.testing.assert_allclose(
        out.x, -0.5 * np.ones(5), atol=F8 if backend.qp_method == "slsqp" else 1e-5
    )


def test_qp_simplex_projection(backend):
    # Projection of a onto the probability simplex: min 1/2 ||v - a||^2, sum v = 1, v >= 0.
    a = np.array([0.5, 0.3, -0.2])
    bounds = np.array([[0.0, np.inf]] * 3)
    out = solvers.solve_qp(
        np.eye(3), -a, A_eq=np.ones((1, 3)), b_eq=[1.0], bounds=bounds, backend=backend
    )
    expected = np.array([0.6, 0.4, 0.0])
    # trust-constr (the fallback) is an interior-point method: it stops about 1e-5 inside an active
    # bound.
    tol = F8 if backend.qp_method == "slsqp" else 1e-4
    np.testing.assert_allclose(out.x, expected, atol=tol)
    np.testing.assert_allclose(out.objective, 0.5 * expected @ expected - a @ expected, rtol=tol)


def test_qp_objective_has_one_half():
    # min 1/2 * 4 v^2 - 4 v: v* = 1, objective -2 (the 2016 form without 1/2 would give v* = 1/2).
    out = solvers.solve_qp([[4.0]], [-4.0])
    assert abs(out.x[0] - 1.0) <= 1e-14
    assert abs(out.objective + 2.0) <= 1e-14


def test_unconstrained_qp_singular_hessian():
    out = solvers.solve_qp(np.diag([2.0, 0.0]), [2.0, 0.0])
    np.testing.assert_allclose(out.x, [-1.0, 0.0], atol=1e-15)
    assert out.objective == pytest.approx(-1.0, abs=1e-15)
    assert out.n_iter == 0


def test_lp_with_free_variables_and_mixed_blocks():
    # max v1 + v2 s.t. v1 + 2 v2 <= 4, 3 v1 + v2 <= 6, v1 - v2 = 0  ->  v1 = v2 = 4/3.
    out = solvers.solve_lp(
        [-1.0, -1.0],
        A_ub=[[1.0, 2.0], [3.0, 1.0]],
        b_ub=[4.0, 6.0],
        A_eq=[[1.0, -1.0]],
        b_eq=[0.0],
    )
    np.testing.assert_allclose(out.x, [4 / 3, 4 / 3], rtol=F8)
    assert out.objective == pytest.approx(-8 / 3, rel=F8)


def test_lp_chebyshev_center():
    # The start LP of spec 08: largest ball in the square [-1, 1]^2 on the line x1 = y; r* = 1 -
    # |y|.
    y = 0.25
    c = np.array([0.0, 0.0, -1.0])
    kappa = np.ones((2, 1))
    A_ub = np.block([[np.eye(2), kappa], [-np.eye(2), kappa]])
    b_ub = np.ones(4)
    bounds = np.array([[-1.0, 1.0], [-1.0, 1.0], [0.0, np.inf]])
    out = solvers.solve_lp(
        c, A_ub=A_ub, b_ub=b_ub, A_eq=[[1.0, 0.0, 0.0]], b_eq=[y], bounds=bounds
    )
    assert out.x[2] == pytest.approx(0.75, rel=F8)
    assert out.x[0] == pytest.approx(y, abs=F8)


# ---------------------------------------------------------------------------
# Scale invariance, optimality and unboundedness of ScipyBackend.qp (R5-02, R5-03)
# ---------------------------------------------------------------------------


def _exact_qp(H, g, A, b, A_eq=None, b_eq=None):
    """Exact strictly convex QP by enumerating active sets: the KKT point with every
    inequality satisfied and every inequality multiplier nonnegative (evidence r5/t5).
    """
    k, r = H.shape[0], A.shape[0]
    A_eq = np.zeros((0, k)) if A_eq is None else A_eq
    b_eq = np.zeros(0) if b_eq is None else b_eq
    best = np.inf
    for size in range(0, min(k - A_eq.shape[0], r) + 1):
        for S in itertools.combinations(range(r), size):
            N = np.vstack([A[list(S)], A_eq])
            K = np.block([[H, N.T], [N, np.zeros((N.shape[0], N.shape[0]))]])
            rhs = np.concatenate([-g, b[list(S)], b_eq])
            try:
                sol = np.linalg.solve(K, rhs)
            except np.linalg.LinAlgError:
                continue
            v, lam = sol[:k], sol[k : k + size]
            if np.all(A @ v <= b + 1e-9) and np.all(lam >= -1e-9):
                best = min(best, 0.5 * v @ H @ v + g @ v)
    return best


def _random_qps(n=50, k=4, r=6, seed=3):
    gen = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        L = gen.standard_normal((k, k))
        H = L @ L.T + 0.1 * np.eye(k)
        g = 3 * gen.standard_normal(k)
        A = gen.standard_normal((r, k))
        b = gen.uniform(0.1, 1.0, r)  # v = 0 is feasible
        out.append((H, g, A, b, _exact_qp(H, g, A, b)))
    return out


_QPS = _random_qps()


@pytest.mark.parametrize("scale", [1e-4, 1.0, 1e4])
def test_qp_random_convex_scale_invariant(backend, scale):
    """R5-02: 50 random strictly convex QPs at three scales of (H, g) match the exact
    active-set optimum to 1e-8 relative in the objective, with either method first.
    """
    for H, g, A, b, best in _QPS:
        out = solvers.solve_qp(scale * H, scale * g, A_ub=A, b_ub=b, backend=backend)
        assert abs(out.objective / scale - best) <= F8 * max(1.0, abs(best))


def test_qp_random_bounds_and_equality(backend):
    """Bounds and an equality row take the same path: objective to 1e-8 of the exact one."""
    gen = np.random.default_rng(11)
    k = 4
    for _ in range(20):
        L = gen.standard_normal((k, k))
        H = L @ L.T + 0.1 * np.eye(k)
        g = 3 * gen.standard_normal(k)
        A_eq = gen.standard_normal((1, k))
        b_eq = np.array([0.1 * gen.standard_normal()])
        box = np.tile([-0.5, 0.5], (k, 1))
        A = np.vstack([np.eye(k), -np.eye(k)])
        b = np.full(2 * k, 0.5)
        best = _exact_qp(H, g, A, b, A_eq, b_eq)
        if not np.isfinite(best):
            continue
        out = solvers.solve_qp(1e4 * H, 1e4 * g, A_eq=A_eq, b_eq=b_eq, bounds=box, backend=backend)
        assert abs(out.objective / 1e4 - best) <= F8 * max(1.0, abs(best))


@pytest.mark.parametrize(
    ("H", "g", "kwargs"),
    [
        (np.zeros((1, 1)), [-1.0], {"A_ub": [[-1.0]], "b_ub": [0.0]}),
        (np.diag([1.0, 0.0]), [0.0, -1.0], {"A_ub": [[0.0, -1.0]], "b_ub": [0.0]}),
        (np.zeros((2, 2)), [1.0, -1.0], {"bounds": [[0.0, np.inf], [-np.inf, np.inf]]}),
        (np.diag([1e10, 0.0]), [0.0, -1.0], {"A_ub": [[1.0, 0.0]], "b_ub": [5.0]}),
        (np.diag([1e6, 0.0]), [0.0, -1e-3], {"A_ub": [[1.0, 0.0]], "b_ub": [5.0]}),
        (np.ones((2, 2)), [1.0, -1.0], {"bounds": [[-np.inf, np.inf], [0.0, np.inf]]}),
    ],
    ids=[
        "H0-halfline",
        "singular-H",
        "free-coordinate",
        "small-g-large-H",
        "small-g-large-H-2",
        "rank-one-H",
    ],
)
def test_qp_unbounded_below(backend, H, g, kwargs):
    """R5-03: a constrained QP that is unbounded below raises solver.unbounded."""
    with pytest.raises(SolverError) as e:
        solvers.solve_qp(H, g, backend=backend, **kwargs)
    assert e.value.code == "solver.unbounded"


def test_qp_singular_hessian_bounded():
    """A singular H with a bounded objective on the feasible set is still solved."""
    out = solvers.solve_qp(np.zeros((2, 2)), [1.0, -1.0], bounds=[[0.0, np.inf], [-np.inf, 5.0]])
    np.testing.assert_allclose(out.x, [0.0, 5.0], atol=F8)
    assert out.objective == pytest.approx(-5.0, rel=F8)
    out = solvers.solve_qp(np.diag([1.0, 0.0]), [-1.0, 0.0], A_ub=[[0.0, -1.0]], b_ub=[0.0])
    assert out.objective == pytest.approx(-0.5, rel=F8)


@pytest.mark.parametrize("eps", [1e-4, 5e-4, 1e-3, 2e-3, 2.9e-3])
@pytest.mark.parametrize("s", [1.0, 10.0, 100.0])
def test_qp_near_parallel_redundant_constraints(backend, eps, s):
    """Review of R5-02: a redundant row parallel to an active one with a slightly larger rhs
    does not make the optimality check reject the correct answer.
    """
    A = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 1.0]]
    b = s * np.array([1.0, 1.0, 2.0, 2.0 + eps])
    out = solvers.solve_qp(1e-6 * np.eye(2), [-1.0, -1.0], A_ub=A, b_ub=b, backend=backend)
    np.testing.assert_allclose(out.x, [s, s], rtol=1e-8)


def test_qp_nearly_singular_but_bounded():
    """An eigenvalue of 1e-13 relative is treated as zero, but a null-space part of g below
    1e-8 max(1, |g|) is round-off, as in the unconstrained step: the QP is solved, not
    reported unbounded.
    """
    out = solvers.solve_qp(np.diag([1.0, 1e-13]), [0.0, -1e-13], A_ub=[[1.0, 0.0]], b_ub=[5.0])
    assert out.status == "optimal"
