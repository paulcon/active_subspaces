"""Statistical checks for ``active_subspaces.subspaces`` with ``stat_rng`` seeds (spec 17 §5.2;
spec 07 §8; spec 17 V07.20, V07.22, V07.23).
"""

from __future__ import annotations

import numpy as np
import pytest

import active_subspaces as asub
from active_subspaces import subspaces as S
from active_subspaces.errors import ValidityWarning


def _sin_angle(w: np.ndarray, a: np.ndarray) -> float:
    return float(np.sqrt(max(0.0, 1.0 - (w @ a) ** 2)))


@pytest.mark.slow
def test_bootstrap_coverage(stat_rng):
    """95% percentile intervals for lambda_1 of a Gaussian quadratic (C = B^2, lambda_1 = 4)
    cover in >= 157 of 200.
    """
    m, M, B = 3, 200, np.diag([2.0, 1.0, 0.5])
    space = asub.Gaussian.reference(m)
    covered = 0
    for s in range(200):
        X = np.random.default_rng(stat_rng(f"data{s}")).standard_normal((M, m))
        res = S.active_subspace(space=space, grads=X @ B, n=1, nboot=200, rng=stat_rng(f"boot{s}"))
        lo, hi = S.bootstrap_interval(res.bootstrap_eigenvalues[:, 0])[:, 0]
        covered += lo <= 4.0 <= hi
    assert covered >= 157


# Spec 07 §8: Gaussian ridge, m = 10, f = h(a^T x) with h(y) = y^2/2 + y^3/6.
# Bands calibrated per estimator to a 1e-6 false-failure rate at these R [D-215]:
# over 240 entropies SAVE's slope is -0.645 +- 0.029 and OPG's -0.708 +- 0.068 (their
# biases shrink with M); the others sit 5.3 to 8 SD inside [-0.7, -0.3].
_RATE = {
    "sir": (20, (500, 1000, 2000, 4000, 8000), (-0.7, -0.3)),
    "save": (20, (500, 1000, 2000, 4000, 8000), (-0.80, -0.50)),
    "phd": (20, (500, 1000, 2000, 4000, 8000), (-0.7, -0.3)),
    "ols": (20, (500, 1000, 2000, 4000, 8000), (-0.7, -0.3)),
    "qphd": (20, (500, 1000, 2000, 4000, 8000), (-0.7, -0.3)),
    "asx": (20, (500, 1000, 2000, 4000, 8000), (-0.7, -0.3)),
    "nasx": (20, (500, 1000, 2000, 4000, 8000), (-0.7, -0.3)),
    "opg": (6, (500, 1000, 2000, 4000), (-1.05, -0.3)),
}


@pytest.mark.slow
@pytest.mark.parametrize("estimator", sorted(_RATE))
def test_consistency_rate(estimator, stat_rng):
    R, Ms, (lo, hi) = _RATE[estimator]
    m = 10
    a = np.ones(m) / np.sqrt(m)
    space = asub.Gaussian.reference(m)
    mean_log = []
    for M in Ms:
        logs = []
        for r in range(R):
            X = np.random.default_rng(stat_rng(f"data{M}_{r}")).standard_normal((M, m))
            y = X @ a
            res = S.active_subspace(
                space=space,
                X=X,
                f=y**2 / 2 + y**3 / 6,
                grads=np.outer(y + y**2 / 2, a),
                estimator=estimator,
                n=1,
            )
            logs.append(np.log(_sin_angle(res.W1[:, 0], a)))
        mean_log.append(np.mean(logs))
    slope = np.polyfit(np.log(Ms), mean_log, 1)[0]
    assert lo <= slope <= hi, slope


# [N-17]: measured biases on the uniform cube (exact 1-D ridges), kept as strict xfails to guard
# the
# validity warnings: each assertion claims a consistency the estimator does not have on the cube.
_BIAS = {
    "qphd": (lambda y: y**4, 20000),  # about 3 degrees
    "save": (lambda y: y**2, 20000),  # about 4 degrees
    "phd": (lambda y: y**2, 20000),  # about 5 degrees
    "ss": (np.exp, 1200),  # about 5 degrees, not shrinking with M
}


@pytest.mark.parametrize("estimator", sorted(_BIAS))
@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="biased on the uniform cube [N-17], [D-41]"
)
def test_uniform_bias_documented(estimator, stat_rng):
    h, M = _BIAS[estimator]
    m = 5
    a = np.arange(1.0, m + 1) / np.sqrt(55.0)
    X = np.random.default_rng(stat_rng("data")).uniform(-1, 1, (M, m))
    with pytest.warns(ValidityWarning):
        res = S.active_subspace(
            space=asub.Uniform.reference(m), X=X, f=h(X @ a), estimator=estimator, n=1
        )
    assert np.degrees(np.arcsin(_sin_angle(res.W1[:, 0], a))) < 1.0
