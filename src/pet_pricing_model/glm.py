"""Poisson and Gamma generalised linear models with a log link, fitted by hand-written IRLS.

Iteratively reweighted least squares solves ``(X'WX + P) b = X'W z`` where, with prior weights
``w``, linear predictor ``eta = X b + offset`` and ``mu = exp(eta)``:

* working response ``z = eta - offset + (y - mu) / mu``;
* Poisson working weights ``W = w mu``; Gamma working weights ``W = w`` (the variance function
  ``mu^2`` cancels the squared derivative of the log link);
* ``P`` is a ridge matrix: ``ridge`` on every non-intercept coefficient, 0 on the intercept.

Because the intercept is never penalised, its score equation survives ridge: for Poisson it
reads ``sum(w (y - mu)) = 0``, so fitted claim counts equal observed counts exactly (the
balance property); for Gamma with a log link it reads ``sum(w (y - mu) / mu) = 0``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FAMILIES = ("poisson", "gamma")


class GLMError(ValueError):
    """Raised for invalid input or a fit that cannot proceed (singular information matrix)."""


@dataclass(frozen=True)
class GLMResult:
    family: str
    coef: np.ndarray
    std_error: np.ndarray
    fitted: np.ndarray
    deviance: float
    null_deviance: float
    dispersion: float
    iterations: int
    converged: bool
    max_coef_change: float
    n_obs: int
    ridge: float

    def convergence_report(self) -> str:
        status = "converged" if self.converged else "NOT converged"
        return (
            f"{self.family} IRLS {status} in {self.iterations} iterations "
            f"(max coefficient change {self.max_coef_change:.2e}, deviance {self.deviance:.4f}, "
            f"null deviance {self.null_deviance:.4f}, dispersion {self.dispersion:.4f})"
        )


def _unit_deviance(family: str, y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    if family == "poisson":
        with np.errstate(divide="ignore", invalid="ignore"):
            term = np.where(y > 0, y * np.log(y / mu), 0.0)
        return 2.0 * (term - (y - mu))
    return 2.0 * ((y - mu) / mu - np.log(y / mu))


def deviance(family: str, y: np.ndarray, mu: np.ndarray, weights: np.ndarray) -> float:
    """Total deviance ``sum(w d(y, mu))``."""
    return float(np.sum(weights * _unit_deviance(family, y, mu)))


def _validate(family, X, y, weights, offset):
    if family not in FAMILIES:
        raise GLMError(f"family must be one of {FAMILIES}, got {family!r}")
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
        raise GLMError("X must be 2-D and y 1-D with the same number of rows")
    n = y.shape[0]
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    off = np.zeros(n) if offset is None else np.asarray(offset, dtype=float)
    if w.shape != (n,) or off.shape != (n,):
        raise GLMError("weights and offset must have one entry per row")
    if np.any(w < 0) or not np.all(np.isfinite(w)):
        raise GLMError("weights must be finite and non-negative")
    if family == "poisson" and np.any(y < 0):
        raise GLMError("Poisson responses must be non-negative")
    if family == "gamma" and np.any(y[w > 0] <= 0):
        raise GLMError("Gamma responses must be positive")
    if w.sum() <= 0:
        raise GLMError("total weight must be positive")
    return X, y, w, off


def fit_glm(
    X: np.ndarray,
    y: np.ndarray,
    family: str,
    *,
    weights: np.ndarray | None = None,
    offset: np.ndarray | None = None,
    ridge: float = 0.0,
    max_iter: int = 100,
    tol: float = 1e-11,
) -> GLMResult:
    """Fit a log-link GLM. Column 0 of ``X`` must be the intercept (a column of ones).

    ``tol`` bounds the largest change of any coefficient between iterations.
    """
    X, y, w, off = _validate(family, X, y, weights, offset)
    if ridge < 0:
        raise GLMError("ridge must be non-negative")
    n, p = X.shape
    if p == 0 or not np.allclose(X[:, 0], 1.0):
        raise GLMError("column 0 of X must be the intercept")

    penalty = np.full(p, float(ridge))
    penalty[0] = 0.0
    P = np.diag(penalty)

    active = w > 0
    if family == "poisson":
        base_mu = max(np.sum(y[active]) / np.sum(np.exp(off[active])), 1e-12)
    else:
        base_mu = float(np.sum(w * y) / np.sum(w))
    beta = np.zeros(p)
    beta[0] = np.log(base_mu)
    mu = np.exp(X @ beta + off)
    dev = deviance(family, y, mu, w)

    converged = False
    change = np.inf
    iterations = 0
    info = np.eye(p)
    while iterations < max_iter:
        iterations += 1
        eta = X @ beta + off
        mu = np.exp(eta)
        work_w = w * mu if family == "poisson" else w.copy()
        z = eta - off + (y - mu) / mu
        Xw = X * work_w[:, None]
        info = X.T @ Xw + P
        try:
            new_beta = np.linalg.solve(info, Xw.T @ z)
        except np.linalg.LinAlgError as exc:
            raise GLMError("information matrix is singular (collinear or empty columns)") from exc

        # Step-halving keeps the penalised deviance from increasing on awkward starts.
        step = new_beta - beta
        scale = 1.0
        old_obj = dev + ridge * float(beta[1:] @ beta[1:])
        for _ in range(30):
            cand = beta + scale * step
            cand_mu = np.exp(X @ cand + off)
            cand_dev = deviance(family, y, cand_mu, w)
            if np.isfinite(cand_dev) and cand_dev + ridge * float(cand[1:] @ cand[1:]) <= (
                old_obj + 1e-12 * (1.0 + abs(old_obj))
            ):
                break
            scale *= 0.5
        else:
            raise GLMError("IRLS step-halving failed to reduce the deviance")
        change = float(np.max(np.abs(cand - beta)))
        beta, mu, dev = cand, cand_mu, cand_dev
        if change < tol:
            converged = True
            break

    # Final information matrix at the converged coefficients.
    work_w = w * mu if family == "poisson" else w
    info = X.T @ (X * work_w[:, None]) + P
    n_eff = int(np.count_nonzero(active))
    if family == "poisson":
        dispersion = 1.0
    else:
        dof = max(n_eff - p, 1)
        dispersion = float(np.sum(w * ((y - mu) / mu) ** 2) / dof)
    try:
        cov = dispersion * np.linalg.inv(info)
    except np.linalg.LinAlgError as exc:
        raise GLMError("information matrix is singular (collinear or empty columns)") from exc
    std_error = np.sqrt(np.clip(np.diag(cov), 0.0, None))

    null_mu_value = (
        np.sum(w * y) / np.sum(w * np.exp(off))
        if family == "poisson"
        else np.sum(w * y) / np.sum(w)
    )
    null_mu = null_mu_value * np.exp(off) if family == "poisson" else np.full(n, null_mu_value)
    return GLMResult(
        family=family,
        coef=beta,
        std_error=std_error,
        fitted=mu,
        deviance=dev,
        null_deviance=deviance(family, y, null_mu, w),
        dispersion=dispersion,
        iterations=iterations,
        converged=converged,
        max_coef_change=change,
        n_obs=n_eff,
        ridge=float(ridge),
    )
