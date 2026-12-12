"""Cross-check: a one-step Tweedie GLM on pure premium against frequency x severity."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import TweedieRegressor

from .design import Design
from .validate import exposure_deciles

POWER = 1.5


def fit_tweedie(design: Design, train: pd.DataFrame) -> TweedieRegressor:
    """Tweedie (power 1.5, log link) on pure premium per policy-year, weighted by exposure."""
    model = TweedieRegressor(power=POWER, link="log", alpha=0.0, max_iter=5000, tol=1e-10)
    X = design.transform(train, intercept=False)
    y = (train["incurred"] / train["exposure"]).to_numpy(dtype=float)
    with warnings.catch_warnings():
        # lbfgs can stop a few iterations short of tol on some scikit-learn/scipy releases; the
        # fit is a cross-check and the tests compare its predictions, so a late stop is harmless.
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(X, y, sample_weight=train["exposure"].to_numpy(dtype=float))
    return model


def predict_rate(model: TweedieRegressor, design: Design, df: pd.DataFrame) -> np.ndarray:
    """Predicted pure premium per policy-year."""
    return model.predict(design.transform(df, intercept=False))


def policy_rank_correlation(fs_rate: np.ndarray, tweedie_rate: np.ndarray) -> float:
    """Spearman rank correlation between the two models' predictions, one value per policy."""
    return float(spearmanr(fs_rate, tweedie_rate).statistic)


def decile_comparison(
    df: pd.DataFrame,
    fs_rate: np.ndarray,
    tweedie_rate: np.ndarray,
    n: int = 10,
    rank_by: str = "freq_sev",
) -> tuple[pd.DataFrame, float]:
    """Decile means of both models, deciles ranked by one model's prediction.

    ``rank_by`` is ``"freq_sev"`` (default) or ``"tweedie"``. Ranking by one model makes that
    model's column increasing by construction, so the Spearman correlation returned with the
    table (over the ``n`` decile means) mainly tests the other model; use
    ``policy_rank_correlation`` for a per-policy check.
    """
    if rank_by not in ("freq_sev", "tweedie"):
        raise ValueError("rank_by must be 'freq_sev' or 'tweedie'")
    exposure = df["exposure"].to_numpy(dtype=float)
    decile = exposure_deciles(fs_rate if rank_by == "freq_sev" else tweedie_rate, exposure, n)
    actual = df["incurred"].to_numpy(dtype=float)
    rows = []
    for d in range(n):
        m = decile == d
        e = exposure[m].sum()
        rows.append(
            {
                "decile": d + 1,
                "exposure": float(e),
                "freq_sev": float((fs_rate[m] * exposure[m]).sum() / e),
                "tweedie": float((tweedie_rate[m] * exposure[m]).sum() / e),
                "actual": float(actual[m].sum() / e),
            }
        )
    table = pd.DataFrame(rows)
    rho = float(spearmanr(table["freq_sev"], table["tweedie"]).statistic)
    return table, rho
