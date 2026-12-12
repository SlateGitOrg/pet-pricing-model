"""Out-of-sample comparison of two tariffs: Gini, double-lift and one-way tables."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .factors import REPORT_FACTORS
from .tariff import Tariff


def gini(predicted_rate: np.ndarray, exposure: np.ndarray, loss: np.ndarray) -> float:
    """Gini coefficient from the Lorenz curve of actual loss ordered by predicted rate.

    Policies are sorted by predicted pure premium per policy-year (ties keep input order) and
    ``x`` accumulates exposure, ``y`` accumulates actual loss, both as shares. The Gini is
    ``1 - 2 * area under the Lorenz curve``: 0 for a model that does not rank, higher when the
    most expensive risks are priced highest.
    """
    predicted_rate = np.asarray(predicted_rate, dtype=float)
    exposure = np.asarray(exposure, dtype=float)
    loss = np.asarray(loss, dtype=float)
    if loss.sum() <= 0 or exposure.sum() <= 0:
        raise ValueError("need positive exposure and loss")
    order = np.argsort(predicted_rate, kind="stable")
    x = np.concatenate([[0.0], np.cumsum(exposure[order]) / exposure.sum()])
    y = np.concatenate([[0.0], np.cumsum(loss[order]) / loss.sum()])
    area = float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2.0))
    return 1.0 - 2.0 * area


def exposure_deciles(key: np.ndarray, exposure: np.ndarray, n: int = 10) -> np.ndarray:
    """Decile index 0..n-1 of equal exposure, ordered by ``key`` (stable on ties).

    A row belongs to the decile that contains the midpoint of its exposure interval, so rows
    with equal keys may straddle a boundary and the result depends only on the input order.
    """
    key = np.asarray(key, dtype=float)
    exposure = np.asarray(exposure, dtype=float)
    order = np.argsort(key, kind="stable")
    cum = np.cumsum(exposure[order])
    mid = (cum - exposure[order] / 2.0) / exposure.sum()
    idx = np.minimum((mid * n).astype(int), n - 1)
    out = np.empty(len(key), dtype=int)
    out[order] = idx
    return out


@dataclass(frozen=True)
class Comparison:
    gini_current: float
    gini_new: float
    double_lift: pd.DataFrame
    total_exposure: float
    total_incurred: float
    total_claims: int
    overall_ae_current: float
    overall_ae_new: float


def double_lift(
    df: pd.DataFrame, current: np.ndarray, new: np.ndarray, n: int = 10
) -> pd.DataFrame:
    """Deciles of ``new / current`` premium ratio with actual-to-expected loss ratios.

    ``current`` and ``new`` are pure premium per policy-year. A loss ratio here is actual
    incurred over expected loss (pure premium x exposure) under that tariff, so 1.0 means the
    tariff priced the decile correctly.
    """
    exposure = df["exposure"].to_numpy(dtype=float)
    ratio = new / current
    decile = exposure_deciles(ratio, exposure, n)
    rows = []
    for d in range(n):
        m = decile == d
        actual = float(df["incurred"].to_numpy()[m].sum())
        rows.append(
            {
                "decile": d + 1,
                "ratio_min": float(ratio[m].min()),
                "ratio_max": float(ratio[m].max()),
                "exposure": float(exposure[m].sum()),
                "claims": int(df["claim_count"].to_numpy()[m].sum()),
                "actual": actual,
                "lr_current": actual / float((current[m] * exposure[m]).sum()),
                "lr_new": actual / float((new[m] * exposure[m]).sum()),
            }
        )
    return pd.DataFrame(rows)


def compare_tariffs(df: pd.DataFrame, current: Tariff, new: Tariff) -> Comparison:
    """Score ``df`` (a held-out year) under both tariffs."""
    cur_rate = current.pure_premium_rate(df)
    new_rate = new.pure_premium_rate(df)
    exposure = df["exposure"].to_numpy(dtype=float)
    loss = df["incurred"].to_numpy(dtype=float)
    total = float(loss.sum())
    return Comparison(
        gini_current=gini(cur_rate, exposure, loss),
        gini_new=gini(new_rate, exposure, loss),
        double_lift=double_lift(df, cur_rate, new_rate),
        total_exposure=float(exposure.sum()),
        total_incurred=total,
        total_claims=int(df["claim_count"].sum()),
        overall_ae_current=total / float((cur_rate * exposure).sum()),
        overall_ae_new=total / float((new_rate * exposure).sum()),
    )


def one_way(df: pd.DataFrame, current: Tariff, new: Tariff, factors=REPORT_FACTORS) -> pd.DataFrame:
    """Actual vs expected loss per level of each factor, under both tariffs."""
    exposure = df["exposure"].to_numpy(dtype=float)
    work = pd.DataFrame(
        {
            "exposure": exposure,
            "actual": df["incurred"].to_numpy(dtype=float),
            "expected_current": current.pure_premium_rate(df) * exposure,
            "expected_new": new.pure_premium_rate(df) * exposure,
        }
    )
    rows = []
    for factor in factors:
        levels = df[factor].astype(str)
        order = list(dict.fromkeys(new.relativities[factor]))
        grouped = work.groupby(levels.to_numpy()).sum()
        for level in order:
            if level not in grouped.index:
                continue
            g = grouped.loc[level]
            rows.append(
                {
                    "factor": factor,
                    "level": level,
                    "exposure": float(g["exposure"]),
                    "actual": float(g["actual"]),
                    "ae_current": float(g["actual"] / g["expected_current"]),
                    "ae_new": float(g["actual"] / g["expected_new"]),
                }
            )
    return pd.DataFrame(rows)
