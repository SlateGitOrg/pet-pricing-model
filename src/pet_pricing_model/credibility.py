"""Buhlmann-Straub credibility for breeds within a breed group.

Risk ``i`` is a breed, period ``j`` a policy year, ``w_ij`` a volume measure and ``X_ij`` the
observed ratio of actual to expected claims. With ``w_i = sum_j w_ij``, ``w = sum_i w_i``,
``X_i = sum_j w_ij X_ij / w_i`` and ``X = sum_i w_i X_i / w``:

* expected process variance   ``v = sum_ij w_ij (X_ij - X_i)^2 / sum_i (n_i - 1)``
* variance of hypothetical means ``a = (sum_i w_i (X_i - X)^2 - (r - 1) v) / (w - sum_i w_i^2 / w)``
* ``k = v / a`` and ``Z_i = w_i / (w_i + k)``

If the estimate of ``a`` is not positive the breeds are indistinguishable: ``k`` is infinite
and every ``Z`` is zero.

On the pricing data ``w_ij`` is the claims the breed would have had at its group's expected
frequency (exposure x modelled frequency), so volumes are in standardised exposure units and
the mix of age, region and excess across breeds does not leak into the breed effect.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Credibility:
    """Result for one group of risks."""

    k: float
    process_variance: float
    hypothetical_variance: float
    collective_mean: float
    weights: tuple[float, ...]  # w_i
    means: tuple[float, ...]  # X_i
    z: tuple[float, ...]  # Z_i

    def blended(self) -> tuple[float, ...]:
        """``Z_i X_i + (1 - Z_i) X`` for each risk."""
        return tuple(
            z * m + (1.0 - z) * self.collective_mean
            for z, m in zip(self.z, self.means, strict=True)
        )


def buhlmann_straub(
    weights: Sequence[Sequence[float]], values: Sequence[Sequence[float]]
) -> Credibility:
    """Buhlmann-Straub estimates for ``r`` risks with ``n_i`` periods each.

    ``weights[i][j]`` and ``values[i][j]`` are the volume and observation of risk ``i`` in
    period ``j``. Periods with zero weight are ignored.
    """
    if len(weights) != len(values) or len(weights) < 2:
        raise ValueError("need matching weights and values for at least two risks")
    w_ij, x_ij = [], []
    for w_row, x_row in zip(weights, values, strict=True):
        if len(w_row) != len(x_row):
            raise ValueError("weights and values must have the same periods per risk")
        pairs = [(float(w), float(x)) for w, x in zip(w_row, x_row, strict=True) if w > 0]
        if not pairs:
            raise ValueError("every risk needs at least one period with positive weight")
        w_ij.append(np.array([p[0] for p in pairs]))
        x_ij.append(np.array([p[1] for p in pairs]))

    r = len(w_ij)
    w_i = np.array([w.sum() for w in w_ij])
    x_i = np.array([(w * x).sum() / w.sum() for w, x in zip(w_ij, x_ij, strict=True)])
    total = float(w_i.sum())
    x_bar = float((w_i * x_i).sum() / total)

    dof = sum(len(w) - 1 for w in w_ij)
    if dof > 0:
        ss_within = sum(
            float((w * (x - m) ** 2).sum()) for w, x, m in zip(w_ij, x_ij, x_i, strict=True)
        )
        v = ss_within / dof
    else:
        v = float("nan")
    if not math.isfinite(v):
        raise ValueError("process variance needs at least one risk with two or more periods")

    c = total - float((w_i**2).sum()) / total
    a = (float((w_i * (x_i - x_bar) ** 2).sum()) - (r - 1) * v) / c
    if a > 0:
        k = v / a
        z = tuple(float(w / (w + k)) for w in w_i)
    else:
        a = 0.0
        k = math.inf
        z = tuple(0.0 for _ in w_i)
    return Credibility(
        k=k,
        process_variance=v,
        hypothetical_variance=a,
        collective_mean=x_bar,
        weights=tuple(float(w) for w in w_i),
        means=tuple(float(m) for m in x_i),
        z=z,
    )


def breed_credibility(
    data: pd.DataFrame, expected_claims: np.ndarray, groups: dict[str, str]
) -> list[dict]:
    """Blend each breed's claims experience towards its breed group.

    ``data`` needs ``breed``, ``year`` and ``claim_count``; ``expected_claims`` is the GLM's
    expected claim count per row for a model *without* a breed term. ``groups`` maps breed to
    group. Returns one record per breed (sorted by group then breed) with the raw ratio of
    actual to expected claims, the group ratio (1.0 by construction of the GLM's group
    effect), credibility ``Z`` and the blended ratio.
    """
    frame = pd.DataFrame(
        {
            "breed": data["breed"].to_numpy(),
            "year": data["year"].to_numpy(),
            "actual": data["claim_count"].to_numpy(dtype=float),
            "expected": np.asarray(expected_claims, dtype=float),
        }
    )
    frame["group"] = frame["breed"].map(groups)
    cell = frame.groupby(["group", "breed", "year"], sort=True)[["actual", "expected"]].sum()
    cell = cell.reset_index()
    years = sorted(cell["year"].unique())

    records: list[dict] = []
    for group, g in cell.groupby("group", sort=True):
        breeds = sorted(g["breed"].unique())
        weights, values = [], []
        for breed in breeds:
            b = g[g["breed"] == breed].set_index("year")
            w_row = [float(b["expected"].get(y, 0.0)) for y in years]
            x_row = [
                float(b["actual"].get(y, 0.0)) / w if w > 0 else 0.0
                for y, w in zip(years, w_row, strict=True)
            ]
            weights.append(w_row)
            values.append(x_row)
        cred = buhlmann_straub(weights, values)
        group_actual = float(g["actual"].sum())
        group_expected = float(g["expected"].sum())
        group_ratio = group_actual / group_expected
        for breed, z, mean, w in zip(breeds, cred.z, cred.means, cred.weights, strict=True):
            sub = g[g["breed"] == breed]
            records.append(
                {
                    "group": str(group),
                    "breed": str(breed),
                    "expected_claims": w,
                    "actual_claims": float(sub["actual"].sum()),
                    "raw_ratio": mean,
                    "group_ratio": group_ratio,
                    "k": cred.k,
                    "z": z,
                    "blended_ratio": z * mean + (1.0 - z) * group_ratio,
                }
            )
    records.sort(key=lambda r: (r["group"], r["breed"]))
    return records
