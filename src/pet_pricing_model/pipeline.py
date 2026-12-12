"""Fit the frequency GLM, the severity GLM and breed credibility, and assemble a tariff."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .credibility import breed_credibility
from .design import Design
from .factors import GLM_FACTORS
from .glm import GLMResult, fit_glm
from .tariff import Tariff

LOADING = 0.30


@dataclass(frozen=True)
class FittedModel:
    design: Design
    frequency: GLMResult
    severity: GLMResult
    credibility: list[dict]
    tariff: Tariff


def fit_frequency(design: Design, train: pd.DataFrame, ridge: float = 0.0) -> GLMResult:
    """Poisson claim counts with a ``log(exposure)`` offset."""
    if (train["exposure"] <= 0).any():
        raise ValueError("exposure must be positive")
    return fit_glm(
        design.transform(train),
        train["claim_count"].to_numpy(dtype=float),
        "poisson",
        offset=np.log(train["exposure"].to_numpy(dtype=float)),
        ridge=ridge,
    )


def fit_severity(design: Design, train: pd.DataFrame, ridge: float = 0.0) -> GLMResult:
    """Gamma mean claim cost per policy with claim count as the weight."""
    claims = train[train["claim_count"] > 0]
    mean_cost = claims["incurred"].to_numpy(dtype=float) / claims["claim_count"].to_numpy(
        dtype=float
    )
    return fit_glm(
        design.transform(claims),
        mean_cost,
        "gamma",
        weights=claims["claim_count"].to_numpy(dtype=float),
        ridge=ridge,
    )


def _components(design: Design, coef: np.ndarray) -> dict[str, dict[str, float]]:
    table = design.level_table(coef)
    out: dict[str, dict[str, float]] = {f: {} for f in design.factors}
    for factor, level, rel in zip(
        table["factor"], table["level"], table["relativity"], strict=True
    ):
        out[factor][level] = float(rel)
    return out


def fit_pricing_model(train: pd.DataFrame, name: str = "new", ridge: float = 0.0) -> FittedModel:
    """Fit on ``train`` (years used for estimation) and return the model and its tariff."""
    design = Design.from_data(train, GLM_FACTORS)
    freq = fit_frequency(design, train, ridge)
    sev = fit_severity(design, train, ridge)
    freq_rel = _components(design, freq.coef)
    sev_rel = _components(design, sev.coef)

    expected = freq.fitted  # expected claims per training row, no breed term
    groups = dict(zip(train["breed"], train["breed_group"], strict=True))
    species = dict(zip(train["breed"], train["species"], strict=True))
    credibility = breed_credibility(train, expected, groups)
    breed_freq = {r["breed"]: r["blended_ratio"] for r in credibility}

    relativities = {
        f: {lvl: freq_rel[f][lvl] * sev_rel[f][lvl] for lvl in design.levels[f]}
        for f in design.factors
    }
    frequency = {f: dict(v) for f, v in freq_rel.items()}
    severity = {f: dict(v) for f, v in sev_rel.items()}
    breeds_sorted = sorted(breed_freq)
    relativities["breed"] = {b: breed_freq[b] for b in breeds_sorted}
    frequency["breed"] = {b: breed_freq[b] for b in breeds_sorted}
    severity["breed"] = {b: 1.0 for b in breeds_sorted}

    tariff = Tariff(
        name=name,
        base_rate=float(np.exp(freq.coef[0] + sev.coef[0])),
        relativities=relativities,
        breeds={b: {"species": species[b], "group": groups[b]} for b in breeds_sorted},
        loading=LOADING,
        frequency=frequency,
        severity=severity,
        credibility=credibility,
    )
    return FittedModel(design, freq, sev, credibility, tariff)
