"""Seeded generator of three policy years with documented, planted rating structure.

Every relativity below is the *truth* the fitted models are expected to recover. Base levels
(relativity 1.0) are the levels with the most exposure, so the fitted intercept corresponds to
``BASE_FREQUENCY`` and ``BASE_SEVERITY``.

Data properties
---------------
* ``n_per_year`` policies per year (default 15,000), years 1 to 3; 25% of policies are partial
  year with exposure uniform on 0.05 to 0.95, the rest are full years.
* Claim counts are Poisson with mean ``frequency x exposure``. Claim sizes are Gamma with shape 2
  and mean equal to the planted severity, so the total of ``n`` claims is Gamma(2n, scale).
* 30 breeds in 6 breed groups. Five breeds are very rare (about 0.1% of policies, fewer than 80
  policy-years over three years) and carry a planted breed effect the GLM cannot see.
* The *current tariff* uses the true relativities for every factor except age, whose curve is
  flat from age 8 upward, so older pets are under-priced.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .factors import AGE_BANDS, EXCESSES
from .tariff import Tariff

BASE_FREQUENCY = 0.55  # claims per policy-year in the base cell
BASE_SEVERITY = 640.0  # mean claim cost in the base cell
SEVERITY_SHAPE = 2.0
PARTIAL_SHARE = 0.25
LOADING = 0.30

YEARS = (1, 2, 3)
TRAIN_YEARS = (1, 2)
HOLDOUT_YEAR = 3


@dataclass(frozen=True)
class Breed:
    name: str
    species: str
    group: str
    weight: float  # share of policies, in percent before normalisation
    frequency_multiplier: float  # planted within-group effect before normalisation
    sparse: bool = False


_BREED_ROWS: tuple[Breed, ...] = (
    # domestic_mixed (base group)
    Breed("Mongrel", "dog", "domestic_mixed", 9.0, 0.90),
    Breed("Crossbreed Terrier", "dog", "domestic_mixed", 6.0, 1.10),
    Breed("Domestic Shorthair", "cat", "domestic_mixed", 6.0, 1.00),
    Breed("Domestic Longhair", "cat", "domestic_mixed", 3.0, 1.05),
    Breed("Moggie", "cat", "domestic_mixed", 0.1, 1.30, True),
    # brachycephalic
    Breed("Bulldog", "dog", "brachycephalic", 4.0, 1.20),
    Breed("Pug", "dog", "brachycephalic", 3.5, 0.90),
    Breed("French Bulldog", "dog", "brachycephalic", 5.0, 1.00),
    Breed("Persian", "cat", "brachycephalic", 1.8, 0.85),
    Breed("Exotic Shorthair", "cat", "brachycephalic", 0.1, 0.75, True),
    # toy_small
    Breed("Chihuahua", "dog", "toy_small", 3.5, 0.85),
    Breed("Pomeranian", "dog", "toy_small", 2.5, 1.15),
    Breed("Yorkshire Terrier", "dog", "toy_small", 3.5, 1.05),
    Breed("Siamese", "cat", "toy_small", 2.0, 0.95),
    Breed("Burmese", "cat", "toy_small", 0.1, 1.40, True),
    # large_working
    Breed("Labrador", "dog", "large_working", 6.0, 0.90),
    Breed("German Shepherd", "dog", "large_working", 4.5, 1.10),
    Breed("Rottweiler", "dog", "large_working", 2.5, 1.25),
    Breed("Great Dane", "dog", "large_working", 0.1, 1.35, True),
    Breed("Maine Coon", "cat", "large_working", 3.0, 0.85),
    # sporting_active
    Breed("Springer Spaniel", "dog", "sporting_active", 3.0, 1.00),
    Breed("Border Collie", "dog", "sporting_active", 4.0, 0.90),
    Breed("Jack Russell", "dog", "sporting_active", 3.5, 1.15),
    Breed("Bengal", "cat", "sporting_active", 2.5, 1.10),
    Breed("Abyssinian", "cat", "sporting_active", 0.1, 0.70, True),
    # family
    Breed("Golden Retriever", "dog", "family", 5.0, 1.05),
    Breed("Cavapoo", "dog", "family", 3.5, 0.90),
    Breed("Cockapoo", "dog", "family", 4.0, 1.00),
    Breed("Ragdoll", "cat", "family", 3.0, 0.95),
    Breed("British Shorthair", "cat", "family", 3.5, 1.10),
)

BREEDS: tuple[Breed, ...] = _BREED_ROWS
BREED_BY_NAME = {b.name: b for b in BREEDS}
BREED_GROUPS = tuple(dict.fromkeys(b.group for b in BREEDS))
SPARSE_BREEDS = tuple(b.name for b in BREEDS if b.sparse)


def _normalised_multipliers() -> dict[str, float]:
    """Scale each group's multipliers so their weighted arithmetic mean is exactly 1.

    That keeps the planted *group* relativity equal to the group's expected claims, which is
    what the group coefficient of a GLM without a breed term estimates.
    """
    out: dict[str, float] = {}
    for group in BREED_GROUPS:
        members = [b for b in BREEDS if b.group == group]
        total = sum(b.weight for b in members)
        mean = sum(b.weight * b.frequency_multiplier for b in members) / total
        for b in members:
            out[b.name] = b.frequency_multiplier / mean
    return out


BREED_FREQUENCY_MULTIPLIER = _normalised_multipliers()

SPECIES_FREQUENCY = {"dog": 1.00, "cat": 0.80}
SPECIES_SEVERITY = {"dog": 1.00, "cat": 0.85}

GROUP_FREQUENCY = {
    "domestic_mixed": 1.00,
    "brachycephalic": 1.60,
    "toy_small": 0.90,
    "large_working": 1.10,
    "sporting_active": 1.05,
    "family": 0.95,
}
GROUP_SEVERITY = {
    "domestic_mixed": 1.00,
    "brachycephalic": 1.25,
    "toy_small": 0.90,
    "large_working": 1.15,
    "sporting_active": 1.00,
    "family": 1.00,
}

AGE_SHARE = dict(zip(AGE_BANDS, (0.15, 0.24, 0.20, 0.16, 0.11, 0.08, 0.06), strict=True))
AGE_FREQUENCY = dict(zip(AGE_BANDS, (0.90, 1.00, 1.15, 1.40, 1.75, 2.15, 2.60), strict=True))
AGE_SEVERITY = dict(zip(AGE_BANDS, (0.95, 1.00, 1.04, 1.12, 1.20, 1.30, 1.40), strict=True))

REGIONS = (
    "South East",
    "London",
    "South West",
    "North West",
    "West Midlands",
    "East of England",
    "Yorkshire",
    "Scotland",
)
REGION_SHARE = dict(zip(REGIONS, (0.20, 0.14, 0.12, 0.13, 0.11, 0.11, 0.10, 0.09), strict=True))
REGION_FREQUENCY = dict(zip(REGIONS, (1.00, 1.05, 0.92, 1.05, 1.00, 0.95, 1.10, 0.90), strict=True))
REGION_SEVERITY = dict(zip(REGIONS, (1.00, 1.35, 1.00, 1.00, 1.00, 1.00, 1.00, 0.92), strict=True))
HIGH_COST_REGION = "London"

EXCESS_SHARE = dict(zip(EXCESSES, (0.45, 0.35, 0.20), strict=True))
EXCESS_FREQUENCY = dict(zip(EXCESSES, (1.00, 0.85, 0.70), strict=True))
EXCESS_SEVERITY = dict(zip(EXCESSES, (1.00, 1.00, 1.00), strict=True))

# The current tariff's age curve stops rising at age 8: bands 8-9, 10-11 and 12+ all carry
# the 8-9 relativity.
_FLAT_FROM = AGE_BANDS.index("8-9")


def true_frequency(df: pd.DataFrame) -> np.ndarray:
    """Planted claim frequency per policy-year for each row of ``df``."""
    breed_mult = df["breed"].map(BREED_FREQUENCY_MULTIPLIER).to_numpy(dtype=float)
    return (
        BASE_FREQUENCY
        * df["species"].map(SPECIES_FREQUENCY).to_numpy(dtype=float)
        * df["breed_group"].map(GROUP_FREQUENCY).to_numpy(dtype=float)
        * breed_mult
        * df["age_band"].map(AGE_FREQUENCY).to_numpy(dtype=float)
        * df["region"].map(REGION_FREQUENCY).to_numpy(dtype=float)
        * df["excess"].map(EXCESS_FREQUENCY).to_numpy(dtype=float)
    )


def true_severity(df: pd.DataFrame) -> np.ndarray:
    """Planted mean claim cost for each row of ``df``."""
    return (
        BASE_SEVERITY
        * df["species"].map(SPECIES_SEVERITY).to_numpy(dtype=float)
        * df["breed_group"].map(GROUP_SEVERITY).to_numpy(dtype=float)
        * df["age_band"].map(AGE_SEVERITY).to_numpy(dtype=float)
        * df["region"].map(REGION_SEVERITY).to_numpy(dtype=float)
        * df["excess"].map(EXCESS_SEVERITY).to_numpy(dtype=float)
    )


def simulate_policies(seed: int = 2026, n_per_year: int = 15_000) -> pd.DataFrame:
    """Generate ``3 x n_per_year`` policies with claim counts and incurred amounts."""
    if n_per_year < 1:
        raise ValueError("n_per_year must be positive")
    rng = np.random.default_rng(seed)
    names = [b.name for b in BREEDS]
    breed_p = np.array([b.weight for b in BREEDS], dtype=float)
    breed_p /= breed_p.sum()
    age_levels = list(AGE_BANDS)
    age_p = np.array([AGE_SHARE[a] for a in age_levels])
    region_p = np.array([REGION_SHARE[r] for r in REGIONS])
    excess_levels = list(EXCESSES)
    excess_p = np.array([EXCESS_SHARE[e] for e in excess_levels])

    frames = []
    for year in YEARS:
        n = n_per_year
        breed = rng.choice(names, size=n, p=breed_p)
        partial = rng.random(n) < PARTIAL_SHARE
        exposure = np.where(partial, rng.uniform(0.05, 0.95, size=n), 1.0)
        frame = pd.DataFrame(
            {
                "policy_id": [f"Y{year}P{i:05d}" for i in range(n)],
                "year": year,
                "breed": breed,
                "age_band": rng.choice(age_levels, size=n, p=age_p),
                "region": rng.choice(list(REGIONS), size=n, p=region_p),
                "excess": rng.choice(excess_levels, size=n, p=excess_p),
                "exposure": np.round(exposure, 4),
            }
        )
        frame["species"] = frame["breed"].map({b.name: b.species for b in BREEDS})
        frame["breed_group"] = frame["breed"].map({b.name: b.group for b in BREEDS})
        mean_claims = true_frequency(frame) * frame["exposure"].to_numpy()
        counts = rng.poisson(mean_claims)
        scale = true_severity(frame) / SEVERITY_SHAPE
        incurred = np.zeros(n)
        has_claim = counts > 0
        incurred[has_claim] = rng.gamma(SEVERITY_SHAPE * counts[has_claim], scale[has_claim])
        frame["claim_count"] = counts.astype(int)
        frame["incurred"] = np.round(incurred, 2)
        frames.append(frame)

    out = pd.concat(frames, ignore_index=True)
    return out[
        [
            "policy_id",
            "year",
            "species",
            "breed",
            "breed_group",
            "age_band",
            "region",
            "excess",
            "exposure",
            "claim_count",
            "incurred",
        ]
    ]


def current_tariff() -> Tariff:
    """The incumbent tariff: true relativities except for a stale, flat-from-8 age curve."""
    age_pp = {a: AGE_FREQUENCY[a] * AGE_SEVERITY[a] for a in AGE_BANDS}
    flat = age_pp[AGE_BANDS[_FLAT_FROM]]
    for band in AGE_BANDS[_FLAT_FROM:]:
        age_pp[band] = flat
    relativities = {
        "species": {s: SPECIES_FREQUENCY[s] * SPECIES_SEVERITY[s] for s in SPECIES_FREQUENCY},
        "breed_group": {g: GROUP_FREQUENCY[g] * GROUP_SEVERITY[g] for g in BREED_GROUPS},
        "age_band": age_pp,
        "region": {r: REGION_FREQUENCY[r] * REGION_SEVERITY[r] for r in REGIONS},
        "excess": {str(e): EXCESS_FREQUENCY[e] * EXCESS_SEVERITY[e] for e in EXCESSES},
    }
    return Tariff(
        name="current",
        base_rate=BASE_FREQUENCY * BASE_SEVERITY,
        relativities=relativities,
        breeds={b.name: {"species": b.species, "group": b.group} for b in BREEDS},
        loading=LOADING,
    )
