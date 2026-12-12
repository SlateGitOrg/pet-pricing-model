"""Rating factor names and the age-band helper shared by every module."""

from __future__ import annotations

SPECIES = ("dog", "cat")
AGE_BANDS = ("0-1", "2-3", "4-5", "6-7", "8-9", "10-11", "12+")
EXCESSES = (0, 100, 250)

# Factors that enter the GLM design matrix. Breed is handled by credibility on top of
# its breed group, so it is deliberately not a GLM factor.
GLM_FACTORS = ("species", "breed_group", "age_band", "region", "excess")

# Factors reported in one-way tables.
REPORT_FACTORS = GLM_FACTORS


def age_band(age: int) -> str:
    """Map a pet's age in whole years to its rating band."""
    if age < 0:
        raise ValueError(f"age must be non-negative, got {age}")
    if age >= 12:
        return "12+"
    low = (age // 2) * 2
    return f"{low}-{low + 1}"
