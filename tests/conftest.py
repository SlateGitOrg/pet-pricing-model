from __future__ import annotations

import pytest

from pet_pricing_model.design import Design
from pet_pricing_model.factors import GLM_FACTORS
from pet_pricing_model.pipeline import fit_pricing_model
from pet_pricing_model.simulate import HOLDOUT_YEAR, TRAIN_YEARS, simulate_policies


@pytest.fixture(scope="session")
def policies():
    return simulate_policies(seed=2026)


@pytest.fixture(scope="session")
def train(policies):
    return policies[policies["year"].isin(TRAIN_YEARS)].reset_index(drop=True)


@pytest.fixture(scope="session")
def holdout(policies):
    return policies[policies["year"] == HOLDOUT_YEAR].reset_index(drop=True)


@pytest.fixture(scope="session")
def design(train):
    return Design.from_data(train, GLM_FACTORS)


@pytest.fixture(scope="session")
def model(train):
    return fit_pricing_model(train)
