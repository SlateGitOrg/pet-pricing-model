from __future__ import annotations

import pandas as pd
import pytest

from pet_pricing_model.factors import AGE_BANDS
from pet_pricing_model.pipeline import fit_frequency, fit_severity
from pet_pricing_model.simulate import (
    AGE_FREQUENCY,
    AGE_SEVERITY,
    BREED_FREQUENCY_MULTIPLIER,
    BREED_GROUPS,
    BREEDS,
    GROUP_FREQUENCY,
    HIGH_COST_REGION,
    REGION_SEVERITY,
    SPARSE_BREEDS,
    current_tariff,
    simulate_policies,
    true_frequency,
)


def test_same_seed_gives_identical_data_and_other_seed_differs():
    a = simulate_policies(seed=7, n_per_year=500)
    b = simulate_policies(seed=7, n_per_year=500)
    c = simulate_policies(seed=8, n_per_year=500)
    pd.testing.assert_frame_equal(a, b)
    assert not a["claim_count"].equals(c["claim_count"])


def test_shape_exposure_and_partial_year_share(policies):
    assert policies.groupby("year").size().to_dict() == {1: 15_000, 2: 15_000, 3: 15_000}
    assert policies["policy_id"].is_unique
    assert policies["exposure"].between(0.05, 1.0).all()
    partial = policies["exposure"] < 1.0
    assert partial.mean() == pytest.approx(0.25, abs=0.01)
    assert policies.loc[partial, "exposure"].between(0.05, 0.95).all()
    assert (policies["incurred"] > 0).equals(policies["claim_count"] > 0)


def test_breed_structure_and_sparse_breeds(policies):
    assert len(BREEDS) == 30 and len(BREED_GROUPS) == 6
    assert set(policies["breed"]) == {b.name for b in BREEDS}
    py = policies.groupby("breed")["exposure"].sum()
    assert sorted(py[py < 80].index) == sorted(SPARSE_BREEDS)
    assert len(SPARSE_BREEDS) == 5
    assert set(policies["species"]) == {"dog", "cat"}
    assert policies.groupby("breed_group")["species"].nunique().min() == 2


def test_within_group_multipliers_average_to_one():
    for group in BREED_GROUPS:
        members = [b for b in BREEDS if b.group == group]
        total = sum(b.weight for b in members)
        mean = sum(b.weight * BREED_FREQUENCY_MULTIPLIER[b.name] for b in members) / total
        assert mean == pytest.approx(1.0, abs=1e-12)


def test_base_levels_are_the_planted_base_cell(design):
    assert design.base == {
        "species": "dog",
        "breed_group": "domestic_mixed",
        "age_band": "2-3",
        "region": "South East",
        "excess": "0",
    }


def test_age_band_frequency_recovery(design, train):
    fit = fit_frequency(design, train)
    table = design.level_table(fit.coef, fit.std_error)
    ages = table[table["factor"] == "age_band"].set_index("level")
    py = train.groupby("age_band")["exposure"].sum()
    checked = [a for a in AGE_BANDS if py[a] >= 1500 and a != "2-3"]
    assert {"10-11", "8-9", "6-7"} <= set(checked)
    for band in checked:
        assert ages.loc[band, "relativity"] == pytest.approx(AGE_FREQUENCY[band], rel=0.10)


def test_brachycephalic_and_high_cost_region_recovery(design, train):
    freq = fit_frequency(design, train)
    sev = fit_severity(design, train)
    f_table = design.level_table(freq.coef).set_index(["factor", "level"])["relativity"]
    s_table = design.level_table(sev.coef).set_index(["factor", "level"])["relativity"]
    brachy = f_table[("breed_group", "brachycephalic")]
    assert abs(brachy - GROUP_FREQUENCY["brachycephalic"]) < 0.15
    london = s_table[("region", HIGH_COST_REGION)]
    assert abs(london - REGION_SEVERITY[HIGH_COST_REGION]) < 0.08


def test_planted_frequency_totals_match_simulated_claims(policies):
    expected = (true_frequency(policies) * policies["exposure"].to_numpy()).sum()
    assert policies["claim_count"].sum() == pytest.approx(expected, rel=0.03)


def test_current_tariff_age_curve_is_flat_from_eight():
    age = current_tariff().relativities["age_band"]
    assert age["8-9"] == age["10-11"] == age["12+"]
    assert age["6-7"] < age["8-9"]
    true_12 = AGE_FREQUENCY["12+"]
    assert age["12+"] < true_12 * 1.4
    assert "breed" not in current_tariff().relativities


def test_invalid_size_rejected():
    with pytest.raises(ValueError):
        simulate_policies(n_per_year=0)


def test_age_severity_recovery(design, train):
    sev = fit_severity(design, train)
    table = design.level_table(sev.coef).set_index(["factor", "level"])["relativity"]
    for band in ("6-7", "8-9", "10-11", "12+"):
        assert table[("age_band", band)] == pytest.approx(AGE_SEVERITY[band], rel=0.10)
    assert table[("breed_group", "brachycephalic")] == pytest.approx(1.25, rel=0.08)
