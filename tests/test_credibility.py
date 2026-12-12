from __future__ import annotations

import math

import pandas as pd
import pytest

from pet_pricing_model.credibility import breed_credibility, buhlmann_straub
from pet_pricing_model.simulate import SPARSE_BREEDS

# Three breeds, two periods each (hand computed in the comments).
WEIGHTS = [[10, 10], [20, 20], [5, 15]]
VALUES = [[0.8, 1.0], [1.2, 1.4], [1.0, 1.0]]


def test_buhlmann_straub_matches_hand_computation():
    # w_i = 20, 40, 20 (total 80); X_i = 0.9, 1.3, 1.0; X = 90 / 80 = 1.125
    # within SS = 0.2 + 0.4 + 0 = 0.6 over 3 d.o.f. -> v = 0.2
    # between SS = 1.0125 + 1.225 + 0.3125 = 2.55; a = (2.55 - 2 * 0.2) / (80 - 2400 / 80)
    #   = 2.15 / 50 = 0.043; k = v / a = 200 / 43
    result = buhlmann_straub(WEIGHTS, VALUES)
    assert result.process_variance == pytest.approx(0.2, abs=1e-12)
    assert result.hypothetical_variance == pytest.approx(0.043, abs=1e-12)
    assert result.k == pytest.approx(200 / 43, abs=1e-12)
    assert result.collective_mean == pytest.approx(1.125, abs=1e-12)
    assert result.weights == (20.0, 40.0, 20.0)
    assert result.means == pytest.approx((0.9, 1.3, 1.0))
    assert result.z == pytest.approx((43 / 53, 43 / 48, 43 / 53), abs=1e-12)
    blended_a = 43 / 53 * 0.9 + (1 - 43 / 53) * 1.125
    assert result.blended()[0] == pytest.approx(blended_a, abs=1e-12)


def test_indistinguishable_breeds_get_zero_credibility():
    result = buhlmann_straub([[10, 10], [10, 10]], [[1.0, 1.2], [1.1, 1.1]])
    assert result.hypothetical_variance == 0.0
    assert math.isinf(result.k)
    assert result.z == (0.0, 0.0)
    assert result.blended() == pytest.approx((result.collective_mean,) * 2)


def test_zero_weight_periods_are_ignored():
    full = buhlmann_straub([[10, 10], [20, 20]], [[0.8, 1.0], [1.2, 1.4]])
    padded = buhlmann_straub([[10, 10, 0], [20, 20, 0]], [[0.8, 1.0, 9.0], [1.2, 1.4, 9.0]])
    assert padded.k == pytest.approx(full.k)


def test_buhlmann_straub_input_validation():
    with pytest.raises(ValueError):
        buhlmann_straub([[1, 1]], [[1.0, 1.0]])
    with pytest.raises(ValueError):
        buhlmann_straub([[1, 1], [1]], [[1.0, 1.0], [1.0, 1.0]])
    with pytest.raises(ValueError):
        buhlmann_straub([[0, 0], [1, 1]], [[1.0, 1.0], [1.0, 1.0]])
    with pytest.raises(ValueError, match="two or more periods"):
        buhlmann_straub([[1], [1]], [[1.0], [2.0]])


def test_breed_credibility_on_a_tiny_frame():
    data = pd.DataFrame(
        {
            "breed": ["A", "A", "B", "B", "C", "C"],
            "year": [1, 2, 1, 2, 1, 2],
            "claim_count": [8, 10, 24, 28, 5, 15],
        }
    )
    expected = [10, 10, 20, 20, 5, 15]
    records = breed_credibility(data, expected, {"A": "g", "B": "g", "C": "g"})
    by_breed = {r["breed"]: r for r in records}
    assert by_breed["A"]["raw_ratio"] == pytest.approx(0.9)
    assert by_breed["B"]["raw_ratio"] == pytest.approx(1.3)
    assert by_breed["A"]["z"] == pytest.approx(43 / 53)
    assert by_breed["A"]["group_ratio"] == pytest.approx(90 / 80)


def test_generated_data_z_rises_with_exposure_within_a_group(model):
    records = pd.DataFrame(model.credibility)
    for _group, g in records.groupby("group"):
        assert g["k"].nunique() == 1 and math.isfinite(g["k"].iloc[0])
        ordered = g.sort_values(["expected_claims", "breed"])
        assert ordered["z"].is_monotonic_increasing
    sparse = records[records["breed"].isin(SPARSE_BREEDS)]
    major = records[~records["breed"].isin(SPARSE_BREEDS)]
    assert sparse["z"].max() < major["z"].min()
    assert sparse["z"].max() < 0.5


def test_sparse_breed_blend_lies_between_raw_and_group(model):
    sparse = [r for r in model.credibility if r["breed"] in SPARSE_BREEDS]
    assert len(sparse) == 5
    for r in sparse:
        low, high = sorted((r["raw_ratio"], r["group_ratio"]))
        assert low <= r["blended_ratio"] <= high
        assert r["blended_ratio"] != r["raw_ratio"]
    for r in model.credibility:
        assert r["group_ratio"] == pytest.approx(1.0, abs=1e-9)


def test_tariff_carries_the_blended_breed_relativity(model):
    tariff = model.tariff
    for r in model.credibility:
        assert tariff.relativities["breed"][r["breed"]] == pytest.approx(r["blended_ratio"])


def test_group_ratio_is_one_without_ridge_and_recalibrates_the_group_with_ridge(train):
    from pet_pricing_model.pipeline import fit_pricing_model

    plain = fit_pricing_model(train).credibility
    ridged = fit_pricing_model(train, ridge=5000.0).credibility
    assert all(r["group_ratio"] == pytest.approx(1.0, abs=1e-6) for r in plain)
    # ridge shrinks the group effects, so expected claims no longer balance within a group
    assert max(abs(r["group_ratio"] - 1.0) for r in ridged) > 0.05
    for r in ridged:
        lo, hi = sorted((r["raw_ratio"], r["group_ratio"]))
        assert lo - 1e-9 <= r["blended_ratio"] <= hi + 1e-9
