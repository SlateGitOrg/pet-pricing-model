from __future__ import annotations

import pandas as pd
import pytest

from pet_pricing_model.simulate import current_tariff
from pet_pricing_model.tariff import Tariff


def _hand_tariff() -> Tariff:
    return Tariff(
        name="hand",
        base_rate=300.0,
        relativities={
            "species": {"dog": 1.0, "cat": 0.8},
            "breed_group": {"domestic_mixed": 1.0, "brachycephalic": 1.6},
            "breed": {"Bulldog": 1.05},
            "age_band": {"2-3": 1.0, "10-11": 2.0},
            "region": {"South East": 1.0, "London": 1.3},
            "excess": {"0": 1.0, "100": 0.85},
        },
        breeds={
            "Bulldog": {"species": "dog", "group": "brachycephalic"},
            "Mongrel": {"species": "dog", "group": "domestic_mixed"},
        },
    )


def test_quote_equals_base_times_relativities_times_loading_to_the_cent():
    quote = _hand_tariff().price({"breed": "Bulldog", "age": 10, "region": "London", "excess": 100})
    pure = 300.0 * 1.0 * 1.6 * 1.05 * 2.0 * 1.3 * 0.85
    assert pure == pytest.approx(1113.84)
    assert quote.pure_premium == pytest.approx(1113.84)
    assert quote.premium == 1447.99  # 1113.84 x 1.30 = 1447.992
    assert [f for f, _, _ in quote.factors] == [
        "species", "breed_group", "breed", "age_band", "region", "excess",
    ]  # fmt: skip
    assert "= 1447.99" in quote.format_line()


def test_unknown_breed_is_priced_at_its_group_but_needs_species_and_group():
    tariff = _hand_tariff()
    policy = {
        "breed": "Mongrel",
        "age_band": "2-3",
        "region": "South East",
        "excess": 0,
    }
    quote = tariff.price(policy)
    assert quote.premium == 390.0  # 300 x 1.30, breed relativity defaults to 1
    with pytest.raises(ValueError, match="missing"):
        tariff.price({**policy, "breed": "Unlisted"})
    other = tariff.price(
        {**policy, "breed": "Unlisted", "species": "cat", "breed_group": "domestic_mixed"}
    )
    assert other.premium == round(300 * 0.8 * 1.3, 2)


def test_exposure_scales_the_premium_and_errors_are_clear():
    tariff = _hand_tariff()
    policy = {"breed": "Mongrel", "age_band": "10-11", "region": "London", "excess": 100}
    full = tariff.price(policy)
    half = tariff.price(policy, exposure=0.5)
    assert half.pure_premium == pytest.approx(full.pure_premium / 2)
    with pytest.raises(ValueError, match="no level"):
        tariff.price({**policy, "region": "Mars"})
    with pytest.raises(ValueError, match="not 'cat'"):
        tariff.price({**policy, "species": "cat"})
    with pytest.raises(ValueError, match="missing"):
        tariff.price({"breed": "Mongrel"})


def test_vectorised_rate_matches_scalar_price(model, holdout):
    tariff = model.tariff
    rate = tariff.pure_premium_rate(holdout.head(50))
    for i, row in enumerate(holdout.head(50).itertuples()):
        quote = tariff.price(
            {
                "breed": row.breed,
                "age_band": row.age_band,
                "region": row.region,
                "excess": row.excess,
            }
        )
        assert quote.pure_premium == pytest.approx(rate[i], rel=1e-12)


def test_base_cell_policy_costs_base_rate_times_loading(model):
    tariff = model.tariff
    base = {"species": "dog", "breed_group": "domestic_mixed", "age_band": "2-3",
            "region": "South East", "excess": 0}  # fmt: skip
    quote = tariff.price(base)
    assert quote.pure_premium == pytest.approx(tariff.base_rate)
    assert quote.premium == round(tariff.base_rate * 1.30, 2)


def test_vectorised_rate_rejects_unseen_levels():
    frame = pd.DataFrame(
        {"species": ["dog"], "breed_group": ["nope"], "age_band": ["2-3"],
         "region": ["London"], "excess": [0], "breed": ["Bulldog"]}
    )  # fmt: skip
    with pytest.raises(ValueError, match="breed_group"):
        _hand_tariff().pure_premium_rate(frame)


def test_rate_table_csv_and_json_round_trip(model, tmp_path):
    csv = model.tariff.to_rate_table_csv()
    lines = csv.splitlines()
    assert lines[0] == "factor,level,frequency_relativity,severity_relativity,relativity"
    assert lines[1].startswith("base_rate,all_base_levels,,,")
    assert sum(1 for line in lines if line.startswith("breed,")) == 30
    path = tmp_path / "t.json"
    model.tariff.save(path)
    loaded = Tariff.load(path)
    assert loaded.to_rate_table_csv() == csv
    assert loaded.credibility == model.tariff.credibility


def test_current_tariff_ignores_breed_and_prices_the_base_cell_at_base_rate(holdout):
    tariff = current_tariff()
    rate = tariff.pure_premium_rate(holdout)
    in_base = (
        (holdout["species"] == "dog")
        & (holdout["breed_group"] == "domestic_mixed")
        & (holdout["age_band"] == "2-3")
        & (holdout["region"] == "South East")
        & (holdout["excess"] == 0)
    )
    assert in_base.sum() > 10
    assert rate[in_base.to_numpy()] == pytest.approx(0.55 * 640.0)
    same_cell = holdout[holdout["breed_group"] == "toy_small"].groupby(
        ["species", "age_band", "region", "excess"]
    )
    cell = max(same_cell, key=lambda kv: (kv[1]["breed"].nunique(), kv[0]))[1]
    assert cell["breed"].nunique() > 1
    assert len(set(rate[cell.index].round(9))) == 1


def test_save_and_load_accept_str_paths(model, tmp_path):
    path = str(tmp_path / "t.json")
    model.tariff.save(path)
    assert Tariff.load(path).to_rate_table_csv() == model.tariff.to_rate_table_csv()
