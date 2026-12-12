from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pet_pricing_model.simulate import current_tariff
from pet_pricing_model.validate import (
    compare_tariffs,
    double_lift,
    exposure_deciles,
    gini,
    one_way,
)


def test_gini_by_hand():
    exposure = np.ones(4)
    loss = np.array([0.0, 0.0, 0.0, 4.0])
    # Lorenz area = 0.25 x (0 + 1) / 2 = 0.125, so Gini = 1 - 2 x 0.125 = 0.75
    assert gini(np.array([1.0, 2.0, 3.0, 4.0]), exposure, loss) == pytest.approx(0.75)
    # The worst ranking mirrors it: area 0.875 gives -0.75.
    assert gini(np.array([4.0, 3.0, 2.0, 1.0]), exposure, loss) == pytest.approx(-0.75)
    assert gini(np.array([1.0, 2.0, 3.0, 4.0]), exposure, np.ones(4)) == pytest.approx(0.0)


def test_gini_weights_by_exposure():
    # Doubling the exposure of the cheapest policy moves the Lorenz curve.
    value = gini(np.array([1.0, 2.0]), np.array([2.0, 1.0]), np.array([0.0, 3.0]))
    # x = 0, 2/3, 1 ; y = 0, 0, 1 ; area = (1/3) / 2
    assert value == pytest.approx(1 - 2 * (1 / 6))
    with pytest.raises(ValueError):
        gini(np.ones(2), np.ones(2), np.zeros(2))


def test_exposure_deciles_have_equal_exposure_and_are_ordered():
    rng = np.random.default_rng(3)
    key = rng.normal(size=1000)
    exposure = rng.uniform(0.05, 1.0, size=1000)
    d = exposure_deciles(key, exposure)
    totals = np.array([exposure[d == i].sum() for i in range(10)])
    assert totals == pytest.approx(exposure.sum() / 10, rel=0.02)
    means = [key[d == i].mean() for i in range(10)]
    assert means == sorted(means)


def test_exposure_deciles_break_ties_by_input_order():
    key = np.zeros(20)
    d = exposure_deciles(key, np.ones(20))
    assert d.tolist() == sorted(d.tolist())
    assert np.bincount(d).tolist() == [2] * 10


def test_double_lift_table_hand_fixture():
    df = pd.DataFrame(
        {
            "exposure": [1.0, 1.0, 1.0, 1.0],
            "incurred": [10.0, 20.0, 30.0, 40.0],
            "claim_count": [1, 1, 1, 1],
        }
    )
    current = np.array([10.0, 10.0, 10.0, 10.0])
    new = np.array([5.0, 10.0, 20.0, 40.0])
    table = double_lift(df, current, new, n=2)
    assert table["exposure"].tolist() == [2.0, 2.0]
    assert table["lr_current"].tolist() == pytest.approx([30 / 20, 70 / 20])
    assert table["lr_new"].tolist() == pytest.approx([30 / 15, 70 / 60])


def test_new_tariff_beats_current_on_the_held_out_year(model, holdout):
    current = current_tariff()
    result = compare_tariffs(holdout, current, model.tariff)
    assert result.gini_new > result.gini_current
    top = result.double_lift.iloc[-1]
    assert top["lr_current"] > 1.15
    assert 0.85 <= top["lr_new"] <= 1.15
    assert result.double_lift["exposure"].sum() == pytest.approx(holdout["exposure"].sum())
    assert result.double_lift["decile"].tolist() == list(range(1, 11))
    assert result.overall_ae_new == pytest.approx(1.0, abs=0.06)
    assert result.overall_ae_current > result.overall_ae_new


def test_new_tariff_fixes_the_stale_age_curve_in_one_way_tables(model, holdout):
    table = one_way(holdout, current_tariff(), model.tariff)
    old = table[(table["factor"] == "age_band") & (table["level"] == "12+")].iloc[0]
    assert old["ae_current"] > 1.4
    assert abs(old["ae_new"] - 1.0) < 0.15
    assert set(table["factor"]) == {"species", "breed_group", "age_band", "region", "excess"}
    assert table["exposure"].groupby(table["factor"]).sum().nunique() == 1
