from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pet_pricing_model.design import Design
from pet_pricing_model.factors import AGE_BANDS, age_band


def _frame():
    return pd.DataFrame(
        {
            "age_band": ["0-1", "2-3", "2-3", "4-5"],
            "excess": [250, 0, 100, 100],
            "exposure": [0.5, 1.0, 0.25, 1.0],
        }
    )


def test_base_level_is_the_one_with_most_exposure():
    design = Design.from_data(_frame(), ("age_band", "excess"))
    assert design.base == {"age_band": "2-3", "excess": "100"}


def test_column_order_is_stable_and_natural():
    design = Design.from_data(_frame(), ("age_band", "excess"))
    assert design.column_names == [
        "intercept",
        "age_band=0-1",
        "age_band=4-5",
        "excess=0",
        "excess=250",
    ]
    shuffled = _frame().sample(frac=1.0, random_state=1)
    assert Design.from_data(shuffled, ("age_band", "excess")).column_names == design.column_names


def test_transform_encodes_levels_and_base_rows_are_intercept_only():
    frame = _frame()
    design = Design.from_data(frame, ("age_band", "excess"))
    X = design.transform(frame)
    assert X.shape == (4, 5)
    assert X[1].tolist() == [1, 0, 0, 1, 0]  # 2-3 / 0 : base age, excess 0
    assert X[3].tolist() == [1, 0, 1, 0, 0]  # 4-5 / 100: base excess
    assert design.transform(frame, intercept=False).shape == (4, 4)


def test_unseen_level_is_an_error():
    design = Design.from_data(_frame(), ("age_band",))
    bad = pd.DataFrame({"age_band": ["12+"]})
    with pytest.raises(ValueError, match="unseen"):
        design.transform(bad)


def test_exposure_tie_goes_to_first_level_in_natural_order():
    frame = pd.DataFrame({"age_band": ["4-5", "0-1"], "exposure": [1.0, 1.0]})
    assert Design.from_data(frame, ("age_band",)).base["age_band"] == "0-1"


def test_level_table_reports_relativities_with_base_at_one():
    frame = _frame()
    design = Design.from_data(frame, ("age_band",))
    table = design.level_table(np.array([np.log(2.0), np.log(3.0), np.log(0.5)]))
    rel = dict(zip(table["level"], table["relativity"], strict=True))
    assert rel == pytest.approx({"0-1": 3.0, "2-3": 1.0, "4-5": 0.5})
    with pytest.raises(ValueError):
        design.level_table(np.zeros(5))


def test_age_band_mapping():
    assert [age_band(a) for a in (0, 1, 2, 5, 9, 10, 11, 12, 17)] == [
        "0-1", "0-1", "2-3", "4-5", "8-9", "10-11", "10-11", "12+", "12+",
    ]  # fmt: skip
    assert {age_band(a) for a in range(0, 25)} == set(AGE_BANDS)
    with pytest.raises(ValueError):
        age_band(-1)
