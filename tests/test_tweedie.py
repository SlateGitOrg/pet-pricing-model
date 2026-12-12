from __future__ import annotations

import pytest

from pet_pricing_model.tweedie import (
    decile_comparison,
    fit_tweedie,
    policy_rank_correlation,
    predict_rate,
)


@pytest.fixture(scope="module")
def tweedie(design, train):
    return fit_tweedie(design, train)


def test_policy_level_ranking_agrees_with_frequency_severity(model, design, tweedie, holdout):
    fs = model.tariff.pure_premium_rate(holdout)
    tw = predict_rate(tweedie, design, holdout)
    assert policy_rank_correlation(fs, tw) > 0.95


def test_decile_means_agree_whichever_model_ranks_the_deciles(model, design, tweedie, holdout):
    fs = model.tariff.pure_premium_rate(holdout)
    tw = predict_rate(tweedie, design, holdout)
    by_fs, rho_fs = decile_comparison(holdout, fs, tw)
    by_tw, rho_tw = decile_comparison(holdout, fs, tw, rank_by="tweedie")
    assert by_fs["freq_sev"].is_monotonic_increasing
    assert by_tw["tweedie"].is_monotonic_increasing
    # each model ranks the other's deciles in order too
    assert rho_fs > 0.9 and rho_tw > 0.9
    assert by_tw["freq_sev"].is_monotonic_increasing
    assert by_fs["exposure"].sum() == pytest.approx(holdout["exposure"].sum())
    with pytest.raises(ValueError, match="rank_by"):
        decile_comparison(holdout, fs, tw, rank_by="actual")


def test_both_models_price_the_book_alike(model, design, tweedie, holdout):
    fs = model.tariff.pure_premium_rate(holdout)
    tw = predict_rate(tweedie, design, holdout)
    exposure = holdout["exposure"].to_numpy()
    assert (tw * exposure).sum() == pytest.approx((fs * exposure).sum(), rel=0.03)
    assert abs(((tw / fs) - 1).mean()) < 0.05
    actual = holdout["incurred"].sum()
    assert (tw * exposure).sum() == pytest.approx(actual, rel=0.08)


def test_tweedie_uses_log_link_power_1_5(tweedie):
    assert tweedie.power == 1.5
    assert tweedie.link == "log"
