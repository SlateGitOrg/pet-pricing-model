from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import GammaRegressor, PoissonRegressor

from pet_pricing_model.design import Design
from pet_pricing_model.glm import GLMError, deviance, fit_glm
from pet_pricing_model.pipeline import fit_frequency, fit_severity
from pet_pricing_model.simulate import BASE_FREQUENCY, EXCESS_FREQUENCY, SPECIES_FREQUENCY


def _poisson(design, train, ridge=0.0):
    return fit_frequency(design, train, ridge)


def test_poisson_matches_sklearn_through_rate_and_weight_equivalence(design, train):
    result = _poisson(design, train)
    exposure = train["exposure"].to_numpy()
    rate = train["claim_count"].to_numpy() / exposure
    sk = PoissonRegressor(alpha=0, solver="newton-cholesky", tol=1e-10, max_iter=1000)
    sk.fit(design.transform(train, intercept=False), rate, sample_weight=exposure)
    mine = result.coef
    theirs = np.concatenate([[sk.intercept_], sk.coef_])
    assert result.converged
    assert np.max(np.abs(mine - theirs)) < 1e-5


def test_gamma_matches_sklearn_with_claim_count_weights(design, train):
    result = fit_severity(design, train)
    claims = train[train["claim_count"] > 0]
    mean_cost = claims["incurred"].to_numpy() / claims["claim_count"].to_numpy()
    sk = GammaRegressor(alpha=0, solver="newton-cholesky", tol=1e-10, max_iter=1000)
    sk.fit(
        design.transform(claims, intercept=False),
        mean_cost,
        sample_weight=claims["claim_count"].to_numpy(),
    )
    theirs = np.concatenate([[sk.intercept_], sk.coef_])
    assert result.converged
    assert np.max(np.abs(result.coef - theirs)) < 1e-5


def test_ridge_matches_sklearn_penalty_scaling(design, train):
    exposure = train["exposure"].to_numpy()
    alpha = 1e-3
    mine = _poisson(design, train, ridge=alpha * exposure.sum())
    sk = PoissonRegressor(alpha=alpha, solver="newton-cholesky", tol=1e-10, max_iter=1000)
    sk.fit(
        design.transform(train, intercept=False),
        train["claim_count"].to_numpy() / exposure,
        sample_weight=exposure,
    )
    assert np.max(np.abs(mine.coef - np.concatenate([[sk.intercept_], sk.coef_]))) < 1e-5


def test_single_factor_equals_closed_form(train):
    one = Design.from_data(train, ("region",))
    result = fit_frequency(one, train)
    by_region = train.groupby("region")[["claim_count", "exposure"]].sum()
    rate = by_region["claim_count"] / by_region["exposure"]
    base = one.base["region"]
    table = one.level_table(result.coef)
    for row in table.itertuples():
        assert row.relativity == pytest.approx(rate[row.level] / rate[base], abs=1e-8)
    assert np.exp(result.coef[0]) == pytest.approx(rate[base], rel=1e-9)


@pytest.mark.parametrize("ridge", [0.0, 50.0, 5000.0])
def test_balance_property_poisson_with_and_without_ridge(design, train, ridge):
    result = _poisson(design, train, ridge)
    observed = train["claim_count"].sum()
    assert result.fitted.sum() == pytest.approx(observed, rel=1e-6)
    if ridge > 0:
        plain = _poisson(design, train)
        assert np.linalg.norm(result.coef[1:]) < np.linalg.norm(plain.coef[1:])


@pytest.mark.parametrize("ridge", [0.0, 20.0])
def test_gamma_score_balance_holds_for_the_unpenalised_intercept(design, train, ridge):
    # With a log link the Gamma score for the intercept is sum(w (y - mu) / mu) = 0.
    result = fit_severity(design, train, ridge)
    claims = train[train["claim_count"] > 0]
    n = claims["claim_count"].to_numpy()
    y = claims["incurred"].to_numpy() / n
    assert np.sum(n * (y - result.fitted) / result.fitted) == pytest.approx(0.0, abs=1e-6)


def test_exposure_offset_removes_the_partial_year_bias(design, train):
    with_offset = _poisson(design, train)
    no_offset = fit_glm(
        design.transform(train), train["claim_count"].to_numpy(dtype=float), "poisson"
    )
    # Base levels are the planted base levels, so the planted base frequency is 0.55.
    assert design.base == {
        "species": "dog",
        "breed_group": "domestic_mixed",
        "age_band": "2-3",
        "region": "South East",
        "excess": "0",
    }
    planted = BASE_FREQUENCY * SPECIES_FREQUENCY["dog"] * EXCESS_FREQUENCY[0]
    assert np.exp(with_offset.coef[0]) == pytest.approx(planted, rel=0.03)
    assert np.exp(no_offset.coef[0]) < 0.92 * planted


def test_intercept_only_standard_error_is_one_over_root_claims(train):
    X = np.ones((len(train), 1))
    y = train["claim_count"].to_numpy(dtype=float)
    result = fit_glm(X, y, "poisson", offset=np.log(train["exposure"].to_numpy()))
    assert result.std_error[0] == pytest.approx(1.0 / np.sqrt(y.sum()), rel=1e-9)
    assert result.dispersion == 1.0


def test_standard_errors_equal_inverse_fisher_information(design, train):
    result = _poisson(design, train)
    X = design.transform(train)
    info = X.T @ (X * result.fitted[:, None])
    expected = np.sqrt(np.diag(np.linalg.inv(info)))
    assert np.allclose(result.std_error, expected, rtol=1e-8)


def test_gamma_dispersion_estimates_inverse_shape(design, train):
    result = fit_severity(design, train)
    assert result.dispersion == pytest.approx(0.5, rel=0.05)


def test_deviance_by_hand_on_a_tiny_fixture():
    y = np.array([0.0, 2.0, 3.0])
    mu = np.array([1.0, 2.0, 2.0])
    expected = 2 * (1.0 + 0.0 + (3 * np.log(1.5) - 1.0))
    assert deviance("poisson", y, mu, np.ones(3)) == pytest.approx(expected)
    g = deviance("gamma", np.array([2.0]), np.array([1.0]), np.array([4.0]))
    assert g == pytest.approx(4 * 2 * ((2 - 1) / 1 - np.log(2.0)))


def test_convergence_report_and_flags(design, train):
    result = _poisson(design, train)
    assert result.converged and result.max_coef_change < 1e-11
    assert result.deviance < result.null_deviance
    assert "converged in" in result.convergence_report()
    stopped = fit_glm(
        design.transform(train),
        train["claim_count"].to_numpy(dtype=float),
        "poisson",
        offset=np.log(train["exposure"].to_numpy()),
        max_iter=1,
    )
    assert not stopped.converged
    assert "NOT converged" in stopped.convergence_report()


def test_invalid_input_is_rejected():
    X = np.ones((3, 1))
    with pytest.raises(GLMError, match="non-negative"):
        fit_glm(X, np.array([1.0, -1.0, 2.0]), "poisson")
    with pytest.raises(GLMError, match="positive"):
        fit_glm(X, np.array([1.0, 0.0, 2.0]), "gamma")
    with pytest.raises(GLMError, match="intercept"):
        fit_glm(np.zeros((3, 1)), np.ones(3), "poisson")
    with pytest.raises(GLMError, match="family"):
        fit_glm(X, np.ones(3), "tweedie")
    with pytest.raises(GLMError, match="ridge"):
        fit_glm(X, np.ones(3), "poisson", ridge=-1.0)


def test_collinear_design_raises():
    x = np.array([0.0, 1.0, 0.0, 1.0, 1.0])
    X = np.column_stack([np.ones(5), x, x])
    with pytest.raises(GLMError, match="singular"):
        fit_glm(X, np.array([1.0, 2.0, 0.0, 3.0, 1.0]), "poisson")
