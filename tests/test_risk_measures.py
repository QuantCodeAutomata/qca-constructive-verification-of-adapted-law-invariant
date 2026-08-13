"""
Tests for src.risk_measures — static law-invariant risk measures.
"""
import numpy as np
import pytest

from src.risk_measures import (
    FinitelySupportedLaw,
    expectation,
    entropic_risk,
    avar,
    worst_case,
    kusuoka_risk,
    make_rho,
)


# ---------------------------------------------------------------------------
# FinitelySupportedLaw
# ---------------------------------------------------------------------------

def test_law_probs_sum_to_one():
    law = FinitelySupportedLaw(np.array([0., 1.]), np.array([0.4, 0.6]))
    assert abs(law.probs.sum() - 1.0) < 1e-12


def test_law_invalid_probs_raises():
    with pytest.raises(AssertionError):
        FinitelySupportedLaw(np.array([0., 1.]), np.array([0.4, 0.7]))


def test_law_mean():
    law = FinitelySupportedLaw(np.array([0., 1.]), np.array([0.4, 0.6]))
    assert abs(law.mean() - 0.6) < 1e-12


def test_law_quantile_basic():
    """q_mu(0.5) for U[0,1]~Bernoulli(0.5) should be 0 or 1."""
    law = FinitelySupportedLaw(np.array([0., 1.]), np.array([0.5, 0.5]))
    q_0 = law.quantile(0.0)
    q_1 = law.quantile(1.0)
    assert q_0 == 0.0
    assert q_1 == 1.0


def test_law_same_as_reflexive():
    """Any law is same_as itself."""
    law = FinitelySupportedLaw(np.array([-1., 0., 1.]), np.array([0.2, 0.5, 0.3]))
    assert law.same_as(law)


def test_law_same_as_different():
    """Different laws return False."""
    law1 = FinitelySupportedLaw(np.array([0., 1.]), np.array([0.5, 0.5]))
    law2 = FinitelySupportedLaw(np.array([0., 1.]), np.array([0.3, 0.7]))
    assert not law1.same_as(law2)


def test_law_same_as_permuted():
    """Permuting support does not change law identity."""
    law1 = FinitelySupportedLaw(np.array([1., 0.]), np.array([0.6, 0.4]))
    law2 = FinitelySupportedLaw(np.array([0., 1.]), np.array([0.4, 0.6]))
    assert law1.same_as(law2)


def test_law_cdf_monotone():
    """CDF must be monotone non-decreasing."""
    law = FinitelySupportedLaw(np.array([-2., -1., 1., 2.]), np.array([0.1, 0.4, 0.4, 0.1]))
    xs = [-3., -2., -1., 0., 1., 2., 3.]
    cdfs = [law.cdf(x) for x in xs]
    for i in range(len(cdfs) - 1):
        assert cdfs[i] <= cdfs[i + 1] + 1e-12


# ---------------------------------------------------------------------------
# Expectation
# ---------------------------------------------------------------------------

def test_expectation_two_point():
    law = FinitelySupportedLaw(np.array([0., 1.]), np.array([0.4, 0.6]))
    assert abs(expectation(law) - 0.6) < 1e-12


def test_expectation_degenerate():
    """Point mass at c gives expectation c."""
    law = FinitelySupportedLaw(np.array([3.14]), np.array([1.0]))
    assert abs(expectation(law) - 3.14) < 1e-12


def test_expectation_symmetry():
    """Symmetric distribution has 0 expectation."""
    law = FinitelySupportedLaw(np.array([-1., 1.]), np.array([0.5, 0.5]))
    assert abs(expectation(law)) < 1e-12


# ---------------------------------------------------------------------------
# Entropic risk
# ---------------------------------------------------------------------------

def test_entropic_gamma0_equals_expectation():
    law = FinitelySupportedLaw(np.array([-1., 0., 2.]), np.array([0.2, 0.5, 0.3]))
    assert abs(entropic_risk(law, 0) - expectation(law)) < 1e-12


def test_entropic_gamma_positive_geq_expectation():
    """For gamma > 0 and non-degenerate law, entropic >= expectation."""
    law = FinitelySupportedLaw(np.array([0., 1.]), np.array([0.5, 0.5]))
    assert entropic_risk(law, 1.0) >= expectation(law) - 1e-12


def test_entropic_gamma_inf_equals_worst_case():
    law = FinitelySupportedLaw(np.array([-1., 0., 2.]), np.array([0.2, 0.5, 0.3]))
    assert abs(entropic_risk(law, np.inf) - 2.0) < 1e-10


def test_entropic_degenerate_point_mass():
    """Point mass at x gives entropic = x for any gamma."""
    for gamma in [-2., 0., 1., 2., np.inf]:
        law = FinitelySupportedLaw(np.array([5.0]), np.array([1.0]))
        assert abs(entropic_risk(law, gamma) - 5.0) < 1e-10


def test_entropic_translation():
    """Entropic(mu + m, gamma) = Entropic(mu, gamma) + m."""
    law = FinitelySupportedLaw(np.array([0., 1.]), np.array([0.5, 0.5]))
    m = 2.0
    law_shifted = FinitelySupportedLaw(law.values + m, law.probs.copy())
    for gamma in [0.5, 1.0, 2.0]:
        orig = entropic_risk(law, gamma)
        shifted = entropic_risk(law_shifted, gamma)
        assert abs(shifted - orig - m) < 1e-10, f"gamma={gamma}"


# ---------------------------------------------------------------------------
# AVaR
# ---------------------------------------------------------------------------

def test_avar_alpha0_equals_expectation():
    law = FinitelySupportedLaw(np.array([-1., 0., 2.]), np.array([0.2, 0.5, 0.3]))
    assert abs(avar(law, 0.0) - expectation(law)) < 1e-12


def test_avar_alpha1_equals_worst_case():
    law = FinitelySupportedLaw(np.array([-1., 0., 2.]), np.array([0.2, 0.5, 0.3]))
    assert abs(avar(law, 1.0) - 2.0) < 1e-10


def test_avar_between_expectation_and_worst_case():
    """AVaR_alpha is between expectation and worst-case for 0 < alpha < 1."""
    law = FinitelySupportedLaw(np.array([-1., 0., 2.]), np.array([0.2, 0.5, 0.3]))
    e = expectation(law)
    wc = worst_case(law)
    for alpha in [0.1, 0.3, 0.5, 0.7, 0.9]:
        a = avar(law, alpha)
        assert a >= e - 1e-12, f"AVaR({alpha}) < E at alpha={alpha}"
        assert a <= wc + 1e-12, f"AVaR({alpha}) > WC at alpha={alpha}"


def test_avar_monotone_in_alpha():
    """AVaR_alpha increases (weakly) in alpha."""
    law = FinitelySupportedLaw(np.array([0., 1., 2.]), np.array([1/3, 1/3, 1/3]))
    alphas = [0., 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
    avars = [avar(law, a) for a in alphas]
    for i in range(len(avars) - 1):
        assert avars[i] <= avars[i + 1] + 1e-10


def test_avar_cash_invariance():
    """AVaR_alpha(X + c) = AVaR_alpha(X) + c."""
    law = FinitelySupportedLaw(np.array([0., 1.]), np.array([0.5, 0.5]))
    c = 3.0
    law_c = FinitelySupportedLaw(law.values + c, law.probs.copy())
    for alpha in [0.0, 0.5, 1.0]:
        assert abs(avar(law_c, alpha) - avar(law, alpha) - c) < 1e-10


def test_avar_degenerate():
    """AVaR of point mass is the point."""
    law = FinitelySupportedLaw(np.array([7.0]), np.array([1.0]))
    for alpha in [0.0, 0.5, 1.0]:
        assert abs(avar(law, alpha) - 7.0) < 1e-10


# ---------------------------------------------------------------------------
# Worst-case
# ---------------------------------------------------------------------------

def test_worst_case_basic():
    law = FinitelySupportedLaw(np.array([-5., 3., 7.]), np.array([0.3, 0.4, 0.3]))
    assert abs(worst_case(law) - 7.0) < 1e-12


# ---------------------------------------------------------------------------
# Kusuoka
# ---------------------------------------------------------------------------

def test_kusuoka_singleton_equals_avar():
    """Kusuoka with singleton M = {delta_alpha} equals AVaR_alpha."""
    law = FinitelySupportedLaw(np.array([-1., 0., 2.]), np.array([0.2, 0.5, 0.3]))
    for alpha in [0.0, 0.3, 0.7, 1.0]:
        M = [{"alphas": [alpha], "weights": [1.0]}]
        k = kusuoka_risk(law, M)
        a = avar(law, alpha)
        assert abs(k - a) < 1e-10, f"alpha={alpha}: Kusuoka={k}, AVaR={a}"


def test_kusuoka_geq_each_component():
    """Kusuoka sup is >= each component's value."""
    law = FinitelySupportedLaw(np.array([0., 1., 2.]), np.array([1/3, 1/3, 1/3]))
    M = [
        {"alphas": [0.3], "weights": [1.0]},
        {"alphas": [0.7], "weights": [1.0]},
    ]
    k = kusuoka_risk(law, M)
    for nu in M:
        v = sum(w * avar(law, a) for a, w in zip(nu["alphas"], nu["weights"]))
        assert k >= v - 1e-10


# ---------------------------------------------------------------------------
# make_rho factory
# ---------------------------------------------------------------------------

def test_make_rho_expectation():
    law = FinitelySupportedLaw(np.array([0., 2.]), np.array([0.5, 0.5]))
    rho = make_rho("expectation")
    assert abs(rho(law) - 1.0) < 1e-12


def test_make_rho_invalid_raises():
    with pytest.raises(ValueError):
        make_rho("nonexistent_family")


def test_make_rho_entropic_callable():
    law = FinitelySupportedLaw(np.array([0., 1.]), np.array([0.5, 0.5]))
    rho = make_rho("entropic", gamma=1.0)
    val = rho(law)
    assert isinstance(val, float)


def test_make_rho_avar_callable():
    law = FinitelySupportedLaw(np.array([0., 1.]), np.array([0.5, 0.5]))
    rho = make_rho("avar", alpha=0.5)
    val = rho(law)
    assert isinstance(val, float)


# ---------------------------------------------------------------------------
# Property tests across families
# ---------------------------------------------------------------------------

def _test_law():
    return FinitelySupportedLaw(
        np.array([-2., -1., 0., 1., 2.]),
        np.array([0.1, 0.2, 0.4, 0.2, 0.1]),
    )


def test_all_families_cash_invariant():
    """rho(X + m) = rho(X) + m for all families."""
    law = _test_law()
    m = 2.0
    law_shifted = FinitelySupportedLaw(law.values + m, law.probs.copy())
    families = [
        make_rho("expectation"),
        make_rho("entropic", gamma=1.0),
        make_rho("avar", alpha=0.5),
        make_rho("worst_case"),
    ]
    for rho in families:
        diff = rho(law_shifted) - rho(law)
        assert abs(diff - m) < 1e-9, f"Cash invariance failed: {diff} != {m}"


def test_all_families_normalization():
    """rho(0) = 0 for all families (point mass at 0 or zero constant)."""
    law_zero = FinitelySupportedLaw(np.array([0.0]), np.array([1.0]))
    families = [
        make_rho("expectation"),
        make_rho("entropic", gamma=1.0),
        make_rho("avar", alpha=0.5),
        make_rho("worst_case"),
    ]
    for rho in families:
        assert abs(rho(law_zero)) < 1e-12


def test_all_families_monotone():
    """If X <= Y pointwise (as laws shifted), rho(X) <= rho(Y)."""
    vals_x = np.array([0., 1.])
    vals_y = vals_x + 1.0
    probs = np.array([0.5, 0.5])
    law_x = FinitelySupportedLaw(vals_x, probs)
    law_y = FinitelySupportedLaw(vals_y, probs)
    families = [
        make_rho("expectation"),
        make_rho("entropic", gamma=1.0),
        make_rho("avar", alpha=0.5),
        make_rho("worst_case"),
    ]
    for rho in families:
        assert rho(law_x) <= rho(law_y) + 1e-10
