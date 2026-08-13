"""
Tests for src.cash_flow — cash-flow continuation value recursion.
"""
import numpy as np
import pytest

from src.scenario_tree import build_homogeneous_binary_tree
from src.risk_measures import make_rho
from src.cash_flow import (
    continuation_value,
    one_step_cash_evaluator,
    dated_cash_additivity_residual,
    aggregate_loss_comparator,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_stream(tree, rng, n_periods=None):
    """Build a random bounded loss stream on tree."""
    N = tree.horizon if n_periods is None else n_periods
    C_list = []
    for t in range(N):
        n_nodes_tp1 = len(tree.levels[t + 1])
        C_list.append(rng.uniform(-1.0, 1.0, size=n_nodes_tp1))
    return C_list


# ---------------------------------------------------------------------------
# Continuation value
# ---------------------------------------------------------------------------

def test_continuation_value_terminal_zero():
    """V_N = 0 at all leaf nodes."""
    tree = build_homogeneous_binary_tree(3, p=0.5)
    rng = np.random.default_rng(1)
    C_list = _build_stream(tree, rng)
    rhos = [make_rho("expectation")] * 3
    V = continuation_value(tree, C_list, rhos)
    np.testing.assert_allclose(V[3], 0.0, atol=1e-12)


def test_continuation_value_length():
    """continuation_value returns list of length N+1."""
    tree = build_homogeneous_binary_tree(3, p=0.5)
    rng = np.random.default_rng(2)
    C_list = _build_stream(tree, rng)
    rhos = [make_rho("avar", alpha=0.5)] * 3
    V = continuation_value(tree, C_list, rhos)
    assert len(V) == 4


def test_continuation_value_wrong_length_raises():
    """Wrong number of cash flows raises AssertionError."""
    tree = build_homogeneous_binary_tree(3, p=0.5)
    rng = np.random.default_rng(3)
    C_list = _build_stream(tree, rng)[:2]  # only 2 instead of 3
    rhos = [make_rho("expectation")] * 3
    with pytest.raises(AssertionError):
        continuation_value(tree, C_list, rhos)


def test_continuation_value_deterministic_stream():
    """For a deterministic stream, V_0 = sum of all cash flows (for expectation)."""
    tree = build_homogeneous_binary_tree(2, p=0.5)
    # C_1 = 1 everywhere at level 1, C_2 = 2 everywhere at level 2
    C1 = np.ones(2)   # level-1 nodes
    C2 = np.ones(4) * 2.0  # level-2 nodes
    rhos = [make_rho("expectation")] * 2
    V = continuation_value(tree, [C1, C2], rhos)
    # V_1 = E(C_2 + V_2 | F_1) = E(2 + 0 | F_1) = 2 (constant)
    np.testing.assert_allclose(V[1], 2.0, atol=1e-12)
    # V_0 = E(C_1 + V_1 | F_0) = E(1 + 2) = 3
    np.testing.assert_allclose(V[0], 3.0, atol=1e-12)


# ---------------------------------------------------------------------------
# Dated cash additivity
# ---------------------------------------------------------------------------

def test_dated_cash_additivity_expectation():
    """H_t(Y+m) = H_t(Y) + m for expectation at t=0."""
    tree = build_homogeneous_binary_tree(3, p=0.5)
    rng = np.random.default_rng(10)
    Y = rng.standard_normal(len(tree.levels[1]))
    m = np.array([2.0])  # F_0-measurable constant
    rho = make_rho("expectation")
    res = dated_cash_additivity_residual(tree, 0, Y, m, rho)
    assert res < 1e-12


def test_dated_cash_additivity_avar_t1():
    """H_t(Y+m) = H_t(Y) + m for AVaR at t=1."""
    tree = build_homogeneous_binary_tree(3, p=0.5)
    rng = np.random.default_rng(20)
    Y = rng.standard_normal(len(tree.levels[2]))
    m = np.array([1.0, -1.0])  # F_1-measurable
    rho = make_rho("avar", alpha=0.5)
    res = dated_cash_additivity_residual(tree, 1, Y, m, rho)
    assert res < 1e-12


def test_dated_cash_additivity_entropic():
    """H_t(Y+m) = H_t(Y) + m for entropic at t=0."""
    tree = build_homogeneous_binary_tree(2, p=0.5)
    rng = np.random.default_rng(30)
    Y = rng.standard_normal(len(tree.levels[1]))
    m = np.array([0.5])
    rho = make_rho("entropic", gamma=1.0)
    res = dated_cash_additivity_residual(tree, 0, Y, m, rho)
    assert res < 1e-12


def test_dated_cash_additivity_zero_shift():
    """H_t(Y+0) - H_t(Y) = 0 (zero shift is trivially cash additive)."""
    tree = build_homogeneous_binary_tree(2, p=0.5)
    rng = np.random.default_rng(40)
    Y = rng.standard_normal(len(tree.levels[1]))
    m = np.zeros(1)
    rho = make_rho("worst_case")
    res = dated_cash_additivity_residual(tree, 0, Y, m, rho)
    assert res < 1e-12


# ---------------------------------------------------------------------------
# Conditional-law representation equivalence
# ---------------------------------------------------------------------------

def test_continuation_matches_conditional_law_form():
    """
    V_t from recursion equals rho_t(Law(C_{t+1} + V_{t+1} | F_t)) at every t.
    """
    from src.dynamic_risk import one_step_map

    tree = build_homogeneous_binary_tree(3, p=0.5)
    rng = np.random.default_rng(50)
    C_list = _build_stream(tree, rng)
    rhos = [make_rho("avar", alpha=0.5)] * 3
    V = continuation_value(tree, C_list, rhos)

    for t in range(3):
        Y_next = C_list[t] + V[t + 1]
        V_direct = one_step_map(tree, t, Y_next, rhos[t])
        np.testing.assert_allclose(V[t], V_direct, atol=1e-12)


# ---------------------------------------------------------------------------
# Aggregate loss comparator
# ---------------------------------------------------------------------------

def test_aggregate_loss_comparator_keys():
    """aggregate_loss_comparator returns dict with expected keys."""
    tree = build_homogeneous_binary_tree(3, p=0.5)
    rng = np.random.default_rng(60)
    C_list = _build_stream(tree, rng)
    rhos = [make_rho("expectation")] * 3
    result = aggregate_loss_comparator(tree, C_list, rhos)
    assert "V" in result
    assert "R" in result
    assert "X_agg" in result
    assert "delta_R0" in result


def test_aggregate_loss_expectation_equal():
    """
    Under expectation, V_0 = R_0(sum C_s) because expectation is additive.
    """
    tree = build_homogeneous_binary_tree(3, p=0.5)
    rng = np.random.default_rng(70)
    C_list = _build_stream(tree, rng)
    rhos = [make_rho("expectation")] * 3
    result = aggregate_loss_comparator(tree, C_list, rhos)
    assert abs(result["delta_R0"]) < 1e-10


# ---------------------------------------------------------------------------
# One-step cash evaluator consistency
# ---------------------------------------------------------------------------

def test_one_step_cash_evaluator_equals_one_step_map():
    """one_step_cash_evaluator is identical to one_step_map."""
    from src.dynamic_risk import one_step_map as osm_ref

    tree = build_homogeneous_binary_tree(3, p=0.5)
    rng = np.random.default_rng(80)
    Y = rng.standard_normal(len(tree.levels[1]))
    rho = make_rho("avar", alpha=0.5)
    out_cf = one_step_cash_evaluator(tree, 0, Y, rho)
    out_dr = osm_ref(tree, 0, Y, rho)
    np.testing.assert_allclose(out_cf, out_dr, atol=1e-12)
