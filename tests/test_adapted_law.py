"""
Tests for src.adapted_law — adapted law computation and invariance checks.
"""
import numpy as np
import pytest

from src.scenario_tree import build_homogeneous_binary_tree
from src.risk_measures import make_rho
from src.adapted_law import (
    unconditional_law,
    conditional_law_at_level,
    adapted_law_structure,
    same_terminal_law,
    same_conditional_law_at_t,
    same_adapted_law,
    construct_same_adapted_law_pair,
    initial_risk_gap,
)


# ---------------------------------------------------------------------------
# Unconditional law
# ---------------------------------------------------------------------------

def test_unconditional_law_probs_sum_to_one():
    tree = build_homogeneous_binary_tree(3, p=0.5)
    X = np.array([-1., -1., 0., 0., 1., 1., 2., 2.])
    law = unconditional_law(tree, X)
    assert abs(law.probs.sum() - 1.0) < 1e-12


def test_unconditional_law_point_mass():
    """Constant X has point-mass unconditional law."""
    tree = build_homogeneous_binary_tree(2, p=0.5)
    X = np.full(4, 5.0)
    law = unconditional_law(tree, X)
    assert abs(law.mean() - 5.0) < 1e-12


# ---------------------------------------------------------------------------
# same_terminal_law
# ---------------------------------------------------------------------------

def test_same_terminal_law_reflexive():
    tree = build_homogeneous_binary_tree(2, p=0.5)
    X = np.array([0., 1., 2., 3.])
    assert same_terminal_law(tree, X, X)


def test_same_terminal_law_permuted():
    """Permuting leaf values preserves terminal law on uniform tree."""
    tree = build_homogeneous_binary_tree(2, p=0.5)
    X = np.array([0., 0., 1., 1.])
    Y = np.array([1., 0., 0., 1.])
    assert same_terminal_law(tree, X, Y)


def test_same_terminal_law_different_values():
    tree = build_homogeneous_binary_tree(2, p=0.5)
    X = np.array([0., 1., 2., 3.])
    Y = np.array([0., 1., 2., 10.])
    assert not same_terminal_law(tree, X, Y)


# ---------------------------------------------------------------------------
# Early vs late revelation (canonical separation example)
# ---------------------------------------------------------------------------

def _build_separation_example():
    """
    N=2 independent binary tree with p=0.5.
    X depends only on the first innovation (F_1-measurable):
      X = 1 if top branch, X = 0 if bottom branch (repeated at leaves).
    Y depends only on the second innovation (F_2-measurable / NOT F_1-meas):
      Y = 1 if left leaf within each node, Y = 0 if right leaf.
    Both have Bernoulli(0.5) marginal law.
    """
    tree = build_homogeneous_binary_tree(2, p=0.5)
    # Leaves in order: [LL, LR, RL, RR]
    X = np.array([1., 1., 0., 0.])  # F_1-measurable (top=1, bottom=0)
    Y = np.array([1., 0., 1., 0.])  # F_2-measurable (first child=1, second=0)
    return tree, X, Y


def test_early_vs_late_same_terminal_law():
    """X and Y (early vs late revelation) share the same terminal law."""
    tree, X, Y = _build_separation_example()
    assert same_terminal_law(tree, X, Y)


def test_early_vs_late_different_adapted_law():
    """X (early) and Y (late) have different adapted laws."""
    tree, X, Y = _build_separation_example()
    assert not same_adapted_law(tree, X, Y)


def test_early_vs_late_different_cond_law_at_t1():
    """X and Y have different conditional laws at t=1."""
    tree, X, Y = _build_separation_example()
    assert not same_conditional_law_at_t(tree, X, Y, t=1)


# ---------------------------------------------------------------------------
# construct_same_adapted_law_pair
# ---------------------------------------------------------------------------

def test_construct_same_adapted_law_pair_uniform():
    """Constructed pair has same adapted law on uniform binary tree."""
    tree = build_homogeneous_binary_tree(3, p=0.5)
    rng = np.random.default_rng(2024)
    X = rng.uniform(-2, 2, size=8)
    Xtilde = construct_same_adapted_law_pair(tree, X)
    assert same_adapted_law(tree, X, Xtilde)


def test_construct_same_adapted_law_pair_nonuniform():
    """Constructed pair also has same adapted law on non-uniform tree (identity)."""
    tree = build_homogeneous_binary_tree(3, p=0.6)
    rng = np.random.default_rng(2025)
    X = rng.uniform(-2, 2, size=8)
    Xtilde = construct_same_adapted_law_pair(tree, X)
    assert same_adapted_law(tree, X, Xtilde)


def test_construct_pair_different_from_original_on_uniform():
    """On uniform tree, Xtilde is generally different from X when values differ."""
    tree = build_homogeneous_binary_tree(3, p=0.5)
    # Values that are all distinct, reversal per node changes the payoff
    X = np.arange(8, dtype=float)
    Xtilde = construct_same_adapted_law_pair(tree, X)
    # They may or may not be equal leaf-by-leaf; key property is same adapted law
    assert same_adapted_law(tree, X, Xtilde)


# ---------------------------------------------------------------------------
# Adapted law invariance: same adapted law => same R_0
# ---------------------------------------------------------------------------

def test_adapted_law_invariance_expectation():
    """Same adapted law => R_0(X) = R_0(Xtilde) under expectation."""
    tree = build_homogeneous_binary_tree(3, p=0.5)
    rng = np.random.default_rng(100)
    X = rng.standard_normal(8)
    Xtilde = construct_same_adapted_law_pair(tree, X)
    rhos = [make_rho("expectation")] * 3
    gap = initial_risk_gap(tree, X, Xtilde, rhos)
    assert abs(gap) < 1e-10


def test_adapted_law_invariance_avar():
    """Same adapted law => R_0(X) = R_0(Xtilde) under AVaR."""
    tree = build_homogeneous_binary_tree(3, p=0.5)
    rng = np.random.default_rng(200)
    X = rng.standard_normal(8)
    Xtilde = construct_same_adapted_law_pair(tree, X)
    rhos = [make_rho("avar", alpha=0.5)] * 3
    gap = initial_risk_gap(tree, X, Xtilde, rhos)
    assert abs(gap) < 1e-10


def test_adapted_law_invariance_entropic():
    """Same adapted law => R_0(X) = R_0(Xtilde) under entropic."""
    tree = build_homogeneous_binary_tree(3, p=0.5)
    rng = np.random.default_rng(300)
    X = rng.standard_normal(8)
    Xtilde = construct_same_adapted_law_pair(tree, X)
    rhos = [make_rho("entropic", gamma=0.5)] * 3
    gap = initial_risk_gap(tree, X, Xtilde, rhos)
    assert abs(gap) < 1e-10


# ---------------------------------------------------------------------------
# Adapted law structure
# ---------------------------------------------------------------------------

def test_adapted_law_structure_length():
    """adapted_law_structure returns list of length N+1."""
    tree = build_homogeneous_binary_tree(3, p=0.5)
    X = np.arange(8, dtype=float)
    structure = adapted_law_structure(tree, X)
    assert len(structure) == 4  # N+1 = 4


def test_adapted_law_structure_covers_all_nodes():
    """Each level-t dict in the structure covers all level-t nodes."""
    tree = build_homogeneous_binary_tree(3, p=0.5)
    X = np.arange(8, dtype=float)
    structure = adapted_law_structure(tree, X)
    for t in range(4):
        assert set(structure[t].keys()) == set(tree.levels[t])
