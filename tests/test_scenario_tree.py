"""
Tests for src.scenario_tree — ScenarioTree construction and navigation.
"""
import numpy as np
import pytest

from src.scenario_tree import (
    ScenarioTree,
    build_homogeneous_binary_tree,
    build_homogeneous_ternary_tree,
)


# ---------------------------------------------------------------------------
# ScenarioTree construction
# ---------------------------------------------------------------------------

def test_binary_tree_leaf_count():
    """Binary tree of depth N has 2^N leaves."""
    for N in [2, 3, 4]:
        tree = build_homogeneous_binary_tree(N, p=0.5)
        assert len(tree.leaves()) == 2 ** N, f"Expected {2**N} leaves for N={N}"


def test_ternary_tree_leaf_count():
    """Ternary tree of depth N has 3^N leaves."""
    for N in [2, 3]:
        tree = build_homogeneous_ternary_tree(N)
        assert len(tree.leaves()) == 3 ** N, f"Expected {3**N} leaves for N={N}"


def test_leaf_probabilities_sum_to_one():
    """Leaf path probabilities must sum to 1."""
    for N in [2, 3, 4]:
        tree = build_homogeneous_binary_tree(N, p=0.5)
        probs = tree.leaf_probabilities()
        assert abs(probs.sum() - 1.0) < 1e-10


def test_leaf_probabilities_positive():
    """All leaf probabilities must be strictly positive."""
    tree = build_homogeneous_binary_tree(3, p=0.6)
    probs = tree.leaf_probabilities()
    assert np.all(probs > 0)


def test_level_node_counts_binary():
    """Level t of a binary tree has 2^t nodes."""
    N = 3
    tree = build_homogeneous_binary_tree(N, p=0.5)
    for t in range(N + 1):
        expected = 2 ** t
        assert len(tree.levels[t]) == expected, f"Expected {expected} nodes at level {t}"


def test_add_children_invalid_probs():
    """Adding children with probs not summing to 1 raises AssertionError."""
    tree = ScenarioTree(horizon=2)
    with pytest.raises(AssertionError):
        tree.add_children(0, [0.6, 0.6])  # sum = 1.2 != 1


def test_ancestor_at_time():
    """ancestor_at_time returns correct node."""
    tree = build_homogeneous_binary_tree(3, p=0.5)
    for leaf in tree.leaves():
        anc0 = tree.ancestor_at_time(leaf, 0)
        assert anc0 == 0, "Ancestor at time 0 should be root"
        anc_N = tree.ancestor_at_time(leaf, tree.horizon)
        assert anc_N == leaf, "Ancestor at time N should be self (leaf)"


def test_descendants_of_root():
    """descendants_of(root) returns all leaves."""
    tree = build_homogeneous_binary_tree(3, p=0.5)
    desc = tree.descendants_of(0)
    assert set(desc) == set(tree.leaves())


def test_embed_level_to_leaves_correct():
    """embed_level_to_leaves is constant on each subtree."""
    tree = build_homogeneous_binary_tree(3, p=0.5)
    level_1 = tree.levels[1]
    vals = np.array([10.0, 20.0])  # Two level-1 nodes
    embedded = tree.embed_level_to_leaves(1, vals)
    leaves = tree.leaves()
    for i, lid in enumerate(leaves):
        anc = tree.ancestor_at_time(lid, 1)
        expected = vals[level_1.index(anc)]
        assert embedded[i] == expected


def test_one_step_conditional_law_probabilities():
    """Conditional law probs at each node sum to 1."""
    tree = build_homogeneous_binary_tree(3, p=0.5)
    Y = np.random.randn(len(tree.levels[1]))  # level-1 values
    cond_laws = tree.one_step_conditional_law(Y, 0)
    for nid, law in cond_laws.items():
        assert abs(law.probs.sum() - 1.0) < 1e-10


def test_conditional_law_probabilities_sum_to_one():
    """Law(X | F_t) probs sum to 1 at every node."""
    tree = build_homogeneous_binary_tree(3, p=0.5)
    X = np.random.randn(len(tree.leaves()))
    for t in range(tree.horizon + 1):
        cond_laws = tree.conditional_law(X, t)
        for nid, law in cond_laws.items():
            assert abs(law.probs.sum() - 1.0) < 1e-10


def test_path_prob_matches_leaf_probs():
    """Path probabilities computed from node.path_prob match product formula."""
    tree = build_homogeneous_binary_tree(3, p=0.5)
    for leaf in tree.leaves():
        path = tree.path_to_root(leaf)
        prod = 1.0
        for k in range(1, len(path)):
            parent = tree.nodes[path[k - 1]]
            child_idx = parent.child_ids.index(path[k])
            prod *= parent.child_probs[child_idx]
        assert abs(prod - tree.nodes[leaf].path_prob) < 1e-12


def test_horizon_attribute():
    """tree.horizon correctly reflects requested depth."""
    for N in [2, 3, 4]:
        tree = build_homogeneous_binary_tree(N)
        assert tree.horizon == N
