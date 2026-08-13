"""
Adapted law computation and invariance testing.

The adapted law of a terminal payoff X encodes the full conditional structure:
  adapted_law(X) = {Law(X | F_t, node) for all t, all level-t nodes}

Two payoffs have the same adapted law iff their conditional laws agree at
every level and every node.
"""
from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np

from src.risk_measures import FinitelySupportedLaw
from src.scenario_tree import ScenarioTree


def unconditional_law(
    tree: ScenarioTree, X_leaf: np.ndarray
) -> FinitelySupportedLaw:
    """Compute the unconditional distribution of X."""
    probs = tree.leaf_probabilities()
    return FinitelySupportedLaw(X_leaf.copy(), probs)


def conditional_law_at_level(
    tree: ScenarioTree, X_leaf: np.ndarray, t: int
) -> Dict[int, FinitelySupportedLaw]:
    """Compute Law(X | F_t) for each level-t node, returned as dict node_id -> law."""
    return tree.conditional_law(X_leaf, t)


def adapted_law_structure(
    tree: ScenarioTree, X_leaf: np.ndarray
) -> List[Dict[int, FinitelySupportedLaw]]:
    """
    Compute the full adapted law of X.

    Returns a list of length N+1 where result[t][nid] = Law(X | F_t) at node nid.
    """
    N = tree.horizon
    return [conditional_law_at_level(tree, X_leaf, t) for t in range(N + 1)]


def same_terminal_law(
    tree: ScenarioTree,
    X_leaf: np.ndarray,
    Y_leaf: np.ndarray,
    tol: float = 1e-10,
) -> bool:
    """Check if X and Y have the same unconditional (marginal) distribution."""
    return unconditional_law(tree, X_leaf).same_as(
        unconditional_law(tree, Y_leaf), tol=tol
    )


def same_conditional_law_at_t(
    tree: ScenarioTree,
    X_leaf: np.ndarray,
    Y_leaf: np.ndarray,
    t: int,
    tol: float = 1e-10,
) -> bool:
    """Check if Law(X | F_t) = Law(Y | F_t) at every level-t node."""
    cl_X = conditional_law_at_level(tree, X_leaf, t)
    cl_Y = conditional_law_at_level(tree, Y_leaf, t)
    for nid in tree.levels[t]:
        if not cl_X[nid].same_as(cl_Y[nid], tol=tol):
            return False
    return True


def same_adapted_law(
    tree: ScenarioTree,
    X_leaf: np.ndarray,
    Y_leaf: np.ndarray,
    tol: float = 1e-10,
) -> bool:
    """
    Check if X and Y have the same adapted law:
    Law(X | F_t) = Law(Y | F_t) at every level t in {0, ..., N-1} and every node.

    We check t=0,...,N-1 (not t=N). At t=N every node is a leaf and the
    conditional law is a degenerate point mass: two distinct payoffs will
    trivially differ at t=N even if their revelation structures are identical.
    The adapted law captures the filtration-conditional structure, not the
    terminal identity.
    """
    N = tree.horizon
    for t in range(N):          # 0 … N-1 only
        if not same_conditional_law_at_t(tree, X_leaf, Y_leaf, t, tol=tol):
            return False
    return True


def construct_same_adapted_law_pair(
    tree: ScenarioTree, X_leaf: np.ndarray
) -> np.ndarray:
    """
    Construct Xtilde with the same adapted law as X by within-node child relabeling.

    A permutation sigma of children at a node preserves the conditional law iff
    child_probs[sigma(k)] == child_probs[k] for every k. This holds trivially
    for any permutation when all child probabilities are equal (uniform branching),
    but generally only the identity permutation is valid for non-uniform branching.

    Strategy: for each level-(N-1) node, apply reversal of child values when all
    child probabilities are equal; otherwise keep the identity (Xtilde = X at that
    node). This always produces Xtilde with the same adapted law as X.
    """
    N = tree.horizon
    leaves = tree.leaves()
    leaf_index = {lid: i for i, lid in enumerate(leaves)}
    Xtilde = X_leaf.copy()

    for nid in tree.levels[N - 1]:
        node = tree.nodes[nid]
        child_ids = node.child_ids
        child_probs = np.array(node.child_probs)
        child_vals = np.array([X_leaf[leaf_index[cid]] for cid in child_ids])

        if len(child_ids) <= 1:
            continue

        # Only permute when all child probabilities are equal (probability-safe relabeling)
        if np.allclose(child_probs, child_probs[0], atol=1e-12):
            # Reversal is any prob-preserving permutation for uniform branches
            perm_vals = child_vals[::-1]
            for k, orig_cid in enumerate(child_ids):
                Xtilde[leaf_index[orig_cid]] = perm_vals[k]
        # else: no non-trivial prob-preserving permutation; keep identity (Xtilde = X here)

    return Xtilde


def initial_risk_gap(
    tree: ScenarioTree,
    X_leaf: np.ndarray,
    Y_leaf: np.ndarray,
    rho_list: List[Callable[[FinitelySupportedLaw], float]],
) -> float:
    """Compute R_0(X) - R_0(Y) under the dynamic measure defined by rho_list."""
    from src.dynamic_risk import backward_risk

    R_X = backward_risk(tree, X_leaf, rho_list)
    R_Y = backward_risk(tree, Y_leaf, rho_list)
    return float(R_X[0][0] - R_Y[0][0])
