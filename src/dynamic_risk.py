"""
Dynamic risk measure construction via backward conditional-law recursion.

For a list of static risk functionals rho_0, ..., rho_{N-1} and a terminal
payoff X in L^inf(F_N), the dynamic risk measure is defined by:
  R_N(X) = X
  R_t(X) = rho_t(Law(R_{t+1}(X) | F_t))   for t = N-1, ..., 0

All random variables at time t are represented as numpy arrays indexed by
nodes at level t of the ScenarioTree (in tree.levels[t] order).
"""
from __future__ import annotations

from typing import Callable, List

import numpy as np

from src.risk_measures import FinitelySupportedLaw
from src.scenario_tree import ScenarioTree


def one_step_map(
    tree: ScenarioTree,
    t: int,
    Y_next: np.ndarray,
    rho_t: Callable[[FinitelySupportedLaw], float],
) -> np.ndarray:
    """
    Compute S_t(Y) = rho_t(Law(Y | F_t)) for each level-t node.

    Parameters
    ----------
    tree   : ScenarioTree
    t      : time index (0 <= t < N)
    Y_next : F_{t+1}-measurable values at level-(t+1) nodes
    rho_t  : static law-invariant risk functional

    Returns
    -------
    np.ndarray of shape (len(tree.levels[t]),) — F_t-measurable values
    """
    level_tp1 = tree.levels[t + 1]
    level_t = tree.levels[t]
    tp1_index = {nid: i for i, nid in enumerate(level_tp1)}
    result = np.zeros(len(level_t))
    for i, nid in enumerate(level_t):
        node = tree.nodes[nid]
        child_vals = np.array([Y_next[tp1_index[cid]] for cid in node.child_ids])
        child_probs = np.array(node.child_probs)
        law = FinitelySupportedLaw(child_vals, child_probs)
        result[i] = rho_t(law)
    return result


def backward_risk(
    tree: ScenarioTree,
    X_leaf: np.ndarray,
    rho_list: List[Callable[[FinitelySupportedLaw], float]],
) -> List[np.ndarray]:
    """
    Compute the dynamic risk R_t(X) for t = N, N-1, ..., 0.

    Parameters
    ----------
    tree      : ScenarioTree
    X_leaf    : terminal payoff values at leaves (shape: n_leaves)
    rho_list  : list of N static risk measures, rho_list[t] for step t -> t+1

    Returns
    -------
    List of length N+1; R[t] is the array of R_t(X) values at level-t nodes.
    R[N] = X_leaf (leaves).
    """
    N = tree.horizon
    assert len(rho_list) == N, f"Need {N} risk measures, got {len(rho_list)}"
    assert len(X_leaf) == len(tree.leaves()), (
        f"X_leaf length {len(X_leaf)} != {len(tree.leaves())} leaves"
    )
    R: List[np.ndarray | None] = [None] * (N + 1)
    R[N] = X_leaf.copy()
    for t in range(N - 1, -1, -1):
        R[t] = one_step_map(tree, t, R[t + 1], rho_list[t])  # type: ignore[arg-type]
    return R  # type: ignore[return-value]


def time_consistency_residual(
    tree: ScenarioTree,
    X_leaf: np.ndarray,
    rho_list: List[Callable[[FinitelySupportedLaw], float]],
    t: int,
) -> float:
    """
    Compute max|R_t(X) - R_t(R_{t+1}(X))|.

    By construction R_t(X) = S_t(R_{t+1}(X)) = one_step_map(..., R[t+1], ...)
    so this should be 0.
    """
    R = backward_risk(tree, X_leaf, rho_list)
    Rt_X = R[t]
    Rt_Rtp1 = one_step_map(tree, t, R[t + 1], rho_list[t])
    return float(np.max(np.abs(Rt_X - Rt_Rtp1)))


def cash_additivity_residual(
    tree: ScenarioTree,
    X_leaf: np.ndarray,
    m_level: np.ndarray,
    t: int,
    rho_list: List[Callable[[FinitelySupportedLaw], float]],
) -> float:
    """
    Verify cash additivity: R_t(X + m) = R_t(X) + m for F_t-measurable m.

    Parameters
    ----------
    m_level : values of m at level-t nodes (shape: len(tree.levels[t]))
    """
    m_leaf = tree.embed_level_to_leaves(t, m_level)
    X_plus_m = X_leaf + m_leaf
    R_X = backward_risk(tree, X_leaf, rho_list)
    R_Xm = backward_risk(tree, X_plus_m, rho_list)
    residual = R_Xm[t] - R_X[t] - m_level
    return float(np.max(np.abs(residual)))


def normalization_residual(
    tree: ScenarioTree,
    rho_list: List[Callable[[FinitelySupportedLaw], float]],
) -> float:
    """
    Verify R_t(0) = 0 for all t. Returns max absolute residual across t.
    """
    N = tree.horizon
    X_zero = np.zeros(len(tree.leaves()))
    R = backward_risk(tree, X_zero, rho_list)
    return max(float(np.max(np.abs(R[t]))) for t in range(N + 1))


def monotonicity_residual(
    tree: ScenarioTree,
    X_leaf: np.ndarray,
    Y_leaf: np.ndarray,
    rho_list: List[Callable[[FinitelySupportedLaw], float]],
) -> float:
    """
    Given X <= Y leaf-wise, compute max_t max(R_t(X) - R_t(Y)).
    Should be <= 0 for monotone dynamic risk measures.
    """
    assert np.all(X_leaf <= Y_leaf + 1e-12), "X must be <= Y for monotonicity test"
    R_X = backward_risk(tree, X_leaf, rho_list)
    R_Y = backward_risk(tree, Y_leaf, rho_list)
    max_violation = 0.0
    for t in range(tree.horizon + 1):
        viol = float(np.max(R_X[t] - R_Y[t]))
        max_violation = max(max_violation, viol)
    return max_violation
