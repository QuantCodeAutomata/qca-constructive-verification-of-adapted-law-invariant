"""
Cash-flow extension of dynamic risk measures.

For a discounted loss stream C = (C_1, ..., C_N), where C_t is F_t-measurable,
the continuation value process satisfies:
  V_N = 0
  V_t = rho_t(Law(C_{t+1} + V_{t+1} | F_t))   for t = N-1, ..., 0

The one-step cash-flow evaluator is H_t(Y) = rho_t(Law(Y | F_t)).
Dated cash additivity: H_t(Y + m) = H_t(Y) + m for F_t-measurable m.
"""
from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np

from src.dynamic_risk import one_step_map
from src.risk_measures import FinitelySupportedLaw
from src.scenario_tree import ScenarioTree


def continuation_value(
    tree: ScenarioTree,
    C_list: List[np.ndarray],
    rho_list: List[Callable[[FinitelySupportedLaw], float]],
) -> List[np.ndarray]:
    """
    Compute continuation values V_t for t = N, ..., 0.

    Parameters
    ----------
    tree     : ScenarioTree
    C_list   : list of N arrays; C_list[t] = values of C_{t+1} at level-(t+1) nodes
    rho_list : list of N static risk measures

    Returns
    -------
    List of length N+1; V[t] is values at level-t nodes; V[N] = 0.
    """
    N = tree.horizon
    assert len(C_list) == N, f"Need {N} cash flows, got {len(C_list)}"
    assert len(rho_list) == N

    V: List[np.ndarray | None] = [None] * (N + 1)
    V[N] = np.zeros(len(tree.levels[N]))  # V_N = 0

    for t in range(N - 1, -1, -1):
        # Y_{t+1} = C_{t+1} + V_{t+1}, both at level t+1
        Y_next = C_list[t] + V[t + 1]  # type: ignore[operator]
        V[t] = one_step_map(tree, t, Y_next, rho_list[t])

    return V  # type: ignore[return-value]


def one_step_cash_evaluator(
    tree: ScenarioTree,
    t: int,
    Y_next: np.ndarray,
    rho_t: Callable[[FinitelySupportedLaw], float],
) -> np.ndarray:
    """
    H_t(Y) = rho_t(Law(Y | F_t)) for each level-t node.

    Parameters
    ----------
    Y_next : F_{t+1}-measurable values at level-(t+1) nodes
    """
    return one_step_map(tree, t, Y_next, rho_t)


def dated_cash_additivity_residual(
    tree: ScenarioTree,
    t: int,
    Y_next: np.ndarray,
    m_level: np.ndarray,
    rho_t: Callable[[FinitelySupportedLaw], float],
) -> float:
    """
    Verify H_t(Y + m) = H_t(Y) + m for F_t-measurable m.

    Parameters
    ----------
    Y_next  : F_{t+1}-measurable, values at level-(t+1) nodes
    m_level : F_t-measurable, values at level-t nodes

    Returns
    -------
    Max absolute residual (should be 0 by cash additivity).
    """
    level_t = tree.levels[t]
    level_tp1 = tree.levels[t + 1]
    tp1_idx = {nid: i for i, nid in enumerate(level_tp1)}

    # Embed m (F_t-meas) to level t+1 by broadcasting to children
    m_tp1 = np.zeros(len(level_tp1))
    for i, nid in enumerate(level_t):
        node = tree.nodes[nid]
        for cid in node.child_ids:
            m_tp1[tp1_idx[cid]] = m_level[i]

    Ht_Y = one_step_map(tree, t, Y_next, rho_t)
    Ht_Ym = one_step_map(tree, t, Y_next + m_tp1, rho_t)
    residual = Ht_Ym - Ht_Y - m_level
    return float(np.max(np.abs(residual)))


def aggregate_loss_comparator(
    tree: ScenarioTree,
    C_list: List[np.ndarray],
    rho_list: List[Callable[[FinitelySupportedLaw], float]],
) -> Dict:
    """
    Compare cash-flow continuation values V_t with dynamic risk of the
    aggregate terminal loss X = sum_{s=1}^N C_s.

    Returns dict with keys: V, R, X_agg, delta (V[0][0] - R[0][0]).
    """
    from src.dynamic_risk import backward_risk

    N = tree.horizon
    V = continuation_value(tree, C_list, rho_list)

    # Build aggregate loss at leaves: X = sum C_s embedded to leaves
    X_agg = np.zeros(len(tree.leaves()))
    for t_idx in range(N):
        X_agg += tree.embed_level_to_leaves(t_idx + 1, C_list[t_idx])

    R = backward_risk(tree, X_agg, rho_list)

    return {
        "V": V,
        "R": R,
        "X_agg": X_agg,
        "delta_R0": float(V[0][0] - R[0][0]),
    }
