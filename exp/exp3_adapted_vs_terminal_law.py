"""
Exp 3 — Adapted law versus terminal law: constructive separation.

Key demonstrations:
  A) Same terminal law, different adapted law => R_0 can differ (separation example).
  B) Same adapted law => R_0 always equal (adapted-law invariance).

Canonical separation example (N=2, binary tree with prob p):
  X = 1_{U_1 <= p}  (early revelation: determined by F_1 innovation)
  Y = 1_{U_2 <= p}  (late revelation:  determined by F_2 innovation)
  => Law(X) = Law(Y) = Bernoulli(p) on {0,1}
  => Law(X|F_1) is degenerate (X revealed), Law(Y|F_1) is still Bernoulli(p)

Sweep p in {0.1, 0.25, 0.5, 0.75, 0.9} and multiple one-step families.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.scenario_tree import ScenarioTree
from src.risk_measures import make_rho
from src.dynamic_risk import backward_risk
from src.adapted_law import (
    same_terminal_law,
    same_conditional_law_at_t,
    same_adapted_law,
    construct_same_adapted_law_pair,
    initial_risk_gap,
    unconditional_law,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
TOL = 1e-10


# ---------------------------------------------------------------------------
# Tree builder for N=2 binary tree
# ---------------------------------------------------------------------------

def build_n2_binary_tree(p: float) -> ScenarioTree:
    """
    Build N=2 binary tree.
    Root -> two level-1 nodes (prob p, 1-p)
    Each level-1 node -> two level-2 leaves (prob p, 1-p) — independent.

    Node/leaf layout:
      root(0) -> node_A(1)[prob p], node_B(2)[prob 1-p]
      node_A  -> leaf_00(3)[p*p], leaf_01(4)[p*(1-p)]
      node_B  -> leaf_10(5)[(1-p)*p], leaf_11(6)[(1-p)*(1-p)]

    Level 2 leaves in order: [3,4,5,6]
    Leaf probs: [p^2, p(1-p), (1-p)p, (1-p)^2]
    """
    tree = ScenarioTree(horizon=2)
    # Root -> level 1
    n1, n2 = tree.add_children(0, [p, 1.0 - p])
    # Level 1 -> level 2
    tree.add_children(n1, [p, 1.0 - p])
    tree.add_children(n2, [p, 1.0 - p])
    return tree


def early_revelation_X(p: float) -> np.ndarray:
    """
    X = 1_{first step goes 'up'} — F_1-measurable.
    Value on leaves [p^2, p(1-p), (1-p)p, (1-p)^2] = [1,1,0,0].
    """
    return np.array([1.0, 1.0, 0.0, 0.0])


def late_revelation_Y(p: float) -> np.ndarray:
    """
    Y = 1_{second step goes 'up'} — NOT F_1-measurable.
    Value on leaves [p^2, p(1-p), (1-p)p, (1-p)^2] = [1,0,1,0].
    """
    return np.array([1.0, 0.0, 1.0, 0.0])


# ---------------------------------------------------------------------------
# Risk measure configurations
# ---------------------------------------------------------------------------

KUSUOKA_M = [
    {"alphas": [0.0, 0.5], "weights": [0.5, 0.5]},
    {"alphas": [0.3, 0.7], "weights": [0.5, 0.5]},
]

# Time-varying: rho_0 = expectation, rho_1 = AVaR_0.5
def make_rho_list_mixed(alpha1: float = 0.5) -> list:
    return [make_rho("expectation"), make_rho("avar", alpha=alpha1)]


def make_rho_list_homogeneous(family: str, **params) -> list:
    return [make_rho(family, **params), make_rho(family, **params)]


CONFIGS = [
    ("exp_AVaR",    [make_rho("expectation"), make_rho("avar", alpha=0.5)]),
    ("AVaR_wc",     [make_rho("avar", alpha=0.3), make_rho("worst_case")]),
    ("entropic1",   [make_rho("entropic", gamma=2.0), make_rho("entropic", gamma=2.0)]),
    ("kusuoka",     [make_rho("kusuoka", M_t=KUSUOKA_M), make_rho("kusuoka", M_t=KUSUOKA_M)]),
    ("AVaR07_exp",  [make_rho("avar", alpha=0.7), make_rho("expectation")]),
]

P_GRID = [0.1, 0.25, 0.5, 0.75, 0.9]


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def run_separation_example(p: float, rho_list: list, config_name: str) -> dict:
    """
    Run the early-vs-late revelation separation example for given p and rho_list.
    """
    tree = build_n2_binary_tree(p)
    X = early_revelation_X(p)
    Y = late_revelation_Y(p)

    # Terminal law equality
    tl_equal = same_terminal_law(tree, X, Y)
    # Conditional law at t=1 equality
    cl1_equal = same_conditional_law_at_t(tree, X, Y, t=1)
    # Adapted law equality
    al_equal  = same_adapted_law(tree, X, Y)

    R_X = backward_risk(tree, X, rho_list)
    R_Y = backward_risk(tree, Y, rho_list)
    R0_X = float(R_X[0][0])
    R0_Y = float(R_Y[0][0])
    gap  = R0_X - R0_Y

    return {
        "config":          config_name,
        "p":               p,
        "same_terminal_law": bool(tl_equal),
        "same_cond_law_t1":  bool(cl1_equal),
        "same_adapted_law":  bool(al_equal),
        "R0_X":            R0_X,
        "R0_Y":            R0_Y,
        "gap_R0":          gap,
        "separation_found": abs(gap) > 1e-8 and bool(tl_equal) and not bool(al_equal),
    }


def run_same_adapted_law_pairs(p: float, rho_list: list, config_name: str) -> dict:
    """
    Construct pairs with the same adapted law and verify equal R_0.
    """
    tree = build_n2_binary_tree(p)
    np.random.seed(99)
    X = np.array([1., 2., -1., 0.5])
    Xtilde = construct_same_adapted_law_pair(tree, X)

    al_equal = same_adapted_law(tree, X, Xtilde)
    gap = initial_risk_gap(tree, X, Xtilde, rho_list)

    return {
        "config":          config_name,
        "p":               p,
        "same_adapted_law": bool(al_equal),
        "R0_gap":          gap,
        "AL_inv_pass":     abs(gap) < TOL,
    }


# ---------------------------------------------------------------------------
# N=3 extension
# ---------------------------------------------------------------------------

def build_n3_binary_tree(p: float) -> ScenarioTree:
    """Build N=3 binary tree with uniform branching prob p and 1-p."""
    tree = ScenarioTree(horizon=3)
    level1 = tree.add_children(0, [p, 1.0 - p])
    for n1 in level1:
        level2 = tree.add_children(n1, [p, 1.0 - p])
        for n2 in level2:
            tree.add_children(n2, [p, 1.0 - p])
    return tree


def run_n3_separation(p: float, rho_list: list, config_name: str) -> dict:
    """
    N=3 example: X depends on F_1 only, Y depends on F_3 only.
    """
    tree = build_n3_binary_tree(p)
    n_leaves = len(tree.leaves())
    # X = 1_{first branch up}: leaves in groups of 4 (up-up,up-down,down-up,down-down)
    X = np.array([1., 1., 1., 1., 0., 0., 0., 0.], dtype=float)
    # Y = 1_{third branch up}: alternating on finest level
    Y = np.tile([1., 0.], n_leaves // 2).astype(float)

    assert len(X) == n_leaves and len(Y) == n_leaves

    tl_equal = same_terminal_law(tree, X, Y)
    al_equal  = same_adapted_law(tree, X, Y)
    R_X = backward_risk(tree, X, rho_list)
    R_Y = backward_risk(tree, Y, rho_list)
    R0_X = float(R_X[0][0])
    R0_Y = float(R_Y[0][0])

    return {
        "config":          config_name + "_N3",
        "p":               p,
        "same_terminal_law": bool(tl_equal),
        "same_adapted_law":  bool(al_equal),
        "R0_X":            R0_X,
        "R0_Y":            R0_Y,
        "gap_R0":          R0_X - R0_Y,
        "separation_found": abs(R0_X - R0_Y) > 1e-8 and bool(tl_equal),
    }


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_exp3() -> tuple:
    sep_rows = []
    inv_rows = []
    n3_rows  = []

    for config_name, rho_list in CONFIGS:
        for p in P_GRID:
            sep_rows.append(run_separation_example(p, rho_list, config_name))
            inv_rows.append(run_same_adapted_law_pairs(p, rho_list, config_name))

        # N=3 only for first two configs; extend rho_list to length 3
        if config_name in ("exp_AVaR", "AVaR_wc"):
            rho_list_n3 = rho_list + [rho_list[-1]]
            for p in P_GRID:
                n3_rows.append(run_n3_separation(p, rho_list_n3, config_name))

    df_sep = pd.DataFrame(sep_rows)
    df_inv = pd.DataFrame(inv_rows)
    df_n3  = pd.DataFrame(n3_rows)

    print("\n=== Separation table (same terminal law, diff adapted law) ===")
    print(df_sep[["config", "p", "same_terminal_law", "same_adapted_law",
                   "R0_X", "R0_Y", "gap_R0", "separation_found"]].to_string(index=False))

    print("\n=== Adapted-law invariance table (same adapted law => same R_0) ===")
    print(df_inv[["config", "p", "same_adapted_law", "R0_gap", "AL_inv_pass"]].to_string(index=False))

    return df_sep, df_inv, df_n3


def make_plots(df_sep: pd.DataFrame, df_inv: pd.DataFrame) -> None:
    """Plot R_0 gap for early vs. late revelation across p and configs."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: gap for separation pairs
    for config in df_sep["config"].unique():
        sub = df_sep[df_sep["config"] == config].sort_values("p")
        axes[0].plot(sub["p"], sub["gap_R0"], marker="o", label=config)
    axes[0].axhline(0, color="black", linestyle="--")
    axes[0].set_title("R0(X_early) - R0(Y_late)\n(same terminal law, diff adapted law)")
    axes[0].set_xlabel("p")
    axes[0].set_ylabel("R0 gap")
    axes[0].legend(fontsize=7)

    # Right: adapted-law invariance gap
    for config in df_inv["config"].unique():
        sub = df_inv[df_inv["config"] == config].sort_values("p")
        axes[1].plot(sub["p"], np.abs(sub["R0_gap"]), marker="o", label=config)
    axes[1].set_yscale("log")
    axes[1].axhline(TOL, color="red", linestyle="--", label="tol")
    axes[1].set_title("Adapted-law invariance: |R0(X) - R0(Xtilde)|")
    axes[1].set_xlabel("p")
    axes[1].set_ylabel("|R0 gap|")
    axes[1].legend(fontsize=7)

    plt.suptitle("Exp 3 — Adapted Law vs Terminal Law", fontsize=13)
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "exp3_plots.png")
    plt.savefig(out, dpi=120)
    plt.close()
    print(f"Plot saved: {out}")


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df_sep, df_inv, df_n3 = run_exp3()

    df_sep.to_csv(os.path.join(RESULTS_DIR, "exp3_separation.csv"), index=False)
    df_inv.to_csv(os.path.join(RESULTS_DIR, "exp3_invariance.csv"), index=False)
    df_n3.to_csv(os.path.join(RESULTS_DIR, "exp3_n3.csv"), index=False)

    # All adapted-law-invariance tests should pass
    all_inv = df_inv["AL_inv_pass"].all()
    print(f"\nAdapted-law invariance: ALL PASS = {all_inv}")
    # At least one separation should be found per non-entropic config
    seps = df_sep.groupby("config")["separation_found"].any()
    print("\nSeparation found per config:")
    print(seps.to_string())

    make_plots(df_sep, df_inv)
