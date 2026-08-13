"""
Exp 1 — Constructive verification of adapted-law-invariant dynamic risk measures
via backward conditional-law recursion.

Verifications:
  1. Backward recursion definition: R_N(X)=X, R_t(X)=S_t(R_{t+1}(X))
  2. Time consistency: R_t(X) = R_t(R_{t+1}(X))         [residual = 0]
  3. Adapted-law invariance: same adapted law => equal R_0
  4. Cash additivity: R_t(X+m) = R_t(X)+m               [residual = 0]
  5. Normalization: R_t(0) = 0                           [residual = 0]
  6. Monotonicity: X <= Y => R_t(X) <= R_t(Y)           [violation <= 0]
  7. Identity on F_t-measurable inputs
Across five one-step risk families: expectation, entropic, AVaR, worst-case, Kusuoka.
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

from src.scenario_tree import (
    ScenarioTree,
    build_homogeneous_binary_tree,
    build_homogeneous_ternary_tree,
)
from src.risk_measures import make_rho
from src.dynamic_risk import (
    backward_risk,
    time_consistency_residual,
    cash_additivity_residual,
    normalization_residual,
    monotonicity_residual,
)
from src.adapted_law import (
    same_adapted_law,
    same_terminal_law,
    construct_same_adapted_law_pair,
    initial_risk_gap,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


# ---------------------------------------------------------------------------
# Kusuoka set definitions
# ---------------------------------------------------------------------------

KUSUOKA_M = [
    {"alphas": [0.0, 0.5], "weights": [0.5, 0.5]},
    {"alphas": [0.3, 0.7], "weights": [0.5, 0.5]},
    {"alphas": [0.0, 0.3, 0.7], "weights": [0.3, 0.4, 0.3]},
]

RISK_FAMILIES = [
    ("expectation", {}),
    ("entropic",    {"gamma": 2.0}),
    ("avar",        {"alpha": 0.5}),
    ("worst_case",  {}),
    ("kusuoka",     {"M_t": KUSUOKA_M}),
]


def make_rho_list(family: str, params: dict, N: int):
    """Build a homogeneous list of N identical one-step risk measures."""
    return [make_rho(family, **params)] * N


# ---------------------------------------------------------------------------
# Tree / payoff factories
# ---------------------------------------------------------------------------

def binary_n3_tree() -> tuple:
    """Binary tree, N=3, p=0.5."""
    tree = build_homogeneous_binary_tree(3, p=0.5)
    np.random.seed(42)
    payoffs = [
        np.array([-2., -1., 0., 1., 2., -2., -1., 0.]),          # X1
        np.array([1., 2., 1., -1., 0., 1., 2., -2.]),             # X2
        np.ones(8),                                                 # X3 (constant)
        np.zeros(8),                                                # X4 (zero)
        np.array([-1., -1., -1., -1., 1., 1., 1., 1.]),           # X5 (F1-meas)
    ]
    return tree, payoffs


def ternary_n3_tree() -> tuple:
    """Ternary tree, N=3, equal probs 1/3."""
    tree = build_homogeneous_ternary_tree(3)
    payoffs = [
        np.array([i * 0.5 - 7.0 for i in range(27)]),
        np.tile([-1., 0., 1.], 9),
        np.zeros(27),
        np.ones(27),
        np.tile([2., -2., 1.], 9),
    ]
    return tree, payoffs


def binary_n4_tree() -> tuple:
    """Binary tree, N=4, p=0.6."""
    tree = build_homogeneous_binary_tree(4, p=0.6)
    np.random.seed(7)
    n_leaves = len(tree.leaves())
    payoffs = [
        np.random.uniform(-2, 2, n_leaves),
        np.tile([-1., 1.], n_leaves // 2),
        np.zeros(n_leaves),
        np.ones(n_leaves),
        np.linspace(-2, 2, n_leaves),
    ]
    return tree, payoffs


TREE_FACTORIES = [
    ("binary_N3", binary_n3_tree),
    ("ternary_N3", ternary_n3_tree),
    ("binary_N4", binary_n4_tree),
]

TOL = 1e-10


# ---------------------------------------------------------------------------
# Property checks
# ---------------------------------------------------------------------------

def check_time_consistency(tree, payoffs, rho_list):
    """Return max time-consistency residual over all t and payoffs."""
    N = tree.horizon
    max_res = 0.0
    for X in payoffs:
        for t in range(N - 1):
            res = time_consistency_residual(tree, X, rho_list, t)
            max_res = max(max_res, res)
    return max_res


def check_normalization(tree, rho_list):
    return normalization_residual(tree, rho_list)


def check_cash_additivity(tree, payoffs, rho_list):
    """Test R_0-level cash additivity with scalar shifts from F_0."""
    N = tree.horizon
    max_res = 0.0
    for X in payoffs:
        # m = constant (F_0-measurable scalar)
        for m_val in [0.5, -1.0, 2.0]:
            m_level = np.array([m_val])
            res = cash_additivity_residual(tree, X, m_level, 0, rho_list)
            max_res = max(max_res, res)
    return max_res


def check_monotonicity(tree, payoffs, rho_list):
    """Test X <= Y implies R_t(X) <= R_t(Y)."""
    max_viol = 0.0
    for X in payoffs:
        Y = X + np.abs(np.random.randn(len(X))) * 0.5
        viol = monotonicity_residual(tree, X, Y, rho_list)
        max_viol = max(max_viol, viol)
    return max_viol


def check_adapted_law_invariance(tree, payoffs, rho_list):
    """
    For each payoff X, construct Xtilde with same adapted law and verify R_0 gap = 0.
    """
    max_gap = 0.0
    for X in payoffs:
        Xtilde = construct_same_adapted_law_pair(tree, X)
        assert same_adapted_law(tree, X, Xtilde, tol=1e-10), (
            "construct_same_adapted_law_pair produced different adapted law!"
        )
        gap = abs(initial_risk_gap(tree, X, Xtilde, rho_list))
        max_gap = max(max_gap, gap)
    return max_gap


def check_identity_on_Ft_measurable(tree, rho_list):
    """
    For F_t-measurable Z (constant on each level-t subtree), R_t(Z) = Z.
    Test at each time step.
    """
    N = tree.horizon
    max_err = 0.0
    for t in range(1, N + 1):
        # Build F_t-measurable payoff: equal across all descendants of same level-t node
        level_t = tree.levels[t]
        vals = np.arange(1, len(level_t) + 1, dtype=float)
        Z_leaf = tree.embed_level_to_leaves(t, vals)
        R = backward_risk(tree, Z_leaf, rho_list)
        # R[t] should equal vals (identity at level t)
        err = float(np.max(np.abs(R[t] - vals)))
        max_err = max(max_err, err)
    return max_err


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------

def run_exp1() -> pd.DataFrame:
    """Run all verifications and return a summary DataFrame."""
    np.random.seed(0)
    rows = []

    for tree_name, tree_factory in TREE_FACTORIES:
        tree, payoffs = tree_factory()
        N = tree.horizon

        for fam_name, fam_params in RISK_FAMILIES:
            rho_list = make_rho_list(fam_name, fam_params, N)

            tc_res  = check_time_consistency(tree, payoffs, rho_list)
            norm_res = check_normalization(tree, rho_list)
            ca_res  = check_cash_additivity(tree, payoffs, rho_list)
            mono_viol = check_monotonicity(tree, payoffs, rho_list)
            al_gap  = check_adapted_law_invariance(tree, payoffs, rho_list)
            id_err  = check_identity_on_Ft_measurable(tree, rho_list)

            rows.append({
                "tree":                       tree_name,
                "N":                          N,
                "family":                     fam_name,
                "param":                      str(fam_params),
                "time_consistency_max_res":   tc_res,
                "normalization_max_res":      norm_res,
                "cash_additivity_max_res":    ca_res,
                "monotonicity_max_viol":      mono_viol,
                "adapted_law_inv_max_gap":    al_gap,
                "identity_Ft_meas_max_err":   id_err,
                "TC_pass":    tc_res  < TOL,
                "norm_pass":  norm_res < TOL,
                "CA_pass":    ca_res  < TOL,
                "mono_pass":  mono_viol < TOL,
                "AL_pass":    al_gap  < TOL,
                "ID_pass":    id_err  < TOL,
            })
            print(
                f"[{tree_name}/{fam_name}] TC={tc_res:.2e} Norm={norm_res:.2e} "
                f"CA={ca_res:.2e} Mono={mono_viol:.2e} AL={al_gap:.2e} ID={id_err:.2e}"
            )

    df = pd.DataFrame(rows)
    return df


def make_plots(df: pd.DataFrame) -> None:
    """Produce summary bar charts of max residuals by family."""
    families = df["family"].unique()
    metrics = [
        ("time_consistency_max_res",  "Time Consistency Residual"),
        ("normalization_max_res",     "Normalization Residual"),
        ("cash_additivity_max_res",   "Cash Additivity Residual"),
        ("adapted_law_inv_max_gap",   "Adapted-Law Invariance Gap"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (col, title) in zip(axes.flat, metrics):
        group = df.groupby("family")[col].max()
        ax.bar(group.index, group.values, color="steelblue", edgecolor="black")
        ax.set_title(title)
        ax.set_ylabel("Max Absolute Residual")
        ax.set_yscale("log")
        ax.axhline(1e-10, color="red", linestyle="--", label="tol=1e-10")
        ax.legend(fontsize=7)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    plt.suptitle("Exp 1 — Dynamic Risk Measure Verification", fontsize=14)
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "exp1_plots.png")
    plt.savefig(out, dpi=120)
    plt.close()
    print(f"Plot saved: {out}")


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = run_exp1()
    csv_path = os.path.join(RESULTS_DIR, "exp1_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved: {csv_path}")
    print("\n=== Summary ===")
    summary_cols = ["tree", "family", "TC_pass", "norm_pass", "CA_pass", "mono_pass", "AL_pass", "ID_pass"]
    print(df[summary_cols].to_string(index=False))
    make_plots(df)
    # All properties should pass
    for prop in ["TC_pass", "norm_pass", "CA_pass", "mono_pass", "AL_pass", "ID_pass"]:
        n_fail = (~df[prop]).sum()
        if n_fail > 0:
            print(f"WARNING: {prop} failed in {n_fail} cases!")
        else:
            print(f"{prop}: ALL PASSED ({len(df)} cases)")
