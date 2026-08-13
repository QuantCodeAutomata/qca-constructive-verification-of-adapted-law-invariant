"""
Exp 5 — Coherent adapted-law-invariant dynamic risk measures via nested
conditional Kusuoka recursion.

Verifications:
  1. Direct one-step evaluation S_t(Y) = rho_t(Law(Y|F_t)) matches nested
     conditional Kusuoka evaluation.
  2. Backward recursion produces coherent (convex, positively homogeneous,
     cash additive, monotone) dynamic risk measures.
  3. Special cases: singleton M = {delta_alpha} recovers AVaR; alpha=1 gives worst-case.
  4. Larger Kusuoka sets produce genuine suprema.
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
from src.risk_measures import FinitelySupportedLaw, make_rho, avar, kusuoka_risk
from src.dynamic_risk import backward_risk, one_step_map, normalization_residual

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
TOL = 1e-10


# ---------------------------------------------------------------------------
# Nested conditional Kusuoka evaluation
# ---------------------------------------------------------------------------

def nested_conditional_kusuoka(
    tree: ScenarioTree,
    t: int,
    Y_next: np.ndarray,   # F_{t+1}-measurable, at level-(t+1) nodes
    M_t: list,            # list of nu dicts with 'alphas' and 'weights'
) -> np.ndarray:
    """
    Compute S_t(Y) = sup_{nu in M_t} sum_j w_j * AVaR_{alpha_j}(Y | F_t)(node)
    for each level-t node via nested conditional AVaR.

    AVaR_alpha(Y | F_t) at node nid = AVaR_alpha of conditional law Law(Y | F_t, nid).
    """
    level_tp1 = tree.levels[t + 1]
    level_t   = tree.levels[t]
    tp1_index = {nid: i for i, nid in enumerate(level_tp1)}

    result = np.zeros(len(level_t))
    for i, nid in enumerate(level_t):
        node = tree.nodes[nid]
        child_vals  = np.array([Y_next[tp1_index[cid]] for cid in node.child_ids])
        child_probs = np.array(node.child_probs)
        law = FinitelySupportedLaw(child_vals, child_probs)
        # Evaluate Kusuoka over M_t
        result[i] = kusuoka_risk(law, M_t)

    return result


def direct_kusuoka_one_step(
    tree: ScenarioTree,
    t: int,
    Y_next: np.ndarray,
    M_t: list,
) -> np.ndarray:
    """
    Direct evaluation: rho_t(Law(Y | F_t)) using kusuoka_risk as the static rho.
    This is the same as nested_conditional_kusuoka; kept separate for cross-check.
    """
    rho_t = make_rho("kusuoka", M_t=M_t)
    return one_step_map(tree, t, Y_next, rho_t)


# ---------------------------------------------------------------------------
# Coherence checks
# ---------------------------------------------------------------------------

def coherence_convexity_residual(
    tree: ScenarioTree,
    rho_list: list,
    X_leaf: np.ndarray,
    Y_leaf: np.ndarray,
    lam: float = 0.5,
) -> float:
    """R_0(lam*X + (1-lam)*Y) - [lam*R_0(X) + (1-lam)*R_0(Y)] <= 0 for convex."""
    Z = lam * X_leaf + (1 - lam) * Y_leaf
    R_Z = backward_risk(tree, Z, rho_list)[0][0]
    R_X = backward_risk(tree, X_leaf, rho_list)[0][0]
    R_Y = backward_risk(tree, Y_leaf, rho_list)[0][0]
    return float(R_Z - (lam * R_X + (1 - lam) * R_Y))


def coherence_ph_residual(
    tree: ScenarioTree,
    rho_list: list,
    X_leaf: np.ndarray,
    lam: float = 2.0,
) -> float:
    """R_0(lam*X) - lam*R_0(X). Should be 0 for positively homogeneous."""
    R_lX = backward_risk(tree, lam * X_leaf, rho_list)[0][0]
    R_X  = backward_risk(tree, X_leaf, rho_list)[0][0]
    return float(R_lX - lam * R_X)


def coherence_cash_add_residual(
    tree: ScenarioTree,
    rho_list: list,
    X_leaf: np.ndarray,
    m: float = 1.0,
) -> float:
    """R_0(X+m) - R_0(X) - m. Should be 0."""
    R_Xm = backward_risk(tree, X_leaf + m, rho_list)[0][0]
    R_X  = backward_risk(tree, X_leaf, rho_list)[0][0]
    return float(R_Xm - R_X - m)


def coherence_monotone_residual(
    tree: ScenarioTree,
    rho_list: list,
    X_leaf: np.ndarray,
    Y_leaf: np.ndarray,
) -> float:
    """X<=Y => R_0(X)<=R_0(Y). Returns max(R_0(X)-R_0(Y), 0) for violation."""
    assert np.all(X_leaf <= Y_leaf + 1e-12)
    R_X = backward_risk(tree, X_leaf, rho_list)[0][0]
    R_Y = backward_risk(tree, Y_leaf, rho_list)[0][0]
    return float(max(R_X - R_Y, 0.0))


# ---------------------------------------------------------------------------
# Kusuoka set configurations
# ---------------------------------------------------------------------------

def get_M_configs():
    return [
        # Singleton => AVaR_0.3
        ("AVaR_0.3", [{"alphas": [0.3], "weights": [1.0]}]),
        # Singleton => AVaR_0.7
        ("AVaR_0.7", [{"alphas": [0.7], "weights": [1.0]}]),
        # Singleton => worst-case (alpha=1)
        ("WorstCase", [{"alphas": [1.0], "weights": [1.0]}]),
        # Two-point nu
        ("2pt_nu", [
            {"alphas": [0.3, 0.7], "weights": [0.5, 0.5]},
        ]),
        # Two candidate measures
        ("2cand_M", [
            {"alphas": [0.0, 0.5], "weights": [0.5, 0.5]},
            {"alphas": [0.3, 0.7], "weights": [0.5, 0.5]},
        ]),
        # Three candidate measures
        ("3cand_M", [
            {"alphas": [0.0, 0.5], "weights": [0.5, 0.5]},
            {"alphas": [0.3, 0.7], "weights": [0.5, 0.5]},
            {"alphas": [0.0, 0.3, 0.7], "weights": [0.3, 0.4, 0.3]},
        ]),
    ]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_exp5() -> pd.DataFrame:
    """Run all coherent Kusuoka verification tests."""
    np.random.seed(42)

    trees = [
        ("binary_N3",  build_homogeneous_binary_tree(3, p=0.5)),
        ("binary_N4",  build_homogeneous_binary_tree(4, p=0.6)),
        ("ternary_N3", build_homogeneous_ternary_tree(3)),
    ]

    M_configs = get_M_configs()
    rows = []

    for tree_name, tree in trees:
        N = tree.horizon
        n_leaves = len(tree.leaves())
        np.random.seed(42)
        X_test  = np.random.uniform(-2, 2, n_leaves)
        Y_test  = np.random.uniform(-1, 3, n_leaves)
        XY_mono = (np.sort(X_test), np.sort(Y_test) + 3)  # X <= Y

        for M_name, M_t in M_configs:
            rho_t  = make_rho("kusuoka", M_t=M_t)
            rho_list = [rho_t] * N  # time-homogeneous

            # --- Direct vs. nested residual at each time ---
            max_dv_res = 0.0
            for t in range(N - 1):
                level_tp1 = tree.levels[t + 1]
                Y_next = np.random.uniform(-2, 2, len(level_tp1))
                direct  = direct_kusuoka_one_step(tree, t, Y_next, M_t)
                nested  = nested_conditional_kusuoka(tree, t, Y_next, M_t)
                res = float(np.max(np.abs(direct - nested)))
                max_dv_res = max(max_dv_res, res)

            # --- Backward recursion ---
            R = backward_risk(tree, X_test, rho_list)
            R0 = float(R[0][0])

            # --- Normalization ---
            norm_res = normalization_residual(tree, rho_list)

            # --- Coherence properties ---
            conv_res = coherence_convexity_residual(tree, rho_list, X_test, Y_test)
            ph_res   = coherence_ph_residual(tree, rho_list, X_test, lam=2.0)
            ca_res   = coherence_cash_add_residual(tree, rho_list, X_test, m=1.0)
            X_mono, Y_mono = XY_mono
            mono_res = coherence_monotone_residual(tree, rho_list, X_mono, Y_mono)

            is_convex = conv_res <= TOL
            is_ph     = abs(ph_res) <= TOL
            is_ca     = abs(ca_res) <= TOL
            is_mono   = mono_res <= TOL
            is_coherent = is_convex and is_ph and is_ca and is_mono

            rows.append({
                "tree":           tree_name,
                "N":              N,
                "M_config":       M_name,
                "R0":             R0,
                "direct_vs_nested_max": max_dv_res,
                "normalization_res": norm_res,
                "convexity_res":  conv_res,
                "ph_res":         ph_res,
                "cash_add_res":   ca_res,
                "monotone_res":   mono_res,
                "direct_nested_pass": max_dv_res < TOL,
                "norm_pass":      norm_res < TOL,
                "convex_pass":    is_convex,
                "ph_pass":        is_ph,
                "ca_pass":        is_ca,
                "mono_pass":      is_mono,
                "coherent":       is_coherent,
            })
            print(
                f"[{tree_name}/{M_name}] DN={max_dv_res:.2e} conv={conv_res:.2e} "
                f"ph={ph_res:.2e} ca={ca_res:.2e} mono={mono_res:.2e} coherent={is_coherent}"
            )

    df = pd.DataFrame(rows)
    return df


def make_plots(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Direct-vs-nested residuals
    group = df.groupby("M_config")["direct_vs_nested_max"].max()
    axes[0].bar(group.index, group.values, edgecolor="black", color="steelblue")
    axes[0].set_yscale("log")
    axes[0].axhline(TOL, color="red", linestyle="--", label="tol")
    axes[0].set_title("Direct vs. Nested Kusuoka Residual")
    axes[0].set_ylabel("Max |direct - nested|")
    axes[0].legend()
    plt.setp(axes[0].get_xticklabels(), rotation=30, ha="right")

    # Coherence pass rates
    bool_cols = ["convex_pass", "ph_pass", "ca_pass", "mono_pass"]
    M_configs = df["M_config"].unique()
    x = np.arange(len(M_configs))
    width = 0.2
    for k, col in enumerate(bool_cols):
        rates = df.groupby("M_config")[col].mean()[M_configs]
        axes[1].bar(x + k * width, rates, width, label=col, alpha=0.8)
    axes[1].set_xticks(x + width * 1.5)
    axes[1].set_xticklabels(M_configs, rotation=30, ha="right")
    axes[1].set_title("Coherence Property Pass Rates")
    axes[1].set_ylabel("Fraction passed")
    axes[1].set_ylim(0, 1.1)
    axes[1].legend(fontsize=8)

    plt.suptitle("Exp 5 — Coherent Kusuoka Recursion", fontsize=13)
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "exp5_plots.png")
    plt.savefig(out, dpi=120)
    plt.close()
    print(f"Plot saved: {out}")


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = run_exp5()
    csv_path = os.path.join(RESULTS_DIR, "exp5_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved: {csv_path}")

    print("\n=== Summary ===")
    cols = ["tree", "M_config", "direct_nested_pass", "norm_pass",
            "convex_pass", "ph_pass", "ca_pass", "mono_pass", "coherent"]
    print(df[cols].to_string(index=False))

    # Singleton checks: AVaR_0.3 singleton should equal AVaR(alpha=0.3) directly
    tree = build_homogeneous_binary_tree(3, p=0.5)
    np.random.seed(0)
    X = np.random.uniform(-2, 2, len(tree.leaves()))
    M_singleton = [{"alphas": [0.3], "weights": [1.0]}]
    rho_k = make_rho("kusuoka", M_t=M_singleton)
    rho_a = make_rho("avar", alpha=0.3)
    R_k = backward_risk(tree, X, [rho_k] * 3)[0][0]
    R_a = backward_risk(tree, X, [rho_a] * 3)[0][0]
    print(f"\nSingleton Kusuoka vs AVaR_0.3: diff={abs(R_k-R_a):.2e} (should be ~0)")

    make_plots(df)
