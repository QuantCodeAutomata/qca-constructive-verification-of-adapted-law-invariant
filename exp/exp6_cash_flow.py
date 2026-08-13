"""
Exp 6 — Cash-flow extension under one-step dated cash additivity.

Verifications:
  1. Continuation value recursion: V_t = rho_t(Law(C_{t+1}+V_{t+1}|F_t)).
  2. Dated cash additivity: H_t(Y+m) = H_t(Y)+m for F_t-measurable m.
  3. Conditional-law representation agrees with V_t recursion.
  4. Monotonicity: larger stream => larger V.
  5. Tests with multiple one-step families across multiple stream types.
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

from src.scenario_tree import ScenarioTree, build_homogeneous_binary_tree
from src.risk_measures import make_rho
from src.dynamic_risk import one_step_map
from src.cash_flow import (
    continuation_value,
    one_step_cash_evaluator,
    dated_cash_additivity_residual,
    aggregate_loss_comparator,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
TOL = 1e-10


# ---------------------------------------------------------------------------
# Cash-flow stream factories
# ---------------------------------------------------------------------------

def front_loaded_stream(tree: ScenarioTree) -> list:
    """Large C_1, small others. All deterministic."""
    N = tree.horizon
    C = []
    for t in range(N):
        level_size = len(tree.levels[t + 1])
        if t == 0:
            C.append(np.full(level_size, 3.0))
        else:
            C.append(np.full(level_size, 0.5))
    return C


def back_loaded_stream(tree: ScenarioTree) -> list:
    """Small C_1, large C_N."""
    N = tree.horizon
    C = []
    for t in range(N):
        level_size = len(tree.levels[t + 1])
        if t == N - 1:
            C.append(np.full(level_size, 3.0))
        else:
            C.append(np.full(level_size, 0.3))
    return C


def alternating_stream(tree: ScenarioTree) -> list:
    """Alternating sign cash flows."""
    N = tree.horizon
    C = []
    for t in range(N):
        level_size = len(tree.levels[t + 1])
        sign = 1.0 if t % 2 == 0 else -1.0
        C.append(np.full(level_size, sign * 1.0))
    return C


def hetero_stream(tree: ScenarioTree) -> list:
    """Conditionally heteroskedastic: variance varies by node."""
    N = tree.horizon
    C = []
    np.random.seed(42)
    for t in range(N):
        level_size = len(tree.levels[t + 1])
        # Values depend on node position
        vals = np.array([float(i % 3) * 0.5 - 0.5 for i in range(level_size)])
        C.append(vals)
    return C


STREAM_FACTORIES = [
    ("front_loaded",  front_loaded_stream),
    ("back_loaded",   back_loaded_stream),
    ("alternating",   alternating_stream),
    ("hetero",        hetero_stream),
]

KUSUOKA_M = [
    {"alphas": [0.0, 0.5], "weights": [0.5, 0.5]},
    {"alphas": [0.3, 0.7], "weights": [0.5, 0.5]},
]

RISK_FAMILIES = [
    ("expectation", {}),
    ("entropic",    {"gamma": 1.0}),
    ("avar",        {"alpha": 0.5}),
    ("kusuoka",     {"M_t": KUSUOKA_M}),
]


# ---------------------------------------------------------------------------
# Verification functions
# ---------------------------------------------------------------------------

def verify_conditional_law_representation(
    tree: ScenarioTree,
    C_list: list,
    rho_list: list,
) -> float:
    """
    Verify V_t = rho_t(Law(C_{t+1}+V_{t+1}|F_t)) at each level t.
    Uses backward recursion to compute V, then computes rho_t(conditional law)
    directly and checks equality.
    """
    N = tree.horizon
    V = continuation_value(tree, C_list, rho_list)
    max_res = 0.0

    for t in range(N - 1, -1, -1):
        Y_next = C_list[t] + V[t + 1]
        direct = one_step_map(tree, t, Y_next, rho_list[t])
        res = float(np.max(np.abs(V[t] - direct)))
        max_res = max(max_res, res)

    return max_res


def verify_dated_cash_additivity(
    tree: ScenarioTree,
    C_list: list,
    rho_list: list,
) -> float:
    """
    Verify H_t(Y+m) = H_t(Y)+m for several F_t-measurable shifts m.
    """
    N = tree.horizon
    V = continuation_value(tree, C_list, rho_list)
    max_res = 0.0

    for t in range(N - 1):
        Y_next = C_list[t] + V[t + 1]
        level_t_size = len(tree.levels[t])
        for m_val in [0.5, -1.0, 2.0]:
            m_level = np.full(level_t_size, m_val)
            res = dated_cash_additivity_residual(tree, t, Y_next, m_level, rho_list[t])
            max_res = max(max_res, res)

    return max_res


def verify_monotonicity(
    tree: ScenarioTree,
    C_list: list,
    rho_list: list,
) -> float:
    """
    Verify: C_list2 >= C_list (element-wise) => V_0(C2) >= V_0(C1).
    """
    C_list2 = [c + 0.5 for c in C_list]  # strictly larger
    V1 = continuation_value(tree, C_list, rho_list)
    V2 = continuation_value(tree, C_list2, rho_list)
    # V_0 should be larger for C_list2
    return float(V1[0][0] - V2[0][0])   # should be <= 0


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_exp6() -> pd.DataFrame:
    tree_N3 = build_homogeneous_binary_tree(3, p=0.5)
    tree_N4 = build_homogeneous_binary_tree(4, p=0.6)

    trees = [("binary_N3", tree_N3), ("binary_N4", tree_N4)]
    rows = []

    for tree_name, tree in trees:
        N = tree.horizon

        for stream_name, stream_fn in STREAM_FACTORIES:
            C_list = stream_fn(tree)

            for fam_name, fam_params in RISK_FAMILIES:
                rho_t = make_rho(fam_name, **fam_params)
                rho_list = [rho_t] * N

                # Core verifications
                cl_res   = verify_conditional_law_representation(tree, C_list, rho_list)
                ca_res   = verify_dated_cash_additivity(tree, C_list, rho_list)
                mono_viol = verify_monotonicity(tree, C_list, rho_list)

                V = continuation_value(tree, C_list, rho_list)
                V0 = float(V[0][0])

                # Aggregate loss comparator
                agg = aggregate_loss_comparator(tree, C_list, rho_list)
                agg_delta = agg["delta_R0"]

                rows.append({
                    "tree":           tree_name,
                    "N":              N,
                    "stream":         stream_name,
                    "family":         fam_name,
                    "V0":             V0,
                    "cl_rep_res":     cl_res,
                    "dated_ca_res":   ca_res,
                    "mono_viol":      mono_viol,
                    "agg_delta_R0":   agg_delta,
                    "cl_pass":        cl_res    < TOL,
                    "ca_pass":        ca_res    < TOL,
                    "mono_pass":      mono_viol <= TOL,
                })
                print(
                    f"[{tree_name}/{stream_name}/{fam_name}] "
                    f"cl={cl_res:.2e} ca={ca_res:.2e} mono_viol={mono_viol:.2e} "
                    f"agg_delta={agg_delta:.4f} V0={V0:.4f}"
                )

    return pd.DataFrame(rows)


def make_plots(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Residuals per family
    for metric, ax, title in [
        ("cl_rep_res",   axes[0], "Cond-Law Representation Residual"),
        ("dated_ca_res", axes[1], "Dated Cash Additivity Residual"),
    ]:
        group = df.groupby("family")[metric].max()
        ax.bar(group.index, group.values, edgecolor="black", color="steelblue")
        ax.set_yscale("log")
        ax.axhline(TOL, color="red", linestyle="--", label="tol")
        ax.set_title(title)
        ax.set_ylabel("Max Residual")
        ax.legend()
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    # V0 by stream and family
    for fam in df["family"].unique():
        sub = df[df["family"] == fam].groupby("stream")["V0"].mean()
        axes[2].plot(sub.index, sub.values, marker="o", label=fam)
    axes[2].set_title("Continuation Value V_0 by Stream and Family")
    axes[2].set_ylabel("V_0")
    axes[2].legend(fontsize=8)
    plt.setp(axes[2].get_xticklabels(), rotation=30, ha="right")

    plt.suptitle("Exp 6 — Cash-Flow Extension", fontsize=13)
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "exp6_plots.png")
    plt.savefig(out, dpi=120)
    plt.close()
    print(f"Plot saved: {out}")


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = run_exp6()
    csv_path = os.path.join(RESULTS_DIR, "exp6_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved: {csv_path}")
    print("\n=== Summary ===")
    cols = ["tree", "stream", "family", "V0", "cl_pass", "ca_pass", "mono_pass"]
    print(df[cols].to_string(index=False))
    for col in ["cl_pass", "ca_pass", "mono_pass"]:
        n_fail = (~df[col]).sum()
        status = "ALL PASSED" if n_fail == 0 else f"{n_fail} FAILED"
        print(f"{col}: {status}")
    make_plots(df)
