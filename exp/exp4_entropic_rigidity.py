"""
Exp 4 — Rigidity of terminal-law invariance: entropic classification.

Hypothesis (rigidity): relevant, time-consistent, terminal-law-invariant
dynamic risk measures on N=2 binary trees must be entropic.

Experiment:
  1. Verify that entropic family satisfies terminal-law invariance.
  2. Show non-entropic adapted-law-invariant constructions FAIL terminal-law
     invariance on same-terminal-law pairs (early vs. late revelation).
  3. Check relevance, convexity, positive homogeneity.
  4. Produce classification table: family x {TL-invariant, time-consistent, convex, coherent}.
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
from src.risk_measures import make_rho, entropic_risk, avar, expectation, worst_case, FinitelySupportedLaw
from src.dynamic_risk import backward_risk

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
TOL = 1e-8

# ---------------------------------------------------------------------------
# Tree builder (N=2, independent binary branches)
# ---------------------------------------------------------------------------

def build_n2_tree(p: float) -> ScenarioTree:
    """Independent binary N=2 tree with branch probs (p, 1-p)."""
    tree = ScenarioTree(horizon=2)
    n1, n2 = tree.add_children(0, [p, 1.0 - p])
    tree.add_children(n1, [p, 1.0 - p])
    tree.add_children(n2, [p, 1.0 - p])
    return tree


# ---------------------------------------------------------------------------
# Payoff constructors
# ---------------------------------------------------------------------------

def early_X(p: float) -> np.ndarray:
    """X = 1_{first step up}, F_1-measurable. Leaves: [1,1,0,0]."""
    return np.array([1., 1., 0., 0.])


def late_Y(p: float) -> np.ndarray:
    """Y = 1_{second step up}, not F_1-measurable. Leaves: [1,0,1,0]."""
    return np.array([1., 0., 1., 0.])


def relevance_test_payoff(tree: ScenarioTree, event_leaves: list, eps: float) -> np.ndarray:
    """Build eps * 1_A payoff where A = event_leaves (indices in leaves list)."""
    n = len(tree.leaves())
    X = np.zeros(n)
    for i in event_leaves:
        X[i] = eps
    return X


# ---------------------------------------------------------------------------
# Entropic: semigroup identity
# ---------------------------------------------------------------------------

def entropic_dynamic_risk(tree: ScenarioTree, X_leaf: np.ndarray, gamma: float) -> float:
    """
    Compute R_0^gamma(X) for N=2 tree.
    Uses entropic one-step maps rho_t = entropic(gamma).
    Semigroup: for any measurable X, this reduces to (1/gamma) log E[e^{gamma X}].
    """
    rho = make_rho("entropic", gamma=gamma)
    R = backward_risk(tree, X_leaf, [rho, rho])
    return float(R[0][0])


def entropic_direct(tree: ScenarioTree, X_leaf: np.ndarray, gamma: float) -> float:
    """
    Direct computation: (1/gamma) log E[e^{gamma X}] using unconditional law.
    For gamma=0: expectation. For gamma=inf: max.
    """
    probs = tree.leaf_probabilities()
    law = FinitelySupportedLaw(X_leaf, probs)
    return entropic_risk(law, gamma)


# ---------------------------------------------------------------------------
# Terminal-law invariance test
# ---------------------------------------------------------------------------

def terminal_law_invariance_gap(
    tree: ScenarioTree,
    rho_list: list,
    X_leaf: np.ndarray,
    Y_leaf: np.ndarray,
) -> float:
    """R_0(X) - R_0(Y) for a pair (X,Y) with same terminal law."""
    R_X = backward_risk(tree, X_leaf, rho_list)
    R_Y = backward_risk(tree, Y_leaf, rho_list)
    return float(R_X[0][0] - R_Y[0][0])


# ---------------------------------------------------------------------------
# Convexity and positive homogeneity
# ---------------------------------------------------------------------------

def convexity_residual(
    tree: ScenarioTree,
    rho_list: list,
    X_leaf: np.ndarray,
    Y_leaf: np.ndarray,
    lam: float = 0.5,
) -> float:
    """
    Compute R_0(lam*X + (1-lam)*Y) - [lam*R_0(X) + (1-lam)*R_0(Y)].
    Convexity requires this <= 0.
    """
    Z = lam * X_leaf + (1 - lam) * Y_leaf
    R_Z = backward_risk(tree, Z, rho_list)[0][0]
    R_X = backward_risk(tree, X_leaf, rho_list)[0][0]
    R_Y = backward_risk(tree, Y_leaf, rho_list)[0][0]
    return float(R_Z - (lam * R_X + (1 - lam) * R_Y))


def positive_homogeneity_residual(
    tree: ScenarioTree,
    rho_list: list,
    X_leaf: np.ndarray,
    lam: float = 2.0,
) -> float:
    """R_0(lam*X) - lam*R_0(X). Should be 0 for positive-homogeneous."""
    R_lX = backward_risk(tree, lam * X_leaf, rho_list)[0][0]
    R_X  = backward_risk(tree, X_leaf, rho_list)[0][0]
    return float(R_lX - lam * R_X)


# ---------------------------------------------------------------------------
# Candidate families
# ---------------------------------------------------------------------------

KUSUOKA_M = [
    {"alphas": [0.0, 0.5], "weights": [0.5, 0.5]},
    {"alphas": [0.3, 0.7], "weights": [0.5, 0.5]},
]

GAMMA_GRID = [-5., -1., -0.25, 0., 0.25, 1., 5., np.inf]

def get_candidate_families():
    candidates = []
    for g in GAMMA_GRID:
        rho = make_rho("entropic", gamma=g)
        candidates.append({"name": f"entropic(g={g})", "rho_list": [rho, rho],
                            "family": "entropic", "gamma": g})
    # Non-entropic comparators
    for alpha in [0.3, 0.5, 0.7]:
        rho = make_rho("avar", alpha=alpha)
        candidates.append({"name": f"AVaR_hom(a={alpha})", "rho_list": [rho, rho],
                            "family": "avar_hom", "alpha": alpha})
    # Mixed: expectation then AVaR
    candidates.append({
        "name": "exp_then_AVaR0.5",
        "rho_list": [make_rho("expectation"), make_rho("avar", alpha=0.5)],
        "family": "mixed",
    })
    # Mixed: AVaR then expectation
    candidates.append({
        "name": "AVaR0.5_then_exp",
        "rho_list": [make_rho("avar", alpha=0.5), make_rho("expectation")],
        "family": "mixed",
    })
    # Kusuoka homogeneous
    rho_k = make_rho("kusuoka", M_t=KUSUOKA_M)
    candidates.append({"name": "Kusuoka_hom", "rho_list": [rho_k, rho_k], "family": "kusuoka"})
    return candidates


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_exp4() -> tuple:
    P_GRID = [0.1, 0.25, 0.5, 0.75, 0.9]
    candidates = get_candidate_families()

    rows_tl    = []   # terminal-law invariance
    rows_class = []   # classification

    for cand in candidates:
        name     = cand["name"]
        rho_list = cand["rho_list"]
        family   = cand["family"]

        # Collect TL gaps across (p, rho) combinations
        tl_gaps = []
        for p in P_GRID:
            tree = build_n2_tree(p)
            X = early_X(p)
            Y = late_Y(p)
            gap = terminal_law_invariance_gap(tree, rho_list, X, Y)
            tl_gaps.append(abs(gap))
            rows_tl.append({
                "family_name": name,
                "family":      family,
                "p":           p,
                "R0_X":        float(backward_risk(tree, X, rho_list)[0][0]),
                "R0_Y":        float(backward_risk(tree, Y, rho_list)[0][0]),
                "TL_gap":      gap,
                "TL_invariant": abs(gap) < TOL,
            })

        tl_invariant = max(tl_gaps) < TOL

        # Convexity check
        tree = build_n2_tree(0.5)
        X = np.array([1., 2., -1., 0.5])
        Y = np.array([0., -1., 2., 1.5])
        conv_res = convexity_residual(tree, rho_list, X, Y)
        is_convex = conv_res <= TOL

        # Positive homogeneity
        ph_res = positive_homogeneity_residual(tree, rho_list, X)
        is_ph  = abs(ph_res) < TOL

        # Coherent = convex + positively homogeneous + monotone + cash-additive
        is_coherent = is_convex and is_ph

        # Relevance: R_0(eps*1_A) > 0 for A = {leaf 0} with prob p^2 > 0
        eps = 0.1
        X_rel = relevance_test_payoff(tree, [0], eps)
        R0_rel = float(backward_risk(tree, X_rel, rho_list)[0][0])
        is_relevant = R0_rel > 0

        rows_class.append({
            "family_name":      name,
            "family":           family,
            "TL_invariant":     tl_invariant,
            "time_consistent":  True,   # by construction (backward recursion)
            "convex":           is_convex,
            "positive_hom":     is_ph,
            "coherent":         is_coherent,
            "relevant":         is_relevant,
            "max_TL_gap":       max(tl_gaps),
            "conv_residual":    conv_res,
            "ph_residual":      ph_res,
        })

        print(
            f"[{name:30s}] TL_inv={tl_invariant} convex={is_convex} "
            f"PH={is_ph} relevant={is_relevant} max_TL_gap={max(tl_gaps):.2e}"
        )

    df_tl    = pd.DataFrame(rows_tl)
    df_class = pd.DataFrame(rows_class)
    return df_tl, df_class


def make_plots(df_tl: pd.DataFrame, df_class: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Left: TL gap by family at p=0.5
    sub = df_tl[df_tl["p"] == 0.5]
    colors = ["steelblue" if g else "firebrick" for g in sub["TL_invariant"]]
    axes[0].bar(range(len(sub)), sub["TL_gap"].abs(), color=colors, edgecolor="black")
    axes[0].set_xticks(range(len(sub)))
    axes[0].set_xticklabels(sub["family_name"], rotation=45, ha="right", fontsize=7)
    axes[0].set_yscale("symlog", linthresh=1e-14)
    axes[0].axhline(TOL, color="red", linestyle="--", label="tol")
    axes[0].set_title("Terminal-law invariance gap |R_0(X) - R_0(Y)| at p=0.5")
    axes[0].set_ylabel("|TL gap|")
    axes[0].legend()

    # Right: Classification table heatmap
    bool_cols = ["TL_invariant", "time_consistent", "convex", "positive_hom",
                 "coherent", "relevant"]
    mat = df_class[bool_cols].astype(int)
    ax = axes[1]
    im = ax.imshow(mat.T, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(range(len(df_class)))
    ax.set_xticklabels(df_class["family_name"], rotation=45, ha="right", fontsize=6)
    ax.set_yticks(range(len(bool_cols)))
    ax.set_yticklabels(bool_cols)
    ax.set_title("Classification Table")
    plt.colorbar(im, ax=ax, fraction=0.05)

    plt.suptitle("Exp 4 — Entropic Rigidity", fontsize=13)
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "exp4_plots.png")
    plt.savefig(out, dpi=120)
    plt.close()
    print(f"Plot saved: {out}")


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Verify entropic semigroup: entropic_dynamic_risk should equal entropic_direct
    tree_test = build_n2_tree(0.5)
    X_test = np.array([1., 0., -1., 2.])
    for g in [0.5, 1.0, 2.0]:
        dyn = entropic_dynamic_risk(tree_test, X_test, g)
        direct = entropic_direct(tree_test, X_test, g)
        print(f"Semigroup check gamma={g}: dynamic={dyn:.6f}, direct={direct:.6f}, diff={abs(dyn-direct):.2e}")

    df_tl, df_class = run_exp4()

    df_tl.to_csv(os.path.join(RESULTS_DIR, "exp4_results.csv"), index=False)
    df_class.to_csv(os.path.join(RESULTS_DIR, "exp4_classification.csv"), index=False)
    print(f"\nClassification table:")
    print(df_class[["family_name", "TL_invariant", "time_consistent", "convex",
                     "positive_hom", "coherent", "relevant"]].to_string(index=False))

    # Verify: all entropic families are TL-invariant
    entropic_df = df_class[df_class["family"] == "entropic"]
    non_entropic_df = df_class[df_class["family"] != "entropic"]
    print(f"\nEntropic TL-invariant: {entropic_df['TL_invariant'].all()}")
    print(f"Non-entropic TL-invariant: {non_entropic_df['TL_invariant'].all()} (should have some False)")
    make_plots(df_tl, df_class)
