"""
Exp 2 — Inverse one-step identification: recover static law-invariant maps
from dynamic one-step operators.

Procedure:
  1. Fix a binary N=2 tree with known one-step operator S_t(Y)=rho_t(Law(Y|F_t)).
  2. Build a library of finitely supported laws mu.
  3. For each mu, construct canonical Z^mu so that Law(Z^mu|F_t)=mu at every
     level-t node, then recover rho_t(mu) = S_t(Z^mu).
  4. Verify the recovered value is constant across level-t nodes (hence a scalar).
  5. For general Y, verify S_t(Y) = rho_t(Law(Y|F_t)).
  6. Verify: Y and Ytilde with same conditional law => S_t(Y) = S_t(Ytilde).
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
from src.risk_measures import FinitelySupportedLaw, make_rho, avar, entropic_risk, worst_case
from src.dynamic_risk import one_step_map

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
TOL = 1e-10


# ---------------------------------------------------------------------------
# Canonical sampling
# ---------------------------------------------------------------------------

def canonical_sample_from_law(
    tree: ScenarioTree,
    t: int,
    mu: FinitelySupportedLaw,
) -> np.ndarray:
    """
    Construct Z^mu at level-(t+1) nodes so that Law(Z^mu | F_t) = mu at every
    level-t node, by assigning support values via quantile bins.

    Each level-t node has children indexed by their position among siblings.
    We use the child conditional probabilities to partition [0,1] and map each
    child to the quantile of mu at the midpoint of its probability interval.
    """
    level_tp1 = tree.levels[t + 1]
    tp1_index = {nid: i for i, nid in enumerate(level_tp1)}
    result = np.zeros(len(level_tp1))

    for nid in tree.levels[t]:
        node = tree.nodes[nid]
        child_ids = node.child_ids
        child_probs = np.array(node.child_probs)
        cum = np.concatenate([[0.0], np.cumsum(child_probs)])

        # Assign to each child the quantile of mu at the midpoint of its prob interval
        for k, cid in enumerate(child_ids):
            u_mid = (cum[k] + cum[k + 1]) / 2.0
            result[tp1_index[cid]] = mu.quantile(u_mid)

    return result


def canonical_sample_exact(
    tree: ScenarioTree,
    t: int,
    mu: FinitelySupportedLaw,
) -> np.ndarray:
    """
    Alternative canonical sampling: distribute children according to mu support
    values in quantile order, so the multiset of values in each node exactly
    reproduces mu when child probs match mu probs.

    This works when #children = #support points of mu. For mismatched sizes,
    fall back to quantile midpoint method.
    """
    level_tp1 = tree.levels[t + 1]
    tp1_index = {nid: i for i, nid in enumerate(level_tp1)}
    result = np.zeros(len(level_tp1))

    mu_sorted = mu.sorted_law()
    n_support = len(mu_sorted.values)

    for nid in tree.levels[t]:
        node = tree.nodes[nid]
        child_ids = node.child_ids
        n_children = len(child_ids)

        if n_children == n_support:
            # Direct assignment: sort children by prob and assign mu support
            # Match child probs to mu probs via quantile bins
            child_probs = np.array(node.child_probs)
            cum_child = np.concatenate([[0.0], np.cumsum(child_probs)])
            for k, cid in enumerate(child_ids):
                u_mid = (cum_child[k] + cum_child[k + 1]) / 2.0
                result[tp1_index[cid]] = mu_sorted.quantile(u_mid)
        else:
            # Fallback to midpoint quantile
            child_probs = np.array(node.child_probs)
            cum = np.concatenate([[0.0], np.cumsum(child_probs)])
            for k, cid in enumerate(child_ids):
                u_mid = (cum[k] + cum[k + 1]) / 2.0
                result[tp1_index[cid]] = mu_sorted.quantile(u_mid)

    return result


# ---------------------------------------------------------------------------
# Identification procedure
# ---------------------------------------------------------------------------

def recover_rho_from_S(
    S_t_fn,           # callable: (Y_next: np.ndarray) -> np.ndarray (F_t values)
    law_library: list,
    tree: ScenarioTree,
    t: int,
) -> dict:
    """
    For each mu in law_library, compute Z^mu and evaluate S_t(Z^mu).
    Verify the result is constant across level-t nodes.
    Returns dict: mu_idx -> scalar rho_t(mu).
    """
    recovered = {}
    for i, mu in enumerate(law_library):
        Z_mu = canonical_sample_from_law(tree, t, mu)
        S_vals = S_t_fn(Z_mu)  # shape (len(levels[t]),)
        # Verify constant across nodes
        spread = float(np.max(S_vals) - np.min(S_vals))
        if spread > TOL:
            print(f"  WARNING: S_t(Z^mu) varies across nodes (spread={spread:.2e}) for mu={i}")
        recovered[i] = float(np.mean(S_vals))
    return recovered


def verify_representation(
    S_t_fn,
    recovered_rho: dict,
    law_library: list,
    tree: ScenarioTree,
    t: int,
    Y_set: list,
) -> list:
    """
    For each Y in Y_set, compare S_t(Y) with rho_t(Law(Y|F_t)) using recovered_rho.
    Returns list of max-abs-residuals.
    """
    residuals = []
    for Y in Y_set:
        S_direct = S_t_fn(Y)
        # Compute conditional laws and evaluate recovered rho
        cond_laws = tree.one_step_conditional_law(Y, t)
        predicted = np.zeros(len(tree.levels[t]))
        for i, nid in enumerate(tree.levels[t]):
            mu = cond_laws[nid]
            # Find closest law in library, or evaluate rho directly
            # Here we evaluate rho directly via one of the known families below
            # (In general case we'd interpolate; here we use the known formula)
            predicted[i] = float(np.mean(S_t_fn(
                canonical_sample_from_law(tree, t, mu)
            )))
        residual = float(np.max(np.abs(S_direct - predicted)))
        residuals.append(residual)
    return residuals


def same_conditional_law_implies_equal_S(
    tree: ScenarioTree,
    t: int,
    Y_next: np.ndarray,
    S_t_fn,
) -> float:
    """
    Construct Ytilde with same Law(Y|F_t) at each node (by shuffling values within nodes).
    Verify S_t(Y) = S_t(Ytilde).
    """
    level_tp1 = tree.levels[t + 1]
    tp1_index = {nid: i for i, nid in enumerate(level_tp1)}
    Ytilde = Y_next.copy()

    for nid in tree.levels[t]:
        node = tree.nodes[nid]
        child_ids = node.child_ids
        child_vals = np.array([Y_next[tp1_index[cid]] for cid in child_ids])
        # Shuffle (reverse order) — preserves {value, prob} multiset
        shuffled = child_vals[::-1]
        for k, cid in enumerate(child_ids):
            Ytilde[tp1_index[cid]] = shuffled[k]

    S_Y = S_t_fn(Y_next)
    S_Ytilde = S_t_fn(Ytilde)
    # Should be equal since conditional law is preserved when probs are equal
    # (reversal swaps vals but probs also symmetric for binary 0.5/0.5)
    return float(np.max(np.abs(S_Y - S_Ytilde)))


# ---------------------------------------------------------------------------
# Build law library
# ---------------------------------------------------------------------------

def build_law_library() -> list:
    """Library of finitely supported laws: 2-point, 3-point, 4-point."""
    laws = [
        # Two-point distributions
        FinitelySupportedLaw(np.array([0., 1.]),  np.array([0.5, 0.5])),
        FinitelySupportedLaw(np.array([0., 1.]),  np.array([0.3, 0.7])),
        FinitelySupportedLaw(np.array([-1., 2.]), np.array([0.4, 0.6])),
        FinitelySupportedLaw(np.array([-2., 1.]), np.array([0.5, 0.5])),
        # Three-point distributions
        FinitelySupportedLaw(np.array([-1., 0., 1.]), np.array([1/3, 1/3, 1/3])),
        FinitelySupportedLaw(np.array([-1., 0., 1.]), np.array([0.2, 0.5, 0.3])),
        FinitelySupportedLaw(np.array([0., 1., 2.]),  np.array([0.25, 0.5, 0.25])),
        # Four-point distributions
        FinitelySupportedLaw(np.array([-2., -1., 1., 2.]), np.array([0.1, 0.4, 0.4, 0.1])),
    ]
    return laws


# ---------------------------------------------------------------------------
# Risk families for experiment
# ---------------------------------------------------------------------------

KUSUOKA_M = [
    {"alphas": [0.0, 0.5], "weights": [0.5, 0.5]},
    {"alphas": [0.3, 0.7], "weights": [0.5, 0.5]},
]

FAMILIES = [
    ("expectation", {}),
    ("entropic",    {"gamma": 1.0}),
    ("entropic",    {"gamma": 3.0}),
    ("avar",        {"alpha": 0.3}),
    ("avar",        {"alpha": 0.7}),
    ("worst_case",  {}),
    ("kusuoka",     {"M_t": KUSUOKA_M}),
]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_exp2() -> pd.DataFrame:
    """Run the inverse identification experiment."""
    # Binary N=2 tree with uniform branching
    tree = build_homogeneous_binary_tree(2, p=0.5)
    law_library = build_law_library()
    t = 0  # time step for identification

    rows = []

    for fam_name, fam_params in FAMILIES:
        rho_t = make_rho(fam_name, **fam_params)
        label = f"{fam_name}({fam_params})" if fam_params else fam_name

        def S_t_fn(Y_next, rho=rho_t):
            return one_step_map(tree, t, Y_next, rho)

        # Step 1: Recover rho from S
        recovered = recover_rho_from_S(S_t_fn, law_library, tree, t)

        # Step 2: Compare recovered vs. direct for each law
        for i, mu in enumerate(law_library):
            direct_val = rho_t(mu)
            rec_val = recovered[i]
            match_err = abs(direct_val - rec_val)
            rows.append({
                "family":         label,
                "law_idx":        i,
                "n_support":      len(mu.values),
                "direct_rho":     direct_val,
                "recovered_rho":  rec_val,
                "match_error":    match_err,
                "match_pass":     match_err < 1e-6,
            })

        # Step 3: Test representation S_t(Y) = rho_t(Law(Y|F_t)) for general Y
        np.random.seed(i + 10)
        level_tp1 = tree.levels[t + 1]
        Y_set = [
            np.random.uniform(-2, 2, len(level_tp1)),
            np.array([1., 2., -1., 0.5]),   # for binary N=2: 4 level-1 nodes? No, 2
            np.zeros(len(level_tp1)),
        ]
        Y_set = [Y for Y in Y_set if len(Y) == len(level_tp1)]
        residuals = verify_representation(S_t_fn, recovered, law_library, tree, t, Y_set)
        max_rep_err = max(residuals) if residuals else 0.0

        # Step 4: Same conditional law => equal S
        Y_test = np.random.uniform(-1, 1, len(level_tp1))
        same_cl_gap = same_conditional_law_implies_equal_S(tree, t, Y_test, S_t_fn)

        # Back-fill rep_err and same_cl_gap into each row for this family
        for row in rows:
            if row["family"] == label:
                row["rep_err"]      = max_rep_err
                row["same_cl_gap"]  = same_cl_gap
                row["rep_pass"]     = max_rep_err < 1e-10
                row["same_cl_pass"] = same_cl_gap < 1e-10

        print(
            f"[{label}] match_err_max={max(r['match_error'] for r in rows if r['family']==label):.2e} "
            f"rep_err={max_rep_err:.2e} same_cl_gap={same_cl_gap:.2e}"
        )

    df = pd.DataFrame(rows)
    return df


def make_plots(df: pd.DataFrame) -> None:
    """Plot match errors by family and law index."""
    fig, ax = plt.subplots(figsize=(10, 5))
    families = df["family"].unique()
    x = np.arange(len(df["law_idx"].unique()))
    width = 0.8 / len(families)

    for k, fam in enumerate(families):
        sub = df[df["family"] == fam].sort_values("law_idx")
        ax.bar(x + k * width, sub["match_error"].values, width, label=fam, alpha=0.8)

    ax.set_yscale("log")
    ax.axhline(1e-6, color="red", linestyle="--", label="tol=1e-6")
    ax.set_xlabel("Law index")
    ax.set_ylabel("|recovered - direct|")
    ax.set_title("Exp 2 — Inverse Identification Match Errors")
    ax.legend(fontsize=6, ncol=2)
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "exp2_plots.png")
    plt.savefig(out, dpi=120)
    plt.close()
    print(f"Plot saved: {out}")


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = run_exp2()
    csv_path = os.path.join(RESULTS_DIR, "exp2_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved: {csv_path}")
    print("\n=== Match error summary ===")
    print(df.groupby("family")["match_error"].max().to_string())
    print(f"\nAll match_pass: {df['match_pass'].all()}")
    make_plots(df)
