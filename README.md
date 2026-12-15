# Constructive Verification of Adapted-Law-Invariant Dynamic Risk Measures

Synthetic finite-state computational experiments that construct and verify the
main characterisation results from the paper on **adapted-law-invariant dynamic
risk measures** via backward conditional-law recursion.

All experiments are fully self-contained, use **no empirical market data**, and
operate on exact rational-compatible floating-point arithmetic over rooted
scenario trees.

---

## Repository Structure

```
.
├── src/                        # Core library
│   ├── scenario_tree.py        # ScenarioTree, build helpers
│   ├── risk_measures.py        # Static law-invariant rho: expectation, entropic,
│   │                           #   AVaR, worst-case, Kusuoka
│   ├── dynamic_risk.py         # Backward recursion R_t, one-step maps S_t
│   ├── adapted_law.py          # adapted_law(), law equality checks
│   └── cash_flow.py            # Continuation-value / cash-flow evaluators
│
├── exp/                        # Experiment scripts (call src/ functions)
│   ├── exp1_backward_recursion.py   # Exp 1 – backward recursion verification
│   ├── exp2_inverse_identification.py  # Exp 2 – inverse one-step identification
│   ├── exp3_adapted_vs_terminal_law.py # Exp 3 – adapted vs terminal law separation
│   ├── exp4_entropic_rigidity.py    # Exp 4 – entropic rigidity classification
│   ├── exp5_coherent_kusuoka.py     # Exp 5 – coherent Kusuoka recursion
│   ├── exp6_cash_flow.py            # Exp 6 – cash-flow extension
│   └── run_all.py                   # Orchestrator: runs all 6 experiments and
│                                    #   writes results/RESULTS.md
│
├── tests/                      # pytest unit & integration tests (91 tests)
│   ├── test_scenario_tree.py
│   ├── test_risk_measures.py
│   ├── test_dynamic_risk.py
│   ├── test_adapted_law.py
│   └── test_cash_flow.py
│
├── data/                       # Reserved; no empirical data required
│
├── results/                    # Generated outputs (CSV tables, PNG plots)
│   ├── RESULTS.md              # Human-readable summary of all experiment findings
│   ├── exp1_results.csv / exp1_plots.png
│   ├── exp2_results.csv / exp2_plots.png
│   ├── exp3_separation.csv / exp3_invariance.csv / exp3_n3.csv / exp3_plots.png
│   ├── exp4_results.csv / exp4_classification.csv / exp4_plots.png
│   ├── exp5_results.csv / exp5_plots.png
│   └── exp6_results.csv / exp6_plots.png
│
├── README.md
└── .gitignore
```

---

## Experiments

| ID  | Title | Key Claim Verified |
|-----|-------|--------------------|
| Exp 1 | Backward Recursion Verification | Time consistency, normalization, cash additivity, monotonicity, adapted-law invariance — all residuals ≤ machine ε |
| Exp 2 | Inverse One-Step Identification | `S_t(Y) = rho_t(Law(Y|F_t))` holds exactly; same conditional law ⟹ equal S_t |
| Exp 3 | Adapted Law vs Terminal Law | Same terminal law ≠ same dynamic risk; same adapted law ⟹ equal R_0 |
| Exp 4 | Entropic Rigidity | Only entropic families satisfy terminal-law invariance; non-entropic coherent maps fail |
| Exp 5 | Coherent Kusuoka Recursion | Direct Kusuoka evaluation = nested conditional Kusuoka, machine precision |
| Exp 6 | Cash-Flow Extension | Continuation-value recursion = conditional-law representation; dated cash additivity holds |

---

## Quick Start

### Dependencies

All required libraries are listed below (standard scientific Python stack):

```
numpy pandas scipy matplotlib seaborn pytest
```

No empirical data download or external API key is needed.

### Run all experiments

```bash
python -m exp.run_all
```

Outputs are written to `results/`.

### Run a single experiment

```bash
python -m exp.exp1_backward_recursion
python -m exp.exp4_entropic_rigidity
# etc.
```

### Run the test suite

```bash
pytest tests/ -v
```

All 91 tests should pass.

---

## Core Methodology

### Scenario Tree (`src/scenario_tree.py`)

A `ScenarioTree` is a rooted tree of depth N.  Each node stores:

- `time` – level in the tree (0 = root, N = leaves)
- `parent_id`, `child_ids`, `child_probs` – tree topology
- `path_prob` – unconditional probability of reaching that node

A **random variable** at time T is represented as a `numpy` array indexed by
nodes at level T.

### Static Risk Measures (`src/risk_measures.py`)

Law-invariant functionals on finitely-supported probability distributions
(`FinitelySupportedLaw`):

| Functional | Formula |
|---|---|
| Expectation | `E[X]` |
| Entropic | `(1/γ) log E[e^{γX}]` (γ=0 → expectation, γ=∞ → ess sup) |
| AVaR_α | `(1/(1−α)) ∫_α^1 q_μ(u) du` |
| Worst-case | `sup(support)` |
| Kusuoka | `sup_{ν∈M_t} ∫ AVaR_α(μ) ν(dα)` (finite M_t) |

### Dynamic Risk Measures (`src/dynamic_risk.py`)

Backward recursion:

```
R_N(X) = X
R_t(X) = rho_t( Law( R_{t+1}(X) | F_t ) )   for t = N-1, …, 0
```

Each `rho_t` may be a different static law-invariant functional, enabling
time-varying dynamic risk families.

### Adapted Law (`src/adapted_law.py`)

`adapted_law(X, tree)` computes the adapted law of a terminal payoff X
recursively by collecting conditional distributions at each node,
consistent with the paper's definition.

### Cash Flows (`src/cash_flow.py`)

`continuation_value(tree, C_list, rho_list)` evaluates discounted loss
streams `C = (C_1, …, C_N)` via:

```
V_N = 0
V_t = rho_t( Law( C_{t+1} + V_{t+1} | F_t ) )
```

---

## Key Findings

1. **Backward recursion** produces time-consistent dynamic risk with exact zero residuals by construction.
2. **Inverse identification** recovers `rho_t` with `rep_err ≤ 1e-14` (representation exact); `match_error` for off-grid canonical laws is expected to be nonzero.
3. **Adapted-law separation**: early- vs. late-revelation Bernoulli variables with equal terminal law produce different `R_0` under non-expectation families (e.g., gap = 0.5 for exp–AVaR mix).
4. **Entropic rigidity**: all entropic families (γ ∈ {−5,−1,−0.25,0,0.25,1,5,∞}) satisfy terminal-law invariance; AVaR–expectation mixed families fail.
5. **Coherent Kusuoka**: direct and nested conditional evaluations agree to machine precision across all tree sizes and M_t configurations.
6. **Cash-flow extension**: dated cash additivity and conditional-law representation both hold exactly across 32 (tree × stream × family) configurations.

See `results/RESULTS.md` for detailed tables and metrics.

---

Generated by [QuantCode Automata](https://qca.limex.pro).
