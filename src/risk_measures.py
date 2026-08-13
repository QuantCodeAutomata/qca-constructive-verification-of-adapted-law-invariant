"""
Static law-invariant risk measures on finitely supported probability laws.

Families:
  - expectation
  - entropic (gamma=0 -> expectation, gamma=±inf -> ess sup/inf)
  - AVaR (Average Value at Risk, exact piecewise integration)
  - worst_case (support supremum)
  - kusuoka (coherent Kusuoka representation over finite set of nu measures)
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.special import logsumexp


class FinitelySupportedLaw:
    """
    Finitely supported probability measure on R.

    Attributes
    ----------
    values : np.ndarray
        Support points (not necessarily sorted).
    probs : np.ndarray
        Corresponding probabilities (must sum to 1).
    """

    def __init__(self, values: np.ndarray, probs: np.ndarray) -> None:
        self.values = np.asarray(values, dtype=float)
        self.probs = np.asarray(probs, dtype=float)
        assert len(self.values) == len(self.probs), "values and probs must match in length"
        assert abs(self.probs.sum() - 1.0) < 1e-9, (
            f"Probs must sum to 1, got {self.probs.sum()}"
        )

    # ------------------------------------------------------------------
    # Derived quantities
    # ------------------------------------------------------------------

    def mean(self) -> float:
        """Expected value E_mu[X]."""
        return float(np.dot(self.values, self.probs))

    def sorted_law(self) -> "FinitelySupportedLaw":
        """Return a new law with support sorted ascending."""
        idx = np.argsort(self.values)
        return FinitelySupportedLaw(self.values[idx], self.probs[idx])

    def cdf(self, x: float) -> float:
        """Cumulative distribution function F(x) = P(X <= x)."""
        sl = self.sorted_law()
        return float(np.sum(sl.probs[sl.values <= x]))

    def quantile(self, u: float) -> float:
        """Left-quantile q_mu(u) = inf{x : F(x) >= u}."""
        sl = self.sorted_law()
        cum = np.cumsum(sl.probs)
        idx = int(np.searchsorted(cum, u, side="left"))
        idx = min(idx, len(sl.values) - 1)
        return float(sl.values[idx])

    def _canonical(self) -> Tuple[np.ndarray, np.ndarray]:
        """Merge equal support points and return sorted (vals, probs)."""
        sl = self.sorted_law()
        vals, inv = np.unique(sl.values, return_inverse=True)
        probs_merged = np.zeros(len(vals))
        for i, p in enumerate(sl.probs):
            probs_merged[inv[i]] += p
        return vals, probs_merged

    def same_as(self, other: "FinitelySupportedLaw", tol: float = 1e-10) -> bool:
        """Check equality of two finitely supported laws (after merging and sorting)."""
        v1, p1 = self._canonical()
        v2, p2 = other._canonical()
        if len(v1) != len(v2):
            return False
        return bool(np.allclose(v1, v2, atol=tol) and np.allclose(p1, p2, atol=tol))


# ---------------------------------------------------------------------------
# Static risk measure functions
# ---------------------------------------------------------------------------


def expectation(law: FinitelySupportedLaw) -> float:
    """Expectation: rho(mu) = E_mu[X]."""
    return law.mean()


def entropic_risk(law: FinitelySupportedLaw, gamma: float) -> float:
    """
    Entropic risk measure: rho_gamma(mu) = (1/gamma) * log E_mu[exp(gamma * X)].

    Special cases:
      gamma = 0   -> expectation E_mu[X]
      gamma = +inf -> ess sup = max support
      gamma = -inf -> ess inf = min support

    Uses scipy.special.logsumexp for numerical stability.
    """
    if gamma == 0:
        return law.mean()
    if np.isinf(gamma):
        return float(np.max(law.values)) if gamma > 0 else float(np.min(law.values))
    # log E[exp(gamma X)] = log sum_i p_i exp(gamma x_i)
    log_mgf = float(logsumexp(gamma * law.values, b=law.probs))
    return log_mgf / gamma


def avar(law: FinitelySupportedLaw, alpha: float) -> float:
    """
    Average Value at Risk at level alpha in [0, 1].

    AVaR_alpha(mu) = 1/(1-alpha) * integral_alpha^1 q_mu(u) du

    Boundary cases:
      alpha = 0 -> E_mu[X]
      alpha = 1 -> max support (worst-case)

    Exact piecewise integration on finite support.
    """
    if alpha >= 1.0:
        return float(np.max(law.values))
    if alpha <= 0.0:
        return law.mean()
    sl = law.sorted_law()
    cum = np.cumsum(sl.probs)
    total = 0.0
    for i in range(len(sl.values)):
        low_u = cum[i - 1] if i > 0 else 0.0
        high_u = cum[i]
        int_low = max(low_u, alpha)
        int_high = high_u
        if int_high > int_low:
            total += sl.values[i] * (int_high - int_low)
    return float(total / (1.0 - alpha))


def worst_case(law: FinitelySupportedLaw) -> float:
    """Worst-case (essential supremum): rho(mu) = max support."""
    return float(np.max(law.values))


def kusuoka_risk(law: FinitelySupportedLaw, M_t: List[Dict]) -> float:
    """
    Coherent Kusuoka representation:
      rho(mu) = sup_{nu in M_t} sum_i w_i * AVaR_{alpha_i}(mu)

    M_t is a list of dicts, each with keys 'alphas' (list of floats) and
    'weights' (list of floats summing to 1). Represents nu = sum_i w_i * delta_{alpha_i}.
    """
    best = -np.inf
    for nu in M_t:
        alphas: List[float] = nu["alphas"]
        weights: List[float] = nu["weights"]
        val = sum(w * avar(law, a) for a, w in zip(alphas, weights))
        best = max(best, val)
    return float(best)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def make_rho(family: str, **params) -> Callable[[FinitelySupportedLaw], float]:
    """
    Return a static risk measure callable rho(law) -> float.

    Parameters
    ----------
    family : str
        One of 'expectation', 'entropic', 'avar', 'worst_case', 'kusuoka'.
    **params : dict
        Family-specific parameters:
          entropic : gamma (float, default 1.0)
          avar     : alpha (float in [0,1], default 0.5)
          kusuoka  : M_t (list of nu dicts, required)
    """
    if family == "expectation":
        return expectation
    elif family == "entropic":
        gamma = params.get("gamma", 1.0)
        return lambda law: entropic_risk(law, gamma)
    elif family == "avar":
        alpha = params.get("alpha", 0.5)
        return lambda law: avar(law, alpha)
    elif family == "worst_case":
        return worst_case
    elif family == "kusuoka":
        M_t = params["M_t"]
        return lambda law: kusuoka_risk(law, M_t)
    else:
        raise ValueError(f"Unknown risk family: {family!r}")
