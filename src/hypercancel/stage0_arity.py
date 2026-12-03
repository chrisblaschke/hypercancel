"""Stage 0: Higher-arity latent confounder auditing for routed causal tables.

Implements Manuscript 1 Theorems 3, 11, and 16 and Report 67 Theorem B:
- Closed-form noisy probability inequality for two-receiver routing (G_g vs K).
- Closed-form noisy probability inequality for m-receiver routing with A-side
  reach cap r (G_r^(m) vs K_{m+2}).
- Calibrated two-read quadratic score w_s(h) = 1{h = 2} - theta_s * h + theta_s^2
  and TV stability multiplier (Theorem 16, k_obs = 3).
- Binarization trap check demonstrating that collapsing A to two buckets erases
  every separation in G_e, G_f, and G_g (Theorem 4).

Scope note (Report 97, Section 5):
A violation excludes the stated reach cap r in the routed-switch graph G_r^(m)
with no A -> receiver arrow and no shared A-B root. Nonviolation is not a
certificate of the cap, and an observational reach cap in G_r^(m) does not by
itself determine the factorial experiment width b in Stage 2 without a separate
mapping to the factorial model's root incidences.
"""
from dataclasses import dataclass
import math

import numpy as np

from ._validation import _check


def _routing_targets(targets: np.ndarray | None, n_a: int, size: int, axis: str) -> np.ndarray:
    if targets is None:
        _check(n_a <= size, f"Supply distinct targets_{axis.lower()} when n_a > n_{axis.lower()}.")
        return np.arange(n_a, dtype=int)
    targets = np.asarray(targets, dtype=int)
    name = f"targets_{axis.lower()}"
    _check(targets.shape == (n_a,) and len(set(targets.tolist())) == n_a,
           f"{name} must assign pairwise distinct {axis} symbols.")
    _check(np.all((0 <= targets) & (targets < size)), f"{name} out of bounds.")
    return targets


@dataclass(frozen=True)
class ArityAuditResult:
    statistic: float
    threshold: float
    violated: bool
    ci_low: float | None
    ci_high: float | None
    receivers: int
    reach_cap: int
    alphabet_size: int
    note: str


@dataclass(frozen=True)
class TwoReadScoreResult:
    mean_score: float
    min_rate_gap: float
    mismatch_upper_bound: float
    tv_multiplier: float
    sample_size: int


def theorem3_statistic(
    joint_table: np.ndarray,
    *,
    c_star: int = 0,
    targets_c: np.ndarray | None = None,
    targets_d: np.ndarray | None = None,
) -> float:
    """Evaluate Manuscript 1 Theorem 3 left-hand side on P(A, B, C, D).

    joint_table has shape (n_a, 2, n_c, n_d) with nonnegative entries summing
    to a positive total. Returns sum_a sqrt(p_a * [r_a*s_a - s_a*e0_a - r_a*e1_a]_+).
    Any value strictly above 1 excludes G_g (and hence G_e and G_f).
    """
    table = np.asarray(joint_table, dtype=float)
    _check(table.ndim == 4 and table.shape[1] == 2, "Expected shape (n_a, 2, n_c, n_d).")
    _check(np.all(np.isfinite(table)) and np.all(table >= 0), "Table must be finite and nonnegative.")
    total_mass = float(table.sum())
    _check(total_mass > 0.0, "Table must have positive total mass.")
    p = table / total_mass
    n_a, _, n_c, n_d = p.shape
    _check(0 <= c_star < n_c, "c_star out of bounds for C alphabet.")

    targets_c = _routing_targets(targets_c, n_a, n_c, "C")
    targets_d = _routing_targets(targets_d, n_a, n_d, "D")

    lhs = 0.0
    for a in range(n_a):
        p_a = float(p[a].sum())
        if p_a <= 0.0:
            continue
        r_a = float(p[a, 0].sum()) / p_a
        s_a = float(p[a, 1].sum()) / p_a
        p_b0_ok = float(p[a, 0, targets_c[a], :].sum()) / p_a
        p_b1_ok = float(p[a, 1, c_star, targets_d[a]]) / p_a
        e0_a = max(0.0, r_a - p_b0_ok)
        e1_a = max(0.0, s_a - p_b1_ok)
        inside = r_a * s_a - s_a * e0_a - r_a * e1_a
        if inside > 0.0:
            lhs += math.sqrt(p_a * inside)
    return lhs


def audit_two_receiver_table(
    counts_or_probs: np.ndarray,
    *,
    c_star: int = 0,
    targets_c: np.ndarray | None = None,
    targets_d: np.ndarray | None = None,
    n_bootstrap: int = 0,
    alpha: float = 0.05,
    seed: int = 0,
) -> ArityAuditResult:
    """Audit a four-node routed table (A, B, C, D) against G_g via Theorem 3.

    When counts_or_probs holds integer event counts and n_bootstrap > 0, runs a
    multinomial percentile bootstrap to report a confidence interval for LHS.
    """
    arr = np.asarray(counts_or_probs, dtype=float)
    stat = theorem3_statistic(arr, c_star=c_star, targets_c=targets_c, targets_d=targets_d)
    n_a = arr.shape[0]
    if n_a <= 2:
        note = "Binary A is saturated in G_e, G_f, and G_g by Theorem 4; no test can separate."
    elif stat > 1.0:
        note = "Exceeds Theorem 3 bound of 1; excludes G_g under the routed-switch assumptions."
    else:
        note = "Within Theorem 3 bound of 1; does not certify compatibility with G_g."

    ci_low, ci_high = None, None
    if n_bootstrap > 0:
        total = int(round(float(arr.sum())))
        _check(total >= 1 and np.allclose(arr, np.round(arr)),
               "Bootstrap requires nonnegative integer count tables.")
        _check(0.0 < alpha < 1.0, "alpha must lie in (0, 1).")
        rng = np.random.default_rng(seed)
        flat_p = (arr / total).ravel()
        draws = np.empty(n_bootstrap, dtype=float)
        for i in range(n_bootstrap):
            sample = rng.multinomial(total, flat_p).reshape(arr.shape)
            draws[i] = theorem3_statistic(
                sample, c_star=c_star, targets_c=targets_c, targets_d=targets_d
            )
        ci_low = float(np.percentile(draws, 100.0 * (alpha / 2.0)))
        ci_high = float(np.percentile(draws, 100.0 * (1.0 - alpha / 2.0)))

    violated = (ci_low > 1.0) if ci_low is not None else (stat > 1.0)
    return ArityAuditResult(
        statistic=float(stat),
        threshold=1.0,
        violated=bool(violated),
        ci_low=ci_low,
        ci_high=ci_high,
        receivers=2,
        reach_cap=1,
        alphabet_size=n_a,
        note=note,
    )


def theorem11_statistic(
    p_a: np.ndarray,
    branch_probs: np.ndarray,
    branch_errors: np.ndarray,
    *,
    reach_cap: int,
) -> float:
    """Evaluate Manuscript 1 Theorem 11 / Report 68 Eq. (5) for m receivers.

    Parameters:
        p_a: shape (n_a,), positive probabilities of upstream symbols A.
        branch_probs: shape (n_a, m), conditional branch probabilities t_{a, i} = P(B = i | A = a).
        branch_errors: shape (n_a, m), conditional branch errors e_{a, i} = P(B = i, wrong tuple | A = a).
        reach_cap: maximum number of receivers r reached by any A-side latent root (1 <= r < m).

    Returns sum_a (p_a * [1 - sum_i e_{a, i} / t_{a, i}]_+)^(r / m) * (prod_i t_{a, i})^(1 / m).
    Any value strictly above 1 excludes G_r^(m) under the Theorem 11 graph model.
    """
    p = np.asarray(p_a, dtype=float)
    t = np.asarray(branch_probs, dtype=float)
    e = np.asarray(branch_errors, dtype=float)
    _check(p.ndim == 1 and t.ndim == 2 and e.shape == t.shape and t.shape[0] == len(p),
           "Inconsistent input shapes.")
    n_a, m = t.shape
    _check(m >= 2 and 1 <= reach_cap < m, "Require m >= 2 and 1 <= reach_cap < m.")
    _check(np.all(p >= 0) and np.isclose(p.sum(), 1.0), "p_a must be a probability distribution.")
    _check(np.all(t > 0) and np.allclose(t.sum(axis=1), 1.0),
           "branch_probs must be positive and sum to 1 per symbol.")
    _check(np.all(e >= 0) and np.all(e <= t + 1e-12), "branch_errors must lie in [0, branch_probs].")

    lhs = 0.0
    exp_r = reach_cap / m
    exp_t = 1.0 / m
    for a in range(n_a):
        if p[a] <= 0.0:
            continue
        inside = 1.0 - float(np.sum(e[a] / t[a]))
        if inside > 0.0:
            geom = float(np.prod(t[a] ** exp_t))
            lhs += ((float(p[a]) * inside) ** exp_r) * geom
    return lhs


def calibrated_two_read_score(
    counts_h: np.ndarray,
    decoded_s: np.ndarray,
    rates_theta: np.ndarray,
) -> TwoReadScoreResult:
    """Compute Manuscript 1 Theorem 16's sharp two-read mismatch certificate.

    Each record logs H in {0, 1, 2}, the sum of two calibrated Bernoulli reads,
    and the downstream decoded symbol S = T_B. Given A = a, the reads have
    rate theta_a and are independent of each other and of S.

    The score w_s(h) = 1{h = 2} - theta_s * h + theta_s^2 satisfies:
        E[w_S(H)] >= gamma^2 * P(A != S),
    where gamma = min_{a != s} |theta_a - theta_s| > 0.
    The TV stability multiplier relating measured and fine tables is
        1 + 5 / (4 * gamma^2).
    """
    h = np.asarray(counts_h, dtype=int)
    s = np.asarray(decoded_s, dtype=int)
    theta = np.asarray(rates_theta, dtype=float)
    _check(h.ndim == 1 and s.shape == h.shape and len(h) > 0, "counts_h and decoded_s must match.")
    _check(np.all((h == 0) | (h == 1) | (h == 2)), "counts_h must lie in {0, 1, 2}.")
    _check(theta.ndim == 1 and len(theta) >= 2 and np.all((0.0 <= theta) & (theta <= 1.0)),
           "rates_theta must have at least two rates in [0, 1].")
    _check(np.all((0 <= s) & (s < len(theta))), "decoded_s index out of range.")

    sorted_theta = np.sort(theta)
    gamma = float(np.min(np.diff(sorted_theta)))
    _check(gamma > 0.0, "Calibration rates theta_a must be pairwise distinct.")

    th_s = theta[s]
    scores = (h == 2).astype(float) - th_s * h + th_s * th_s
    mean_score = float(np.mean(scores))
    mismatch_bound = max(0.0, mean_score) / (gamma * gamma)
    tv_mult = 1.0 + 5.0 / (4.0 * gamma * gamma)
    return TwoReadScoreResult(
        mean_score=mean_score,
        min_rate_gap=gamma,
        mismatch_upper_bound=min(1.0, mismatch_bound),
        tv_multiplier=tv_mult,
        sample_size=len(h),
    )


def observational_signal_floor(receivers: int, reach_cap: int) -> float:
    """Report 67 Theorem B asymptotic observational signal floor r / m."""
    _check(receivers >= 2 and 1 <= reach_cap < receivers, "Require m >= 2 and 1 <= r < m.")
    return reach_cap / receivers
