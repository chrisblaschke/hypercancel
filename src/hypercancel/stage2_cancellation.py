"""Stage 2: Signed partial-experiment cancellation with proxy-augmented control variates.

Implements signed cancellation from Report 68 and the proxy controls from
Reports 97 and 99:
- Minimum-L1 signed regime weights w satisfying sum w_K = 1 and w dot v_D = 0
  for every declared alias difference D = R triangle T.
- Exact uniform or known density-ratio importance reweighting (rho = q / p).
- Active-only proxy controls g_K(X_{-K}, Z) on regimes K intersecting target R
  (zero bias under fresh joint randomization of X_K, Report 97 Section 1).
- Common annihilated-alias proxy controls chi_T(X) g_T(Z) across all regimes
  when w dot v_{R triangle T} = 0 (Report 97 Section 1).
- Empirical Bernstein intervals with an independent pilot-frozen fit, alongside
  nominal normal and Welch-t intervals.

Scope notes:
Identification, uniform or exactly transported reference laws, and global
outcome bounds are design promises. A proxy that does not satisfy ignorability
for AIPW can still cut signed-cancellation variance with zero bias when applied
only through the active-only and annihilated-alias channels.
"""
from dataclasses import dataclass
from itertools import combinations
from math import fsum, log, sqrt

import numpy as np
from scipy.optimize import linprog
from scipy.stats import norm, t as student_t
from sklearn.linear_model import Ridge

from ._validation import _check


class UnidentifiableError(ValueError):
    """Raised when the constant column lies in the alias span of supplied regimes."""


def normalize_term(indices, n_flags: int) -> tuple[int, ...]:
    t = tuple(int(i) for i in indices)
    _check(all(0 <= i < n_flags for i in t) and len(t) == len(set(t)),
           "Term must hold distinct flag indices in range.")
    return tuple(sorted(t))


def walsh_character(x: np.ndarray, term: tuple[int, ...]) -> np.ndarray:
    """Compute chi_term(x) = prod_{j in term} x_j for sign matrix x in {-1, +1}."""
    arr = np.asarray(x, dtype=float)
    _check(arr.ndim == 2 and np.all(np.abs(arr) == 1.0), "x must be a 2D {-1, +1} sign matrix.")
    out = np.ones(len(arr), dtype=float)
    for j in term:
        out *= arr[:, j]
    return out


def signed_weights(
    regime_keys: list[tuple[int, ...]] | tuple[tuple[int, ...], ...],
    aliases: list[tuple[int, ...]] | tuple[tuple[int, ...], ...],
) -> dict[tuple[int, ...], float]:
    """Solve Report 68 Theorem A1 for minimum-L1 signed regime weights w.

    Satisfies sum_K w_K = 1 and sum_K w_K * 1{K cap D = empty} = 0 for every
    declared alias difference D in aliases. Raises UnidentifiableError if the
    constant column lies in the span of the alias columns.
    """
    keys = tuple(tuple(sorted(map(int, k))) for k in regime_keys)
    alias_list = tuple(sorted({tuple(sorted(map(int, d))) for d in aliases}))
    _check(len(keys) > 0 and len(set(keys)) == len(keys), "Supply distinct regime keys.")
    _check(all(len(d) > 0 for d in alias_list), "Alias differences must be nonempty.")

    rows = [[1.0] * len(keys)]
    for d in alias_list:
        d_set = set(d)
        rows.append([1.0 if d_set.isdisjoint(k) else 0.0 for k in keys])
    a_mat = np.asarray(rows, dtype=float)
    rhs = np.zeros(len(rows), dtype=float)
    rhs[0] = 1.0

    res = linprog(
        np.ones(2 * len(keys), dtype=float),
        A_eq=np.column_stack((a_mat, -a_mat)),
        b_eq=rhs,
        bounds=(0.0, None),
        method="highs",
    )
    if res.status == 2:
        raise UnidentifiableError("Constant column lies in the alias span of the supplied regimes.")
    _check(res.success, f"Annihilator LP failed: {res.message}")
    pos, neg = np.split(res.x, 2)
    w = pos - neg
    _check(bool(np.allclose(a_mat @ w, rhs, atol=1e-10, rtol=0.0)), "Annihilator constraints failed.")
    return {k: float(val) for k, val in zip(keys, w)}


def is_annihilated_alias(
    term_t: tuple[int, ...],
    target_r: tuple[int, ...],
    weights: dict[tuple[int, ...], float],
    *,
    tol: float = 1e-10,
) -> bool:
    """Return True if difference D = R triangle T is annihilated by weights w."""
    diff = set(target_r) ^ set(term_t)
    if not diff:
        return False
    val = fsum(w for k, w in weights.items() if diff.isdisjoint(k))
    return abs(val) <= tol


def empirical_bernstein_radius(variance: float, n: int, span: float, alpha: float) -> float:
    """Maurer-Pontil two-sided empirical Bernstein radius."""
    _check(n >= 2 and variance >= 0.0 and span >= 0.0 and 0.0 < alpha < 1.0,
           "Invalid empirical Bernstein arguments.")
    log_term = log(4.0 / alpha)
    return sqrt(2.0 * variance * log_term / n) + 7.0 * span * log_term / (3.0 * (n - 1))


@dataclass(frozen=True)
class RegimeData:
    """One regime sample (X in {-1, +1}^(n, d), outcome Y, optional proxy Z and ratio rho)."""
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray | None = None
    ratio: np.ndarray | None = None
    ratio_cap: float = 1.0


@dataclass(frozen=True)
class SignedEstimate:
    coefficient: float
    bernstein_radius: float
    normal_radius: float
    t_radius: float
    standard_error: float
    alpha: float
    weights: dict[tuple[int, ...], float]
    regime_moments: dict[tuple[int, ...], float]
    sample_sizes: dict[tuple[int, ...], int]


def _validate_regime(data: RegimeData, n_flags: int, outcome_bounds: tuple[float, float]) -> None:
    x = np.asarray(data.x, dtype=float)
    y = np.asarray(data.y, dtype=float)
    lo, hi = outcome_bounds
    _check(x.ndim == 2 and x.shape[1] == n_flags and np.all(np.abs(x) == 1.0),
           "Regime x must be a {-1, +1} sign matrix with matching flag count.")
    _check(y.shape == (len(x),) and len(y) >= 2 and np.all(np.isfinite(y)),
           "Regime y must be finite with at least two observations.")
    _check(bool(np.all((lo <= y) & (y <= hi))), "Regime y exceeds declared outcome_bounds.")
    if data.z is not None:
        z = np.asarray(data.z, dtype=float)
        _check(len(z) == len(y) and np.all(np.isfinite(z)), "Regime proxy z must match rows and be finite.")
    if data.ratio is not None:
        r = np.asarray(data.ratio, dtype=float)
        _check(r.shape == y.shape and np.isfinite(data.ratio_cap) and data.ratio_cap >= 1.0,
               "Invalid importance ratio or ratio_cap.")
        _check(bool(np.all((0.0 <= r) & (r <= data.ratio_cap))),
               "Importance ratio exceeds [0, ratio_cap].")


def _z_2d(z_arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(z_arr, dtype=float)
    return arr[:, None] if arr.ndim == 1 else arr


def _active_feature_matrix(x_mat: np.ndarray, z_mat: np.ndarray, keep: list[int]) -> np.ndarray:
    z2 = _z_2d(z_mat)
    cols = [np.ones((len(x_mat), 1), dtype=float), z2]
    if keep:
        x_sub = x_mat[:, keep]
        cols.append(x_sub)
        for c_idx in range(z2.shape[1]):
            cols.append(x_sub * z2[:, c_idx : c_idx + 1])
    return np.column_stack(cols)


def _fit_joint_proxy_controls(
    pilot_regimes: dict[tuple[int, ...], RegimeData],
    keys: tuple[tuple[int, ...], ...],
    target_t: tuple[int, ...],
    w_map: dict[tuple[int, ...], float],
    *,
    use_active: bool,
    alias_terms: list[tuple[int, ...]],
    ridge_alpha: float,
) -> tuple[
    dict[tuple[int, ...], tuple[list[int], np.ndarray]],
    list[tuple[tuple[int, ...], np.ndarray]],
]:
    """Fit one variance-weighted Ridge model on U_active + U_alias.

    This fits uncentered pilot residuals, not the oracle centered-score
    projection in Report 97. Keep both feature families in the same solve.
    """
    target_set = set(target_t)
    active_keys = [k for k in keys if use_active and not target_set.isdisjoint(k) and w_map[k] != 0.0]
    if not active_keys and not alias_terms:
        return {}, []

    first = pilot_regimes[keys[0]]
    n_flags = np.asarray(first.x).shape[1]
    stride = 1 + _z_2d(first.z).shape[1]
    rows = {}
    total_rows = 0
    for k in keys:
        stop = total_rows + len(pilot_regimes[k].y)
        rows[k] = slice(total_rows, stop)
        total_rows = stop

    y_all = np.concatenate([np.asarray(pilot_regimes[k].y, dtype=float) for k in keys], axis=0)
    sample_weights = np.empty(total_rows, dtype=float)
    for k in keys:
        r = pilot_regimes[k]
        base_w = (w_map[k] ** 2) / len(r.y)
        sample_weights[rows[k]] = base_w if r.ratio is None else base_w * np.asarray(r.ratio, dtype=float) ** 2
    sw_mean = float(np.mean(sample_weights))
    if sw_mean > 0.0:
        sample_weights = sample_weights / sw_mean

    blocks = []
    alias_slices = []
    col_cursor = 0
    for t in alias_terms:
        mat = np.empty((total_rows, stride), dtype=float)
        for k in keys:
            r = pilot_regimes[k]
            chi_t = walsh_character(r.x, t)[:, None]
            mat[rows[k], :1] = chi_t
            mat[rows[k], 1:] = chi_t * _z_2d(r.z)
        blocks.append(mat)
        alias_slices.append((t, slice(col_cursor, col_cursor + stride)))
        col_cursor += stride

    active_slices = []
    for k in active_keys:
        keep = [j for j in range(n_flags) if j not in k]
        r = pilot_regimes[k]
        local_mat = _active_feature_matrix(np.asarray(r.x, dtype=float), r.z, keep)
        full_mat = np.zeros((total_rows, local_mat.shape[1]), dtype=float)
        full_mat[rows[k]] = local_mat
        blocks.append(full_mat)
        active_slices.append((k, keep, slice(col_cursor, col_cursor + local_mat.shape[1])))
        col_cursor += local_mat.shape[1]

    design_mat = np.column_stack(blocks)
    model = Ridge(alpha=ridge_alpha, fit_intercept=False)
    model.fit(design_mat, y_all, sample_weight=sample_weights)
    coef = model.coef_

    return (
        {k: (keep, coef[cols]) for k, keep, cols in active_slices},
        [(t, coef[cols]) for t, cols in alias_slices],
    )


def estimate_signed_cancellation(
    eval_regimes: dict[tuple[int, ...], RegimeData],
    target: tuple[int, ...],
    aliases: list[tuple[int, ...]] | tuple[tuple[int, ...], ...],
    *,
    outcome_bounds: tuple[float, float],
    pilot_regimes: dict[tuple[int, ...], RegimeData] | None = None,
    use_active_proxy: bool = True,
    use_alias_proxy: bool = True,
    alias_candidate_terms: list[tuple[int, ...]] | None = None,
    active_clip_fraction: float = 0.55,
    alias_clip_fraction: float = 0.30,
    alpha: float = 0.05,
    ridge_alpha: float = 1.0,
) -> SignedEstimate:
    """Estimate causal Walsh coefficient mu_target using signed cancellation.

    If pilot_regimes is provided (independent pre-split pilot sample) and regimes
    include pre-treatment proxy z, fits bounded active-only and annihilated-alias
    proxy controls on pilot_regimes and evaluates them on eval_regimes with exact
    zero bias (Report 97 Sections 1 and 2). This pilot-frozen design avoids two-fold
    Bernstein splitting penalties while preserving finite-sample coverage.
    """
    _check(0.0 < alpha < 1.0, "alpha must lie in (0, 1).")
    lo, hi = map(float, outcome_bounds)
    _check(np.isfinite(lo) and np.isfinite(hi) and lo < hi, "Invalid outcome_bounds.")
    y_span = hi - lo

    first = next(iter(eval_regimes.values()))
    n_flags = np.asarray(first.x).shape[1]
    target_t = normalize_term(target, n_flags)
    keys = tuple(sorted(normalize_term(k, n_flags) for k in eval_regimes))
    regimes = {normalize_term(k, n_flags): v for k, v in eval_regimes.items()}
    for r in regimes.values():
        _validate_regime(r, n_flags, (lo, hi))

    norm_aliases = tuple(normalize_term(d, n_flags) for d in aliases)
    w_map = signed_weights(keys, norm_aliases)

    active_fits, alias_fits = {}, []
    active_clip = active_clip_fraction * y_span
    alias_clip = alias_clip_fraction * y_span

    if pilot_regimes is not None:
        pilot_norm = {normalize_term(k, n_flags): v for k, v in pilot_regimes.items()}
        _check(set(pilot_norm) == set(keys), "pilot_regimes must match eval_regimes keys.")
        for r in pilot_norm.values():
            _validate_regime(r, n_flags, (lo, hi))
        has_proxy = all(r.z is not None for r in pilot_norm.values()) and all(
            r.z is not None for r in regimes.values()
        )
        if has_proxy and (use_active_proxy or use_alias_proxy):
            safe_terms = []
            if use_alias_proxy:
                if alias_candidate_terms is None:
                    cands = [(), *((j,) for j in target_t), *combinations(target_t, 2)]
                else:
                    cands = [normalize_term(t, n_flags) for t in alias_candidate_terms]
                safe_terms = [t for t in cands if is_annihilated_alias(t, target_t, w_map)]
            active_fits, alias_fits = _fit_joint_proxy_controls(
                pilot_norm, keys, target_t, w_map,
                use_active=use_active_proxy, alias_terms=safe_terms, ridge_alpha=ridge_alpha,
            )

    active_regimes = [k for k in keys if abs(w_map[k]) > 0.0]
    _check(len(active_regimes) > 0, "No active regimes with nonzero signed weight.")
    cell_alpha = alpha / len(active_regimes)

    moments: dict[tuple[int, ...], float] = {}
    sizes: dict[tuple[int, ...], int] = {}
    bern_radii: list[float] = []
    var_terms: list[tuple[float, int]] = []

    for k in keys:
        r = regimes[k]
        x = np.asarray(r.x, dtype=float)
        y = np.asarray(r.y, dtype=float)
        u = np.zeros(len(y), dtype=float)
        u_bound = 0.0
        if k in active_fits:
            keep, coef = active_fits[k]
            u = u + np.clip(_active_feature_matrix(x, r.z, keep) @ coef, -active_clip, active_clip)
            u_bound += active_clip
        if alias_fits:
            z2 = _z_2d(r.z)
            for t_term, coef in alias_fits:
                g_t = np.clip(coef[0] + z2 @ coef[1:], -alias_clip, alias_clip)
                u = u + walsh_character(x, t_term) * g_t
                u_bound += alias_clip

        chi_r = walsh_character(x, target_t)
        scores = (y - u) * chi_r
        if r.ratio is not None:
            scores = scores * np.asarray(r.ratio, dtype=float)

        n_k = len(scores)
        avg = float(np.mean(scores))
        var = float(np.var(scores, ddof=1))
        moments[k] = avg
        sizes[k] = n_k

        wk = abs(w_map[k])
        if wk > 0.0:
            res_lo = lo - u_bound
            res_hi = hi + u_bound
            if target_t:
                mag = max(abs(res_lo), abs(res_hi))
                s_lo, s_hi = -mag, mag
            else:
                s_lo, s_hi = res_lo, res_hi
            if r.ratio is not None:
                span = r.ratio_cap * (max(0.0, s_hi) - min(0.0, s_lo))
            else:
                span = s_hi - s_lo
            bern_radii.append(wk * empirical_bernstein_radius(var, n_k, span, cell_alpha))
            var_terms.append((wk * wk * var / n_k, n_k - 1))

    est = fsum(w_map[k] * moments[k] for k in keys)
    total_var = fsum(v for v, _ in var_terms)
    se = sqrt(total_var)
    df = 1.0 / fsum((v / total_var) ** 2 / d for v, d in var_terms) if total_var > 0.0 else float("inf")
    return SignedEstimate(
        coefficient=float(est),
        bernstein_radius=float(fsum(bern_radii)),
        normal_radius=float(norm.isf(alpha / 2.0) * se),
        t_radius=float(student_t.isf(alpha / 2.0, df) * se),
        standard_error=float(se),
        alpha=float(alpha),
        weights=w_map,
        regime_moments=moments,
        sample_sizes=sizes,
    )
