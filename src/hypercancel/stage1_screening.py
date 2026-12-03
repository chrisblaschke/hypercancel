"""Stage 1: Basis-panel selection and three-way hyperedge propagation.

Unifies Engine 1 (Reports 86, 90, and 94) into a domain-agnostic module for
sparse higher-order combinatorial screening across biology (genetic screens,
drug combinations) and software or AI systems (large flag or tool pools).

Two findings from Kuzmin 2018, Kuzmin 2020, and Horn 2016 are kept distinct:
1. Three-way propagation over order-2 similarity profiles drives blind ranking
   average precision (AP) on unseen triples.
2. Two-round adaptive risk acquisition drives wet-lab or eval hit yield at fixed
   10% or 20% budgets, with most of the hit-yield jump coming from lower-order
   risk prioritization rather than propagation during acquisition.
"""
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from ._validation import _check


def normalize_columns(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize columns of a 2D array, leaving zero columns at zero."""
    mat = np.asarray(matrix, dtype=float)
    _check(mat.ndim == 2 and min(mat.shape) >= 1, "Expected a nonempty 2D matrix.")
    norms = np.linalg.norm(mat, axis=0, keepdims=True)
    return np.divide(mat, np.maximum(norms, 1e-12))


def order2_similarity(
    source_profiles: np.ndarray,
    target_profiles: np.ndarray,
    *,
    nonnegative: bool = True,
) -> np.ndarray:
    """Cosine similarity between source (n_s, d) and target (n_t, d) order-2 profiles."""
    src = np.asarray(source_profiles, dtype=float)
    tgt = np.asarray(target_profiles, dtype=float)
    _check(src.ndim == 2 and tgt.ndim == 2 and src.shape[1] == tgt.shape[1],
           "Source and target profiles must share feature dimension.")
    s_norm = normalize_columns(src.T).T
    t_norm = normalize_columns(tgt.T).T
    sim = s_norm @ t_norm.T
    return np.maximum(sim, 0.0) if nonnegative else sim


def select_basis_panel(similarity_matrix: np.ndarray, budget: int) -> np.ndarray:
    """Greedy facility-location basis panel maximizing order-2 coverage.

    Matches the static coverage selector validated on Kuzmin 2018, Kuzmin 2020,
    and Horn 2016. Requires no higher-order outcomes before selection.
    """
    sim = np.asarray(similarity_matrix, dtype=float)
    _check(sim.ndim == 2 and sim.shape[0] == sim.shape[1] and sim.shape[0] >= 1,
           "similarity_matrix must be square and nonempty.")
    n = sim.shape[0]
    _check(1 <= budget <= n, "budget must satisfy 1 <= budget <= n.")
    covered = np.full(n, -np.inf, dtype=float)
    chosen = np.empty(budget, dtype=int)
    remaining = np.ones(n, dtype=bool)
    for i in range(budget):
        gains = np.maximum(sim, covered[None, :]).sum(axis=1)
        gains[~remaining] = -np.inf
        best = int(np.argmax(gains))
        chosen[i] = best
        remaining[best] = False
        covered = np.maximum(covered, sim[best])
    return chosen


def propagate_hyperedge_scores(
    train_query_idx: np.ndarray,
    train_node_idx: np.ndarray,
    train_scores: np.ndarray,
    target_query_idx: np.ndarray,
    target_node_idx: np.ndarray,
    node_similarity: np.ndarray,
    *,
    n_queries: int,
    n_source_nodes: int,
    top_k: int = 15,
    hit_threshold: float | None = None,
    hit_direction: str = "below",
) -> np.ndarray:
    """Propagate measured three-way scores across an order-2 node similarity matrix.

    Each triple is indexed as (query_pair_id, partner_node_id). node_similarity has
    shape (n_source_nodes, n_target_nodes). No target outcomes enter the transfer.
    Returns a feature matrix of shape (len(target_query_idx), 6) containing:
    linear similarity transfer, squared similarity transfer, top-k squared transfer,
    query mean, query hit rate, and query extremum.
    """
    tq = np.asarray(train_query_idx, dtype=int)
    tn = np.asarray(train_node_idx, dtype=int)
    ty = np.asarray(train_scores, dtype=float)
    qq = np.asarray(target_query_idx, dtype=int)
    qn = np.asarray(target_node_idx, dtype=int)
    sim = np.asarray(node_similarity, dtype=float)
    _check(tq.shape == tn.shape == ty.shape and len(tq) > 0, "Invalid training triple arrays.")
    _check(qq.shape == qn.shape and len(qq) > 0, "Invalid target triple arrays.")
    _check(sim.ndim == 2 and sim.shape[0] == n_source_nodes, "Similarity rows must match n_source_nodes.")
    _check(np.all((0 <= qn) & (qn < sim.shape[1])), "target_node_idx out of bounds for similarity columns.")

    sum_mat = np.zeros((n_queries, n_source_nodes), dtype=float)
    cnt_mat = np.zeros((n_queries, n_source_nodes), dtype=float)
    np.add.at(sum_mat, (tq, tn), ty)
    np.add.at(cnt_mat, (tq, tn), 1.0)
    mask = cnt_mat > 0
    val_mat = np.zeros_like(sum_mat)
    val_mat[mask] = sum_mat[mask] / cnt_mat[mask]
    m_float = mask.astype(float)

    def _transfer(weights: np.ndarray) -> np.ndarray:
        num = val_mat @ weights
        den = np.maximum(m_float @ weights, 1e-9)
        return (num / den)[qq, qn]

    w1 = np.maximum(sim, 0.0)
    w2 = w1 * w1
    k_eff = min(top_k, n_source_nodes)
    order = np.argsort(-w1, axis=0, kind="stable")[:k_eff]
    w_top = np.zeros_like(w1)
    np.put_along_axis(w_top, order, np.take_along_axis(w1, order, axis=0) ** 2, axis=0)

    q_count = np.maximum(m_float.sum(axis=1), 1.0)
    q_mean = (val_mat.sum(axis=1) / q_count)[qq]
    below = hit_direction == "below"
    if hit_threshold is None:
        q_hit = np.zeros_like(q_mean)
    else:
        hits = val_mat < hit_threshold if below else val_mat > hit_threshold
        q_hit = ((hits * m_float).sum(axis=1) / q_count)[qq]
    filled = np.where(mask, val_mat, np.inf if below else -np.inf)
    extremum = np.min if below else np.max
    q_ext = np.where(mask.any(axis=1), extremum(filled, axis=1), 0.0)[qq]

    return np.column_stack([_transfer(w1), _transfer(w2), _transfer(w_top), q_mean, q_hit, q_ext])


@dataclass(frozen=True)
class TwoRoundPlan:
    round1_nodes: np.ndarray
    round2_nodes: np.ndarray
    node_risk_scores: np.ndarray


def plan_round2_adaptive_risk(
    candidate_nodes: np.ndarray,
    round1_nodes: np.ndarray,
    predicted_scores_by_node: dict[int, np.ndarray],
    *,
    round2_budget: int,
    hit_threshold: float,
    scale: float = 0.02,
    hit_direction: str = "below",
) -> TwoRoundPlan:
    """Rank unassayed partner nodes by mean soft hit risk for Round 2 screening.

    Reproduces the two-round adaptive risk acquisition rule that increased hit
    yield by 1.68x to 2.26x across Kuzmin 2018, Kuzmin 2020, and Horn 2016.
    """
    cands = np.asarray(candidate_nodes, dtype=int)
    round1 = np.asarray(round1_nodes, dtype=int)
    r1 = set(round1.tolist())
    unbought = np.asarray([n for n in cands.tolist() if n not in r1], dtype=int)
    _check(0 <= round2_budget <= len(unbought), "round2_budget exceeds remaining candidates.")
    _check(scale > 0.0, "scale must be positive.")

    risks = np.empty(len(unbought), dtype=float)
    for idx, node in enumerate(unbought.tolist()):
        preds = np.asarray(predicted_scores_by_node[node], dtype=float)
        _check(len(preds) > 0, f"Missing predictions for candidate node {node}.")
        margin = (hit_threshold - preds) / scale if hit_direction == "below" else (preds - hit_threshold) / scale
        clipped = np.clip(margin, -40.0, 40.0)
        risks[idx] = float(np.mean(1.0 / (1.0 + np.exp(-clipped))))

    order = np.argsort(-risks, kind="stable")
    selected = unbought[order[:round2_budget]]
    return TwoRoundPlan(
        round1_nodes=round1,
        round2_nodes=selected,
        node_risk_scores=risks[order],
    )


def fit_propagation_ranker(
    x_lower_train: np.ndarray,
    x_prop_train: np.ndarray,
    y_train: np.ndarray,
    *,
    seed: int = 0,
    max_iter: int = 150,
    max_depth: int = 5,
    learning_rate: float = 0.06,
    min_samples_leaf: int = 20,
    l2_regularization: float = 2.0,
) -> HistGradientBoostingRegressor:
    """Fit a GBDT on lower-order covariates and caller-supplied cross-fitted features."""
    x_low = np.asarray(x_lower_train, dtype=float)
    x_prop = np.asarray(x_prop_train, dtype=float)
    y = np.asarray(y_train, dtype=float)
    _check(len(x_low) == len(x_prop) == len(y) and len(y) >= 2, "Mismatched training rows.")
    model = HistGradientBoostingRegressor(
        max_iter=max_iter,
        early_stopping=False,
        max_depth=max_depth,
        learning_rate=learning_rate,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization,
        random_state=seed,
    )
    model.fit(np.column_stack([x_low, x_prop]), y)
    return model
