"""Stage 3: Certified hypergraph modularization, sparse zonotope certificates, and rank tests.

Implements exact pinned hypergraph cut optimization, worst-case box regret,
sparse zonotope certificates, and rank tests. The caller supplies cut weights,
such as squared interaction coefficients.
- Exact Lawler pinned hypercut solver via Dinic max-flow with independent flow
  verification (zero optimizer calls inside the verifier).
- Simultaneous confidence-box worst-case corner test (a*_e) certifying whether a
  candidate module split stays optimal across the entire error box, or returning
  the exact worst-case regret and a rival shore.
- Constructive sparse-graph zonotope optimality certificate (at most
  max(1, 2m - 4) pair edges plus at most m terminal edges) and independent
  verifier requiring only chain structure, queried values, and the sparse flow.
- Exact rank-3 hypergraph to w/2 pairwise triangle graph reduction on all
  bipartitions, plus the four-block, seven-cut rank >= 4 contrast J.
"""
from collections import defaultdict, deque
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable

import numpy as np
from scipy.optimize import linprog

from ._validation import _check


def _bits(mask_val: int) -> list[int]:
    out = []
    idx = 0
    while mask_val:
        if mask_val & 1:
            out.append(idx)
        mask_val >>= 1
        idx += 1
    return out


def _mask(indices) -> int:
    total = 0
    for i in indices:
        total |= 1 << int(i)
    return total


def edge_is_split(edge_mask: int, shore_mask: int) -> bool:
    return bool((edge_mask & shore_mask) and (edge_mask & ~shore_mask))


def hypergraph_cut(edges: dict[int, Fraction | int | float], shore_mask: int):
    """Total weight of hyperedges split by shore_mask."""
    total = 0
    for e_mask, weight in edges.items():
        if edge_is_split(e_mask, shore_mask):
            total = total + weight
    return total


def all_cuts_table(edges: dict[int, Fraction | int], n_vars: int) -> list:
    """Exact cut value for every subset mask in 0 .. 2^n_vars - 1 via zeta transform."""
    contained = [0] * (1 << n_vars)
    for e_mask, weight in edges.items():
        if e_mask.bit_count() >= 2:
            contained[e_mask] = contained[e_mask] + weight
    total = sum(contained)
    for bit in range(n_vars):
        step = 1 << bit
        for start in range(0, len(contained), 2 * step):
            for idx in range(start, start + step):
                contained[idx + step] = contained[idx + step] + contained[idx]
    return [total - u - v for u, v in zip(contained, reversed(contained))]


def max_flow_dinic(num_nodes: int, arcs: list[tuple[int, int, Fraction | int]], source: int, sink: int):
    """Exact Dinic maximum flow returning (reachable_source_shore, per_arc_flow_list)."""
    adj: list[list[list]] = [[] for _ in range(num_nodes)]
    forward = []
    for u, v, cap in arcs:
        fwd = [v, cap, len(adj[v])]
        rev = [u, 0, len(adj[u])]
        adj[u].append(fwd)
        adj[v].append(rev)
        forward.append(fwd)
    bound = 1 + sum(c for _, _, c in arcs)

    while True:
        level = [-1] * num_nodes
        level[source] = 0
        queue = deque([source])
        while queue:
            u = queue.popleft()
            for v, cap, _ in adj[u]:
                if cap > 0 and level[v] < 0:
                    level[v] = level[u] + 1
                    queue.append(v)
        if level[sink] < 0:
            shore = {u for u, lv in enumerate(level) if lv >= 0}
            flows = [c - edge[1] for (_, _, c), edge in zip(arcs, forward)]
            return shore, flows

        cursor = [0] * num_nodes

        def _send(u: int, amount):
            if u == sink:
                return amount
            while cursor[u] < len(adj[u]):
                idx = cursor[u]
                v, cap, back = adj[u][idx]
                if cap > 0 and level[v] == level[u] + 1:
                    pushed = _send(v, min(cap, amount))
                    if pushed:
                        adj[u][idx][1] -= pushed
                        adj[v][back][1] += pushed
                        return pushed
                cursor[u] += 1
            return 0

        while _send(source, bound):
            pass


def verify_flow_certificate(
    num_nodes: int,
    arcs: list[tuple[int, int, Fraction | int]],
    source: int,
    sink: int,
    flows: list,
    shore: set[int],
):
    """Independent max-flow / min-cut verifier with zero optimizer calls."""
    _check(source in shore and sink not in shore and len(flows) == len(arcs),
           "Invalid terminal shore or flow length.")
    balance = [0] * num_nodes
    cut_cap = 0
    for (u, v, cap), f_val in zip(arcs, flows):
        _check(0 <= f_val <= cap, "Flow violates capacity bounds.")
        balance[u] = balance[u] - f_val
        balance[v] = balance[v] + f_val
        if u in shore and v not in shore:
            cut_cap = cut_cap + cap
    _check(all(b == 0 for i, b in enumerate(balance) if i not in (source, sink)),
           "Internal flow conservation failed.")
    _check(-balance[source] == balance[sink] == cut_cap, "Flow value does not match cut capacity.")
    return cut_cap


def solve_pinned_hypercut(
    edges: dict[int, Fraction | int],
    n_vars: int,
    inside_mask: int,
    outside_mask: int,
) -> tuple[int, Fraction | int]:
    """Exact pinned hypergraph minimum cut via Lawler reduction and verified Dinic flow."""
    _check(not (inside_mask & outside_mask) and 0 <= (inside_mask | outside_mask) < (1 << n_vars),
           "inside_mask and outside_mask must be disjoint valid masks.")
    free = _bits(((1 << n_vars) - 1) ^ (inside_mask | outside_mask))
    m = len(free)
    compressed: dict[tuple[int, ...], Fraction | int] = defaultdict(int)
    offset = 0
    for e_mask, w in edges.items():
        _check(0 <= e_mask < (1 << n_vars) and w >= 0, "Edges must be valid with nonnegative weights.")
        hits_in = bool(e_mask & inside_mask)
        hits_out = bool(e_mask & outside_mask)
        if hits_in and hits_out:
            offset = offset + w
        else:
            verts = tuple(j for j, orig in enumerate(free) if (e_mask >> orig) & 1)
            if hits_in:
                verts = verts + (m,)
            elif hits_out:
                verts = verts + (m + 1,)
            if len(verts) >= 2 and w:
                compressed[verts] = compressed[verts] + w

    arcs = []
    big_m = 1 + sum(compressed.values())
    for idx, (verts, w) in enumerate(sorted(compressed.items())):
        a_node = m + 2 + 2 * idx
        b_node = m + 3 + 2 * idx
        arcs.append((a_node, b_node, w))
        for v in verts:
            arcs.append((v, a_node, big_m))
            arcs.append((b_node, v, big_m))
    num_nodes = m + 2 + 2 * len(compressed)
    shore_nodes, flows = max_flow_dinic(num_nodes, arcs, m, m + 1)
    best_mask = inside_mask | _mask(orig for j, orig in enumerate(free) if j in shore_nodes)
    val = verify_flow_certificate(num_nodes, arcs, m, m + 1, flows, shore_nodes) + offset
    _check(val == hypergraph_cut(edges, best_mask), "Lawler value does not match hypercut.")
    return best_mask, val


@dataclass(frozen=True)
class BoxOptimalityResult:
    certified_optimal: bool
    worst_case_regret: Fraction | int
    rival_shore: int
    worst_corner_weights: dict[int, Fraction | int]


def certify_box_optimality(
    weight_box: dict[int, tuple[Fraction | int, Fraction | int]],
    n_vars: int,
    inside_mask: int,
    outside_mask: int,
    candidate_shore: int,
) -> BoxOptimalityResult:
    """Simultaneous box-corner optimality test and exact worst-case regret.

    Sets a*_e = U_e on edges split by candidate_shore and a*_e = L_e otherwise.
    Candidate is optimal throughout the entire box iff regret at a* equals zero.
    """
    _check((candidate_shore & inside_mask) == inside_mask and not (candidate_shore & outside_mask),
           "candidate_shore violates pin constraints.")
    _check(all(0 <= lo <= hi for lo, hi in weight_box.values()), "weight_box requires 0 <= lo <= hi.")
    corner = {e: bounds[int(edge_is_split(e, candidate_shore))] for e, bounds in weight_box.items()}
    rival, opt_val = solve_pinned_hypercut(corner, n_vars, inside_mask, outside_mask)
    regret = hypergraph_cut(corner, candidate_shore) - opt_val
    _check(regret >= 0, "Regret must be nonnegative.")
    return BoxOptimalityResult(
        certified_optimal=(regret == 0),
        worst_case_regret=regret,
        rival_shore=rival,
        worst_corner_weights=corner,
    )


def _expand_mask(local_mask: int, ids: list[int]) -> int:
    return _mask(ids[j] for j in _bits(local_mask))


def _vec_mass(vec, subset_mask: int):
    return sum(vec[i] for i in _bits(subset_mask))


def _tight_chain(h_table: list, base_pt) -> list[int]:
    tight = [s for s, val in enumerate(h_table) if _vec_mass(base_pt, s) == val]
    prefix = 0
    blocks = []
    full = len(h_table) - 1
    while prefix != full:
        nxt = min((s for s in tight if s != prefix and (s & prefix) == prefix),
                  key=lambda s: (s.bit_count(), s))
        blocks.append(nxt ^ prefix)
        prefix = nxt
    return blocks


def _recover_exact_vertex(rows: np.ndarray, rhs: list, point: np.ndarray):
    slack = np.abs(np.array([float(v) for v in rhs]) - rows @ point)
    basis: dict[int, list[Fraction]] = {}
    k = len(point)
    for row_idx in np.argsort(slack, kind="stable"):
        vec = [Fraction(int(v)) for v in rows[row_idx]] + [Fraction(rhs[row_idx])]
        for piv in sorted(basis):
            factor = vec[piv]
            if factor:
                vec = [p - factor * q for p, q in zip(vec, basis[piv])]
        nz = next((i for i in range(k) if vec[i]), None)
        if nz is None:
            continue
        basis[nz] = [v / vec[nz] for v in vec]
        if len(basis) == k:
            sol = [Fraction(0)] * k
            for i in reversed(range(k)):
                sol[i] = basis[i][-1] - sum(basis[i][j] * sol[j] for j in range(i + 1, k))
            if all(sum(sol[i] * int(row[i]) for i in range(k)) <= bnd for row, bnd in zip(rows, rhs)):
                return tuple(sol)
            return None
    return None


class _ExactBaseLP:
    def __init__(self, h_table: list, extra: list[tuple[int, int, Fraction]]):
        self.m = (len(h_table) - 1).bit_length()
        masks = np.arange(len(h_table))
        all_rows = (masks[:, None] >> np.arange(self.m)) & 1
        ext_rows = [all_rows[s] * sign for s, sign, _ in extra]
        ext_rhs = [val for _, _, val in extra]
        self.rows = np.array([*all_rows, *ext_rows, -all_rows[-1]], dtype=np.int64)
        self.rhs = [*h_table, *ext_rhs, -h_table[-1]]
        self.scale = max(abs(v) for v in self.rhs) or 1
        self.scaled = np.array([float(v / self.scale) for v in self.rhs])

    def optimize(self, direction: np.ndarray):
        res = linprog(
            -np.asarray(direction, dtype=float),
            A_ub=self.rows,
            b_ub=self.scaled,
            bounds=(None, None),
            method="highs-ds",
            options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
        )
        if not res.success:
            return None
        return _recover_exact_vertex(self.rows, self.rhs, res.x * float(self.scale))


def _balanced_midpoint(h_table: list, base_pt, rng: np.random.Generator):
    m = len(base_pt)
    lp = _ExactBaseLP(h_table, [(s, -1, val - 2 * _vec_mass(base_pt, s)) for s, val in enumerate(h_table)])

    def _solve(direction):
        y = lp.optimize(direction)
        if y is None:
            return None
        z = tuple(2 * bv - yv for bv, yv in zip(base_pt, y))
        chains = [_tight_chain(h_table, y), _tight_chain(h_table, z)]
        dims = [m - len(ch) for ch in chains]
        _check(sum(dims) <= m - 1, "Intersection vertex dimension sum exceeded m - 1.")
        label = 1 if dims[0] > m // 2 else -1 if dims[1] > m // 2 else 0
        return label, (y, z), chains

    for _ in range(16):
        left, mid_dir = rng.normal(size=(2, m))
        for a_dir, c_dir in [(left, mid_dir), (mid_dir, -left)]:
            p_res, q_res = _solve(a_dir), _solve(c_dir)
            if p_res is None or q_res is None:
                continue
            for res in (p_res, q_res):
                if res[0] == 0:
                    return res[1:]
            if p_res[0] == q_res[0]:
                continue
            for _ in range(35):
                half = (a_dir + c_dir) / 2.0
                v_res = _solve(half)
                if v_res is None:
                    break
                if v_res[0] == 0:
                    return v_res[1:]
                if v_res[0] == p_res[0]:
                    a_dir = half
                else:
                    c_dir = half
    raise RuntimeError(f"Could not reconstruct balanced midpoint for m = {m}.")


def reconstruct_zonotope_graph(m: int, tree, query_fn: Callable[[int], Fraction]):
    """Reconstruct modular vector c and sparse undirected graph edges from the chain tree."""
    c_vec = [Fraction(0)] * m
    edges: dict[int, Fraction] = defaultdict(Fraction)

    def _visit(ids: list[int], prefix: int, scale: Fraction, node) -> None:
        k = len(ids)
        if k <= 2:
            _check(node is None, "Leaf node must be None.")
            if k == 0:
                return
            f0 = query_fn(prefix)
            a_val = query_fn(prefix | (1 << ids[0])) - f0
            if k == 1:
                c_vec[ids[0]] += scale * a_val
                return
            b_val = query_fn(prefix | (1 << ids[1])) - f0
            t_val = query_fn(prefix | _mask(ids)) - f0
            radius = Fraction(a_val + b_val - t_val, 2)
            _check(radius >= 0, "Pair-leaf radius must be nonnegative.")
            c_vec[ids[0]] += scale * (a_val - radius)
            c_vec[ids[1]] += scale * (b_val - radius)
            if radius:
                edges[_mask(ids)] += scale * radius
            return
        _check(isinstance(node, list) and len(node) == 2, "Midpoint node must contain two chains.")
        _check(sum(k - len(side) for side in node) <= k - 1, "Midpoint deficit exceeded k - 1.")
        for side in node:
            _check(k - len(side) <= k // 2, "Balanced chain dimension exceeded floor(k / 2).")
            accum = 0
            for block, child in side:
                _check(0 < block < (1 << k) and not (block & accum), "Invalid chain block.")
                _visit([ids[i] for i in _bits(block)], prefix | _expand_mask(accum, ids), scale / 2, child)
                accum |= block
            _check(accum == (1 << k) - 1, "Chain blocks did not cover all local variables.")

    _visit(list(range(m)), 0, Fraction(1), tree)
    return c_vec, dict(edges)


def _zonotope_arcs(c_vec: list[Fraction], edges: dict[int, Fraction]):
    m = len(c_vec)
    arcs = []
    for i, val in enumerate(c_vec):
        if val > 0:
            arcs.append((i, m + 1, val))
        elif val < 0:
            arcs.append((m, i, -val))
    for e_mask, weight in sorted(edges.items()):
        i, j = _bits(e_mask)
        arcs.append((i, j, weight))
        arcs.append((j, i, weight))
    offset = sum(min(Fraction(0), val) for val in c_vec)
    return arcs, offset


def build_zonotope_certificate(h_table: list[Fraction], candidate_mask: int, *, seed: int = 104729) -> dict:
    """Build a sparse-graph zonotope optimality certificate (<= max(1, 2m - 4) pair edges).

    Input h_table is the normalized submodular value table h(S) on m free variables
    with h(0) = 0, and candidate_mask is an optimal minimizing subset.
    """
    h_frac = [Fraction(v) for v in h_table]
    m = (len(h_frac) - 1).bit_length()
    _check(len(h_frac) == (1 << m) and h_frac[0] == 0, "Expected normalized 2^m table with h(0) = 0.")
    if m > 0:
        extra = [(candidate_mask, -1, -h_frac[candidate_mask])] + [
            (1 << i, 1 if (candidate_mask >> i) & 1 else -1, Fraction(0)) for i in range(m)
        ]
        lp = _ExactBaseLP(h_frac, extra)
        base_pt = lp.optimize(np.random.default_rng(seed).normal(size=m))
        _check(base_pt is not None and sum(min(Fraction(0), v) for v in base_pt) == h_frac[candidate_mask],
               "Failed to reconstruct optimal base point for candidate_mask.")
    else:
        base_pt = ()

    queries: dict[int, Fraction] = {}

    def _query(s_mask: int) -> Fraction:
        queries[s_mask] = h_frac[s_mask]
        return h_frac[s_mask]

    rng = np.random.default_rng(seed)

    def _recurse(table: list[Fraction], u_pt, ids: list[int], prefix: int):
        k = len(u_pt)
        _check(sum(u_pt) == table[-1] and all(_vec_mass(u_pt, s) <= v for s, v in enumerate(table)),
               "Point lies outside minor base polytope.")
        if k <= 2:
            for s in range(1 << k):
                _query(prefix | _expand_mask(s, ids))
            return None
        endpoints, chains = _balanced_midpoint(table, u_pt, rng)
        _check(tuple((a + b) / 2 for a, b in zip(*endpoints)) == u_pt, "Midpoint check failed.")
        node = []
        for y_pt, blocks in zip(endpoints, chains):
            local_pref = 0
            side = []
            for block in blocks:
                ix = _bits(block)
                f0 = table[local_pref]
                child_tbl = [table[local_pref | _expand_mask(j, ix)] - f0 for j in range(1 << len(ix))]
                child_u = tuple(y_pt[i] for i in ix)
                child_ids = [ids[i] for i in ix]
                side.append([block, _recurse(child_tbl, child_u, child_ids, prefix | _expand_mask(local_pref, ids))])
                local_pref |= block
            node.append(side)
        return node

    tree = _recurse(h_frac, base_pt, list(range(m)), 0)
    _query(candidate_mask)
    c_vec, edges = reconstruct_zonotope_graph(m, tree, _query)
    arcs, _ = _zonotope_arcs(c_vec, edges)
    shore_nodes, flows = max_flow_dinic(m + 2, arcs, m, m + 1)
    flow_shore = _mask(i for i in shore_nodes if i < m)
    return {
        "m": m,
        "candidate": candidate_mask,
        "tree": tree,
        "queries": queries,
        "flow": flows,
        "flow_shore": flow_shore,
    }


def verify_zonotope_certificate(cert: dict, value_oracle: Callable[[int], Fraction]):
    """Independent zero-LP verifier for sparse-graph zonotope certificates."""
    m = int(cert["m"])
    candidate = int(cert["candidate"])
    _check(m >= 0 and 0 <= candidate < (1 << m) and 0 <= int(cert["flow_shore"]) < (1 << m),
           "Invalid certificate dimensions or shore masks.")

    def _query(s_mask: int) -> Fraction:
        recorded = Fraction(cert["queries"][s_mask])
        _check(recorded == Fraction(value_oracle(s_mask)), "Recorded query disagrees with oracle.")
        return recorded

    c_vec, edges = reconstruct_zonotope_graph(m, cert["tree"], _query)
    _check(len(edges) <= max(1, 2 * m - 4) and len(edges) <= max(0, m - 1),
           "Sparse edge count exceeds Theorem 2 bound.")
    arcs, offset = _zonotope_arcs(c_vec, edges)
    shore_set = set(_bits(int(cert["flow_shore"]))) | {m}
    opt_val = verify_flow_certificate(m + 2, arcs, m, m + 1, cert["flow"], shore_set) + offset
    _check(opt_val == _query(candidate), "Sparse flow optimum disagrees with queried candidate value.")
    return c_vec, edges, opt_val


def rank3_to_pairwise_graph(edges: dict[int, Fraction | int]) -> dict[int, Fraction]:
    """Exact rank <= 3 hypergraph reduction to pairwise graph preserving every bipartition cut.

    Replaces each rank-3 edge of weight w by its three pairwise edges of weight w / 2.
    Raises ValueError if any positive edge has rank >= 4.
    """
    pair_graph: dict[int, Fraction] = defaultdict(Fraction)
    for e_mask, weight in edges.items():
        w_frac = Fraction(weight)
        if w_frac == 0:
            continue
        verts = _bits(e_mask)
        _check(len(verts) <= 3, "Rank >= 4 edge cannot be represented by a pairwise graph.")
        if len(verts) == 2:
            pair_graph[e_mask] += w_frac
        elif len(verts) == 3:
            half = w_frac / 2
            for i, j in ((verts[0], verts[1]), (verts[0], verts[2]), (verts[1], verts[2])):
                pair_graph[(1 << i) | (1 << j)] += half
    return dict(pair_graph)


def seven_cut_rank4_contrast(cut_oracle: Callable[[int], Fraction | float], blocks: tuple[int, int, int, int]):
    """Four-block, seven-cut rank >= 4 contrast J.

    When (A, B, C, D) partition the variables:
        J = f(A) + f(B) + f(C) + f(D) - f(A|B) - f(A|C) - f(A|D)
          = sum_{e hitting all four blocks} mu_e^2.
    For this partition and nonnegative weights, J > 0 certifies rank >= 4.
    J = 0 does not exclude high-rank edges missed by the partition.
    """
    a, b, c, d = blocks
    _check((a & b) == 0 and (a & c) == 0 and (a & d) == 0 and (b & c) == 0 and (b & d) == 0 and (c & d) == 0,
           "Four blocks must be pairwise disjoint.")
    return (
        cut_oracle(a) + cut_oracle(b) + cut_oracle(c) + cut_oracle(d)
        - cut_oracle(a | b) - cut_oracle(a | c) - cut_oracle(a | d)
    )
