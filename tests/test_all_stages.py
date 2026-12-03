"""End-to-end tests for all four stages, including under Python optimization."""
from fractions import Fraction
from itertools import product
import unittest

import numpy as np

from hypercancel import (
    RegimeData,
    UnidentifiableError,
    all_cuts_table,
    audit_two_receiver_table,
    build_zonotope_certificate,
    calibrated_two_read_score,
    certify_box_optimality,
    estimate_signed_cancellation,
    hypergraph_cut,
    is_annihilated_alias,
    observational_signal_floor,
    order2_similarity,
    plan_round2_adaptive_risk,
    propagate_hyperedge_scores,
    rank3_to_pairwise_graph,
    select_basis_panel,
    seven_cut_rank4_contrast,
    signed_weights,
    solve_pinned_hypercut,
    theorem11_statistic,
    verify_zonotope_certificate,
)


class TestHypercancel(unittest.TestCase):
    def test_stage0_arity(self) -> None:
        # Theorem 3 detects a 10-symbol noisy switch.
        n = 10
        noise = 0.15
        p10 = np.full((n, 2, n, n), noise / (2.0 * n * n * n))
        for a in range(n):
            p10[a, 0, a, 0] += (1.0 - noise) / (2.0 * n)
            p10[a, 1, 0, a] += (1.0 - noise) / (2.0 * n)
        res = audit_two_receiver_table(p10)
        self.assertTrue(res.violated and res.statistic > 1.3, "Theorem 3 must detect 10-symbol 15% noise switch.")

        # Binarization trap (Theorem 4): collapse A into 2 buckets.
        p_bin = np.zeros((2, 2, n, n))
        p_bin[0] = p10[:5].sum(axis=0)
        p_bin[1] = p10[5:].sum(axis=0)
        res_bin = audit_two_receiver_table(p_bin)
        self.assertTrue((not res_bin.violated) and res_bin.statistic <= 1.0, "Binary A must never violate Theorem 3.")

        # 2. Theorem 11 multi-receiver test: m = 3, r = 2, n = 28 noiseless violates 28 <= 27.
        n3 = 28
        lhs11 = theorem11_statistic(
            np.full(n3, 1.0 / n3),
            np.full((n3, 3), 1.0 / 3.0),
            np.zeros((n3, 3)),
            reach_cap=2,
        )
        self.assertTrue(
            lhs11 > 1.0 and abs(lhs11 - (28.0 ** (1.0 / 3.0)) / 3.0) < 1e-12,
            "Theorem 11 must exceed 1 at m = 3, r = 2, n = 28.",
        )
        self.assertTrue(abs(observational_signal_floor(20, 1) - 0.05) < 1e-12, "r / m floor mismatch.")

        # 3. Theorem 16 calibrated two-read score on exact 6-cell rates (0, 1/2, 1): zero mean when A = S, > 0 on mismatch.
        rng = np.random.default_rng(101)
        rates = np.array([0.0, 0.5, 1.0])
        a_true = rng.integers(0, 3, size=6000)
        b1 = (rng.random(6000) < rates[a_true]).astype(int)
        b2 = (rng.random(6000) < rates[a_true]).astype(int)
        h_cnt = b1 + b2
        exact_res = calibrated_two_read_score(h_cnt, a_true, rates)
        self.assertTrue(
            abs(exact_res.mean_score) < 0.02 and abs(exact_res.tv_multiplier - 6.0) < 1e-12,
            "Two-read score must center near 0 when A = S and give multiplier 6 for (0, 1/2, 1).",
        )
        bad_s = (a_true + 1) % 3
        bad_res = calibrated_two_read_score(h_cnt, bad_s, rates)
        self.assertTrue(
            bad_res.mean_score > 0.35 and bad_res.mismatch_upper_bound == 1.0,
            "Two-read score must catch total mismatch.",
        )

    def test_stage1_screening(self) -> None:
        rng = np.random.default_rng(202)
        # Two clusters of partner nodes with distinct order-2 profiles.
        prof = np.vstack([
            np.tile([1.0, 0.0, 0.2, 0.0], (10, 1)) + 0.05 * rng.normal(size=(10, 4)),
            np.tile([0.0, 1.0, 0.0, 0.2], (10, 1)) + 0.05 * rng.normal(size=(10, 4)),
        ])
        sim = order2_similarity(prof, prof)
        panel = select_basis_panel(sim, budget=2)
        self.assertTrue(
            len(panel) == 2 and ((panel[0] < 10) != (panel[1] < 10)),
            "Greedy facility location must pick one representative from each cluster.",
        )

        # Propagation transfers cluster-specific triple scores cleanly to unseen cluster members.
        src_idx = np.array([0, 10])
        tgt_idx = np.array([1, 11])
        s_mat = order2_similarity(prof[src_idx], prof[tgt_idx])
        prop = propagate_hyperedge_scores(
            train_query_idx=np.array([0, 0]),
            train_node_idx=np.array([0, 1]),
            train_scores=np.array([-0.5, 0.2]),
            target_query_idx=np.array([0, 0]),
            target_node_idx=np.array([0, 1]),
            node_similarity=s_mat,
            n_queries=1,
            n_source_nodes=2,
            hit_threshold=-0.1,
        )
        self.assertTrue(prop[0, 0] < -0.35 and prop[1, 0] > 0.1, "Propagation failed to transfer cluster signal.")

        # Adaptive risk picks high-risk partner over low-risk partner.
        plan = plan_round2_adaptive_risk(
            candidate_nodes=np.array([0, 1, 2, 3]),
            round1_nodes=np.array([0]),
            predicted_scores_by_node={1: np.array([-0.2, -0.3]), 2: np.array([0.1, 0.2]), 3: np.array([-0.05, 0.0])},
            round2_budget=1,
            hit_threshold=-0.08,
        )
        self.assertTrue(plan.round2_nodes.tolist() == [1], "Adaptive risk must select highest hit-risk node.")

    def test_stage2_cancellation(self) -> None:
        keys = [(), (0,), (1,), (2,)]
        aliases = [(0, 1), (0, 2), (1, 2)]
        w = signed_weights(keys, aliases)
        self.assertTrue(
            abs(w[()] + 0.5) < 1e-10 and all(abs(w[(i,)] - 0.5) < 1e-10 for i in range(3)),
            "Width-1 annihilator weights must equal (-1/2, 1/2, 1/2, 1/2).",
        )
        self.assertTrue(
            is_annihilated_alias((0,), (0, 1, 2), w) and not is_annihilated_alias((), (0, 1, 2), w),
            "Width-1 weights must annihilate main effects (|D|=2) and NOT the intercept (|D|=3).",
        )

        # Unidentifiable check when triple alias (0, 1, 2) is added at width 1.
        with self.assertRaises(UnidentifiableError):
            signed_weights(keys, aliases + [(0, 1, 2)])

        # Exact negative control (Report 97 Section 1): passive intercept Z biases width-1 by +1/4.
        # Natural X uniform on {-1,+1}^3, Z = chi_R(X^0) * E with E = +1 w.p. 3/4, -1 w.p. 1/4 => E[Z chi_R(X^0)] = 1/2.
        # Subtracting Z in passive baseline adds -w[()] * E[Z chi_R(X^0)] = +1/2 * 1/2 = +1/4.
        rng = np.random.default_rng(303)
        x_exact = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], dtype=float)
        chi_exact = x_exact[:, 0] * x_exact[:, 1] * x_exact[:, 2]
        ez_given_x = 0.5 * chi_exact
        passive_bias = -w[()] * float(np.mean(ez_given_x * chi_exact))
        self.assertTrue(abs(passive_bias - 0.25) < 1e-12, "Passive intercept proxy bias must equal +1/4.")
        n_rows = 40000
        target = (0, 1, 2)
        mu_true = 0.20

        def _draw_confounded(k_set: tuple[int, ...], n_s: int, tilt: bool = False) -> RegimeData:
            if tilt:
                # 70/30 tilt on flag 0 with exact density ratio rho = 1 / (1 + 0.4 * X_0).
                x0 = rng.choice([-1.0, 1.0], size=(n_s, 3))
                p_plus = 0.7
                x0[:, 0] = np.where(rng.random(n_s) < p_plus, 1.0, -1.0)
            else:
                x0 = rng.choice([-1.0, 1.0], size=(n_s, 3))
            # Workload W in {-1, +1} strongly correlated with pairs in X^0 (aliases |D|=2) and adds large noise.
            w_lat = np.where(rng.random(n_s) < 0.85, x0[:, 0] * x0[:, 1], -x0[:, 0] * x0[:, 1])
            # Noisy erasure proxy Z reveals W with probability 0.8, else 0.
            z_proxy = np.where(rng.random(n_s) < 0.8, w_lat, 0.0)
            x = x0.copy()
            for idx in k_set:
                if tilt and idx == 0:
                    x[:, idx] = np.where(rng.random(n_s) < 0.7, 1.0, -1.0)
                else:
                    x[:, idx] = rng.choice([-1.0, 1.0], size=n_s)
            # The confounded main effect can flip the passive sign.
            # Plus large additive workload variance 1.2 * w_lat.
            chi_r = x[:, 0] * x[:, 1] * x[:, 2]
            y = mu_true * chi_r - 0.9 * w_lat * x[:, 2] + 1.2 * w_lat + 0.1 * rng.normal(size=n_s)
            y = np.clip(y, -3.0, 3.0)
            ratio = (1.0 / (1.0 + 0.4 * x[:, 0])) if tilt else None
            return RegimeData(x=x, y=y, z=z_proxy, ratio=ratio, ratio_cap=(1.0 / 0.6 if tilt else 1.0))

        pilot = {k: _draw_confounded(k, 8000) for k in keys}
        eval_set = {k: _draw_confounded(k, n_rows) for k in keys}
        raw_est = estimate_signed_cancellation(
            eval_set, target, aliases, outcome_bounds=(-3.0, 3.0), pilot_regimes=None
        )
        cv_est = estimate_signed_cancellation(
            eval_set, target, aliases, outcome_bounds=(-3.0, 3.0), pilot_regimes=pilot
        )
        # Passive moment is heavily negative (~ 0.20 - 0.9 * 0.7 = -0.43), while signed cancellation recovers +0.20!
        self.assertTrue(raw_est.regime_moments[()] < -0.25, "Passive regime must be strongly confounded to wrong sign.")
        self.assertTrue(abs(raw_est.coefficient - mu_true) < 0.04, "Raw signed estimate must recover mu_true.")
        self.assertTrue(abs(cv_est.coefficient - mu_true) < 0.03, "Proxy-CV signed estimate must preserve zero bias.")
        self.assertTrue(
            cv_est.standard_error < 0.65 * raw_est.standard_error,
            "Proxy-CV must substantially cut standard error over raw signed cancellation.",
        )

        # 70/30 exact importance reweighting check.
        pilot_tilt = {k: _draw_confounded(k, 8000, tilt=True) for k in keys}
        eval_tilt = {k: _draw_confounded(k, n_rows, tilt=True) for k in keys}
        tilt_est = estimate_signed_cancellation(
            eval_tilt, target, aliases, outcome_bounds=(-3.0, 3.0), pilot_regimes=pilot_tilt
        )
        self.assertTrue(abs(tilt_est.coefficient - mu_true) < 0.04, "70/30 reweighted proxy-CV must remain unbiased.")

    def test_stage3_modularize(self) -> None:
        # 1. Exact rank-3 hypergraph to w/2 pairwise triangle equivalence across all 2^5 = 32 shores.
        edges_r3 = {
            0b00011: Fraction(2),
            0b00111: Fraction(5),
            0b01110: Fraction(3),
            0b11010: Fraction(7),
            0b10101: Fraction(4),
        }
        pair_g = rank3_to_pairwise_graph(edges_r3)
        cuts_h = all_cuts_table(edges_r3, 5)
        cuts_g = all_cuts_table(pair_g, 5)
        self.assertTrue(cuts_h == cuts_g, "Rank-3 hypergraph cut table must match w/2 pairwise graph on all 32 shores.")

        # 2. Seven-cut rank >= 4 detector: identically 0 on rank <= 3, equals exact sum on rank >= 4.
        blocks = (0b00001, 0b00010, 0b00100, 0b11000)
        j_r3 = seven_cut_rank4_contrast(lambda s: cuts_h[s], blocks)
        self.assertTrue(j_r3 == 0, "Seven-cut contrast must vanish identically on rank <= 3 hypergraphs.")
        edges_r4 = dict(edges_r3)
        edges_r4[0b01111] = Fraction(11)
        edges_r4[0b11111] = Fraction(13)
        cuts_r4 = all_cuts_table(edges_r4, 5)
        j_r4 = seven_cut_rank4_contrast(lambda s: cuts_r4[s], blocks)
        self.assertTrue(j_r4 == Fraction(24), "Seven-cut contrast must equal sum of weights hitting all 4 blocks (11 + 13 = 24).")

        # 3. Lawler pinned min-cut + simultaneous box-corner optimality + constructive <= 2m - 4 zonotope certificate.
        inside = 0b00001
        outside = 0b10000
        opt_shore, opt_val = solve_pinned_hypercut(edges_r4, 5, inside, outside)
        brute = min((cuts_r4[s], s) for s in range(32) if (s & inside) == inside and not (s & outside))
        self.assertTrue(opt_val == brute[0] and cuts_r4[opt_shore] == brute[0], "Lawler min-cut must match brute force.")

        # Simultaneous box-corner test: tight box certifies optimality; wide box catches regret.
        tight_box = {e: (w, w) for e, w in edges_r4.items()}
        box_ok = certify_box_optimality(tight_box, 5, inside, outside, opt_shore)
        self.assertTrue(box_ok.certified_optimal and box_ok.worst_case_regret == 0, "Exact box must certify optimum.")
        wide_box = {e: (Fraction(0), w * 3) for e, w in edges_r4.items()}
        box_wide = certify_box_optimality(wide_box, 5, inside, outside, opt_shore)
        self.assertTrue((not box_wide.certified_optimal) and box_wide.worst_case_regret > 0, "Wide box must report positive regret.")

        # Constructive zonotope certificate on the m = 3 free variables {1, 2, 3}.
        free_vars = [1, 2, 3]
        base_cut = cuts_r4[inside]
        h_norm = [
            Fraction(cuts_r4[inside | sum((1 << free_vars[j]) for j in range(3) if (s >> j) & 1)] - base_cut)
            for s in range(8)
        ]
        cand_local = sum((1 << j) for j in range(3) if (opt_shore >> free_vars[j]) & 1)
        cert = build_zonotope_certificate(h_norm, cand_local)
        c_vec, sparse_edges, verified_val = verify_zonotope_certificate(cert, lambda s: h_norm[s])
        self.assertTrue(verified_val == h_norm[cand_local], "Zonotope certificate optimum must match normalized min-cut.")
        self.assertTrue(len(sparse_edges) <= max(1, 2 * 3 - 4), "Sparse edge count must satisfy <= max(1, 2m - 4).")
        # Exhaustively verify Q(S) = c(S) + cut_G(S) <= h(S) on all 2^3 = 8 shores.
        for s in range(8):
            q_s = sum(c_vec[j] for j in range(3) if (s >> j) & 1) + hypergraph_cut(sparse_edges, s)
            self.assertTrue(q_s <= h_norm[s], f"Zonotope lower bound failed at shore {s}.")

        # Negative control: tamper with flow and confirm independent verifier rejects it.
        tampered = dict(cert)
        tampered["flow"] = [f + Fraction(1) for f in cert["flow"]]
        with self.assertRaises(ValueError):
            verify_zonotope_certificate(tampered, lambda s: h_norm[s])


    def test_joint_proxy_ridge(self) -> None:
        # chi_(1) and chi_(1) * Z occur in both the active and alias blocks.
        # Fitting those blocks separately to Y would subtract the signal twice.
        rows = np.array(list(product((-1.0, 1.0), repeat=3)))
        pilot = np.vstack([rows, rows[4:]])
        x, z = pilot[:, :2], pilot[:, 2]
        y = 0.2 * x[:, 0] * x[:, 1] + x[:, 1] * z
        ratio = 1.0 / (1.0 + 0.5 * x[:, 0])
        raw_weights = ratio**2
        sample_weights = raw_weights / raw_weights.mean()

        def design(table: np.ndarray) -> np.ndarray:
            _, x1, proxy = table.T
            return np.column_stack([x1, x1 * proxy, np.ones(len(x1)), proxy, x1, x1 * proxy])

        a = design(pilot)
        rhs = a.T @ (sample_weights * y)
        gram = a.T @ (sample_weights[:, None] * a) + np.eye(a.shape[1])
        coef = np.linalg.solve(gram, rhs)

        x_eval, z_eval = rows[:, :2], rows[:, 2]
        chi = x_eval.prod(axis=1)
        y_eval = 0.2 * chi + x_eval[:, 1] * z_eval
        expected_scores = chi * (y_eval - design(rows) @ coef)
        estimate = estimate_signed_cancellation(
            {(0,): RegimeData(x_eval, y_eval, z_eval)},
            target=(0, 1),
            aliases=[(0,)],
            outcome_bounds=(-2.0, 2.0),
            pilot_regimes={(0,): RegimeData(x, y, z, ratio, ratio_cap=2.0)},
            alias_candidate_terms=[(1,)],
        )
        self.assertAlmostEqual(estimate.coefficient, float(expected_scores.mean()), places=12)
        self.assertAlmostEqual(
            estimate.standard_error, float(expected_scores.std(ddof=1) / np.sqrt(len(rows))), places=12
        )


if __name__ == "__main__":
    unittest.main()
