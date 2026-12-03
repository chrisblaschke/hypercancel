"""Small synthetic examples for each stage."""
import unittest

import numpy as np

from hypercancel import (
    RegimeData,
    all_cuts_table,
    audit_two_receiver_table,
    build_zonotope_certificate,
    certify_box_optimality,
    estimate_signed_cancellation,
    order2_similarity,
    plan_round2_adaptive_risk,
    propagate_hyperedge_scores,
    select_basis_panel,
    solve_pinned_hypercut,
    verify_zonotope_certificate,
)


class Demo(unittest.TestCase):
    def test_0_routed_switch(self):
        n = 6
        counts = np.ones((n, 2, n, n), dtype=int)
        for a in range(n):
            counts[a, 0, a, 0] += 1000
            counts[a, 1, 0, a] += 1000
        audit = audit_two_receiver_table(counts, n_bootstrap=50, seed=0)
        self.assertTrue(audit.violated)
        print(f"Stage 0: reach-cap statistic {audit.statistic:.3f} > {audit.threshold:.0f}")

    def test_1_two_round_screening(self):
        rng = np.random.default_rng(1)
        profiles = np.repeat(np.eye(2), 4, axis=0) + 0.03 * rng.normal(size=(8, 2))
        candidates = np.arange(len(profiles))
        panel = select_basis_panel(order2_similarity(profiles, profiles), budget=2)
        remaining = np.setdiff1d(candidates, panel)

        # One query pair; only the panel partners have measured outcomes.
        measured = np.where(panel < 4, -0.6, 0.4)
        features = propagate_hyperedge_scores(
            np.zeros(len(panel), dtype=int), np.arange(len(panel)), measured,
            np.zeros(len(remaining), dtype=int), np.arange(len(remaining)),
            order2_similarity(profiles[panel], profiles[remaining]),
            n_queries=1, n_source_nodes=len(panel),
        )
        plan = plan_round2_adaptive_risk(
            candidates, panel,
            {node: features[i, :1] for i, node in enumerate(remaining)},
            round2_budget=2, hit_threshold=-0.2,
        )
        self.assertEqual(set(panel < 4), {False, True})
        self.assertTrue(set(plan.round2_nodes).isdisjoint(panel))
        self.assertTrue(np.all(plan.round2_nodes < 4))
        print(f"Stage 1: panel {panel.tolist()}, round 2 {plan.round2_nodes.tolist()}")

    def test_2_signed_cancellation(self):
        rng = np.random.default_rng(2)
        target = (0, 1, 2)
        keys = [(), (0,), (1,), (2,)]
        aliases = [(0, 1), (0, 2), (1, 2)]
        truth = 0.25

        def draw(key, n):
            x = rng.choice([-1.0, 1.0], size=(n, 3))
            workload = x[:, 0] * x[:, 1]
            z = np.where(rng.random(n) < 0.8, workload, 0.0)
            if key:
                x[:, key[0]] = rng.choice([-1.0, 1.0], size=n)
            y = truth * x.prod(axis=1) - 0.75 * workload * x[:, 2] + 0.5 * workload
            return RegimeData(x, y, z)

        pilot = {key: draw(key, 1500) for key in keys}
        evaluation = {key: draw(key, 6000) for key in keys}
        bounds = (-1.5, 1.5)
        raw = estimate_signed_cancellation(evaluation, target, aliases, outcome_bounds=bounds)
        fit = estimate_signed_cancellation(
            evaluation, target, aliases, outcome_bounds=bounds, pilot_regimes=pilot,
        )
        self.assertLess(raw.regime_moments[()], 0)
        self.assertLess(abs(fit.coefficient - truth), 0.04)
        self.assertLess(fit.standard_error, raw.standard_error)
        print(f"Stage 2: passive {raw.regime_moments[()]:.3f}, signed {fit.coefficient:.3f}, truth {truth}")

    def test_3_pinned_cut(self):
        edges = {0b0011: 3, 0b0110: 2, 0b1110: 4, 0b1001: 1}
        inside, outside = 0b0001, 0b1000
        shore, cost = solve_pinned_hypercut(edges, 4, inside, outside)
        box = {edge: (w, w + 1) for edge, w in edges.items()}
        result = certify_box_optimality(box, 4, inside, outside, shore)
        self.assertEqual(cost, 4)
        self.assertTrue(result.certified_optimal)

        # Remove the pinned vertices and normalize by the cost at the empty free shore.
        cuts = all_cuts_table(edges, 4)
        table = [cuts[inside | (s << 1)] - cuts[inside] for s in range(4)]
        certificate = build_zonotope_certificate(table, shore >> 1)
        _, _, optimum = verify_zonotope_certificate(certificate, table.__getitem__)
        self.assertEqual(optimum + cuts[inside], cost)
        print(f"Stage 3: pinned cut cost {cost}, box regret {result.worst_case_regret}")


if __name__ == "__main__":
    unittest.main()
