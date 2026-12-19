"""A1-Q Q1 exact discrete oracle tests and independent-replay import isolation."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

import numpy as np

from acmmm.paper_a import q1_independent_replay as replay
from acmmm.paper_a.q1_oracle_diagnostics import (
    EXACT_FIXTURES,
    FIXTURE_ORDER,
    distribution_from_p,
    evaluate_frozen_q1_criteria,
    exact_oracle_summary,
    exact_pid_oracle,
)


class TestQ1OracleDiagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.summaries = {
            name: exact_oracle_summary(EXACT_FIXTURES[name]) for name in FIXTURE_ORDER
        }

    def test_frozen_oracle_criteria_pass(self) -> None:
        criteria = evaluate_frozen_q1_criteria(self.summaries)
        self.assertFalse(criteria["all_oracle_criteria_passed"] is False)
        self.assertTrue(criteria["Q1_1_OR_AND_exact_oracle"]["passed"])
        self.assertTrue(criteria["Q1_2_XOR_noisy_XOR_exact_oracle"]["passed"])
        self.assertTrue(criteria["Q1_3_positive_PID_not_positive_oracle_advantage"]["passed"])
        self.assertTrue(criteria["Q1_4_oracle_identity_and_independence_prerequisite"]["passed"])

    def test_pid_and_risk_identities_and_positive_synergy_counterexample(self) -> None:
        for name in FIXTURE_ORDER:
            s = self.summaries[name]
            self.assertLessEqual(abs(s["pid"]["identity_error"]), 1e-12)
            self.assertLessEqual(abs(s["risk_nats"]["identity_error"]), 1e-12)
            pid_sum = (
                s["pid"]["R_bits"] + s["pid"]["U_cond0_bits"]
                + s["pid"]["U_cond1_bits"] + s["pid"]["S_bits"]
            )
            self.assertAlmostEqual(pid_sum, s["shannon"]["I_x1x2_y_bits"], places=12)
        # OR, AND, and additive-logit fixture have positive PID synergy yet zero oracle
        # non-additive predictive advantage (linearly separable / exactly additive logits).
        for name in ("OR", "AND", "ADDITIVE_LOGIT_SYNERGY_BETA4"):
            s = self.summaries[name]
            self.assertGreater(s["pid"]["S_bits"], 0.10)
            self.assertLessEqual(abs(s["risk_nats"]["I_nats"]), 1e-6)
        # XOR and noisy XOR have both positive PID synergy and positive oracle advantage.
        for name in ("XOR", "NOISY_XOR_0P1"):
            s = self.summaries[name]
            self.assertGreater(s["pid"]["S_bits"], 0.5)
            self.assertGreater(s["risk_nats"]["I_nats"], 0.35)

    def test_distribution_and_pid_coupling_constraints(self) -> None:
        for name in FIXTURE_ORDER:
            P = distribution_from_p(EXACT_FIXTURES[name])
            self.assertAlmostEqual(float(P.sum()), 1.0, places=12)
            pid = exact_pid_oracle(P)
            self.assertLessEqual(pid["pid"]["Q_marginal_x1y_max_abs_error"], 1e-12)
            self.assertLessEqual(pid["pid"]["Q_marginal_x2y_max_abs_error"], 1e-12)
            self.assertAlmostEqual(pid["pid"]["Q_sum"], 1.0, places=12)
        with self.assertRaises(ValueError):
            distribution_from_p([[0.0, 1.5], [0.0, 1.0]])

    def test_no_production_imports_in_q1_replay(self) -> None:
        src_path = Path(replay.__file__)
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        forbidden = (
            "acmmm",
            "q1_oracle_diagnostics",
            "q0_safeguards",
            "adapter",
            "models_v3p",
            "models_v2",
            "interventions",
        )
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        self.assertNotIn(bad, alias.name)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for bad in forbidden:
                    self.assertNotIn(bad, mod)


if __name__ == "__main__":
    unittest.main()
