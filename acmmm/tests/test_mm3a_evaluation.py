import unittest

import numpy as np

from acmmm.qa.mm3a_evaluation import (
    bidirectional_mrr,
    cyclic_shift_cka_null,
    linear_cka,
    random_ranking_mrr_chance,
    require_disjoint_roles,
    require_exact_identity,
    require_matched_candidate_ids,
)


class MM3AEvaluationTests(unittest.TestCase):
    def test_exact_cache_identity_fails_closed(self):
        require_exact_identity({"source": "a", "seed": 3}, {"source": "a", "seed": 3}, label="cache")
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            require_exact_identity({"source": "a"}, {"source": "b"}, label="cache")

    def test_participant_roles_must_be_disjoint(self):
        require_disjoint_roles(["dev-a"], ["dev-b"])
        with self.assertRaisesRegex(ValueError, "role leakage"):
            require_disjoint_roles(["dev-a"], ["dev-a"])

    def test_c0_c5_candidate_ids_must_match_and_meet_floor(self):
        ids = tuple(f"c{i}" for i in range(8))
        self.assertEqual(require_matched_candidate_ids(ids, ids), ids)
        with self.assertRaisesRegex(ValueError, "not matched"):
            require_matched_candidate_ids(ids, ids[:-1] + ("other",))
        with self.assertRaisesRegex(ValueError, "minimum size"):
            require_matched_candidate_ids(ids[:7], ids[:7])

    def test_linear_cka_is_similarity_of_paired_geometry(self):
        rng = np.random.default_rng(104)
        x = rng.normal(size=(9, 12))
        q, _ = np.linalg.qr(rng.normal(size=(12, 12)))
        y = x @ q
        self.assertAlmostEqual(linear_cka(x, y), 1.0, places=12)
        null = cyclic_shift_cka_null(x, y)
        self.assertEqual(len(null), 8)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in null))
        with self.assertRaisesRegex(ValueError, "degenerate"):
            linear_cka(np.ones((8, 3)), np.ones((8, 2)))

    def test_mrr_uses_diagonal_matches_and_reports_two_directions(self):
        scores = np.eye(4, dtype=float)
        result = bidirectional_mrr(scores)
        self.assertEqual(result["bidirectional_mrr"], 1.0)
        self.assertEqual(result["query_to_gallery_mrr"], 1.0)
        self.assertEqual(result["gallery_to_query_mrr"], 1.0)
        self.assertAlmostEqual(random_ranking_mrr_chance(4), sum(1 / k for k in range(1, 5)) / 4)
        tied = np.ones((2, 2))
        self.assertEqual(bidirectional_mrr(tied)["bidirectional_mrr"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
