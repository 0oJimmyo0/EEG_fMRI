import unittest

import numpy as np

from acmmm.qa.mm3a_cache import (
    validate_artifact_bytes,
    validate_cache_identity,
    validate_candidate_arrays,
)


class MM3ACacheTests(unittest.TestCase):
    def test_exact_development_identity_passes(self):
        identity = {
            "role": "DEV-0", "reserved_access": "DENIED", "candidate_sha": "abc",
            "checkpoint_sha": "def",
        }
        validate_cache_identity(
            identity, expected={"candidate_sha": "abc", "checkpoint_sha": "def"}
        )

    def test_reserved_or_confirmation_role_fails_closed(self):
        with self.assertRaises(ValueError):
            validate_cache_identity(
                {"role": "CONFIRM-1", "reserved_access": "DENIED"}, expected={}
            )
        with self.assertRaises(ValueError):
            validate_cache_identity(
                {"role": "DEV-0", "reserved_access": "OPEN"}, expected={}
            )

    def test_checkpoint_or_candidate_mismatch_fails(self):
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            validate_cache_identity(
                {"role": "DEV-1", "reserved_access": "DENIED", "checkpoint_sha": "wrong"},
                expected={"checkpoint_sha": "expected"},
            )

    def test_c0_c5_candidate_order_and_features_pass(self):
        ids = np.arange(8)
        arrays = {
            "C0_candidate_indices": ids,
            "C5_candidate_indices": ids.copy(),
            "C0_cbramod": np.arange(24, dtype=np.float32).reshape(8, 3),
            "C5_cbramod": np.arange(24, dtype=np.float32).reshape(8, 3) + 1,
        }
        self.assertEqual(
            validate_candidate_arrays(
                arrays, expected_candidates=ids, required_features=("cbramod",)
            ), tuple(range(8))
        )

    def test_mismatched_or_invalid_candidates_fail(self):
        arrays = {
            "C0_candidate_indices": np.arange(8),
            "C5_candidate_indices": np.arange(1, 9),
            "C0_x": np.ones((8, 2)), "C5_x": np.ones((8, 2)),
        }
        with self.assertRaisesRegex(ValueError, "identity/order"):
            validate_candidate_arrays(arrays, expected_candidates=range(8))
        arrays["C5_candidate_indices"] = np.arange(8)
        arrays["C0_x"][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            validate_candidate_arrays(arrays, expected_candidates=range(8), required_features=("x",))

    def test_small_gallery_and_bad_digest_fail(self):
        with self.assertRaisesRegex(ValueError, "below its floor"):
            validate_candidate_arrays(
                {"C0_candidate_indices": np.arange(7), "C5_candidate_indices": np.arange(7)},
                expected_candidates=range(7),
            )
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            validate_artifact_bytes(b"data", "0" * 64, 4)


if __name__ == "__main__":
    unittest.main()
