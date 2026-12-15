"""Regression tests for MM-5A temporal-token preservation and readout contract."""

from __future__ import annotations

import unittest
import numpy as np

from acmmm.qa.mm5a_token_contract import (
    cbramod_temporal_readout,
    swift_temporal_readout,
    validate_cbramod_unpooled,
    validate_swift_unpooled,
)


class MM5ATokenContractTests(unittest.TestCase):
    def test_unpooled_shape_validation_and_readouts(self) -> None:
        rng = np.random.default_rng(2026)
        cb = rng.standard_normal((4, 19, 30, 200)).astype(np.float32)
        sw = rng.standard_normal((4, 288, 2, 2, 2, 20)).astype(np.float32)

        self.assertEqual(validate_cbramod_unpooled(cb).shape, (4, 19, 30, 200))
        self.assertEqual(validate_swift_unpooled(sw).shape, (4, 288, 2, 2, 2, 20))

        self.assertEqual(cbramod_temporal_readout(cb, "global_avg").shape, (4, 200))
        self.assertEqual(cbramod_temporal_readout(cb, "ordered_bins").shape, (4, 600))
        self.assertEqual(cbramod_temporal_readout(cb, "hrf_or_task_weighted").shape, (4, 200))
        self.assertEqual(cbramod_temporal_readout(cb, "hamming_control").shape, (4, 200))

        self.assertEqual(swift_temporal_readout(sw, "global_avg").shape, (4, 288))
        self.assertEqual(swift_temporal_readout(sw, "ordered_bins").shape, (4, 1152))
        self.assertEqual(swift_temporal_readout(sw, "hrf_or_task_weighted", tr_s=0.8).shape, (4, 288))
        self.assertEqual(swift_temporal_readout(sw, "hamming_control").shape, (4, 288))

        # Global avg and ordered/weighted readouts must differ when temporal structure varies
        self.assertFalse(
            np.allclose(
                swift_temporal_readout(sw, "global_avg"),
                swift_temporal_readout(sw, "hrf_or_task_weighted", tr_s=0.8),
            )
        )

    def test_rejects_globally_pooled_or_nonfinite_inputs(self) -> None:
        with self.assertRaises(ValueError):
            validate_cbramod_unpooled(np.zeros((4, 200), dtype=np.float32))
        with self.assertRaises(ValueError):
            validate_swift_unpooled(np.zeros((4, 288), dtype=np.float32))
        bad = np.zeros((2, 19, 30, 200), dtype=np.float32)
        bad[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            validate_cbramod_unpooled(bad)


if __name__ == "__main__":
    unittest.main()
