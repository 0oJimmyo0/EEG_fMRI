import unittest

import numpy as np

from acmmm.qa.mm2f_roi import extract_ordered_450


class Mm2fRoiTests(unittest.TestCase):
    def setUp(self):
        self.bold = np.zeros((450, 1, 1, 3), dtype=np.float32)
        self.schaefer = np.zeros((450, 1, 1), dtype=np.int16)
        self.tian = np.zeros((450, 1, 1), dtype=np.int16)
        for roi in range(1, 51):
            self.tian[roi - 1, 0, 0] = roi
            self.bold[roi - 1, 0, 0] = (roi, roi + 1, roi + 2)
        for roi in range(1, 401):
            voxel = 50 + roi - 1
            self.schaefer[voxel, 0, 0] = roi
            self.bold[voxel, 0, 0] = (1000 + roi, 1001 + roi, 1002 + roi)

    def test_extracts_tian_then_schaefer_in_exact_order(self):
        result, counts = extract_ordered_450(self.bold, self.schaefer, self.tian)
        self.assertEqual(result.shape, (450, 3))
        np.testing.assert_array_equal(result[:50, 0], np.arange(1, 51))
        np.testing.assert_array_equal(result[50:, 0], np.arange(1001, 1401))
        self.assertEqual(len(counts), 450)
        self.assertTrue(np.all(counts == 1))

    def test_missing_region_fails_closed(self):
        broken = self.tian.copy()
        broken[0, 0, 0] = 0
        with self.assertRaisesRegex(ValueError, "missing labels"):
            extract_ordered_450(self.bold, self.schaefer, broken)

    def test_overlapping_memberships_are_kept_independent(self):
        sch = self.schaefer.copy()
        sch[0, 0, 0] = 1
        result, counts = extract_ordered_450(self.bold, sch, self.tian)
        self.assertEqual(counts[0], 1)
        self.assertEqual(counts[50], 2)
        self.assertEqual(result[0, 0], 1.0)
        self.assertEqual(result[50, 0], 501.0)

    def test_brain_mask_is_validated_and_applied(self):
        mask = np.ones((450, 1, 1), dtype=np.uint8)
        mask[0, 0, 0] = 0
        with self.assertRaisesRegex(ValueError, "empty in-mask parcel"):
            extract_ordered_450(self.bold, self.schaefer, self.tian, brain_mask=mask)
        wrong_shape = np.ones((450, 1, 2), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "brain mask and atlas"):
            extract_ordered_450(self.bold, self.schaefer, self.tian, brain_mask=wrong_shape)
        invalid = mask.astype(np.float32)
        invalid[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite binary"):
            extract_ordered_450(self.bold, self.schaefer, self.tian, brain_mask=invalid)

    def test_nonfinite_and_constant_regions_fail_closed(self):
        broken = self.bold.copy()
        broken[0, 0, 0, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            extract_ordered_450(broken, self.schaefer, self.tian)
        constant = self.bold.copy()
        constant[0, 0, 0, :] = 7
        with self.assertRaisesRegex(ValueError, "constant time series"):
            extract_ordered_450(constant, self.schaefer, self.tian)

    def test_shape_and_label_contracts_are_enforced(self):
        with self.assertRaisesRegex(ValueError, "3-D label volume"):
            extract_ordered_450(self.bold, self.schaefer[..., None], self.tian)
        sch = self.schaefer.copy()
        sch[50, 0, 0] = 401
        with self.assertRaisesRegex(ValueError, "unexpected labels"):
            extract_ordered_450(self.bold, sch, self.tian)


if __name__ == "__main__":
    unittest.main()
