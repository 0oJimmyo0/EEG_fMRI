import unittest
from types import SimpleNamespace

import numpy as np

from acmmm.qa.mm3a_spatial import observed_support_mask, transform_and_extract_450


class FakeImage:
    def __init__(self, array, spacing, origin=(0, 0, 0), direction=None):
        self._array = np.asarray(array)
        self.spacing = tuple(spacing)
        self.origin = tuple(origin)
        ndim = len(self.spacing)
        self.direction = np.eye(ndim) if direction is None else np.asarray(direction)
        self.shape = self._array.shape

    def numpy(self):
        return self._array


class Mm3aSpatialTests(unittest.TestCase):
    def setUp(self):
        self.n_time = 5
        bold = np.zeros((451, 1, 1, self.n_time), dtype=np.float32)
        schaefer = np.zeros((451, 1, 1), dtype=np.int16)
        tian = np.zeros((451, 1, 1), dtype=np.int16)
        for roi in range(1, 51):
            tian[roi - 1, 0, 0] = roi
            bold[roi - 1, 0, 0] = np.arange(self.n_time) + roi
        for roi in range(1, 401):
            idx = 50 + roi - 1
            schaefer[idx, 0, 0] = roi
            bold[idx, 0, 0] = np.arange(self.n_time) + 1000 + roi
        # One additional target-mask voxel belongs to Tian ROI 1 but is zero
        # across the run, representing zero-filled out-of-field background.
        tian[450, 0, 0] = 1
        self.source_reference = FakeImage(np.zeros((451, 1, 1)), (3, 3, 3))
        self.source_bold = FakeImage(bold, (3, 3, 3, 2.1), origin=(0, 0, 0, 0))
        self.target_reference = FakeImage(np.zeros((451, 1, 1)), (2, 2, 2))
        self.bold_target = FakeImage(bold, (2, 2, 2, 2.1), origin=(0, 0, 0, 0))
        self.schaefer_source = FakeImage(schaefer, (2, 2, 2))
        self.schaefer_target = FakeImage(schaefer, (2, 2, 2))
        self.tian_target = FakeImage(tian, (2, 2, 2))
        self.mask_target = FakeImage(np.ones((451, 1, 1), dtype=np.uint8), (2, 2, 2))
        self.calls = []

        def apply_transforms(**kwargs):
            self.calls.append(kwargs)
            if kwargs["moving"] is self.source_bold:
                return self.bold_target
            if kwargs["moving"] is self.schaefer_source:
                return self.schaefer_target
            raise AssertionError("unexpected moving image")

        self.ants = SimpleNamespace(apply_transforms=apply_transforms)

    def test_preserves_4d_time_axis_and_uses_source_justified_interpolation(self):
        result = transform_and_extract_450(
            self.ants, self.source_bold, self.source_reference,
            self.target_reference, "pinned-transform.h5", self.schaefer_source,
            self.tian_target, self.mask_target,
        )
        self.assertEqual(result.roi.shape, (450, self.n_time))
        self.assertEqual(result.transformed_bold.shape, (451, 1, 1, self.n_time))
        self.assertEqual(result.voxel_counts.shape, (450,))
        self.assertEqual(len(self.calls), 2)
        bold_call, label_call = self.calls
        self.assertEqual(bold_call["interpolator"], "linear")
        self.assertEqual(bold_call["imagetype"], 3)
        self.assertEqual(label_call["interpolator"], "genericLabel")
        self.assertEqual(bold_call["transformlist"], ["pinned-transform.h5"])
        np.testing.assert_array_equal(result.roi[:, 0], np.r_[np.arange(1, 51), np.arange(1001, 1401)])
        self.assertEqual(result.voxel_counts[0], 1)
        self.assertEqual(float(result.roi_coverage_fraction[0]), 0.5)

    def test_rejects_wrong_source_grid(self):
        wrong = FakeImage(np.zeros((450, 1, 1)), (3, 3, 3), origin=(1, 0, 0))
        with self.assertRaisesRegex(ValueError, "source BOLD grid"):
            transform_and_extract_450(
                self.ants, self.source_bold, wrong, self.target_reference,
                "pinned-transform.h5", self.schaefer_source,
                self.tian_target, self.mask_target,
            )

    def test_rejects_changed_time_axis_or_tr(self):
        wrong_bold = FakeImage(np.zeros((451, 1, 1, self.n_time - 1)), (3, 3, 3, 2.1))
        self.ants.apply_transforms = lambda **kwargs: self.bold_target
        with self.assertRaisesRegex(ValueError, "time axis"):
            transform_and_extract_450(
                self.ants, wrong_bold, self.source_reference, self.target_reference,
                "pinned-transform.h5", self.schaefer_source,
                self.tian_target, self.mask_target,
            )

    def test_rejects_incompatible_target_geometry(self):
        bad_tian = FakeImage(self.tian_target.numpy(), (2, 2, 2), origin=(1, 0, 0))
        with self.assertRaisesRegex(ValueError, "target geometry"):
            transform_and_extract_450(
                self.ants, self.source_bold, self.source_reference,
                self.target_reference, "pinned-transform.h5", self.schaefer_source,
                bad_tian, self.mask_target,
            )

    def test_observed_support_excludes_zero_filled_out_of_field_voxels(self):
        bold = np.ones((3, 2, 1, 4), dtype=np.float32)
        bold[0, 0, 0, :] = 0
        brain = np.ones((3, 2, 1), dtype=bool)
        support = observed_support_mask(bold, brain)
        self.assertFalse(support[0, 0, 0])
        self.assertTrue(support[1:, :, :].all())
        self.assertEqual(int(support.sum()), 5)

    def test_observed_support_fails_closed_on_empty_or_malformed_input(self):
        brain = np.ones((2, 2, 2), dtype=bool)
        with self.assertRaisesRegex(ValueError, "no observed voxels"):
            observed_support_mask(np.zeros((2, 2, 2, 3), dtype=np.float32), brain)
        with self.assertRaisesRegex(ValueError, "matching spatial axes"):
            observed_support_mask(np.ones((2, 2, 2, 3), dtype=np.float32), np.ones((2, 2, 1)))


if __name__ == "__main__":
    unittest.main()
