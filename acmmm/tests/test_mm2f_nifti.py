import unittest

import nibabel as nib
import numpy as np

from acmmm.qa.mm2f_nifti import (
    require_consistent_forms,
    require_finite,
    require_same_voxel_grid,
    spatial_metadata,
    world_bounds,
)


class Mm2fNiftiTests(unittest.TestCase):
    def setUp(self):
        self.affine = np.array(
            [[-2.0, 0.0, 0.0, 90.0],
             [0.0, 2.0, 0.0, -126.0],
             [0.0, 0.0, 2.0, -72.0],
             [0.0, 0.0, 0.0, 1.0]], dtype=float
        )
        self.image = nib.Nifti1Image(np.ones((3, 4, 5, 2), dtype=np.float32), self.affine)
        self.image.header.set_xyzt_units("mm", "sec")
        self.image.header.set_zooms((2.0, 2.0, 2.0, 2.1))
        self.image.set_qform(self.affine, code=1)
        self.image.set_sform(self.affine, code=1)

    def test_metadata_reports_geometry_and_time_units(self):
        result = spatial_metadata(self.image)
        self.assertEqual(result["shape"], (3, 4, 5, 2))
        self.assertEqual(result["spatial_units"], "mm")
        self.assertEqual(result["temporal_units"], "sec")
        self.assertEqual(result["orientation"], ("L", "A", "S"))
        self.assertEqual(result["sform_code"], 1)

    def test_same_grid_requires_shape_and_affine(self):
        ref = nib.Nifti1Image(np.zeros((3, 4, 5), dtype=np.uint8), self.affine)
        require_same_voxel_grid(self.image, ref)
        shifted = self.affine.copy()
        shifted[0, 3] += 1.0
        other = nib.Nifti1Image(np.zeros((3, 4, 5), dtype=np.uint8), shifted)
        with self.assertRaisesRegex(ValueError, "affines differ"):
            require_same_voxel_grid(self.image, other)
        wrong_shape = nib.Nifti1Image(np.zeros((4, 4, 5), dtype=np.uint8), self.affine)
        with self.assertRaisesRegex(ValueError, "dimensions differ"):
            require_same_voxel_grid(self.image, wrong_shape)

    def test_qform_sform_disagreement_fails_closed(self):
        self.image.set_sform(self.affine + np.diag([1.0, 0.0, 0.0, 0.0]), code=1)
        with self.assertRaisesRegex(ValueError, "matrices differ"):
            require_consistent_forms(self.image)

    def test_finite_statistics_reject_nan_and_report_constant(self):
        stats = require_finite(np.ones((2, 3), dtype=np.float32))
        self.assertTrue(stats["constant"])
        self.assertEqual(stats["count"], 6)
        with self.assertRaisesRegex(ValueError, "nonfinite values: 1"):
            require_finite(np.array([1.0, np.nan]))
        with self.assertRaisesRegex(ValueError, "empty image"):
            require_finite(np.array([]))

    def test_world_bounds_use_voxel_centers(self):
        self.assertEqual(world_bounds(self.image), ((86.0, 90.0), (-126.0, -120.0), (-72.0, -64.0)))


if __name__ == "__main__":
    unittest.main()
