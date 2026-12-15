import unittest
from pathlib import Path
from types import SimpleNamespace

from pilot.icml_privileged.s2.s2d_run_isruc import (
    CODE_FILES, TEST_MODULES, extraction_args, python_source_paths,
)
from pilot.icml_privileged.s2.s2d_run_isruc_fit import CODE_FILES as FIT_CODE_FILES


class ISRUCLaunchWrapperTests(unittest.TestCase):
    def test_extractor_receives_the_feature_namespace_as_output_root(self):
        values = SimpleNamespace(
            repo=Path("/official/CBraMod"), checkpoint=Path("/weights/cbramod.pth"),
            data_root=Path("/data/isruc"), split=Path("/split.json"),
            hash_manifest=Path("/hashes.json"), config=Path("/config.json"),
            output_root=Path("/runs/features-v1"), scope="train-validation",
            batch_size=16, max_batches=8, random_seed=20261214,
        )
        result = extraction_args(values)
        self.assertEqual(result.output_root, values.output_root)
        self.assertFalse(hasattr(result, "output"))

    def test_receipt_closure_includes_classical_pipeline_and_its_tests(self):
        self.assertIn("pilot/icml_privileged/s2/s2d_isruc_classical.py", CODE_FILES)
        self.assertIn("pilot/icml_privileged/s2/test_s2d_isruc_classical.py", CODE_FILES)
        self.assertIn("pilot.icml_privileged.s2.test_s2d_isruc_classical", TEST_MODULES)
        self.assertIn("pilot/icml_privileged/s2/s2d_reconcile_isruc_features.py", CODE_FILES)
        self.assertIn("pilot/icml_privileged/s2/S2D_ISRUC_CLASSIFICATION_CONFIG_V2.json", FIT_CODE_FILES)
        self.assertIn("pilot.icml_privileged.s2.test_s2d_reconcile_isruc_features", TEST_MODULES)

    def test_compile_gate_excludes_json_configuration_files(self):
        paths = python_source_paths(Path("/repo"))
        self.assertTrue(paths)
        self.assertTrue(all(path.suffix == ".py" for path in paths))
        self.assertIn(Path("/repo/pilot/icml_privileged/s2/s2d_run_isruc.py"), paths)


if __name__ == "__main__":
    unittest.main()
