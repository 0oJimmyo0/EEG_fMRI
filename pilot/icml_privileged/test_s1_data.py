"""Fail-closed S1 role-guard regression tests; synthetic scan names only."""

import unittest

from s1_data import covariance_namespace, evaluation_namespace, require_train_scans


class TrainOnlyGuardTests(unittest.TestCase):
    def setUp(self):
        self.train = ("subA-scan01", "subB-scan01")
        self.dev = ("subC-scan01",)
        self.test = ("subD-scan01",)

    def test_authorized_training_subset_is_accepted(self):
        self.assertEqual(require_train_scans((self.train[0],), self.train, self.dev, self.test),
                         (self.train[0],))

    def test_development_and_test_scans_are_rejected(self):
        for scan in (*self.dev, *self.test):
            with self.subTest(scan=scan), self.assertRaises(ValueError):
                require_train_scans((scan,), self.train, self.dev, self.test)

    def test_unknown_scan_is_rejected(self):
        with self.assertRaises(ValueError):
            require_train_scans(("subZ-scan01",), self.train, self.dev, self.test)

    def test_duplicates_and_empty_requests_are_rejected(self):
        for request in ((), (self.train[0], self.train[0])):
            with self.subTest(request=request), self.assertRaises(ValueError):
                require_train_scans(request, self.train, self.dev, self.test)

    def test_covariance_namespace_stays_under_versioned_private_root(self):
        config = {"existing_feature_families": {"families": {
            "covariance_logeuclidean": {"new_namespace":
                ".work/runs/s1-rq1-v1/covariance-v1-repair1"}}}}
        self.assertTrue(str(covariance_namespace("/tmp/project", config)).endswith(
            ".work/runs/s1-rq1-v1/covariance-v1-repair1"))
        for invalid in ("/tmp/out", "../outside", ".work/private"):
            config["existing_feature_families"]["families"][
                "covariance_logeuclidean"]["new_namespace"] = invalid
            with self.subTest(namespace=invalid), self.assertRaises(ValueError):
                covariance_namespace("/tmp/project", config)

    def test_evaluation_namespace_stays_under_versioned_private_root(self):
        config = {"execution": {"evaluation_output_namespace":
            ".work/runs/s1-rq1-v1/evaluation-v2"}}
        self.assertTrue(str(evaluation_namespace("/tmp/project", config)).endswith(
            ".work/runs/s1-rq1-v1/evaluation-v2"))
        for invalid in ("/tmp/out", "../outside", ".work/private"):
            config["execution"]["evaluation_output_namespace"] = invalid
            with self.subTest(namespace=invalid), self.assertRaises(ValueError):
                evaluation_namespace("/tmp/project", config)


if __name__ == "__main__":
    unittest.main(verbosity=2)
