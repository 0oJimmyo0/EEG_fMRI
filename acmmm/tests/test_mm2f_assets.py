import hashlib
import unittest
from copy import deepcopy
from pathlib import Path

from acmmm.qa.mm2f_assets import (
    git_blob_sha1,
    validate_manifest,
    verify_asset_bytes,
)


class Mm2fAssetManifestTests(unittest.TestCase):
    def setUp(self):
        self.manifest = {
            "schema": "acmmm-mm2f-spatial-assets-v1",
            "status": "FROZEN_ALLOWLIST_PENDING_FRESH_RECEIPT",
            "total_expected_bytes": 3,
            "assets": [
                {
                    "id": "A1",
                    "url": "https://raw.githubusercontent.com/org/repo/rev/a.nii.gz",
                    "bytes": 1,
                    "provider_identity": {
                        "type": "git_blob_sha1",
                        "value": git_blob_sha1(b"a"),
                    },
                },
                {
                    "id": "A2",
                    "url": "https://templateflow.s3.amazonaws.com/path/b.nii.gz",
                    "bytes": 2,
                    "provider_identity": {
                        "type": "s3_etag_md5",
                        "value": hashlib.md5(b"bc").hexdigest(),
                    },
                },
            ],
        }

    def test_accepts_exact_test_allowlist(self):
        self.assertEqual(validate_manifest(self.manifest, expected_ids={"A1", "A2"}), 3)

    def test_rejects_added_asset(self):
        altered = deepcopy(self.manifest)
        altered["assets"].append(deepcopy(altered["assets"][0]))
        with self.assertRaises(ValueError):
            validate_manifest(altered, expected_ids={"A1", "A2"})

    def test_rejects_total_byte_mismatch(self):
        altered = deepcopy(self.manifest)
        altered["total_expected_bytes"] = 4
        with self.assertRaises(ValueError):
            validate_manifest(altered, expected_ids={"A1", "A2"})

    def test_rejects_unapproved_host(self):
        altered = deepcopy(self.manifest)
        altered["assets"][0]["url"] = "https://example.org/a.nii.gz"
        with self.assertRaises(ValueError):
            validate_manifest(altered, expected_ids={"A1", "A2"})

    def test_checks_git_blob_identity(self):
        self.assertEqual(verify_asset_bytes(self.manifest["assets"][0], b"a"), hashlib.sha256(b"a").hexdigest())
        with self.assertRaises(ValueError):
            verify_asset_bytes(self.manifest["assets"][0], b"x")

    def test_checks_s3_etag_identity(self):
        self.assertEqual(verify_asset_bytes(self.manifest["assets"][1], b"bc"), hashlib.sha256(b"bc").hexdigest())
        with self.assertRaises(ValueError):
            verify_asset_bytes(self.manifest["assets"][1], b"bd")


if __name__ == "__main__":
    unittest.main()
