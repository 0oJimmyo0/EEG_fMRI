import json
import tempfile
import unittest
from pathlib import Path
import core


class ReceiptGateTests(unittest.TestCase):
    def setUp(self):
        audit_dir = core.ROOT / ".work/audit"
        audit_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.temp = tempfile.TemporaryDirectory(dir=audit_dir)
        self.root = Path(self.temp.name)
        (self.root / "input.txt").write_text("v1")
        self.relative = str((self.root / "input.txt").relative_to(core.ROOT))
        self.log = audit_dir / "fixture-test.log"
        self.log.write_text("checks passed\n")
        self.receipt = self.root / "receipt.json"

    def tearDown(self):
        self.log.unlink(missing_ok=True)
        self.temp.cleanup()

    def make_receipt(self, status="PASS"):
        hashes = core.hash_inputs([self.relative])
        data = {"schema": core.SCHEMA, "scope": "fixture", "status": status,
                "command_return_code": 0 if status == "PASS" else 1,
                "inputs_sha256": hashes, "input_closure_sha256": core.canonical_hash(hashes),
                "log_sha256": core.sha256(self.log)}
        self.receipt.write_text(json.dumps(data))

    def test_valid_receipt_passes(self):
        self.make_receipt()
        self.assertEqual(core.require_receipt("fixture", [self.relative], self.receipt)["status"], "PASS")

    def test_failed_receipt_is_rejected(self):
        self.make_receipt("FAIL")
        with self.assertRaisesRegex(RuntimeError, "did not pass"):
            core.require_receipt("fixture", [self.relative], self.receipt)

    def test_stale_transitive_input_is_rejected(self):
        self.make_receipt()
        (self.root / "input.txt").write_text("v2")
        with self.assertRaisesRegex(RuntimeError, "stale"):
            core.require_receipt("fixture", [self.relative], self.receipt)

    def test_missing_input_and_scope_escape_are_rejected(self):
        with self.assertRaises(FileNotFoundError):
            core.hash_inputs([self.relative + ".missing"])
        with self.assertRaises(ValueError):
            core.hash_inputs(["../outside"])


if __name__ == "__main__":
    unittest.main()
