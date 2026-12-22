#!/usr/bin/env python3
"""PB-N6D unit checks: oracle candidate losses parity and deterministic controls smoke."""
from __future__ import annotations
import json, os, sys, time, unittest
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
for rel in ("../pbn6a", "../pbn6c"):
    p = os.path.abspath(os.path.join(HERE, rel))
    if p not in sys.path: sys.path.insert(0, p)
from pbn6_core import *  # noqa: E402,F401,F403
from pbn3c_model import TemporalBackbone  # noqa: E402
from pbn4_core import candidate_losses_for_blocks  # noqa: E402
from historical_controls import oracle_candidate_losses_block  # noqa: E402

METRICS = {"oracle_ce_max_abs_diff": 0.0}


class T(unittest.TestCase):
    def test_oracle_candidate_losses_match_frozen_candidates(self):
        torch.use_deterministic_algorithms(True); torch.set_num_threads(4)
        torch.manual_seed(62041); model = TemporalBackbone().eval(); dev = torch.device("cpu")
        rng = np.random.default_rng(62041)
        for K in (2, 3, 4, 5):
            ib = rng.standard_normal((K, 600)).astype(np.float32) * 0.2
            vb = rng.standard_normal((K, 2048)).astype(np.float32) * 0.2
            labels = rng.integers(0, 19, size=K).astype(np.int64)
            hb = rng.standard_normal((1, 128)).astype(np.float32) * 0.1
            hidden = torch.as_tensor(hb, dtype=torch.float32).view(1, 1, 128)
            for prev in (0, 4, 10):
                got = oracle_candidate_losses_block(model, ib, vb, hidden, prev, labels, K, dev)
                ref = candidate_losses_for_blocks(model, ib[None], vb[None], hb, np.array([prev], dtype=np.int64),
                                                  labels[None], K)[0]
                md = float(np.max(np.abs(got - ref)))
                METRICS["oracle_ce_max_abs_diff"] = max(METRICS["oracle_ce_max_abs_diff"], md)
                self.assertLessEqual(md, 1e-6, f"K={K} prev={prev} md={md}")
                # earliest argmin tie rule deterministic and in range
                self.assertEqual(earliest_argmin(got), int(np.argmin(got)))
                self.assertTrue(0 <= earliest_argmin(got) < K)



def main():
    t0 = time.time(); c0 = time.process_time()
    res = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(T))
    rec = {"schema": "cmj-pbn6d-unit-tests-receipt-v1",
           "status": "PASSED" if res.wasSuccessful() else "FAILED",
           "tests_run": int(res.testsRun), "tests_passed": int(res.testsRun - len(res.failures) - len(res.errors)),
           "tests_failed": int(len(res.failures) + len(res.errors)), "max_errors": METRICS,
           "tolerances": {"oracle_candidate_ce_atol": 1e-6},
           "wall_seconds": time.time() - t0, "process_cpu_seconds": time.process_time() - c0}
    out = os.path.join(HERE, "CMJ_PBN6D_UNIT_TESTS_RECEIPT.json")
    with open(out, "w") as f: json.dump(rec, f, indent=2); f.write("\n")
    print("N6D_TESTS", rec["status"], rec["tests_passed"], "/", rec["tests_run"], METRICS)
    if not res.wasSuccessful(): raise SystemExit(1)


if __name__ == "__main__":
    main()
