"""P5-B0-Q post-extraction CPU parity driver.

The GPU extraction module (`p5b0q_qualification.py`) is left byte-identical to
the version whose hash is recorded in the fresh-extraction receipt.  This thin
driver fixes the nested frozen-config key lookup used only by the CPU
historical-cache loader and invokes the unchanged feature/prediction parity
logic for post-extraction verification.  It never opens locked-test or
development data and never scores scientific outcomes.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import json
from pathlib import Path
import sys

import numpy as np

P5_DIR = Path(__file__).resolve().parent
if str(P5_DIR) not in sys.path:
    sys.path.insert(0, str(P5_DIR))

import p5b0q_qualification as qual


def _load_historical_cbramod_fixed(sid: str, p0: dict, freeze: dict) -> np.ndarray:
    manifest_bindings = freeze["historical_feature_audit"]["historical_cbramod_manifest"]
    if qual.sha256_file(qual.P0_FEATURE_VERIFICATION_PATH) != manifest_bindings["p0_feature_verification_sha256"]:
        raise PermissionError("P0 feature-verification manifest hash mismatch")
    fv = qual.read_json(qual.P0_FEATURE_VERIFICATION_PATH)
    if qual.sha256_file(qual.P0_RETRY_MANIFEST_PATH) != manifest_bindings["p0_retry_manifest_sha256"]:
        raise PermissionError("P0 CBraMod retry manifest hash mismatch")
    if qual.sha256_file(qual.HIST_PRETRAINED_MANIFEST_PATH) != manifest_bindings["historical_upstream_manifest_sha256"]:
        raise PermissionError("historical CBraMod upstream manifest hash mismatch")
    pre = qual.read_json(qual.HIST_PRETRAINED_MANIFEST_PATH)
    p0_fs = str((qual.WORKTREE / "pilot/p0").resolve())
    if p0_fs not in sys.path:
        sys.path.insert(0, p0_fs)
    from feature_registry import resolve_cbramod_feature
    path, entry = resolve_cbramod_feature(
        sid, "frozen_cbramod_ridge", pre["runs"], {}, {}, fv["new_records"],
        qual.ROOT / ".work/runs/unebolt-pilot/cbramod-upstream",
        qual.ROOT / ".work/runs/cbramod-pilot",
        qual.ROOT / ".work/runs/primary-cohort-p0/cbramod-missing-retry1",
    )
    ctx_path, ctx_sha = qual._verify_context_cache(sid, p0)
    if entry.get("source_context_sha256") != ctx_sha:
        raise PermissionError("historical CBraMod source context provenance mismatch")
    if not path.is_file() or path.is_symlink() or qual.sha256_file(path) != entry["sha256"]:
        raise PermissionError("historical CBraMod feature hash mismatch")
    with np.load(path, allow_pickle=False) as z:
        features = np.asarray(z["features"])
        frames = np.asarray(z["frames"])
        triggers = np.asarray(z["triggers"])
    with np.load(ctx_path, allow_pickle=False) as z:
        if not (np.array_equal(frames, z["frames"]) and np.array_equal(triggers, z["trigger_samples"])):
            raise PermissionError("historical CBraMod frame/trigger alignment mismatch")
    if features.shape != (567, 800) or features.dtype != np.float32 or not np.isfinite(features).all():
        raise PermissionError("historical CBraMod shape/dtype/finiteness invalid")
    return np.ascontiguousarray(features, dtype=np.float32)


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in ("feature_parity", "prediction_parity"):
        raise SystemExit("usage: p5b0q_parity.py feature_parity|prediction_parity")
    qual._load_historical_cbramod = _load_historical_cbramod_fixed
    if sys.argv[1] == "feature_parity":
        receipt = qual.run_feature_parity()
        print(json.dumps({
            "stage": "feature_parity",
            "status": receipt["status"],
            "all_pass": receipt["all_pass"],
        }, sort_keys=True))
    else:
        receipt = qual.run_prediction_parity()
        print(json.dumps({
            "stage": "prediction_parity",
            "status": receipt["status"],
            "all_pass": receipt["all_pass"],
            "artifact_count": receipt["aggregate"]["artifact_count"],
        }, sort_keys=True))


if __name__ == "__main__":
    main()
