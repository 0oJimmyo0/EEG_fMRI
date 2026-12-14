"""Extract authorized S1 covariance features through the audited EEG pipeline."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from covariance import extract_covariance_batch
from s1_data import (
    find_project_root,
    load_and_verify_preflight,
    require_s1_receipt,
    require_train_scans,
    sha256_file,
    s1_code_hashes,
    covariance_namespace,
    verify_runtime,
)


TIME_BUDGET_SECONDS = 4 * 60 * 60
OUTPUT_BUDGET_BYTES = 2 * 1024**3


def configure_upstream_import_path(project_root):
    """Resolve the original Stage C/D flat modules before broad ``pilot`` paths.

    The upstream feature module imports several sibling scripts by flat module
    names (notably ``audit``). Putting ``pilot`` first resolves that name to
    the unrelated ``pilot/audit`` package and breaks the production pipeline.
    """
    root = Path(project_root).resolve()
    ordered = [
        root / "pilot/stage_c",
        root / "pilot/stage_d",
        root / "pilot/icme",
        root / "pilot",
        root / "pilot/p0",
    ]
    for path in reversed(ordered):
        value = str(path)
        while value in sys.path:
            sys.path.remove(value)
        sys.path.insert(0, value)
    if "audit" in sys.modules:
        origin = Path(getattr(sys.modules["audit"], "__file__", "")).resolve()
        if origin != (root / "pilot/stage_c/audit.py").resolve():
            raise ImportError("Conflicting flat 'audit' module was imported before S1 setup")


def tree_bytes(path):
    return sum(item.stat().st_size for item in Path(path).rglob("*") if item.is_file())


def validate_smoke_manifest(smoke, configuration_sha256):
    if (smoke.get("status") != "passed"
            or smoke.get("configuration_sha256") != configuration_sha256
            or smoke.get("feature_shape_per_scan") != [567, 1404]):
        raise ValueError("Smoke output does not match the current S1 configuration")
    return True


def run(mode):
    worktree = Path(__file__).resolve().parents[2]
    root = find_project_root()
    require_s1_receipt(worktree, root)
    state = load_and_verify_preflight(worktree, root, verify_source_hashes=True)
    runtime = verify_runtime(root)

    try:
        import threadpoolctl
    except ImportError as exc:
        raise RuntimeError("threadpoolctl is required for the eight-core CPU cap") from exc

    from threadpoolctl import threadpool_limits

    threadpool_limits(limits=runtime["slurm_cpus_per_task"])
    configure_upstream_import_path(root)
    from extract import read_run, verify_inputs
    from extract_frozen import epochs, preprocess

    output_root = covariance_namespace(root, state["config"])
    smoke_dir = output_root / "smoke"
    feature_dir = output_root / "features"
    output_dir = smoke_dir if mode == "smoke" else feature_dir
    if mode not in ("smoke", "full"):
        raise ValueError("Mode must be smoke or full")
    if output_dir.exists():
        raise FileExistsError("Refusing to overwrite an existing S1 covariance namespace")
    if mode == "full":
        smoke_manifest_path = smoke_dir / "manifest.json"
        if not smoke_manifest_path.is_file():
            raise FileNotFoundError("A verified single-scan smoke run is required first")
        smoke = json.loads(smoke_manifest_path.read_text())
        validate_smoke_manifest(
            smoke, sha256_file(worktree / "pilot/icml_privileged/S1_CONFIG_V1.json"))
    output_dir.mkdir(parents=True, mode=0o700, exist_ok=False)

    if "NEUROBOLT_DATA" not in os.environ:
        raise RuntimeError("NEUROBOLT_DATA is not configured in the local profile")
    data_root = Path(os.environ["NEUROBOLT_DATA"])
    source_manifest = json.loads((root / ".work/data/neurobolt-release.json").read_text())
    release_files = {entry["rfilename"]: entry for entry in source_manifest["siblings"]}
    p0_manifest = state["manifest"]
    channels_manifest = json.loads((root / ".work/runs/cbramod-pilot/manifest.json").read_text())
    expected_channels = channels_manifest["channels"]
    expected_rois = channels_manifest["roi_order"]
    if len(expected_channels) != 26 or len(set(expected_channels)) != 26:
        raise ValueError("P0 channel-order metadata is invalid")
    if len(expected_rois) != 64 or len(set(expected_rois)) != 64:
        raise ValueError("P0 ROI-order metadata is invalid")

    scans = require_train_scans(state["train"], state["train"], state["dev"], state["test"])
    if mode == "smoke":
        scans = scans[:1]
    started = time.monotonic()
    run_start = started
    if mode == "full":
        smoke = json.loads((smoke_dir / "manifest.json").read_text())
        run_start = smoke["started_monotonic"]
    records = {}
    for index, scan in enumerate(scans, 1):
        if time.monotonic() - run_start > TIME_BUDGET_SECONDS:
            raise TimeoutError("S1 exceeded the four-hour wall-clock budget")
        require_train_scans((scan,), state["train"], state["dev"], state["test"])
        source_files = verify_inputs(scan, data_root, release_files)
        source_hashes = [sha256_file(path) for path in source_files]
        context_path = root / ".work/runs/neurobolt-round2/context" / f"{scan}.npz"
        if sha256_file(context_path) != p0_manifest["caches"][scan]["context_sha256"]:
            raise ValueError("Training context cache checksum mismatch")

        eeg, ends, bold, frames, qc = read_run(
            scan, data_root, release_files, expected_channels, state["split"]
        )
        if qc["channels"] != expected_channels or qc["roi_columns"] != expected_rois:
            raise ValueError("Training EEG channel or BOLD ROI order mismatch")
        with np.load(context_path, allow_pickle=False) as context:
            if (not np.array_equal(frames, context["frames"])
                    or not np.array_equal(ends, context["trigger_samples"])
                    or not np.array_equal(bold, context["bold"])):
                raise ValueError("Training EEG, event, BOLD target, or cache alignment mismatch")

        filtered = preprocess(eeg, "upstream")
        windows = epochs(filtered, ends, "upstream")
        if windows.shape != (len(frames), 26, 3200) or not np.isfinite(windows).all():
            raise ValueError("Official-preprocessed EEG windows have invalid shape or values")
        features = extract_covariance_batch(windows)
        if features.shape != (len(frames), 1404) or not np.isfinite(features).all():
            raise ValueError("Covariance features have invalid shape or values")

        path = output_dir / f"{scan}.npz"
        if path.exists():
            raise FileExistsError("Refusing to overwrite a covariance feature file")
        temporary = path.with_suffix(".partial")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, features=features, frames=frames, triggers=ends)
        temporary.replace(path)
        records[scan] = {
            "feature_sha256": sha256_file(path),
            "source_file_sha256": source_hashes,
            "context_sha256": p0_manifest["caches"][scan]["context_sha256"],
            "frames": int(len(frames)),
            "feature_shape": list(features.shape),
        }
        if tree_bytes(output_root) > OUTPUT_BUDGET_BYTES:
            raise RuntimeError("S1 output/cache namespace exceeded the 2-GiB budget")
        print(f"{mode}: processed authorized training scan {index}/{len(scans)}", flush=True)

    manifest = {
        "stage": "S1_RQ1_covariance",
        "mode": mode,
        "status": "passed",
        "started_monotonic": run_start,
        "elapsed_seconds": time.monotonic() - started,
        "aggregate_elapsed_seconds": time.monotonic() - run_start,
        "cpu_cores": runtime["slurm_cpus_per_task"],
        "gpu_hours": 0,
        "locked_test_access": False,
        "development_data_access": False,
        "scan_count": len(records),
        "window_count": sum(entry["frames"] for entry in records.values()),
        "feature_shape_per_scan": [567, 1404],
        "preprocessing": "same verified upstream high-pass and inclusive-event epoch helper used by P0 feature consumers",
        "configuration_sha256": sha256_file(worktree / "pilot/icml_privileged/S1_CONFIG_V1.json"),
        "code_sha256": s1_code_hashes(worktree),
        "p0_manifest_sha256": state["p0_manifest_sha256"],
        "feature_verification_sha256": state["feature_verification_sha256"],
        "feature_identity_sha256": state["feature_identity_sha256"],
        "baseline_seal_sha256": state["baseline_seal_sha256"],
        "release_metadata_sha256": state["release_metadata_sha256"],
        "runtime": runtime,
        "covariance_specification": state["config"]["covariance_definition"],
        "records": records,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    os.chmod(manifest_path, 0o600)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "full"))
    args = parser.parse_args()
    result = run(args.mode)
    print(f"{args.mode} covariance extraction passed: {result['scan_count']} scans, "
          f"{result['window_count']} windows, {result['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
