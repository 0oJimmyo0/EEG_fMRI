"""Fail-closed S1 input provenance and training-only access helpers."""

import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import sys


S1_CODE_INPUTS = (
    "pilot/icml_privileged/S1_CONFIG_V1.json",
    "pilot/icml_privileged/covariance.py",
    "pilot/icml_privileged/s1_data.py",
    "pilot/icml_privileged/extract_covariance.py",
    "pilot/icml_privileged/run_s1.py",
    "pilot/icml_privileged/verify_s1.py",
    "pilot/icml_privileged/make_s1_receipt.py",
    "pilot/icml_privileged/s1_cpu.sbatch",
    "pilot/icml_privileged/test_covariance.py",
    "pilot/icml_privileged/test_s1_data.py",
    "pilot/icml_privileged/test_s1_preprocessing.py",
    "pilot/icml_privileged/test_s1_receipt.py",
    "pilot/icml_privileged/test_s1_eval.py",
    "pilot/icme/extract_frozen.py",
    "pilot/icme/config.py",
    "pilot/stage_c/audit.py",
    "pilot/stage_c/c0.py",
    "pilot/stage_c/features.py",
    "pilot/stage_d/readouts.py",
    "pilot/stage_d/tokens.py",
    "pilot/evaluate.py",
    "pilot/protocol.py",
    "pilot/p0/extract_cbramod_missing.py",
    "pilot/p0/run_baselines.py",
    "pilot/p0/feature_registry.py",
    "pilot/p0/guard.py",
    "pilot/p0/metrics.py",
    "pilot/audit/p0_contract.py",
    "pilot/audit/core.py",
    "pilot/audit/model_contracts.json",
    "pilot/extract.py",
)


def s1_code_hashes(worktree):
    return {name: sha256_file(Path(worktree) / name) for name in S1_CODE_INPUTS}


def validate_s1_config(config):
    dataset = config["dataset"]
    resources = config["resources"]
    if (dataset["role"] != "train_only" or dataset["participants"] != 12
            or dataset["scans"] != 15 or dataset["aligned_windows"] != 8505
            or dataset["roi_count"] != 64 or dataset["development_access"]
            or dataset["locked_test_access"]):
        raise ValueError("S1 dataset configuration exceeds its approved training-only scope")
    if (not resources["cpu_only"] or resources["gpu_hours"] != 0
            or resources["maximum_cpu_cores"] > 8
            or resources["maximum_wall_clock_hours"] > 4
            or resources["maximum_additional_outputs_gib"] > 2
            or resources["development_or_test_access"]
            or resources["model_checkpoint_loading"]
            or resources["dataset_downloads"] != 0):
        raise ValueError("S1 resource or access configuration is unauthorized")
    return True


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def find_project_root(start=None):
    candidate = Path(start or Path.cwd()).resolve()
    for parent in (candidate, *candidate.parents):
        if (parent / ".work/runs/primary-cohort-p0/manifest.json").is_file():
            return parent
    raise FileNotFoundError("Cannot locate the project-local P0 manifest")


def require_train_scans(requested, train, dev, test):
    scans = tuple(requested)
    if not scans or len(scans) != len(set(scans)):
        raise ValueError("Requested scans are empty or duplicated")
    if not set(scans) <= set(train):
        raise ValueError("S1 permits training scans only")
    if set(scans) & (set(dev) | set(test)):
        raise ValueError("Development/test scan access is forbidden")
    return scans


def covariance_namespace(project_root, config):
    relative = Path(config["existing_feature_families"]["families"]
                    ["covariance_logeuclidean"]["new_namespace"])
    if (relative.is_absolute() or ".." in relative.parts
            or relative.parts[:3] != (".work", "runs", "s1-rq1-v1")):
        raise ValueError("S1 covariance cache must stay in its versioned private namespace")
    return Path(project_root).resolve() / relative


def evaluation_namespace(project_root, config):
    relative = Path(config["execution"]["evaluation_output_namespace"])
    if (relative.is_absolute() or ".." in relative.parts
            or relative.parts[:3] != (".work", "runs", "s1-rq1-v1")):
        raise ValueError("S1 evaluation outputs must stay in the versioned private namespace")
    return Path(project_root).resolve() / relative


def verify_runtime(project_root=None):
    """Require the existing isolated CPU environment and an allocated CPU job."""
    root = Path(project_root or find_project_root()).resolve()
    env_root = (root / ".work/env/neurobolt-replication").resolve()
    if Path(sys.prefix).resolve() != env_root:
        raise RuntimeError("S1 must run in the existing project-local NeuroBOLT environment")
    if not Path(sys.executable).absolute().is_relative_to(root / ".work/env/neurobolt-replication"):
        raise RuntimeError("Python executable is outside the project-local environment")
    if os.environ.get("PYTHONNOUSERSITE") != "1":
        raise RuntimeError("User-site packages must be disabled")
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", "-1"):
        raise RuntimeError("S1 is CPU-only; CUDA devices must be hidden")
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("S1 execution requires a recorded allocated Slurm CPU job")
    try:
        allocated = int(os.environ["SLURM_CPUS_PER_TASK"])
    except (KeyError, ValueError) as exc:
        raise RuntimeError("Slurm CPU allocation is unavailable") from exc
    if not 1 <= allocated <= 8:
        raise RuntimeError("S1 may use at most eight allocated CPU cores")
    expected = {
        "numpy": "2.4.2",
        "scipy": "1.17.0",
        "sklearn": "1.8.0",
        "mne": "1.12.1",
        "pandas": "2.3.3",
    }
    actual = {"python": platform.python_version()}
    for module_name, version in expected.items():
        module = importlib.import_module(module_name)
        if module.__version__ != version:
            raise RuntimeError(f"Unexpected {module_name} version")
        origin = Path(module.__file__).resolve()
        if not origin.is_relative_to(env_root):
            raise RuntimeError(f"{module_name} imported outside the isolated environment")
        actual[module_name] = module.__version__
    if actual["python"] != "3.11.5":
        raise RuntimeError("Unexpected Python runtime")
    return {"versions": actual, "environment": ".work/env/neurobolt-replication",
            "slurm_cpus_per_task": allocated, "gpu_visible": False}


def require_s1_receipt(worktree=None, project_root=None):
    worktree = Path(worktree or Path(__file__).resolve().parents[2]).resolve()
    root = Path(project_root or find_project_root()).resolve()
    receipt_path = root / ".work/audit/s1-rq1-v1-audit-receipt.json"
    if not receipt_path.is_file():
        raise RuntimeError("A current S1 audit receipt is required before experiment execution")
    receipt = json.loads(receipt_path.read_text())
    if receipt.get("status") != "passed" or receipt.get("s1_code_sha256") != s1_code_hashes(worktree):
        raise RuntimeError("S1 code changed after audit; receipt is stale")
    config_sha = sha256_file(worktree / "pilot/icml_privileged/S1_CONFIG_V1.json")
    if receipt.get("configuration_sha256") != config_sha:
        raise RuntimeError("S1 configuration changed after audit; receipt is stale")
    expected_inputs = receipt.get("input_sha256", {})
    for relative, expected in expected_inputs.items():
        if sha256_file(root / relative) != expected:
            raise RuntimeError("S1 source manifest or dependency changed after audit")
    test_log = root / ".work/audit/s1-rq1-v1-tests.log"
    if not test_log.is_file() or sha256_file(test_log) != receipt.get("test_log_sha256"):
        raise RuntimeError("S1 verification test log is missing or changed")
    return receipt


def load_and_verify_preflight(worktree=None, project_root=None, verify_source_hashes=True):
    """Validate sealed metadata and source hashes before opening signal arrays."""
    worktree = Path(worktree or Path(__file__).resolve().parents[2]).resolve()
    root = Path(project_root or find_project_root()).resolve()
    config_path = worktree / "pilot/icml_privileged/S1_CONFIG_V1.json"
    config = json.loads(config_path.read_text())
    config_hash = sha256_file(config_path)
    sidecar = config_path.with_suffix(config_path.suffix + ".sha256")
    if not sidecar.is_file() or sidecar.read_text().strip() != config_hash:
        raise ValueError("S1 configuration is not sealed or its hash is stale")
    validate_s1_config(config)
    p0 = root / ".work/runs/primary-cohort-p0"
    manifest_path = p0 / "manifest.json"
    verification_path = p0 / "feature-verification.json"
    identity_path = p0 / "correction-v2/feature-identity-v2-private.json"
    seal_path = p0 / "correction-v2/baseline-code-seal-v9.json"
    expected = {
        manifest_path: config["dataset"]["role_manifest_sha256"],
        verification_path: config["existing_feature_families"]["feature_verification_sha256"],
        identity_path: config["existing_feature_families"]["feature_identity_sha256"],
        seal_path: config["existing_feature_families"]["baseline_code_seal_sha256"],
    }
    for path, digest in expected.items():
        if sha256_file(path) != digest:
            raise ValueError("A sealed P0 manifest or feature identity record changed")

    sys.path.insert(0, str(root))
    from pilot.audit.p0_contract import require_f0_receipt

    require_f0_receipt()
    manifest = json.loads(manifest_path.read_text())
    split_path = root / ".work/runs/neurobolt-round2/split.json"
    split = json.loads(split_path.read_text())
    train, dev, test = split["train"], split["dev"], split["test"]
    if set(split) != {"train", "dev", "test"}:
        raise ValueError("Unexpected role groups")
    if len(train) != 15 or len({s.split("-", 1)[0] for s in train}) != 12:
        raise ValueError("Unexpected original training cohort")
    if len(dev) != 6 or len({s.split("-", 1)[0] for s in dev}) != 5:
        raise ValueError("Unexpected development role metadata")
    if len(test) != 8 or len({s.split("-", 1)[0] for s in test}) != 5:
        raise ValueError("Unexpected locked-test role metadata")
    people = [{s.split("-", 1)[0] for s in split[role]} for role in ("train", "dev", "test")]
    if any(people[i] & people[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Participant roles overlap")
    if set(manifest["roles"]["train"]) != set(train):
        raise ValueError("S1 training scans differ from the sealed P0 training role")

    channel_manifest_path = root / ".work/runs/cbramod-pilot/manifest.json"
    channel_manifest = json.loads(channel_manifest_path.read_text())
    channels, roi_order = channel_manifest["channels"], channel_manifest["roi_order"]
    if (len(channels) != 26 or len(set(channels)) != 26
            or len(roi_order) != 64 or len(set(roi_order)) != 64):
        raise ValueError("Channel or target ROI identity metadata is invalid")
    channel_hash = hashlib.sha256(json.dumps(
        channels, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    roi_hash = hashlib.sha256(json.dumps(
        roi_order, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    if (channel_hash != config["dataset"]["channel_order_sha256"]
            or roi_hash != config["dataset"]["roi_order_sha256"]):
        raise ValueError("EEG channel order or release-direct ROI ordering changed")

    identity = json.loads(identity_path.read_text())
    if (identity["status"] != "passed" or identity["locked_test_read"]
            or identity["development_bold_read"]):
        raise ValueError("P0 feature identity receipt is not suitable for train-only S1")
    wanted_families = {
        "band_power_ridge", "frozen_labram_ridge", "frozen_cbramod_ridge",
        "random_cbramod_ridge",
    }
    if set(identity["model_scan_counts"]) != wanted_families:
        raise ValueError("P0 feature-family registry mismatch")
    if any(identity["model_scan_counts"][name] != 21 for name in wanted_families):
        raise ValueError("P0 feature identity coverage is incomplete")

    if verify_source_hashes:
        release_path = root / ".work/data/neurobolt-release.json"
        release = json.loads(release_path.read_text())
        if release.get("sha") != config["dataset"]["revision"]:
            raise ValueError("NeuroBOLT release revision differs from S1 configuration")
        files = {entry["rfilename"]: entry for entry in release["siblings"]}
        data_root = Path(os.environ["NEUROBOLT_DATA"])
        # Import the original source checksum verifier. Each scan is guarded first.
        sys.path.insert(0, str(root / "pilot"))
        from extract import verify_inputs

        for scan in require_train_scans(train, train, dev, test):
            verify_inputs(scan, data_root, files)
        # Inspect only training context frame/trigger indices before any feature
        # cache or BOLD target array is opened.
        import numpy as np

        for scan in require_train_scans(train, train, dev, test):
            context_path = root / ".work/runs/neurobolt-round2/context" / f"{scan}.npz"
            if sha256_file(context_path) != manifest["caches"][scan]["context_sha256"]:
                raise ValueError("Training frame context checksum mismatch")
            with np.load(context_path, allow_pickle=False) as context:
                frames = context["frames"]
                triggers = context["trigger_samples"]
            if (frames.shape != (567,) or triggers.shape != (567,)
                    or np.any(np.diff(frames) <= 0)
                    or not np.allclose(np.diff(triggers), 420, rtol=0, atol=2)):
                raise ValueError("Training frame order or trigger alignment is invalid")

    folds = manifest["folds"]
    if len(folds) != 4:
        raise ValueError("S1 requires the four frozen P0 outer folds")
    seen = []
    for fold in folds:
        fit, held = tuple(fold["train"]), tuple(fold["validation"])
        require_train_scans(fit, train, dev, test)
        require_train_scans(held, train, dev, test)
        fit_people = {scan.split("-", 1)[0] for scan in fit}
        held_people = {scan.split("-", 1)[0] for scan in held}
        if (len(fit_people) != 9 or len(held_people) != 3 or fit_people & held_people
                or set(fit) | set(held) != set(train) or set(fit) & set(held)):
            raise ValueError("Invalid P0 outer participant fold")
        seen.extend(held_people)
    if len(seen) != 12 or len(set(seen)) != 12:
        raise ValueError("Outer folds do not hold out every training participant exactly once")
    return {
        "root": root,
        "worktree": worktree,
        "config": config,
        "manifest": manifest,
        "verification": json.loads(verification_path.read_text()),
        "split": split,
        "train": tuple(train),
        "dev": tuple(dev),
        "test": tuple(test),
        "folds": tuple((tuple(f["train"]), tuple(f["validation"])) for f in folds),
        "p0_manifest_sha256": sha256_file(manifest_path),
        "feature_verification_sha256": sha256_file(verification_path),
        "feature_identity_sha256": sha256_file(identity_path),
        "baseline_seal_sha256": sha256_file(seal_path),
        "release_metadata_sha256": sha256_file(root / ".work/data/neurobolt-release.json"),
    }
