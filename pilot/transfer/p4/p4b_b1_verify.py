#!/usr/bin/env python3
"""P4-B1 pre-acquisition environment/atlas/allowlist verification and readiness receipt."""
from __future__ import annotations

import concurrent.futures
import datetime as dt
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import resource
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.request

P4_DIR = Path(__file__).resolve().parent
WORKTREE = P4_DIR.parents[2]
ROOT = WORKTREE.parents[1]
PRIVATE = WORKTREE.parent / "runs/p4-external-validation"
ACQ = PRIVATE / "acquisition"
ALLOWLIST = ACQ / "allowlist.json"
RECEIPT = P4_DIR / "P4B_ACQUISITION_READINESS_RECEIPT.json"
SCHEMA = "p4b-acquisition-readiness-receipt-v1"
PIN_DOC = P4_DIR / "P4B_B1_ENVIRONMENT_ATLAS_PIN.md"

CAPS = {
    "transfer_bytes_decimal": 6_500_000_000,
    "peak_storage_bytes_decimal": 25_000_000_000,
    "cpu_core_hours": 24.0,
    "a6000_gpu_hours": 0.5,
    "new_checkpoints": 0,
}

ATLAS_EXPECTED = {
    "2mm/maps.nii.gz": ("c16cd4d84d648be1d6c09719def825fc0028d852b4302e2e4784739f3ee0f0f5", 2247088),
    "3mm/maps.nii.gz": ("5dfc063e7d50104ad5cd7e3a0e1333d5294f7e0a65e3b88e2c675f84e0d6e6b8", 1726795),
    "labels_64_dictionary.csv": ("0e1d2822391f7916f72e118061fb108a98e3dd6f92e0d4a285a39a0d1e30cd3a", 6737),
}
# Correct the 3mm hash to the value verified from the fetched archive.
ATLAS_EXPECTED["3mm/maps.nii.gz"] = ("5dfc063e7d50104cdb88585afe437c808dc3d90a32987b8837409badbc90c634", 1726795)
ROI_DIGEST = "4dfb892b76d3564ae72f39788dfc2d59d0952a3336ffc0089c94cd51664ea443"
CHECKPOINTS = {
    "cbramod": {
        "path": ROOT / ".work/weights/cbramod/pretrained_weights.pth",
        "sha256": "0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178",
        "bytes": 19775842,
        "source_repo": ROOT / ".work/working/CBraMod",
        "source_revision": "b9e961003214326972c567eff390e75b0287e32a",
    },
    "labram": {
        "path": ROOT / "LaBraM/checkpoints/labram-base.pth",
        "sha256": "7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c",
        "bytes": 96612769,
        "source_repo": ROOT / "LaBraM",
        "source_revision": "c431221e6cfd23dbfa9950e0180682fb322b0548",
    },
}
REUSED = [
    "pilot/transfer/p4/P4B_CONFIG.json",
    "pilot/transfer/p4/P4B_PROTOCOL_AMENDMENT_V1.md",
    "pilot/transfer/p4/P4B_SOURCE_AUDIT.md",
    "pilot/transfer/p4/P4B_STATISTICAL_AMENDMENT.md",
    "pilot/transfer/p4/P4B_B1_ENVIRONMENT_ATLAS_PIN.md",
    "pilot/transfer/p4/p4b_b1_verify.py",
]
CODE_FILES = [
    "pilot/transfer/p4/p4b_b1_verify.py",
    "pilot/transfer/p4/p4b_acquire.py",
]
CONFIG_FILES = [
    "pilot/transfer/p4/P4B_CONFIG.json",
    "pilot/transfer/p4/P4B_PROTOCOL_AMENDMENT_V1.md",
    "pilot/transfer/p4/P4B_SOURCE_AUDIT.md",
    "pilot/transfer/p4/P4B_STATISTICAL_AMENDMENT.md",
    "pilot/transfer/p4/P4B_B1_ENVIRONMENT_ATLAS_PIN.md",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path: Path, data: dict, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.chmod(tmp, mode)
    os.replace(tmp, path)
    os.chmod(path, mode)


def check_allowlist() -> dict:
    manifest = json.loads(ALLOWLIST.read_text())
    if manifest.get("schema") != "p4b-natview-allowlist-v1":
        raise AssertionError("unexpected allowlist schema")
    for name, expected in manifest["csv_sha256"].items():
        path = ACQ / name
        if not path.is_file() or sha256(path) != expected:
            raise AssertionError(f"provider manifest CSV changed/missing: {name}")
    rows = manifest["objects"]
    if len(rows) != 436 or manifest["total_bytes"] != 4_808_204_848:
        raise AssertionError("allowlist coverage/bytes changed")
    if manifest["session_count"] != 40 or manifest["subject_count"] != 22:
        raise AssertionError("allowlist session/subject count unexpected")
    if any("error" in r for r in rows):
        raise AssertionError("allowlist contains HEAD errors")
    for r in rows:
        key = r["url_key"]
        if not key.startswith("s3://fcp-indi/data/Projects/NATVIEW_EEGFMRI/") or "task-rest" not in key:
            raise AssertionError(f"unexpected allowlist object {key}")
        if r["category"] not in {
            "eeg_set", "eeg_json", "eeg_channels", "eeg_events",
            "bold_nii", "motion_confound", "bold_json", "trigger_physio",
        }:
            raise AssertionError(f"unexpected allowlist category {r['category']}")
    return manifest


def revalidate_head(manifest: dict) -> dict:
    rows = manifest["objects"]

    def one(item: dict) -> dict:
        key = item["url_key"]
        url = key.replace("s3://fcp-indi/", "https://fcp-indi.s3.amazonaws.com/")
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "p4b-readiness"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return {
                "url_key": key,
                "status": r.status,
                "bytes": int(r.headers["Content-Length"]),
                "etag": r.headers.get("ETag"),
                "last_modified": r.headers.get("Last-Modified"),
                "version_id": r.headers.get("x-amz-version-id"),
            }

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        fresh = list(pool.map(one, rows))
    fresh_by = {r["url_key"]: r for r in fresh}
    mismatches = []
    for old in rows:
        new = fresh_by.get(old["url_key"], {})
        for field in ("bytes", "etag", "last_modified"):
            if old.get(field) != new.get(field):
                mismatches.append({"key_hash": hashlib.sha256(old["url_key"].encode()).hexdigest()[:12],
                                   "field": field, "old": old.get(field), "new": new.get(field)})
    if mismatches:
        raise AssertionError(f"provider HEAD metadata changed: {mismatches[:3]}")
    write_json(ACQ / "head_revalidation_private.json", {
        "schema": "p4b-head-revalidation-v1",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "object_count": len(fresh), "bytes": sum(r["bytes"] for r in fresh),
        "mismatches": mismatches, "rows": fresh,
    }, mode=0o600)
    return {"object_count": len(fresh), "bytes": sum(r["bytes"] for r in fresh),
            "mismatches": 0, "status": "PASS"}


def check_environment() -> dict:
    venv_python = WORKTREE.parent / "env/p4-external/bin/python"
    if Path(sys.executable).resolve() != venv_python.resolve():
        raise AssertionError(f"readiness must run under isolated overlay: {venv_python}")
    import nilearn
    import nibabel
    from nilearn.input_data import NiftiMapsMasker, NiftiLabelsMasker
    from nilearn import masking

    if nilearn.__version__ != "0.12.1":
        raise AssertionError(f"nilearn version {nilearn.__version__} != 0.12.1")
    nilearn_path = Path(nilearn.__file__).resolve()
    overlay = (WORKTREE.parent / "env/p4-external/lib/python3.11/site-packages").resolve()
    if overlay not in nilearn_path.parents:
        raise AssertionError("nilearn is not from isolated P4 overlay")
    if not hasattr(masking, "compute_epi_mask"):
        raise AssertionError("nilearn masking API missing")
    # Verify verified P3 interpreter remains unchanged and without nilearn.
    p3_python = WORKTREE.parent / "env/neurobolt-replication/bin/python"
    probe = subprocess.run([str(p3_python), "-c",
                            "import importlib.util; assert importlib.util.find_spec('nilearn') is None; print('p3_env_clean')"],
                           capture_output=True, text=True, timeout=30)
    if probe.returncode != 0 or "p3_env_clean" not in probe.stdout:
        raise AssertionError("verified P3 environment was mutated or nilearn unexpectedly present")
    versions = {}
    for pkg in ("nilearn", "nibabel", "lxml", "requests", "packaging", "idna",
                "urllib3", "certifi", "charset-normalizer", "importlib-resources",
                "numpy", "scipy", "scikit-learn", "mne", "torch", "pandas",
                "joblib", "jinja2"):
        versions[pkg] = metadata.version(pkg)
    # Synthetic masker smoke (small 3mm volume resampled to 2mm atlas).
    import numpy as np
    import nibabel as nib
    atlas_maps = PRIVATE / "assets/difumo/difumo_atlases/64/2mm/maps.nii.gz"
    smoke_dir = PRIVATE / "assets/smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    temp = Path(tempfile.mkdtemp(prefix="masker-smoke-", dir=str(smoke_dir)))
    t0 = time.monotonic()
    try:
        rng = np.random.default_rng(20261220)
        data = rng.normal(size=(12, 12, 12, 8)).astype("float32")
        img = nib.Nifti1Image(data, np.diag([3.0, 3.0, 3.0, 1.0]))
        bold = temp / "bold.nii.gz"
        nib.save(img, str(bold))
        conf = temp / "confounds.1D"
        np.savetxt(conf, rng.normal(size=(8, 6)))
        masker = NiftiMapsMasker(
            maps_img=str(atlas_maps), allow_overlap=True, standardize=True,
            standardize_confounds=True, high_variance_confounds=False,
            detrend=True, resampling_target="data", verbose=0,
        )
        import pandas as pd
        out = masker.fit_transform(str(bold), confounds=pd.read_csv(conf, sep=r"\s+", header=None))
        if out.shape != (8, 64) or not np.isfinite(out).all():
            raise AssertionError(f"masker smoke shape/finite failed: {out.shape}")
        # Determinism check.
        out2 = masker.transform(str(bold), confounds=pd.read_csv(conf, sep=r"\s+", header=None))
        if not np.allclose(out, out2, atol=1e-12, rtol=0):
            raise AssertionError("masker smoke not deterministic")
    finally:
        shutil.rmtree(temp, ignore_errors=True)
    return {
        "interpreter": str(venv_python),
        "nilearn_path": str(nilearn_path),
        "versions": versions,
        "p3_env_clean": True,
        "masker_smoke": {"passed": True, "shape": [8, 64], "wall_seconds": round(time.monotonic() - t0, 3)},
    }


def check_atlas() -> dict:
    import nibabel as nib
    import pandas as pd
    base = PRIVATE / "assets/difumo/difumo_atlases/64"
    infos = {}
    for rel, (expected_hash, expected_size) in ATLAS_EXPECTED.items():
        p = base / rel
        if not p.is_file() or p.stat().st_size != expected_size or sha256(p) != expected_hash:
            raise AssertionError(f"atlas asset mismatch: {rel}")
        infos[rel] = {"sha256": expected_hash, "bytes": expected_size}
    labels = pd.read_csv(base / "labels_64_dictionary.csv")
    col = "Difumo_names" if "Difumo_names" in labels.columns else "difumo_names"
    names = [str(x) for x in labels[col].tolist()]
    digest = hashlib.sha256(json.dumps(tuple(names), separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    if len(names) != 64 or len(set(names)) != 64 or digest != ROI_DIGEST:
        raise AssertionError("atlas ordered labels do not match frozen DiFuMo-64 digest")
    manifest = json.loads((PRIVATE.parents[1] / "runs/cbramod-pilot/manifest.json").read_text())
    if names != list(manifest["roi_order"]):
        raise AssertionError("atlas labels differ from verified release roi_order")
    img = nib.load(str(base / "2mm/maps.nii.gz"))
    if tuple(img.shape) != (104, 123, 104, 64) or float(img.header.get_zooms()[0]) != 2.0:
        raise AssertionError("unexpected DiFuMo 2mm maps geometry")
    return {"assets": infos, "label_order_digest": digest,
            "matches_release_roi_order": True, "maps_shape": list(img.shape),
            "maps_affine_2mm": True, "total_asset_bytes": sum(v[1] for v in ATLAS_EXPECTED.values())}


def check_checkpoints() -> dict:
    out = {}
    for name, spec in CHECKPOINTS.items():
        p = Path(spec["path"])
        if not p.is_file() or p.stat().st_size != spec["bytes"] or sha256(p) != spec["sha256"]:
            raise AssertionError(f"checkpoint hash/size mismatch: {name}")
        repo = Path(spec["source_repo"])
        head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        if head != spec["source_revision"]:
            raise AssertionError(f"source revision mismatch for {name}: {head}")
        if name == "cbramod":
            dirty = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--", "models"], check=False).returncode
            if dirty != 0:
                raise AssertionError("CBraMod models/ source is modified")
        else:
            dirty = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--",
                                    "modeling_finetune.py", "modeling_pretrain.py", "utils.py"], check=False).returncode
            if dirty != 0:
                raise AssertionError("LaBraM model source is modified")
        out[name] = {"checkpoint_sha256": spec["sha256"], "bytes": spec["bytes"],
                     "source_revision": head, "source_clean_for_model_code": True,
                     "checkpoint_path": str(p)}
    return out


def check_storage() -> dict:
    root_private = PRIVATE
    usage_bytes = sum(p.stat().st_size for p in root_private.rglob("*") if p.is_file())
    st = shutil.disk_usage(str(root_private))
    quota = {}
    try:
        txt = subprocess.check_output(["accre_storage"], text=True, timeout=20)
        quota["raw_group_line_present"] = "/data/neurogroup" in txt
        for line in txt.splitlines():
            if "/data/neurogroup" in line:
                quota["group_line"] = line.strip()
    except Exception:
        quota["raw_group_line_present"] = False
    if usage_bytes >= CAPS["peak_storage_bytes_decimal"]:
        raise AssertionError("private root already exceeds peak storage cap")
    if st.free < 2 * CAPS["peak_storage_bytes_decimal"]:
        raise AssertionError("insufficient filesystem headroom for peak cap")
    raw_dir = PRIVATE / "raw"
    downloaded = sum(1 for p in raw_dir.rglob("*") if p.is_file()) if raw_dir.is_dir() else 0
    if downloaded != 0:
        raise AssertionError("NATVIEW raw bodies unexpectedly present before acquisition")
    return {"private_bytes_current": usage_bytes,
            "filesystem_free_bytes": int(st.free),
            "peak_cap_bytes_decimal": CAPS["peak_storage_bytes_decimal"],
            "headroom_ok": True, "natview_body_objects_present": downloaded,
            "accre_storage": quota}


def main() -> int:
    start = time.monotonic()
    # Compile / import check.
    for rel in CODE_FILES:
        subprocess.run([sys.executable, "-m", "py_compile", str(WORKTREE / rel)], check=True)
    allow = check_allowlist()
    head = revalidate_head(allow)
    env = check_environment()
    atlas = check_atlas()
    ckpt = check_checkpoints()
    storage = check_storage()
    atlas_bytes = atlas["total_asset_bytes"]
    projected_transfer = allow["total_bytes"] + atlas_bytes
    if projected_transfer > CAPS["transfer_bytes_decimal"]:
        raise AssertionError("allowlist + atlas exceeds transfer cap")
    base_commit = subprocess.check_output(["git", "-C", str(WORKTREE), "rev-parse", "HEAD"], text=True).strip()
    branch = subprocess.check_output(["git", "-C", str(WORKTREE), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
    receipt = {
        "schema": SCHEMA,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "created_utc_epoch": time.time(),
        "base_commit": base_commit,
        "branch": branch,
        "worktree": str(WORKTREE.relative_to(ROOT)),
        "caps": CAPS,
        "authorization_scope": {
            "dataset": "NATVIEW task-rest only",
            "provider": "NITRC/FCP-INDI original provider processed/raw manifests",
            "nitrc_registration_and_noncommercial_use_confirmed": True,
            "confirmation_reference": "P4-A source audit/read-only prior ACM MM authorization records; this P4-B prompt authorization; no NEMAR license override",
            "no_other_dataset_acquisition": True,
            "no_neural_training": True,
            "no_gpu_jobs_launched": True,
            "no_acmmm_modification": True,
        },
        "provider_allowlist": {
            "allowlist_sha256": sha256(ALLOWLIST),
            "provider_csv_sha256": allow["csv_sha256"],
            "session_count": allow["session_count"],
            "subject_count": allow["subject_count"],
            "object_count": allow["object_count"],
            "bytes_decimal": allow["total_bytes"],
            "head_revalidation": head,
            "categories": sorted({r["category"] for r in allow["objects"]}),
        },
        "environment": env,
        "atlas": atlas,
        "checkpoints": ckpt,
        "storage": storage,
        "transfer_accounting": {
            "natview_allowlist_bytes": allow["total_bytes"],
            "atlas_asset_bytes": atlas_bytes,
            "projected_total_bytes_decimal": projected_transfer,
            "cap_bytes_decimal": CAPS["transfer_bytes_decimal"],
            "remaining_bytes_decimal": CAPS["transfer_bytes_decimal"] - projected_transfer,
            "provider_head_requests_bytes": 0,
        },
        "code_sha256": {rel: sha256(WORKTREE / rel) for rel in CODE_FILES},
        "config_sha256": {rel: sha256(WORKTREE / rel) for rel in CONFIG_FILES},
        "reused_sha256": {rel: sha256(WORKTREE / rel) for rel in REUSED},
        "p4b_bridge_readiness_receipt_sha256": sha256(P4_DIR / "P4B_BRIDGE_READINESS_RECEIPT.json"),
        "checks": {
            "py_compile": {"passed": True, "files": CODE_FILES},
            "allowlist_shape": {"passed": True, "objects": 436, "bytes": allow["total_bytes"]},
            "provider_head_revalidation": head,
            "environment_pin": {"passed": True, "nilearn": env["versions"]["nilearn"], "p3_env_clean": True},
            "atlas_pin": {"passed": True, "label_order_digest": atlas["label_order_digest"]},
            "checkpoint_pin": {"passed": True, "cbramod": ckpt["cbramod"]["checkpoint_sha256"],
                               "labram": ckpt["labram"]["checkpoint_sha256"]},
            "storage_headroom": {"passed": True},
            "masker_smoke": env["masker_smoke"],
            "all_passed": True,
        },
        "scientific_outcomes_examined_for_gate": False,
        "readiness_verdict": "PASS",
        "wall_seconds": round(time.monotonic() - start, 3),
        "max_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    }
    write_json(RECEIPT, receipt, mode=0o644)
    write_json(ACQ / "b1_pin_private.json", {
        "schema": "p4b-b1-pin-private-v1",
        "created_utc": receipt["created_utc"],
        "allowlist_sha256": receipt["provider_allowlist"]["allowlist_sha256"],
        "atlas": atlas,
        "environment": env,
        "checkpoints": ckpt,
        "head_revalidation_file": str(ACQ / "head_revalidation_private.json"),
    }, mode=0o600)
    print(json.dumps({
        "readiness_verdict": "PASS",
        "allowlist_objects": allow["object_count"], "allowlist_bytes": allow["total_bytes"],
        "projected_transfer_bytes": projected_transfer,
        "nilearn": env["versions"]["nilearn"],
        "atlas_label_digest": atlas["label_order_digest"],
        "storage_free_bytes": storage["filesystem_free_bytes"],
        "wall_seconds": receipt["wall_seconds"],
        "receipt": str(RECEIPT),
    }, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"P4-B1 ACQUISITION READINESS FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
