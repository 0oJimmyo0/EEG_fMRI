#!/usr/bin/env python3
"""Verify CMJ-0C1 frozen protocol, code hashes, checkpoint/cache provenance and partition isolation."""
from __future__ import annotations

import argparse
import ast
import datetime
import hashlib
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_CMJ0B = _HERE.parent / "cmj0b"
for _p in (str(_CMJ0B), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import normalization as N  # noqa: E402
from cmj0b_access import DEFAULT_CACHE_ROOT, DEFAULT_PRIVATE_ROOT, load_guard  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def repo_root() -> Path:
    return _HERE.parents[2]


def validation_cache_manifest(cache_root: Path):
    base = cache_root / "validation"
    files = sorted(p for p in base.rglob("*") if p.is_file())
    h = hashlib.sha256()
    total_bytes = 0
    for p in files:
        rel = str(p.relative_to(cache_root))
        sz = p.stat().st_size
        total_bytes += sz
        h.update((rel + "\0" + str(sz) + "\0" + sha256_file(p) + "\n").encode())
    return h.hexdigest(), len(files), total_bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "CMJ_0C1_PROTOCOL_FROZEN.json"))
    ap.add_argument("--cache-root", default=str(DEFAULT_CACHE_ROOT))
    ap.add_argument("--checkpoint-dir", default=str(DEFAULT_PRIVATE_ROOT / "checkpoints"))
    ap.add_argument("--public-output", default=str(_HERE / "CMJ_0C1_PROTOCOL_FREEZE_VERIFICATION.json"))
    ap.add_argument("--private-output", default=None)
    args = ap.parse_args()
    proto_path = Path(args.protocol)
    proto = json.loads(proto_path.read_text())
    root = repo_root()
    cache_root = Path(args.cache_root)
    ckpt_dir = Path(args.checkpoint_dir)
    checks = []
    failures = []

    def check(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            failures.append(f"{name}: {detail}")

    proto_sha = sha256_file(proto_path)
    check("schema_status", proto.get("schema") == "cmj0c1-protocol-frozen-v1"
          and proto.get("status") == "FROZEN_BEFORE_VALIDATION_SCORING",
          f"{proto.get('schema')}/{proto.get('status')}")
    required_top = ["scope", "source_cmj0b", "data", "checkpoint_hashes", "candidates",
                    "candidate_ids", "main_streams", "seeds", "block_size",
                    "secondary_block_sizes", "secondary_candidate_ids", "secondary_streams",
                    "mixture_formula", "entropy_update_spec", "analysis", "screening",
                    "diagnostics", "resource_caps", "code_hashes", "fixture_receipt",
                    "no_post_score_changes", "validation_only", "no_dev_test_or_sealed_access"]
    missing = [k for k in required_top if k not in proto]
    check("required_protocol_sections", not missing, f"missing={missing}")
    check("candidate_definitions", proto.get("candidate_ids") == N.CANDIDATE_IDS
          and proto.get("candidates") == N.CANDIDATES and len(N.CANDIDATE_IDS) == 10,
          f"n={len(proto.get('candidate_ids', []))}")
    check("streams_seeds_block_size", proto.get("main_streams") == N.MAIN_STREAMS
          and proto.get("seeds") == N.SEEDS and proto.get("block_size") == 16
          and proto.get("secondary_block_sizes") == N.SECONDARY_BLOCK_SIZES
          and proto.get("secondary_candidate_ids") == N.SECONDARY_CANDIDATE_IDS
          and proto.get("secondary_streams") == N.SECONDARY_STREAMS,
          f"streams={proto.get('main_streams')} seeds={proto.get('seeds')} bs={proto.get('block_size')}")
    # CMJ-0B provenance and selected LRs.
    cmj0b_proto = _CMJ0B / "CMJ_0B_PROTOCOL_FROZEN.json"
    cmj0b_cfg = _CMJ0B / "CMJ_0B_EVAL_CONFIG_FROZEN.json"
    cmj0b_proto_sha = sha256_file(cmj0b_proto)
    cmj0b_cfg_sha = sha256_file(cmj0b_cfg)
    src = proto.get("source_cmj0b", {})
    cfg = json.loads(cmj0b_cfg.read_text())
    lr_ok = True
    for seed in N.SEEDS:
        ref = cfg["selected_configs"][str(seed)]
        pe = proto.get("checkpoint_hashes", {}).get(str(seed), {})
        lr_ok = lr_ok and abs(float(pe.get("selected_lr", -1)) - float(ref["lr"])) < 1e-12 and int(pe.get("steps", -1)) == 1
    check("source_cmj0b_and_selected_lrs", src.get("protocol_sha256") == cmj0b_proto_sha
          and src.get("eval_config_sha256") == cmj0b_cfg_sha and lr_ok,
          f"proto={cmj0b_proto_sha} cfg={cmj0b_cfg_sha} lr_ok={lr_ok}")
    # Checkpoint hashes/bytes.
    ck_bad = []
    for seed in N.SEEDS:
        p = ckpt_dir / f"source_seed{seed}.pt"
        pe = proto["checkpoint_hashes"][str(seed)]
        if not p.is_file() or sha256_file(p) != pe["sha256"] or p.stat().st_size != int(pe["bytes"]):
            ck_bad.append(seed)
        if cfg["checkpoint_hashes"][str(seed)]["sha256"] != pe["sha256"]:
            ck_bad.append(f"cfg{seed}")
    check("checkpoint_hashes_and_bytes", not ck_bad, f"bad={ck_bad}")
    # Partition manifest and guard/cache provenance.
    manifest = _CMJ0B.parent / "cmj0a/HMC_FROZEN_PARTITION_MANIFEST.json"
    manifest_sha = sha256_file(manifest)
    guard = load_guard()
    part_counts = {k: len(guard.partitions[k]["subject_ids"]) for k in guard.partitions}
    check("partition_manifest_sha", manifest_sha == proto["data"].get("partition_manifest_sha256")
          and manifest_sha == "d530c490162761aaccf1cd9abd71f9613f639dc1848527a1f9aed5c63e5c9d07",
          manifest_sha)
    check("guard_partition_counts", part_counts.get("validation") == 20 and part_counts.get("source_train") == 90
          and part_counts.get("sealed_final_test") == 21,
          json.dumps(part_counts))
    val_ids = sorted(guard.partitions["validation"]["subject_ids"])
    sealed_ids = set(guard.partitions["sealed_final_test"]["subject_ids"])
    id_hash = hashlib.sha256("\n".join(val_ids).encode()).hexdigest()
    check("validation_id_set_and_isolation", id_hash == proto["data"].get("validation_id_set_sha256")
          and len(val_ids) == int(proto["data"]["validation_subject_count"])
          and not (set(val_ids) & sealed_ids)
          and all(guard.partition_of(s) == "validation" for s in val_ids),
          f"count={len(val_ids)} id_hash={id_hash}")
    cache_sha, n_files, total_bytes = validation_cache_manifest(cache_root)
    stats = json.loads((cache_root / "source_channel_stats.json").read_text())
    check("validation_cache_manifest", cache_sha == proto["data"].get("validation_cache_manifest_sha256")
          and n_files == 40 and total_bytes == 1752729287,
          f"files={n_files} bytes={total_bytes} sha={cache_sha}")
    check("source_stats_sha", stats.get("source_stats_sha256") == proto["data"].get("source_stats_sha256")
          and stats.get("source_stats_sha256") == "768e7395f078d718a4c1a2467240154ef7284bf7a5ee710d9dc64add3b27e2d3",
          stats.get("source_stats_sha256"))
    # Validate validation signals epochs/labels existence without reading label content.
    import h5py
    total_epochs = 0
    ok_epochs = True
    for sid in val_ids:
        hp = cache_root / "validation/signals" / f"{sid}.h5"
        lp = cache_root / "validation/labels" / f"{sid}.npy"
        if not hp.is_file() or not lp.is_file():
            ok_epochs = False; continue
        with h5py.File(hp, "r") as f:
            n = int(f["signals"].shape[0])
        total_epochs += n
        if n != lp.stat().st_size:  # int8 .npy has header; exact check via manifest already; size > n
            pass
    check("validation_epochs", total_epochs == int(proto["data"]["validation_total_epochs"]) == 18242,
          f"epochs={total_epochs}")
    # Code hashes and required files.
    bad_code = []
    for rel, expected in proto.get("code_hashes", {}).items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            bad_code.append(rel)
    required_files = ["acmmm/paper_b/cmj0c1/normalization.py", "acmmm/paper_b/cmj0c1/evaluate_validation.py",
                      "acmmm/paper_b/cmj0c1/analyze_validation.py", "acmmm/paper_b/cmj0c1/independent_replay.py",
                      "acmmm/paper_b/cmj0c1/verify_cmj0c1_protocol.py",
                      "acmmm/paper_b/cmj0b/model.py", "acmmm/paper_b/cmj0b/tta.py",
                      "acmmm/paper_b/cmj0b/metrics.py", "acmmm/paper_b/cmj0b/cmj0b_access.py"]
    missing_code = [f for f in required_files if f not in proto.get("code_hashes", {})]
    check("frozen_code_hashes", not bad_code and not missing_code, f"bad={bad_code} missing={missing_code}")
    # Independent replay import isolation (AST).
    replay_path = root / "acmmm/paper_b/cmj0c1/independent_replay.py"
    tree = ast.parse(replay_path.read_text())
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                imports.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    forbidden = {"normalization", "evaluate_validation", "analyze_validation", "model", "tta",
                 "stream_engine", "metrics", "cmj0b_access", "cmj0c1"}
    allowed_std = {"__future__", "argparse", "ast", "datetime", "hashlib", "json", "math", "os",
                   "sys", "pathlib", "tempfile", "typing"}
    allowed_third = {"numpy", "torch", "h5py"}
    check("independent_replay_import_isolation", not (imports & forbidden)
          and imports <= (allowed_std | allowed_third),
          f"imports={sorted(imports)}")
    # Fixture receipt hash/parity.
    fr = proto.get("fixture_receipt", {})
    fj = Path(fr.get("json_path", "")); fn = Path(fr.get("npz_path", ""))
    f_ok = fj.is_file() and fn.is_file()
    if f_ok:
        f_meta = json.loads(fj.read_text())
        f_ok = (sha256_file(fj) == fr.get("json_sha256") and sha256_file(fn) == fr.get("npz_sha256")
                and f_meta.get("npz_sha256") == fr.get("npz_sha256"))
        th = f_meta.get("thresholds", {})
        par = f_meta.get("parity", {})
        for k in ("C0_vs_cmj0b_source_only_maxabs", "C1_vs_cmj0b_bn_adapt_maxabs",
                  "C3_vs_cmj0b_tent_pu_maxabs", "C3_displacement_absdiff", "C3_loss_maxabs",
                  "mixture_alpha0_vs_C0_maxabs", "mixture_alpha1_vs_C1_maxabs"):
            if abs(float(par.get(k, 1e9))) > 1e-5:
                f_ok = False
    check("production_fixture_receipt", f_ok, f"json={fj} npz={fn}")
    # Analysis/screening/resource protocol completeness.
    an = proto.get("analysis", {})
    bo = an.get("bootstrap", {})
    check("analysis_bootstrap_spec", bo.get("replicates") == 10000 and bo.get("seed") == 2030
          and bo.get("shared_index_matrix") is True and "PCG64(2030)" in str(bo.get("rng", ""))
          and an.get("seed_averaging_within_participant") is True,
          json.dumps(bo))
    scr = proto.get("screening", {})
    check("screening_thresholds", scr.get("clean_recovery_min") == 0.90
          and scr.get("clean_deficit_max") == 0.01
          and scr.get("useful_adaptation_gain_min") == 0.02
          and scr.get("residual_eeg_corruption_failure_gain_max") == -0.02
          and "majority_class_collapse" in json.dumps(scr),
          json.dumps(scr)[:300])
    caps = proto.get("resource_caps", {})
    check("resource_caps", caps.get("aggregate_gpu_hours_max") == 1.5 and caps.get("cpu_core_hours_max") == 4.0
          and caps.get("storage_bytes_max") == 500000000 and caps.get("max_concurrent_gpus") == 2
          and caps.get("new_dataset_acquisition_bytes") == 0,
          json.dumps(caps))
    out = {
        "schema": "cmj0c1-protocol-freeze-verification-v1",
        "status": "VERIFIED" if not failures else "FAILED",
        "check_count": len(checks), "failure_count": len(failures), "failures": failures,
        "checks": checks, "protocol_sha256": proto_sha,
        "verified_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "checkpoint_hashes": proto["checkpoint_hashes"],
        "validation_cache_manifest_sha256": cache_sha,
    }
    pub = Path(args.public_output); pub.parent.mkdir(parents=True, exist_ok=True)
    pub.write_text(json.dumps(out, indent=2) + "\n")
    if args.private_output:
        pp = Path(args.private_output); pp.parent.mkdir(parents=True, exist_ok=True)
        pp.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"status": out["status"], "check_count": out["check_count"],
                      "failure_count": out["failure_count"], "failures": failures,
                      "protocol_sha256": proto_sha}, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
