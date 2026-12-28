"""A3-8G step 1: audit A3-8F shared task-agnostic classifier and conjunction shortcut availability."""
from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
STAGE8F = os.path.join(DATA, "paper_a-a3_8f")
OUT = os.path.join(R, "A3_8G_AUDIT_RECEIPT.json")
SEEDS = [42, 1027, 3407, 67, 666]


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    t0 = time.time()
    checks = {}
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=WORKTREE, text=True).strip()
    remote = subprocess.check_output(["git", "ls-remote", "origin", "refs/heads/codex/acmmm-audit"], cwd=WORKTREE, text=True).split()[0]
    tracked = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=WORKTREE, text=True).strip()
    checks["clean_tree_remote"] = bool(head == remote and tracked == "")
    skills = {}
    for s in ["source-driven-development", "verification-before-completion", "systematic-debugging",
              "execution-efficiency", "karpathy-guidelines"]:
        p = os.path.expanduser(f"~/.agents/skills/{s}/SKILL.md")
        skills[s] = {"exists": os.path.exists(p), "sha256": sha_file(p) if os.path.exists(p) else None,
                     "lines": len(open(p).read().splitlines()) if os.path.exists(p) else 0}
    checks["skills_present"] = all(v["exists"] for v in skills.values())
    details = {"starting_head": head, "skills": skills}

    # verify historical A3-8F artifacts preserved and hash-consistent
    fz = np.load(os.path.join(STAGE8F, "coMM_content_unique_features_private_v1.npz"))
    image_hash = [str(x) for x in fz["image_hash"]]
    attr = {h: (int(s), int(t), int(c)) for h, s, t, c in zip(image_hash, fz["shape"], fz["texture"], fz["color"])}
    a3_8f_feas = json.load(open(os.path.join(R, "A3_8F_FEASIBILITY_RECEIPT.json")))
    a3_8f_train = json.load(open(os.path.join(R, "A3_8F_TRAINING_RECEIPT.json")))
    a3_8f_analysis = json.load(open(os.path.join(R, "A3_8F_ANALYSIS_RECEIPT.json")))
    a3_8f_proto = os.path.join(P, "A3_8F_FROZEN_PROTOCOL.json")
    checks["historical_artifacts_hash_links"] = bool(
        a3_8f_feas["status"] == "A3_8F_FEASIBILITY_VERIFIED" and
        a3_8f_train["status"] == "A3_8F_TRAINING_VERIFIED" and
        a3_8f_analysis["status"] == "A3_8F_ANALYSIS_VERIFIED" and
        a3_8f_analysis["protocol_sha256"] == sha_file(a3_8f_proto))
    # historical A3-8F consistency
    manifest_checks = {}
    state_counts = collections.defaultdict(lambda: collections.Counter())
    oracle_errors = 0
    total_rows = 0
    task_rows = collections.defaultdict(lambda: {"n": 0, "pos": 0, "neg": 0})
    pair_state_sets = {}
    for role in ["fit", "selection", "calibration", "evaluation"]:
        rows = json.load(open(os.path.join(STAGE8F, "quartets", f"{role}_rectangles.json")))["rows"]
        errs = 0
        for r in rows:
            total_rows += 1
            a1 = attr[r["slot1_image_id"]]; a2 = attr[r["slot2_image_id"]]
            color_diff = int(a1[2] != a2[2])
            texture_diff = int(a1[1] != a2[1])
            state = f"{color_diff}{texture_diff}"
            task = r["task"]
            state_counts[(role, task)][state] += 1
            pred_conj = int(color_diff == 1 and texture_diff == 1)
            if pred_conj != int(r["y_bin"]):
                errs += 1; oracle_errors += 1
            tr = task_rows[(role, task)]
            tr["n"] += 1; tr["pos" if int(r["y_bin"]) == 1 else "neg"] += 1
        manifest_checks[role] = {"rows": len(rows), "conjunction_label_errors": errs,
                                 "state_counts_by_task": {t: dict(state_counts[(role, t)]) for t in ["color_mismatch", "texture_mismatch"]}}
    checks["conjunction_exactly_solves_both_a3_8f_task_supports"] = bool(oracle_errors == 0 and total_rows > 0)
    # verify exact support state structure: color task only states 01 (y=0), 11 (y=1);
    # texture task only states 10 (y=0), 11 (y=1)
    support_ok = True
    for (role, task), cnt in state_counts.items():
        if task == "color_mismatch":
            if set(cnt.keys()) != {"01", "11"}:
                support_ok = False
        elif task == "texture_mismatch":
            if set(cnt.keys()) != {"10", "11"}:
                support_ok = False
    checks["a3_8f_task_supports_are_two_state_projection_of_conjunction"] = bool(support_ok)
    details["a3_8f_support_audit"] = {"manifest_checks": manifest_checks, "total_rows": total_rows,
                                      "oracle_conjunction_errors": oracle_errors,
                                      "task_rows": {f"{r}_{t}": v for (r, t), v in task_rows.items()}}
    # verify A3-8F training/model is task-agnostic (same feature-only model, no task/target metadata input)
    train_src = open(os.path.join(P, "a3_8f_train.py")).read()
    load_block = train_src[train_src.find("def load_data"):train_src.find("def weighted_sel_nll")]
    used_fields = sorted(set(re.findall(r'(?<![A-Za-z0-9_])r\["([^"]+)"\]', load_block)))
    checks["a3_8f_model_is_shared_task_agnostic_feature_only"] = bool(
        used_fields == ["slot1_feature_index", "slot2_feature_index", "weight_shape_equal", "y_bin"] and
        "task" not in used_fields and "color" not in used_fields and "texture" not in used_fields and
        "filename" not in used_fields and "shape" not in used_fields and
        "self.e_v = Encoder" in open(os.path.join(P, "a3_8b_core.py")).read() and
        "model(x1_tr[idx], x2_tr[idx])" in train_src and "model(x1_se, x2_se)" in train_src)
    details["a3_8f_training_input_audit"] = {"load_data_manifest_keys_referenced": used_fields,
                                             "model_forward_arguments": "two 512-D feature slots only",
                                             "single_shared_model_per_seed_arm": True}
    # verify historical A3-8F result summary qualification
    historical = a3_8f_analysis["primary"]
    details["historical_a3_8f_primary_preserved"] = {
        "status": a3_8f_analysis["verdict"]["status"],
        "FUSE2_raw_u_color": historical["arms"]["FUSE2"]["color_mismatch"]["mean"],
        "FUSE2_raw_u_texture": historical["arms"]["FUSE2"]["texture_mismatch"]["mean"],
        "FUSE2_raw_u_combined": historical["arms"]["FUSE2"]["combined"]["mean"],
        "interpretation_qualification": "A3-8F trained one shared task-agnostic binary model per seed/arm on both task supports; color_diff AND texture_diff exactly solves both supports. Historical metrics remain valid for that shared conjunction/ interaction surrogate, but do not establish two distinct target-specific interactions. No file changed.",
    }
    verify8f = json.load(open(os.path.join(R, "A3_8F_VERIFY_RECEIPT.json")))
    checks["historical_results_preserved_and_qualified"] = bool(
        verify8f["status"] == "A3_8F_VERIFY_VERIFIED" and all(verify8f["checks"].values()) and
        abs(historical["arms"]["FUSE2"]["color_mismatch"]["mean"] - 0.31893919102450907) < 1e-9 and
        abs(historical["arms"]["FUSE2"]["texture_mismatch"]["mean"] - 0.29915287005474717) < 1e-9)
    details["historical_a3_8f_verify_status"] = verify8f["status"]
    status = "A3_8G_AUDIT_VERIFIED" if all(checks.values()) else "A3_8G_AUDIT_FAILED"
    receipt = {"schema_version": "paper_a_a3_8g_audit_v1", "status": status, "date": "2026-12-27",
               "starting_head": head, "checks": checks, "details": details,
               "elapsed_s": time.time() - t0}
    with open(OUT, "w") as fh:
        json.dump(receipt, fh, indent=2, sort_keys=True)
    print(json.dumps({"status": status, "checks": checks, "n_task_supports": len(state_counts),
                      "oracle_errors": oracle_errors, "total_rows": total_rows,
                      "support_state_examples": {f"{r}_{t}": dict(c) for (r, t), c in list(state_counts.items())[:4]}}, indent=2))
    if status != "A3_8G_AUDIT_VERIFIED":
        sys.exit(1)


if __name__ == "__main__":
    main()
