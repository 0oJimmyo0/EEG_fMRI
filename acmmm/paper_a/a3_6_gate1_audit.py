"""A3-6 Gate 1: Adversarial novelty/implementation audit (CPU-only, no re-runs).

Reads primary-source metadata and A3-5 saved artifacts/receipts to audit:
  - skill activation evidence
  - primary literature transfer/hash manifest
  - preserved official pins
  - A3-5 chronology from git/commit/file mtimes and hashes
  - L2 vs MSCR gradient-routing code facts
  - schedule activation interval, selected epochs
  - gate/diagnostic magnitudes and effective penalty ratios
  - frozen MSCR/L2 grid saturation
  - multiplicity families and verdict-tree consistency
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import subprocess
from collections import Counter, defaultdict
from typing import Any

import numpy as np

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RECEIPTS = os.path.join(WORKTREE, "acmmm/paper_a/receipts")
DATA_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
REF_DIR = os.path.join(DATA_ROOT, "paper_a-a3_6/refs")
A35 = os.path.join(DATA_ROOT, "paper_a-a3_5")
A35_RUNS = os.path.join(A35, "runs")
ARMS = ("VANILLA", "MSCR_FULL", "MSCR_DOM_ONLY", "MSCR_SYN_ONLY", "INTACT_L2")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    skills = {}
    for name in ("source-driven-development", "verification-before-completion",
                 "systematic-debugging", "execution-efficiency"):
        p = f"/home/jiangm5/.agents/skills/{name}/SKILL.md"
        skills[name] = {"path": p, "lines": sum(1 for _ in open(p, "r", encoding="utf-8")),
                        "sha256": sha256_file(p)}

    refs = {}
    new_download_bytes = 0
    for f in sorted(os.listdir(REF_DIR)):
        if f.endswith(".pdf"):
            p = os.path.join(REF_DIR, f)
            sz = os.path.getsize(p)
            is_existing = (f == "mscr2610.24395v2.pdf")
            refs[f] = {"bytes": sz, "sha256": sha256_file(p),
                       "reused_existing_a3_5_reference": is_existing,
                       "text_extracted": os.path.exists(p[:-4] + ".txt"),
                       "text_bytes": os.path.getsize(p[:-4] + ".txt") if os.path.exists(p[:-4] + ".txt") else 0}
            if not is_existing:
                new_download_bytes += sz

    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=WORKTREE, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=WORKTREE, text=True).strip()
    commit_times = {}
    for label, rev in (("a3_5_gate01_commit", "9bfe01141e5940da679ff3b5ef366f4a6ba7472a"),
                       ("a3_5_results_commit", "e1cf32d678819f0b963cd208a221ce5f056b422b")):
        commit_times[label] = int(subprocess.check_output(["git", "show", "-s", "--format=%ct", rev], cwd=WORKTREE, text=True).strip())
    proto_path = os.path.join(WORKTREE, "acmmm/paper_a/A3_5_FROZEN_PROTOCOL.json")
    prep_path = os.path.join(RECEIPTS, "A3_5_GATE2_PREP_RECEIPT.json")
    freeze_path = os.path.join(RECEIPTS, "A3_5_FROZEN_PROTOCOL_RECEIPT.json")
    gate3_path = os.path.join(RECEIPTS, "A3_5_GATE3_RESULTS_RECEIPT.json")
    gate4_path = os.path.join(RECEIPTS, "A3_5_GATE4_VERIFY_RECEIPT.json")
    proto_mtime = int(os.stat(proto_path).st_mtime)
    prep_mtime = int(os.stat(prep_path).st_mtime)
    freeze_mtime = int(os.stat(freeze_path).st_mtime)
    run_files = sorted(glob.glob(A35_RUNS + "/seed*/*.npz"))
    first_run_mtime = min(int(os.stat(p).st_mtime) for p in run_files)
    last_run_mtime = max(int(os.stat(p).st_mtime) for p in run_files)
    gate3 = json.load(open(gate3_path, "r", encoding="utf-8"))
    gate4 = json.load(open(gate4_path, "r", encoding="utf-8"))
    proto = json.load(open(proto_path, "r", encoding="utf-8"))
    proto_sha = sha256_file(proto_path)
    chronology = {
        "git_head_at_audit": git_head,
        "tracked_worktree_clean": status == "",
        "commit_times_epoch": commit_times,
        "protocol_mtime_epoch": proto_mtime,
        "freeze_receipt_mtime_epoch": freeze_mtime,
        "prep_receipt_mtime_epoch": prep_mtime,
        "first_run_mtime_epoch": first_run_mtime,
        "last_run_mtime_epoch": last_run_mtime,
        "protocol_sha256": proto_sha,
        "protocol_sha_matches_gate3": proto_sha == gate3.get("protocol_sha256"),
        "protocol_sha_matches_gate4": proto_sha == gate4.get("protocol_sha256"),
        "gate01_commit_before_protocol": commit_times["a3_5_gate01_commit"] <= proto_mtime,
        "protocol_before_first_run": proto_mtime <= first_run_mtime,
        "freeze_receipt_before_prep": freeze_mtime <= prep_mtime,
        "results_commit_after_last_run": commit_times["a3_5_results_commit"] >= last_run_mtime,
        "no_outcomes_at_freeze_declared": proto.get("status") == "FROZEN_BEFORE_NEW_OUTCOMES",
    }

    # A3-5 runs audit (no retraining)
    pen_counts = defaultdict(Counter)
    dom_counts = defaultdict(Counter)
    epoch_all = defaultdict(list)
    epoch_gt20 = defaultdict(int)
    diag = defaultdict(list)
    eff_pen_ratio = defaultdict(list)
    n_cells = 0
    for p in run_files:
        fn = os.path.basename(p)
        dom = fn.split("_")[0]
        arm = next(a for a in ARMS if fn.endswith("_" + a + ".npz"))
        z = np.load(p)
        n_cells += 1
        pen = float(z["pen"])
        grid = [float(x) for x in proto["arms"][arm]["penalty_grid"]]
        if abs(pen - min(grid)) < 1e-12:
            pen_counts[arm]["min"] += 1
        if abs(pen - max(grid)) < 1e-12:
            pen_counts[arm]["max"] += 1
        pen_counts[arm]["n"] += 1
        dom_counts[(dom, arm)]["n"] += 1
        if abs(pen - max(grid)) < 1e-12:
            dom_counts[(dom, arm)]["max"] += 1
        ep = int(z["epoch"])
        epoch_all[arm].append(ep)
        if ep > 20:
            epoch_gt20[arm] += 1
        if arm.startswith("MSCR"):
            d = {k: float(z[k]) for k in ("diag_dom", "diag_syn", "diag_s1", "diag_s2", "diag_gate", "diag_l12", "diag_lref")}
            diag[(dom, arm)].append(d)
            # effective penalty at selected scale using diagnostic means
            if arm == "MSCR_FULL":
                base = proto["arms"][arm]["base_cfg"]
                lam_d = base["lambda_dom"] * pen
                lam_s = base["lambda_syn"] * pen
                eff = lam_d * d["diag_dom"] + lam_s * d["diag_syn"]
            elif arm == "MSCR_DOM_ONLY":
                base = proto["arms"][arm]["base_cfg"]
                eff = base["lambda_dom"] * pen * d["diag_dom"]
            else:
                base = proto["arms"][arm]["base_cfg"]
                eff = base["lambda_syn"] * pen * d["diag_syn"]
            l12 = max(d["diag_l12"], 1e-12)
            eff_pen_ratio[(dom, arm)].append(eff / l12)

    diag_summary = {}
    for k, rows in sorted(diag.items()):
        diag_summary[f"{k[0]}_{k[1]}"] = {
            name: {"mean": float(np.mean([r[name] for r in rows])),
                   "min": float(np.min([r[name] for r in rows])),
                   "max": float(np.max([r[name] for r in rows]))}
            for name in ("diag_dom", "diag_syn", "diag_s1", "diag_s2", "diag_gate", "diag_l12", "diag_lref")
        }
    eff_summary = {f"{k[0]}_{k[1]}": {
        "mean_eff_pen_over_joint_ce": float(np.mean(v)),
        "median": float(np.median(v)), "max": float(np.max(v)), "n": len(v),
    } for k, v in sorted(eff_pen_ratio.items())}
    schedule = {}
    for arm in ARMS:
        arr = np.asarray(epoch_all[arm])
        schedule[arm] = {
            "n": int(arr.size), "mean": float(arr.mean()), "median": float(np.median(arr)),
            "min": int(arr.min()), "max": int(arr.max()),
            "n_epoch_gt_20": int(epoch_gt20[arm]),
            "frac_epoch_gt_20": float(epoch_gt20[arm] / arr.size),
        }

    # multiplicity / decision trace audit
    # record protocol-declared multiplicity per family and verify primary Bonferroni multiplier on finite stats
    protocol_families = proto["inference_and_statistics"]["families"]
    fam_ms = {}
    for fam, v in gate3["families"].items():
        for name, blk in v.items():
            mvals = set()
            for k, st in blk.items():
                if isinstance(st, dict) and "p_two_nom" in st and "p_two_bonf" in st and st["p_two_nom"] > 0:
                    ratio = st["p_two_bonf"] / st["p_two_nom"]
                    # only reliable when not capped at 1.0
                    if st["p_two_bonf"] < 1.0:
                        mvals.add(round(ratio, 3))
            fam_ms[f"{fam}:{name}"] = sorted(mvals)
    primary_m = protocol_families["primary"]["m_bonf"]
    primary_ok = True
    for k in ("G_A", "G_B", "D_method"):
        st = gate3["families"]["primary"]["comm_B1026_raw_MSCR_FULL"][k]
        if st["p_two_nom"] > 0 and st["p_two_bonf"] < 1.0:
            primary_ok = primary_ok and abs(st["p_two_bonf"] / st["p_two_nom"] - primary_m) <= 1e-3
    multiplicity_audit = {
        "protocol_declared_families": protocol_families,
        "protocol_m_bonf_by_family": {f: vv.get("m_bonf") if isinstance(vv, dict) else None for f, vv in protocol_families.items()},
        "observed_uncapped_bonferroni_multipliers": fam_ms,
        "primary_matches_protocol_M2": bool(primary_m == 2 and primary_ok),
        "verdict_tree_branch": gate3["verdict_decision_trace"]["branch"],
        "verdict": gate3["verdict"],
        "verdict_variables": gate3["verdict_decision_trace"]["variables"],
        "gate4_verified": gate4.get("status") == "A3_5_GATE4_VERIFIED" and all(gate4.get("checks", {}).values()),
        "notes": [
            "Primary family M=2 over D_method,G_B; secondary families separately prespecified M=2/4.",
            "secondary_l2_cremad protocol registered raw_nll only (M=2); analyze also emitted calibrated NLL with M=2 as unregistered secondary sensitivity; primary verdict does not depend on it.",
            "No global Bonferroni across all exploratory contrasts; verdict uses primary M=2 variables only.",
        ],
    }

    # static code facts for gradient routing
    core = open(os.path.join(WORKTREE, "acmmm/paper_a/a3_5_mscr_core.py"), "r", encoding="utf-8").read()
    run = open(os.path.join(WORKTREE, "acmmm/paper_a/a3_5_run.py"), "r", encoding="utf-8").read()
    routing = {
        "mscr_fsr_branch_detaches_z_and_u": bool("z1d, z2d = z1.detach(), z2.detach()" in core and "u1.detach(), u2.detach()" in core),
        "mscr_fsr_loss_uses_detached_features_through_fuse": bool("mscr_terms_permuted(z1d, z2d, u1.detach(), u2.detach()" in core),
        "mscr_task_loss_all_groups": bool("F.cross_entropy(joint, y)" in core and "F.cross_entropy(u1, y)" in core and "F.cross_entropy(u2, y)" in core),
        "intact_l2_uses_joint_from_task_graph": bool("0.5 * torch.sum(joint ** 2, dim=1).mean()" in run and "loss = task + pen_v * (0.5 * torch.sum(joint ** 2, dim=1).mean())" in run),
        "interpretation": "INTACT_L2 penalizes ||joint logits||^2 through the task graph, so its gradient reaches both modality encoders and the fusion trunk/head (and through task loss all heads). MSCR FSR branch uses detached z1,z2 and detached unimodal logits, so FSR-only gradients reach fusion trunk/head only; encoders and unimodal heads are trained only by task CE. Thus the arms differ in gradient routing, not just scalar penalty shape.",
    }

    audit = {
        "skills_activation": skills,
        "reference_manifest": {"files": refs, "new_download_bytes_excluding_reused_mscr": new_download_bytes,
                               "cap_bytes": 30 * 1024 * 1024, "within_cap": new_download_bytes <= 30 * 1024 * 1024},
        "preserved_pins": {
            "MSCR": {"commit": "bba18bae0090819062a30e8b9517f2a141ca41f5", "paper": "arXiv:2610.24395v2"},
            "SynIB": {"commit": "3f3d3b86b7487a51175fe362e3b911ddd4c06e16", "paper": "arXiv:2606.09853"},
            "PID": {"commit": "a4d9eef88a389da8ac75bd6376c76404988332d0", "paper": "arXiv:2302.12247v5"},
            "CoMM": {"commit": "f1fc87f889892ac6d61ee31659e0f1c46c249d58"},
            "EMAP": {"commit": "b14bed3dbb4b2bba417fa4974f113506e596483c", "paper": "EMNLP 2020"},
        },
        "chronology": chronology,
        "a3_5_run_audit": {
            "n_cells": n_cells,
            "boundary_counts_by_arm": {a: dict(pen_counts[a]) for a in ARMS},
            "boundary_counts_by_domain_arm": {f"{k[0]}_{k[1]}": dict(v) for k, v in sorted(dom_counts.items())},
            "schedule": schedule,
            "gate_and_diagnostic_summary": diag_summary,
            "effective_penalty_over_joint_ce": eff_summary,
            "multiplicity_audit": multiplicity_audit,
            "gradient_routing_audit": routing,
        },
    }
    out = os.path.join(RECEIPTS, "A3_6_GATE1_NOVELTY_AUDIT_RECEIPT.json")
    json.dump(audit, open(out, "w", encoding="utf-8"), indent=2, sort_keys=True)
    print(json.dumps({
        "chronology": chronology,
        "saturation": audit["a3_5_run_audit"]["boundary_counts_by_arm"],
        "by_domain": audit["a3_5_run_audit"]["boundary_counts_by_domain_arm"],
        "schedule_frac_gt20": {a: schedule[a]["frac_epoch_gt_20"] for a in ARMS},
        "eff": eff_summary,
        "multiplicity_ok": multiplicity_audit["primary_matches_protocol_M2"],
    }, indent=2))


if __name__ == "__main__":
    main()
