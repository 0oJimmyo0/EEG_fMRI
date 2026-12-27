"""A3-8D preflight, reuse checks and analytical diagnostic verification.

No training/outcomes are produced here. Verifies A3-8C manifests/weights and
A3-8B architectures/checkpoints, then proves/verifies U/C/NLL identities and
additive bounds before freezing the training protocol.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
STAGE8C = os.path.join(DATA, "paper_a-a3_8c")
STAGE8D = os.path.join(DATA, "paper_a-a3_8d")
QDIR = os.path.join(STAGE8C, "quartets")
OUT = os.path.join(R, "A3_8D_PREFLIGHT_DIAGNOSTICS_RECEIPT.json")
MANIFEST = os.path.join(DATA, "paper_a-a1e0r2/role_dataset/protocol_r_role_manifest_private_v1.json")
SEEDS = [42, 1027, 3407, 67, 666]
ROLES = ["source_train", "source_select", "source_assess", "development_assess"]
VARIANTS = ["primary", "sentence", "intensity"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def logcosh_np(x):
    ax = np.abs(x)
    return ax + np.log1p(np.exp(-2.0 * ax)) - math.log(2.0)


def direct_bce(s, y):
    # stable softplus(s)-y*s
    return np.logaddexp(0.0, s) - y * s


def diagnostics():
    rng = np.random.default_rng(20261227)
    max_identity_err = 0.0; max_u_err = 0.0
    max_add_c = 0.0; min_add_nll = float("inf"); max_add_u = -float("inf")
    additive_rank_cases = 0; additive_rank_impossible = True
    for _ in range(2000):
        # random quartet scores s = [s00,s01,s10,s11]
        s = rng.normal(0.0, 2.0, size=4)
        y = np.array([0, 1, 1, 0], dtype=np.float64)
        nll = float(np.mean(direct_bce(s, y)))
        C = float(s[1] + s[2] - s[0] - s[3])
        nll_formula = math.log(2.0) - C / 8.0 + float(np.mean(logcosh_np(s / 2.0)))
        max_identity_err = max(max_identity_err, abs(nll - nll_formula))
        U_direct = math.log(2.0) - nll
        U_formula = C / 8.0 - float(np.mean(logcosh_np(s / 2.0)))
        max_u_err = max(max_u_err, abs(U_direct - U_formula))
        # random additive logits s_ij = u_i + v_j, index [00,01,10,11]
        u = rng.normal(0.0, 2.0, size=2); v = rng.normal(0.0, 2.0, size=2)
        sa = np.array([u[0] + v[0], u[0] + v[1], u[1] + v[0], u[1] + v[1]])
        Ca = float(sa[1] + sa[2] - sa[0] - sa[3])
        max_add_c = max(max_add_c, abs(Ca))
        nlla = float(np.mean(direct_bce(sa, y)))
        min_add_nll = min(min_add_nll, nlla)
        max_add_u = max(max_add_u, math.log(2.0) - nlla)
        rank = bool(min(sa[1], sa[2]) > max(sa[0], sa[3]))
        additive_rank_cases += 1
        additive_rank_impossible = additive_rank_impossible and (not rank)
    return {
        "identity_max_abs_err": max_identity_err,
        "u_identity_max_abs_err": max_u_err,
        "additive_C_max_abs": max_add_c,
        "additive_min_nll": min_add_nll,
        "additive_max_u": max_add_u,
        "additive_strict_ranking_cases": additive_rank_cases,
        "additive_strict_ranking_impossible_observed": additive_rank_impossible,
        "proofs": {
            "nll_identity": "For y=0 diagonal, loss=log(1+e^s)=s/2+ln2+logcosh(s/2); for y=1 off-diagonal, loss=log(1+e^-s)=-s/2+ln2+logcosh(s/2). Mean over two positives and two negatives gives ln2 - (s01+s10-s00-s11)/8 + mean logcosh(s/2).",
            "u_identity": "U=ln2-NLL=C/8-mean logcosh(s/2); hence U>0 iff interaction benefit C/8 exceeds mean logcosh magnitude penalty.",
            "additive_bounds": "For s_ij=u_i+v_j, C=0 identically; logcosh>=0 gives NLL=ln2+mean logcosh(s/2)>=ln2 and U<=0. Strict ranking min(s01,s10)>max(s00,s11) implies s01>s00 and s10>s11, hence C>0, contradicting C=0; additive strict ranking is impossible.",
            "additive_max_accuracy": "For additive binary logits the 2x2 cross sum identity forbids all four strict label inequalities, so at most 3/4=75% strict accuracy; already certified in A3-8C.",
        },
    }


def main():
    t0 = time.time()
    os.makedirs(STAGE8D, exist_ok=True)
    for sub in ("logs", "candidates", "models", "selected", "eval"):
        os.makedirs(os.path.join(STAGE8D, sub), exist_ok=True)
    checks = {}; details = {}
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=WORKTREE, text=True).strip()
    remote = subprocess.check_output(["git", "ls-remote", "origin", "refs/heads/codex/acmmm-audit"], cwd=WORKTREE, text=True).split()[0]
    tracked = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=WORKTREE, text=True).strip()
    checks["clean_tracked_tree_and_matching_remote"] = bool(head == remote and tracked == "")
    details["starting_head"] = head
    # skills
    skills = {}
    for s in ["source-driven-development", "verification-before-completion", "systematic-debugging",
              "execution-efficiency", "karpathy-guidelines"]:
        p = os.path.expanduser(f"~/.agents/skills/{s}/SKILL.md")
        skills[s] = {"path": f"~/.agents/skills/{s}/SKILL.md", "sha256": sha(p),
                     "lines": len(open(p).read().splitlines()), "exists": os.path.exists(p)}
    checks["all_skills_present"] = all(v["exists"] for v in skills.values())
    details["skills"] = skills
    details["documents_read"] = ["AGENTS.md", "MEMORY.md", "acmmm/paper_a/A3_8D_PROPOSED_DESIGN.md",
                                 "acmmm/paper_a/A3_8C_SCIENTIFIC_REPORT.md", "acmmm/paper_a/A3_8C_FROZEN_PROTOCOL.json",
                                 "acmmm/paper_a/A3_8B_FROZEN_PROTOCOL.json", "acmmm/paper_a/a3_8b_core.py",
                                 "acmmm/paper_a/a3_8b_train_eval.py"]
    # SynIB pin preserved
    synib = os.path.join(DATA, "paper_a-a1q/refs/SynIB")
    synib_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=synib, text=True).strip()
    synib_dl = os.path.join(synib, "src/synib/mydatasets/Irony_Cremad/dataloader.py")
    checks["synib_pin_preserved"] = bool(synib_head == "3f3d3b86b7487a51175fe362e3b911ddd4c06e16" and sha(synib_dl) == "1f36527467b80897b28dad307e08e85ca65cc71be363d47d40e4a57c442e3d16")
    details["synib_clone_head"] = synib_head
    # A3-8C frozen protocol and manifests
    p8c = os.path.join(P, "A3_8C_FROZEN_PROTOCOL.json")
    fr8c = json.load(open(os.path.join(R, "A3_8C_FROZEN_PROTOCOL_RECEIPT.json")))
    proto8c = json.load(open(p8c))
    checks["a3_8c_protocol_hash"] = bool(sha(p8c) == fr8c["protocol_sha256"])
    manifest_info = json.load(open(os.path.join(R, "A3_8C_CONSTRUCTION_RECEIPT.json")))["manifest_files"]
    manifest_ok = True; weights_ok = True; constraints_ok = True
    manifests = {}
    for role in ROLES:
        for variant in VARIANTS:
            key = f"{role}_{variant}"
            path = os.path.join(QDIR, f"{role}_{variant}.json")
            if sha(path) != manifest_info[key]["sha256"]:
                manifest_ok = False
            obj = json.load(open(path)); rows = obj["rows"]
            manifests[(role, variant)] = rows
            w = np.asarray([r["weight_speaker_equal"] for r in rows], dtype=float)
            if len(rows) != manifest_info[key]["n_rows"] or abs(float(w.sum()) - 1.0) > 1e-12:
                weights_ok = False
            q_ok = True
            for q in sorted(set(r["quartet_index"] for r in rows)):
                qr = [r for r in rows if r["quartet_index"] == q]
                ws = [r["weight_speaker_equal"] for r in qr]
                if len(qr) != 4 or max(ws) - min(ws) > 1e-15 or sum(r["y_bin"] for r in qr) != 2:
                    q_ok = False
                if len({r["V_clip"] for r in qr} | {r["A_clip"] for r in qr}) != 4:
                    q_ok = False
            # speaker-equal total
            sp_tot = collections.defaultdict(float)
            for r in rows:
                sp_tot[r["speaker"]] += r["weight_speaker_equal"]
            nspk = len(sp_tot)
            if any(abs(v - 1.0 / nspk) > 1e-12 for v in sp_tot.values()):
                weights_ok = False
            constraints_ok = constraints_ok and q_ok
    checks["a3_8c_manifest_hashes"] = bool(manifest_ok)
    checks["quartet_weights_verified"] = bool(weights_ok)
    checks["quartet_constraints_verified"] = bool(constraints_ok)
    # speaker/clip isolation across roles using primary manifests
    role_spk = {r: set(x["speaker"] for x in manifests[(r, "primary")]) for r in ROLES}
    role_clips = {r: set([x["V_clip"] for x in manifests[(r, "primary")]] + [x["A_clip"] for x in manifests[(r, "primary")]]) for r in ROLES}
    overlap = {}
    for i, a in enumerate(ROLES):
        for b in ROLES[i + 1:]:
            overlap[f"{a}|{b}"] = {"speakers": len(role_spk[a] & role_spk[b]), "clips": len(role_clips[a] & role_clips[b])}
    checks["role_speaker_clip_isolation"] = all(v["speakers"] == 0 and v["clips"] == 0 for v in overlap.values())
    details["role_isolation"] = overlap
    # A3-8B architecture/checkpoint preservation
    sys.path.insert(0, P)
    import a3_8b_core as C8
    param_counts = {}
    for arm in C8.ARMS:
        m = C8.ArmModel(arm)
        param_counts[arm] = int(sum(p.numel() for p in m.parameters()))
    expected_params = {"ADD2": 74244, "ADD7": 74894, "ADD7_BIN": 74894, "FUSE2": 82370, "FUSE7": 82695}
    checks["a3_8b_architecture_param_counts"] = bool(param_counts == expected_params)
    details["arch_param_counts"] = param_counts
    assets = json.load(open(os.path.join(R, "A3_8C_FROZEN_A3_8B_ASSETS_RECEIPT.json")))
    ckpt_ok = all(sha(os.path.join(DATA, e["checkpoint_relative"])) == e["checkpoint_sha256"]
                  for e in assets["entries"].values())
    checks["a3_8b_checkpoints_preserved"] = bool(ckpt_ok and len(assets["entries"]) == 25)
    details["frozen_a3_8b_assets_receipt_sha256"] = sha(os.path.join(R, "A3_8C_FROZEN_A3_8B_ASSETS_RECEIPT.json"))
    details["previous_development_exposure"] = {
        "features": "A1E1A frozen 512-D audio/video backbones trained on source_train (2,753 rows) and checkpoint-selected on source_select (628 rows); no source_assess/development labels used for backbone training/selection.",
        "historical_eval":"source_assess and development_assess features were evaluated in A1E1B/A1E1C/A3-4/A3-4R/A3-5/A3-6R/A3-8B/A3-8C.",
        "a3_8d_scope":"Train only on source_train primary quartet rows; select on source_select primary; calibrate/adjust only on source_assess primary; development_assess labels untouched until final evaluation. No backbone training or new features.",
        "statements": ["A3-8D is a prospective matched-quartet training experiment on previously exposed cached features, not a pristine unseen dataset.",
                       "A3-8B original checkpoints remain frozen controls; A3-8D new checkpoints are separate and never overwrite A3-8B artifacts.",
                       "A3-8C claim distinctions (metadata predictability vs neural exploitation; distribution-shift sensitivity not causal) remain in force."]
    }
    # analytical diagnostics
    diag = diagnostics()
    checks["analytical_identity_exact"] = bool(diag["identity_max_abs_err"] <= 1e-12 and diag["u_identity_max_abs_err"] <= 1e-12)
    checks["additive_bounds_and_ranking_impossibility"] = bool(diag["additive_C_max_abs"] <= 1e-12 and diag["additive_min_nll"] >= math.log(2) - 1e-12 and diag["additive_max_u"] <= 1e-12 and diag["additive_strict_ranking_impossible_observed"])
    details["analytical_diagnostics"] = diag
    status = "A3_8D_PREFLIGHT_VERIFIED" if all(checks.values()) else "A3_8D_PREFLIGHT_FAILED"
    rec = {"schema_version": "paper_a_a3_8d_preflight_v1", "status": status, "date": "2026-12-27",
           "starting_head": head, "checks": checks, "details": details, "elapsed_s": time.time() - t0,
           "note": "Preflight/diagnostics only; no training outcomes produced."}
    json.dump(rec, open(OUT, "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": status, "checks": checks,
                      "identity_err": diag["identity_max_abs_err"], "additive_min_nll": diag["additive_min_nll"],
                      "elapsed_s": rec["elapsed_s"]}, indent=2))
    if status != "A3_8D_PREFLIGHT_VERIFIED":
        sys.exit(1)


if __name__ == "__main__":
    main()
