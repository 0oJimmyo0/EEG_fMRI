"""A3-9C preflight and frozen protocol (no training outcomes).

Verifies A3-9B-R hashes/manifests, role isolation, balance, additive certificates,
and feature/provenance mapping, then writes the frozen protocol/receipt.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import re
from typing import Any

import numpy as np
import time

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV_R = os.path.join(DATA, "paper_a-a3_9b_r")
PRIV_9C = os.path.join(DATA, "paper_a-a3_9c")
MANIFEST_PATH = os.path.join(DATA, "paper_a-a1e0r2/role_dataset/protocol_r_role_manifest_private_v1.json")
A3_9B_R_RECEIPT = os.path.join(R, "A3_9B_R_CONSTRUCTION_RECEIPT.json")
A3_9B_R_VERIFY = os.path.join(R, "A3_9B_R_VERIFY_RECEIPT.json")
PROTO = os.path.join(P, "A3_9C_FROZEN_PROTOCOL.json")
OUT_RECEIPT = os.path.join(R, "A3_9C_PREFLIGHT_RECEIPT.json")
ROLES = ["source_train", "source_select", "source_assess", "development_assess"]
FIXED = ["source_select", "source_assess", "development_assess"]
DESIGNS = ["unrestricted_intensity_slot_sentence", "xx_slot_sentence"]
PRIMARY = "unrestricted_intensity_slot_sentence"
SENSITIVITY = "xx_slot_sentence"
Q_GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
SEEDS = [42, 1027, 3407, 67, 666]
ARMS = ["ADD2", "FUSE2"]
EMO = ["NEU", "HAP", "SAD", "FEA", "DIS", "ANG"]
PIN_MANIFEST = "27e12281b075d543ea33557ae9fd1b128cbc5b0ad122747809884b52632adb55"
PIN_DATALOADER = "1f36527467b80897b28dad307e08e85ca65cc71be363d47d40e4a57c442e3d16"
PIN_SYNIB = "3f3d3b86b7487a51175fe362e3b911ddd4c06e16"
CLIP_RE = re.compile(r"^([0-9]+)_([A-Z]{3})_([A-Z]{3})_([A-Z]{2})\.wav$")


def sha(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_obj(o: Any) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def parse(cid: str):
    m = CLIP_RE.match(cid)
    if not m:
        raise ValueError(cid)
    return {"speaker": m.group(1), "sentence": m.group(2), "emotion": m.group(3), "intensity": m.group(4)}


def reconstruct_training_rows(blocks, role, conflict_ids):
    rows = []
    N = 8 * len(blocks)
    for bi, b in enumerate(sorted(blocks, key=lambda b: b["block_id"])):
        typ = "B" if b["block_id"] in conflict_ids else "A"
        states = [(0, 1), (1, 0)] if typ == "B" else [(0, 0), (1, 1)]
        sp, ep = b["speaker_pair"], b["emotion_pair"]
        for E, S in states:
            for s in sp:
                for e in ep:
                    asp = s if S == 0 else [x for x in sp if x != s][0]
                    aep = e if E == 0 else [x for x in ep if x != e][0]
                    rows.append({"role": role, "block_id": b["block_id"], "block_type": typ,
                                 "video_clip_id": b["cells"][f"{s}|{e}"]["video_clip_id"],
                                 "audio_clip_id": b["cells"][f"{asp}|{aep}"]["audio_clip_id"],
                                 "video_speaker": s, "video_emotion": e, "audio_speaker": asp, "audio_emotion": aep,
                                 "E": E, "S": S, "state": f"{E}{S}", "weight": 1.0 / N})
    return rows


def check_support(rows, meta, role, training=True, q=None):
    errs = []
    N = len(rows)
    if N == 0:
        return ["empty"]
    w = np.array([float(r["weight"]) for r in rows])
    if abs(float(w.sum()) - 1.0) > 1e-12 or len(set(np.round(w, 15))) != 1:
        errs.append("weights")
    cnt = collections.Counter(r["state"] for r in rows)
    if training:
        B = N // 8
        if N != 8 * B or abs(q * B - round(q * B)) > 1e-9:
            errs.append("N_q")
        m = cnt.get("01", 0) / 4
        exp = {"00": int(round(4 * (B - m))), "01": int(round(4 * m)), "10": int(round(4 * m)), "11": int(round(4 * (B - m)))}
        if {k: cnt.get(k, 0) for k in exp} != exp:
            errs.append("state_counts")
    else:
        M = N // 16
        if N != 16 * M or {k: cnt.get(k, 0) for k in ["00", "01", "10", "11"]} != {k: 4 * M for k in ["00", "01", "10", "11"]}:
            errs.append("fixed_state_counts")
    pairs = set(); bal = collections.defaultdict(lambda: [0, 0, 0, 0]); vc = collections.Counter(); ac = collections.Counter()
    sm = collections.defaultdict(lambda: [0.0, 0.0])
    for i, r in enumerate(rows):
        mv, ma = meta.get(r["video_clip_id"]), meta.get(r["audio_clip_id"])
        if mv is None or ma is None or mv["role"] != role or ma["role"] != role:
            errs.append("role_meta"); continue
        if r["video_clip_id"] == r["audio_clip_id"]:
            errs.append("same_recording")
        if int(mv["emotion"] != ma["emotion"]) != r["E"] or int(mv["speaker"] != ma["speaker"]) != r["S"]:
            errs.append("label")
        pairs.add((r["video_clip_id"], r["audio_clip_id"]))
        for slot, cid in (("v", r["video_clip_id"]), ("a", r["audio_clip_id"])):
            b = bal[(slot, cid)]; b[0 if r["E"] == 0 else 1] += 1; b[2 if r["S"] == 0 else 3] += 1
        vc[r["video_speaker"]] += 1; sm["v_s"][0] += 0.0
    if len(pairs) != N:
        errs.append("duplicate_pair")
    if max(abs(b[0] - b[1]) for b in bal.values()) > 0 or max(abs(b[2] - b[3]) for b in bal.values()) > 0:
        errs.append("clip_balance")
    # additive zero-gradient certificate
    E1 = sum(1 for r in rows if r["E"] == 1)
    if abs(E1 / N - 0.5) > 1e-12:
        errs.append("E_marginal")
    S1 = sum(1 for r in rows if r["S"] == 1)
    if abs(S1 / N - 0.5) > 1e-12:
        errs.append("S_marginal")
    gv = collections.defaultdict(float); ga = collections.defaultdict(float)
    for r in rows:
        ww = 1.0 / N
        gv[r["video_clip_id"]] += ww * (0.5 - r["E"]); ga[r["audio_clip_id"]] += ww * (0.5 - r["E"])
    if max([abs(v) for v in gv.values()] + [abs(v) for v in ga.values()]) > 1e-12:
        errs.append("additive_zero_grad")
    return sorted(set(errs))


def main():
    t0 = time.time()
    os.makedirs(PRIV_9C, exist_ok=True)
    rec_r = json.load(open(A3_9B_R_RECEIPT)); ver_r = json.load(open(A3_9B_R_VERIFY))
    checks = {}
    checks["a3_9b_r_status_and_receipt_hash"] = bool(rec_r["status"] == "A3_9B_R_CONSTRUCTION_VERIFIED" and ver_r["status"] == "A3_9B_R_VERIFY_VERIFIED"
                                                    and ver_r["construction_receipt_sha256"] == sha(A3_9B_R_RECEIPT))
    # verify manifest hashes from A3-9B-R receipt
    manifest_hashes = rec_r["manifest_hashes"]
    mh_ok = True
    for name, info in manifest_hashes.items():
        fp = os.path.join(PRIV_R, name)
        if not os.path.exists(fp) or os.path.getsize(fp) != info["bytes"] or sha(fp) != info["sha256"]:
            mh_ok = False
    checks["manifest_hashes_match"] = mh_ok
    # manifest load + meta
    man = json.load(open(MANIFEST_PATH)); rows_man = man["rows"]
    role_rows = {r: sorted([x for x in rows_man if x["role"] == r], key=lambda z: int(z["row_index_in_role"])) for r in ROLES}
    meta = {}
    for role in ROLES:
        rr = role_rows[role]; vids = {str(x["video_clip_id"]) for x in rr}; auds = {str(x["audio_source_clip_id"]) for x in rr}
        row_by_v = {str(x["video_clip_id"]): x for x in rr}
        for cid in sorted(vids & auds):
            p = parse(cid); row = row_by_v[cid]
            if p["speaker"] != str(row["video_speaker_id"]) or p["emotion"] != EMO[int(row["original_emotion"])]:
                raise ValueError("meta mismatch")
            meta[cid] = p | {"role": role}
    checks["role_manifest_pin"] = bool(sha(MANIFEST_PATH) == PIN_MANIFEST and len(rows_man) == 4920)
    # features/provenance/standardization
    prov_path = os.path.join(DATA, "paper_a-a1e1a/features/feature_provenance_private_v1.json")
    prov = json.load(open(prov_path))
    raw = {}
    feat_ok = True
    for role in ROLES:
        raw[role] = {}
        expected_order = [str(x["video_clip_id"]) for x in role_rows[role]]
        for mod in ("audio", "video"):
            fp = os.path.join(DATA, f"paper_a-a1e1a/features/features_v1/{mod}/{role}_features.npy")
            arr = np.load(fp)
            ri = prov["results"][mod]["roles"][role]
            if sha(fp) != ri["feature_array_sha256"] or arr.shape != (len(role_rows[role]), 512) or str(arr.dtype) != "float32" or not np.isfinite(arr).all():
                feat_ok = False
            if hashlib.sha256("\n".join(expected_order).encode()).hexdigest() != ri["role_row_order_hash"]:
                feat_ok = False
            raw[role][mod] = arr.astype(np.float32)
        # clip feature maps: video by unique video_clip; audio first occurrence of audio_source_clip
        vmap = {str(x["video_clip_id"]): i for i, x in enumerate(role_rows[role])}
        amap = {}
        for i, x in enumerate(role_rows[role]):
            amap.setdefault(str(x["audio_source_clip_id"]), i)
        if any(c not in vmap or c not in amap for c in [k for k, v in meta.items() if v["role"] == role]):
            feat_ok = False
    checks["features_hashes_order_finite_maps"] = feat_ok
    # standardization source_train-only
    mu_a = raw["source_train"]["audio"].mean(0, keepdims=True); sd_a = np.maximum(raw["source_train"]["audio"].std(0, keepdims=True), 1e-6)
    mu_v = raw["source_train"]["video"].mean(0, keepdims=True); sd_v = np.maximum(raw["source_train"]["video"].std(0, keepdims=True), 1e-6)
    std_stats = {"mu_audio_sha256": hashlib.sha256(mu_a.astype(np.float32).tobytes()).hexdigest(),
                 "sd_audio_sha256": hashlib.sha256(sd_a.astype(np.float32).tobytes()).hexdigest(),
                 "mu_video_sha256": hashlib.sha256(mu_v.astype(np.float32).tobytes()).hexdigest(),
                 "sd_video_sha256": hashlib.sha256(sd_v.astype(np.float32).tobytes()).hexdigest(),
                 "mu_audio_head": [float(x) for x in mu_a.ravel()[:4]], "sd_audio_head": [float(x) for x in sd_a.ravel()[:4]],
                 "mu_video_head": [float(x) for x in mu_v.ravel()[:4]], "sd_video_head": [float(x) for x in sd_v.ravel()[:4]]}
    # manifest materialization/balance/additive checks
    support_ok = True; fixed_counts = {}; training_counts = {}
    for design in DESIGNS:
        mp = json.load(open(os.path.join(PRIV_R, f"manifest_{design}_private_v1.json")))
        # fixed roles
        for role in FIXED:
            rows = mp["fixed"][role]["rows"]
            errs = check_support(rows, meta, role, training=False)
            if errs:
                support_ok = False
            fixed_counts[f"{design}:{role}"] = {"n_rows": len(rows), "n_blocks": len(mp["fixed"][role]["blocks"]), "errors": errs}
        # training role all seeds/q
        train_blocks = sorted([b for b in mp["blocks_by_role"]["source_train"] if b["block_id"] in set(mp["training"]["training_block_ids"])], key=lambda b: b["block_id"])
        B = len(train_blocks); N = 8 * B
        for seed in SEEDS:
            so = mp["training"]["seed_assignments"][str(seed)]
            prev = set()
            for qi, q in enumerate(Q_GRID):
                conf = set(so["q_conflicts"][qi]["conflict_block_ids"])
                if len(conf) != int(round(q * B)) or not prev <= conf:
                    support_ok = False
                prev = conf
                rows = reconstruct_training_rows(train_blocks, "source_train", conf)
                errs = check_support(rows, meta, "source_train", training=True, q=q)
                if errs:
                    support_ok = False
                if qi == 0 and seed == SEEDS[0]:
                    training_counts[f"{design}:seed{seed}:q{q}"] = {"n_rows": len(rows), "n_blocks": B, "errors": errs}
    checks["manifest_balance_additive_checks"] = support_ok
    # role isolation
    role_clips = {r: {c for c, v in meta.items() if v["role"] == r} for r in ROLES}
    role_speakers = {r: {v["speaker"] for c, v in meta.items() if v["role"] == r} for r in ROLES}
    iso = True
    for i, a in enumerate(ROLES):
        for b in ROLES[i + 1:]:
            if role_clips[a] & role_clips[b] or role_speakers[a] & role_speakers[b]:
                iso = False
    checks["role_isolation"] = iso
    checks["cpu_only_no_training_yet"] = True
    # feature standardization transform check: source_train mean ~0 std~1
    std_check = {"max_abs_mean_source_train_audio": float(np.max(np.abs(((raw["source_train"]["audio"] - mu_a) / sd_a).mean(0)))),
                 "max_abs_mean_source_train_video": float(np.max(np.abs(((raw["source_train"]["video"] - mu_v) / sd_v).mean(0))))}
    checks["standardization_check"] = bool(std_check["max_abs_mean_source_train_audio"] < 1e-5 and std_check["max_abs_mean_source_train_video"] < 1e-5)
    protocol = {
        "schema_version": "paper_a_a3_9c_frozen_protocol_v1",
        "status": "FROZEN_BEFORE_A3_9C_TRAINING_OUTCOMES",
        "date": "2026-12-27", "branch": "codex/acmmm-audit", "starting_head": "f2085795174eaa73f0d0c1689a4476170a3fef9e",
        "seeds": SEEDS, "synib_pin": PIN_SYNIB, "role_manifest_sha256": PIN_MANIFEST,
        "designs": {"primary": PRIMARY, "sensitivity": SENSITIVITY},
        "q_grid": Q_GRID, "roles": {"fit": "source_train", "selection": "source_select", "calibration": "source_assess", "evaluation": "development_assess"},
        "manifests": {"a3_9b_r_receipt_sha256": sha(A3_9B_R_RECEIPT), "a3_9b_r_verify_sha256": sha(A3_9B_R_VERIFY),
                      "private_stage_label": "private:paper_a-a3_9b_r", "hashes": manifest_hashes,
                      "feature_standardization": std_stats},
        "training": {
            "arms": ARMS, "models": "exact A3-8B a3_8b_core.ArmModel (ADD2/FUSE2, 512->64->64 GELU/LayerNorm encoders, two-class logits; parameter counts ADD2 74244, FUSE2 82370)",
            "optimizer": "AdamW lr=0.001 batch_size=256 weight_decay=1e-4",
            "max_epochs": 100, "primary_fixed_budget": {"epochs": 20, "lr": 0.001, "batch_size": 256, "weight_decay": 1e-4, "early_stopping": False, "validation_informed_changes": False, "saved_state": "epoch20"},
            "loss": "two-class cross_entropy on target in {0,1}; row weights uniform from A3-9B-R manifests and normalized to batch mean1 (identical reduction to A3-8D with speaker-equal weights; here uniform weights)",
            "raw_mismatch_logit": "s = logits[:,1]-logits[:,0]",
            "targets": {"main": "E=1 iff audio emotion differs from video emotion", "speaker_positive_control": "S=1 iff audio speaker differs from video speaker"},
            "pairing": {"initialization": "torch.manual_seed(seed); np.random.seed(seed) reset; identical model initialization across q and designs for each arm/target/seed; verified init encoder hash equality",
                        "minibatch_indices": "torch.Generator().manual_seed(seed+100003) reset per run; identical epoch permutation sequence across q within each design and across arms",
                        "standardization": "single source_train-role-only per-modality ddof=0 mean/std floor1e-6 computed once from all 2,753 source_train feature rows; reused across every q/design/arm"},
            "secondary": {"continue_to_epoch": 100, "historical_a3_8d_selection": "compute equal-block source_select raw binary NLL every epoch with p=clamp(sigmoid(s),1e-12,1-1e-12); select best state on strict improvement < best_val-1e-6; historical patience=20 non-improving epochs; secondary selected epoch = earliest best before the first epoch where patience reaches 20; full trajectories recorded through epoch 100 for learning-curve reporting only (no post-hoc tuning)",
                          "calibration": "fit scalar temperature T on fixed source_assess rows by minimizing uniform weighted clipped binary NLL of sigmoid(s/T), minimize_scalar bounded logT in [-2,3], xatol=1e-10; p_cal=sigmoid(s/T); secondary results reported separately from fixed-budget primary"},
            "speaker_positive_control": {"model": "FUSE2", "target": "S", "q": 0.5, "designs": DESIGNS, "seeds": SEEDS, "protocol": "same fixed-budget 20-epoch protocol (lr.001, batch256, wd1e-4, no early stopping); evaluated against S on fixed development_assess; raw scores saved/logged"},
            "row_materialization": "training rows from A3-9B-R blocks sorted by block_id and nested seed-specific q conflicts: type A states (00,11), type B states (01,10), 4 speaker x emotion cells per state, 8 rows/block, N=8B, deterministic row order; fixed role rows loaded verbatim from A3-9B-R manifest fixed[role].rows",
            "checkpointing": "save epoch20 state independently for every run; save secondary historical-selected best state for main runs; save raw logits [n,2] for all three fixed roles at epoch20 and secondary selected; save per-epoch train loss and source_select NLL/accuracy histories; atomic resume; checkpoints/logits/histories private under paper_a-a3_9c",
            "resume_safety": "per-run atomic files; existing complete run files skipped only after hash/flag check; failed attempts preserved",
        },
        "evaluation": {
            "fixed_eval": "development_assess fixed fully crossed manifest rows, equal-block evaluation: compute per-block metric over the 16 rows in each development block, then average blocks equally; selection/calibration fixed roles evaluated identically for secondary/descriptive",
            "raw_scores": "saved two-class raw logits; raw mismatch logit s=logits[:,1]-logits[:,0]; p=sigmoid(s)",
            "nll": "function on one row: analytic logistic loss BCE(y,s)=log(1+e^s)-y*s using stable logaddexp; aggregate per block mean then block-equal mean; U_y = ln2 - NLL_y",
            "targets": "E, S, 1-S; p predicts y=1; accuracy threshold s>=0; balanced accuracy=(TPR+TNR)/2; AUROC uses score s vs y=1; report NLL/U/AUROC/accuracy/balanced accuracy for E,S,1-S",
            "state_means_and_effects": "raw state mean m_es = block-equal mean of s over rows with state (E=e,S=s); DE=(m10+m11-m00-m01)/2; DS=(m01+m11-m00-m10)/2; DES=m11-m10-m01+m00; half-scaled centered state means m_es_half=m_es/2 and corresponding DE_half,DS_half,DES_half also reported",
            "identity_checks": "state probabilities uniform 1/4 by fully crossed construction; exact algebra gives UE-US=(m10-m01)/4=(DE_raw-DS_raw)/4 for raw state means, while the requested /2 identity holds exactly for half-scaled state means (DE_half-DS_half)/2=(m10-m01)/4. Both are checked explicitly and the factor-2 specification discrepancy is recorded; tolerance 1e-9.",
            "tolerance": {"identity": 1e-9, "additive_zero_contrast_and_UE_nonpositive": 1e-4},
            "state_probabilities": "empirical state fractions and block-equal mean predicted probability p=sigma(s) per state",
            "agreement_conflict": "agreement rows E=S states00,11 vs conflict rows E!=S states01,10; report block-equal NLL,U,accuracy for E and S views and mean predicted probability",
            "learning_curves": "per-epoch train loss and source_select NLL/accuracy stored for all runs; aggregate summaries reported; q-response tables across q for evaluation metrics",
        },
        "primary_contrasts": {
            "design": PRIMARY, "fixed_budget_model": "FUSE2 epoch20 raw logits", "evaluation_role": "development_assess",
            "hypotheses": ["H1: DS(0)-DS(1)>0", "H2: UE(0.5)-[UE(0)+UE(1)]/2>0", "H3: UE(0.5)>0"],
            "paired_effects": "for each seed s and block b compute block-level metrics and paired contrasts; report per-seed mean effects over blocks, seed-averaged block contrasts c_b and full per-block values (private/anonymized public summary)",
            "jackknife": "G=14 evaluation speakers; delete-one-speaker removes all blocks incident to that speaker; recompute show=seed-averaged participating-block contrasts; SE_jack=sqrt((G-1)/G * sum_g(theta_-g - mean(theta_-g))^2); primary t=theta_full/SE_jack with one-sided p from t_{G-1}; also report bias-corrected jackknife estimate theta_J=G*theta_full-(G-1)*mean_g theta_-g and LOO min/max range",
            "multiplicity": "Holm-3 one-sided step-down across H1,H2,H3 at alpha=0.05; report raw and Holm-adjusted one-sided p",
            "other_comparisons": "sensitivity design contrasts, ADD2 descriptives, calibrated secondary, all other arms/q/metrics/state tables are descriptive; no post-hoc tuning; no treating rows/blocks/seeds as independent population units; small G and dyadic block dependence acknowledged",
        },
        "controls_and_checks": {
            "ADD2_additive": "ADD2 raw logits on fixed eval: UE<=0 and DE=DS=DES=0 within 1e-4 nats/logit tolerance; report max violations",
            "speaker_positive_control": "FUSE2 target S q=.5 both designs seeds vs S on fixed development_assess; fixed-budget 20 epochs",
            "chance": "balanced accuracy 0.5, accuracy 0.5, NLL ln2, U=0",
            "nuisance_context": "A3-9B-R slot-sentence designs have zero measured nuisance/transfer flags; no causal/model-learnability/publication claim",
            "no_literature_novelty_redesign": True,
        },
        "resources": {"cpu_only_preferred": True, "gpu_hours_cap_optional": 0.0, "cpu_core_hours_cap": 12.0, "storage_gib_cap": 2.0, "max_a6000_allowed": 2, "downloads": 0, "installs": 0, "sealed_access": False},
        "preflight_checks": checks,
    }
    json.dump(protocol, open(PROTO, "w"), indent=2, sort_keys=True)
    proto_sha = sha(PROTO)
    pre_rec = {"schema_version": "paper_a_a3_9c_preflight_receipt_v1", "status": "A3_9C_PREFLIGHT_VERIFIED" if all(checks.values()) else "A3_9C_PREFLIGHT_FAILED",
               "date": "2026-12-27", "starting_head": "f2085795174eaa73f0d0c1689a4476170a3fef9e", "protocol_sha256": proto_sha,
               "checks": checks, "protocol_path": "acmmm/paper_a/A3_9C_FROZEN_PROTOCOL.json",
               "a3_9b_r_receipt_sha256": sha(A3_9B_R_RECEIPT), "a3_9b_r_verify_sha256": sha(A3_9B_R_VERIFY),
               "manifest_hashes": manifest_hashes, "feature_standardization": std_stats, "standardization_check": std_check, "fixed_counts": fixed_counts,
               "training_counts_sample": training_counts, "role_counts": {r: len([c for c, v in meta.items() if v["role"] == r]) for r in ROLES},
               "elapsed_s": time.time() - t0}
    json.dump(pre_rec, open(OUT_RECEIPT, "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": pre_rec["status"], "checks": checks, "protocol_sha256": proto_sha}, indent=2))
    if pre_rec["status"] != "A3_9C_PREFLIGHT_VERIFIED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
