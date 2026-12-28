"""A3-10B outcome-blind k10 shape-matched schedule extension, verification, and protocol freeze.

Reuses A3-10A inventories, background, k1/k170 schedules, features, standardization, and fixed roles.
Adds versioned k10_shape_matched schedules (for every k170 update, selects the unique nested k10 block
of identical shape) while preserving original A3-10A round-robin k10 schedules as FUSE2 sensitivity.
Freezes A3_10B_FROZEN_PROTOCOL.json before any training or scoring.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import math
import os
import time

import numpy as np

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV_10A = os.path.join(DATA, "paper_a-a3_10a")
PRIV_10B = os.path.join(DATA, "paper_a-a3_10b")
PRIV_9D = os.path.join(DATA, "paper_a-a3_9d")
PRIV_9E = os.path.join(DATA, "paper_a-a3_9e")
PRIV_8F = os.path.join(DATA, "paper_a-a3_8f")
PRIV_8G = os.path.join(DATA, "paper_a-a3_8g")
SUP_9D = os.path.join(PRIV_9D, "comm_supports_private")

SEEDS = [42, 1027, 3407, 67, 666]
DIRECTIONS = ["up", "down"]
ASSIGNMENTS = [0, 1, 2]
KS = [1, 10, 170]
ALPHAS = [0.01, 0.10]
TARGETS = ["color_diff", "texture_diff"]
ARMS = ["FUSE2", "ADD2"]
PRIMARY_EPOCHS = [1, 2, 5, 10, 20]
STARTING_HEAD = "a2521ead83614f91ff4c244e0696b6f35b573807"
COMM_PIN = "f1fc87f889892ac6d61ee31659e0f1c46c249d58"
SYNIB_PIN = "3f3d3b86b7487a51175fe362e3b911ddd4c06e16"
LN2 = math.log(2.0)

PROTO_PATH = os.path.join(P, "A3_10B_FROZEN_PROTOCOL.json")
FREEZE_RECEIPT_PATH = os.path.join(R, "A3_10B_FREEZE_RECEIPT.json")
REPORT_PATH = os.path.join(P, "A3_10B_SCHEDULE_VERIFICATION_REPORT.md")
CSV_PATH = os.path.join(P, "A3_10B_SCHEDULE_EXTENSION_SUMMARY.csv")
EXT_PRIVATE_PATH = os.path.join(PRIV_10B, "schedule_extension_private_v1.json")


def sha_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_obj(o) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def state_index(yc, yt):
    return (np.asarray(yc, dtype=int) * 2 + np.asarray(yt, dtype=int)).astype(int)


def file_entry(label: str, path: str) -> dict:
    return {"label": label, "bytes": int(os.path.getsize(path)), "sha256": sha_file(path)}


def main() -> None:
    t0 = time.time()
    c0 = time.process_time()

    # 1. Verify A3-10A frozen protocol & receipts & preserved artifacts
    p10a_path = os.path.join(P, "A3_10A_FROZEN_PROTOCOL.json")
    p10a = json.load(open(p10a_path))
    r10a_fr = json.load(open(os.path.join(R, "A3_10A_FREEZE_RECEIPT.json")))
    r10a_co = json.load(open(os.path.join(R, "A3_10A_CONSTRUCTION_RECEIPT.json")))
    r10a_sy = json.load(open(os.path.join(R, "A3_10A_SYNTHETIC_RECEIPT.json")))
    r10a_ve = json.load(open(os.path.join(R, "A3_10A_VERIFY_RECEIPT.json")))
    assert r10a_fr["status"] == "A3_10A_PROTOCOL_FROZEN_VERIFIED"
    assert r10a_co["status"] == "A3_10A_CONSTRUCTION_VERIFIED"
    assert r10a_sy["status"] == "A3_10A_SYNTHETIC_VERIFIED"
    assert r10a_ve["status"] == "A3_10A_VERIFY_VERIFIED"
    assert sha_file(p10a_path) == r10a_fr["protocol_sha256"] == r10a_co["protocol_sha256"]

    inv_path = os.path.join(PRIV_10A, "inventory_private_v1.json")
    cert_path = os.path.join(PRIV_10A, "certificates_private_v1.json")
    assert sha_file(inv_path) == r10a_co["private_manifest_hashes"]["inventory_private_v1"]["sha256"]
    assert sha_file(cert_path) == r10a_co["private_manifest_hashes"]["certificates_private_v1"]["sha256"]

    inv = json.load(open(inv_path))
    bm = json.load(open(os.path.join(PRIV_9D, "comm_blocks_private_v1.json")))
    block_attr = {b["block_id"]: b for b in bm["inventory"]["blocks"]}
    all_ids = inv["all_block_ids"]
    block_index = {b: i for i, b in enumerate(all_ids)}
    assert len(all_ids) == 1700 and set(all_ids) == set(block_attr)

    # Verify all A3-10A preserved artifacts remain byte-identical
    preserved_checks = []
    for rec in p10a["preserved_artifacts"]:
        lbl = rec["label"]
        if lbl.startswith("private:"):
            path = os.path.join(DATA, lbl[len("private:"):])
        else:
            path = os.path.join(WORKTREE, lbl)
        actual_sha = sha_file(path)
        actual_bytes = int(os.path.getsize(path))
        ok = (actual_sha == rec["sha256"]) and (actual_bytes == rec["bytes"])
        if not ok:
            raise RuntimeError(f"Preserved artifact mismatch: {lbl}")
        preserved_checks.append(rec)

    # Also add A3-10A artifacts themselves to A3-10B preserved list
    extra_preserved = [
        ("acmmm/paper_a/A3_10A_FROZEN_PROTOCOL.json", p10a_path),
        ("acmmm/paper_a/receipts/A3_10A_FREEZE_RECEIPT.json", os.path.join(R, "A3_10A_FREEZE_RECEIPT.json")),
        ("acmmm/paper_a/receipts/A3_10A_CONSTRUCTION_RECEIPT.json", os.path.join(R, "A3_10A_CONSTRUCTION_RECEIPT.json")),
        ("acmmm/paper_a/receipts/A3_10A_SYNTHETIC_RECEIPT.json", os.path.join(R, "A3_10A_SYNTHETIC_RECEIPT.json")),
        ("acmmm/paper_a/receipts/A3_10A_VERIFY_RECEIPT.json", os.path.join(R, "A3_10A_VERIFY_RECEIPT.json")),
        ("private:paper_a-a3_10a/inventory_private_v1.json", inv_path),
        ("private:paper_a-a3_10a/certificates_private_v1.json", cert_path),
    ]
    for lbl, path in extra_preserved:
        preserved_checks.append(file_entry(lbl, path))

    # 2. Load q0/q1 base state arrays for exact mass/state certificate verification
    z0 = np.load(os.path.join(SUP_9D, "seed42_q0.npz"))
    z1 = np.load(os.path.join(SUP_9D, "seed42_q1.npz"))
    base_q0_state = state_index(z0["y_color_diff"], z0["y_texture_diff"])
    base_q1_state = state_index(z1["y_color_diff"], z1["y_texture_diff"])
    base_w = z0["weight_q"].astype(np.float64)
    groups = inv["background_groups_block_ids"]
    W_group = np.asarray([
        float(sum(base_w[block_index[b] * 16:(block_index[b] + 1) * 16].sum() for b in g))
        for g in groups
    ], dtype=np.float64)

    bg_state_mass = {}
    for alpha in ALPHAS:
        eff = np.zeros(27200, dtype=np.float64)
        for t, g in enumerate(groups):
            idxs = np.concatenate([np.arange(block_index[b] * 16, block_index[b] * 16 + 16) for b in g])
            eff[idxs] = (1.0 - alpha) * (1.0 / 170.0) * base_w[idxs] / W_group[t]
        bg_state_mass[alpha] = {}
        for direction, bst in (("up", base_q0_state), ("down", base_q1_state)):
            bg_state_mass[alpha][direction] = np.array([float(eff[bst == s].sum()) for s in range(4)], dtype=np.float64)

    # 3. Build k10_shape_matched schedules for all 30 streams & verify parity/repeats/masses
    k10_sm_schedules = {}
    k10_orig_rr_hashes = {}
    summary_rows = []
    total_updates_checked = 0
    total_shape_mismatches = 0
    max_p_err_all = 0.0
    max_shape_mass_err_k10 = 0.0
    max_state_err_per_update = 0
    per_stream_common_unselected_counts = set()

    for seed in SEEDS:
        for direction in DIRECTIONS:
            for assignment in ASSIGNMENTS:
                skey = f"{seed}|{direction}|a{assignment}"
                srec = inv["streams"][skey]
                s10 = srec["s10_block_ids"]
                s170 = srec["s170_block_ids"]
                assert len(s10) == 10 and len(s170) == 170
                assert set(srec["s1_block_ids"]) <= set(s10) <= set(s170)

                # Unique mapping: shape -> single block in s10
                shape_to_s10 = {}
                for bid in s10:
                    sh = int(block_attr[bid]["shape"])
                    assert sh not in shape_to_s10, f"Duplicate shape {sh} in s10 for {skey}"
                    shape_to_s10[sh] = bid
                assert set(shape_to_s10.keys()) == set(range(10))

                upd170 = inv["schedules"][f"{skey}|k170"]["update_block_ids"]
                upd10_orig = inv["schedules"][f"{skey}|k10"]["update_block_ids"]
                assert len(upd170) == 170 and len(upd10_orig) == 170

                # Primary k10: for every k170 update, pick unique nested k10 block of identical shape
                upd10_sm = []
                shape_seq_170 = []
                shape_seq_10sm = []
                shape_seq_10rr = []
                for b170, b_rr in zip(upd170, upd10_orig):
                    sh170 = int(block_attr[b170]["shape"])
                    b10 = shape_to_s10[sh170]
                    sh10 = int(block_attr[b10]["shape"])
                    sh_rr = int(block_attr[b_rr]["shape"])
                    shape_seq_170.append(sh170)
                    shape_seq_10sm.append(sh10)
                    shape_seq_10rr.append(sh_rr)
                    if sh10 != sh170:
                        total_shape_mismatches += 1
                    upd10_sm.append(b10)
                    total_updates_checked += 1

                assert shape_seq_10sm == shape_seq_170
                counts_sm = collections.Counter(upd10_sm)
                assert set(counts_sm.keys()) == set(s10)
                assert all(v == 17 for v in counts_sm.values())

                # Verify per-update state counts & attribute incidence
                dist_st = base_q1_state if direction == "up" else base_q0_state
                expected_stc = [0, 8, 8, 0] if direction == "up" else [8, 0, 0, 8]
                for bid in upd10_sm:
                    i = block_index[bid]
                    stc = np.bincount(dist_st[i * 16:(i + 1) * 16], minlength=4).tolist()
                    if stc != expected_stc:
                        max_state_err_per_update = max(max_state_err_per_update, 1)

                # Verify mass certificate for k10_sm vs analytic P(C,T)
                for alpha in ALPHAS:
                    p_ref = np.array([(1 - alpha) / 2, alpha / 2, alpha / 2, (1 - alpha) / 2]) if direction == "up" else \
                            np.array([alpha / 2, (1 - alpha) / 2, (1 - alpha) / 2, alpha / 2])
                    pres_w = alpha / (170.0 * 16.0)
                    dp = np.zeros(4, dtype=np.float64)
                    for bid in upd10_sm:
                        i = block_index[bid]
                        st = dist_st[i * 16:(i + 1) * 16]
                        for sidx in range(4):
                            dp[sidx] += pres_w * int(np.sum(st == sidx))
                    p_actual = bg_state_mass[alpha][direction] + dp
                    max_p_err_all = max(max_p_err_all, float(np.max(np.abs(p_actual - p_ref))))

                    # per-shape realized mass check
                    bg_shape = np.zeros(10, dtype=np.float64)
                    for t, g in enumerate(groups):
                        for bid in g:
                            sh = int(block_attr[bid]["shape"])
                            i = block_index[bid]
                            bg_shape[sh] += (1.0 - alpha) * (1.0 / 170.0) * float(base_w[i * 16:(i + 1) * 16].sum()) / W_group[t]
                    dist_shape = np.zeros(10, dtype=np.float64)
                    for bid in upd10_sm:
                        dist_shape[int(block_attr[bid]["shape"])] += alpha / 170.0
                    max_shape_mass_err_k10 = max(max_shape_mass_err_k10, float(np.max(np.abs(bg_shape + dist_shape - 0.1))))

                # Common unselected blocks outside S170
                unselected_count = len(set(all_ids) - set(s170))
                per_stream_common_unselected_counts.add(unselected_count)

                # Count how many updates differed in shape vs original round-robin
                n_shape_matches_rr = sum(1 for a, b in zip(shape_seq_10rr, shape_seq_170) if a == b)
                n_block_matches_rr = sum(1 for a, b in zip(upd10_sm, upd10_orig) if a == b)

                sched_hash_sm = sha_obj({
                    "stream_key": skey, "k": 10, "schedule_variant": "k10_shape_matched_v1",
                    "update_block_ids": upd10_sm,
                })
                orig_hash = inv["schedules"][f"{skey}|k10"]["schedule_hash"]
                k10_orig_rr_hashes[skey] = orig_hash
                k10_sm_schedules[skey] = {
                    "stream_key": skey,
                    "seed": seed,
                    "direction": direction,
                    "assignment": assignment,
                    "k": 10,
                    "schedule_variant": "k10_shape_matched_v1",
                    "update_block_ids": upd10_sm,
                    "update_shapes": shape_seq_10sm,
                    "repeat_per_block": 17,
                    "repeat_per_row": 17,
                    "schedule_hash": sched_hash_sm,
                    "k170_schedule_hash": inv["schedules"][f"{skey}|k170"]["schedule_hash"],
                    "orig_rr_schedule_hash": orig_hash,
                    "per_update_shape_parity_with_k170": True,
                    "orig_rr_shape_matches_with_k170": int(n_shape_matches_rr),
                }
                summary_rows.append({
                    "stream_key": skey,
                    "seed": seed,
                    "direction": direction,
                    "assignment": assignment,
                    "n_updates": 170,
                    "shape_parity_with_k170": True,
                    "n_shape_mismatches_k10_sm_vs_k170": 0,
                    "repeat_per_block": 17,
                    "n_orig_rr_shape_matches_with_k170": int(n_shape_matches_rr),
                    "n_block_matches_k10_sm_vs_orig_rr": int(n_block_matches_rr),
                    "unselected_outside_s170_blocks": int(unselected_count),
                    "k10_sm_schedule_hash": sched_hash_sm,
                    "k10_orig_rr_schedule_hash": orig_hash,
                    "k170_schedule_hash": inv["schedules"][f"{skey}|k170"]["schedule_hash"],
                })

    assert total_updates_checked == 30 * 170
    assert total_shape_mismatches == 0
    assert max_state_err_per_update == 0
    assert max_p_err_all <= 1e-12
    assert per_stream_common_unselected_counts == {1530}

    # Verify inventory and background untouched vs A3-10A
    inv_sha = sha_file(inv_path)
    cert_sha = sha_file(cert_path)
    assert inv_sha == r10a_co["private_manifest_hashes"]["inventory_private_v1"]["sha256"]

    # Write versioned private schedule extension
    os.makedirs(PRIV_10B, exist_ok=True)
    ext_payload = {
        "schema_version": "paper_a_a3_10b_schedule_extension_private_v1",
        "date": "2026-12-28",
        "starting_head": STARTING_HEAD,
        "a3_10a_protocol_sha256": r10a_fr["protocol_sha256"],
        "a3_10a_inventory_sha256": inv_sha,
        "a3_10a_certificates_sha256": cert_sha,
        "description": "Primary k10 schedules matching k170 per-update shape via unique nested s10 block per shape; original A3-10A round-robin k10 preserved separately as FUSE2 sensitivity.",
        "k10_shape_matched_schedules": k10_sm_schedules,
        "k10_orig_rr_schedule_hashes": k10_orig_rr_hashes,
        "verification": {
            "n_streams": 30,
            "total_updates_checked": total_updates_checked,
            "total_shape_mismatches": total_shape_mismatches,
            "max_state_err_per_update": max_state_err_per_update,
            "max_weighted_p_err": max_p_err_all,
            "max_k10_shape_mass_residual": max_shape_mass_err_k10,
            "common_unselected_outside_s170_blocks": 1530,
        },
    }
    tmp_ext = EXT_PRIVATE_PATH + ".tmp"
    json.dump(ext_payload, open(tmp_ext, "w"), indent=2, sort_keys=True)
    os.replace(tmp_ext, EXT_PRIVATE_PATH)
    ext_sha = sha_file(EXT_PRIVATE_PATH)

    # Write summary CSV
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    # Write A3-10B frozen protocol
    protocol = {
        "schema_version": "paper_a_a3_10b_frozen_protocol_v1",
        "status": "FROZEN_BEFORE_A3_10B_TRAINING_OR_SCORING",
        "date": "2026-12-28",
        "branch": "codex/acmmm-audit",
        "starting_head": STARTING_HEAD,
        "pins": {"comm_official": COMM_PIN, "synib": SYNIB_PIN},
        "scope": {
            "cpu_only": True,
            "gpu_hours": 0.0,
            "cpu_core_hour_cap": 5.0,
            "private_storage_gib_cap": 4.0,
            "no_downloads": True,
            "no_installs": True,
            "no_backbone_training": True,
            "no_sealed_access": True,
            "no_historical_modification": True,
            "no_icme": True,
            "no_paper_b": True,
            "no_redesign": True,
            "no_publication_verdict": True,
        },
        "grid": {
            "seeds": SEEDS,
            "directions": DIRECTIONS,
            "assignments": ASSIGNMENTS,
            "ks": KS,
            "alphas": ALPHAS,
            "targets": TARGETS,
            "primary_arms": ARMS,
            "primary_runs_per_arm": 360,
            "sensitivity_runs_fuse2_k10_orig_rr": 120,
            "total_runs": 840,
            "fixed_epochs": 20,
            "primary_epoch": 20,
            "recorded_epochs": PRIMARY_EPOCHS,
            "total_epochs": 16800,
        },
        "training_contract": {
            "model_class": "a3_8b_core.ArmModel",
            "fuse2_params": 82370,
            "add2_params": 74244,
            "optimizer": "AdamW",
            "lr": 0.001,
            "weight_decay": 0.0001,
            "threads": 1,
            "deterministic_cpu": True,
            "updates_per_epoch": 170,
            "background_rows_per_update": 160,
            "distinguishing_rows_per_update": 16,
            "loss": "L_t = (1 - alpha) * mean_bg_weighted(CE_bg) + alpha * mean_dist_weighted(CE_dist); stream-local weighted means; no cross-stream normalization",
            "init_seed_rule": "torch.manual_seed(seed); np.random.seed(seed); identical encoder init across paired targets/arms/conditions for each seed",
            "no_selection_calibration_tuning": True,
        },
        "schedule_extension": {
            "primary_k10_variant": "k10_shape_matched_v1",
            "primary_k10_rule": "For every k170 update t in 0..169, select the unique nested s10 block whose shape equals shape(upd170[t]).",
            "sensitivity_k10_variant": "k10_orig_rr_a3_10a",
            "sensitivity_k10_scope": "FUSE2 only (120 runs: 2 directions x 2 alphas x 5 seeds x 3 assignments x 2 targets).",
            "private_extension_label": "private:paper_a-a3_10b/schedule_extension_private_v1.json",
            "private_extension_sha256": ext_sha,
            "private_extension_bytes": int(os.path.getsize(EXT_PRIVATE_PATH)),
            "a3_10a_inventory_sha256": inv_sha,
            "a3_10a_certificates_sha256": cert_sha,
        },
        "primary_inference": {
            "metric": "M(k, alpha) = fixed epoch-20 FUSE2 distinguishing accuracy on fixed held-out evaluation role (171 blocks, 5,472 rows, shape-equal weights, half-credit ties), averaged equally over targets (color_diff, texture_diff), directions (up, down), seeds (5), and assignments (3) within each of 10 shapes (df=9).",
            "aggregation_fix_ref": "Corrected A3-9F-R unhalved direction-averaged stack: mean across directions (up, down), targets (color_diff, texture_diff), seeds, and assignments equally; NO extra 0.5 factor.",
            "hypotheses": {
                "H1": {"expression": "M(170, 0.10) - M(10, 0.10) > 0", "alternative": "greater"},
                "H2": {"expression": "M(10, 0.10) - M(10, 0.01) > 0", "alternative": "greater"},
                "H3": {"expression": "[M(170, 0.10) - M(170, 0.01)] - [M(10, 0.10) - M(10, 0.01)]", "alternative": "two-sided"},
            },
            "multiplicity": "Holm-Bonferroni across 3 primary hypotheses (family-wise alpha=0.05)",
            "ci_level": 0.95,
            "exact_sign_flip": "2^10 = 1024 exact sign-flips across 10 shape clusters",
            "sensitivities": ["LOSO (10 leave-one-shape-out)", "per-seed contrasts (5)", "per-assignment contrasts (3)"],
            "material_effect_reference": 0.05,
            "material_effect_note": "5 percentage-point (0.05) material-effect reference reported separately from statistical rejection.",
        },
        "secondary_analyses": [
            "M(170, 0.01) - M(10, 0.10)",
            "k1 comparisons: M(10, 0.10) - M(1, 0.10), M(10, 0.01) - M(1, 0.01), M(170, 0.10) - M(1, 0.10), M(170, 0.01) - M(1, 0.01)",
            "Original round-robin k10 sensitivity vs shape-matched k10 (FUSE2)",
            "Target (color_diff vs texture_diff) and direction (up vs down) curves across k and alpha",
            "Raw utility U = ln2 - NLL, AUROC, four-state means DC/DT/DCT, identities",
            "Epoch trajectory checkpoints 1, 2, 5, 10, 20",
        ],
        "acquisition_diagnostics": {
            "no_further_training": True,
            "no_model_selection": True,
            "subsets": [
                "selected distinguishing blocks (S_k: k=1/10/170 blocks, 16/160/2720 rows per stream)",
                "common unselected complementary blocks outside S170 (1,530 blocks, 24,480 rows per stream; identical across k)",
                "fixed held-out evaluation blocks (171 blocks, 5,472 rows)",
            ],
            "metrics": ["distinguishing accuracy", "distinguishing NLL", "transfer gaps (selected - unselected, selected - eval, unselected - eval)"],
            "historical_exposure_caveat": "Cached CoMM Trifeatures assets are historically exposed across prior stages; no pristine combination holdout is claimed.",
        },
        "controls_and_runtime_certificates": [
            "ADD2 additive bounds (aggregate U <= 0, max block NLL violation)",
            "State identity residuals (UC - (DC/4 - M), UT - (DT/4 - M), etc.)",
            "Background performance on direction endpoint support",
            "Attribute coverage & residual balance",
            "Optimization histories (epochs 1..20 train loss, bg loss, dist loss)",
            "Realized epoch stream mass (1-alpha, alpha) and per-shape mass checks",
            "Paired initialization hashes across arms/targets/conditions per seed",
        ],
        "independent_verification": [
            "Zero-production-import verifier",
            "Grouped row/shape reconstruction of primary, secondary, and diagnostic metrics",
            "Representative exact training replays",
            "Schedule/mass checks and tamper sentinel controls",
            "Assert mean per-seed and mean per-assignment contrasts reproduce primary estimates",
        ],
        "preserved_artifacts": preserved_checks,
        "stop_boundary": "STOP after A3-10B. Return primary effects, full factorial table, transfer diagnostics, sensitivity results, discrepancies, resources and final HEAD. No redesign or publication verdict.",
    }
    json.dump(protocol, open(PROTO_PATH, "w"), indent=2, sort_keys=True)
    proto_sha = sha_file(PROTO_PATH)

    freeze_receipt = {
        "schema_version": "paper_a_a3_10b_freeze_receipt_v1",
        "status": "A3_10B_PROTOCOL_FROZEN_VERIFIED",
        "date": "2026-12-28",
        "branch": "codex/acmmm-audit",
        "starting_head": STARTING_HEAD,
        "protocol_sha256": proto_sha,
        "protocol_bytes": int(os.path.getsize(PROTO_PATH)),
        "pins": {"comm_official": COMM_PIN, "synib": SYNIB_PIN},
        "schedule_extension_private": {
            "label": "private:paper_a-a3_10b/schedule_extension_private_v1.json",
            "sha256": ext_sha,
            "bytes": int(os.path.getsize(EXT_PRIVATE_PATH)),
        },
        "schedule_summary_csv_sha256": sha_file(CSV_PATH),
        "verification": {
            "n_preserved_artifacts_verified": len(preserved_checks),
            "n_streams": 30,
            "total_updates_checked": total_updates_checked,
            "total_shape_mismatches": total_shape_mismatches,
            "max_state_err_per_update": max_state_err_per_update,
            "max_weighted_p_err": max_p_err_all,
            "max_k10_shape_mass_residual": max_shape_mass_err_k10,
            "all_17_repeats_per_block": True,
            "orig_rr_preserved_separately": True,
            "common_unselected_outside_s170_blocks": 1530,
            "orig_rr_shape_matches_with_k170_min": min(r["n_orig_rr_shape_matches_with_k170"] for r in summary_rows),
            "orig_rr_shape_matches_with_k170_max": max(r["n_orig_rr_shape_matches_with_k170"] for r in summary_rows),
            "orig_rr_shape_matches_with_k170_mean": float(np.mean([r["n_orig_rr_shape_matches_with_k170"] for r in summary_rows])),
        },
        "elapsed_s": time.time() - t0,
        "cpu_s": time.process_time() - c0,
    }
    json.dump(freeze_receipt, open(FREEZE_RECEIPT_PATH, "w"), indent=2, sort_keys=True)

    v = freeze_receipt["verification"]
    lines = [
        "# A3-10B Schedule Extension Verification & Protocol Freeze Report\n\n",
        f"**Status:** `A3_10B_PROTOCOL_FROZEN_VERIFIED`  \n",
        f"**Date:** 2026-12-28  \n",
        f"**Starting HEAD:** `{STARTING_HEAD}`  \n",
        f"**Protocol SHA-256:** `{proto_sha}`  \n",
        f"**Schedule Extension SHA-256:** `{ext_sha}`  \n\n",
        "## Key Verification Checks\n",
        f"- Preserved historical artifacts verified byte-identical: `{v['n_preserved_artifacts_verified']}`\n",
        f"- Streams checked: `{v['n_streams']}` (`{v['total_updates_checked']}` updates)\n",
        f"- Per-update shape parity (`k10_shape_matched_v1` vs `k170`): mismatches = `{v['total_shape_mismatches']}`\n",
        f"- Repeats per nested k10 block: exact `17` across all 30 streams\n",
        f"- Per-update state count errors: `{v['max_state_err_per_update']}`\n",
        f"- Max weighted P(C,T) error vs analytic: `{v['max_weighted_p_err']:.3e}`\n",
        f"- Max k10 per-shape mass residual (from background minibatching): `{v['max_k10_shape_mass_residual']:.3e}`\n",
        f"- Common unselected complementary blocks outside S170: `{v['common_unselected_outside_s170_blocks']}` per stream (identical across k)\n",
        f"- Original round-robin k10 preserved separately as FUSE2 sensitivity (shape matches with k170: min `{v['orig_rr_shape_matches_with_k170_min']}`, mean `{v['orig_rr_shape_matches_with_k170_mean']:.2f}`, max `{v['orig_rr_shape_matches_with_k170_max']}` out of 170)\n",
        "- No training or outcome scoring has been performed.\n",
    ]
    with open(REPORT_PATH, "w") as f:
        f.writelines(lines)

    print(json.dumps({
        "status": freeze_receipt["status"],
        "protocol_sha256": proto_sha,
        "schedule_extension_sha256": ext_sha,
        "verification": v,
        "elapsed_s": freeze_receipt["elapsed_s"],
        "cpu_s": freeze_receipt["cpu_s"],
    }, indent=2))


if __name__ == "__main__":
    main()
