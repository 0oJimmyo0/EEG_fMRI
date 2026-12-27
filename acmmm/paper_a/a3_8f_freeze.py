"""Freeze A3-8F protocol and feature standardization before any model fitting."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time

import numpy as np
import torch

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
STAGE = os.path.join(DATA, "paper_a-a3_8f")
PROTO_OUT = os.path.join(P, "A3_8F_FROZEN_PROTOCOL.json")
RECEIPT_OUT = os.path.join(R, "A3_8F_FROZEN_PROTOCOL_RECEIPT.json")
FEAS = os.path.join(R, "A3_8F_FEASIBILITY_RECEIPT.json")
SEEDS = [42, 1027, 3407, 67, 666]
ARMS = ["ADD2", "FUSE2"]
TASKS = ["color_mismatch", "texture_mismatch"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def main():
    t0 = time.time()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=WORKTREE, text=True).strip()
    remote = subprocess.check_output(["git", "ls-remote", "origin", "refs/heads/codex/acmmm-audit"], cwd=WORKTREE, text=True).split()[0]
    tracked = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=WORKTREE, text=True).strip()
    assert head == remote and tracked == "", "uncommitted tracked changes or remote mismatch at freeze"
    feas = json.load(open(FEAS))
    assert feas["status"] == "A3_8F_FEASIBILITY_VERIFIED" and feas["rectangle_mode"] is True
    # ensure no training artifacts exist before freeze
    for d in ["candidates", "models", "selected"]:
        assert not os.path.exists(os.path.join(STAGE, d)), f"training artifact {d} exists before freeze"
    # verify CoMM pin and parameter counts using exact shared architecture
    comm_repo = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s4/refs/CoMM"
    comm_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=comm_repo, text=True).strip()
    assert comm_head == "f1fc87f889892ac6d61ee31659e0f1c46c249d58"
    import sys
    if P not in sys.path:
        sys.path.insert(0, P)
    import a3_8b_core as C8
    param_counts = {}
    for arm in ARMS:
        torch.manual_seed(0)
        m = C8.ArmModel(arm)
        param_counts[arm] = int(sum(p.numel() for p in m.parameters()))
    assert param_counts == {"ADD2": 74244, "FUSE2": 82370}
    # fit-only standardization over unique images appearing in fit manifest (sorted feature indices)
    feat_path = os.path.join(STAGE, "coMM_content_unique_features_private_v1.npz")
    fz = np.load(feat_path)
    features = fz["features"].astype(np.float32)
    fit_rows = json.load(open(os.path.join(STAGE, "quartets", "fit_rectangles.json")))["rows"]
    idxs = sorted(set(int(r["slot1_feature_index"]) for r in fit_rows) | set(int(r["slot2_feature_index"]) for r in fit_rows))
    xf = features[np.asarray(idxs, dtype=int)]
    mu = xf.mean(axis=0).astype(np.float32)
    sd = np.maximum(xf.std(axis=0, ddof=0).astype(np.float32), np.float32(1e-6))
    std_path = os.path.join(STAGE, "standardization_fit_unique_private_v1.npz")
    np.savez(std_path, mu=mu, sd=sd, fit_unique_feature_indices=np.asarray(idxs, dtype=np.int64))
    std_sha = sha(std_path)
    assert not np.any(np.isnan(mu)) and not np.any(np.isnan(sd)) and np.all(sd > 0)
    manifest_block = {}
    for role, m in feas["manifests"].items():
        manifest_block[role] = {
            "path_relative_to_stage": m["path_relative_to_stage"],
            "sha256": m["sha256"], "bytes": m["bytes"],
            "n_rectangles": m["n_rectangles"], "n_rows": m["n_rows"],
        }
    protocol = {
        "schema_version": "paper_a_a3_8f_frozen_protocol_v1",
        "status": "FROZEN_BEFORE_A3_8F_TRAINING_OUTCOMES",
        "date": "2026-12-27",
        "branch": "codex/acmmm-audit",
        "starting_head": head,
        "feasibility_receipt": {"path": "receipts/A3_8F_FEASIBILITY_RECEIPT.json", "sha256": sha(FEAS),
                                 "status": feas["status"]},
        "label": "A3-8F Attribute-Controlled CoMM Replication; CPU-only <=12 core-h, <=2 GiB, 0 GPU; seeds [42,1027,3407,67,666]; cached CoMM only; no downloads/installs/new features/datasets/sealed access/external evaluation/manuscript/ICME/Paper B.",
        "data": {
            "official_comm_pin": comm_head,
            "cached_seeds": [42, 1042, 2042, 3042, 4042, 5042, 6042, 7042, 8042, 9042],
            "cached_feature_payload_bytes": 47903772,
            "dedupe_and_provenance": {
                "content_hash_rule": "SHA-256 of PNG file bytes across all 26,000 cached files; deduplicate by identical content hash; verify duplicate feature consistency, attribute consistency and filename-token/array consistency.",
                "total_files": 26000, "unique_content_images": 25999,
                "unique_train_images": 23999, "unique_test_images": 2000,
                "duplicate_content_files": 1, "max_duplicate_feature_abs_diff": 0.0,
                "global_content_train_test_overlap": 0, "global_feature_train_test_overlap": 0,
                "per_seed_content_train_test_overlap": 0,
                "attribute_combo_overlap": 893,
                "test_unique_images_with_combo_in_union_train": 2000,
                "attribute_combo_disclosure": "All evaluation attribute combinations also occur in union-train via other cached renders/seeds; exact image-content overlap is zero. This is historical/exposure limitation, not pristine attribute-combo generalization. All cached assets are historically exposed; no new features/images.",
                "note": "A3-8E filename-level union counts (3,000/893) are superseded for content-level feasibility by this audit.",
            },
            "split_rule": "Within each (shape,color) stratum of union-train unique content images, sort hashes ascending; [0,floor(.6n)) fit; [floor(.6n),floor(.8n)) selection; [floor(.8n),n) calibration. Evaluation = all union-test unique content images. Image-disjoint by content hash; no evaluation labels used for fit/selection/calibration.",
            "role_counts": feas["details"]["split"]["role_counts"],
            "role_combos": feas["details"]["split"]["role_combos"],
            "role_combo_overlap_with_evaluation": feas["details"]["split"]["role_combo_overlap_with_evaluation"],
            "manifests": manifest_block,
            "manifests_certificates": {
                "rectangle": "same-shape 2x2 attribute rectangle A=(c1,t1), B=(c2,t1), C=(c1,t2), D=(c2,t2), c1<c2, t1<t2; four distinct images; disjoint rectangles; shape constant ordered nuisance; both slot orientations equally represented; each image balanced across labels and slots.",
                "tasks": {
                    "color_mismatch": {"pairs": {"AC": 0, "AD": 1, "BC": 1, "BD": 0},
                                       "rule": "same color label 0; different color label 1"},
                    "texture_mismatch": {"pairs": {"AB": 0, "AD": 1, "CB": 1, "CD": 0},
                                         "rule": "same texture label 0; different texture label 1"},
                },
                "row_layout": "16 rows per rectangle: 2 tasks x 4 pair positions x 2 slot orientations; task order color_mismatch, texture_mismatch; pair positions and orientations fixed in manifest.",
                "weights": "Each row weight = 1/(10 shapes * n_rectangles_of_shape * 8 rows_per_task_per_rectangle); sum=1 per task per role; shape-equal and rectangle/orientation-equal within shape. Training mini-batch normalizes weights to mean 1; selection/calibration combined-task weighting gives each task equal total weight.",
                "xor_certificate": "For every rectangle-task-orientation the 4 pair labels are [0,1,1,0]; additive 2x2 label contrast y_off1+y_off2-y_diag1-y_diag2=2. Additive logits s(x,y)=f(x)+g(y) have zero mixed contrast C and U<=0/NLL>=ln2; strict ranking impossible.",
            },
            "feature_inputs": "Only frozen 512-D ResNet18 pooled image feature vectors at slot1/slot2; target metadata (shape/texture/color), filenames and seed IDs are never model inputs. Grouping uses shape; nuisance control may use shape and source-seed pair only. Filename-token oracle is excluded and audited only.",
            "standardization": {
                "rule": "Fit-role manifest unique image feature indices sorted ascending; channel mean and std ddof=0 over those unique images; std floor 1e-6; same transform applied to both slots and all roles.",
                "n_unique_fit_images": len(idxs),
                "private_path_relative_to_stage": "standardization_fit_unique_private_v1.npz",
                "sha256": std_sha,
            },
        },
        "architecture_and_training": {
            "architecture": "Exact shared A3-8B/A3-8D ArmModel from acmmm/paper_a/a3_8b_core.py: e_v/e_a are 512->64->64 GELU/LayerNorm slot encoders; ADD2 = q_v(z1)+q_a(z2) (binary CE); FUSE2 = head(GELU(trunk(concat(z1,z2)))) (binary CE).",
            "arms": ARMS, "parameter_counts": param_counts,
            "loss": "Cross-entropy on two binary logits vs y_bin; per-row weighted loss with manifest row weights normalized within mini-batch to mean 1; identical rows/order/weights all arms/seeds/lrs.",
            "optimizer": "AdamW weight_decay=1e-4", "lr_grid": [0.001, 0.003], "batch_size": 256,
            "max_epochs": 100, "patience": 20,
            "seeds": SEEDS,
            "initialization_and_order": "Per candidate torch.manual_seed(seed); np.random.seed(seed); ArmModel(arm) encoders created first identically across arms; batch shuffling torch.Generator().manual_seed(seed+100003); torch.set_num_threads(4), CPU only.",
            "early_stopping": "After each epoch compute combined-task weighted raw binary NLL on selection rows (unclipped logistic loss nll=logaddexp(0,s)-y*s; weights normalized across all selection rows including both tasks). Save best state when val_nll < best_val - 1e-6; stop after 20 non-improving epochs.",
            "candidate_selection": "Train each arm/seed/lr independently; choose lowest best selection weighted raw NLL; ties resolve by lr grid order [0.001,0.003] using strict <; 20 candidates, 10 selected.",
            "calibration": "For each selected model fit one scalar temperature T on calibration rows (both tasks combined, weights normalized across all calibration rows) minimizing weighted clipped binary NLL of sigmoid(s/T) over logT in [-2,3], scipy.optimize.minimize_scalar bounded xatol=1e-10; s_raw=z1-z0; s_cal=s_raw/T; calibrated evaluation NLL uses exact unclipped logistic loss on s_cal; calibration never uses evaluation labels.",
            "no_metadata": "Model training/selection/calibration receive only slot feature vectors, binary labels and row weights; no filenames/attributes/seed IDs/grouping columns enter model tensors.",
        },
        "endpoints_and_inference": {
            "evaluation_role": "evaluation = untouched union-test content images, 484 rectangles / 7,744 rows; historical exposure disclosed.",
            "primary": {
                "definition": "Two primary tasks color_mismatch and texture_mismatch. Primary endpoint raw U(FUSE2)=ln2-NLL from exact unclipped logistic loss, shape-equal weights, computed per shape and averaged over 5 model seeds within each shape.",
                "inference": "Shape-level one-sided t test vs 0 across 10 shapes (df=9), Bonferroni m=2 across the two primary tasks (adjusted p=min(1,2*p_dir)); report two-sided 95% CI and one-sided Bonferroni 95% CI lower/upper using alpha=0.05/2; exact sign-flip sensitivity over 2^10 signs.",
                "meaningful_margin": 0.01,
                "decision_rules": {
                    "SUPPORTED_MEANINGFUL_U": "Bonferroni one-sided p<0.05 AND mean U>=0.01 AND one-sided Bonferroni lower bound>0",
                    "DETECTED_BELOW_MEANINGFUL_MARGIN": "Bonferroni one-sided p<0.05 AND 0<mean U<0.01",
                    "NOT_SUPPORTED": "otherwise; no equivalence claim from non-significance",
                },
                "combined_task_descriptive": "Equal-weight average of the two task U values (shape-equal); dependence preserved; primary correction is per-task.",
            },
            "secondary": {
                "fuse_minus_add2": "Per-task and combined FUSE2-ADD2 raw and calibrated U paired by shape (seed-averaged within shape), two-sided shape t df=9, 95% CI; secondary family 2 tasks x 2 phases =4 Bonferroni reported transparently.",
                "metrics": ["raw/calibrated NLL", "raw/calibrated U", "AUROC", "balanced accuracy", "row accuracy", "Exact4 (all four pair signs correct per orientation)", "strict_rank (min positive score > max negative score per orientation; Winoground Group analogue)", "C_bin and C/8 interaction benefit B", "logcosh magnitude penalty M", "mean|s|", "RMS s", "identity_maxerr"],
                "task_dependence": "Color and texture tasks share the same rectangles; joint rectangle-level bootstrap and shape-level paired contrasts preserve cross-task dependence; do not treat tasks as independent replicates.",
                "bootstrap": "B=2000, numpy default_rng(20261227): for each replicate, for each shape in 0..9 draw n_rectangles_shape indices with replacement from canonical evaluation rectangle order; same indices shared across arms, tasks, seeds and orientations; compute shape-equal mean U per task and combined (average task U), seed-averaged, using per-rectangle orientation-averaged U; report percentile 95% CI (2.5,97.5) and one-sided 95% lower (5th percentile) for FUSE2 raw/calibrated U and FUSE2-ADD2 raw/calibrated per task and combined.",
                "leave_one_shape_out": "Recompute equal-weight mean over remaining 9 shapes for each task/arm/phase; report min, max, sign consistency and descriptive t df=8.",
                "seed_aggregation": "Model seeds [42,1027,3407,67,666] aggregated by mean within shape; report per-seed dispersion.",
                "orientation_diagnostics": "Report orientation-0 vs orientation-1 metrics and mean/max |s(x,y)-s(y,x)| for paired orientations; primary metrics include both orientations equally.",
            },
        },
        "controls": {
            "chance": "Constant p=0.5: NLL=ln2, U=0, AUROC/balanced/accuracy=0.5, Exact4=1/16, strict_rank continuous iid reference 1/6 and constant-score reference 0.",
            "unimodal": "Empirical zero-slot ablations of each selected model on evaluation: zero slot1 feature vector or zero slot2 feature vector (standardized zero) while keeping other slot; compute same task metrics; theoretical U<=0, NLL>=ln2; pass tolerance U<=1e-6.",
            "nuisance_only": "Fit-role Laplace(+1) lookup on allowed nuisance metadata (shape, unordered pair of source cached-seed IDs); fallback to fit global prevalence for unseen keys; evaluate on evaluation per task; no color/texture/filename features. Excluded filename-token oracle audited separately (labels perfectly recoverable from filename tokens, demonstrating why filenames are excluded).",
            "slot_swap": "Evaluate paired swapped-slot predictions; because both orientations are included equally in manifests, verify orientation balance and report swap score-gap statistics and orientation-specific metrics.",
            "randomized_orientation": "Five deterministic masks indexed by model seeds r in [42,1027,3407,67,666]: for each mask generate per-rectangle-task flip bits using numpy.random.default_rng(r+800000).integers(0,2,size=(n_rectangles,2)); if flip=1 replace y with 1-y within that rectangle-task (both orientations and all pairs), preserving each image marginal label counts. Evaluate every model seed under every mask (25 combos), average per shape, report metrics vs null.",
            "control_null_rule": "Legitimate metadata/nuisance-only and randomized-orientation controls must not show one-sided shape t p<0.05 with mean U>=0.01; exact unimodal zero-slot and ADD2 bounds use numerical tolerance 1e-6 (NLL>=ln2-1e-6, |C|<=1e-5).",
        },
        "gates_and_verdict": {
            "F1_construction_controls": "If manifest/packing/split/certificate checks fail, or metadata isolation fails, or unimodal zero-slot violates bound tolerance, or nuisance-only/randomized-orientation control shows p<0.05 with mean U>=0.01, invalidate run.",
            "F2_additive": "If ADD2 evaluation has U>1e-6, max per-orientation |Cq|>1e-5, NLL<ln2-1e-6, or strict_rank>0 in either task, treat as implementation/leakage failure and invalidate run.",
            "F3_primary": "Evaluate per-task primary decision. Overall status: INVALIDATED_GATE_FAILURE if F1/F2 fail; PRIMARY_SUPPORTED_BOTH_TASKS if both tasks SUPPORTED_MEANINGFUL_U; PRIMARY_SUPPORTED_ONE_TASK if exactly one; else PRIMARY_NOT_SUPPORTED (or DETECTED_BELOW_MARGIN_* if only detected-below).",
            "F4_robustness": "Report whether calibrated U remains positive, whether orientation-null/logit-magnitude decomposition explains effects, bootstrap and leave-one-shape-out sensitivity; no claim beyond single-modality cached surrogate, no image-text or independent multimodal generalization claim.",
            "extension_statement_rule": "Report 'meaningfully extends A3-8D' only if gates pass and both primary tasks are SUPPORTED_MEANINGFUL_U and both calibrated U>0; otherwise report replication/extension limitation explicitly.",
        },
        "resources": {"cpu_core_hours_cap": 12.0, "storage_gib_cap": 2.0, "gpu_hours": 0.0,
                       "seeds": SEEDS, "cached_comm_only": True, "downloads": 0, "installs": 0, "sealed_access": False},
    }
    with open(PROTO_OUT, "w") as fh:
        json.dump(protocol, fh, indent=2, sort_keys=True)
    ps = sha(PROTO_OUT)
    receipt = {
        "schema_version": "paper_a_a3_8f_freeze_receipt_v1",
        "status": "A3_8F_PROTOCOL_FROZEN_BEFORE_TRAINING_OUTCOMES",
        "date": "2026-12-27", "starting_head": head,
        "protocol_sha256": ps,
        "feasibility_receipt_sha256": sha(FEAS),
        "standardization_sha256": std_sha,
        "manifest_hashes": {r: m["sha256"] for r, m in manifest_block.items()},
        "training_outcomes_seen": False,
        "elapsed_s": time.time() - t0,
    }
    with open(RECEIPT_OUT, "w") as fh:
        json.dump(receipt, fh, indent=2, sort_keys=True)
    print(json.dumps({"status": receipt["status"], "protocol_sha256": ps,
                      "standardization_sha256": std_sha, "param_counts": param_counts,
                      "manifest_count": len(manifest_block)}, indent=2))


if __name__ == "__main__":
    main()
