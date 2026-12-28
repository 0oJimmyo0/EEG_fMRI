"""Freeze A3-8G protocol and feature standardization before any scoring/training outcomes."""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
STAGE8F = os.path.join(DATA, "paper_a-a3_8f")
STAGE = os.path.join(DATA, "paper_a-a3_8g")
PROTO_OUT = os.path.join(P, "A3_8G_FROZEN_PROTOCOL.json")
RECEIPT_OUT = os.path.join(R, "A3_8G_FROZEN_PROTOCOL_RECEIPT.json")
FEAS = os.path.join(R, "A3_8G_FEASIBILITY_RECEIPT.json")
AUDIT = os.path.join(R, "A3_8G_AUDIT_RECEIPT.json")
SEEDS = [42, 1027, 3407, 67, 666]
TARGETS = ["color_diff", "texture_diff"]
ARMS = ["ADD2", "FUSE2"]
LOG2 = math.log(2.0)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    t0 = time.time()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=WORKTREE, text=True).strip()
    remote = subprocess.check_output(["git", "ls-remote", "origin", "refs/heads/codex/acmmm-audit"], cwd=WORKTREE, text=True).split()[0]
    tracked = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=WORKTREE, text=True).strip()
    assert head == remote and tracked == "", "dirty tracked tree or remote mismatch"
    feas = json.load(open(FEAS)); audit = json.load(open(AUDIT))
    assert feas["status"] == "A3_8G_FEASIBILITY_VERIFIED" and audit["status"] == "A3_8G_AUDIT_VERIFIED"
    for d in ["candidates", "models", "selected"]:
        assert not os.path.exists(os.path.join(STAGE, d)), f"artifact {d} exists before freeze"
    assert not os.path.exists(os.path.join(R, "A3_8G_ANALYSIS_RECEIPT.json"))
    comm_repo = os.path.join(DATA, "paper_a-a2s4/refs/CoMM")
    comm_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=comm_repo, text=True).strip()
    assert comm_head == "f1fc87f889892ac6d61ee31659e0f1c46c249d58"
    if P not in sys.path:
        sys.path.insert(0, P)
    import a3_8b_core as C8
    param_counts = {}
    for arm in ARMS:
        torch.manual_seed(0)
        m = C8.ArmModel(arm)
        param_counts[arm] = int(sum(p.numel() for p in m.parameters()))
    assert param_counts == {"ADD2": 74244, "FUSE2": 82370}
    # fit-only standardization on unique images appearing in A3-8G fit block manifest
    fz = np.load(os.path.join(STAGE8F, "coMM_content_unique_features_private_v1.npz"))
    features = fz["features"].astype(np.float32)
    fit_rows = json.load(open(os.path.join(STAGE, "blocks", "fit_blocks.json")))["rows"]
    idxs = sorted(set(int(r["slot1_feature_index"]) for r in fit_rows) | set(int(r["slot2_feature_index"]) for r in fit_rows))
    xf = features[np.asarray(idxs, dtype=int)]
    mu = xf.mean(axis=0).astype(np.float32)
    sd = np.maximum(xf.std(axis=0, ddof=0).astype(np.float32), np.float32(1e-6))
    std_path = os.path.join(STAGE, "standardization_fit_unique_private_v1.npz")
    np.savez(std_path, mu=mu, sd=sd, fit_unique_feature_indices=np.asarray(idxs, dtype=np.int64))
    std_sha = sha(std_path)
    assert not np.any(np.isnan(mu)) and not np.any(np.isnan(sd)) and np.all(sd > 0)
    manifest_block = {role: {k: feas["manifests"][role][k] for k in
                             ("path_relative_to_stage", "sha256", "bytes", "n_blocks", "n_rows")}
                      for role in ["fit", "selection", "calibration", "evaluation"]}
    certificate_summary = {
        role: feas["details"]["certificates"]["manifest_certificates"][role]["manifest_certificate"]
        for role in ["fit", "selection", "calibration", "evaluation"]}
    protocol = {
        "schema_version": "paper_a_a3_8g_frozen_protocol_v1",
        "status": "FROZEN_BEFORE_A3_8G_TRAINING_OR_SCORING_OUTCOMES",
        "date": "2026-12-27",
        "branch": "codex/acmmm-audit",
        "starting_head": head,
        "audit_receipt": {"path": "receipts/A3_8G_AUDIT_RECEIPT.json", "sha256": sha(AUDIT),
                          "status": audit["status"]},
        "feasibility_receipt": {"path": "receipts/A3_8G_FEASIBILITY_RECEIPT.json", "sha256": sha(FEAS),
                                "status": feas["status"]},
        "label": "A3-8G Intended Interaction Audit; CPU-only <=12 core-h, <=2 GiB, 0 GPU; seeds [42,1027,3407,67,666]; cached CoMM only; no downloads/installs/new features/sealed access/external evaluation/manuscript/ICME/Paper B.",
        "audit_summary": {
            "conjunction_solves_both_a3_8f_supports_exactly": True,
            "a3_8f_task_supports_states": {"color_mismatch": ["01", "11"], "texture_mismatch": ["10", "11"]},
            "a3_8f_model_shared_task_agnostic_feature_only": True,
            "historical_a3_8f_preserved": True,
            "qualification": "A3-8F results remain valid only for its shared task-agnostic conjunction/interaction classifier on two projection supports; target-specific interpretation requires A3-8G separate classifiers and crossed blocks.",
        },
        "data": {
            "official_comm_pin": comm_head,
            "content_cache_relative_to_a3_8f_stage": "coMM_content_unique_features_private_v1.npz",
            "cached_content_images": 25999,
            "historical_exposure_and_combo_overlap": "A3-8F content-unique cached CoMM images; original roles preserved; all 893 test attribute combinations historically occur in union-train via other renders; no pristine attribute-combo holdout.",
            "role_counts": feas["details"]["role_counts"],
            "split_rule": "Reuse exact A3-8F (shape,color) hash-sorted 60/20/20 role partition from content cache/origin split; blocks constructed only within original roles; block images disjoint within and across roles.",
            "block_construction": "Same-shape block = 2 colors x 2 textures x 2 distinct renders per attribute combination (8 distinct images). Generate all 16 cross-render comparisons (4 render0-set images x 4 render1-set images) plus slot reversal = 32 identical rows per block for both targets.",
            "targets": {
                "color_diff": "y_color_diff=1 iff slot1 color differs from slot2 color; 16 pos / 16 neg rows per block",
                "texture_diff": "y_texture_diff=1 iff slot1 texture differs from slot2 texture; 16 pos / 16 neg rows per block",
                "four_states": "state=(color_diff,texture_diff) in {00,01,10,11}; each state 8 rows per block (4 pairs x 2 orientations); balanced.",
                "identical_examples": "Same manifest rows/features/weights for both targets; only target labels y_color_diff/y_texture_diff differ. Separate classifiers per target; no task labels or target metadata in model inputs.",
            },
            "manifests": manifest_block,
            "certificates": {
                "block_manifest_certificates": certificate_summary,
                "unimodal_nuisance_independence": "Each image appears in 8 rows per block per target with 4 positive / 4 negative labels; each slot position 4 rows with 2 pos / 2 neg; slot/render/source-seed nuisance balanced; any single-slot or nuisance-only function has NLL>=ln2 and AUROC/balanced accuracy 0.5.",
                "additive_block_nll": feas["details"]["certificates"]["additive_block_nll"],
                "conjunction_accuracy": "Conjunction (color_diff AND texture_diff) predicts 1 only state11: mean accuracy across two targets and four balanced states = 0.75.",
                "shared_task_agnostic_ceiling": "For identical rows fed to both targets, any shared task-agnostic predictor has mean accuracy <=0.75 and mean NLL >= ln2/2=0.34657359027997264 (opposite-label states01/10 min average BCE ln2; averaged over four balanced states). Equivalently shared mean U<=ln2/2.",
                "derivation_note": "Block-level derivations on the 32-row fully crossed block; not assumed quartet bounds.",
            },
            "weights": "Per target, each row weight = 1/(10 shapes * n_blocks_of_shape * 32 rows_per_block); sum=1 per shape/target; task-specific training/select/calibration normalize batch/target weights to mean1/sum1. Both targets share row weights.",
            "feature_inputs": "Only frozen 512-D cached image features at slot1/slot2; no filename, shape/texture/color metadata, task ID or target ID model inputs; color/texture used only as target labels/analysis metadata.",
            "standardization": {
                "rule": "Fit-role A3-8G manifest unique image feature indices sorted ascending; channel mean/std ddof=0, std floor 1e-6; same transform both slots/all roles; separate from A3-8F standardization, used only for new A3-8G models.",
                "n_unique_fit_images": len(idxs),
                "private_path_relative_to_stage": "standardization_fit_unique_private_v1.npz",
                "sha256": std_sha,
            },
        },
        "training": {
            "task_specific_classifiers": ["ADD2_color", "FUSE2_color", "ADD2_texture", "FUSE2_texture"],
            "architecture": "Exact shared A3-8B/A3-8F ArmModel: e_v/e_a 512->64->64 GELU/LayerNorm slot encoders; ADD2 = q_v(z1)+q_a(z2) binary logits; FUSE2 = head(GELU(trunk(concat(z1,z2)))) binary logits.",
            "parameter_counts": param_counts,
            "targets_separate": True,
            "loss": "Cross-entropy on two binary logits vs target label y_target for that classifier; per-row manifest weights normalized within mini-batch to mean 1; identical rows/order/weights across arms/seeds/lRs within each target.",
            "optimizer": "AdamW weight_decay=1e-4", "lr_grid": [0.001, 0.003], "batch_size": 256,
            "max_epochs": 100, "patience": 20, "seeds": SEEDS,
            "initialization_and_order": "Per candidate torch.manual_seed(seed); np.random.seed(seed); ArmModel(arm) encoders created first identically across arms/targets; batch shuffling torch.Generator().manual_seed(seed+100003); torch.set_num_threads(4), CPU only.",
            "early_stopping": "After each epoch compute target-specific weighted raw binary NLL on selection rows (unclipped logistic nll=logaddexp(0,s)-y*s; weights normalized across selection rows); save best state when val_nll < best_val - 1e-6; stop after 20 non-improving epochs.",
            "candidate_selection": "Train each target/arm/seed/lr independently; choose lowest best selection weighted raw NLL; ties resolve by lr grid order [0.001,0.003] strict <; 4 classifiers x 5 seeds x 2 lr = 40 candidates, 20 selected.",
            "calibration": "For each selected classifier fit one scalar temperature T on calibration rows for that target minimizing weighted clipped binary NLL of sigmoid(s/T) over logT in [-2,3] (scipy minimize_scalar bounded xatol=1e-10); s_raw=z1-z0; s_cal=s_raw/T; calibrated evaluation uses exact unclipped logistic loss on s_cal; no evaluation labels used.",
        },
        "endpoints_and_inference": {
            "evaluation": "171 evaluation blocks / 5472 rows; identical rows for both targets; shape-equal weights; seeds averaged within shape.",
            "primary": {
                "endpoints": {
                    "P1_color_U": "raw U(FUSE2_color)=ln2-NLL on y_color_diff, shape-equal",
                    "P2_texture_U": "raw U(FUSE2_texture)=ln2-NLL on y_texture_diff, shape-equal",
                    "P3_equal_task_mean_above_shared_ceiling": "0.5*(U_color+U_texture) vs shared task-agnostic ceiling ln2/2=0.34657359027997264",
                },
                "inference": "Per shape average model seeds; one-sided shape t test df=9. Primary family m=3 Bonferroni (adjusted p=min(1,3*p_dir); one-sided Bonferroni 95% CI using alpha=0.05/3). Shape-level paired dependence between targets preserved in P3 (same blocks/shapes). Exact sign-flip sensitivity reported.",
                "meaningful_margin": 0.01,
                "decision_rules": {
                    "P1/P2": {"SUPPORTED_MEANINGFUL_U": "p_dir_bonf<0.05 AND mean>=0.01 AND one-sided Bonferroni lower bound>0",
                              "DETECTED_BELOW_MEANINGFUL_MARGIN": "p_dir_bonf<0.05 AND 0<mean<0.01",
                              "NOT_SUPPORTED": "otherwise; no equivalence claim"},
                    "P3": {"SUPPORTED_ABOVE_SHARED_CEILING": "p_dir_bonf<0.05 AND mean>=ln2/2+0.01 AND one-sided Bonferroni lower bound>ln2/2",
                           "DETECTED_ABOVE_CEILING_BELOW_MARGIN": "p_dir_bonf<0.05 AND ln2/2<mean<ln2/2+0.01",
                           "NOT_SUPPORTED": "otherwise (including <=ln2/2)"},
                },
                "overall_status_rules": {
                    "A3_8G_INVALIDATED_GATE_FAILURE": "F1/F2/F3 gate failure",
                    "A3_8G_TARGET_SPECIFIC_UTILITY_SUPPORTED": "P1 AND P2 AND P3 SUPPORTED (both target-specific U supported and mean utility above shared ceiling+margin)",
                    "A3_8G_BOTH_TARGETS_NOT_ABOVE_SHARED_CEILING": "P1 and P2 SUPPORTED but P3 not SUPPORTED",
                    "A3_8G_PARTIAL_TARGET_UTILITY": "exactly one of P1/P2 SUPPORTED (and gates pass)",
                    "A3_8G_PRIMARY_NOT_SUPPORTED": "neither P1 nor P2 SUPPORTED (and gates pass)",
                },
            },
            "secondary": {
                "add2_controls": "Per-target and mean ADD2 raw U/NLL; ADD2 per-block NLL>=ln2 and aggregate U<=0 expected; violations invalidate via F2.",
                "calibrated": "FUSE2/ADD2 calibrated U, NLL; AUROC, balanced accuracy, accuracy; monotone invariance diagnostics.",
                "four_state_performance": "Accuracy, mean predicted probability, NLL, and signed score mean per state 00/01/10/11 for each target/arm/phase and frozen A3-8F checkpoints.",
                "reciprocal_target_evaluation": "Evaluate color-trained classifier scores against texture labels and texture-trained scores against color labels (raw/calibrated), plus frozen A3-8F shared checkpoints on both target labels.",
                "frozen_a3_8f": "Evaluate all 10 frozen A3-8F selected checkpoints (ADD2/FUSE2 x 5 seeds, original A3-8F standardization/hash verified) on A3-8G evaluation blocks for both targets; verify shared mean accuracy<=0.75 and mean NLL>=ln2/2; report per-state and mean reciprocal-target performance.",
                "block_contrasts": "Generalized balanced-block contrast C_bin=(4/N)*sum((2y-1)*s), B=C_bin/8=(1/(2N))*sum((2y-1)*s), M=mean logcosh(s/2); identity NLL=ln2-C_bin/8+M=ln2-B+M; report per target/arm/phase plus identity max error.",
                "bootstrap": "B=2000, default_rng(20261227): per replicate sample n_blocks_shape indices with replacement within each shape; share sampled block indices across targets/arms/seeds/phases/orientations; compute shape-equal mean U per target and equal-task mean using block-level target U; report percentile 95% CI and 5th-percentile lower for FUSE2 raw/calibrated, ADD2, FUSE2-ADD2 contrasts, mean ceiling.",
                "loso": "Leave-one-shape-out recomputation of equal-weight means for primary and secondary U endpoints; report min/max/sign consistency.",
                "nuisance_sensitivity": "Nuisance-only Laplace(+1) lookup using only shape and unordered source cached-seed pair fit on fit role; evaluate on evaluation for each target; report U/NLL/AUROC. Also stratify FUSE2 target-specific U by same vs different source-seed pairs. No causal claim from performance.",
                "orientation_controls": {
                    "slot_swap": "Manifests symmetric both slot orientations; report orientation-specific metrics and |s(x,y)-s(y,x)| gaps; primary averages both orientations equally.",
                    "randomized_orientation": "5 deterministic masks indexed by model seeds r in SEEDS: per block draw flip bit with numpy.random.default_rng(r+800000).integers(0,2,size=n_blocks), shared across both targets, tasks/arms; if flip=1 replace both target labels y with 1-y within that block (all 32 rows), preserving per-image/state marginals; evaluate 5 model seeds x 5 masks=25 combos, report expected negative U.",
                },
                "unimodal_zero_slot": "For every selected new model, zero slot1 or slot2 standardized features on evaluation; evaluate target labels; require max shape U<=1e-6 and NLL>=ln2.",
            },
        },
        "gates": {
            "F1_construction_controls": "Manifest/packing/role/certificate checks pass; metadata isolation passes; unimodal zero-slot max shape U<=1e-6; nuisance-only and randomized-orientation controls do not show one-sided shape t p<0.05 with mean U>=0.01.",
            "F2_additive_bounds": "ADD2 per-block/target NLL>=ln2-1e-6 for all evaluation blocks and aggregate ADD2 U<=1e-6 for both targets; else invalidate.",
            "F3_shared_ceiling_certificate": "Frozen A3-8F shared task-agnostic checkpoints on identical evaluation rows satisfy mean accuracy<=0.75+1e-9 and mean NLL>=ln2/2-1e-6 for both targets; else invalidate/report integrity failure.",
            "causal_scope": "Performance and learned behavior distinguish generic vs target-specific interaction utility only; no causal shortcut-exploitation claim follows from performance alone.",
        },
        "resources": {"cpu_core_hours_cap": 12.0, "storage_gib_cap": 2.0, "gpu_hours": 0.0,
                       "seeds": SEEDS, "cached_comm_only": True, "downloads": 0, "installs": 0, "sealed_access": False},
    }
    with open(PROTO_OUT, "w") as fh:
        json.dump(protocol, fh, indent=2, sort_keys=True)
    ps = sha(PROTO_OUT)
    receipt = {
        "schema_version": "paper_a_a3_8g_freeze_receipt_v1",
        "status": "A3_8G_PROTOCOL_FROZEN_BEFORE_SCORING_OR_TRAINING_OUTCOMES",
        "date": "2026-12-27", "starting_head": head,
        "protocol_sha256": ps, "feasibility_receipt_sha256": sha(FEAS),
        "audit_receipt_sha256": sha(AUDIT), "standardization_sha256": std_sha,
        "manifest_hashes": {r: m["sha256"] for r, m in manifest_block.items()},
        "training_outcomes_seen": False, "scoring_outcomes_seen": False,
        "elapsed_s": time.time() - t0,
    }
    with open(RECEIPT_OUT, "w") as fh:
        json.dump(receipt, fh, indent=2, sort_keys=True)
    print(json.dumps({"status": receipt["status"], "protocol_sha256": ps,
                      "standardization_sha256": std_sha, "param_counts": param_counts,
                      "manifest_count": len(manifest_block)}, indent=2))


if __name__ == "__main__":
    main()
