"""A3-9E preflight and protocol freeze: verify A3-9D manifests/certificates, fit standardization, freeze before training."""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys

import numpy as np

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV_9D = os.path.join(DATA, "paper_a-a3_9d")
PRIV_8G = os.path.join(DATA, "paper_a-a3_8g")
PRIV_8F = os.path.join(DATA, "paper_a-a3_8f")
PRIV = os.path.join(DATA, "paper_a-a3_9e")
PROTO = os.path.join(P, "A3_9E_FROZEN_PROTOCOL.json")
RECEIPT = os.path.join(R, "A3_9E_FREEZE_RECEIPT.json")
REPORT = os.path.join(P, "A3_9E_PREFLIGHT_REPORT.md")
STARTING_HEAD = "1a3b101e2de1129f599183fc428bfcd0f16200a9"
SEEDS = [42, 1027, 3407, 67, 666]
Q_GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
ARMS = ["ADD2", "FUSE2"]
TARGETS = ["color_diff", "texture_diff"]
TARGET_SHORT = {"color_diff": "C", "texture_diff": "T"}
STATE_ORDER = ["00", "01", "10", "11"]
PIN_COMM = "f1fc87f889892ac6d61ee31659e0f1c46c249d58"
PIN_SYNIB = "3f3d3b86b7487a51175fe362e3b911ddd4c06e16"
Q_GRID_FROZEN = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rec_hash(path, label):
    return {"label": label, "bytes": os.path.getsize(path), "sha256": sha_file(path)}


def main():
    os.makedirs(PRIV, exist_ok=True)
    if os.path.exists(os.path.join(PRIV, "runs")):
        raise RuntimeError("training runs directory exists before freeze")
    checks = {}
    # ---------- preserved A3-9D / A3-8G / feature hashes ----------
    preserved = []
    pub_rel = [
        "acmmm/paper_a/A3_9D_FROZEN_PROTOCOL.json",
        "acmmm/paper_a/A3_9D_COMM_CONSTRUCTION_REPORT.md",
        "acmmm/paper_a/A3_9D_COMM_CERTIFICATES.md",
        "acmmm/paper_a/receipts/A3_9D_FREEZE_RECEIPT.json",
        "acmmm/paper_a/receipts/A3_9D_COMM_CONSTRUCTION_RECEIPT.json",
        "acmmm/paper_a/receipts/A3_9D_VERIFY_RECEIPT.json",
        "acmmm/paper_a/A3_8G_FROZEN_PROTOCOL.json",
        "acmmm/paper_a/a3_8g_train.py",
        "acmmm/paper_a/a3_8b_core.py",
        "acmmm/paper_a/receipts/A3_8G_TRAINING_RECEIPT.json",
    ]
    for rel in pub_rel:
        preserved.append(rec_hash(os.path.join(WORKTREE, rel), rel))
    priv_rel = [
        ("private:paper_a-a3_9d/comm_blocks_private_v1.json", os.path.join(PRIV_9D, "comm_blocks_private_v1.json")),
        ("private:paper_a-a3_9d/comm_assignments_private_v1.json", os.path.join(PRIV_9D, "comm_assignments_private_v1.json")),
        ("private:paper_a-a3_9d/comm_certificates_private_v1.json", os.path.join(PRIV_9D, "comm_certificates_private_v1.json")),
        ("private:paper_a-a3_9d/comm_fixed_blocks_private_v1.json", os.path.join(PRIV_9D, "comm_fixed_blocks_private_v1.json")),
        ("private:paper_a-a3_9f/coMM_content_unique_features_private_v1.npz", os.path.join(PRIV_8F, "coMM_content_unique_features_private_v1.npz")),
    ]
    for fn in ["fit_blocks.json", "selection_blocks.json", "calibration_blocks.json", "evaluation_blocks.json"]:
        priv_rel.append((f"private:paper_a-a3_8g/blocks/{fn}", os.path.join(PRIV_8G, "blocks", fn)))
    for seed in SEEDS:
        for q in Q_GRID:
            qtag = f"q{q:g}".replace(".", "p")
            fp = os.path.join(PRIV_9D, "comm_supports_private", f"seed{seed}_{qtag}.npz")
            priv_rel.append((f"private:paper_a-a3_9d/comm_supports_private/seed{seed}_{qtag}.npz", fp))
    for role in ["selection", "calibration", "evaluation"]:
        fp = os.path.join(PRIV_9D, "comm_supports_private", f"fixed_{role}_rows.npz")
        priv_rel.append((f"private:paper_a-a3_9d/comm_supports_private/fixed_{role}_rows.npz", fp))
    # fix label typo direction? store actual label as given in receipt loop
    priv_rel = [(lab.replace("a3_9f/coMM", "a3_8f/coMM"), path) for lab, path in priv_rel]
    for lab, path in priv_rel:
        preserved.append(rec_hash(path, lab))
    checks["preserved_artifacts_exist"] = True
    # ---------- A3-9D receipts / manifest verification ----------
    comm_r = json.load(open(os.path.join(R, "A3_9D_COMM_CONSTRUCTION_RECEIPT.json")))
    ver_r = json.load(open(os.path.join(R, "A3_9D_VERIFY_RECEIPT.json")))
    checks["a3_9d_statuses"] = bool(comm_r["status"] == "A3_9D_COMM_CONSTRUCTION_VERIFIED"
                                    and ver_r["status"] == "A3_9D_VERIFY_VERIFIED"
                                    and all(comm_r["checks"].values()) and all(ver_r["checks"].values()))
    # compare private hashes from A3-9D receipt
    mh = comm_r["private_manifest_hashes"]
    for key, item in mh.items():
        if key == "support_files_count":
            continue
        path = os.path.join(DATA, item["label"].replace("private:", ""))
        if sha_file(path) != item["sha256"] or os.path.getsize(path) != item["bytes"]:
            checks["a3_9d_statuses"] = False
    # block manifest inventory
    blocks_m = json.load(open(os.path.join(PRIV_9D, "comm_blocks_private_v1.json")))
    inv = blocks_m["inventory"]
    checks["inventory_1700_q_grid"] = bool(inv["B_train"] == 1700 and len(inv["blocks"]) == 1700 and len(inv["excluded_blocks"]) == 15
                                           and [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0] == Q_GRID)
    # features and supports
    fz = np.load(os.path.join(PRIV_8F, "coMM_content_unique_features_private_v1.npz"))
    features = fz["features"].astype(np.float32)
    checks["features_shape_finite"] = bool(features.shape == (25999, 512) and np.isfinite(features).all())
    union_indices = set(); support_checks = True; weight_checks = True
    labels_ok = True; target_margins = True; fixed_ok = True
    for seed in SEEDS:
        for q in Q_GRID:
            qtag = f"q{q:g}".replace(".", "p")
            z = np.load(os.path.join(PRIV_9D, "comm_supports_private", f"seed{seed}_{qtag}.npz"))
            if len(z["y_color_diff"]) != 27200 or len(set(z["block_id"].tolist())) != 1700:
                support_checks = False
            idxs = set(int(x) for x in z["slot1_feature_index"].tolist()) | set(int(x) for x in z["slot2_feature_index"].tolist())
            union_indices |= idxs
            if len(idxs) != 13600 or max(idxs) >= len(features):
                support_checks = False
            yC = z["y_color_diff"].astype(np.int64); yT = z["y_texture_diff"].astype(np.int64); w = z["weight_q"].astype(np.float64)
            if not (set(np.unique(yC).tolist()) <= {0, 1} and set(np.unique(yT).tolist()) <= {0, 1}):
                labels_ok = False
            if abs(float(w.sum()) - 1.0) > 1e-12:
                weight_checks = False
            if abs(float(yC.mean()) - 0.5) > 1e-12 or abs(float(yT.mean()) - 0.5) > 1e-12:
                target_margins = False
            shape_w = {int(s): float(w[z["shape"].astype(np.int64) == s].sum()) for s in range(10)}
            if any(abs(v - 0.1) > 1e-12 for v in shape_w.values()):
                weight_checks = False
    if len(union_indices) != 13600:
        support_checks = False
    for role, nrows in [("selection", 16640), ("calibration", 16800), ("evaluation", 5472)]:
        z = np.load(os.path.join(PRIV_9D, "comm_supports_private", f"fixed_{role}_rows.npz"))
        if len(z["y_color_diff"]) != nrows or abs(float(z["weight"].sum()) - 1.0) > 1e-12:
            fixed_ok = False
        if role == "evaluation":
            # four states equal 8 per block, 32 rows/block, 171 blocks
            if len(z["state"]) != 5472 or len(set(z["block_id"].tolist())) != 171:
                fixed_ok = False
    checks["supports_13600_images_N27200"] = bool(support_checks)
    checks["targets_labels_and_margins"] = bool(labels_ok and target_margins)
    checks["shape_equal_weights_0p1"] = bool(weight_checks and fixed_ok)
    checks["a3_9d_certificates_verified"] = bool(comm_r["certificate_summary"]["all_supports_basic_checks_ok"]
                                                   and comm_r["certificate_summary"]["K22_all_ok"]
                                                   and comm_r["certificate_summary"]["unimodal_all_ok"])
    # ---------- standardization once on unique selected training images ----------
    idxs = sorted(union_indices)
    xf = features[np.asarray(idxs, dtype=np.int64)]
    mu = xf.mean(axis=0).astype(np.float32)
    sd = np.maximum(xf.std(axis=0, ddof=0).astype(np.float32), np.float32(1e-6))
    std_path = os.path.join(PRIV, "standardization_fit_selected_train_unique_private_v1.npz")
    np.savez(std_path, mu=mu, sd=sd, selected_unique_feature_indices=np.asarray(idxs, dtype=np.int64))
    checks["standardization_finite_positive"] = bool(np.isfinite(mu).all() and np.isfinite(sd).all() and np.all(sd > 0)
                                                       and len(idxs) == 13600)
    std_sha = sha_file(std_path)
    # freezes before training artifacts
    no_training = not any(os.path.exists(os.path.join(PRIV, x)) for x in ["runs", "analysis_private_v1.json"])
    checks["no_training_artifacts_before_freeze"] = bool(no_training)
    # ---------- protocol ----------
    proto = {
        "schema_version": "paper_a_a3_9e_frozen_protocol_v1",
        "status": "FROZEN_BEFORE_A3_9E_TRAINING_OR_OUTCOMES",
        "date": "2026-12-28", "branch": "codex/acmmm-audit", "starting_head": STARTING_HEAD,
        "seeds": SEEDS, "q_grid": Q_GRID, "arms": ARMS, "targets": TARGETS,
        "pins": {"comm_official": PIN_COMM, "synib": PIN_SYNIB},
        "scope": {"cpu_only": True, "gpu_hours": 0.0, "cpu_core_hours_cap": 12.0, "storage_gib_cap": 2.0,
                  "downloads": 0, "installs": 0, "backbone_training": False, "cached_features_only": True,
                  "sealed_access": False, "concept_or_lit_review": False, "publication_verdict": False,
                  "redesign": False, "icme": False, "paper_b": False},
        "preserved_artifacts": preserved,
        "data": {
            "primary_supports": "A3-9D private support NPZ files seed{seed}_q{q}.npz: N=27,200 rows, 1,700 blocks x 16 rows; agreement/conflict states; labels y_color_diff/y_texture_diff; shape-equal row weight_q sum1 with 0.1 per shape; identical rows/features for C and T.",
            "fixed_roles": "A3-9D private fixed rows NPZ selection/calibration/evaluation matched to A3-8G certified fully crossed blocks (520/525/171 blocks; 16,640/16,800/5,472 rows; 32 rows/block, 4 states x8 rows; original A3-8G weight_shape_equal sum1, 0.1 per shape).",
            "standardization": {
                "fit_population": "unique images appearing in the 1,700 selected training blocks (13,600 unique feature indices); fitted once; not refit per q/seed/target/role",
                "formula": "mu=float32 mean over unique selected raw cached features; sd=max(float32 std(ddof=0),1e-6); standardized=(raw-mu)/sd in float32",
                "private_file": "private:paper_a-a3_9e/standardization_fit_selected_train_unique_private_v1.npz", "sha256": std_sha,
            },
            "targets": {"C": "color_diff y_color_diff", "T": "texture_diff y_texture_diff"},
            "weighting": "preserve shape-equal weights from A3-9D/A3-8G; achieved weighted q documented in receipt (unweighted q exact); model loss normalizes weights within each minibatch by mean as A3-8G.",
        },
        "training": {
            "architecture": "exact a3_8b_core.ArmModel ADD2/FUSE2 (same as A3-8G); parameter counts ADD2 74244, FUSE2 82370.",
            "optimizer": "torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4), batch size 256.",
            "loss": "A3-8G weighted cross-entropy on 2-class logits: el=F.cross_entropy(logits,y,reduction='none'); wb=w_batch/w_batch.mean(); mean(el*wb).",
            "initialization": "per run torch.manual_seed(seed); np.random.seed(seed); ArmModel(arm) creates encoders first (same encoder init across arms/targets/qs for seed); primary ordinary runs use unmodified model.",
            "batch_order": "torch.Generator().manual_seed(seed+100003); each epoch torch.randperm(27200, generator=gen) shared across targets/qs/arms of same seed; minibatches 256.",
            "threading": "each training worker torch.set_num_threads(1), OMP_NUM_THREADS=1, MKL_NUM_THREADS=1 for deterministic CPU replay; parallel workers independent.",
            "primary": "ordinary runs (ADD2/FUSE2 x C/T x 7 q x 5 seeds = 140): train continuously from epoch1; record epochs1,2,5,10,20 states and evaluation-role logits as descriptive trajectories; fixed primary analysis at epoch20 raw logits, no validation selection, no early-stopping effect on primary epoch20.",
            "secondary": "same continuous trajectory, kept separate: after each epoch compute weighted selection-role raw NLL; save best state when val_nll < best_val - 1e-6; patience20 non-improving epochs; stop at max100 epochs; after trajectory fit scalar temperature T on calibration-role raw logits minimizing weighted clipped binary NLL over logT in [-2,3] (A3-8G fit_temperature_weighted, xatol=1e-10). Store selected state and selection/calibration/evaluation logits separate from primary.",
            "runs_total": {"ordinary": 140, "q1_swapped_head_control": 10},
            "q1_swapped_head_control": "q=1, FUSE2, both targets C/T, all 5 seeds: after ordinary ArmModel(seed) init, swap both output head weights and biases (row0<->row1) before training; then identical training/secondary protocol. Ordinary initialization main results preserved separately.",
        },
        "evaluation": {
            "role": "fixed A3-9D evaluation role (171 A3-8G certified fully crossed blocks, 5,472 rows), shape-equal weights, raw score s=logit1-logit0 unless stated calibrated.",
            "ties": "accuracy half-credit exact ties: contribution 1 if s*y>0, 0.5 if s==0, else0 (weighted mean); NLL unclipped logistic ln2 - weighted NLL; AUROC weighted with 0.5 credit exact ties; all weights shape-equal / normalized within evaluated subset.",
            "per_run_metrics": "for each run and target: intended target U/AUROC/accuracy; alternative other-target U/AUROC/accuracy on same raw score (no sign flip); raw DC=0.5*(mu10+mu11-mu00-mu01), DT=0.5*(mu01+mu11-mu00-mu10), DCT=mu11-mu10-mu01+mu00 from shape-equal four-state raw score means mu_ct; four-state mean scores and weighted half-credit state accuracy; agreement-subset (states00/11, C=T) and conflict-subset (states01/10, C!=T) intended accuracy.",
            "identities": "verify for all primary raw scores: U_C - (DC/4 - mean_logcosh(s/2)) residual, U_T - (DT/4 - mean_logcosh(s/2)) residual, and U_C-U_T-(DC-DT)/4; tolerance 1e-8.",
            "additive_bounds": "for every ADD2 ordinary primary score (all recorded epochs, confirm epoch20), every evaluation block NLL for both C and T >= ln2 within max violation <=1e-6 and aggregate ADD2 U <=1e-6 for both targets (A3-8G threshold).",
            "distinguishing_accuracy_A": {
                "definition": "For model trained on target t at q, primary epoch20 raw eval: A(t,q)=intended half-credit accuracy on conflict subset (C!=T) if q<0.5; on agreement subset (C=T) if q>0.5; average of the two subset accuracies equally if q==0.5.",
                "pooling": "per seed and shape compute A; average paired seeds equally within shape: A_bar(t,q,shape). For delta in {0,0.10,0.25}: A_pool(t,delta,shape)=0.5*(A_bar(t,delta,shape)+A_bar(t,1-delta,shape)); for delta=0.5 use A_bar(t,0.5,shape) once. Direction tables report low q=delta and high q=1-delta separately per target; target tables report C and T separately.",
                "M": "M(delta,shape)=0.5*(A_pool(color_diff,delta,shape)+A_pool(texture_diff,delta,shape)).",
            },
        },
        "primary_fuse2_contrasts": {
            "population": "FUSE2 ordinary primary epoch20 raw evaluation; 10 shape-level paired contrasts; paired seeds averaged equally within shape; target-paired M for H1/H2; target difference for H3.",
            "hypotheses": {
                "H1": "M(0.10)-M(0)>0 (one-sided upper-tail t, df=9)",
                "H2": "M(0.50)-M(0.10)>0 (one-sided upper-tail t, df=9)",
                "H3": "A_color(0.10 pooled)-A_texture(0.10 pooled)!=0 (two-sided t, df=9)",
            },
            "inference": "shape-level paired contrast values d_sh (10 shapes); estimate=mean(d_sh); se=sd(ddof=1)/sqrt(10); t=estimate/se; df=9 reference t distribution; 95% two-sided CI estimate +/- t_{0.975,9}*se; raw p one-sided/sided as above; Holm-3 step-down adjustment over the three raw p-values, reject if Holm p<0.05; no iid row/block/seed inference.",
            "sensitivity": "exact sign-flip over all 2^10=1024 sign assignments on the 10 shape contrasts (one-sided H1/H2: fraction sign-flipped mean >= observed mean; H3 two-sided: fraction |mean| >= |observed|); leave-one-shape-out recomputing estimate/t/raw p and Holm-3 adjusted p dropping each shape; seed-specific estimates using each seed's shape-level contrasts and range across 5 seeds. All other analyses descriptive; limited shape population (10 shapes) and historical exposure disclosed; no post-hoc tuning.",
        },
        "checks": checks,
        "resource_accounting": "track per-run process CPU/elapsed in meta; enforce total CPU <=12 core-hours; GPU0; no downloads/installs/backbone extraction; private outputs under private:paper_a-a3_9e/*; public-safe artifacts only.",
    }
    json.dump(proto, open(PROTO, "w"), indent=2, sort_keys=True)
    proto_sha = sha_file(PROTO)
    status = "A3_9E_PROTOCOL_FROZEN_VERIFIED" if all(checks.values()) else "A3_9E_PREFLIGHT_FAILED"
    freeze_r = {"schema_version": "paper_a_a3_9e_freeze_receipt_v1", "status": status, "date": "2026-12-28",
                "starting_head": STARTING_HEAD, "protocol_sha256": proto_sha, "seeds": SEEDS, "q_grid": Q_GRID,
                "pins": {"comm_official": PIN_COMM, "synib": PIN_SYNIB}, "checks": checks,
                "standardization_sha256": std_sha, "preserved_artifacts": preserved,
                "n_expected_runs": {"ordinary": 140, "swapped_head": 10}}
    json.dump(freeze_r, open(RECEIPT, "w"), indent=2, sort_keys=True)
    rep = []
    rep.append("# A3-9E Preflight and Frozen Protocol Report\n")
    rep.append(f"**Date:** 2026-12-28  \n**Starting HEAD:** `{STARTING_HEAD}`  \n**Status:** `{status}`  \n**Protocol SHA-256:** `{proto_sha}`  \n**Freeze receipt:** `receipts/A3_9E_FREEZE_RECEIPT.json`\n")
    rep.append("- Preflight checks: " + ", ".join(f"`{k}={v}`" for k, v in checks.items()) + ".\n")
    rep.append("- Reused A3-9D exact 1,700-block training inventory, q grid `[0,.10,.25,.50,.75,.90,1]`, 35 supports (27,200 rows each), 13,600 unique training images, shape-equal weights (0.1/shape), exact fixed selection/calibration/evaluation roles; preserved all A3-9D/A3-8G/cached-feature hashes listed in receipt.\n")
    rep.append(f"- Standardization fit once on 13,600 unique selected training images: `mu`/`sd` float32 ddof=0 floor `1e-6`; private file SHA-256 `{std_sha}`.\n")
    rep.append("- Training frozen before any run: 140 ordinary runs (ADD2/FUSE2 × C/T × 7 q × 5 seeds) with A3-8G ArmModel/AdamW lr=.001 wd=1e-4 batch256, shared init/batch order, primary fixed epoch20 at epochs 1,2,5,10,20 trajectories, secondary A3-8G early-stop selection/calibration max100 epochs kept separate; 10 q=1 FUSE2 output-head-swapped controls.\n")
    rep.append("- Evaluation/metrics frozen before outcomes: fixed evaluation role shape-equal weighting, half-credit ties, intended/alternative U/AUROC/accuracy, raw DC/DT/DCT, four-state means, agreement/conflict accuracy, additive bounds and UC-UT=(DC-DT)/4; distinguishing accuracy A(target,q), delta pooling, M(delta); primary FUSE2 H1/H2/H3 shape-level paired t df=9, Holm-3, CIs, exact sign-flip, LOSO, seed ranges, all other analyses descriptive. CPU-only cap 12 core-hours, GPU0, no downloads/installs/backbone extraction/sealed access/ICME/Paper B. **STOP after A3-9E.**\n")
    open(REPORT, "w").write("".join(rep))
    print(json.dumps({"status": status, "protocol_sha256": proto_sha, "checks": checks,
                      "standardization_sha256": std_sha, "preserved_count": len(preserved)}, indent=1))
    if status != "A3_9E_PROTOCOL_FROZEN_VERIFIED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
