"""A3-10A preflight/freeze: outcome-blind matched abstract supervision and concrete support diversity construction."""
from __future__ import annotations

import hashlib
import json
import os

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV_9D = os.path.join(DATA, "paper_a-a3_9d")
PRIV_9E = os.path.join(DATA, "paper_a-a3_9e")
PRIV_9F = os.path.join(DATA, "paper_a-a3_9f")
PRIV_8F = os.path.join(DATA, "paper_a-a3_8f")
PRIV_8G = os.path.join(DATA, "paper_a-a3_8g")
PRIV = os.path.join(DATA, "paper_a-a3_10a")
PROTO = os.path.join(P, "A3_10A_FROZEN_PROTOCOL.json")
RECEIPT = os.path.join(R, "A3_10A_FREEZE_RECEIPT.json")
REPORT = os.path.join(P, "A3_10A_PREFLIGHT_REPORT.md")
STARTING_HEAD = "f222a178c2671f0bfd8ae9e5734aed4e6ee02a08"
SEEDS = [42, 1027, 3407, 67, 666]
DIRECTIONS = ["up", "down"]
ASSIGNMENTS = [0, 1, 2]
KS = [1, 10, 170]
ALPHAS = [0.01, 0.10]
TARGETS = ["color_diff", "texture_diff"]
PIN_COMM = "f1fc87f889892ac6d61ee31659e0f1c46c249d58"
PIN_SYNIB = "3f3d3b86b7487a51175fe362e3b911ddd4c06e16"
SUPPORT_FIELDS = ["block_id", "state", "orientation", "slot1_image_id", "slot2_image_id",
                  "slot1_feature_index", "slot2_feature_index", "slot1_render_set", "slot2_render_set",
                  "slot1_color", "slot2_color", "slot1_texture", "slot2_texture",
                  "y_color_diff", "y_texture_diff", "weight_q", "shape"]


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rec(path, label):
    return {"label": label, "bytes": os.path.getsize(path), "sha256": sha_file(path)}


def main():
    os.makedirs(PRIV, exist_ok=True)
    if os.path.exists(os.path.join(PRIV, "inventory_private_v1.json")):
        raise RuntimeError("A3-10A private construction artifacts already exist before freeze")
    preserved = []
    pub_rel = [
        "acmmm/paper_a/a3_8b_core.py",
        "acmmm/paper_a/a3_8g_train.py",
        "acmmm/paper_a/a3_9d_comm_construct.py",
        "acmmm/paper_a/a3_9e_preflight_freeze.py",
        "acmmm/paper_a/a3_9e_train.py",
        "acmmm/paper_a/a3_9f_preflight_freeze.py",
        "acmmm/paper_a/a3_9f_train.py",
        "acmmm/paper_a/A3_8G_FROZEN_PROTOCOL.json",
        "acmmm/paper_a/A3_9D_FROZEN_PROTOCOL.json",
        "acmmm/paper_a/A3_9D_COMM_CONSTRUCTION_REPORT.md",
        "acmmm/paper_a/A3_9D_COMM_CERTIFICATES.md",
        "acmmm/paper_a/A3_9D_COMM_TABLES.csv",
        "acmmm/paper_a/A3_9E_FROZEN_PROTOCOL.json",
        "acmmm/paper_a/A3_9E_PREFLIGHT_REPORT.md",
        "acmmm/paper_a/A3_9E_SCIENTIFIC_REPORT.md",
        "acmmm/paper_a/A3_9F_FROZEN_PROTOCOL.json",
        "acmmm/paper_a/A3_9F_PREFLIGHT_REPORT.md",
        "acmmm/paper_a/A3_9F_SCIENTIFIC_REPORT.md",
        "acmmm/paper_a/A3_9F_R_ERRATUM.md",
        "acmmm/paper_a/A3_9F_R_CORRECTED_TABLES.md",
        "acmmm/paper_a/receipts/A3_8G_TRAINING_RECEIPT.json",
        "acmmm/paper_a/receipts/A3_9D_FREEZE_RECEIPT.json",
        "acmmm/paper_a/receipts/A3_9D_COMM_CONSTRUCTION_RECEIPT.json",
        "acmmm/paper_a/receipts/A3_9D_VERIFY_RECEIPT.json",
        "acmmm/paper_a/receipts/A3_9E_FREEZE_RECEIPT.json",
        "acmmm/paper_a/receipts/A3_9E_TRAINING_RECEIPT.json",
        "acmmm/paper_a/receipts/A3_9E_ANALYSIS_RECEIPT.json",
        "acmmm/paper_a/receipts/A3_9E_VERIFY_RECEIPT.json",
        "acmmm/paper_a/receipts/A3_9F_FREEZE_RECEIPT.json",
        "acmmm/paper_a/receipts/A3_9F_TRAINING_RECEIPT.json",
        "acmmm/paper_a/receipts/A3_9F_ANALYSIS_RECEIPT.json",
        "acmmm/paper_a/receipts/A3_9F_VERIFY_RECEIPT.json",
        "acmmm/paper_a/receipts/A3_9F_R_CORRECTED_ANALYSIS_RECEIPT.json",
        "acmmm/paper_a/receipts/A3_9F_R_VERIFY_RECEIPT.json",
    ]
    for rel in pub_rel:
        preserved.append(rec(os.path.join(WORKTREE, rel), rel))
    priv_rel = [
        ("private:paper_a-a3_8f/coMM_content_unique_features_private_v1.npz", os.path.join(PRIV_8F, "coMM_content_unique_features_private_v1.npz")),
        ("private:paper_a-a3_9d/comm_blocks_private_v1.json", os.path.join(PRIV_9D, "comm_blocks_private_v1.json")),
        ("private:paper_a-a3_9d/comm_assignments_private_v1.json", os.path.join(PRIV_9D, "comm_assignments_private_v1.json")),
        ("private:paper_a-a3_9d/comm_certificates_private_v1.json", os.path.join(PRIV_9D, "comm_certificates_private_v1.json")),
        ("private:paper_a-a3_9d/comm_fixed_blocks_private_v1.json", os.path.join(PRIV_9D, "comm_fixed_blocks_private_v1.json")),
        ("private:paper_a-a3_9e/standardization_fit_selected_train_unique_private_v1.npz", os.path.join(PRIV_9E, "standardization_fit_selected_train_unique_private_v1.npz")),
        ("private:paper_a-a3_9f/lowbudget_supports_private_v1.json", os.path.join(PRIV_9F, "lowbudget_supports_private_v1.json")),
    ]
    for role in ["fit", "selection", "calibration", "evaluation"]:
        priv_rel.append((f"private:paper_a-a3_8g/blocks/{role}_blocks.json", os.path.join(PRIV_8G, "blocks", f"{role}_blocks.json")))
    for seed in SEEDS:
        for q in ["q0", "q1", "q0p1", "q0p9"]:
            priv_rel.append((f"private:paper_a-a3_9d/comm_supports_private/seed{seed}_{q}.npz", os.path.join(PRIV_9D, "comm_supports_private", f"seed{seed}_{q}.npz")))
    for role in ["selection", "calibration", "evaluation"]:
        priv_rel.append((f"private:paper_a-a3_9d/comm_supports_private/fixed_{role}_rows.npz", os.path.join(PRIV_9D, "comm_supports_private", f"fixed_{role}_rows.npz")))
    for lab, path in priv_rel:
        preserved.append(rec(path, lab))

    checks = {}
    # Historical status and pins
    comm = json.load(open(os.path.join(R, "A3_9D_COMM_CONSTRUCTION_RECEIPT.json")))
    ver9d = json.load(open(os.path.join(R, "A3_9D_VERIFY_RECEIPT.json")))
    an9e = json.load(open(os.path.join(R, "A3_9E_ANALYSIS_RECEIPT.json")))
    an9f = json.load(open(os.path.join(R, "A3_9F_ANALYSIS_RECEIPT.json")))
    ver9f = json.load(open(os.path.join(R, "A3_9F_VERIFY_RECEIPT.json")))
    fr9f = json.load(open(os.path.join(R, "A3_9F_FREEZE_RECEIPT.json")))
    fr9e = json.load(open(os.path.join(R, "A3_9E_FREEZE_RECEIPT.json")))
    checks["historical_statuses_and_pins"] = bool(
        comm["status"] == "A3_9D_COMM_CONSTRUCTION_VERIFIED" and ver9d["status"] == "A3_9D_VERIFY_VERIFIED"
        and an9e["status"] == "A3_9E_ANALYSIS_VERIFIED" and an9f["status"] == "A3_9F_ANALYSIS_VERIFIED"
        and ver9f["status"] == "A3_9F_VERIFY_VERIFIED"
        and comm["pins"]["comm_official"] == PIN_COMM and fr9f["pins"]["comm_official"] == PIN_COMM
        and comm["pins"]["synib"] == PIN_SYNIB and fr9f["pins"]["synib"] == PIN_SYNIB)
    # q0/q1 footprint
    z0 = __import__("numpy").load(os.path.join(PRIV_9D, "comm_supports_private", "seed42_q0.npz"))
    z1 = __import__("numpy").load(os.path.join(PRIV_9D, "comm_supports_private", "seed42_q1.npz"))
    checks["base_q0_q1_shape"] = bool(len(z0["y_color_diff"]) == 27200 and len(z1["y_color_diff"]) == 27200
                                     and len(set(z0["block_id"].tolist())) == 1700)
    checks["historical_artifacts_present"] = True
    checks["no_a3_10a_training_artifacts_before_freeze"] = not any(
        os.path.exists(os.path.join(PRIV, x)) for x in ["runs", "models", "predictions", "training"])
    checks["no_a3_10a_inventory_before_freeze"] = not os.path.exists(os.path.join(PRIV, "inventory_private_v1.json"))

    proto = {
        "schema_version": "paper_a_a3_10a_frozen_protocol_v1",
        "status": "FROZEN_BEFORE_A3_10A_CONSTRUCTION_OR_SYNTHETIC_VERIFICATION",
        "date": "2026-12-28",
        "branch": "codex/acmmm-audit",
        "starting_head": STARTING_HEAD,
        "study": "Matched abstract supervision and concrete support diversity: outcome-blind feasibility and construction only",
        "seeds": SEEDS, "directions": DIRECTIONS, "assignments": ASSIGNMENTS,
        "ks": KS, "alphas": ALPHAS, "targets": TARGETS,
        "pins": {"comm_official": PIN_COMM, "synib": PIN_SYNIB},
        "scope": {
            "cpu_only": True, "gpu_hours": 0.0, "no_model_training": True,
            "no_new_outcome_scoring": True, "no_downloads": True, "no_installs": True,
            "no_backbone_extraction": True, "no_sealed_access": True,
            "no_historical_modification": True, "no_icme": True, "no_paper_b": True,
            "no_publication_verdict": True, "cached_features_only": True,
        },
        "definitions": {
            "blocks": "A3-9D 1700-block training inventory (A3-8G fit blocks minus 15 deterministic exclusions), canonical block order.",
            "q0_q1": "For every block, A3-9D q=0 support is its 16-row agreement endpoint (states 00/11); q=1 support is its 16-row conflict endpoint (states 01/10). Both use the identical 8 images/feature indices per block.",
            "background_stream": "Direction up: all 1700 blocks at the q=0 agreement endpoint (27,200 rows, fixed across k/alpha/assignment/seed/target). Direction down: all 1700 blocks at the q=1 conflict endpoint (27,200 rows, fixed across k/alpha/assignment/seed/target).",
            "distinguishing_stream": "Complementary endpoint on k selected blocks from the 1700-block inventory: direction up uses conflict endpoint (q=1 rows) of selected blocks; direction down uses agreement endpoint (q=0 rows). Same selected blocks/rows/weights for both targets C/T (paired across targets).",
            "inventory_construction": "Outcome-blind deterministic nested MILP selection per seed/direction/assignment from all 1700 blocks using only block shape/color/texture attributes and seeded random tie costs: S1 subset S10 subset S170; k=10 exactly one block per shape and exact color/texture endpoint incidence balance (2 per color/texture); k=170 exactly 17 blocks per shape and exact color/texture incidence balance (34 per color/texture); k=1 single block with shape assigned globally balanced across the 30 streams (each shape 3 times) but residual per-stream one-hot shape and partial color/texture imbalance unavoidable and reported. Historical A3-9D/A3-9F inventories are preserved unchanged and not overwritten.",
            "background_update_schedule": "Fixed global grouping of all 1700 blocks into 170 updates of 10 complete blocks (160 rows): 162 updates contain one block of each of 10 shapes; 5 updates omit shape 9 and duplicate one of the 8 shapes with 171 blocks; 3 updates omit shape 4 and duplicate one of the 8 shapes with 171 blocks; every block appears exactly once. Update t's background sub-batch is the 16 endpoint rows of its 10 blocks (80/80 endpoint states). Same grouping/order across all conditions; endpoint rows selected by direction.",
            "distinguishing_update_schedule": "170 updates x 16 rows, each update containing the complete 16-row complementary endpoint support of one selected distinguishing block. k=1: same block in all 170 updates (each row repeated 170 times/epoch). k=10: sorted canonical S10, 17 rounds each containing each of the 10 blocks once (round rotation deterministic; each row repeated 17 times/epoch). k=170: deterministic derived permutation of sorted canonical S170, each block once (each row repeated 1 time/epoch).",
            "loss": "Per update t: background_loss = sum_{i in 160 bg rows} w_bg_i*CE_i / sum_{i in batch} w_bg_i (stream-local weighted mean using historical shape-equal w_bg_i=1/(10*n_shape*16), sum1 over 27200); distinguishing_loss = sum_{p in 16 dist rows} w_dist_unique_p*CE_p / sum_{p in batch} w_dist_unique_p (uniform over the selected block's 16 rows; distinguishing shape-equal stream weights per represented shape 1/m, per block 1/(m*n_s), per unique row 1/(m*n_s*16), sum1 over unique rows). L_t=(1-alpha)*background_loss_t+alpha*distinguishing_loss_t. No cross-stream minibatch weight normalization. Epoch loss = average over 170 updates (equivalently sum of updates divided by 170). Effective epoch row/presentation weights: bg row (1-alpha)/170 * w_bg_i / W_bg_batch; dist presentation alpha/(2720) uniformly; unique distinguishing row repeated r=170/k times.",
            "realized_loss_and_abstract_supervision": "Effective epoch loss weights sum to (1-alpha) background and alpha distinguishing. Direction up weighted P(C,T): states (00,01,10,11)=((1-alpha)/2, alpha/2, alpha/2, (1-alpha)/2). Direction down: (alpha/2, (1-alpha)/2, (1-alpha)/2, alpha/2). Target marginals both 0.5; weighted conflict q=alpha (up) or 1-alpha (down); identical across k/assignment/seed/target for each direction and alpha.",
            "certificates": "For each direction and alpha across k=1,10,170: independently enumerated weighted P(C,T), target prevalence, all 16 deterministic Boolean-rule risks against C and T; zero-risk compatible intended-rule version space (expected singleton {C} for C and {T} for T given all four states positive); alternative-rule accuracy (C:=T/C:=1-T) and optimal NLL H_b(q); unimodal ln2 and additive ln2 bounds under exact orientation-symmetric/label-balanced block conditions (analytical and enumerated); unchanged fixed selection/calibration/evaluation roles and A3-9E standardization.",
            "historical_protocol_changes": [
                "A3-9D/A3-9F used a single merged support where k blocks changed endpoint within one weighted risk and objective shape-equal global weights; A3-10A uses a fixed 27,200-row endpoint background stream plus a complementary k-block distinguishing stream mixed by alpha.",
                "Historical merged shape-equal weights yielded weighted-vs-unweighted q conflicts up to 9.71e-5 (A3-9F); two-stream stream-local mixture makes weighted P(C,T) depend only on direction/alpha and exact across k.",
                "Historical trainer used 107 batches/epoch over 27,200 rows (256-row batches, final partial batch), per-batch weight mean normalization, per-epoch random permutation; A3-10A uses 170 fixed deterministic updates of 160 background + 16 distinguishing rows, stream-local normalization, no cross-stream normalization, fixed epoch schedule.",
                "Historical A3-9F distinguishing pools were seed-specific 170-block sets from A3-9D q=.1/q=.9 assignments and had shape counts 16/18 or 17 for some seed/directions (not 17 per shape in 8/10 seed-direction pairs); A3-10A constructs new shape-balanced nested inventories from all 1700 blocks, preserving historical inventories separately.",
                "A3-10A uses k={1,10,170}, alpha={.01,.10}, 3 assignment streams per seed/direction, paired across targets; no model training or outcome scoring is performed in A3-10A.",
            ],
        },
        "synthetic_batching_verification": {
            "only": "deterministic synthetic row losses/features/labels and fixed parameter gradient tests; no real outcomes and no model fitting/training",
            "tests": ["exact per-update stream mass coefficients (1-alpha, alpha) on constant synthetic losses",
                      "epoch effective weight sums exact stream and per-state/per-shape masses",
                      "gradient decomposition g=(1-alpha)g_bg+alpha g_dist and finite-difference agreement",
                      "bitwise deterministic replay", "negative control showing cross-stream normalization changes mass ratio and is not used"],
        },
        "preserved_artifacts": preserved,
        "fail_closed": "Stop on any hash mismatch, non-finite value, nesting/balance violation, certificate discrepancy, synthetic gradient failure, or historical modification.",
        "stop_boundary": "STOP after A3-10A. No model training, new scoring, downloads, installs, backbone extraction, sealed access, historical modification, ICME or Paper B.",
    }
    json.dump(proto, open(PROTO, "w"), indent=2, sort_keys=True)
    proto_sha = sha_file(PROTO)
    status = "A3_10A_PROTOCOL_FROZEN_VERIFIED" if all(checks.values()) else "A3_10A_PREFLIGHT_FAILED"
    freeze = {
        "schema_version": "paper_a_a3_10a_freeze_receipt_v1", "status": status,
        "date": "2026-12-28", "starting_head": STARTING_HEAD,
        "protocol_sha256": proto_sha, "pins": {"comm_official": PIN_COMM, "synib": PIN_SYNIB},
        "seeds": SEEDS, "directions": DIRECTIONS, "assignments": ASSIGNMENTS,
        "ks": KS, "alphas": ALPHAS, "targets": TARGETS,
        "checks": checks, "preserved_count": len(preserved),
        "preserved_artifacts": preserved,
        "skills_recorded": ["source-driven-development", "verification-before-completion",
                            "systematic-debugging", "execution-efficiency", "karpathy-guidelines"],
    }
    json.dump(freeze, open(RECEIPT, "w"), indent=2, sort_keys=True)
    rep = [
        "# A3-10A Preflight and Frozen Protocol Report\n\n",
        f"**Date:** 2026-12-28  \n**Starting HEAD:** `{STARTING_HEAD}`  \n**Status:** `{status}`  \n**Protocol SHA-256:** `{proto_sha}`  \n**Receipt:** `receipts/A3_10A_FREEZE_RECEIPT.json`\n\n",
        "- Skills recorded: source-driven-development, verification-before-completion, systematic-debugging, execution-efficiency, karpathy-guidelines.\n",
        "- Checks: " + ", ".join(f"`{k}={v}`" for k, v in checks.items()) + ".\n",
        f"- Preserved historical public/private artifact records: `{len(preserved)}`; all historical A3-8G/A3-9D/A3-9E/A3-9F/A3-9F-R files remain untouched.\n",
        "- Frozen scope: CPU-only, outcome-blind construction, CoMM pin `f1fc87f889892ac6d61ee31659e0f1c46c249d58`, seeds `[42,1027,3407,67,666]`, directions up/down, three assignment streams, k=`[1,10,170]`, alpha=`[0.01,0.10]`, targets C/T; no model training, new outcome scoring, downloads, installs, backbone extraction, sealed access, historical modification, ICME or Paper B.\n",
        "- Frozen designs: fixed 1700-block endpoint background stream; complementary k-block distinguishing streams from new outcome-blind nested MILP inventories with exact k10 one-per-shape and k170 17-per-shape plus color/texture marginal balance; 170 deterministic updates of 160 background + 16 distinguishing rows; repeat 170/17/1; stream-local normalization with no cross-stream minibatch weight normalization; loss=(1-alpha)*background_loss+alpha*distinguishing_loss.\n",
        "- **STOP after A3-10A.**\n",
    ]
    open(REPORT, "w").write("".join(rep))
    print(json.dumps({"status": status, "protocol_sha256": proto_sha, "checks": checks,
                      "preserved_count": len(preserved)}, indent=1))
    if status != "A3_10A_PROTOCOL_FROZEN_VERIFIED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
