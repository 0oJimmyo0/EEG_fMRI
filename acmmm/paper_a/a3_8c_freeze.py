"""Freeze A3-8C protocol, quartet manifests, A3-8B checkpoints/temperatures/decisions."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
STAGE8B = os.path.join(DATA, "paper_a-a3_8b")
PROTO_OUT = os.path.join(P, "A3_8C_FROZEN_PROTOCOL.json")
RECEIPT_OUT = os.path.join(R, "A3_8C_FROZEN_PROTOCOL_RECEIPT.json")
ASSETS_OUT = os.path.join(R, "A3_8C_FROZEN_A3_8B_ASSETS_RECEIPT.json")
SEEDS = [42, 1027, 3407, 67, 666]
ARMS = ["ADD2", "ADD7", "ADD7_BIN", "FUSE2", "FUSE7"]
ROLES = ["source_train", "source_select", "source_assess", "development_assess"]
VARIANTS = ["primary", "sentence", "intensity"]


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
    audit = json.load(open(os.path.join(R, "A3_8C_PREFLIGHT_AUDIT_RECEIPT.json")))
    constr = json.load(open(os.path.join(R, "A3_8C_CONSTRUCTION_RECEIPT.json")))
    tr8 = json.load(open(os.path.join(R, "A3_8B_TRAINING_RECEIPT.json")))
    an8 = json.load(open(os.path.join(R, "A3_8B_ANALYSIS_RECEIPT.json")))
    ver8 = json.load(open(os.path.join(R, "A3_8B_GATE4_VERIFY_RECEIPT.json")))
    assert audit["status"] == "A3_8C_PREFLIGHT_AUDIT_VERIFIED"
    assert constr["status"] == "A3_8C_CONSTRUCTION_VERIFIED"
    assert tr8["status"] == "A3_8B_TRAINING_VERIFIED" and an8["status"] == "A3_8B_ANALYSIS_VERIFIED"
    assert head == remote
    # frozen A3-8B checkpoint/temperature manifest
    entries = {}
    for seed in SEEDS:
        for arm in ARMS:
            m = json.load(open(os.path.join(STAGE8B, "selected", f"seed{seed}_{arm}.json")))
            model_file = os.path.join(STAGE8B, "models", f"seed{seed}_{arm}.pt")
            msha = sha(model_file)
            assert msha == m["model_sha256"] == tr8["selected"][f"seed{seed}_{arm}"]["model_sha256"]
            e = {
                "arm": arm, "seed": int(seed),
                "checkpoint_relative": f"paper_a-a3_8b/models/seed{seed}_{arm}.pt",
                "checkpoint_sha256": msha,
                "selected_lr": m["selected_lr"], "selected_epoch": m["selected_epoch"],
                "selected_val_nll": m["selected_val_nll"],
                "temperature_T": float(m["temperature"]),
                "temperature_T_lin": (float(m["linear_temperature_fit"]["T"]) if m.get("linear_temperature_fit") else None),
                "selected_npz_relative": f"paper_a-a3_8b/selected/seed{seed}_{arm}.npz",
                "selected_npz_sha256": m["selected_npz_sha256"],
                "init_encoder_hash": m["init_encoder_hash"],
            }
            entries[f"seed{seed}_{arm}"] = e
    assets_core = {
        "schema_version": "paper_a_a3_8c_frozen_a3_8b_assets_v1",
        "status": "A3_8C_A3_8B_ASSETS_FROZEN",
        "date": "2026-12-27",
        "seeds": SEEDS, "arms": ARMS,
        "entries": entries,
        "frozen_a3_8b_decisions": {
            "primary_contrasts": {k: {"mean": v["mean"], "decision": v["decision"],
                                      "calibrated_mean": v["calibrated_contrast"]["mean"],
                                      "calibrated_decision": v["calibrated_contrast"]["decision"]}
                                  for k, v in an8["primary_contrasts"].items()},
            "separate_verdicts": ver8["separate_verdicts"],
            "frozen_a3_8b_decisions_sha256": hashlib.sha256(json.dumps(
                {"p": an8["primary_contrasts"], "v": ver8["separate_verdicts"]}, sort_keys=True, default=str).encode()).hexdigest(),
        },
        "source_artifact_hashes": {
            "A3_8B_FROZEN_PROTOCOL.json": sha(os.path.join(P, "A3_8B_FROZEN_PROTOCOL.json")),
            "A3_8B_TRAINING_RECEIPT.json": sha(os.path.join(R, "A3_8B_TRAINING_RECEIPT.json")),
            "A3_8B_ANALYSIS_RECEIPT.json": sha(os.path.join(R, "A3_8B_ANALYSIS_RECEIPT.json")),
            "A3_8B_GATE4_VERIFY_RECEIPT.json": sha(os.path.join(R, "A3_8B_GATE4_VERIFY_RECEIPT.json")),
        },
        "note": "All 25 checkpoints and frozen temperatures/decisions fixed before A3-8C quartet scoring; no retraining or retuning.",
    }
    json.dump(assets_core, open(ASSETS_OUT, "w"), indent=2, sort_keys=True)
    assets_sha = sha(ASSETS_OUT)

    manifests = {k: {"sha256": v["sha256"], "n_quartets": v["n_quartets"], "n_rows": v["n_rows"]}
                 for k, v in constr["manifest_files"].items()}
    # protocol
    protocol = {
        "schema_version": "paper_a_a3_8c_frozen_protocol_v1",
        "status": "FROZEN_BEFORE_A3_8C_QUARTET_OUTCOMES",
        "date": "2026-12-27",
        "branch": "codex/acmmm-audit",
        "starting_head": head,
        "seeds": SEEDS,
        "arms": ARMS,
        "label": "A3-8C shortcut audit and matched same-speaker 2x2 quartets; existing A3-8B checkpoints only; CPU-only <=12 core-h, <=2 GiB, 0 GPU; no training, new datasets, installs, sealed access; <=30 MiB literature.",
        "preflight_status": {"audit": audit["status"], "audit_receipt_sha256": sha(os.path.join(R, "A3_8C_PREFLIGHT_AUDIT_RECEIPT.json")),
                             "construction": constr["status"], "construction_receipt_sha256": sha(os.path.join(R, "A3_8C_CONSTRUCTION_RECEIPT.json"))},
        "novelty_audit_conclusion": {
            "status": "BOUNDED_AUDIT_AND_CONSTRUCTION_NOVELTY",
            "established_components": ["counterfactual paired audio-visual benchmarks (C3PO, OmniHalluc-L, AVHBench, CVPR2024 dubbed counterfactual audio pairs)",
                                       "audio-visual shortcut/control audits (When Vision Speaks for Sound, CIViC)",
                                       "XOR/synergy benchmarks and additive diagnostics (SynIB synthetic XOR and CREMA-D-Irony, MSCR, PID, EMAP, unified information survey)"],
            "bounded_contribution": "Official SynIB Appendix H/clone reconciliation with quantified metadata shortcuts; same-speaker distinct-recording 2x2 quartets preserving official contradiction pairs with exact unimodal/additive/NLL/7-class/nonlinear-collapse certificates; frozen-checkpoint distribution-shift evaluation. No new general theorem, no claim of first counterfactual matched-negative construction.",
        },
        "construction": {
            "roles": ROLES,
            "variants": VARIANTS,
            "common_clip_pool": "role-local intersection of cached video_clip_id set and audio_source_clip_id set; all four clips in a quartet are distinct recordings from this intersection",
            "official_contradiction_map": {"HAP": ["SAD", "FEA", "DIS", "ANG"], "SAD": ["HAP"], "FEA": ["HAP"], "DIS": ["HAP"], "ANG": ["HAP"], "NEU": []},
            "official_pairs_preserved": "Original protocol-R manifests and official contradiction pairs are not modified; quartets are additive evaluation artifacts within the same speaker-disjoint role pools.",
            "quartet_definition": "same speaker; V1/A1 one congruent emotion, V2/A2 opposite emotion; four distinct clip IDs; four Cartesian rows (V1,A1)=congruent label HAP/emotion, (V1,A2)=irony label6, (V2,A1)=irony label6, (V2,A2)=congruent label NEG; primary uses HAP vs {SAD,FEA,DIS,ANG}; NEU excluded per official map.",
            "deterministic_pairing": "Within each group sort clips by (sentence,intensity,clip_id); pair left half cs[:m] with right half cs[len-m:] (m=floor(n/2)); variant groups are speaker (primary), speaker+sentence (sentence), speaker+intensity-token (intensity).",
            "deterministic_global_assignment": "Per role, for each speaker/group form HAP pairs and negative-emotion pairs; q=min(hap_pairs, sum negative_pairs); assign HAP pairs round-robin over eligible negative-emotion pairs choosing minimum global negative-emotion use with tie-break (e + round + global_index) mod 4; orientation alternating by (local_index + global_index) mod 2; no adaptive relaxation.",
            "weights": {
                "primary_row_weight": "weight_speaker_equal = 1/(4*n_speakers_role*n_quartets_of_speaker); total per speaker=1/n_speakers; each quartet weight equal within speaker; each quartet has 2 congruent/2 ironic rows.",
                "secondary_weight_sensitivity": "weight_neg_equal = 1/(4*n_present_neg_emotions*n_quartets_of_neg_emotion), then renormalized within speaker to sum to 1/n_speakers for sensitivity.",
            },
            "manifest_hashes": manifests,
            "stronger_variants": {
                "sentence": "all four clips share the same sentence token; outcome-blind; see construction receipt for counts/coverage; limited sentence diversity reported without relaxation.",
                "intensity": "all four clips share the same intensity token; outcome-blind; retained cache yields XX only; non-XX same-intensity all-four quartets are zero-feasible and no relaxation is allowed.",
            },
        },
        "certified_properties": {
            "unimodal_exact_chance": "Each selected clip occurs in exactly two rows with opposite binary labels and equal weights/identical modality feature; any unimodal predictor has AUROC 0.5, Bayes accuracy/balanced accuracy 0.5, minimum NLL ln2.",
            "binary_additive_accuracy": "For s(V,A)=f(V)+g(A), quartet cross inequality s11+s22=s12+s21 forbids all four strict signs; maximum accuracy <=75%.",
            "binary_additive_min_nll": "Per clip-disjoint quartet additive BCE is convex; all-zero logits has zero gradient and loss ln2, hence global minimum NLL=ln2.",
            "additive_mixed_logit_contrast_zero": "For additive class logits z_k(V,A)=u_k(V)+w_k(A), C_k(q)=z_k(V1,A2)+z_k(V2,A1)-z_k(V1,A1)-z_k(V2,A2)=0 identically for every k; binary additive s=z1-z0 also has C_bin=0.",
            "seven_class_feasibility": "Explicit additive witness: each clip contributes a=6 to its emotion class and b=(6+ln3)/2 to class6; exact 7-class argmax matches congruent labels and class6 for all off-diagonal pairs with strict margin >= ln3 off-diagonal.",
            "nonlinear_collapse": "softmax(z)_6 == sigmoid(z6-logsumexp(z0:5)); on witness probability-sum p6 separates ironic (>=0.5) from congruent (<0.5), hard argmax exact; linear collapse z6-mean(z0:5) is constant across witness congruent/ironic rows (chance).",
        },
        "scoring": {
            "role_evaluated": "development_assess only for frozen checkpoints; metadata controls also reported across all roles from audit receipt",
            "features": "cached 512-D raw video/audio features; source_train-only standardization per modality mean/std (ddof=0, floor 1e-6), identical to A3-8B; manifest supplies exact feature row indices; no feature recomputation or training.",
            "frozen_assets": {"assets_receipt_sha256": assets_sha, "manifest_relative": "receipts/A3_8C_FROZEN_A3_8B_ASSETS_RECEIPT.json",
                              "checkpoint_count": 25, "temperatures": "frozen scalar binary T per arm/seed; T_lin frozen where available; no refit"},
            "binary_logit": "ADD2/FUSE2: z1-z0; ADD7/ADD7_BIN/FUSE7: z6-logsumexp(z0:5); p_raw=sigmoid(s); p_cal=sigmoid(s/T); NLL clipped to [1e-12,1-1e-12].",
            "collapse_operators": "Primary p6 from probability-sum/logsumexp collapse for all seven-logit arms; hard argmax decision metrics (accuracy/balanced accuracy/quartet accuracy/exact4) only—no hard-argmax NLL/AUROC; linear collapse s_lin=z6-mean(z0:5) raw/calibrated secondary (calibrated only where T_lin frozen).",
            "metrics": ["raw NLL", "calibrated NLL", "accuracy", "balanced accuracy", "AUROC", "quartet accuracy (mean within-quartet binary pair accuracy; equals row accuracy under equal row weights)", "quartet exact4 accuracy (fraction of quartets with all 4 pair decisions correct; secondary)", "signed binary mixed-logit contrast"],
            "per_seed_per_speaker": "For each arm and seed compute speaker-equal weighted metrics and per-quartet mixed contrast using manifest weights within each speaker; average metrics over 5 seeds per speaker; arm estimate = mean over 14 speakers; CI = two-sided paired t df=13 across speakers.",
            "primary_families": {
                "performance": "5 arms x 4 metrics {raw NLL, AUROC, balanced accuracy, quartet accuracy}; two-sided one-sample t vs chance {ln2, .5, .5, .5}; Bonferroni m=20; decision DIFFERS_FROM_CHANCE if p_bonf<.05 else NO_STATISTICAL_EVIDENCE_DIFFERENT_FROM_CHANCE (not equivalence).",
                "mixed_logit_contrast": "5 arms x C_bin mean vs 0; two-sided one-sample t df=13, Bonferroni m=5; decision NONZERO_MIXED_CONTRAST if p_bonf<.05 else NOT_DETECTED.",
            },
            "signed_mixed_logit_contrast": "C_bin(q)=s(V1,A2)+s(V2,A1)-s(V1,A1)-s(V2,A2) per binary score s; >0 means ironic pairs score higher than congruent. C_k(q) class-wise same formula on seven class logits; additive class arms verified zero within 1e-5; FUSE2/FUSE7 reported secondary.",
            "matched_variant_sensitivity": "primary inference only Q_PRIMARY; Q_SENT and Q_INT evaluated with same metrics/controls/mixed contrasts descriptively (speaker-aware CIs, no additional thresholded claims); report counts/speaker coverage/sentence-intensity imbalance limitations.",
            "weight_sensitivity": "recompute Q_PRIMARY primary metrics with speaker-renormalized negative-emotion-equal weights; descriptive.",
            "controls": {
                "chance": "constant p=0.5 gives NLL ln2, AUROC .5, balanced accuracy .5, quartet accuracy .5; independent random exact4 reference 1/16=.0625 (descriptive).",
                "unimodal_theoretical": "exact chance by construction (each clip appears in one congruent and one ironic row equal weight/identical feature).",
                "unimodal_empirical_ablation": "existing checkpoints with one standardized modality set to zeros (training mean): audio-zero = video-only, video-zero = audio-only; report raw/cal NLL, AUROC, balanced accuracy, quartet accuracy, mixed contrast descriptively; no retraining.",
                "metadata": "source_train Laplace(+1) cue lookup probabilities frozen in A3-8C audit receipt for same_speaker, same_recording, same_sentence, same_intensity, donor_reused; evaluate each and equal-weight average on primary quartets and variants; target-leakage emotion-token rule flagged separately and not treated as a legitimate control.",
            },
            "distribution_shift_sensitivity": "Same frozen models on original development_assess rows vs Q_PRIMARY, both speaker-equal and seed-paired; report quartet-minus-original descriptive speaker-t CI (df=13); explicitly not causal proof of shortcut exploitation.",
        },
        "original_to_quartet_and_decisions": {
            "a3_8b_assets_receipt_sha256": assets_sha,
            "frozen_a3_8b_decisions_sha256": assets_core["frozen_a3_8b_decisions"]["frozen_a3_8b_decisions_sha256"],
            "rule": "A3-8B original decisions remain frozen and are not re-selected/re-tuned; A3-8C results are new distribution-shift sensitivity on frozen checkpoints.",
        },
        "outputs": ["A3_8C_FROZEN_PROTOCOL.json", "A3_8C_NOVELTY_AND_SHORTCUT_AUDIT.md", "A3_8C_CONSTRUCTION_CERTIFICATION.md",
                    "A3_8C_SCIENTIFIC_REPORT.md", "A3_8C_RESULTS_TABLE.md", "A3_8D_PROPOSED_DESIGN.md",
                    "a3_8c_audit.py", "a3_8c_construct.py", "a3_8c_freeze.py", "a3_8c_eval.py", "a3_8c_verify.py",
                    "receipts/A3_8C_*.json"],
        "resources": {"cpu_core_hours_cap": 12.0, "storage_gib_cap": 2.0, "gpu_hours": 0.0,
                      "seeds": SEEDS, "no_training": True, "no_new_datasets": True,
                      "downloads_mib_literature_cap": 30.0, "installs": 0, "sealed_access": False},
    }
    json.dump(protocol, open(PROTO_OUT, "w"), indent=2, sort_keys=True)
    protocol_sha = sha(PROTO_OUT)
    freeze_receipt = {
        "schema_version": "paper_a_a3_8c_freeze_receipt_v1",
        "status": "A3_8C_PROTOCOL_FROZEN_BEFORE_QUARTET_OUTCOMES",
        "date": "2026-12-27",
        "starting_head": head,
        "protocol_sha256": protocol_sha,
        "audit_receipt_sha256": sha(os.path.join(R, "A3_8C_PREFLIGHT_AUDIT_RECEIPT.json")),
        "construction_receipt_sha256": sha(os.path.join(R, "A3_8C_CONSTRUCTION_RECEIPT.json")),
        "assets_receipt_sha256": assets_sha,
        "a3_8c_quartet_outcomes_seen": False,
        "manifest_hashes": manifests,
        "elapsed_s": time.time() - t0,
    }
    json.dump(freeze_receipt, open(RECEIPT_OUT, "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": freeze_receipt["status"], "protocol_sha256": protocol_sha,
                      "assets_sha256": assets_sha, "manifests": {k: v["n_quartets"] for k, v in manifests.items() if k.startswith("development_assess")}}, indent=2))


if __name__ == "__main__":
    main()
