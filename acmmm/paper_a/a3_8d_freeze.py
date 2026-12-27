"""Freeze A3-8D protocol before any training outcome."""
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
PROTO_OUT = os.path.join(P, "A3_8D_FROZEN_PROTOCOL.json")
RECEIPT_OUT = os.path.join(R, "A3_8D_FROZEN_PROTOCOL_RECEIPT.json")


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
    pre = json.load(open(os.path.join(R, "A3_8D_PREFLIGHT_DIAGNOSTICS_RECEIPT.json")))
    proto8c = json.load(open(os.path.join(P, "A3_8C_FROZEN_PROTOCOL.json")))
    assets = json.load(open(os.path.join(R, "A3_8C_FROZEN_A3_8B_ASSETS_RECEIPT.json")))
    assert pre["status"] == "A3_8D_PREFLIGHT_VERIFIED" and head == remote
    manifests = {k: {"sha256": v["sha256"], "n_quartets": v["n_quartets"], "n_rows": v["n_rows"],
                     "private_path": f"paper_a-a3_8c/quartets/{k}.json"}
                 for k, v in proto8c["construction"]["manifest_hashes"].items()}
    protocol = {
        "schema_version": "paper_a_a3_8d_frozen_protocol_v1",
        "status": "FROZEN_BEFORE_A3_8D_TRAINING_OUTCOMES",
        "date": "2026-12-27",
        "branch": "codex/acmmm-audit",
        "starting_head": head,
        "SEEDS": [42, 1027, 3407, 67, 666],
        "ARMS": ["ADD2", "ADD7", "ADD7_BIN", "FUSE2", "FUSE7"],
        "INTERACTION_CAPABLE_ARMS": ["ADD7", "ADD7_BIN", "FUSE2", "FUSE7"],
        "label": "A3-8D matched-quartet training; CPU-only <=12 core-h, <=2 GiB, 0 GPU; exact seeds [42,1027,3407,67,666]; cached CREMA-D only; no downloads/installs/sealed access/expansion/manuscript/ICME/Paper B; preserve A3-8B checkpoints and SynIB pin.",
        "preflight": {"status": pre["status"], "receipt": "receipts/A3_8D_PREFLIGHT_DIAGNOSTICS_RECEIPT.json",
                      "preflight_receipt_sha256": sha(os.path.join(R, "A3_8D_PREFLIGHT_DIAGNOSTICS_RECEIPT.json")),
                      "analytical_diagnostics": pre["details"]["analytical_diagnostics"]},
        "reuse_and_splits": {
            "manifests": manifests,
            "manifest_protocol_sha256": proto8c.get("schema_version", "paper_a_a3_8c_frozen_protocol_v1"),
            "roles": {"source_train": "fit only (1024 primary rows, 256 quartets)",
                      "source_select": "model/checkpoint/lr selection only (224 rows, 56 quartets)",
                      "source_assess": "calibration/adjustment only (236 rows, 59 quartets)",
                      "development_assess": "evaluation only (316 rows, 79 quartets); labels never used for training/selection/calibration"},
            "features":"cached A1E1A raw 512-D audio/video features; source_train-only per-modality standardization mean/std ddof=0 floor 1e-6; feature indices and row order from exact A3-8C manifests; no new feature extraction.",
            "weights":"primary row weight_speaker_equal from manifest: each speaker total 1/n_speakers, each quartet equal within speaker, each quartet four rows equal and label-balanced; secondary weight_neg_equal speaker-renormalized.",
            "previous_development_exposure": pre["details"]["previous_development_exposure"],
            "isolation":"A3-8C preflight verified zero speaker/clip overlap across roles and zero clip reuse within each role; re-verified in A3-8D preflight. A3-8C manifests/weights untouched.",
        },
        "architecture_and_training": {
            "architecture":"exact verified A3-8B `a3_8b_core.ArmModel`: per-modality 512->64->64 GELU/LayerNorm encoders; additive heads ADD2 (K=2), ADD7/ADD7_BIN (K=7), nonlinear concat trunks FUSE2 (K=2), FUSE7 (K=7).",
            "param_counts":{"ADD2":74244,"ADD7":74894,"ADD7_BIN":74894,"FUSE2":82370,"FUSE7":82695},
            "losses":"same A3-8B: ADD2/FUSE2 CE(logits2,y_bin); ADD7/FUSE7 CE(logits7,label7); ADD7_BIN BCEWithLogits(z6-logsumexp(z0:5),y_bin).",
            "loss_weighting":"speaker-equal manifest row weights normalized within each mini-batch to mean 1 before loss reduction; identical across arms/seeds.",
            "optimizer":"AdamW weight_decay=1e-4","lr_grid":[0.001,0.003],"batch_size":256,"max_epochs":100,"patience":20,
            "early_stopping":"after each epoch compute weighted raw binary NLL on source_select using arm binary probability clipped [1e-12,1-1e-12]; save best state when val_nll < best_val - 1e-6; stop after 20 non-improving epochs; same for all arms.",
            "candidate_selection":"train each arm/seed/lr independently; choose lowest best source_select weighted raw binary NLL; ties resolve by lr grid order [1e-3,3e-3] and strict <; 50 candidates, 25 selected.",
            "initialization_and_order":"torch.manual_seed(seed); np.random.seed(seed) reset per candidate; encoders created first identically across arms; batch shuffling torch.Generator().manual_seed(seed+100003); identical rows/order all arms; torch.set_num_threads(4), CPU only.",
            "checkpoint_preservation":"all new artifacts under private stage paper_a-a3_8d; A3-8B checkpoints/meta/receipts read-only and hash-verified.",
        },
        "calibration_new_arms": {
            "role":"source_assess primary quartet rows only; speaker-equal weights; never evaluation labels.",
            "temperature":"minimize weighted clipped binary NLL of sigmoid(s/T) using scipy.optimize.minimize_scalar on logT in [-2,3], xatol=1e-10; p_raw=sigmoid(s), p_cal=sigmoid(s/T).",
            "linear_collapse_temperature":"ADD7 and FUSE7 only: fit T_lin on s_lin=z6-mean(z0:5) on source_assess same weighted objective; ADD7_BIN reports raw linear collapse only.",
        },
        "analytical_diagnostics": {
            "definitions":"quartet row order [s00,s01,s10,s11]=[(V1,A1) congruent y=0,(V1,A2) ironic y=1,(V2,A1) ironic y=1,(V2,A2) congruent y=0]; C=s01+s10-s00-s11.",
            "identities":"NLL=ln2-C/8+mean(logcosh(s/2)); U=ln2-NLL=C/8-mean(logcosh(s/2)); interaction_benefit B=C/8; magnitude_penalty M=mean logcosh(s/2); U=B-M.",
            "additive_bounds":"for additive s_ij=u_i+v_j: C=0, NLL>=ln2, U<=0; strict ranking min(s01,s10)>max(s00,s11) impossible; additive max accuracy 75%.",
            "empirical_checks":"report max identity error, per-quartet additive ADD2 U<=0 check (tolerance 1e-5), C_bin/class contrasts, strict ranking rate, decomposition.",
        },
        "primary_endpoints_and_inference": {
            "role":"development_assess primary quartets (79 quartets/316 rows/14 speakers); speaker-equal manifest weights; per-arm seed-paired over 5 seeds.",
            "primary_endpoint":"raw binary mismatch utility U=ln2-NLL computed from exact identity/logistic loss; primary family four interaction-capable arms ADD7,ADD7_BIN,FUSE2,FUSE7; one-sided paired t over 14 speaker-level seed-averaged U values vs 0 (df=13), Bonferroni m=4; report two-sided 95% CI, one-sided Bonferroni 95% lower bound, point mean.",
            "meaningful_margin":0.01,
            "decision_rules":{
                "SUPPORTED_MEANINGFUL_U":"one-sided p_bonf<0.05 AND mean U>=0.01 (with one-sided Bonferroni lower bound >0)",
                "DETECTED_BELOW_MEANINGFUL_MARGIN":"one-sided p_bonf<0.05 AND 0<mean U<0.01",
                "NOT_SUPPORTED":"otherwise; no equivalence claim from non-significance"},
            "ADD2_baseline":"ADD2 is additive non-interaction control, reported descriptively and must satisfy per-quartet weighted U<=0 within numerical tolerance; not in m=4 primary family.",
            "secondary_families":"calibrated U, arm contrasts (all 10 pairwise raw-U and calibrated-U speaker-paired contrasts, two-sided t, exploratory Bonferroni m=10), metrics, controls, variants; secondary/exploratory unless explicitly labeled.",
        },
        "secondary_endpoints": {
            "metrics":["calibrated U (source_assess temperature)","raw/calibrated NLL","AUROC","balanced accuracy","quartet/row accuracy","Exact4 exact all-four-pair quartet accuracy","strict ranking rate min(s_pos)>max(s_neg)","C_bin","class-wise C_k","interaction-benefit B=C/8 and logit-magnitude penalty M=mean logcosh(s/2)","mean|s|/RMS s"],
            "collapse":"seven-logit arms secondary hard argmax decision metrics and linear collapse raw/calibrated.",
            "variants":"evaluate selected frozen A3-8D checkpoints on development sentence (13 quartets/13 speakers) and intensity (62/14) manifests descriptively with same metrics/decomposition; no retraining/selection; report coverage limitations (sentence IEO only; intensity XX only; non-XX zero-feasible).",
            "weight_sensitivity":"speaker-renormalized negative-emotion-equal weights on primary dev.",
            "controls":{
                "chance":"constant p=0.5: NLL ln2, U=0, AUROC/balanced/quartet accuracy .5, strict ranking rate 0 (additive), Exact4 random independent 1/16." ,
                "unimodal":"exact theoretical chance plus empirical video-only/audio-only zero-modality ablations of each trained checkpoint on primary dev: U,NLL,AUROC,balanced,quartet accuracy,Exact4,strict ranking; descriptives.",
                "metadata":"source_train Laplace(+1) lookup probabilities frozen in A3-8C audit for same_speaker,same_recording,same_sentence,same_intensity,donor_reused and equal-weight combined; reporting primary dev control metrics; target-token leakage flagged/excluded.",
                "orientation_null":"within each development primary quartet, randomly swap positive/negative label orientation (y'=y if flip=0 else 1-y) preserving each clip's one y'=0/y'=1 and all clip marginals; five deterministic masks indexed r in SEEDS with numpy.random.default_rng(r+800000).integers(0,2,size=79); evaluate complete 5 model seeds x 5 orientation draws per arm and average per speaker (25 combos), report U,NLL,AUROC,balanced,quartet accuracy,Exact4,strict ranking,C_bin with speaker CI; distinguishes genuine orientation-aligned interaction from generic magnitude artifacts.",
            },
            "diagnose_optimization":"record selected lr/epoch, candidate histories, train/select/assess/dev U and NLL gap, selected val NLL, failed/nonfinite counts; verify ADD2 empirical U<=0 across roles and check no NaN/inf.",
        },
        "frozen_a3_8b_controls": {
            "assets":"A3-8C frozen A3-8B 25-checkpoint manifest (sha256 recorded); no retraining/modification; forward pass on matched source_assess primary (fit calibration) and development primary (evaluation).",
            "calibration_methods_fit_only_on_source_assess_primary":{
                "original_calibration":"z=s/T_orig using frozen A3-8B scalar T_orig from A3-8B selected meta.",
                "prior_odds_correction":"z=s/T_orig+delta, delta=logit(pi_quartet_assess)-logit(pi_original_assess); pi_quartet_assess=weighted mean y_bin on matched source_assess primary; pi_original_assess=mean y_bin of original A3-8B source_assess manifest; source_assess-only prevalence adjustment, slope fixed.",
                "intercept_only":"z=s/T_orig+b; scalar b minimizes weighted unclipped binary NLL on matched source_assess primary, slope fixed 1/T_orig; minimize_scalar bounded [-50,50], xatol=1e-12.",
                "temperature_plus_intercept":"z=s/T+b; fit logT in [-2,3], b in [-50,50] minimizing weighted unclipped binary NLL on matched source_assess primary; scipy L-BFGS-B init log(T_orig),b=0, ftol1e-15,gtol1e-12,maxiter1000.",
                "raw_uncalibrated_reference":"z=s uncalibrated reference only."
            },
            "evaluation":"development primary matched quartets speaker-equal seed-averaged; report U,NLL,AUROC,balanced,quartet acc,Exact4,strict ranking,C_bin for each method and differences original->prior (prevalence shift), prior->intercept, original->temperature+intercept (full calibration); ranking/AUROC/strict invariant under positive-slope monotone transforms; compare best recalibrated frozen vs new A3-8D trained arms to separate prevalence, ranking and retraining effects. No evaluation labels used.",
        },
        "outputs":["A3_8D_FROZEN_PROTOCOL.json","A3_8D_PREFLIGHT_REPORT.md","A3_8D_SCIENTIFIC_REPORT.md","A3_8D_RESULTS_TABLE.md","A3_8D_ANALYTICAL_DIAGNOSTICS.md","A3_8D_FAILURE_LOG.md","a3_8d_*.py","receipts/A3_8D_*.json"],
        "resources":{"cpu_core_hours_cap":12.0,"storage_gib_cap":2.0,"gpu_hours":0.0,"seeds":[42,1027,3407,67,666],"cached_cremad_only":True,"downloads":0,"installs":0,"sealed_access":False},
    }
    json.dump(protocol, open(PROTO_OUT, "w"), indent=2, sort_keys=True)
    ps = sha(PROTO_OUT)
    receipt = {"schema_version":"paper_a_a3_8d_freeze_receipt_v1","status":"A3_8D_PROTOCOL_FROZEN_BEFORE_TRAINING_OUTCOMES",
               "date":"2026-12-27","starting_head":head,"protocol_sha256":ps,
               "preflight_receipt_sha256":sha(os.path.join(R,"A3_8D_PREFLIGHT_DIAGNOSTICS_RECEIPT.json")),
               "a3_8b_assets_receipt_sha256":sha(os.path.join(R,"A3_8C_FROZEN_A3_8B_ASSETS_RECEIPT.json")),
               "a3_8d_training_outcomes_seen":False,"manifest_hashes":manifests,"elapsed_s":time.time()-t0}
    json.dump(receipt, open(RECEIPT_OUT,"w"), indent=2, sort_keys=True)
    print(json.dumps({"status":receipt["status"],"protocol_sha256":ps,"manifest_count":len(manifests)},indent=2))


if __name__ == "__main__":
    main()
