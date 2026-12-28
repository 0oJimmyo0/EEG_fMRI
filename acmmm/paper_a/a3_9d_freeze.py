"""A3-9D protocol freeze: CREMA-D posterior compatibility + CoMM q-support construction (no scoring yet)."""
from __future__ import annotations

import hashlib
import json
import os

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
STARTING_HEAD = "6f6f129eb81627dc86513cf97e649ba3a3bdd1f8"
PROTO = os.path.join(P, "A3_9D_FROZEN_PROTOCOL.json")
RECEIPT = os.path.join(R, "A3_9D_FREEZE_RECEIPT.json")
REPORT = os.path.join(P, "A3_9D_FREEZE_REPORT.md")
SEEDS = [42, 1027, 3407, 67, 666]
Q_GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
CO_MM_PIN = "f1fc87f889892ac6d61ee31659e0f1c46c249d58"
SYNIB_PIN = "3f3d3b86b7487a51175fe362e3b911ddd4c06e16"


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rec_hash(path, label):
    return {"label": label, "bytes": os.path.getsize(path), "sha256": sha_file(path)}


def main():
    public_files = [
        "acmmm/paper_a/A3_9C_D_FROZEN_PROTOCOL.json",
        "acmmm/paper_a/A3_9C_D_PREFLIGHT_REPORT.md",
        "acmmm/paper_a/A3_9C_D_IMPLEMENTATION_AND_ACCESSIBILITY_REPORT.md",
        "acmmm/paper_a/receipts/A3_9C_D_PREFLIGHT_RECEIPT.json",
        "acmmm/paper_a/receipts/A3_9C_D_RESULTS_RECEIPT.json",
        "acmmm/paper_a/receipts/A3_9C_D_VERIFY_RECEIPT.json",
        "acmmm/paper_a/A3_8G_FROZEN_PROTOCOL.json",
        "acmmm/paper_a/A3_8G_FEASIBILITY_REPORT.md",
        "acmmm/paper_a/receipts/A3_8G_FEASIBILITY_RECEIPT.json",
        "acmmm/paper_a/receipts/A3_8G_TRAINING_RECEIPT.json",
    ]
    private_files = [
        ("private:paper_a-a3_9c_d/diagnostic_metadata_private_v1.json", os.path.join(DATA, "paper_a-a3_9c_d", "diagnostic_metadata_private_v1.json")),
        ("private:paper_a-a3_9c_d/probes_private_v1.npz", os.path.join(DATA, "paper_a-a3_9c_d", "probes_private_v1.npz")),
        ("private:paper_a-a3_8g/blocks/fit_blocks.json", os.path.join(DATA, "paper_a-a3_8g", "blocks", "fit_blocks.json")),
        ("private:paper_a-a3_8g/blocks/selection_blocks.json", os.path.join(DATA, "paper_a-a3_8g", "blocks", "selection_blocks.json")),
        ("private:paper_a-a3_8g/blocks/calibration_blocks.json", os.path.join(DATA, "paper_a-a3_8g", "blocks", "calibration_blocks.json")),
        ("private:paper_a-a3_8g/blocks/evaluation_blocks.json", os.path.join(DATA, "paper_a-a3_8g", "blocks", "evaluation_blocks.json")),
        ("private:paper_a-a3_8g/roles_private_v1.json", os.path.join(DATA, "paper_a-a3_8g", "roles_private_v1.json")),
        ("private:paper_a-a3_8f/coMM_content_unique_features_private_v1.npz", os.path.join(DATA, "paper_a-a3_8f", "coMM_content_unique_features_private_v1.npz")),
    ]
    for seed in SEEDS:
        private_files.append((f"private:paper_a-a3_9c_d/familiar_s/seed{seed}/logits.npz", os.path.join(DATA, "paper_a-a3_9c_d", "familiar_s", f"seed{seed}", "logits.npz")))
        private_files.append((f"private:paper_a-a3_9c_d/familiar_s/seed{seed}/state_epoch20.pt", os.path.join(DATA, "paper_a-a3_9c_d", "familiar_s", f"seed{seed}", "state_epoch20.pt")))
    preserved = {
        "public": [rec_hash(os.path.join(WORKTREE, rel), rel) for rel in public_files],
        "private": [rec_hash(path, label) for label, path in private_files],
    }
    # A3-9C saved run metadata hash summary for erratum verification
    meta_files = []
    run_root = os.path.join(DATA, "paper_a-a3_9c", "runs")
    for design in ["unrestricted_intensity_slot_sentence", "xx_slot_sentence"]:
        for arm in ["ADD2", "FUSE2"]:
            for target in ["E", "S"]:
                for q in Q_GRID:
                    for seed in SEEDS:
                        fp = os.path.join(run_root, design, arm, target, f"q{q:g}", f"seed{seed}", "meta.json")
                        if os.path.exists(fp):
                            meta_files.append((design, arm, target, q, seed, sha_file(fp)))
    preserved["a3_9c_run_meta_count"] = len(meta_files)
    preserved["a3_9c_run_meta_combined_sha256"] = hashlib.sha256(
        json.dumps(meta_files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    protocol = {
        "schema_version": "paper_a_a3_9d_frozen_protocol_v1",
        "status": "FROZEN_BEFORE_A3_9D_SCORING_OR_CONSTRUCTION_OUTCOMES",
        "date": "2026-12-28",
        "branch": "codex/acmmm-audit",
        "starting_head": STARTING_HEAD,
        "seeds": SEEDS,
        "pins": {"synib": SYNIB_PIN, "comm_official": CO_MM_PIN},
        "preserved_artifacts": preserved,
        "scope": {
            "cpu_only": True, "cpu_core_hours_cap": 12.0, "gpu_hours": 0.0, "storage_gib_cap": 2.0,
            "downloads": 0, "installs": 0, "sealed_access": False, "new_training": False,
            "backbone_training": False, "backbone_extraction": False,
            "no_publication_verdict_literature_review_experimental_redesign_icme_paper_b": True,
        },
        "part1_crema_posterior_compatibility": {
            "frozen_before_scoring": True,
            "saved_probe_probabilities": "reuse private:paper_a-a3_9c_d/probes_private_v1.npz audio_test_proba/video_test_proba [941,43], classes arrays, test_speaker arrays; clip row order is metadata split probe_test sorted clip IDs.",
            "artifact_checks": {
                "class_id_alignment": "audio/video classes arrays must be identical sorted speaker IDs and match parse(speaker) of probe_test clip order; probability columns correspond to classes.",
                "clip_mapping": "recompute audio/video probabilities from saved coef/intercept/mean/scale and source_train cached features for probe_test clips in saved order; max abs difference <=1e-5; verify test_speaker equals parsed clip speakers; verify metadata probe_test clips length 941 and split clips disjoint from head_fit.",
                "split_isolation": "probe_test clips and familiar probe_test block clips must be disjoint from head_fit and familiar head_fit blocks; saved familiar S normalization fit_clip count 1232 and fit blocks154; probe_test blocks98.",
                "probability_normalization": "saved probe probabilities must be finite, nonnegative, rows sum to 1 within 1e-5 for both modalities.",
                "fuse2_s_saved_predictions": "load familiar_s/seed{seed}/logits.npz probe_test_epoch20 [1568,2] (5 seeds), finite; target S score = logit[:,1]-logit[:,0]; verify meta n_probe_test_blocks=98; rows reconstructed in frozen order match 98 blocks x 16 rows.",
            },
            "pair_dataset": {
                "blocks": "98 existing familiar probe_test fully crossed blocks from private:paper_a-a3_9c_d/diagnostic_metadata_private_v1.json familiar_blocks.probe_test, sorted by block_id.",
                "row_order": "for each sorted block: for (E,S) in [(0,0),(0,1),(1,0),(1,1)]: for sv in speaker_pair: for ev in emotion_pair: video_clip_id=cell[sv|ev].video_clip_id, audio_clip_id=cell[sa|ea].audio_clip_id where sa=sv if S=0 else other speaker, ea=ev if E=0 else other emotion; 16 rows/block, total 1568.",
                "truth": "S=1[speaker(video_clip_id)!=speaker(audio_clip_id)] from clip filename metadata; E=1[emotion(video_clip_id)!=emotion(audio_clip_id)]; each block has 8 S=1/8 S=0 rows and 4 rows per (E,S) state.",
                "score": "speaker mismatch score = 1 - dot(p_audio[audio_idx], p_video[video_idx]) over aligned 43-class probability vectors; this is a descriptive similarity mismatch, not a calibrated probability and not evidence of unseen-speaker transfer.",
            },
            "metrics": {
                "block_equal_auroc": "mean over 98 blocks of within-block rank-based AUROC of score vs truth S (ties average); global row-pooled AUROC also reported separately.",
                "e_stratified_auroc": "mean over 98 blocks of within-block AUROC computed separately in E=0 rows (8 rows, 4 pos/4 neg) and E=1 rows; report both strata.",
                "state_means": "mean/std/median score for each (E,S) state over 1568 rows (4 rows per state per block; uniform state counts).",
                "ranking": "global Spearman rho and Kendall tau-b between posterior mismatch score and each seed's saved FUSE2-S score, plus block-equal mean Spearman across blocks; report per-seed and 5-seed mean.",
                "fuse2_s_comparison": "same block-equal AUROC, global AUROC, E-stratified AUROC, state means for each FUSE2-S seed score; report difference posterior minus mean FUSE2-S and per-seed.",
                "speaker_deletion_sensitivity": {
                    "posterior_class_deletion": "for each of 43 speaker classes k, zero both posterior matrices' column k and renormalize rows by 1/(1-p[:,k]); recompute mismatch score block-equal AUROC and state means; report min/max/mean/std over k and max abs delta from baseline, identifying min/max speakers.",
                    "block_speaker_deletion": "for each speaker k, retain only blocks whose speaker_pair excludes k; recompute block-equal AUROC over retained blocks; report min/max/mean/std across k and retained block count range.",
                },
                "class_permutation_negative_controls": {
                    "random_global_permutations": "K=200 permutations of 43 class columns generated by numpy.random.default_rng(20261228).permutation(43) sequentially; apply each permutation globally to video_test_proba columns only (audio fixed); compute mismatch score and block-equal AUROC; report mean/std/min/max/quantiles and empirical p=(1+#perm>=baseline)/(K+1).",
                    "cyclic_shifts": "42 nontrivial cyclic shifts of video probability columns (shift k=1..42); same block-equal AUROC summary.",
                },
            },
            "supervision_training_differences": "Audio/video speaker-ID probes: multinomial L2 logistic regression fit on 1,416 head_fit recordings with head_fit-only standardization using raw source_train cached 512-D features; familiar FUSE2-S: five seeds trained on 154 head_fit blocks (1,232 recordings) with head_fit-only normalization and fused two-slot pair target S; probe posteriors are softmax ID outputs, FUSE2-S outputs binary mismatch logits; both use familiar source_train speakers, disjoint probe_test recordings, upstream A1-E1A backbone source_train label/source_select exposure; no unseen-speaker transfer claim.",
            "historical_erratum": "Versioned erratum corrects A3-9C/A3-9C-D historical wording that FUSE2 secondary selection chose epoch 2 for all runs: actual 59/70 FUSE2 E runs with secondary selection chose epoch 2 (primary design 35/35; sensitivity 24/35; sensitivity seed42 chose epoch1 in 6 q cells and seed3407 chose epoch3 in 5 q cells); historical files preserved unchanged.",
        },
        "part2_comm_competing_interaction_construction": {
            "source": "reuse certified A3-8G content-disjoint CoMM blocks and cached features; official CoMM pin f1fc87f889892ac6d61ee31659e0f1c46c249d58; C=color_diff, T=texture_diff, q=P(C!=T), Q_GRID; identical row rows/features/weights used for predicting C or T.",
            "training_inventory": {
                "pool_fit_blocks": 1715,
                "B_train": 1700,
                "N_train_rows": 27200,
                "multiplier": "B_train=20*floor(1715/20)=1700; 15 excluded blocks recorded.",
                "selection_algorithm": "deterministic iterative greedy removal of 15 fit blocks; at each step remove block minimizing harm=sum over its shape,color1,color2,texture1,texture2 categories of (1000000 if category block-count<=1 else 1/count); tie-break lexicographic (block_index,block_instance); remaining blocks sorted by block_id='.<block_index>:<block_instance>'. This preserves shape/color/texture category coverage.",
                "fixed_across": "same 1700 blocks, row identities, weights, and row counts across q grid, all five seeds, and both targets C/T; 16 rows/block (two selected states x 8 rows each), retaining all 4 cross-render pairs per selected state and both slot orientations.",
            },
            "state_selection": {
                "agreement_block": "select original A3-8G rows with state in {'00','11'} (C=T; 8 rows/state, 4 orientation0 +4 orientation1 per state).",
                "conflict_block": "select original rows with state in {'01','10'} (C!=T).",
                "block_type_assignment": "seed-specific nested conflict block sets D(q) of exact size q*1700 (integer for all q grid because 1700=20*85); q=0 empty, q=1 all; D(q1) subset D(q2) for q1<q2; same conflict set used for C and T targets.",
            },
            "weights": "preserve A3-8G shape-equal weighting semantics after restriction/subsampling: each selected row in shape s receives weight 1/(10*n_selected_blocks_shape[s]*16) = 1/(160*n_selected_blocks_shape[s]), so each of 10 shapes has total weight 0.1 and total support weight 1.0, with equal weight per selected block/row within shape; this is original shape-equal semantics (scale adjusted for 16 instead of 32 rows/block and selected inventory). Fixed roles retain original A3-8G weight_shape_equal per row (each shape total 0.1, sum1).",
            "weighted_unweighted_q": "compute achieved unweighted q=rows(C!=T)/N and weighted q=sum(weight*1[C!=T])/sum(weight) separately for every seed/q/target; record target q, both achieved values, absolute gap, and explicit conflict flag when |weighted_q-target_q|>1e-12. Unweighted q is exact by block-count construction; weighted q conflict is reported explicitly, never hidden or silently relabeled.",
            "nested_assignment_algorithm": "for each seed independently: layer sizes from prefix conflict counts q_m=[0,170,425,850,1275,1530,1700] -> six layers [170,255,425,425,255,170]; initial permutation by numpy.random.default_rng(seed); 40000 simulated-annealing random swaps between two distinct nonempty layers; objective sum over interior q [.1,.25,.5,.75,.9] of (TV_shape+TV_color+TV_texture) between conflict and agreement block incidence distributions (shape incidence total1/block, each color1&2 incidence total2/block, each texture1&2 incidence total2/block); TV=0.5*sum|p_conflict-p_agreement|; temperature geometric .05->.001; acceptance delta<-1e-12 or tie random<0.5 or random<exp(-delta/T); track best objective and assignment; deterministic assignment hash sha256 of canonical {seed,q_grid,q_m,layers_sorted,conflict_block_ids_by_q}; verify nested sets and unique hashes.",
            "fixed_roles": "selection/calibration/evaluation reuse all certified A3-8G fully crossed blocks (520/525/171 blocks; 32 rows/block; states 00/01/10/11 each8 rows; both orientations; original A3-8G weights) unchanged; no q subsampling; role-local content-disjoint blocks/features; verification reconstructs from original A3-8G manifests.",
            "certificates": {
                "additive_nll_ln2": "for additive binary score f(slot1_image)+g(slot2_image), convexity + exact zero gradient at f=g=0 (each image appears equally with label0/1 in each slot) gives minimum mean NLL ln2 for C and T per selected block and globally for every support; full crossed fixed blocks similarly. Numeric BFGS representative check tolerance1e-8 recorded; graph K2,2 XOR component decomposition certified per selected block (two components on 8 image nodes, 4 rows per component per orientation structure).",
                "unimodal_chance": "each slot image has balanced target labels within each block/global (label counts equal), so any function of one slot only has NLL>=ln2, balanced accuracy/accuracy=0.5, AUROC=0.5; certify exact label balance per slot image per block and support.",
                "alternative_rule": "using the other target label T as predictor of C (and vice versa): unweighted rule accuracy=1-q, optimal calibrated alternative-only NLL=H_b(q)=-q log q-(1-q)log(1-q), optimal accuracy=max(q,1-q); weighted analog reported with achieved weighted q: rule accuracy=1-weighted_q, optimal NLL=H_b(weighted_q), optimal accuracy=max(weighted_q,1-weighted_q); explicit discrepancy = weighted_q-q reported.",
                "target_ambiguity_endpoints": "per block q_block in {0,1}; global q=0 support has C=T on all rows (equality rate1), q=1 has C!=T on all rows (complement rate1); joint state counts exact; target marginals C/T symmetric; mutual information I(C;T)=1 at endpoints and 1-H_b(q) interior (weighted analog with q_w); endpoint target identity ambiguity explicitly reported (identical rows/features/weights for C and T, identical or complementary labels).",
                "block_vs_global": "report all certificates at per-block and global support levels: per-block alternative conditional entropy=0 and block q in{0,1}; global alternative NLL=H_b(q)>0 for interior q; additive/unimodal ln2 both levels; endpoint ambiguity per block exact and global mutual information1.",
                "nuisance_controls": "metadata cues independent of target: shape (exact balanced labels per block -> chance), orientation/slot_render_set (exact balanced -> chance), source_seed_pair and shape+source_seed_pair (in-sample and leave-one-block-out Laplace+0.5 conditional lookup, weighted/unweighted balanced accuracy/NLL vs chance, descriptive material flag if |bal_acc-0.5|>=0.05 or ln2-NLL>=0.02); target-determining slot attribute/file-name oracle excluded as legitimate input attribute not nuisance.",
            },
            "block_level_vs_global_reporting": "report support summary, per-block certificate ranges, global certificate values, q weighted/unweighted conflict table, nuisance cue table, role-isolation/feature-index validation, and fixed-role certificate summary.",
        },
        "artifact_policy": "Public artifacts contain no private absolute paths; private manifests/supports/logs stay under private:paper_a-a3_9d/*; historical artifacts preserved byte-for-byte.",
    }
    json.dump(protocol, open(PROTO, "w"), indent=2, sort_keys=True)
    proto_sha = sha_file(PROTO)
    receipt = {
        "schema_version": "paper_a_a3_9d_freeze_receipt_v1",
        "status": "A3_9D_PROTOCOL_FROZEN_VERIFIED",
        "date": "2026-12-28", "starting_head": STARTING_HEAD,
        "protocol_sha256": proto_sha, "seeds": SEEDS, "pins": {"synib": SYNIB_PIN, "comm_official": CO_MM_PIN},
        "preserved_artifacts": preserved,
        "scope": protocol["scope"],
    }
    json.dump(receipt, open(RECEIPT, "w"), indent=2, sort_keys=True)
    report = []
    report.append("# A3-9D Frozen Protocol Report\n")
    report.append(f"**Date:** 2026-12-28  \n**Starting HEAD:** `{STARTING_HEAD}`  \n**Status:** `A3_9D_PROTOCOL_FROZEN_VERIFIED`  \n**Protocol SHA-256:** `{proto_sha}`  \n**Freeze receipt:** `receipts/A3_9D_FREEZE_RECEIPT.json`\n")
    report.append("- Frozen before any A3-9D posterior scoring or CoMM support construction. Preserved SynIB pin `3f3d3b86...`, CoMM official pin `f1fc87f8...`, seeds `[42,1027,3407,67,666]`, and historical A3-9C-D/A3-8G artifact hashes (public and private) in the freeze receipt.\n")
    report.append("- **Part 1 CREMA-D posterior compatibility:** fixed saved probe probability alignment checks; deterministic 98-block/1568-row fully-crossed probe_test reconstruction; mismatch score `1-dot(p_audio,p_video)`; block-equal AUROC, E-stratified AUROC, state means, ranking correlations, saved FUSE2-S epoch-20 comparison, posterior-class and block-level speaker-deletion sensitivity, 200 deterministic random class permutations plus 42 cyclic shifts; no calibration or unseen-speaker transfer claim; versioned all-epoch-2 erratum.\n")
    report.append("- **Part 2 CoMM q-support construction:** reuse A3-8G content-disjoint fit/selection/calibration/evaluation blocks and official pinned cached features; `C=color_diff`, `T=texture_diff`, q grid `[0,.10,.25,.50,.75,.90,1]`; `B_train=1700` (max multiple-of-20 ≤1715), `N=27,200` rows/support, 15 deterministic excluded blocks, agreement states `00/11` vs conflict states `01/10`, slot reversals retained, shape-equal A3-8G weighting semantics re-normalized over selected rows to sum to1, achieved weighted and unweighted q reported separately with explicit conflict flags, 5 seed-specific nested simulated-annealing assignments balanced across shapes/colors/textures, fixed roles fully crossed; certificates for additive NLL `ln2`, unimodal chance, alternative-rule accuracy `1-q` and optimal NLL `H_b(q)` (weighted analogs), endpoint target ambiguity, and nuisance controls; block-level vs global distinctions reported.\n")
    report.append("- No CoMM training, backbone extraction, downloads, installs, sealed access, literature review, publication verdict, experimental redesign, ICME or Paper B; **STOP after A3-9D.**\n")
    open(REPORT, "w").write("".join(report))
    print(json.dumps({"status": receipt["status"], "protocol_sha256": proto_sha,
                      "public_preserved": len(preserved["public"]), "private_preserved": len(preserved["private"]),
                      "a3_9c_meta_count": preserved["a3_9c_run_meta_count"]}, indent=1))


if __name__ == "__main__":
    main()
