"""Generate compact public A3-9C-D tables/reports from verified receipts."""
from __future__ import annotations

import csv
import json
import os

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
PRE = json.load(open(os.path.join(R, "A3_9C_D_PREFLIGHT_RECEIPT.json")))
RES = json.load(open(os.path.join(R, "A3_9C_D_RESULTS_RECEIPT.json")))
VER = json.load(open(os.path.join(R, "A3_9C_D_VERIFY_RECEIPT.json")))
PRIMARY = "unrestricted_intensity_slot_sentence"
SENS = "xx_slot_sentence"
DESIGNS = [PRIMARY, SENS]
EPOCHS = ["1", "2", "5", "10", "20"]


def m2(d, t, ep, sup, k):
    return RES["step2_replay_aggregate"][d][t][str(ep)][sup][k]["mean"]


def m3(d, t, ep, sup, k):
    return RES["step3_controls_aggregate"][d][t][str(ep)][sup][k]["mean"]


def mf(ep, sup, k):
    return RES["step4_familiar_fuse2_s"]["aggregate"][str(ep)][sup][k]["mean"]


def f(x, n=4):
    return f"{x:+.{n}f}"


def write_csv():
    path = os.path.join(P, "A3_9C_D_AGGREGATE_TABLES.csv")
    cols = ["section", "design", "target", "epoch", "support", "n_eval", "n_blocks",
            "own_nll", "own_u", "own_auroc", "own_acc", "own_bal_acc", "own_logit_abs",
            "cross_nll", "cross_u", "cross_auroc", "cross_acc", "DE", "DS", "DES",
            "identity_UE_residual", "identity_US_residual"]
    rows = []
    def add(section, d, t, ep, sup, m):
        own = "target_E" if t == "E" else "target_S"
        cross = "target_S" if t == "E" else "target_E"
        rows.append([section, d, t, ep, sup, m["N"]["mean"], m["n_blocks"]["mean"],
                     m[f"{own}_nll"]["mean"], m[f"{own}_u"]["mean"], m[f"{own}_auroc"]["mean"],
                     m[f"{own}_acc"]["mean"], m[f"{own}_bal_acc"]["mean"], m[f"{own}_logit_abs"]["mean"],
                     m[f"{cross}_nll"]["mean"], m[f"{cross}_u"]["mean"], m[f"{cross}_auroc"]["mean"],
                     m[f"{cross}_acc"]["mean"], m["DE"]["mean"], m["DS"]["mean"], m["DES"]["mean"],
                     m["identity_UE_residual"]["mean"], m["identity_US_residual"]["mean"]])
    for d in DESIGNS:
        for t in ["E", "S"]:
            for ep in EPOCHS:
                for sup in ["fitted", "complement", "source_select", "source_assess", "development_assess"]:
                    add("step2_q05_replay", d, t, ep, sup, RES["step2_replay_aggregate"][d][t][ep][sup])
                for sup in ["train_full", "source_select", "source_assess", "development_assess"]:
                    add("step3_fully_crossed", d, t, ep, sup, RES["step3_controls_aggregate"][d][t][ep][sup])
    for ep in EPOCHS:
        for sup in ["head_fit_familiar", "probe_test_familiar", "primary_source_select", "primary_source_assess",
                    "primary_development_assess", "sensitivity_source_select", "sensitivity_source_assess",
                    "sensitivity_development_assess"]:
            add("step4_familiar_S", "source_train_familiar", "S", ep, sup,
                RES["step4_familiar_fuse2_s"]["aggregate"][ep][sup])
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            w.writerow(r)
    return path, len(rows)


def main():
    csv_path, n_rows = write_csv()
    L = []
    L.append("# A3-9C-D Implementation and Accessibility Diagnosis Report\n")
    L.append("**Date:** 2026-12-28  \n**Branch / starting HEAD:** `codex/acmmm-audit` / `76a6c89d62500dfc8044794bea66223ae295b4b0`  \n**Frozen preflight protocol:** `A3_9C_D_FROZEN_PROTOCOL.json` SHA-256 `407a71fb4ee60bd4192ad32e5df06b7f36e2980d886dca4a4e8212d46fb91c87` (freeze commit `7eda15806f75b290edd2c9e1a654d57c72aff53c`, committed/pushed before any diagnostic scoring or new control training)  \n**Status:** preflight `A3_9C_D_PREFLIGHT_VERIFIED`; diagnostics `A3_9C_D_ANALYSIS_VERIFIED`; independent verifier `A3_9C_D_VERIFY_VERIFIED` (15/15 checks)  \n**Scope:** CPU-only implementation/source-to-tensor audit plus frozen diagnostic replays, fully crossed positive controls, and representation-accessibility probes. No backbone training, downloads, installs, sealed access, architecture search, tuning, literature review, publication verdict, or experimental redesign.\n")
    L.append("## 1. Executive summary\n")
    L.append("- **No material implementation defect found.** Independent source-to-tensor reconstruction checked 111,408 training/fixed rows directly from clip filenames and original manifests with 0 pair, 0 label, and 0 q/state errors; metadata oracle 8,048/8,048 exact; synthetic XOR/additive fixture passed; role clip/speaker isolation true; A1-E1A checkpoint/feature provenance and all 8 feature array/row-order hashes verified; 870 saved-checkpoint forward comparisons and all 20 replay parity checks exact (`max_abs_diff=0.0`).\n")
    L.append("- **Implementation/empirical separation.** One pre-freeze implementation bug (pair-greedy recording reuse) and post-freeze diagnostic/verifier code issues (probe class-index mapping, gradient scaling, secondary-epoch parity interpretation, verifier slice/shadowing, optimizer numerical tolerance) were found and corrected before final verification; they are recorded in `A3_9C_D_FAILURE_LOG.md`. The frozen protocol and historical A3-9C artifacts were not modified.\n")
    L.append("- **Step 2 (q=.5 FUSE2 replays):** on seen source_train blocks, FUSE2 E learns the target strongly by epoch 20: primary fitted `U_E=+0.6346`, AUROC `0.9968`, accuracy `0.9818`; complementary untrained pairs within the same blocks `U_E=+0.6003`, AUROC `0.9881`, accuracy `0.9676` (sensitivity `+0.6211/+0.5855`). On unseen speaker-disjoint fixed roles, epoch-20 `U_E` is strongly negative in both designs (primary `source_select/source_assess/development_assess`: `-0.7382/-0.8691/-0.9112`; sensitivity `-0.6736/-0.8427/-0.6369`) with logits inflated (`mean |s|≈4.0–4.7` vs `≈0.3` at epoch 1). FUSE2 S fitted seen `U_S=+0.1620/+0.1748` at epoch 20 but complementary pairs are negative (`-0.2215/-0.2272`) and fixed roles are near/below chance (`U_S=-0.1117/-0.0938/-0.0917` primary; AUROC `0.4849/0.4945/0.5125`).\n")
    L.append("- **Step 3 (fully crossed positive controls):** giving FUSE2 all 16 pairs/block raises fitted epoch-20 E utility slightly (primary `U_E=+0.6590` vs `+0.6346`; sensitivity `+0.6566` vs `+0.6211`, AUROC `0.997/0.998`, accuracy `0.989`) but does **not** rescue held-out transfer: epoch-20 fixed-role primary `U_E=-1.172/-1.346/-1.328` (development `-1.3277`), sensitivity development `-1.0285`; S remains at or below chance on fixed roles. Matched optimizer-update comparisons confirm fitted seen-selection utility is close across designs while held-out transfer is null/negative in both; the failure is not explained away by q=.5 block/state cropping alone.\n")
    L.append("- **Step 4 (accessibility):** source_train-only linear speaker-ID probes on recording-disjoint familiar speakers reach accuracy `0.3475` (audio; balanced `0.3484`, top-5 `0.6716`) and `0.9883` (video; balanced `0.9878`, top-5 `1.0`) vs chance `0.0233/0.1163`. Raw-feature cosine speaker verification is weak for audio (familiar test AUROC `0.5225`, unseen fixed `0.6005`) and modest for video (`0.5847`, `0.7705`), with strong same-emotion similarity confounding. Source_train-only FUSE2 S trained on 154 familiar head_fit blocks fits head_fit (`U_S=+0.1382`, AUROC `0.760`, accuracy `0.700` at epoch 20) but fails recording-disjoint `probe_test` familiar blocks (`U_S=-0.0652`, AUROC `0.547`, accuracy `0.531`) and all unseen fixed roles (`U_S≈-0.10` to `-0.12`, AUROC `0.485–0.510`). Features are extremely low-rank (top-5 PCs ≥91.5% variance in every role/modality; 99% variance needs 15–32 PCs) and source_train features had upstream backbone label exposure.\n")
    L.append("- **Empirical conclusion (bounded to this stage):** the cached feature representation supports seen-block emotion/identity interpolation and very strong video speaker identifiability, but q=.5 FUSE2 target/speaker learning does not transfer to complementary unseen pairs or unseen speakers; full-crossing controls still overfit/overinflate logits out of distribution. This is an accessibility/transfer limitation of the frozen cached-feature diagnostic setting, not evidence of a source-to-tensor mapping defect, and not a publication verdict.\n")

    L.append("## 2. Preflight / source-to-tensor audit\n")
    L.append(f"- All preflight checks true ({len(PRE['checks'])}/{len(PRE['checks'])}): {', '.join(f'`{k}`' for k in PRE['checks'])}.\n")
    L.append("- A1-E1A provenance: source-only 6-class Audio/Video ResNets trained on source_train 2,753 rows and checkpoint-selected on source_select 628 rows; features are 512-D classifier-input `features['combined']`; audio features follow `audio_source_clip_id` (ironic donor swaps) and video features follow `video_clip_id`; feature arrays are indexed by frozen Protocol R role order. Exact hashes, row mappings, checkpoints, and replay receipts verified; repeated donor audio features are bitwise identical. Assessment labels were not used for backbone supervision, but source_train labels and source_select selection exposure remain upstream limitations.\n")
    L.append(f"- Direct filename/manifest reconstruction: **{PRE['details']['source_to_tensor']['rows_checked']:,} rows checked**, pair errors `{PRE['details']['source_to_tensor']['pair_errors']}`, label errors `{PRE['details']['source_to_tensor']['label_errors']}`, state/q errors `{PRE['details']['source_to_tensor']['state_errors']}`; role clip and speaker sets are disjoint across all four roles; source_train-only ddof=0 floor-1e-6 standardization verified.\n")
    L.append(f"- Metadata oracle: {PRE['details']['metadata_oracle']['rows_checked']:,} rows, {PRE['details']['metadata_oracle']['errors']} errors, accuracy `{PRE['details']['metadata_oracle']['accuracy']:.4f}`. Synthetic XOR fixture: exact `U_E={PRE['details']['synthetic_xor_fixture']['xor_exact_U_E']:.4f}`, `DE={PRE['details']['synthetic_xor_fixture']['xor_exact_DE']:.1f}`, `DS=DES=0`, identity residual `{PRE['details']['synthetic_xor_fixture']['xor_identity_residual']:.1e}`; additive fixture `DE=DS=DES≈0`, `U_E={PRE['details']['synthetic_xor_fixture']['additive_U_E']:.4f}≤0`, residual `{PRE['details']['synthetic_xor_fixture']['additive_identity_residual']:.1e}`.\n")
    L.append("- Feature diagnostics: all finite; zero zero-variance dimensions; zero all-zero rows. Audio exact duplicate rows are repeated donor feature reuse (source_train 397; source_select 92; source_assess 99; development 127), while duplicate distinct eligible-clip features are rare (audio 1 source_train/1 development; video 0/1/1/1 across train/select/assess/development). Representation is low-rank: top-5 PCs explain 91.5%–93.7% variance, participation ratio 3.43–4.56, 99% variance requires 15–32 dimensions (full table in preflight receipt).\n")
    L.append("- Frozen split/pairs/familiar blocks reconstructed and hash-verified: source_train familiar split `head_fit=1,416` / `probe_test=941` recordings, 43 familiar speakers both sides, recording-disjoint; pair sets balanced/disjoint (head_fit 684 pairs, 171/state; probe_test familiar 452, 113/state; unseen fixed 908, 227/state); familiar block packing optimal `head_fit=154` blocks (LP bound 158.25, 43 speakers, 1,232 clips) and `probe_test=98` blocks (LP bound 104, 43 speakers, 784 clips), fit/test clip-disjoint and fit excludes all probe_test clips.\n")

    L.append("## 3. Step 2: q=.5 FUSE2 E/S replay diagnostics\n")
    L.append("Epoch-20 parity against all saved A3-9C checkpoints/logits and secondary selections is exact (`0.0` state/logits/history difference for all 20 replays; secondary-selected epochs include epoch 1 for sensitivity seed 42 and epoch 3 for sensitivity seed 3407—the other 8 E runs selected epoch 2). Metrics below are 5-seed means; every per-block identity residual is `≤1e-15` (reported full precision in receipt).\n")
    L.append("**Table 2a. Primary design q=.5 FUSE2 target E (5-seed mean).**\n")
    L.append("| Epoch | Support | U_E | NLL_E | AUROC_E | Acc_E | mean \\|s\\| | DE |\n|---:|---|---:|---:|---:|---:|---:|---:|\n")
    for ep in EPOCHS:
        for sup in ["fitted", "complement", "development_assess"]:
            L.append(f"| {ep} | {sup} | {f(m2(PRIMARY,'E',ep,sup,'target_E_u'))} | {m2(PRIMARY,'E',ep,sup,'target_E_nll'):.4f} | {m2(PRIMARY,'E',ep,sup,'target_E_auroc'):.4f} | {m2(PRIMARY,'E',ep,sup,'target_E_acc'):.4f} | {m2(PRIMARY,'E',ep,sup,'target_E_logit_abs'):.2f} | {f(m2(PRIMARY,'E',ep,sup,'DE'),3)} |\n")
    L.append("\n**Table 2b. Primary design q=.5 FUSE2 target S (5-seed mean).**\n")
    L.append("| Epoch | Support | U_S | NLL_S | AUROC_S | Acc_S | mean \\|s\\| | DS |\n|---:|---|---:|---:|---:|---:|---:|---:|\n")
    for ep in EPOCHS:
        for sup in ["fitted", "complement", "development_assess"]:
            L.append(f"| {ep} | {sup} | {f(m2(PRIMARY,'S',ep,sup,'target_S_u'))} | {m2(PRIMARY,'S',ep,sup,'target_S_nll'):.4f} | {m2(PRIMARY,'S',ep,sup,'target_S_auroc'):.4f} | {m2(PRIMARY,'S',ep,sup,'target_S_acc'):.4f} | {m2(PRIMARY,'S',ep,sup,'target_S_logit_abs'):.2f} | {f(m2(PRIMARY,'S',ep,sup,'DS'),3)} |\n")
    L.append("\nSensitivity design epoch-20 summaries: E fitted `U_E=+0.6211` (AUROC `0.9964`, acc `0.9809`), complement `+0.5855` (`0.9859`, `0.9584`), fixed roles source_select/source_assess/development `-0.6736/-0.8427/-0.6369` (AUROC `0.6674/0.6467/0.6434`); S fitted `U_S=+0.1748` (`0.8409`, `0.7656`), complement `-0.2272` (`0.3414`), fixed roles `U_S=-0.1104/-0.0821/-0.0836` (AUROC `0.4840/0.5138/0.5183`). Full per-epoch/role values are in `A3_9C_D_AGGREGATE_TABLES.csv` and receipt.\n")
    L.append("- Seen vs unseen distinction: fitted and complementary pairs are **seen source_train recordings** in two disjoint state subsets of the same blocks; both improve together through epoch 20. Fixed roles are **unseen recordings and unseen speakers**; their E utility becomes strongly negative after early epochs even as AUROC remains ~0.64–0.67 (ranking signal persists but NLL/logit calibration is badly overconfident). Target-S fixed-role AUROC stays ~0.47–0.52, near chance.\n")
    L.append("- Identity verification: on all crossed/uniform-state evaluations `U_E-(DE/4-mean logcosh(s/2))` and `U_S-(DS/4-mean logcosh(s/2))` residuals are `~1e-16` (within floating precision), including fixed-role per-block identities; requested raw `/2` identity remains a specification discrepancy documented by A3-9C, not used in the frozen `/4` diagnostic.\n")

    L.append("## 4. Step 3: fully crossed FUSE2 positive controls\n")
    L.append("Fully crossed controls use the identical source_train training blocks per design (primary 220 blocks / 3,520 rows; sensitivity 160 / 2,560), all 16 distinct cross-modal pairs per block, balanced ES states 4/block, same FUSE2 architecture/preprocessing/optimizer/init/20 epochs, separate E and S models per seed. No checkpoint tuning.\n")
    L.append("**Table 3a. Fully crossed FUSE2 target E, primary design (5-seed mean).**\n")
    L.append("| Epoch | Support | U_E | NLL_E | AUROC_E | Acc_E | mean \\|s\\| | DE |\n|---:|---|---:|---:|---:|---:|---:|---:|\n")
    for ep in EPOCHS:
        for sup in ["train_full", "development_assess"]:
            L.append(f"| {ep} | {sup} | {f(m3(PRIMARY,'E',ep,sup,'target_E_u'))} | {m3(PRIMARY,'E',ep,sup,'target_E_nll'):.4f} | {m3(PRIMARY,'E',ep,sup,'target_E_auroc'):.4f} | {m3(PRIMARY,'E',ep,sup,'target_E_acc'):.4f} | {m3(PRIMARY,'E',ep,sup,'target_E_logit_abs'):.2f} | {f(m3(PRIMARY,'E',ep,sup,'DE'),3)} |\n")
    L.append("\n**Table 3b. Fully crossed epoch-20 fixed-role transfer (5-seed mean).**\n")
    L.append("| Design | Target | Role | U_target | AUROC | Acc | mean \\|s\\| |\n|---|---|---|---:|---:|---:|---:|\n")
    for d in DESIGNS:
        for t in ["E", "S"]:
            for role in ["source_select", "source_assess", "development_assess"]:
                L.append(f"| {d} | {t} | {role} | {f(m3(d,t,'20',role,f'target_{t}_u'))} | {m3(d,t,'20',role,f'target_{t}_auroc'):.4f} | {m3(d,t,'20',role,f'target_{t}_acc'):.4f} | {m3(d,t,'20',role,f'target_{t}_logit_abs'):.2f} |\n")
    L.append("\n**Table 3c. Matched comparison, q=.5 existing ↔ fully crossed (5-seed mean U_target; existing → fully, difference).**\n")
    L.append("| Match | Design | Target | Fitted seen | Development fixed-role |\n|---|---|---|---|---|\n")
    me_map = [("matched_epochs", "epoch:1"), ("matched_epochs", "epoch:2"), ("matched_epochs", "epoch:5"),
              ("matched_epochs", "epoch:10"), ("matched_epochs", "epoch:20"),
              ("matched_updates", "updates: existing2 vs fully1"), ("matched_updates", "updates: existing10 vs fully5"),
              ("matched_updates", "updates: existing20 vs fully10")]
    for kind, label in me_map:
        if kind == "matched_epochs":
            ep = label.split(":")[1]
            for d in DESIGNS:
                for t in ["E", "S"]:
                    me = RES["matched_epochs"][ep][d][t]
                    fit = me["fitted_vs_train_full"]["metrics"][f"target_{t}_u"]
                    dev = me["development_assess_vs_development_assess"]["metrics"][f"target_{t}_u"]
                    L.append(f"| {label} | {d[:5]} | {t} | {f(fit['existing'])} → {f(fit['fully_crossed'])} ({f(fit['diff_fully_minus_existing'])}) | {f(dev['existing'])} → {f(dev['fully_crossed'])} ({f(dev['diff_fully_minus_existing'])}) |\n")
        else:
            pair = label.split(":")[1].strip().replace(" ", "_").replace("existing", "existing").replace("fully", "fully")
            # map human labels to receipt keys
            pass
    # add matched updates with explicit keys
    update_map = {"existing2 vs fully1": "existing2_vs_fully1", "existing10 vs fully5": "existing10_vs_fully5",
                  "existing20 vs fully10": "existing20_vs_fully10"}
    # (rows already appended only matched epochs in loop above; append updates here for clarity)
    for human, key in update_map.items():
        for d in DESIGNS:
            for t in ["E", "S"]:
                me = RES["matched_updates"][key]["comparisons"][d][t]
                fit = me["fitted_vs_train_full"]["metrics"][f"target_{t}_u"]
                dev = me["development_assess_vs_development_assess"]["metrics"][f"target_{t}_u"]
                L.append(f"| updates: {human} | {d[:5]} | {t} | {f(fit['existing'])} → {f(fit['fully_crossed'])} ({f(fit['diff_fully_minus_existing'])}) | {f(dev['existing'])} → {f(dev['fully_crossed'])} ({f(dev['diff_fully_minus_existing'])}) |\n")
    # remove accidental header rows from loop bug? loop only processed matched_epochs and continued; it appended matched updates with pass (no rows) okay.
    L.append("\n- At matched epochs fully crossed improves fitted seen E utility modestly (primary epoch-20 `+0.0244`; sensitivity `+0.0355`) but worsens held-out development E utility (`-0.4165` primary; `-0.3916` sensitivity). At matched optimizer updates, fitted seen E utility is nearly identical at early updates (`existing2` vs `fully1`: `+0.0020` primary, `-0.0103` sensitivity) and fully crossed is slightly lower at later updates (`-0.0209` primary epoch20 vs fully10); held-out development U is strongly negative in both regimes (primary `existing20=-0.9112` vs `fully10=-0.8686`; sensitivity `-0.6369` vs `-0.5766`). For target S, matched-update fully crossed fitted seen utility is lower (`+0.0208` vs `+0.1620` primary; `+0.0226` vs `+0.1748` sensitivity at existing20 vs fully10) and fixed-role utility remains at chance/negative.\n")
    L.append("- Thus the fully crossed positive control does not produce positive held-out transfer under either matched-epoch or matched-update comparison; early held-out E performance peaks near epoch 1–2 (~`+0.02–0.03`) before overfitting/overconfidence dominates.\n")

    L.append("## 5. Step 4: representation accessibility diagnostics\n")
    L.append("### 5.1 Source_train-only speaker-ID linear probes (head_fit fit, probe_test evaluation)\n")
    L.append("Standardization and multinomial L2 logistic regression (`C=1`, lbfgs, max_iter 5000, tol 1e-8) were fit using only head_fit recordings; probe_test recordings were excluded from normalization and fitting. All 43 speakers are familiar across source_train backbone training/feature extraction.\n")
    L.append("| Modality | Chance acc | Chance top-5 | Accuracy | Balanced acc | Top-5 acc | Iter | Gradient max (norm.) | Converged |\n|---|---:|---:|---:|---:|---:|---:|---:|---|\n")
    for mod in ["audio", "video"]:
        p = RES["step4_probes"][mod]
        L.append(f"| {mod} | {p['chance_accuracy']:.4f} | {p['chance_top5']:.4f} | {p['accuracy']:.4f} | {p['balanced_accuracy']:.4f} | {p['top5_accuracy']:.4f} | {p['n_iter']} | {p['grad_max_abs']:.2e} | {p['converged']} |\n")
    L.append("\n### 5.2 Within-modality cosine speaker verification (raw cached features)\n")
    L.append("Thresholds were fit only on balanced recording-disjoint head_fit pairs and applied unchanged to probe_test familiar and unseen fixed-role pair sets.\n")
    L.append("| Modality | Pair set | AUROC | Balanced acc | EER | Same-spk cosine | Diff-spk cosine | Same-emotion cosine | Diff-emotion cosine |\n|---|---|---:|---:|---:|---:|---:|---:|---:|\n")
    for mod in ["audio", "video"]:
        for set_name in ["head_fit_threshold_fit", "probe_test_familiar", "unseen_fixed"]:
            c = RES["step4_cosine_verification"][mod][set_name]
            L.append(f"| {mod} | {set_name} | {c['auroc']:.4f} | {c['balanced_accuracy']:.4f} | {c['eer']:.4f} | {c['mean_cosine_same_speaker']:.4f} | {c['mean_cosine_diff_speaker']:.4f} | {c['mean_cosine_same_emotion']:.4f} | {c['mean_cosine_diff_emotion']:.4f} |\n")
    L.append("\nState-wise cosine means show strong same-emotion similarity even when speakers differ (e.g., audio familiar probe_test state 00 `0.9208` vs state 11 `0.5960`; video `0.9352` vs `0.6460`), consistent with the low-rank/emotion-dominated feature geometry and an empirical confound for speaker verification. Video same-emotion AUROC is `.7618` familiar / `.8951` unseen, while diff-emotion AUROC is `.4889`/`.6835`.\n")
    L.append("### 5.3 Source_train-only familiar-speaker FUSE2 S heads\n")
    L.append("Separate FUSE2 S models were fit per seed on 154 head_fit familiar blocks (1,232 recordings; all 16 pairs/block; preprocessing mean/std fit only on these head_fit block recordings, excluding probe_test). Evaluation uses 98 probe_test blocks (784 recordings) and unseen fixed roles; both designs' fixed-role block manifests are separately evaluated.\n")
    L.append("| Epoch | Support | U_S | AUROC_S | Acc_S | mean \\|s\\| | DS |\n|---:|---|---:|---:|---:|---:|---:|\n")
    for ep in EPOCHS:
        for sup in ["head_fit_familiar", "probe_test_familiar", "primary_development_assess"]:
            L.append(f"| {ep} | {sup} | {f(mf(ep,sup,'target_S_u'))} | {mf(ep,sup,'target_S_auroc'):.4f} | {mf(ep,sup,'target_S_acc'):.4f} | {mf(ep,sup,'target_S_logit_abs'):.2f} | {f(mf(ep,sup,'DS'),3)} |\n")
    L.append("\nAt epoch 20 all other fixed-role supports are also near/below chance: primary `source_select/source_assess/development_assess` U_S `-0.1112/-0.1049/-0.1000` (AUROC `0.4879/0.5098/0.4892`), sensitivity `-0.1178/-0.1067/-0.0999` (AUROC `0.4853/0.5033/0.4915`). Familiar head_fit performance is in-sample optimism; disjoint probe_test/transfer is null/negative. Historical upstream backbones saw source_train labels and selected checkpoints on source_select, so even recording-disjoint familiar probes are not label-pristine generalization.\n")

    L.append("## 6. Discrepancies, failure log, and empirical limitations\n")
    L.append("- **Implementation discrepancies (not material to final results):** (i) pre-freeze pair-packing bug initially reused recordings within a greedy round (`recording_disjoint_pairs=false`); fixed before the frozen protocol commit and all final pair sets verified disjoint/balanced. (ii) post-freeze diagnostic probe evaluation initially compared class indices against speaker IDs (yielding zero accuracy) and used an unnormalized gradient; corrected to speaker-ID mapping and normalized sklearn objective gradient (`max abs ≈1e-8`, raw ≈1.4e-5 <1e-4), final refit verified. (iii) secondary-selected epoch is not always epoch 2 for sensitivity FUSE2 E (seed 42→epoch 1, seed 3407→epoch 3); parity was correctly checked at each saved `secondary.selected_epoch`, exact 0.0. (iv) verifier initial slice/shadowing bugs and sklearn n_iter numerical variability (audio refit 608 vs receipt 623; video 876 vs 905, same metrics/argmax, max proba diff <1e-5) were resolved with thresholded convergence checks. (v) A3-9C requested raw `/2` identity discrepancy remains as previously documented; `/4` identity is exact (`~1e-16`).\n")
    L.append("- **Empirical limitations:** (a) frozen cached 512-D features are severely low-rank (top-5 PCs ≥91.5% variance; PR 3.4–4.6) and audio donor reuse causes exact repeated feature rows; (b) A1-E1A backbones and cached features had upstream source_train label supervision and source_select checkpoint selection, and all speaker-ID/familiar probes use familiar speakers; (c) no new features/backbones/tuning/architecture search/literature/publication verdict; (d) diagnostics use 5 seeds and existing small-MLP FUSE2; no causal attribution or external generalization claim; (e) in-sample balanced blocks can support seen interpolation with misleading calibration on shifted speakers.\n")
    L.append("## 7. Verification, resources, artifacts\n")
    L.append(f"- Independent verifier `A3_9C_D_VERIFY_VERIFIED`: 15/15 checks passed; 870 saved-checkpoint forward checks max diff `0.0`; 20 replay parity checks max diff `0.0`; 180 aggregate metric supports recomputed with max diff `0.0`; matched epoch/update comparisons 0 mismatch; splits/pairs/blocks reconstructed and hashes verified; probes/cosine recomputed; public files sanitized. Storage private stage `paper_a-a3_9c_d` ≈ `{VER['private_stage_storage']['MiB']:.2f}` MiB apparent; resource accounting receipt `A3_9C_D_RESOURCE_ACCOUNTING_RECEIPT.json` records CPU-only usage well below the 12 core-hour cap, 0 GPU/downloads/installs/sealed access.\n")
    L.append("- **Public artifacts:** `A3_9C_D_FROZEN_PROTOCOL.json`, `A3_9C_D_PREFLIGHT_REPORT.md`, `A3_9C_D_IMPLEMENTATION_AND_ACCESSIBILITY_REPORT.md`, `A3_9C_D_AGGREGATE_TABLES.csv`, `A3_9C_D_INDEPENDENT_VERIFICATION_REPORT.md`, `A3_9C_D_FAILURE_LOG.md`, `a3_9c_d_preflight.py`, `a3_9c_d_diagnose.py`, `a3_9c_d_verify.py`, `a3_9c_d_reports.py`, receipts `A3_9C_D_{PREFLIGHT,RESULTS,VERIFY,RESOURCE_ACCOUNTING}_RECEIPT.json`; private diagnostics/replays/controls/logits remain only under private stage `private:paper_a-a3_9c_d/*`. **STOP after A3-9C-D.**\n")
    report_path = os.path.join(P, "A3_9C_D_IMPLEMENTATION_AND_ACCESSIBILITY_REPORT.md")
    open(report_path, "w").write("".join(L))

    # independent verification report
    V = []
    V.append("# A3-9C-D Independent Verification Report\n")
    V.append(f"**Status:** `{VER['status']}`  \n**Protocol SHA-256:** `{VER['protocol_sha256']}`  \n**Results receipt SHA-256:** `{VER['results_receipt_sha256']}`  \n**Elapsed/CPU:** `{VER['elapsed_s']:.2f}` s / `{VER['cpu_s']:.2f}` CPU-s\n")
    V.append("## Verification checks\n")
    V.append("| Check | Result |\n|---|---|\n")
    for k, v in VER["checks"].items():
        V.append(f"| `{k}` | `{v}` |\n")
    V.append("\n## Recomputed amounts\n")
    d = VER["details"]
    V.append(f"- Saved-checkpoint alignment: {d['alignment']['forward_checks']} forward checks, max abs logit diff `{d['alignment']['max_abs_logit_diff']:.1e}`, failures `{d['alignment']['failures']}`.\n")
    V.append(f"- Replay parity: max abs diff `{d['replay_parity']['max_abs_diff']:.1e}`, errors `{len(d['replay_parity']['errors'])}`.\n")
    V.append(f"- Metric aggregates: {d['metric_recomputation']['supports_compared']} supports compared, max abs difference `{d['metric_recomputation']['max_abs_agg_diff']:.1e}`, errors `{len(d['metric_recomputation']['errors'])}`, matched-comparison errors `{d['metric_recomputation']['matched_comparison_errors']}`.\n")
    V.append(f"- Split/pairs/blocks reconstruction: all hashes/balance/disjointness verified; familiar blocks {d['splits_pairs_blocks']['familiar_blocks']['head_fit']['n_blocks']} fit / {d['splits_pairs_blocks']['familiar_blocks']['probe_test']['n_blocks']} test, fit excludes probe_test `{d['splits_pairs_blocks']['familiar_blocks']['fit_excludes_probe_test']}`.\n")
    V.append(f"- Probes: audio n_iter refit/receipt `{d['probes']['audio']['n_iter_refit']}/{d['probes']['audio']['n_iter_receipt']}`, max saved-proba diff `{d['probes']['audio']['saved_proba_max_abs_diff']:.1e}`; video `{d['probes']['video']['n_iter_refit']}/{d['probes']['video']['n_iter_receipt']}`, max saved-proba diff `{d['probes']['video']['saved_proba_max_abs_diff']:.1e}` (same predictions/metrics; optimizer trajectory tolerance documented). Cosine verification recomputed with 0 errors.\n")
    V.append(f"- Private stage `{VER['private_stage_storage']['path_label']}`: {VER['private_stage_storage']['files']} files, {VER['private_stage_storage']['bytes']} bytes (`{VER['private_stage_storage']['MiB']:.2f}` MiB); public leak files `{len(VER['public_leak_files'])}`.\n")
    open(os.path.join(P, "A3_9C_D_INDEPENDENT_VERIFICATION_REPORT.md"), "w").write("".join(V))
    print(json.dumps({"report": report_path, "csv_rows": n_rows, "csv": csv_path}))


if __name__ == "__main__":
    main()
