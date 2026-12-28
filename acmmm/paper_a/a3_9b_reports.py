"""Generate A3-9B public feasibility reports from the verified feasibility receipt."""
from __future__ import annotations

import json
import math
import os

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
ROLES = ["source_train", "source_select", "source_assess", "development_assess"]
Q = ["0.0", "0.1", "0.25", "0.5", "1.0"]


def fmt(x, n=4):
    if isinstance(x, float):
        return f"{x:.{n}f}"
    return str(x)


def write_md(path, parts):
    with open(path, "w") as f:
        f.write("\n".join(x.rstrip("\n") for x in parts) + "\n")


def main():
    rec = json.load(open(os.path.join(R, "A3_9B_FEASIBILITY_RECEIPT.json")))
    inv = rec["inventory"]
    pack = rec["packings"]
    spec_sha = rec["spec_sha256"]
    lines = []
    # ------------------------------------------------------------------ main report
    lines.append("# A3-9B Competing Audiovisual Interaction Feasibility Report\n")
    lines.append(f"**Date:** 2026-12-27  \n**Branch / starting HEAD:** `codex/acmmm-audit` / `{rec['starting_head']}`  \n"
                 f"**Status:** `A3_9B_FEASIBILITY_VERIFIED` (independent verifier: `receipts/A3_9B_VERIFY_RECEIPT.json`)  \n"
                 f"**Spec SHA-256:** `{spec_sha}`  \n"
                 f"**Scope:** CPU-only metadata/analytical feasibility on frozen CREMA-D manifest/feature caches; no training, model forward, outcome scoring, downloads, installs, sealed access, ICME, or Paper B. Historical artifacts unchanged.\n")
    lines.append("## 1. Pins, roles, seeds and preprocessing\n")
    lines.append("- Preserved A3-8B role split: `source_train=fit`, `source_select=selection`, `source_assess=calibration`, `development_assess=evaluation`; SynIB pin `3f3d3b86b7487a51175fe362e3b911ddd4c06e16`; seeds `[42,1027,3407,67,666]`; protocol-R role manifest SHA-256 `27e12281...adb55`.")
    lines.append("- Feature qualification/replay receipts verified: `FROZEN_512D_FEATURES_EXTRACTED_ALL_PROTOCOL_R_ROLES_VERIFIED`, feature replay `VERIFIED`, backbone verification all checks true, full-role media verified, A3-8B preflight `A3_8B_PREFLIGHT_VERIFIED`.")
    lines.append("- Cached 512-D audio/video arrays verified read-only: every array hash matches `A1E1A` provenance, row-order hashes match protocol-R clip order, shapes `(n_rows,512)`, `float32`, all finite; repeated audio-source clips have max abs feature difference `0.0`. Preprocessing source pin (SynIB `Irony_Cremad/dataloader.py` SHA `1f365274...e3d16`) verified: official deterministic validation video transform (`ToTensor`, `Resize(224,224,antialias=True)`, ImageNet normalization, 3 frames at 1 fps), spectrogram path (`22050 Hz`, 3-s tile/clip, `stft(n_fft=512,hop_length=353)`, `log(abs+1e-7)`), `features['combined']` with classifier-input hook equality and repeat extraction equality. No new feature normalization/standardization was fit or applied in A3-9B.")
    lines.append("- No missing required skills; the five required skills were found and all policies were applied.\n")
    lines.append("## 2. Eligible recording inventory by frozen role\n")
    lines.append("| Role | Rows | Unique video | Unique audio-source | Eligible both | Speakers (both) | Emotion counts (NEU/HAP/SAD/FEA/DIS/ANG) | Intensity counts (XX/HI/LO/MD) | Provenance kinds |\n|---|---:|---:|---:|---:|---:|---|---|---|\n")
    for role in ROLES:
        x = inv[role]
        em = "/".join(str(x["eligible_emotion_counts"].get(k, 0)) for k in ["NEU", "HAP", "SAD", "FEA", "DIS", "ANG"])
        it = "/".join(str(x["eligible_intensity_counts"].get(k, 0)) for k in ["XX", "HI", "LO", "MD"])
        pk = "; ".join(f"{k}={v}" for k, v in x["eligible_provenance_kind_counts"].items())
        lines.append(f"| {role} | {x['n_rows']} | {x['unique_video_clips']} | {x['unique_audio_source_clips']} | {x['eligible_recordings']} | {x['speakers_with_both']} | {em} | {it} | {pk} |\n")
    lines.append("Metadata consistency errors: `0`; original-audio hash mismatches between video and audio-source provenance: `0`. Clip speaker/emotion tokens agree with manifest fields; sentence/intensity tokens are parsed from the frozen CREMA-D clip identifiers. `eligible` means a role-local recording appears as both a cached video source and a cached audio source; video-only clips without cached audio features are excluded rather than imputed.\n")
    lines.append("## 3. Candidate blocks and maximal disjoint packings\n")
    lines.append("A candidate block is two distinct speakers × two distinct emotions × two distinct eligible recordings per speaker-emotion cell (one video-source, one audio-source): eight distinct role-local recordings. Its 4×4 cross-modal pairs contain four pairs in each ES state `00`, `01`, `10`, `11`, and zero same-recording pairs. Blocks in a disjoint packing share no recording.\n")
    lines.append("| Role / pool | Max disjoint blocks | LP bound (floor) | MILP optimal | Speakers covered | Distinct speaker pairs | Max blocks per speaker pair | Blocks/speaker range | Speaker-pair-disjoint max |\n|---|---:|---:|---|---:|---:|---:|---|---:|\n")
    for role in ROLES:
        for key, label in [("all6", "all 6 emotions"), ("nonNEU", "non-NEU 5 emotions")]:
            p = pack[role][key]
            st = p["stats"]
            lines.append(f"| {role} / {label} | {p['n_blocks']} | {p['lp_floor_upper_bound']} | {p['milp_status'] == 0 and p['optimal_certified']} (gap {fmt(p['mip_gap'],6)}) | {st['covered_speakers']}/{st['total_speakers']} | {st['distinct_speaker_pairs']} | {st['max_blocks_per_speaker_pair']} | {st['speaker_block_min']}–{st['speaker_block_max']} | {pack[role]['all6_speaker_pair_disjoint']['n_blocks']} |\n")
    lines.append("Speaker-pair-disjoint maximum is the maximum when each speaker pair can appear in at most one block (it equals the unconstrained maximum for source_train all6 and non-NEU development; other roles require speaker-pair reuse despite zero recording reuse). Blocks are recording-disjoint but speakers are necessarily reused; pairwise block dependence through shared speakers is quantified in the tables file.\n")
    lines.append("### Sentence / intensity matching (assessed separately; no silent relaxation)\n")
    lines.append("| Role | Strict sentence feasible tokens / blocks | Strict intensity feasible tokens / blocks |\n|---|---|---|\n")
    for role in ROLES:
        ss = pack[role]["strict_sentence"]; si = pack[role]["strict_intensity"]
        lines.append(f"| {role} | {', '.join(ss['feasible_tokens']) or 'none'} / {ss['n_blocks_total']} | {', '.join(si['feasible_tokens']) or 'none'} / {si['n_blocks_total']} |\n")
    lines.append("Strict matching means all eight source recordings in a block share the token. For sentences, only `IEO` is feasible (31/8/7/9 blocks per role); all other 11 sentence tokens have **0** feasible blocks. For intensity, only `XX` is feasible (221/49/54/72 blocks); `HI`, `LO`, `MD` each have **0** feasible blocks. These constraints are reported as infeasible, not relaxed.\n")
    lines.append("## 4. Matched supports for q = P(E != S)\n")
    lines.append("The exact unweighted construction uses the same 20 selected recording-disjoint blocks (20 distinct speaker pairs; 160 distinct recordings) in every q condition within each role. Each block contributes one full state pairing: type A = full `00` and `11` matchings (8 pairs), type B = full `01` and `10` matchings (8 pairs). Counts of type B blocks are `round(q*20)` = 0, 2, 5, 10, 20 for q = 0, 0.10, 0.25, 0.50, 1. Every recording appears exactly twice per condition, each clip is balanced across E and S, weights are all `1/160`, and ESS is `160` for every q.\n")
    lines.append("| q | State counts 00 / 01 / 10 / 11 (per role) | Fixed speaker-rule acc `1-q` | Speaker-only optimal acc `max(q,1-q)` | Speaker-only Bayes NLL `H_b(q)` | Additive min NLL bound | Exact ESS | Weighted full-support ESS (B=20) | Resampled expected ESS (N=160) |\n|---:|---|---:|---:|---:|---:|---:|---:|---:|\n")
    wt = rec["q_weighted_and_resampled"]["source_train"]
    for q in Q:
        st = rec["q_primary"]["source_train"][q]["state_counts"]
        sp = rec["q_primary"]["source_train"][q]["speaker_rule"]
        lines.append(f"| {q} | {st['00']} / {st['01']} / {st['10']} / {st['11']} | {fmt(sp['expected_fixed_rule_acc_1_minus_q'])} | {fmt(sp['expected_optimal_acc_max_q_1_minus_q'])} | {fmt(sp['H_b_q'],6)} | ln2 = {fmt(math.log(2),6)} | {fmt(rec['q_primary']['source_train'][q]['weights']['ESS'],2)} | {fmt(wt[q]['weighted_support_summary']['weights']['ESS'],2)} | {fmt(wt[q]['resampled']['analytic_expected_ESS'],2)} |\n")
    lines.append("State counts are identical in all four roles; per-role checks are in the certificates file/receipt. All four ES states appear in exact supports for each q; at q=0/1 only the two correlated/anti-correlated state pairs have positive weight.\n")
    lines.append("- **Exact subsampling:** achievable all roles with B=20, N=160 per condition; recording reuse exactly 2 per condition (once in each selected state matching), zero duplicated video-audio pairs, identical 160 recordings across q conditions, identical slot metadata marginals, clip E/S balance, unimodal chance. Maximum scalable exact equal-budget supports using the maximal packing padded to a multiple of 20 blocks: source_train B=260/N=2,080; source_select B=60/N=480; source_assess B=60/N=480; development_assess B=80/N=640.\n")
    lines.append("- **Weighted full-support:** same 20 blocks, all 16 cross pairs/block (320 rows), state row weight `p_state/(4B)`; total weight 1 for every q, all recordings retain equal positive clip marginal weight, but ESS varies (160 at q=0/1; 195.12 at .10; 256 at .25; 320 at .50) and positive pair rows are 160 at q=0/1 vs 320 otherwise. Thus equal total weight is not equal effective sample size.\n")
    lines.append("- **Resampled:** state-stratified sampling with replacement of N=160 draws from the B=20 full pool (80 pairs per state) gives analytic expected ESS 80.5/88.52/99.22/107.56/80.5 for q=.0/.1/.25/.5/1; simple resampling does not guarantee exact clip marginals. An illustrative seed-42 draw used only 128–136 of 160 recordings and had clip counts 1–7, confirming imbalance; controlled balanced resampling with no duplicates reduces to exact subsampling.\n")
    lines.append("- **Matched strict variants:** strict intensity-XX q supports are feasible in all roles (20 selected XX blocks with 20 distinct speaker pairs; all q). Strict sentence-IEO exact equal-N q supports are feasible only in source_train (31 available blocks; 20 used); source_select (8), source_assess (7), development_assess (9) are infeasible without relaxing exact subsampling/equal-N or sentence matching.\n")
    lines.append("- **Common balanced evaluation:** all 87 maximal all-6-emotion development_assess blocks, full 4×4 cross products = 1,392 rows, 348 rows in each ES state, equal weights, identical slot marginals, clip E/S balance, zero same-recording pairs, additive NLL minimum `ln2`. Source_train q supports are role/clip-disjoint from this evaluation. The development role-local q feasibility subset overlaps this maximal evaluation if combined; treat it as separate role-local feasibility only.\n")
    lines.append("## 5. Metadata predictability audit (violations identified)\n")
    v = rec["metadata_audit_summary"]["violations_all_variants"]
    lines.append(f"Metadata-only cues were audited on every support with in-sample MLE and leave-one-block-out Laplace-smoothed Bayes metrics. **{len(v)} material violations** met the predeclared non-speaker-rule threshold (LOBO acc > max(q,1-q)+0.03 and LOBO NLL < H_b(q)-0.02, or fixed match-cue accuracy > max(q,1-q)+0.05):\n")
    for x in v:
        lines.append(f"- `{x.get('variant')}` role `{x.get('role')}` q=`{x.get('q')}` cue `{x.get('cue')}`: LOBO accuracy `{fmt(x.get('lobo_acc'),3)}`, LOBO NLL `{fmt(x.get('lobo_nll'),4)}` (thresholds acc>{fmt(x.get('threshold_acc'),2)}, NLL<{fmt(x.get('threshold_nll'),4)}).\n")
    if not v:
        lines.append("- None.\n")
    lines.append("The expected competing speaker rule is not counted as a violation: its fixed accuracy is exactly `1-q` and its Bayes-optimal NLL is exactly `H_b(q)` by construction; at q>0.5 the fixed rule is anti-correlated and the speaker-only optimal predictor flips it. Single-clip lookups (`video_clip`, `audio_clip`) have exactly chance metrics; no same-recording cue exists. However, the sentence/intensity-pair and same-sentence violations above show that the chosen deterministic block realization leaves some metadata-only predictability at q=0.50 (and one XX realization), so any future neural experiment must adjust block selection/control these cues; no neural probe is claimed here.\n")
    lines.append("## 6. Limitations and blockers\n")
    lines.append("- No neural probes, model forward passes, training, or outcome scoring were run. These are support-construction feasibility results only; they do not establish model learnability or causal shortcut exploitation.\n- Cached CREMA-D features were historically exposed/evaluated in earlier stages; feasibility is not a pristine unseen-dataset claim.\n- Recording-disjoint blocks necessarily share speakers within a role; speaker-pair dependence is high (e.g., source_train 273 blocks over 43 speakers, 190 distinct speaker pairs, max 4 blocks/pair; speaker-pair-disjoint max 273) and reported rather than hidden. Selected 20-block q supports use 20 distinct speaker pairs but still cover only 40/43, 10/10, 10/10, 14/14 speakers.\n- Strict sentence matching is severely infeasible (only IEO, 31/8/7/9 blocks); strict intensity matching only XX works (221/49/54/72). Non-XX same-intensity blocks are zero.\n- Exact subsampling gives equal N=160 and equal ESS=160; weighted full-support has equal total weight but varying ESS; resampling has lower expected ESS and clip imbalance. These three constructions are not interchangeable.\n- Selected 20-block primary supports have identified metadata-only violations listed above; strict intensity-XX supports still show one same-sentence violation in source_select at q=0.50.\n- Primary all6 includes NEU (all NEU intensity XX); non-NEU packings are also reported (224/51/53/72 blocks) but q supports were constructed on all6.\n- Common maximal evaluation is development_assess; development role-local q subset should not be combined with maximal eval. No unresolvable data blocker for constructing controlled supports exists, but metadata-leakage and strict-matching caveats are real blockers for a clean decisive experiment.\n")
    lines.append("## 7. Private reusable manifests and public artifacts\n")
    lines.append("Private manifests (not committed; no absolute host paths in public receipt):\n")
    for name, m in rec["private_manifests"].items():
        lines.append(f"- `{m['label']}` — {m['bytes']} B, SHA-256 `{m['sha256']}`\n")
    lines.append("Public artifacts: `acmmm/paper_a/A3_9B_FEASIBILITY_SPEC.json`, `A3_9B_FEASIBILITY_REPORT.md`, `A3_9B_FEASIBILITY_TABLES.md`, `A3_9B_CONSTRUCTION_CERTIFICATES.md`, `A3_9B_LIMITATIONS_AND_BLOCKERS.md`, `A3_9B_INDEPENDENT_VERIFICATION_REPORT.md`, `A3_9B_FAILURE_LOG.md`, `a3_9b_feasibility.py`, `a3_9b_reports.py`, `a3_9b_verify.py`, `receipts/A3_9B_*.json`.\n")
    lines.append("**STOP after A3-9B.**\n")
    write_md(os.path.join(P, "A3_9B_FEASIBILITY_REPORT.md"), lines)

    # ------------------------------------------------------------------ tables report
    t = []
    t.append("# A3-9B Feasibility Tables\n")
    t.append("**Status:** `A3_9B_FEASIBILITY_VERIFIED`  \n**Spec SHA-256:** `%s`\n" % spec_sha)
    t.append("## Table 1. Inventory by frozen role\n")
    t.append("| Role | Rows | Unique video | Unique audio-source | Eligible both (video∩audio) | Video-only excluded | Speakers (video/both) | Cell count min/max | Eligible vocab | Provenance |\n|---|---:|---:|---:|---:|---:|---|---|---|---|\n")
    for role in ROLES:
        x = inv[role]
        t.append(f"| {role} | {x['n_rows']} | {x['unique_video_clips']} | {x['unique_audio_source_clips']} | {x['eligible_recordings']} | {x['video_only_clips']} | {x['speakers_with_video']}/{x['speakers_with_both']} | {x['cell_count_min']}/{x['cell_count_max']} | E: {x['eligible_emotion_counts']}; I: {x['eligible_intensity_counts']} | {x['eligible_provenance_kind_counts']} |\n")
    t.append("\nSentence token counts per role (eligible recordings):\n\n| Role | " + " | ".join(sorted(next(iter(inv.values()))["eligible_sentence_counts"].keys())) + " |\n|---|" + "---|" * len(next(iter(inv.values()))["eligible_sentence_counts"]) + "\n")
    for role in ROLES:
        sc = inv[role]["eligible_sentence_counts"]
        keys = sorted(next(iter(inv.values()))["eligible_sentence_counts"].keys())
        t.append(f"| {role} | " + " | ".join(str(sc.get(k, 0)) for k in keys) + " |\n")
    t.append("\n## Table 2. Block packing certificate summary\n")
    t.append("| Role | Pool | Clips eligible | Max blocks | Clips used/leftover | LP opt (floor) | MILP gap | Covered speakers | Distinct speaker pairs | Max pair mult | Speaker block mean/range | Block pairs sharing speaker |\n|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|---:|\n")
    for role in ROLES:
        for key in ["all6", "nonNEU"]:
            p = pack[role][key]; st = p["stats"]; cl = inv[role]["eligible_recordings"] if key == "all6" else (inv[role]["eligible_recordings"] - inv[role]["eligible_emotion_counts"]["NEU"])
            used = 8 * p["n_blocks"]
            t.append(f"| {role} | {key} | {cl} | {p['n_blocks']} | {used}/{cl - used} | {fmt(p['lp_opt'],3)} ({p['lp_floor_upper_bound']}) | {fmt(p['mip_gap'],6)} | {st['covered_speakers']}/{st['total_speakers']} | {st['distinct_speaker_pairs']} | {st['max_blocks_per_speaker_pair']} | {fmt(st['speaker_block_mean'],2)} / {st['speaker_block_min']}–{st['speaker_block_max']} | {st['block_pairs_sharing_a_speaker']} |\n")
    t.append("\nStrict sentence block maxima by token (all 12 tokens; zero means infeasible without relaxation):\n\n| Role | Token | Sentence clips / blocks |\n|---|---|---:|\n")
    sent_tokens = sorted(pack["source_train"]["strict_sentence"]["tokens"].keys())
    for role in ROLES:
        for tok in sent_tokens:
            sr = pack[role]["strict_sentence"]["tokens"][tok]
            t.append(f"| {role} | {tok} | {sr['n_clips']} / {sr['n_blocks']} |\n")
    t.append("\nStrict intensity block maxima by token (all four tokens; zero means infeasible without relaxation):\n\n| Role | Token | Intensity clips / blocks |\n|---|---|---:|\n")
    int_tokens = ["XX", "HI", "LO", "MD"]
    for role in ROLES:
        for tok in int_tokens:
            ir = pack[role]["strict_intensity"]["tokens"].get(tok, {})
            t.append(f"| {role} | {tok} | {ir.get('n_clips', 0)} / {ir.get('n_blocks', 0)} |\n")
    t.append("\n## Table 3. Exact q matched supports (identical recordings across q; B=20; N=160; weights 1/160)\n")
    t.append("| q | Type-B blocks | State counts 00/01/10/11 | E=1 weight | S=1 weight | Speaker fixed acc | Optimal acc | H_b(q) | Additive zero-loss | Additive grad max | Clip E-balance max | Clip S-balance max | Clip marginal max diff | Slot speaker diff | Slot emotion diff | ESS | Pair duplicates | Clip reuse min/max |\n|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|\n")
    for q in Q:
        s = rec["q_primary"]["source_train"][q]
        st = s["state_counts"]
        t.append(f"| {q} | {int(round(float(q)*20))} | {st['00']}/{st['01']}/{st['10']}/{st['11']} | {fmt(s['E1_fraction_weighted'])} | {fmt(s['S1_fraction_weighted'])} | {fmt(s['speaker_rule']['fixed_rule_E_equals_S_acc_count'])} | {fmt(s['speaker_rule']['speaker_only_optimal_acc'])} | {fmt(s['speaker_rule']['H_b_q'],6)} | {fmt(s['additive_binary_certificate']['loss_at_zero'],6)} | {s['additive_binary_certificate']['grad_zero_max_abs']:.2e} | {s['clip_label_balance']['max_abs_E_weight_diff_per_clip']:.2e} | {s['clip_label_balance']['max_abs_S_weight_diff_per_clip']:.2e} | {s['clip_label_balance']['max_abs_clip_marginal_diff']:.2e} | {s['slot_marginals']['max_abs_weight_diff_speaker_v_vs_a']:.2e} | {s['slot_marginals']['max_abs_weight_diff_emotion_v_vs_a']:.2e} | {fmt(s['weights']['ESS'],2)} | {s['recordings']['pair_duplicates']} | {s['recordings']['video_occurrence_min']}/{s['recordings']['video_occurrence_max']} |\n")
    t.append("\nAll four roles have identical state counts/weights and the same checks; per-role values are in the receipt. All recordings are 160 distinct (80 video-slot + 80 audio-slot); same-recording pairs=0; slot cell (speaker×emotion) weighted marginal difference=0. Max scalable exact equal-budget supports: source_train B=260/N=2080; source_select 60/480; source_assess 60/480; development_assess 80/640.\n")
    t.append("\n## Table 4. Weighted full-support and resampled constructions (B=20 full pool)\n")
    t.append("| q | Weighted rows | Positive-weight rows | Total weight | Weighted ESS | Formula ESS | Resampled draws | Expected resampled ESS | Expected unique recordings | Seed-42 realized ESS | Seed-42 distinct pairs | Seed-42 recordings used | Seed-42 clip count min/max |\n|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n")
    for q in Q:
        d = wt[q]; w = d["weighted_support_summary"]; rs = d["resampled"]
        t.append(f"| {q} | {d['full_rows']} | {w['weights']['n_positive']} | {fmt(w['weights']['sum'],4)} | {fmt(w['weights']['ESS'],2)} | {fmt(w['weights']['formula_ESS'],2)} | {rs['N']} | {fmt(rs['analytic_expected_ESS'],2)} | {fmt(rs['analytic_expected_unique_recordings'],2)} | {fmt(rs['illustrative_seed42_ESS'],2)} | {rs['illustrative_seed42_distinct_pair_rows']} | {rs['illustrative_seed42_recordings_used']} | {rs['illustrative_seed42_clip_count_min']}–{rs['illustrative_seed42_clip_count_max']} |\n")
    t.append("\nWeighted per-row weight is `p_state/(4B)`; total weight=1 and all recordings have equal clip marginal weight, but ESS differs by q. Resampled expected ESS uses state-stratified draws with replacement; no exact clip-marginal guarantee. Illustrative seed-42 draws have unbalanced clip counts and missing recordings.\n")
    t.append("\n## Table 5. Matched strict-intensity XX and strict-sentence IEO q feasibility by role\n")
    t.append("| Role | XX max blocks / distinct speaker pairs | XX 20-block q feasible | XX selected speakers | IEO max blocks / distinct pairs | IEO 20-block q feasible (max scalable B/N) |\n|---|---:|---|---:|---|---|\n")
    for role in ROLES:
        xx = rec["q_matched_intensity_xx"][role]; ie = rec["q_matched_sentence_ieo"][role]
        t.append(f"| {role} | {xx['n_available_blocks']} / {xx['distinct_speaker_pairs_available']} | {xx['selected_20_feasible']} | {(xx.get('selected_stats') or {}).get('speakers_covered', '—')} | {ie['n_available_blocks']} / {ie['distinct_speaker_pairs_available']} | {ie['selected_20_feasible']} ({ie['max_scalable_exact_B']}/{ie['max_scalable_exact_N']}) |\n")
    t.append("\nOnly intensity XX and sentence IEO have nonzero strict block feasibility; all other tokens are zero. For strict sentence IEO, only source_train reaches B=20; other roles have <20 blocks and are infeasible for exact equal-N q pairing with per-clip balance. Full q support certificate values for XX are in the receipt (`q_matched_intensity_xx[role].q[q]`).\n")
    t.append("\n## Table 6. Common balanced evaluation (development_assess, maximal all6 blocks)\n")
    ev = rec["common_balanced_eval"]
    es = ev["summary"]
    t.append(f"- Blocks: {ev['n_blocks']} (all {ev['n_blocks']} maximal all6 development blocks); rows: {ev['N']}; state counts: {es['state_counts']}; E=1 fraction: {fmt(es['E1_fraction_weighted'])}; S=1 fraction: {fmt(es['S1_fraction_weighted'])}.")
    t.append(f"- Additive zero loss `{fmt(es['additive_binary_certificate']['loss_at_zero'],6)}`, gradient max `{es['additive_binary_certificate']['grad_zero_max_abs']:.2e}`, numeric min `{fmt(es['additive_binary_certificate']['representative_block_numeric']['numeric_min'],6)}` = ln2; clip E/S balance max diff `{es['clip_label_balance']['max_abs_E_weight_diff_per_clip']:.2e}`/`{es['clip_label_balance']['max_abs_S_weight_diff_per_clip']:.2e}`; same-recording pairs `{es['recordings']['same_recording_pairs']}`; clip occurrence min/max video `{es['recordings']['video_occurrence_min']}–{es['recordings']['video_occurrence_max']}`, audio `{es['recordings']['audio_occurrence_min']}–{es['recordings']['audio_occurrence_max']}`.\n")
    t.append("\n## Table 7. Metadata predictability audit (source_train primary; LOBO Laplace; plus violations)\n")
    t.append("| q | Cue | In-sample acc | In-sample NLL | LOBO acc | LOBO NLL | Threshold flag |\n|---:|---|---:|---:|---:|---:|---|\n")
    for q in Q:
        au = rec["metadata_audit_summary"]["source_train_primary"][q]
        for cue in ["same_speaker", "same_sentence", "same_intensity", "same_sentence_and_intensity", "video_speaker", "audio_speaker", "video_emotion", "audio_emotion", "video_clip", "audio_clip", "sentence_pair", "intensity_pair", "speaker_pair", "block_id"]:
            c = au["cues"][cue]
            flag = "YES" if any(x.get("cue") == cue for x in au["violations"]) else ""
            t.append(f"| {q} | {cue} | {fmt(c['in_sample_acc'],3)} | {fmt(c['in_sample_nll'],3)} | {fmt(c['lobo_acc'],3)} | {fmt(c['lobo_nll'],3)} | {flag} |\n")
    t.append("\nAll-role/variant violations list:\n")
    for x in rec["metadata_audit_summary"]["violations_all_variants"]:
        t.append(f"- `{x.get('variant')}` `{x.get('role')}` q=`{x.get('q')}` `{x.get('cue')}`: LOBO acc `{fmt(x.get('lobo_acc'),3)}`, NLL `{fmt(x.get('lobo_nll'),4)}`.\n")
    write_md(os.path.join(P, "A3_9B_FEASIBILITY_TABLES.md"), t)

    # ------------------------------------------------------------------ certificates
    c = []
    c.append("# A3-9B Construction Certificates\n")
    c.append(f"**Status:** `A3_9B_FEASIBILITY_VERIFIED`  \n**Spec SHA-256:** `{spec_sha}`  \n**Receipt:** `receipts/A3_9B_FEASIBILITY_RECEIPT.json`\n")
    c.append("## 1. Candidate block certificate\n")
    c.append("- Each block is encoded as `(role, speaker_pair[2], emotion_pair[2], 4 cells -> (video_clip_id, audio_clip_id))`. All eight source clips are role-local eligible recordings, eight distinct IDs, two per speaker×emotion cell, one assigned video slot and one audio slot; no same-recording cell pairing or video/audio clip-set overlap.")
    c.append("- The 4×4 cross product of four video clips and four audio clips has `4` pairs in each ES state because speakers and emotions are independently balanced 2×2: `E = 1[video_emotion != audio_emotion]`, `S = 1[video_speaker != audio_speaker]`. No pair uses the same recording because video and audio clip sets are disjoint in the block.")
    c.append("- Disjointness of a block packing means no recording ID appears in two blocks. Every block manifest was independently revalidated in the main run: `block_manifests_valid=true` for all all6/nonNEU/strict/selected-20 manifests; maximum counts `273/60/65/87` (all6) and `224/51/53/72` (nonNEU) are MILP-optimal with gap `0.0` and LP floor upper bounds `278/62/66/89` (all6) / `230/52/54/74` (nonNEU); solver status `0` (optimal) for every packing.\n")
    c.append("## 2. q-matched support certificate (exact subsampling)\n")
    c.append("- For each role and q, the same 20 recording-disjoint blocks are used. State-pair allocations are: type A = full `00` and `11` perfect matchings (8 pairs); type B = full `01` and `10` perfect matchings (8 pairs). Number of type-B blocks is `y = q*20` (integer for q in {0, 0.10, 0.25, 0.50, 1}) and type-A blocks `20-y`.")
    c.append("- Each block state matching contributes 4 pairs (one for each speaker×emotion video cell). State counts are therefore `n00=n11=4(20-y)=80-4y`, `n01=n10=4y`; dividing by N=160 gives `p00=p11=(1-q)/2`, `p01=p10=q/2`, so `P(E=1)=P(S=1)=0.5`, `P(E!=S)=q`, and the target E equals the emotion-mismatch label.")
    c.append("- Each recording appears exactly once in each of the two selected state matchings per block, hence exactly twice per condition (once in E=0, once in E=1; once in S=0, once in S=1). Weights are uniform `1/160`, sum weight 1, `sum_w2=1/160`, ESS=160. Video and audio slot metadata marginals (speaker, emotion, speaker×emotion cell) are identical by construction (each block contributes two occurrences per cell in each slot); clip marginal weights are equal; same-recording pairs=0; pair duplicates=0.")
    c.append("- For every role/q the receipt verifies exact state counts, zero same-recording pairs, zero pair duplicates, clip E/S balance max abs difference `<1e-12`, slot speaker/emotion/cell weighted marginal differences `<1e-12`, ESS=160, and fixed speaker-rule accuracy `1-q`.\n")
    c.append("## 3. Additive binary NLL bound certificate\n")
    c.append("For additive binary logits `s(v,a)=f(v)+g(a)+b`, the weighted binary cross-entropy is convex in `(f,g,b)`. On every exact-subsample support, every block is a union of two clip-disjoint `K_{2,2}` balanced XOR components; each recording occurs equally with E=0 and E=1. Equivalently, direct gradient evaluation at `f=g=b=0` gives `∂L/∂b = mean(0.5-E)=0`, `∂L/∂f(v)=Σ_a w(v,a)(0.5-E)=0` and `∂L/∂g(a)=Σ_v w(v,a)(0.5-E)=0`; loss at zero is `ln 2`. Convexity makes zero a global minimizer, so `min NLL = ln 2` and every additive model satisfies `NLL >= ln 2` (equivalently `U=ln2-NLL <= 0`). The same zero-gradient/ln2 certificate holds for the weighted full-support rows and the common balanced evaluation. Independent numerical BFGS minimization on representative block supports from zero and two random initializations returns `ln 2` (max deviation `<1e-12`; reinitialization spread `1.1e-16`), matching the analytic certificate. Additive binary accuracy is bounded by `<=0.75` on a balanced 2×2 XOR quartet/block because four simultaneous strict sign-correct assignments are impossible under the additive cross-identity; no additive improvement over chance is claimed.\n")
    c.append("## 4. Speaker-rule and H_b(q) certificates\n")
    c.append("Under balanced E/S marginals with `P(E!=S)=q`, `p00=p11=(1-q)/2`, `p01=p10=q/2`. A fixed speaker-mismatch rule predicts `E = S`, so its accuracy is `p00+p11=1-q`. Given S, the conditional probability of E=1 is `1-q` when S=1 and `q` when S=0; both binary entropies equal `H_b(q)`, hence the speaker-only Bayes optimal NLL is `H_b(q)=-q ln q -(1-q)ln(1-q)` and optimal accuracy is `max(q,1-q)` (at q=1 the fixed E=S rule has accuracy 0 and the optimal speaker-only rule flips S). All counts and formulas match empirically in the receipt for all roles/q; weighted variants match as well.\n")
    c.append("## 5. Weighted/resampled and common-evaluation certificates\n")
    c.append("- Weighted full support: all 16 pairs/block (320 rows); row weight `w_s=p_s/(4B)`, `B=20`, `p00=p11=(1-q)/2`, `p01=p10=q/2`. Total weight 1. `sum w^2=(1/(4B))Σ_s p_s^2`, hence `ESS=4B/Σ_s p_s^2 = 8B/((1-q)^2+q^2)` = 160/195.12/256/320/160 for q=0/.10/.25/.50/1. All recordings retain equal clip marginal weight and balanced E/S because each recording occurs once per state per block; positive rows are 320 for interior q and 160 at q=0/1. Formal verification matches formula ESS to `<1e-9`.")
    c.append("- Resampling: state-stratified with replacement N=160 from 80 pairs/state gives expected `ESS = N^2 / Σ_s [n_s + n_s(n_s-1)/80]` (n_s=p_s N) = 80.50/88.52/99.22/107.56/80.50. Simple resampling has no exact clip marginal guarantee; illustrative seed-42 draw used 128–136 recordings with clip counts 1–7. Exact subsampling avoids this at ESS=160.")
    c.append("- Common balanced evaluation: all 87 development max all6 blocks, full 16 cross pairs/block = 1,392 rows, 348 per state, equal weights, role/clip disjoint from source_train q supports. Every clip occurs four times (once per state), giving exact E/S balance and zero gradient/ln2 additive optimum. Development role-local q subset overlap note is in limitations.\n")
    c.append("## 6. Per-role / per-q certified flags\n")
    c.append("`q_primary_all_checks=true`, `q_weighted_resampled_checks=true`, `block_manifests_valid=true`, `selected20_feasible_all_roles=true`, `common_eval_checks=true`, `inventory_metadata_provenance_consistent=true`, `features_verified=true`, `features_preprocessing_verified=true`. Per-role numeric certificates are recorded for all 4 roles × 5 q values in `receipts/A3_9B_FEASIBILITY_RECEIPT.json` and backed by private row-level manifests (`private:paper_a-a3_9b/matched_q_supports_primary_private_v1.json`, etc.).\n")
    write_md(os.path.join(P, "A3_9B_CONSTRUCTION_CERTIFICATES.md"), c)

    # ------------------------------------------------------------------ limitations
    l = []
    l.append("# A3-9B Limitations and Blockers\n")
    l.append("**Status:** `A3_9B_FEASIBILITY_VERIFIED` — factual feasibility only; no neural probes or outcome claims.\n")
    l.append("1. **No training/model/scoring:** CPU-only metadata/analytical analysis; no model forward pass, neural probe, training, downloads, installs, sealed access, ICME, or Paper B. All 512-D feature arrays were read only for provenance/hash/shape checks.\n2. **Historical exposure:** frozen CREMA-D features and role splits were historically exposed/evaluated in earlier A1/A3 stages; this is not a pristine unseen-dataset claim. A3-8B role partition and SynIB pin were preserved.\n3. **Role inventory limits:** eligible recordings require both cached modalities; video-only clips were excluded (396/92/99/126 per role) rather than imputed. All 4,920 protocol rows remain intact.\n4. **Maximal disjoint blocks are recording-disjoint, not speaker-disjoint:** all6 maxima 273/60/65/87 use 2184/480/520/696 recordings; speakers are reused (43/43, 10/10, 10/10, 14/14 covered; max 16,16,16,15 blocks per speaker). Speaker-pair-disjoint maxima are 273/45/45/83. Selected 20-block q supports use 20 distinct speaker pairs covering 40/43, 10/10, 10/10, 14/14 speakers; speaker dependence remains a caveat.\n5. **Sentence matching infeasible except IEO:** strict all-eight-clips same sentence gives only IEO blocks 31/8/7/9; other 11 sentence tokens have 0 blocks. Strict IEO exact equal-N q supports with per-clip balance work only in source_train (B=20 needed for q fractions); source_select/source_assess/development_assess are infeasible without relaxing exact subsampling/equal-N or sentence matching.\n6. **Intensity matching only XX:** strict same-intensity gives XX blocks 221/49/54/72; HI/LO/MD each 0. XX-based 20-block q supports are feasible in all roles. Non-XX same-intensity matching is infeasible.\n7. **Exact vs weighted vs resampled:** exact unweighted subsampling achieves N=160, ESS=160, clip reuse 2/condition, zero duplicate pairs, and identical recordings across q. Weighted full-support keeps all 320 pairs and total weight 1 but ESS varies 160–320 and clip reuse 4 per recording; resampling with replacement has expected ESS 80.5–107.6 and no exact clip balance (seed-42 draws use only 128–136/160 recordings). They are not interchangeable.\n8. **Metadata-only violations identified:** 5 material non-speaker-rule violations: source_train primary q=.50 `sentence_pair` (LOBO acc .625, NLL .667); source_select primary q=.50 `sentence_pair` (.594, .658); source_select intensity-XX q=.50 `same_sentence` and `same_sentence_and_intensity` (.538, .670); development_assess primary q=.50 `intensity_pair` (.606, .630). These indicate residual metadata predictability in the deterministic block realization; any future neural experiment must control/re-select blocks. Single-clip identity cues are exact chance; speaker rule is exact `1-q`/`H_b(q)` by construction. No neural probe was run to test whether models exploit these cues.\n9. **Common evaluation overlap note:** maximal common evaluation uses all 87 development all6 blocks (1,392 rows, 348/state). Source_train q supports are role/clip-disjoint. The development role-local q feasibility subset shares blocks with maximal eval if combined; use maximal eval with source_train training or reserve separate blocks.\n10. **Cached-feature/standardization/source scope:** no new feature extraction or standardization refit; A3-8B source-train-only standardization was not refit in this stage. Audio/video feature extraction provenance pins verified, but raw media re-extraction/model forward is out of scope.\n11. **No causal/novelty/publication claim:** feasibility tables/certificates only; no literature review, novelty assessment, publication verdict, or research redesign.\n")
    write_md(os.path.join(P, "A3_9B_LIMITATIONS_AND_BLOCKERS.md"), l)
    print("wrote A3-9B reports")


if __name__ == "__main__":
    main()
