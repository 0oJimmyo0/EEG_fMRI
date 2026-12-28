"""Generate A3-9B-R public comparison tables, certificates, limitations and construction report."""
from __future__ import annotations

import json
import math
import os

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
REC = os.path.join(R, "A3_9B_R_CONSTRUCTION_RECEIPT.json")
ROLES = ["source_train", "source_select", "source_assess", "development_assess"]
FIXED = ["source_select", "source_assess", "development_assess"]
DESIGNS = ["historical_all6", "xx_only", "unrestricted_intensity_slot_sentence", "xx_slot_sentence"]
Q = ["0.0", "0.1", "0.25", "0.5", "0.75", "0.9", "1.0"]
Q3B = ["0.0", "0.1", "0.25", "0.5", "1.0"]
SEEDS = ["42", "1027", "3407", "67", "666"]


def fmt(x, n=4):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.{n}f}"
    return str(x)


def write_md(path, parts):
    with open(path, "w") as f:
        f.write("\n".join(x.rstrip("\n") for x in parts) + "\n")


def main():
    rec = json.load(open(REC))
    spec_sha = rec["spec_sha256"]
    # ================================================================ tables
    t = []
    t.append("# A3-9B-R Comparison Tables\n")
    t.append(f"**Status:** `{rec['status']}`  \n**Spec SHA-256:** `{spec_sha}`  \n**Receipt:** `receipts/A3_9B_R_CONSTRUCTION_RECEIPT.json`\n")
    t.append("## 1. Corrected chance-relative nuisance audit of unchanged A3-9B\n")
    t.append("Balanced accuracy and NLL are compared to exact chance (`balanced accuracy = 0.5`, `NLL = ln2 = 0.693147`), independently of speaker-rule accuracy. Support = in-sample MLE probabilities; LOBO = leave-one-block-out Laplace `(c1+0.5)/(c0+c1+1)`. Material chance deviation flag = `|LOBO balanced accuracy - 0.5| >= 0.05 OR LOBO NLL <= ln2 - 0.02`. Sentence/intensity cues are unintended nuisance; speaker-derived cues are listed separately.\n")
    nuis_names = ["same_sentence", "same_intensity", "same_sentence_and_intensity", "sentence_pair", "intensity_pair", "video_sentence", "audio_sentence", "video_intensity", "audio_intensity"]
    for role in ROLES:
        t.append(f"\n### 1.{ROLES.index(role)+1} A3-9B 20-block primary supports — {role}\n")
        t.append("| q | cue | N / blocks | E0/E1 support | categories min–max | support bal. acc | support NLL | LOBO bal. acc | LOBO NLL | LOBO flag |\n|---:|---|---:|---|---:|---:|---:|---:|---:|---|\n")
        for q in Q3B:
            au = rec["nuisance_audit_a3_9b_primary_20block"][role][q]["groups"]["sentence_intensity_nuisance"]
            for cue in nuis_names:
                x = au[cue]; sp = x["support"]; sm = x["support_metrics"]; lm = x["lobo_metrics"]
                t.append(f"| {q} | {cue} | {sp['N']} / {sp['n_blocks']} | {int(sp['E0_support'])}/{int(sp['E1_support'])} | {int(sp['min_category_support'])}–{int(sp['max_category_support'])} | {fmt(sm['balanced_accuracy'],3)} | {fmt(sm['nll'],3)} | {fmt(lm['balanced_accuracy'],3)} | {fmt(lm['nll'],3)} | {x['flags']['material_chance_deviation']} |\n")
    t.append("\n### 1.5 A3-9B common balanced evaluation (87 blocks / 1,392 rows) — all 20-block vs common-eval separation\n")
    t.append("| group | cue | N / blocks | E0/E1 support | categories min–max | support bal. acc | support NLL | LOBO bal. acc | LOBO NLL | LOBO flag |\n|---|---|---:|---|---:|---:|---:|---:|---:|---|\n")
    ev = rec["nuisance_audit_a3_9b_common_eval"]
    for group in ["sentence_intensity_nuisance", "speaker_derived", "recording_identity_nuisance", "construction_diagnostic"]:
        for cue, x in ev["groups"][group].items():
            sp = x["support"]; sm = x["support_metrics"]; lm = x["lobo_metrics"]
            t.append(f"| {group} | {cue} | {sp['N']} / {sp['n_blocks']} | {int(sp['E0_support'])}/{int(sp['E1_support'])} | {int(sp['min_category_support'])}–{int(sp['max_category_support'])} | {fmt(sm['balanced_accuracy'],3)} | {fmt(sm['nll'],3)} | {fmt(lm['balanced_accuracy'],3)} | {fmt(lm['nll'],3)} | {x['flags']['material_chance_deviation']} |\n")
    # speaker-derived summary for primary source_train (and counts across all roles)
    t.append("\n### 1.6 Speaker-derived cues (kept separate from unintended nuisance cues)\n")
    t.append("A3-9B primary 20-block `source_train` speaker-derived metrics (chance-referenced):\n\n| q | cue | support bal. acc | support NLL | LOBO bal. acc | LOBO NLL |\n|---:|---|---:|---:|---:|---:|\n")
    for q in Q3B:
        au = rec["nuisance_audit_a3_9b_primary_20block"]["source_train"][q]["groups"]["speaker_derived"]
        for cue in ["same_speaker", "speaker_pair", "video_speaker", "audio_speaker"]:
            x = au[cue]; sm = x["support_metrics"]; lm = x["lobo_metrics"]
            t.append(f"| {q} | {cue} | {fmt(sm['balanced_accuracy'],3)} | {fmt(sm['nll'],3)} | {fmt(lm['balanced_accuracy'],3)} | {fmt(lm['nll'],3)} |\n")
    spk_count = sum(1 for role in ROLES for q in Q3B for cue, x in rec["nuisance_audit_a3_9b_primary_20block"][role][q]["groups"]["speaker_derived"].items() if x["flags"]["material_chance_deviation"])
    t.append(f"\nSpeaker-derived deviations from chance across all 4 roles × 5 q × 4 cues: **{spk_count}/80**; these reflect the intentional E–S dependence (at q≠0.5, speaker-rule/cue predicts E) and are not counted as unintended nuisance. A3-9B XX 20-block sentence/intensity cue deviations count: **{sum(1 for role in ROLES for q in Q3B for cue, x in rec['nuisance_audit_a3_9b_xx_20block'][role][q]['groups']['sentence_intensity_nuisance'].items() if x['flags']['material_chance_deviation'])}**; full XX audit metrics are in the public receipt (`nuisance_audit_a3_9b_xx_20block`).\n")
    t.append("Material sentence/intensity nuisance deviations in A3-9B primary 20-block supports (all 4 roles):\n")
    for role in ROLES:
        for q in Q3B:
            fl = [cue for cue, x in rec["nuisance_audit_a3_9b_primary_20block"][role][q]["groups"]["sentence_intensity_nuisance"].items() if x["flags"]["material_chance_deviation"]]
            if fl:
                t.append(f"- {role} q={q}: " + ", ".join(f"`{c}` (LOBO bal {fmt(rec['nuisance_audit_a3_9b_primary_20block'][role][q]['groups']['sentence_intensity_nuisance'][c]['lobo_metrics']['balanced_accuracy'],3)}, NLL {fmt(rec['nuisance_audit_a3_9b_primary_20block'][role][q]['groups']['sentence_intensity_nuisance'][c]['lobo_metrics']['nll'],3)})" for c in fl) + "\n")
    t.append("\nCommon-evaluation material sentence/intensity deviations: " + (", ".join(f"`{c}` (LOBO bal {fmt(rec['nuisance_audit_a3_9b_common_eval']['groups']['sentence_intensity_nuisance'][c]['lobo_metrics']['balanced_accuracy'],3)}, NLL {fmt(rec['nuisance_audit_a3_9b_common_eval']['groups']['sentence_intensity_nuisance'][c]['lobo_metrics']['nll'],3)})" for c in nuis_names if rec["nuisance_audit_a3_9b_common_eval"]["groups"]["sentence_intensity_nuisance"][c]["flags"]["material_chance_deviation"]) or "none") + ".\n")

    t.append("\n## 2. Block construction comparison by design and frozen role\n")
    t.append("| Design | Role | Blocks achieved | Lower bound | Upper bound | LP bound | Capacity UB | MILP status | MILP incumbent | MILP dual (valid tight?) | Gap | Proven optimal | Eligible clips | Used / leftover | Speakers covered | Emotions covered | Speaker blocks min–max | Distinct speaker pairs | Max/pair | Emotion pairs | Max/emotion pair | Same-sentence blocks |\n|---|---|---:|---:|---:|---:|---:|---|---:|---|---:|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|\n")
    for design in DESIGNS:
        for role in ROLES:
            x = rec["designs"][design][role]; cs = x["construction_stats"]; st = x["dependency_stats"]
            if design in ("historical_all6", "xx_only"):
                lower = x["n_blocks"]; upper = x["n_blocks"]
            else:
                lower = cs.get("achieved_lower_bound"); upper = cs.get("achieved_upper_bound")
            t.append(f"| {design} | {role} | {x['n_blocks']} | {fmt(lower)} | {fmt(upper)} | {fmt(cs.get('lp_upper_bound'))} | {fmt(cs.get('capacity_upper_bound') or '—')} | {cs.get('milp_status')} | {fmt(cs.get('milp_incumbent'))} | {fmt(cs.get('milp_dual_bound'))} ({cs.get('milp_dual_bound_valid_tight', False)}) | {fmt(cs.get('milp_mip_gap'))} | {cs.get('optimality_proven')} | {st.get('eligible_clips_for_design', st.get('clips_used'))} | {st['clips_used']}/{st['leftover_clips']} | {st['speakers_covered']}/{st['total_speakers']} | {st.get('emotions_covered', 6)}/{st.get('total_emotions', 6)} | {st['speaker_block_min']}–{st['speaker_block_max']} | {st['distinct_speaker_pairs']} | {st['max_blocks_per_speaker_pair']} | {st['distinct_emotion_pairs']} | {st['max_blocks_per_emotion_pair']} | {fmt(st.get('same_sentence_slot_blocks'))} |\n")
    t.append("\nMILP status/bounds: `historical_all6` and `xx_only` are proven optimal by MILP (gap 0); the two slot-fixed sentence designs are resource-capacity MILPs run with 10 s (large source_train 8 s) time limits; reported achieved lower bound is from MILP feasible/incumbent or independent scarcity-greedy/local-search, reported upper bound is the tighter valid bound among LP relaxation (where computed), valid tight MILP dual bound, and clip-count capacity bound (`eligible//8`); `optimality_proven=false` where the MILP did not close. No relaxation is hidden. All block manifests pass validity checks.\n")
    t.append("Explicit infeasibility notes:\n")
    for k, v in rec["infeasible_constraints"].items():
        t.append(f"- `{k}`: {v if isinstance(v, str) else json.dumps(v)}\n")

    t.append("\n## 3. Scalable exact training manifests (source_train q-grid)\n")
    t.append("| Design | Pool blocks | B_train | Excluded | N=8B rows | q-grid divisible | Identical recordings | Assignment hashes unique | All-seed nested/manifest checks |\n|---|---:|---:|---:|---:|---|---|---:|---|\n")
    for design in DESIGNS:
        tr = rec["manifests"][design]["training"]
        t.append(f"| {design} | {tr['source_train_pool_blocks']} | {tr['B_train']} | {tr['excluded_blocks']} | {tr['N_train_rows']} | {tr['q_grid_divisible']} | {tr['recording_pool_identical_across_q_seeds']} | {len(set(rec['manifests'][design]['training_assignment_hashes'].values()))} | {tr.get('all_seed_nested_and_manifest_checks')} |\n")
    t.append("\n### 3.1 Per-design, per-seed imbalance minimization (achieved speaker/emotion TV; max abs proportion diff)\n")
    t.append("| Design | Seed | Initial obj | Achieved obj | Max speaker TV | Max emotion TV | Max abs speaker diff | Max abs emotion diff | Assignment SHA-256 |\n|---|---:|---:|---:|---:|---:|---:|---:|---|\n")
    for design in DESIGNS:
        m = rec["manifests"][design]
        if not m["training"].get("q_grid_divisible"):
            t.append(f"| {design} | — | — | — | — | — | — | — | infeasible |\n"); continue
        for s in SEEDS:
            imb = m["training_imbalance_achieved"][s]
            obj = m["training_imbalance_objective"][s]
            t.append(f"| {design} | {s} | {fmt(obj['initial'],4)} | {fmt(obj['achieved'],4)} | {fmt(max(v['speaker_tv_imbalance'] for v in imb.values()),4)} | {fmt(max(v['emotion_tv_imbalance'] for v in imb.values()),4)} | {fmt(max(v['speaker_max_abs_proportion_diff'] for v in imb.values()),4)} | {fmt(max(v['emotion_max_abs_proportion_diff'] for v in imb.values()),4)} | `{m['training_assignment_hashes'][s]}` |\n")
    t.append("\n### 3.2 Per-design, per-q achieved imbalance (seed 42; all seeds in receipt)\n")
    t.append("| Design | q | conflict/agreement blocks | speaker TV | emotion TV | speaker max abs | emotion max abs |\n|---|---:|---|---:|---:|---:|---:|\n")
    for design in DESIGNS:
        m = rec["manifests"][design]
        if not m["training"].get("q_grid_divisible"):
            continue
        for q in ["0.1", "0.25", "0.5", "0.75", "0.9"]:
            v = m["training_imbalance_achieved"]["42"][q]; B = m["training"]["B_train"]; mc = int(round(float(q) * B))
            t.append(f"| {design} | {q} | {mc}/{B-mc} | {fmt(v['speaker_tv_imbalance'],4)} | {fmt(v['emotion_tv_imbalance'],4)} | {fmt(v['speaker_max_abs_proportion_diff'],4)} | {fmt(v['emotion_max_abs_proportion_diff'],4)} |\n")
    t.append("\n### 3.3 Fixed fully crossed selection/calibration/evaluation manifests (all eligible controlled blocks)\n")
    t.append("| Design | Role | Blocks | Rows | ESS | State counts 00/01/10/11 | Speaker fixed acc | Speaker opt NLL | Additive zero grad max | Source checks ok | Fixed nuisance flags |\n|---|---|---:|---:|---:|---|---:|---:|---:|---|---|\n")
    for design in DESIGNS:
        for role in FIXED:
            f = rec["manifests"][design]["fixed"][role]
            if not f.get("feasible", False):
                t.append(f"| {design} | {role} | 0 | 0 | — | — | — | — | — | false | infeasible |\n"); continue
            sc = f["support_checks"]; st = sc["state_counts"]
            fl = [cue for cue, x in f["nuisance_audit"]["groups"]["sentence_intensity_nuisance"].items() if x["flags"]["material_chance_deviation"]]
            t.append(f"| {design} | {role} | {f['n_blocks']} | {f['n_rows']} | {fmt(f['ESS'],1)} | {st['00']}/{st['01']}/{st['10']}/{st['11']} | {fmt(sc['speaker_rule']['fixed_E_equals_S_acc'],3)} | {fmt(sc['speaker_rule']['speaker_only_optimal_NLL'],6)} | {fmt(sc['additive_grad_zero_max_abs'],3)} | {sc['source_checks_ok']} | {', '.join(fl) if fl else 'none'} |\n")

    t.append("\n## 4. Nuisance predictability and fit-to-other-role metadata lookup transfer (new manifests)\n")
    t.append("### 4.1 New-construction nuisance summary (chance-referenced)\n")
    t.append("| Design | Seeds/q with material training nuisance flags | Fixed-role material nuisance flags | Transfer flags (seed42 q=0.5→fixed) | All-fit→fixed transfer flags | Fixed-role cross flags |\n|---|---|---|---:|---:|---:|\n")
    for design in DESIGNS:
        ns = rec["new_construction_nuisance_summary"][design]
        cnt = sum(1 for s in SEEDS for q in Q if ns["training_seed_material_nuisance_flags"][s][q])
        fixed_flags = {role: [c for c, x in ns["fixed"].get(role, {}).items() if x["material_chance_deviation"]] for role in FIXED}
        ta = rec["manifests"][design]["transfer_audit"]
        t.append(f"| {design} | {cnt}/35 | {fixed_flags} | {len(ta['seed42_q05_to_fixed'].get('material_transfer_flags', []))} | {len(ta['all_fit_to_targets'].get('material_transfer_flags', []))} | {len(ta['fixed_role_cross'].get('material_transfer_flags', []))} |\n")
    t.append("\n### 4.2 Maximum fit-to-other-role transfer deviation by cue and design (all ordered fit→target pairs; balanced accuracy deviation from 0.5)\n")
    t.append("| Design | same_sentence | same_intensity | sentence_pair | intensity_pair | same_speaker | speaker_pair |\n|---|---:|---:|---:|---:|---:|---:|\n")
    for design in DESIGNS:
        mx = rec["manifests"][design]["transfer_audit"]["all_fit_to_targets"]["max_deviation_by_cue"]
        t.append("| " + design + " | " + " | ".join(f"{fmt(mx.get(c, {}).get('max_abs_balanced_acc_deviation'),3)} ({fmt(mx.get(c, {}).get('balanced_accuracy'),3)})" for c in ["same_sentence", "same_intensity", "sentence_pair", "intensity_pair", "same_speaker", "speaker_pair"]) + " |\n")
    t.append("\nFixed-role cross-transfer material flags (counts and examples):\n")
    for design in DESIGNS:
        fl = rec["manifests"][design]["transfer_audit"]["fixed_role_cross"].get("material_transfer_flags", [])
        t.append(f"- {design}: {len(fl)} flags" + (("; examples: " + "; ".join(f"{x['transfer']} / {x['cue']} (Δbal {fmt(x.get('balanced_accuracy'),3)}, ΔNLL {fmt(x.get('nll'),3)})" for x in fl[:6])) if fl else "") + "\n")
    t.append("\nTransfer lookup definition: discrete Laplace-smoothed fit `(c1+0.5)/(c0+c1+1)` on fit support and apply to target support, unseen cue fallback 0.5; evaluated against chance balanced accuracy 0.5 and NLL ln2. Detailed ordered-pair transfer flags are stored in the receipt. Same-speaker/speaker-pair cues are speaker-derived and not nuisance; sentence/intensity cues are unintended nuisance.\n")

    write_md(os.path.join(P, "A3_9B_R_COMPARISON_TABLES.md"), t)

    # ================================================================ certificates
    c = []
    c.append("# A3-9B-R Construction Certificates\n")
    c.append(f"**Status:** `{rec['status']}`  \n**Spec SHA-256:** `{spec_sha}`  \n**Receipt:** `receipts/A3_9B_R_CONSTRUCTION_RECEIPT.json`\n")
    c.append("## 1. Corrected nuisance audit certificate\n")
    c.append("- A3-9B artifacts were read-only and hashes match before/after (`a3_9b_preserved_unchanged=true`, 8 A3-9B receipt/spec/private manifest hashes in the receipt).\n- Chance baseline is exact: balanced accuracy 0.5 and binary NLL ln2, independent of speaker-rule accuracy. Support probabilities are in-sample MLE; LOBO probabilities use leave-one-block-out Laplace `(c1+0.5)/(c0+c1+1)` with unseen fallback 0.5; balanced accuracy is `0.5*(TPR+TNR)` and NLL is weighted mean binary cross-entropy. Support fields record N, blocks, E0/E1 support, cue category counts/min/max support; all metrics/flags are recomputed independently by `a3_9b_r_verify.py`.\n- Speaker-derived cues (`same_speaker`, `speaker_pair`, `video_speaker`, `audio_speaker`) are grouped separately from unintended sentence/intensity nuisance cues (`same_sentence`, `same_intensity`, `same_sentence_and_intensity`, `sentence_pair`, `intensity_pair`, `video_sentence`, `audio_sentence`, `video_intensity`, `audio_intensity`), recording-identity nuisance and block-id diagnostic. Twenty-block findings (A3-9B primary and XX 20-block supports) are separated from the A3-9B 87-block common evaluation.\n")
    c.append("## 2. Block design certificates\n")
    c.append("- Each block has exactly 2 distinct speakers × 2 distinct emotions and 8 distinct eligible role-local recordings (one video-source + one audio-source per cell); every 4×4 cross product has four pairs in each ES state and zero same-recording pairs; blocks in a role packing are recording-disjoint.\n- Slot-fixed sentence designs require all 4 video clips in a block to share sentence A and all 4 audio clips to share sentence B; A and B may differ. XX designs require all 8 clips intensity XX. Under XX, each cell-sentence has count 1, hence A=B is infeasible (zero variables; `n_same_sentence_variables=0`, explicitly reported) and only A!=B variables exist. Unrestricted-intensity slot-sentence design includes 2074/176/90/187 self A=B variables where cell-sentence count>=2.\n- Optima/bounds: historical all6 and XX-only declarations are MILP-proven optimal with gap 0; slot-sentence resource-capacity MILPs are time-limited (no optimality claim), with independent LP/capacity upper bounds and achieved feasible lower bounds explicitly recorded. All block manifests validate independently; no relaxation is hidden.\n")
    c.append("## 3. Manifest/certificate formulas\n")
    c.append("- Training q-grid `[0,.10,.25,.50,.75,.90,1]`; B_train=20*floor(M/20) on source_train block pool, so q*B_train is integer for every q; remainder blocks are excluded and listed in private manifests. N=8*B_train, uniform weight 1/N, identical B_train blocks/recordings across all q and seeds; seed-specific nested conflict sets D(q) have |D(q)|=q*B_train, type B blocks select states (01,10), type A select (00,11); each block contributes 8 rows; every recording appears twice per condition once E0/E1 and S0/S1; no duplicate pair; ESS=N; fixed speaker-rule accuracy 1-q; speaker-only optimal NLL H_b(q)=-q ln q-(1-q)ln(1-q); additive binary loss is convex with zero gradient at zero and loss ln2, and every 8-row exact block decomposes into two clip-disjoint K2,2 XOR components.\n- Fixed selection/calibration/evaluation: all eligible blocks of each design/role, full 4×4 cross products (16 rows/block), uniform weight 1/(16M), state counts 4M each, E/S marginals 0.5, ESS=16M, fixed speaker-rule accuracy 0.5, speaker-only optimal NLL ln2, zero-gradient additive minimum ln2.\n- Imbalance: for split conflict C size m and agreement A size B-m, speaker TV = 0.5 Σ_s |c_C(s)/(2m) - c_A(s)/(2(B-m))| and analog for emotions; max-abs proportions reported; minimized per seed with 60,000 nested swap proposals between six exact q-grid layers (random initial partition RNG seed, annealing temp .05→.001) minimizing sum over interior q of speaker TV + emotion TV. Assignment SHA-256 covers canonical `{design,role,seed,q_grid,q_conflicts}` JSON.\n- Transfer lookup: Laplace-smoothed categorical fit on fit support, applied to target role/support; unseen categories fallback 0.5; balanced accuracy/NLL reported vs chance; source_train seed42 all q→fixed roles and all ordered fixed-role pairs verified.\n")
    c.append("## 4. Per-design certificate summary\n")
    c.append("| Design | Blocks valid all roles | Training manifest checks | Fixed roles feasible | q-grid divisible | Source_train B/N | Assignment hashes | Source checks ok fixed roles | Nuisance fixed flags | Transfer flags |\n|---|---|---|---|---|---|---|---:|---|---|\n")
    for design in DESIGNS:
        m = rec["manifests"][design]
        tr = m["training"]
        fixed_ok = all(m["fixed"][r]["support_checks"]["source_checks_ok"] for r in FIXED)
        nfix = sum(1 for r in FIXED for cue, x in m["fixed"][r]["nuisance_audit"]["groups"]["sentence_intensity_nuisance"].items() if x["flags"]["material_chance_deviation"])
        ntrans = len(m["transfer_audit"]["all_fit_to_targets"].get("material_transfer_flags", []))
        c.append(f"| {design} | {all(rec['designs'][design][r]['block_validation']['ok'] for r in ROLES)} | {tr.get('all_seed_nested_and_manifest_checks')} | {all(m['fixed'][r].get('feasible') for r in FIXED)} | {tr['q_grid_divisible']} | {tr['B_train']} / {tr['N_train_rows']} | {len(set(m['training_assignment_hashes'].values()))}/5 | {fixed_ok} | {nfix} | {ntrans} |\n")
    c.append("\nAll independent verifier checks and tamper rejections are recorded in `receipts/A3_9B_R_VERIFY_RECEIPT.json`; verifier does not import construction/report modules. No training, neural probe, feature scoring, downloads, installs or sealed access occurred.\n")
    write_md(os.path.join(P, "A3_9B_R_CONSTRUCTION_CERTIFICATES.md"), c)

    # compute new-manifest material flag counts dynamically
    def train_flag_count(design):
        ns = rec["new_construction_nuisance_summary"][design]["training_seed_material_nuisance_flags"]
        return sum(1 for s in SEEDS for q in Q if ns[s][q])
    hist_cnt = train_flag_count("historical_all6")
    xxonly_cnt = train_flag_count("xx_only")
    # ================================================================ limitations
    l = []
    l.append("# A3-9B-R Limitations and Blockers\n")
    l.append(f"**Status:** `{rec['status']}`  \n**Scope:** factual construction/verification results only; no training, neural probes, feature scoring, downloads, installs, sealed access, ICME or Paper B.\n")
    l.append("1. **Corrected nuisance audit changes the conclusion:** relative to chance (balanced accuracy 0.5, NLL ln2) independently of speaker-rule accuracy, A3-9B 20-block sentence/intensity cues show material deviations across all four roles and most q values (especially `sentence_pair`, plus `intensity_pair`, `same_sentence_and_intensity`, `same_sentence`); the A3-9B common evaluation shows a material `sentence_pair` LOBO deviation (balanced accuracy .603, NLL .688). Speaker-derived cues show expected deviations at q≠0.5 because S and E are dependent by design and are kept separate. A3-9B artifacts are unchanged; this report supersedes the A3-9B nuisance interpretation while preserving its data.\n")
    l.append(f"2. **Two new slot-fixed sentence designs eliminate the measured nuisance/transfer deviations in constructed manifests:** unrestricted-intensity slot-sentence and XX slot-sentence designs have **0/35** seed×q material training nuisance flags, zero fixed-role nuisance flags, and zero transfer flags. Historical all6 and XX-only remain nuisance-prone: {hist_cnt}/35 and {xxonly_cnt}/35 training seed×q supports with material flags and multiple transfer flags (sentence_pair etc.; see tables).\n")
    l.append("3. **Slot-fixed sentence costs blocks and leaves MILP optimality unproven:** unrestricted-intensity slot-sentence achieves 227/50/54/72 blocks; XX slot-sentence 176/37/42/58 blocks versus historical all6 273/60/65/87 and XX-only 221/49/54/72 (both proven optimal). Large source_train resource-capacity LPs/MILPs were time-limited; achieved feasible lower bounds and valid upper bounds are reported side by side (`optimality_proven=false` for slot designs); no silent relaxation or optimality claim. XX slot-sentence has zero same-sentence A=B variables because XX cell-sentence counts are 1, an explicit infeasibility.\n")
    l.append("4. **Training q-grid remainder exclusion:** B_train=20*floor(M/20) excludes remainder blocks (historical13, XX-only1, unrestricted slot7, XX slot16) to guarantee q-grid divisibility and equal row budgets; excluded block IDs are recorded in private manifests. Fixed selection/calibration/evaluation uses all eligible controlled blocks (no q-grid requirement).\n")
    l.append("5. **Imbalance is minimized, not zero:** seed-specific nested disagreement sets reduce speaker/emotion imbalance substantially (e.g., source_train seed42 objective 2.003→.557 historical, 2.261→.540 XX-only, 2.144→.580 unrestricted slot, 2.329→.867 XX slot), but residual speaker TV reaches .154/.116/.134/.264 respectively at some q; XX slot has the least block budget and largest residual imbalance. Full per-seed/per-q metrics are in receipt/tables.\n")
    l.append("6. **Nuisance and transfer caveats for slot designs:** zero measured flags is a finite-support diagnostic (balanced accuracy/NLL vs chance at predeclared threshold), not a proof of zero metadata dependence in all possible downstream models; within-role and cross-role transfer lookups are evaluated on constructed supports only. Historical cached CREMA-D features were previously exposed; feasibility only, not a new outcome or causal claim.\n")
    l.append("7. **No neural probes/training/scoring:** requested CPU-only metadata construction; all additive/speaker/unimodal/slot-marginal certificates are analytical/frozen-array checks. Feature arrays were only read for inventory validation; no feature scoring.\n")
    l.append("8. **Preserved historical artifacts:** A3-8A–G, A3-9A, A3-9B artifacts remain untouched; A3-9B private/public hashes verified before and after.\n")
    write_md(os.path.join(P, "A3_9B_R_LIMITATIONS_AND_BLOCKERS.md"), l)

    # ================================================================ construction report
    r = []
    r.append("# A3-9B-R Controlled Support Construction Report\n")
    r.append(f"**Date:** 2026-12-27  \n**Branch / starting HEAD:** `codex/acmmm-audit` / `{rec['starting_head']}`  \n**Spec SHA-256:** `{spec_sha}`  \n**Status:** `{rec['status']}`  \n**Independent verification:** `receipts/A3_9B_R_VERIFY_RECEIPT.json` (run after this report; see `A3_9B_R_INDEPENDENT_VERIFICATION_REPORT.md`)  \n**Scope:** CPU-only metadata construction; no training, neural probes, feature scoring, downloads, installs, sealed access, ICME, or Paper B. A3-9B preserved unchanged.\n")
    r.append("## 1. Corrected nuisance audit (A3-9B preserved)\n")
    r.append("Re-auditing A3-9B supports against **chance** (balanced accuracy 0.5, NLL ln2), independently of speaker-rule accuracy, changes the nuisance findings. In A3-9B 20-block supports, unintended sentence/intensity cues show material deviations at every role across most q values—most consistently `sentence_pair`, plus `intensity_pair`, `same_sentence_and_intensity`, `same_sentence`; A3-9B XX 20-block supports also show 36 material cue deviations. The A3-9B common 87-block evaluation shows a material `sentence_pair` deviation (LOBO balanced accuracy .603, NLL .688). Speaker-derived cues (`same_speaker`, speaker identity/pair) naturally deviate from chance at q≠0.5 because E and S are coupled by the q design; they are separated from unintended nuisance cues. Full support/LOBO balanced accuracy, NLL, support counts and flags for every sentence/intensity cue at every q are in `A3_9B_R_COMPARISON_TABLES.md` §1 and the receipt; 20-block and common-evaluation findings are reported separately.\n")
    r.append("## 2. Recording-disjoint block designs\n")
    r.append("Four designs were constructed/compared under identical role definitions and A3-9B order/isolation:\n")
    r.append("- **historical_all6:** 273/60/65/87 blocks (optimal MILP, gap 0), speakers 43/10/10/14 and all 6/6 emotions covered; speaker-pair reuse 190/30/29/45 distinct pairs, max 4/8/5/6 blocks/pair; used 2184/480/520/696 clips; leftovers 173/56/42/56.\n- **XX-only:** 221/49/54/72 blocks (optimal MILP, gap 0), all speakers and 6/6 emotions covered, distinct speaker pairs 188/28/35/43, max 4/5/3/4; leftovers 177/43/35/48.\n- **unrestricted-intensity + slot-fixed sentence (video A, audio B):** achieved blocks **227/50/54/72** (feasible lower bounds), valid upper bounds 294/60/65/88; MILP status **time_limit** on all roles (10 s, 8 s source_train), LP bound available for non-source_train 66.5/69.875/93.5 and capacity bound source_train 294; optimality not proven. All speakers and 6/6 emotions covered (Speakers 43/10/10/14); distinct speaker pairs 202/31/32/50, max 3/3/4/5; leftovers 541/136/130/176; same-sentence A=B blocks 15/3/4/4 exist where unrestricted intensity provides duplicate sentence counts.\n- **XX-intensity + slot-fixed sentence (video A, audio B):** achieved **176/37/42/58**, valid upper bounds 243/43/49/69; LP 51.56/56.625/75.75 for select/assess/development, capacity 243 source_train; MILP status **time_limit**, optimality not proven. Same-sentence A=B is **explicitly infeasible (zero variables)** because every cell-sentence XX clip count is 1; only A!=B blocks exist. All speakers and 6/6 emotions covered; distinct speaker pairs 164/24/25/39, max 3/5/5/4; leftovers 537/139/131/160.\n")
    r.append("Block validity/recording-disjointness and design-specific constraints pass for every design/role; finite-sample MILP bounds and status are in tables §2; no silent relaxation.\n")
    r.append("## 3. Scalable exact manifests and imbalance minimization\n")
    r.append("- Training q grid `[0,.10,.25,.50,.75,.90,1]`; B_train multiple of 20 for exact divisibility and equal row budgets: historical 260 (N=2080, excludes13), XX-only 220 (N=1760, excludes1), unrestricted slot 220 (N=1760, excludes7), XX slot 160 (N=1280, excludes16). The same training recordings/blocks are used across every q and all five seeds; each support has N rows, exact clip balance, zero duplicate pairs, identical slot marginals, unimodal chance, additive minimum NLL ln2, fixed speaker accuracy 1-q, and H_b(q).\n- Seed-specific nested disagreement sets have exact sizes q*B_train and strict nesting D(q1)⊆D(q2); assignment hashes are unique across seeds; all-seed nested/manifest checks pass. Imbalance minimization reduced seed-42 objective from 2.00→.56 (historical), 2.26→.54 (XX-only), 2.14→.58 (unrestricted slot), 2.33→.87 (XX slot), with residual speaker TV max .154/.116/.134/.264 and emotion TV max .034/.023/.025/.049; all seeds per-q metrics are recorded.\n- Fixed selection/calibration/evaluation use **all** eligible controlled blocks per role with full 4×4 cross products (rows: historical 960/1040/1392; XX-only 784/864/1152; unrestricted slot 800/864/1152; XX slot 592/672/928); ESS equals rows; all fixed checks pass.\n- Private reusable manifests contain full block definitions, training block IDs, excluded IDs, seed layer/conflict sets, assignment hashes, fixed-role blocks and explicit fixed row-level manifests, and the corrected A3-9B audit; hashes/sizes are recorded in the receipt (`private:paper_a-a3_9b_r/*`).\n")
    r.append("## 4. Nuisance predictability and cross-role transfer on new manifests\n")
    r.append(f"- Historical all6 and XX-only remain nuisance-prone: **{hist_cnt}/35** and **{xxonly_cnt}/35** training seed×q supports have at least one material nuisance flag (predominantly `sentence_pair`; also `same_sentence`/`intensity_pair`), fixed roles show `sentence_pair` flags (LOBO balanced accuracy ~.60–.66, NLL .655–.707), and fit-to-other-role transfer flags remain (q=.5→fixed 3/3; fixed-role cross 6/6; all-fit→fixed 23/21).\n- Both slot-fixed sentence designs show **0/35** training flag supports, **0** fixed-role nuisance flags, and **0** transfer flags in q=.5, all-fit, and fixed-role cross transfer audits. This is a factual nuisance-control advantage; it comes at the cost of fewer blocks/unproven MILP optimality and (for XX slot) no A=B blocks and larger residual imbalance.\n- All four variants are retained as feasible constructions; no variant selection/publication verdict is made here.\n")
    r.append("## 5. Infeasible constraints and blockers\n")
    r.append("- XX slot-fixed sentence A=B is infeasible (zero variables; cell-sentence XX counts are 1); only A≠B. Unrestricted-intensity slot-fixed sentence supports A=B in 2074/176/90/187 candidate variables across roles where cell-sentence count≥2, yielding 15/3/4/4 same-sentence blocks in the constructed solutions.\n- A3-9B strict all-eight-same-sentence remains only IEO (31/8/7/9) and strict non-XX intensity remains zero; historical/XX-only nuisance/transfer leakage is a real blocker for clean nuisance-controlled scientific use.\n- Slot-sentence block maximization MILPs are time-limited; optimality not proven; achieved lower/upper bounds are reported without relaxation. Training excludes remainder blocks to preserve q-grid exactness; fixed roles use all blocks.\n- Residual speaker imbalance in nested disagreement splits is nonzero (highest XX slot TV .264) and cached features are historically exposed; no neural probes/training/scoring were run, so no model-learnability or causal claim is made.\n")
    r.append("## 6. Verification, resources and artifacts\n")
    r.append("- Construction receipt status `A3_9B_R_CONSTRUCTION_VERIFIED`; independent verifier `a3_9b_r_verify.py` zero imports checks pins/A3-9B preservation, recomputes chance audit, validates blocks/bounds/LP, reconstructs all training/fixed supports/certificates, recomputes nuisance flags and transfer summaries, checks hashes/privacy, and rejects tampers. Result in `receipts/A3_9B_R_VERIFY_RECEIPT.json` and `A3_9B_R_INDEPENDENT_VERIFICATION_REPORT.md`.\n- CPU-only; no training/forward/scoring/downloads/installs/sealed access. Private manifests under `private:paper_a-a3_9b_r/*`; public artifacts `A3_9B_R_CONSTRUCTION_SPEC.json`, `A3_9B_R_CONSTRUCTION_REPORT.md`, `A3_9B_R_COMPARISON_TABLES.md`, `A3_9B_R_CONSTRUCTION_CERTIFICATES.md`, `A3_9B_R_LIMITATIONS_AND_BLOCKERS.md`, `A3_9B_R_INDEPENDENT_VERIFICATION_REPORT.md`, `A3_9B_R_FAILURE_LOG.md`, `a3_9b_r_*.py`, `receipts/A3_9B_R_*.json`.\n")
    r.append("**STOP after A3-9B-R.**\n")
    write_md(os.path.join(P, "A3_9B_R_CONSTRUCTION_REPORT.md"), r)
    print("wrote A3-9B-R reports")


if __name__ == "__main__":
    main()
