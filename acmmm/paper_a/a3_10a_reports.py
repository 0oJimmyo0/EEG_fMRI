"""Generate A3-10A public reports from verified receipts (read-only over receipts/CSVs)."""
from __future__ import annotations

import csv
import json
import os

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")


def load(name):
    return json.load(open(os.path.join(R, name)))


def main():
    const = load("A3_10A_CONSTRUCTION_RECEIPT.json")
    synth = load("A3_10A_SYNTHETIC_RECEIPT.json")
    ver = load("A3_10A_VERIFY_RECEIPT.json")
    freeze = load("A3_10A_FREEZE_RECEIPT.json")
    item1 = const["item1_complementary_block_audit"]
    inv = const["inventory_summary"]
    cond_recs = const["certificate_summary"]["condition_records"]
    cert_checks = const["certificate_summary"]
    sched = const["schedule_checks"]
    bound = const["certificate_summary"]["bound_audit"]
    cross_k = const["certificate_summary"]["cross_k_identity"]
    synth_checks = synth["checks"]
    ver_checks = ver["checks"]

    # Main construction/feasibility report
    lines = []
    lines.append("# A3-10A Matched Abstract Supervision and Concrete Support Diversity — Construction and Feasibility Report\n\n")
    lines.append("**Date:** 2026-12-28  \n")
    lines.append(f"**Starting HEAD:** `{const['starting_head']}`  \n")
    lines.append(f"**Protocol SHA-256:** `{const['protocol_sha256']}`  \n")
    lines.append(f"**Status:** `{const['status']}`; synthetic `{synth['status']}`; independent verification `{ver['status']}`  \n")
    lines.append("**Scope:** CPU-only, outcome-blind feasibility and construction; no model training, new outcome scoring, downloads, installs, backbone extraction, sealed access, or historical modification. CoMM pin `f1fc87f889892ac6d61ee31659e0f1c46c249d58`; seeds `[42,1027,3407,67,666]`.\n\n")
    lines.append("## 1. Complementary q0/q1 block audit (Item 1)\n")
    lines.append(f"- Audited `{item1['n_blocks']}` blocks / `{item1['n_rows_per_endpoint_support']}` rows per endpoint support. Per-block complementary image sets identical: `{item1['per_block_complementary_image_sets_identical']}`; feature/attribute identity identical: `{item1['per_block_feature_and_attribute_identity_identical']}`; `1700/1700` blocks pass.\n")
    lines.append(f"- Unique images per support: `{item1['n_unique_images_per_support']}`, multiplicity histogram `{item1['image_multiplicity_histogram_per_support']}`; unique feature indices `{item1['n_unique_feature_indices']}`; slot color/texture/render marginal max abs differences `{item1['slot_color_texture_render_marginal_max_abs_diff']}`.\n")
    lines.append(f"- q0/q1 weights elementwise identical: `{item1['weights_identical_q0_q1_elementwise']}`; shape-equal formula/sum: `{item1['weights_formula_shape_equal']}` (`weights_sum_q0={item1['weights_sum_q0']:.16f}`); inventory shape counts `{item1['shape_counts_inventory']}`.\n")
    lines.append(f"- Ordered-pair overlap q0 vs q1: `{item1['ordered_pair_overlap_q0_q1']}` (both supports share the identical 8 images per block but complementary pairings/ordered rows are disjoint); unique ordered pairs `{item1['unique_ordered_pairs_q0']}/{item1['unique_ordered_pairs_q1']}`.\n")
    lines.append(f"- State/orientation/block structure: `{item1['block_state_and_orientation_structure_ok']}`; target marginals 0.5: `{item1['target_marginals_0p5']}`; slot balance: `{item1['slot_balance_ok']}`.\n")
    lines.append(f"- Roles/preprocessing/trainer: fixed-role image disjoint from fit `{item1['fixed_roles_image_disjoint_from_fit']}`, pairwise disjoint `{item1['fixed_roles_pairwise_image_disjoint']}`, feature disjoint from fit `{item1['fixed_roles_feature_disjoint_from_fit']}`; standardization matches A3-9E freeze `{item1['standardization']['matches_a3_9e_freeze']}` and exact recompute `{item1['standardization']['recompute_mu_sd_exact']}` (`mu/sd max diff 0.0`, `n=13600`); trainer static checks all true `{all(v for k,v in item1['trainer_static_inspection'].items() if isinstance(v,bool))}` (AdamW lr 0.001 wd 1e-4 batch 256, weighted CE, per-batch weight mean normalization, shared generator seed+100003).\n")
    lines.append(f"- Item 1 status: `{item1['item1_verified']}` (errors `{item1['errors']}`).\n\n")
    lines.append("## 2. Nested outcome-blind inventories (Item 2)\n")
    lines.append(f"- `{inv['n_streams']}` streams (5 seeds × 2 directions × 3 assignments), `{inv['n_unique_inventory_hashes']}` unique inventory hashes; nested `S1 ⊂ S10 ⊂ S170`; paired across targets C/T (same selection/rows/weights; only target label differs).\n")
    lines.append("- k10/k170 balance: exact `1 block/shape` and `2 color/texture endpoint incidences` for k10; exact `17 blocks/shape` and `34 color/texture endpoint incidences` for k170; marginal TV = `0` for shape, color, texture in all 30 streams (certified by MILP optimal solutions using only block attributes).\n")
    lines.append(f"- k1 residual (single block unavoidable): per-stream shape TV `{inv['k1_residual']['per_stream_shape_tv']}`, color TV `{inv['k1_residual']['per_stream_color_tv']}`, texture TV `{inv['k1_residual']['per_stream_texture_tv']}`; aggregate shape counts across 30 streams `{inv['k1_residual']['aggregate_s1_shape_counts']}` (each shape 3 = balanced globally); aggregate color incidence counts `{inv['k1_residual']['aggregate_s1_color_incidence_counts']}`; aggregate texture incidence counts `{inv['k1_residual']['aggregate_s1_texture_incidence_counts']}` (residual color/texture aggregate imbalance reported).\n")
    lines.append(f"- Historical A3-9F 170-block base sets preserved separately; independent verifier found `{ver['historical_a3_9f_base170_shape_balance']['n_balanced_17_per_shape_out_of_10']}/10` seed-direction historical base sets have exactly 17 blocks per shape (8/10 are not shape-balanced). New inventories therefore cannot preserve historical pools while achieving shape-balanced k170; both sets are retained separately and the protocol change is documented.\n\n")
    lines.append("## 3. Deterministic two-stream schedules and realized masses (Item 3)\n")
    lines.append("- Per epoch: `27,200` background row presentations and `2,720` distinguishing presentations; `170` updates × (`160` background + `16` distinguishing rows). Distinguishing blocks per update carry their complete 16-row complementary endpoint support; update counts per block 170/17/1 for k=1/10/170, so each distinguishing row repeats `r=170/17/1` times per epoch. Background uses a fixed 170×10 block grouping (162 updates one block per shape; 5 omit shape 9 and duplicate an eight-171-shape block; 3 omit shape 4 and duplicate an eight-171-shape block).\n")
    lines.append("- Loss: per update `L=(1-alpha)*background_loss+alpha*distinguishing_loss` with stream-local weighted means over the 160-row background sub-batch and 16-row distinguishing sub-batch; no cross-stream minibatch weight normalization. Effective epoch stream masses equal `1-alpha` (background) and `alpha` (distinguishing); synthetic stream mass max error `{:.3e}`, constant-loss max error `{:.3e}`.\n".format(synth["max_stream_mass_error"], synth["max_constant_mass_error"]))
    lines.append(f"- Background group global-weight sums: min `{inv['background_groups']['W_group_min']:.12f}`, max `{inv['background_groups']['W_group_max']:.12f}`, mean `{inv['background_groups']['W_group_mean']:.12f}`, target `1/170={inv['background_groups']['target_1_over_170']:.12f}`. Under stream-local weighted-mean normalization this leaves exact per-shape background loss-mass residual: max abs deviation from `(1-alpha)*0.1`: alpha .01 `{inv['background_shape_mass_residuals']['0.01']['max_abs_deviation_from_shape_equal']:.3e}`, alpha .10 `{inv['background_shape_mass_residuals']['0.1']['max_abs_deviation_from_shape_equal']:.3e}`.\n")
    lines.append("- Combined per-shape loss mass: k10/k170 equal `0.1` per shape up to the background minibatch residual above; k1 residual equals the concentrated `alpha` distinguishing mass (`max deviation from 0.1` approx `0.9*alpha`: alpha .01 `0.009002`, alpha .10 `0.09002` in condition records).\n")
    lines.append(f"- Schedule structural checks: all 90 stream×k schedules counts/states/repeats `{sched['all_90_schedules_counts_states_repeats_ok']}`; background unique ordered rows `{sched['background_rows_unique_27200']}`; distinguishing unique ordered rows range `{sched['distinguishing_unique_rows_range']}`; zero background/distinguishing ordered-row overlap `{sched['distinguishing_unique_ordered_rows_and_zero_bg_overlap']}`; train/eval separation `{sched['train_eval_separation']}`.\n")
    lines.append("- Image exposure per epoch: background each of 13,600 images appears `4` slot exposures (2 slot1 + 2 slot2); distinguishing unique images `8k` (`8/80/1360` images for k=1/10/170) each appears `4r` slot exposures (`680/68/4`); total distinguishing presentations fixed at 2,720. Slot balance per block/support is exact (2 slot1 + 2 slot2 per image); orientation/state balance exact (8/8 per update/block).\n\n")
    lines.append("## 4. Certificates across k (Item 4)\n")
    lines.append("All 12 direction×alpha×k condition records were enumerated over all 30 streams; max weighted `P(C,T)` deviation from analytic formula `{:.3e}`; max across-k deviation `{:.3e}`.\n".format(cert_checks["max_p_state_diff_analytic_all_conditions_streams"], max(v["max_abs_p_diff_across_k_streams"] for v in cross_k.values())))
    lines.append("| direction | alpha | P(C,T)=(00,01,10,11) | q_conflict | C=T acc / C!=T acc / opt alt acc / opt alt NLL | zero-risk version space C / T | unimodal/additive bound |\n|---|---:|---|---:|---|---|---|\n")
    for rec in cond_recs:
        if rec["k"] != 1:
            continue
        p = rec["weighted_p_states"]
        alt = rec["alternative_rule_metrics"]
        lines.append(f"| {rec['direction']} | {rec['alpha']:.2f} | ({p['00']:.4f},{p['01']:.4f},{p['10']:.4f},{p['11']:.4f}) | {rec['weighted_q_conflict']:.4f} | {alt['rule_C_eq_T_accuracy']:.4f} / {alt['rule_C_eq_notT_accuracy']:.4f} / {alt['optimal_deterministic_alternative_accuracy']:.4f} / {alt['optimal_alternative_nll_Hb_q']:.6f} | {rec['zero_risk_C_rules']} / {rec['zero_risk_T_rules']} | ln2={rec['unimodal_bound_nll_ln2']:.6f} / ln2={rec['additive_bound_nll_ln2']:.6f} |\n")
    lines.append("\n- Target prevalences are exactly 0.5 for both C and T; alternative NLL equals conditional entropy/H_b(q) exactly (`formula diff 0.0`); zero-risk intended-rule version space is singleton `{0011}` for C and `{0101}` for T, empty jointly; all 16 deterministic Boolean-rule risks are recorded in `A3_10A_BOOLEAN_RISKS.csv` and identical across k (`0.0` difference across k/streams).\n")
    lines.append(f"- Unimodal/additive bounds: structural condition all blocks/endpoints orientation-symmetric and per-image-slot label-weight balanced `{bound['all_blocks_both_endpoints_orientation_symmetry_and_slot_balance']}`, errors `{bound['errors_count']}`, max slot weight imbalance `{bound['max_image_slot_label_weight_imbalance']:.3e}`, max reverse-orientation weight diff `{bound['max_reverse_orientation_weight_diff']:.3e}`; zero-score weighted NLL equals `ln2` in all conditions/streams; bounds mathematically valid and exact for both targets.\n")
    lines.append("- Fixed selection/calibration/evaluation roles and A3-9E standardization are byte-identical unchanged; independent verifier recomputed standardization and role isolation; train images disjoint from fixed roles; fixed evaluation role untouched.\n\n")
    lines.append("## 5. Synthetic batching verification\n")
    lines.append("Deterministic synthetic z/y and fixed parameter vector only; no real outcomes/model fitting. Checks: " + ", ".join(f"`{k}={v}`" for k, v in synth_checks.items()) + ". Max constant mass error `{:.3e}`, max stream mass error `{:.3e}`, max gradient decomposition error `{:.3e}`, max finite-difference error `{:.3e}`, bitwise deterministic replay `{}`; cross-stream normalized negative control changes background mass to `{:.6f}` (intended `{:.2f}`).\n\n".format(synth["max_constant_mass_error"], synth["max_stream_mass_error"], synth["max_gradient_decomposition_error"], synth["max_finite_difference_gradient_error"], synth["checks"]["deterministic_replay_bitwise_exact"], synth["negative_control"]["naive_background_mass"], synth["negative_control"]["intended_background_mass"]))
    lines.append("## 6. Controlled vs confounded factors, feasibility, resource estimate and recommended contract\n")
    lines.append("- Exactly controlled: background stream (direction-specific endpoint all 1,700 blocks; fixed rows/weights/roles/preprocessing across k/alpha/assignment/seed/target); presentation counts (27,200 background + 2,720 distinguishing; 170 updates × 160+16); stream loss coefficients `(1-alpha, alpha)` per update with stream-local normalization; weighted `P(C,T)`, target prevalence, 16 Boolean risks, singleton version space, alternative-rule accuracy/NLL, unimodal/additive ln2 bounds independent of k at fixed direction/alpha; k10/k170 exact shape/color/texture block marginals and nested inventories; paired targets; fixed evaluation and standardization.\n")
    lines.append("- Confounded / irreducible: k changes unique distinguishing support (blocks/images/rows: 1/10/170 blocks, 8/80/1360 images, 16/160/2720 unique rows) while total presentations fixed, so per-row repetition (170/17/1) and per-image distinguishing exposure (680/68/4 slot exposures) necessarily co-vary with k; unique support diversity cannot be matched to exposure frequency at fixed presentation budget. Background and distinguishing streams share selected images by design (0 ordered-row overlap but exact image overlap `8k`), coupling complementary endpoint supervision on the same images. k1 cannot balance shape/color/texture per stream (residual TV 0.9/0.8/0.8; aggregate across 30 streams shape exact but color/texture residual). Background minibatch shape composition has a tiny irreducible per-shape mass residual (~1e-5) under stream-local normalization; exact per-update row-weight mass and exact shape mass cannot both hold with integer 160-row updates under historical rational shape-equal weights. Changing alpha or direction changes `P(C,T)` by design (fixed only across k/assignment/seed/target). Cached CoMM assets are historically exposed; no model-learning claim.\n")
    lines.append("- Feasibility: shape-balanced k10 (`1/shape`) and k170 (`17/shape`) both feasible simultaneously with exact color/texture balance in all 30 streams; nested construction verified; k1 shape balance infeasible (single block) but aggregate 30-stream shape exact 3 each. Historical A3-9F 170-block bases only shape-balanced in 2/10 seed-direction pairs; new inventories preserved separately.\n")
    lines.append("- Resource estimate for a future authorized execution contract (not run): measured historical A3-9F/A3-9E FUSE2 fixed-20-epoch CPU cost is ~0.47–0.54 CPU-s/epoch (8,400 epochs in 3,983.7 CPU-s; 8,203 epochs in 4,433.5 CPU-s). Full grid 2 directions × 2 alphas × 3 k × 5 seeds × 3 assignments × 2 targets = 360 FUSE2 runs = 7,200 epochs ≈ 1.10 CPU core-h (conservative 1.5); adding matched ADD2 additive-bound controls (another 360 runs) ≈ 2.2 CPU core-h total (recommended cap 4.0 CPU core-h). GPU 0; private storage ~0.7 GiB FUSE2-only or ~1.4 GiB both arms if 5 primary state checkpoints/run are saved (recommended cap 3 GiB); no downloads/installs/backbone/sealed. A3-10A itself measured CPU `{:.2f}` s construction + `{:.2f}` s synthetic + verifier/freeze/reports; no training.\n".format(const["cpu_s"], synth["cpu_s"]))
    lines.append("- Recommended executable contract: see `A3_10A_RECOMMENDED_EXECUTABLE_CONTRACT.md`; it is a recommendation only, not executed or authorized by A3-10A.\n\n")
    lines.append(f"## 7. Verification and artifacts\n")
    lines.append(f"- Independent verifier `{ver['status']}`: checks `{sum(1 for v in ver_checks.values() if v)}/{len(ver_checks)}` true, errors `{ver['errors']}`, tamper checks `{ver['tampers_rejected']}/{ver['tamper_count']}` rejected; max P error `{ver['certificate_stats']['max_p_state_error_vs_analytic']:.3e}`; historical base170 shape-balance count `{ver['historical_a3_9f_base170_shape_balance']['n_balanced_17_per_shape_out_of_10']}/10`; synthetic independent parity max loss diff `{ver['synthetic_independent_stats']['max_loss_diff']:.3e}`, max grad diff `{ver['synthetic_independent_stats']['max_grad_norm_diff']:.3e}`, max FD err `{ver['synthetic_independent_stats']['max_finite_diff_grad_error']:.3e}`.\n")
    lines.append("- Public artifacts: `A3_10A_FROZEN_PROTOCOL.json`, `A3_10A_PREFLIGHT_REPORT.md`, `A3_10A_CONSTRUCTION_REPORT.md`, `A3_10A_CERTIFICATES.md`, `A3_10A_LIMITATIONS_AND_BLOCKERS.md`, `A3_10A_INDEPENDENT_VERIFICATION_REPORT.md`, `A3_10A_RECOMMENDED_EXECUTABLE_CONTRACT.md`, `A3_10A_SYNTHETIC_VERIFICATION_REPORT.md`, `A3_10A_FAILURE_LOG.md`, CSVs `A3_10A_INVENTORY_BALANCE.csv`, `A3_10A_CONDITION_TABLE.csv`, `A3_10A_BOOLEAN_RISKS.csv`, `A3_10A_SCHEDULE_SUMMARY.csv`, scripts `a3_10a_*.py`, receipts `A3_10A_*.json`; private manifests `private:paper_a-a3_10a/inventory_private_v1.json`, `private:paper_a-a3_10a/certificates_private_v1.json`.\n")
    lines.append("- **STOP after A3-10A.** No model training, new outcome scoring, downloads, installs, backbone extraction, sealed access, historical modification, ICME or Paper B.\n")
    open(os.path.join(P, "A3_10A_CONSTRUCTION_REPORT.md"), "w").write("".join(lines))

    # Certificates report
    cert = []
    cert.append("# A3-10A Construction Certificates\n\n")
    cert.append(f"**Status:** `{const['status']}`  \n**Protocol:** `{const['protocol_sha256']}`  \n**Receipt:** `receipts/A3_10A_CONSTRUCTION_RECEIPT.json`\n\n")
    cert.append("## 1. Block/support certificates\n")
    cert.append(f"- All 1,700 training blocks valid; each block gives complementary 16-row agreement (q0, states 00/11) and conflict (q1, states 01/10) supports using identical 8 images and identical 8 feature indices, with each image 4 slots (2 slot1 + 2 slot2) per support; zero q0/q1 ordered-pair overlap; weights elementwise equal and shape-equal `1/(10*n_s*16)`; unique images 13,600; unique features 13,600; 15 fixed fit blocks excluded historically preserved.\n")
    cert.append("- Slot color/texture/render marginal max differences: `[0,0,0]`; target marginals 0.5; state/orientation structure valid for all 1,700 blocks.\n\n")
    cert.append("## 2. Nested balanced inventories\n")
    cert.append(f"- 30 streams, 30 unique inventory hashes; nested S1⊂S10⊂S170. k10 exact 1/shape and 2/color/texture incidences; k170 exact 17/shape and 34/color/texture incidences; TV=0 all attributes all streams. k1 residual per stream TV shape/color/texture `0.9/0.8/0.8`; aggregate 30-stream shape counts `{inv['k1_residual']['aggregate_s1_shape_counts']}`; aggregate color/texture counts reported in receipt.\n")
    cert.append(f"- Historical A3-9F base170 shape-balance availability: `{ver['historical_a3_9f_base170_shape_balance']['n_balanced_17_per_shape_out_of_10']}/10` seed-direction pairs; historical files preserved.\n\n")
    cert.append("## 3. Schedule certificates\n")
    cert.append("- 170 updates/epoch × (160 background + 16 distinguishing rows) = 27,200 background + 2,720 distinguishing presentations; repeat per distinguishing row 170/17/1 for k=1/10/170. Background grouping fixed 170×10 blocks (162 full-shape, 5 missing shape 9, 3 missing shape 4). All 90 stream×k schedules verified for update counts, block repeats, state counts, row uniqueness, repeated exposure, column/slot balance and zero background/distinguishing ordered-row overlap. Train/eval separation and fixed-role isolation verified.\n\n")
    cert.append("## 4. Per direction × alpha × k certificates\n")
    cert.append("| dir | alpha | k | P00 | P01 | P10 | P11 | C prev | T prev | q | C:=T acc | C:=1-T acc | opt alt acc | opt alt NLL | ver C | ver T | bounds |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|\n")
    for rec in cond_recs:
        p = rec["weighted_p_states"]; alt = rec["alternative_rule_metrics"]
        cert.append(f"| {rec['direction']} | {rec['alpha']:.2f} | {rec['k']} | {p['00']:.4f} | {p['01']:.4f} | {p['10']:.4f} | {p['11']:.4f} | {rec['target_C_prevalence']:.4f} | {rec['target_T_prevalence']:.4f} | {rec['weighted_q_conflict']:.4f} | {alt['rule_C_eq_T_accuracy']:.4f} | {alt['rule_C_eq_notT_accuracy']:.4f} | {alt['optimal_deterministic_alternative_accuracy']:.4f} | {alt['optimal_alternative_nll_Hb_q']:.6f} | {rec['zero_risk_C_rules']} | {rec['zero_risk_T_rules']} | ln2/ln2 |\n")
    cert.append("\n- All 16 deterministic Boolean-rule risks per condition are in `A3_10A_BOOLEAN_RISKS.csv`; max across-k/stream difference 0; intended-rule version space singleton C `{0011}`, T `{0101}`, joint empty.\n")
    cert.append(f"- Unimodal/additive bounds: structural balance all blocks `{bound['all_blocks_both_endpoints_orientation_symmetry_and_slot_balance']}`, max slot imbalance `{bound['max_image_slot_label_weight_imbalance']:.3e}`, max orientation weight difference `{bound['max_reverse_orientation_weight_diff']:.3e}`; both bounds exact ln2 where valid.\n")
    cert.append("- Fixed evaluation role and standardization byte-identical unchanged (hashes in receipt/item1); training/fit images disjoint from selection/calibration/evaluation.\n")
    open(os.path.join(P, "A3_10A_CERTIFICATES.md"), "w").write("".join(cert))

    # Independent verification report
    iv = []
    iv.append("# A3-10A Independent Verification Report\n\n")
    iv.append(f"**Status:** `{ver['status']}`  \n**Verifier:** `a3_10a_verify.py` (zero production imports)  \n**Receipt:** `receipts/A3_10A_VERIFY_RECEIPT.json`\n\n")
    iv.append("- Checks: " + ", ".join(f"`{k}={v}`" for k, v in ver_checks.items()) + ".\n")
    iv.append(f"- Independent item1 audit: `{ver['checks']['item1_independent_complementary_audit']}`; unique images/features `{ver['item1_stats']['n_unique_images']}/{ver['item1_stats']['n_unique_features']}`; standardization exact `{ver['item1_stats']['std_ok']}`.\n")
    iv.append(f"- Independent inventory/schedule reconstruction: inventory `{ver['checks']['inventory_independent_validation']}`, schedules `{ver['checks']['schedule_independent_reconstruction']}`; background shape patterns `{ver['inventory_stats']['shape_pattern_counts']}`.\n")
    iv.append(f"- Independent certificate checks: max weighted-P error vs analytic `{ver['certificate_stats']['max_p_state_error_vs_analytic']:.3e}`, max across-k/stream diff `{ver['certificate_stats']['max_p_state_diff_across_k']:.3e}`, shape-mass residual by k `{ver['certificate_stats']['shape_mass_residual_by_k']}`, receipt consistency errors `{ver['certificate_stats']['receipt_consistency_errors']}`.\n")
    iv.append(f"- Independent synthetic gradient reconstruction (torch autograd on same synthetic data) max loss diff `{ver['synthetic_independent_stats']['max_loss_diff']:.3e}`, max grad norm diff `{ver['synthetic_independent_stats']['max_grad_norm_diff']:.3e}`, max finite-difference gradient error `{ver['synthetic_independent_stats']['max_finite_diff_grad_error']:.3e}`.\n")
    iv.append(f"- Historical A3-9F base170 shape-balance check: `{ver['historical_a3_9f_base170_shape_balance']['n_balanced_17_per_shape_out_of_10']}/10`; detail in receipt.\n")
    iv.append(f"- Tamper rejection: `{ver['tampers_rejected']}/{ver['tamper_count']}` sentinels rejected.\n")
    iv.append(f"- Errors: `{ver['errors']}`. Elapsed `{ver['elapsed_s']:.3f}` s, CPU `{ver['cpu_s']:.3f}` s. **STOP after A3-10A.**\n")
    open(os.path.join(P, "A3_10A_INDEPENDENT_VERIFICATION_REPORT.md"), "w").write("".join(iv))

    # Limitations/blockers
    lim = []
    lim.append("# A3-10A Limitations, Irreducible Differences, and Blockers\n\n")
    lim.append("**Status:** No feasibility blocker for the construction itself; all construction, synthetic, and independent verification checks pass. Training/outcome evaluation is out of scope and not executed.\n\n")
    lim.append("## Irreducible differences / confounds\n")
    lim.append("1. **Unique support vs exposure concentration:** total distinguishing presentations are fixed at 2,720/epoch, but unique distinguishing blocks/rows/images change with k (`1/16/8` at k1, `10/160/80` at k10, `170/2720/1360` at k170), so per-row repetition `170/17/1` and per-image distinguishing slot exposure `680/68/4` necessarily co-vary with unique support diversity. No batching can match both unique support diversity and per-row exposure at fixed presentation counts.\n")
    lim.append("2. **Shared images between streams:** complementary distinguishing rows use the same 8 images per selected block as the background endpoint; ordered-pair overlap is zero (`0`) but image overlap is exactly `8k` by construction. This is inherent to complementary comparison, not leakage; selected images receive two endpoint supervision relations across streams.\n")
    lim.append("3. **k1 attribute imbalance:** a single block cannot balance shape/color/texture per stream (TV 0.9/0.8/0.8). Across 30 streams shape aggregate is exactly 3 per shape, but aggregate color/texture incidence imbalance remains (see receipt counts; e.g., color 5 count 1 vs color 8 count 9; texture 8 count 3 vs 3 count 9).\n")
    lim.append("4. **Background per-shape minibatch residual:** background groups have unequal shape-weight sums (`W_group` range `0.00586196..0.00588323` vs mean `1/170=0.00588235`) because shape counts are 171/167/165 and block weights are rational shape-equal. Under stream-local weighted-mean normalization, exact background per-shape mass residual is up to `1.04e-5` (alpha .01) / `9.44e-6` (alpha .10) absolute; exact per-update stream coefficients `(1-alpha, alpha)` hold because each stream is normalized within its sub-batch. Exact per-update row-weight sum and exact per-shape global mass cannot both hold for integer 160-row updates with historical weights (no integer solution to `A/171+b/167+c/165=16/17`).\n")
    lim.append("5. **Alpha/direction change abstract distribution by design:** weighted `P(C,T)` and `q` depend on alpha and direction (only matched across k/assignment/seed/target); alpha .01/.10 are separate controlled supervision regimes. Presentation-frequency q (1/11 or 10/11) differs from loss-mass q (alpha or 1-alpha); both are reported separately.\n")
    lim.append("6. **Historical assets/scope:** CoMM blocks/features are cached and historically exposed; no pristine combination holdout or new data is used. Selected new inventories differ from historical A3-9F pools because only 2/10 historical base sets are shape-balanced 17-per-shape; historical artifacts are preserved separately. A3-10A performs no model training, no real-outcome scoring, and makes no learnability, causal, or publication claim.\n")
    lim.append("7. **Unimodal/additive validity:** ln2 bounds are mathematically valid here only because every endpoint support is orientation-symmetric and every image-slot label-weight balanced; this was verified for all 1,700 blocks and both endpoints. If future construction altered weights/pairing asymmetrically, bounds would need re-certification.\n\n")
    lim.append("## Historical protocol changes (explicit, not silent)\n")
    lim.append("- Single merged q-support weighted risk (A3-9D/A3-9F) → fixed 27,200-row endpoint background + 2,720-presentation complementary distinguishing stream mixed by alpha.\n")
    lim.append("- Historical merged shape-equal weighted q conflicts (max gap `9.71e-5` in A3-9F) → two-stream abstract weighted `P(C,T)` exactly independent of k at fixed direction/alpha (`max diff <= 2e-16`).\n")
    lim.append("- Historical trainer 107 batches/epoch over 27,200 rows (batch 256 with final partial batch), per-batch weight mean normalization and per-epoch random permutation → 170 fixed deterministic updates × (160 background + 16 distinguishing), stream-local normalization, no cross-stream normalization, fixed epoch schedule.\n")
    lim.append("- Historical A3-9F k grid/orderings and seed-specific 170-block distinguishing bases (not shape-balanced in 8/10 pairs) → new nested MILP-balanced inventories with k={1,10,170}, 3 assignment streams, paired C/T targets; historical inventories untouched.\n\n")
    lim.append("## Blockers\n")
    lim.append("- None for A3-10A outcome-blind construction/certification. Any future A3-10B model training/scoring requires separate explicit approval, a fresh frozen protocol committed before outcomes, and resource authorization; do not treat this report as a training or publication verdict.\n")
    open(os.path.join(P, "A3_10A_LIMITATIONS_AND_BLOCKERS.md"), "w").write("".join(lim))

    # Recommended executable contract
    rc = []
    rc.append("# A3-10A Recommended Executable Contract (Not Executed)\n\n")
    rc.append("**Status:** Recommendation only; requires separate explicit approval and a fresh pre-outcome committed freeze before any model training or scoring. Do not relax any control below without a new versioned protocol and audit.\n\n")
    rc.append("## Scope and conditions\n")
    rc.append("- CPU-only; CoMM pin `f1fc87f889892ac6d61ee31659e0f1c46c249d58`; seeds `[42,1027,3407,67,666]`; directions {up, down}; alpha {0.01, 0.10}; k {1, 10, 170}; three assignment streams; targets {color_diff, texture_diff}; paired across targets.\n")
    rc.append("- Primary grid: 2×2×3×5×3×2 = 360 FUSE2 runs. Recommended matched additive control: 360 ADD2 runs on identical schedules/supports (same grid) using exact additive-bound checks; keep primary FUSE2 analysis separate from control arm.\n")
    rc.append("- Reuse the frozen A3-10A private inventories/schedules and A3-9E standardization byte-identically. Do not regenerate supports or refit standardization; verify all private manifests hashes and public protocol hash before launch.\n\n")
    rc.append("## Fixed training/evaluation contract\n")
    rc.append("- Model/trainer: exact `a3_8b_core.ArmModel` FUSE2/ADD2 (82,370/74,244 params), AdamW lr 0.001 wd 1e-4, single-thread deterministic CPU, per-seed initialization/seed conventions from A3-9E/A3-9F; fixed 20 epochs; no validation selection/early stopping/calibration/tuning.\n")
    rc.append("- Schedule/loss exactly as A3-10A frozen protocol: 170 updates/epoch × (160 background rows + 16 distinguishing rows); repeat distinguishing rows 170/17/1 for k=1/10/170; background endpoint fixed by direction; stream-local weighted mean normalization with explicit `(1-alpha)*background_loss+alpha*distinguishing_loss`; no cross-stream minibatch weight normalization; same deterministic epoch schedule each epoch; record stream/row mass/state checks at runtime and fail closed on drift.\n")
    rc.append("- Evaluation: fixed A3-9D/A3-8G evaluation role (171 blocks, 5,472 rows, shape-equal weights, half-credit ties), identical metrics to A3-9E/A3-9F (intended/alternative U/AUROC/accuracy, four-state means DC/DT/DCT, state/agreement/conflict accuracy, identities, additive bounds). No sealed/test data, no evaluation selection. Predeclare primary contrasts for support diversity k and loss mass alpha (and interaction) with shape-level paired analysis across 10 shapes (df=9), explicit multiplicity and sign-flip/LOSO sensitivity, before outcomes; all secondary analyses descriptive.\n")
    rc.append("- Controls/verification: ADD2 additive-bound checks, fixed-role and standardization hashes, schedule/mass certificates, exact training replay of representative runs, independent zero-production-import verifier, deterministic synthetic batching checks, tamper sentinels. Preserve failures and all historical artifacts unchanged.\n\n")
    rc.append("## Resource caps / stop\n")
    rc.append("- Estimate based on measured A3-9F/A3-9E: FUSE2 360 runs ×20 epochs = 7,200 epochs ≈ 1.10 CPU core-h measured (conservative 1.5); both arms 720 runs = 14,400 epochs ≈ 2.2 CPU core-h (recommended cap 4.0 CPU core-h). GPU 0; private storage estimate ~0.7 GiB FUSE2-only or ~1.4 GiB both arms storing five primary epoch states per run; recommended cap 3.0 GiB; no downloads/installs/backbone/sealed; no new datasets/architectures.\n")
    rc.append("- **STOP after the authorized endpoint**; no manuscript, ICME, Paper B, or follow-on stage without separate explicit approval. Historical failures/limitations preserved.\n")
    open(os.path.join(P, "A3_10A_RECOMMENDED_EXECUTABLE_CONTRACT.md"), "w").write("".join(rc))

    # Failure log
    fl = []
    fl.append("# A3-10A Failure Log\n\n")
    fl.append("All pre-final failures preserved and disclosed; no historical artifacts were modified.\n\n")
    fl.append("| # | Stage | Failure | Fix / verification |\n|---:|---|---|---|\n")
    fl.append("| 1 | A3-10A freeze | `KeyError: 'pins'` reading `A3_9F_ANALYSIS_RECEIPT.json` during historical pin check | Read pins from `A3_9F_FREEZE_RECEIPT.json` (historical analysis receipt has no pins key); rerun freeze verified (`67cfb60d...`). |\n")
    fl.append("| 2 | A3-10A construction first run | `A3_10A_CONSTRUCTION_FAILED`; only `distinguishing_unique_ordered_rows_and_zero_bg_overlap=False` because direction-down distinguishing q0 pairs were compared against a q0 background pair set instead of direction-down q1 background pairs | Background ordered pairs keyed by direction (`up=q0`, `down=q1`), both unique and disjoint; rerun all 17 construction checks true; historical failure retained here. |\n")
    fl.append("| 3 | A3-10A independent verifier first run | `A3_10A_VERIFY_FAILED`: inventory background shape-pattern validator expected patterns omitted duplicate-shape counts; two hash tamper sentinels compared a value to itself and were false | Fixed background pattern classification (162 full, 5 missing9, 3 missing4 with one duplicated 171-shape) and hash tamper sentinels; rerun all 15 checks true, 14/14 tampers rejected. |\n")
    fl.append("| 4 | A3-10A freeze pre-construction | Initial freeze snapshot listed governance docs (`AGENTS.md`, `MEMORY.md`, planning files) among preserved experiment artifacts, which would conflict with the required end-of-stage governance updates | Excluded governance-only docs from the frozen preserved experiment artifact list; superseded pre-correction private/public freeze artifacts retained outside Git; reran freeze → construction → synthetic → verification → reports → resource. |\n")
    open(os.path.join(P, "A3_10A_FAILURE_LOG.md"), "w").write("".join(fl))
    print("reports written")


if __name__ == "__main__":
    main()
