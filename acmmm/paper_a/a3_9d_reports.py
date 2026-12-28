"""Generate A3-9D public reports/tables from frozen verified receipts (no computation of outcomes)."""
from __future__ import annotations

import csv
import json
import os

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
POST = json.load(open(os.path.join(R, "A3_9D_CREMA_POSTERIOR_RECEIPT.json")))
COMM = json.load(open(os.path.join(R, "A3_9D_COMM_CONSTRUCTION_RECEIPT.json")))
VER = json.load(open(os.path.join(R, "A3_9D_VERIFY_RECEIPT.json")))
ERR = json.load(open(os.path.join(R, "A3_9D_ERRATUM_RECEIPT.json")))
SEEDS = ["42", "1027", "3407", "67", "666"]


def write_tables_csv():
    path = os.path.join(P, "A3_9D_COMM_TABLES.csv")
    cols = ["seed", "q", "target_q", "unweighted_q", "weighted_q", "weighted_gap", "weighted_conflict",
            "n_conflict_blocks", "n_agreement_blocks", "state_00", "state_01", "state_10", "state_11",
            "shape_tv", "color_tv", "texture_tv", "total_tv", "assignment_hash"]
    rows = []
    assign = COMM["assignments_summary"]
    qrows = COMM["q_conflict_table"]
    # state counts derive from q: agreement blocks count nA -> states00/11 = 8*nA, conflict nB -> 8*nB
    for r in qrows:
        seed = str(r["seed"]); q = r["q"]
        nB = r["n_conflict_blocks"]; nA = r["n_agreement_blocks"]
        bal = assign[seed]["balance_by_q"].get(str(q))
        tv = ["", "", "", ""]
        if bal is not None:
            tv = [bal["shape_tv"], bal["color_tv"], bal["texture_tv"], bal["total_tv"]]
        rows.append([seed, q, r["target_q"], r["unweighted_q"], r["weighted_q"], r["weighted_gap"], r["weighted_conflict"],
                     nB, nA, 8 * nA, 8 * nB, 8 * nB, 8 * nA, *tv, assign[seed]["assignment_hash"]])
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols); w.writerows(rows)
    return len(rows)


def posterior_report():
    L = []
    L.append("# A3-9D Part 1: CREMA-D Posterior Compatibility Report\n")
    L.append("**Date:** 2026-12-28  \n**Status:** `A3_9D_CREMA_POSTERIOR_VERIFIED` (frozen before scoring; independent verifier `A3_9D_VERIFY_VERIFIED`)  \n**Scope:** CPU-only read-only reuse of saved A3-9C-D speaker-ID test probabilities and saved familiar FUSE2-S epoch-20 logits; no new training, extraction, downloads, installs, or sealed access.\n")
    L.append("## 1. Artifact verification\n")
    L.append("- Saved `probes_private_v1.npz`: audio/video classes both equal the sorted 43 speaker IDs (`1001..1061`; exact same class vector), probability columns aligned to class IDs; test speaker vectors equal parsed clip speakers for all 941 probe_test clips; rows finite/nonnegative and sum to 1 within `4.2e-8` (audio) / `4.0e-8` (video).\n")
    L.append("- Clip mapping/split isolation: probe_test has 941 clips, head_fit 1,416 clips, disjoint; 98 familiar probe_test fully crossed blocks contain 784 distinct probe_test clips, all in probe_test split and disjoint from head_fit and all 154 head_fit blocks. All 16 cell-pair rows per block have consistent speaker/emotion truth; no duplicate pair or same-clip pair; 1,568 rows with 392 rows in each `(E,S)` state.\n")
    L.append("- Mapping recomputation from saved coefficients/intercepts/means/scales and raw source_train cached features gives exactly the saved argmax for every clip and max probability difference `2.62e-7` (audio) / `1.65e-7` (video), verifying clip/class row mapping.\n")
    L.append("- Saved familiar FUSE2-S `probe_test_epoch20` logits for all 5 seeds have shape `(1568,2)`, finite values, and block count metadata 98; rows align with the identical reconstructed pair order. Mismatch score is `1 - dot(p_audio, p_video)`; it is a descriptive similarity mismatch over probe softmax outputs, **not** a calibrated probability.\n")
    L.append("## 2. Primary diagnostic on existing 98 familiar probe_test blocks\n")
    L.append("| Score | Block-equal AUROC | Global AUROC | E=0 block-equal AUROC | E=1 block-equal AUROC |\n|---|---:|---:|---:|---:|\n")
    pm = POST["posterior_metrics"]
    L.append(f"| Posterior mismatch `1-dot(p_a,p_v)` | {pm['block_equal_auroc']:.4f} | {pm['global_auroc']:.4f} | {pm['e_stratified_block_equal_auroc']['E0']['block_equal_auroc']:.4f} | {pm['e_stratified_block_equal_auroc']['E1']['block_equal_auroc']:.4f} |\n")
    fm = POST["fuse2_s_mean_metrics"]
    L.append(f"| Saved FUSE2-S epoch-20 (5-seed mean) | {fm['block_equal_auroc']['mean']:.4f} ± {fm['block_equal_auroc']['std']:.4f} | {fm['global_auroc']['mean']:.4f} ± {fm['global_auroc']['std']:.4f} | {fm['e_stratified_block_equal_auroc_E0_block_equal_auroc']['mean']:.4f} | {fm['e_stratified_block_equal_auroc_E1_block_equal_auroc']['mean']:.4f} |\n")
    L.append("\nFUSE2-S per-seed block-equal AUROC: `0.5580, 0.5407, 0.5644, 0.5365, 0.5332` for seeds 42,1027,3407,67,666; posterior minus mean FUSE2-S block-equal AUROC `+0.3339`, global `+0.3482`, E0 `+0.3305`, E1 `+0.3404`.\n")
    L.append("**State means (mean of mismatch score; E×S states).**\n\n| State | N | Posterior mean | Posterior median | Posterior std | FUSE2-S mean score (5-seed mean) |\n|---|---:|---:|---:|---:|---:|\n")
    fuse_state = {"E0S0": -0.15719881763928856, "E0S1": -0.004699823231797437,
                  "E1S0": -0.12465966867320999, "E1S1": 0.01100068979668526}
    for st in ["E0S0", "E0S1", "E1S0", "E1S1"]:
        s = pm["state_stats"][st]
        L.append(f"| {st} | {s['n']} | {s['mean']:.4f} | {s['median']:.4f} | {s['std']:.4f} | {fuse_state[st]:.4f} |\n")
    L.append("\nThe mismatch score cleanly separates S=0 states (`~0.831–0.832`) from S=1 states (`~0.982–0.982`) regardless of E; E-stratified block-equal AUROCs are nearly identical (`0.8814` E0, `0.8807` E1). This is expected from speaker-posterior agreement and is not calibrated probability evidence.\n")
    L.append("**Ranking comparison to saved FUSE2-S predictions.** Overall Spearman rho mean `0.1211` (range `0.0893–0.1562`), Kendall tau mean `0.0809`; block-equal Spearman mean ranges `0.0558–0.1370` per seed. Thus the posterior mismatch score ranks speaker mismatch much better as a block-level ranker than FUSE2-S on these familiar blocks, while their row-level ranking correlation is modest.\n")
    L.append("## 3. Descriptive speaker-deletion sensitivity\n")
    dd = POST["speaker_deletion"]
    cd = dd["posterior_class_deletion"]; bd = dd["block_speaker_deletion"]
    L.append("| Sensitivity (43 speakers) | Mean block-equal AUROC | Std | Min | Max | Max abs delta vs baseline |\n|---|---:|---:|---:|---:|---:|\n")
    L.append(f"| Delete speaker class from both posteriors and renormalize | {cd['mean_block_equal_auroc']:.4f} | {cd['std_block_equal_auroc']:.4f} | {cd['min_block_equal_auroc']:.4f} (speaker {cd['min_speaker']}) | {cd['max_block_equal_auroc']:.4f} (speaker {cd['max_speaker']}) | {cd['max_abs_delta_from_baseline']:.4f} |\n")
    L.append(f"| Delete all blocks containing one speaker (92–96 blocks retained) | {bd['mean_block_equal_auroc']:.4f} | {bd['std_block_equal_auroc']:.4f} | {bd['min_block_equal_auroc']:.4f} (speaker {bd['min_speaker']}, {bd['n_blocks_retained_min']} blocks) | {bd['max_block_equal_auroc']:.4f} (speaker {bd['max_speaker']}, {bd['n_blocks_retained_max']} blocks) | {bd['max_abs_delta_from_baseline']:.4f} |\n")
    L.append("\nBoth deletion analyses are descriptive sensitivity checks on the same 98 familiar blocks; they show modest speaker dependence and do not establish unseen-speaker generalization.\n")
    L.append("## 4. Deterministic class-permutation negative controls\n")
    pc = POST["class_permutation_controls"]
    L.append("| Control | K | Block-equal AUROC mean | Std | Min | Max | Global AUROC mean |\n|---|---:|---:|---:|---:|---:|---:|\n")
    pr = pc["random_global_permutations"]; cy = pc["cyclic_shifts"]
    L.append(f"| Random global video-class permutations (seed 20261228) | {pr['K']} | {pr['block_equal_auroc_mean']:.4f} | {pr['block_equal_auroc_std']:.4f} | {pr['block_equal_auroc_min']:.4f} | {pr['block_equal_auroc_max']:.4f} | {pr['global_auroc_mean']:.4f} |\n")
    L.append(f"| Nontrivial cyclic class shifts (1..42) | {cy['K']} | {cy['block_equal_auroc_mean']:.4f} | {cy['block_equal_auroc_std']:.4f} | {cy['block_equal_auroc_min']:.4f} | {cy['block_equal_auroc_max']:.4f} | {cy['global_auroc_mean']:.4f} |\n")
    L.append(f"\nRandom-permutation 2.5%–97.5% interval `[{pr['block_equal_auroc_q025']:.4f}, {pr['block_equal_auroc_q975']:.4f}]`; empirical p for baseline `(1+#perm≥baseline)/(200+1) = {pr['empirical_p_ge_baseline']:.5f}` (descriptive). Negative controls are near chance and far below the aligned-probability baseline `0.8804`.\n")
    L.append("## 5. Supervision/training-set and interpretation limits\n")
    L.append("- **Different supervision/training sets:** audio/video probes are linear multinomial L2 logistic speakers-ID classifiers fit on 1,416 head_fit recordings with head_fit-only standardization over raw cached 512-D source_train features; saved familiar FUSE2-S models are five fused two-slot MLP heads trained on 154 head_fit blocks (1,232 recordings) with head_fit-only normalization to predict pairwise speaker mismatch S. Probe outputs are 43-class speaker softmax posteriors; FUSE2-S outputs binary mismatch logits. Both evaluate recording-disjoint probe_test blocks and use familiar source_train speakers with upstream A1-E1A backbone source_train/source_select exposure.\n- **No unseen-speaker transfer claim:** all 43 evaluation speakers are familiar; deleting a speaker class or a block speaker is descriptive only. The dot product of two probe posteriors is a similarity statistic, not a calibrated same-speaker probability; no posterior calibration or causal mechanism is claimed.\n")
    L.append("## 6. Historical erratum\n")
    L.append("- Versioned `A3_9D_ERRATUM_ALL_EPOCH2.md` corrects historical A3-9C/A3-9C-D wording that FUSE2 secondary selection chose epoch 2 in all runs: actual 59/70 FUSE2 E runs chose epoch 2 (primary 35/35; sensitivity 24/35; non-epoch-2 runs are seed 42 epoch 1 in 6 q cells and seed 3407 epoch 3 in 5 q cells). Historical A3-9C/A3-9C-D artifacts remain byte-identical; no numeric result changes.\n")
    open(os.path.join(P, "A3_9D_CREMA_POSTERIOR_REPORT.md"), "w").write("".join(L))


def comm_report():
    L = []
    L.append("# A3-9D Part 2: CoMM Competing-Interaction Construction Report\n")
    L.append("**Date:** 2026-12-28  \n**Status:** `A3_9D_COMM_CONSTRUCTION_VERIFIED` (protocol frozen before construction; independent verifier `A3_9D_VERIFY_VERIFIED`)  \n**Pins:** official CoMM `f1fc87f889892ac6d61ee31659e0f1c46c249d58`; SynIB `3f3d3b86b7487a51175fe362e3b911ddd4c06e16` preserved  \n**Scope:** CPU-only metadata/feature-manifest construction and certificates; **no CoMM training**, downloads, installs, backbone extraction, sealed access, literature review, publication verdict, experimental redesign, ICME or Paper B.\n")
    L.append("## 1. Reused certified A3-8G inventory and q-support construction\n")
    inv = COMM["inventory"]
    L.append(f"- Reused A3-8G certified content-disjoint fit/selection/calibration/evaluation block manifests and cached unique CoMM features; all four role validations passed (errors `[]`): fit 1,715 blocks/54,880 rows, selection 520/16,640, calibration 525/16,800, evaluation 171/5,472; fit/fixed image sets disjoint.\n")
    L.append(f"- Maximum multiple-of-20 training inventory from 1,715 fit blocks: **B_train = 1,700**, 15 excluded blocks (`{', '.join(inv['excluded_block_ids'])}`), fixed across all q/seeds/targets. Each support has **N = 27,200 rows** (16 rows/block), selected states either agreement `{{00,11}}` or conflict `{{01,10}}` per block, with all four cross-render pairs per state and both slot orientations retained. Identical images/features/row order/weights used for predicting C=`color_diff` and T=`texture_diff`.\n")
    L.append(f"- Selected shape block counts: `{inv['selected_shape_counts']}`; each shape receives total weight `0.1` and every selected row weight `1/(10*n_selected_shape*16)` (`1.0` total), preserving A3-8G shape-equal weighting semantics (scale adjusted for 16 selected rows/block and selected inventory). Fixed roles keep original A3-8G `weight_shape_equal` values and all fully crossed blocks.\n")
    L.append("- Exact recording marginals: 13,600 unique images per support, each appearing exactly `4` rows (`2` in slot1, `2` in slot2); zero slot color/texture/render-set marginal imbalance (`0`); each block has 8 images, 16 rows, states each 8/0/0/8 or 0/8/8/0, orientations 8/8. Target C/T marginals are 0.5/0.5 weighted and unweighted. Equal budgets across all 35 seed×q supports.\n")
    L.append("## 2. Seed-specific nested assignments and q conflicts\n")
    L.append("Five deterministic simulated-annealing nested assignments (40,000 proposals each, fixed layer sizes `[170,255,425,425,255,170]`, objective sum of shape/color/texture conflict-vs-agreement TV over interior q) minimized imbalance across shapes, colors and textures:\n\n| Seed | Initial objective | Achieved objective | Max total TV over q | Assignment hash (prefix) |\n|---:|---:|---:|---:|---|\n")
    for seed in SEEDS:
        a = COMM["assignments_summary"][seed]
        max_tv = max(v["total_tv"] for v in a["balance_by_q"].values())
        L.append(f"| {seed} | {a['initial_imbalance_objective']:.4f} | {a['achieved_imbalance_objective']:.4f} | {max_tv:.4f} | `{a['assignment_hash'][:16]}…` |\n")
    L.append("\nAssignments are strictly nested (`D(q1) ⊆ D(q2)`), exact conflict sizes `q*1700`, and have five unique hashes; per-q balance details are in the receipt and `A3_9D_COMM_TABLES.csv`.\n")
    L.append("**Explicit weighted vs unweighted q conflict:** unweighted q is exact at every one of 35 seed×q supports (`|difference| ≤ 1.1e-16`). With A3-8G shape-equal weights, weighted q is the equal-shape average of per-shape conflict fractions; because selected shape block counts (`165–171`) are not q-divisible at B=1700, weighted q differs from the nominal q on all 25 interior supports (`q ∈ {0.10,0.25,0.50,0.75,0.90}`), max absolute gap `3.16e-5`; endpoints q=0 and q=1 agree within floating precision. These conflicts are explicitly recorded per seed/q in `q_conflict_table` and CSV; no hidden reweighting or relabeling was used.\n")
    L.append("## 3. Construction certificates (block-level vs global)\n")
    cs = COMM["certificate_summary"]
    L.append("| Certificate | Block-level | Global support | Verification |\n|---|---|---|---|\n")
    L.append("| Additive NLL ≥ ln2 | Each selected block has two K2,2 XOR components; each image/slot has balanced labels, so additive gradient at zero is zero and convex minimum is ln2 | Same by disjoint-block parameter decoupling/convexity; full fixed blocks likewise | All 1,700 blocks × agreement/conflict K2,2 verified; numeric BFGS representatives max diff from ln2 `1.22e-15` |\n")
    L.append("| Unimodal chance | Each image in each slot has exactly one 0/one 1 label per target per selected block | Any one-slot function has NLL ≥ ln2, balanced accuracy/accuracy 0.5, AUROC 0.5 | max image-slot label imbalance `0`; exact chance certified |\n")
    L.append("| Alternative rule | Per block `q_block ∈ {0,1}`; rule C:=T accuracy `1`/`0`, conditional entropy `0` | Unweighted rule accuracy `1-q`, optimal calibrated NLL `H_b(q)`, optimal accuracy `max(q,1-q)`; weighted analog uses achieved `q_w` | Max formula diff `3.33e-16` unweighted / `4.44e-16` weighted; explicit q_w conflicts above |\n")
    L.append("| Target ambiguity at endpoints | q=0 blocks: all rows C=T (equality 1); q=1 blocks: all rows C≠T (complement 1) | q=0 support `13600/0/0/13600` states (00,01,10,11), C=T exactly, mutual information `ln2` nats = 1 bit; q=1 `0/13600/13600/0`, C=1-T exactly, MI 1 bit; interior `MI_bits = 1 - H_b_bits(q)` | Target marginals both 0.5; max MI formula diff `3.33e-16` unweighted / `3.89e-16` weighted |\n")
    L.append("| Nuisance controls | Per block balanced for shape/orientation cues | 280 source_seed_pair / shape_source_seed_pair lookup cells: `0/280` material chance-deviation flags; LOBO balanced accuracy range `0.4764–0.5281`, LOBO NLL gain max `2.07e-5` (<0.02); in-sample support balance `0.518–0.575` described separately | Exact shape/orientation/shape_orientation max label-fraction deviation `1.11e-16`; target-determining slot attributes/filename oracle excluded as legitimate input attributes |\n")
    L.append("\n**Block-level vs global distinction:** additive/unimodal bounds are ln2 at both levels; alternative-rule conditional uncertainty is zero within each block (`q_block∈{0,1}`) but becomes `H_b(q)>0` globally from mixing agreement/conflict blocks; endpoint target ambiguity is exact within blocks and appears globally as perfect equality/complement with MI=1 bit. Fixed roles are fully crossed at q=0.5: selection/calibration/evaluation have 520/525/171 blocks, 16,640/16,800/5,472 rows, each state 4,160/4,200/1,368 rows, weights sum 1, rule accuracy 0.5, optimal NLL ln2, mutual information 0, exact target balance 0.5, formula diffs `≤1.1e-16`, nuisance exact deviation `1.11e-16`, and 0 lookup flags.\n")
    L.append("## 4. Limitations and explicit caveats\n")
    L.append("- This is a construction/certification stage only: no CoMM model was trained, selected, calibrated, or scored; no claim about model learnability, utility, causality, or publication readiness is made.\n- The cached CoMM feature/block assets are historically exposed; A3-8G certification is reused and its historical exposure remains a limitation. `B_train=1700` excludes 15 fit blocks deterministically to preserve category coverage; weighted/unweighted q discrepancy is a real construction property at B=1700 and is explicitly reported rather than hidden. Nuisance lookup in-sample support deviations up to 0.575 exist while LOBO controls are null (`0/280` material flags); target-determining slot attributes are legitimate task inputs, not nuisance cues. Fixed-role evaluation blocks are fully crossed but attribute triples are historically represented in union-train via other renders.\n")
    L.append("## 5. Verification and artifacts\n")
    L.append(f"- Independent verifier `A3_9D_VERIFY_VERIFIED`: checks passed `{sum(1 for x in VER['checks'].values() if x)}/{len(VER['checks'])}`; posterior comparisons `{VER['counts']['posterior_comparisons']}`, CoMM recomputed checks `{VER['counts']['comm_recomputed_checks']}`, errors `{VER['n_errors']}`; all 10 public and 18 private historical artifact hashes in the freeze receipt unchanged. Verifier independently recomputes inventory selection, nested assignments/hashes/balance, every support array from original A3-8G manifests, all construction certificates and nuisance lookups, fixed-role rows/certificates, Part 1 metrics/controls and erratum counts. CPU-only; private stage `private:paper_a-a3_9d/*` stores reusable manifests/supports/logs; public artifacts are `A3_9D_FROZEN_PROTOCOL.json`, `A3_9D_FREEZE_REPORT.md`, `A3_9D_CREMA_POSTERIOR_REPORT.md`, `A3_9D_COMM_CONSTRUCTION_REPORT.md`, `A3_9D_COMM_CERTIFICATES.md`, `A3_9D_COMM_TABLES.csv`, `A3_9D_ERRATUM_ALL_EPOCH2.md`, `A3_9D_INDEPENDENT_VERIFICATION_REPORT.md`, `A3_9D_FAILURE_LOG.md`, `a3_9d_*.py`, and `receipts/A3_9D_*.json`. **STOP after A3-9D.**\n")
    open(os.path.join(P, "A3_9D_COMM_CONSTRUCTION_REPORT.md"), "w").write("".join(L))


def cert_report():
    L = []
    L.append("# A3-9D CoMM Construction Certificates\n")
    L.append("**Status:** `A3_9D_COMM_CONSTRUCTION_VERIFIED`  \n**Protocol:** `A3_9D_FROZEN_PROTOCOL.json` SHA-256 `2adb3b00d8ba44e42d44d0e0ef4dcf65bcfad478cd94eda105aca0b5ecb58136`  \n**Receipt:** `receipts/A3_9D_COMM_CONSTRUCTION_RECEIPT.json`\n")
    L.append("## Block and support certificates\n")
    L.append("- **Support geometry:** 1,700 blocks/support; 16 rows/block; N=27,200; state counts `{(13600,0,0,13600) at q=0, (0,13600,13600,0) at q=1, (8*nA,8*nB,8*nB,8*nA) interior}` where `nB=q*1700`; orientations 8/8 per block; all 1,700 blocks valid for agreement and conflict selection; K2,2 decomposition all blocks (2 components of 4 images/4 unordered cross edges).\n")
    L.append("- **Recording marginals/balance:** 13,600 unique images, each multiplicity 4 (slot1=2, slot2=2); slot color/texture/render-set max abs marginal differences 0; target C/T balance 0.5 weighted and unweighted; exact budgets N=27,200 and shape weights sum 0.1 per shape across all 35 supports.\n")
    L.append("- **Additive NLL ln2:** analytic zero-gradient/convex bound per block and global; BFGS free per-image f/governing representative checks for agreement/conflict and both targets max abs diff from ln2 `1.22e-15` (tolerance 1e-8).\n")
    L.append("- **Unimodal chance:** every image in every slot has label counts 1/1 per block per target; max imbalance 0; NLL lower bound ln2; accuracy/balanced accuracy/AUROC 0.5 for any one-slot rule.\n")
    L.append("- **Alternative-rule formulas:** unweighted rule accuracy C:=T equals `1-q` exact; optimal alternative-only NLL equals `H_b(q)` exact; optimal accuracy `max(q,1-q)`; weighted analog with achieved `q_w` exact. Max formula residuals: `3.33e-16` unweighted, `4.44e-16` weighted. Per-block rule accuracy is 1 or0 and conditional entropy 0; global mixing yields `H_b(q)`.\n")
    L.append("- **Endpoint target ambiguity:** q=0: states 00/11 each 13,600, equality rate 1, MI `ln2` nats = 1 bit; q=1: states 01/10 each 13,600, complement rate 1, MI 1 bit; interior MI = `ln2 - H_b(q)` nats (`1 - H_b_bits(q)` bits), residual `≤3.89e-16`.\n")
    L.append("- **Weighted/unweighted q conflict table:** unweighted q exact for all 35 supports; weighted q versus nominal q gaps on 25 interior supports max `3.164e-5` (full table in `A3_9D_COMM_TABLES.csv` and receipt); endpoints exact within float rounding. Explicit conflict flag `weighted_conflict` recorded for every support.\n")
    L.append("- **Nuisance controls:** exact balance for shape, orientation, shape+orientation cues (max fraction deviation `1.11e-16` weighted and unweighted); 280 source_seed_pair/shape_source_seed_pair weighted/unweighted LOBO lookup cells have `0/280` material flags, LOBO balanced accuracy range `0.4764–0.5281`, LOBO NLL range `0.6931–0.7145`, max NLL gain `2.07e-5`; fixed roles 0 lookup flags and exact nuisance deviation `1.11e-16`. Target-determining attribute/filename oracle is excluded as legitimate input, not nuisance.\n")
    L.append("- **Fixed roles fully crossed:** selection 520 blocks/16,640 rows, calibration 525/16,800, evaluation 171/5,472; states equal 4,160/4,200/1,368 per state; weights sum 1; C/T marginals 0.5; q=0.5; rule accuracy 0.5; optimal alternative NLL ln2; MI 0; additive/unimodal ln2; block structure/overlap/disjointness verified.\n")
    open(os.path.join(P, "A3_9D_COMM_CERTIFICATES.md"), "w").write("".join(L))


def verify_report():
    L = []
    L.append("# A3-9D Independent Verification Report\n")
    L.append(f"**Status:** `{VER['status']}`  \n**Protocol SHA-256:** `{VER['protocol_sha256']}`  \n**Posterior receipt SHA-256:** `{VER['posterior_receipt_sha256']}`  \n**CoMM construction receipt SHA-256:** `{VER['comm_construction_receipt_sha256']}`  \n**Erratum receipt SHA-256:** `{VER['erratum_receipt_sha256']}`  \n**Elapsed / CPU:** `{VER['elapsed_s']:.2f}` s / `{VER['cpu_s']:.2f}` CPU-s\n")
    L.append("## Checks\n\n| Check | Result |\n|---|---|\n")
    for k, v in VER["checks"].items():
        L.append(f"| `{k}` | `{v}` |\n")
    L.append(f"\n## Recomputed counts\n- Posterior comparisons: `{VER['counts']['posterior_comparisons']}`; CoMM recomputed assertions: `{VER['counts']['comm_recomputed_checks']}`; errors `{VER['n_errors']}`.\n- Preserved historical artifacts unchanged: all 10 public + 18 private files in the freeze receipt hash/byte verified; A3-9C run metadata combined hash verified via erratum counts (59/70 epoch2; primary 35/35, sensitivity 24/35).\n- CoMM verifier independently re-derived inventory selection/exclusions, all five nested assignments (constraints, hashes, balances), all 35 support arrays from original A3-8G manifests (fields, row order, weights, labels, states, images), construction certificates, nuisance lookup cells, fixed-role rows/certificates, and private manifest hashes; `3,333` checks with 0 errors.\n- Public docs/receipts contain no private absolute path tokens.\n")
    open(os.path.join(P, "A3_9D_INDEPENDENT_VERIFICATION_REPORT.md"), "w").write("".join(L))


def main():
    nrows = write_tables_csv()
    posterior_report(); comm_report(); cert_report(); verify_report()
    print(json.dumps({"csv_rows": nrows, "verify_status": VER["status"]}))


if __name__ == "__main__":
    main()
