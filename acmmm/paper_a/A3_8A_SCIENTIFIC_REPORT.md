# A3-8A Scientific Report — Output Taxonomy, Label Coarsening, and Additive-Logit Expressivity

**Status:** `A3_8A_COMPLETE_VERIFIED_STOP_AFTER_A3_8A`  
**Novelty verdict:** **`ESTABLISHED_PHENOMENON_WITH_NEW_CERTIFICATION_AND_DESIGN`**  
**Branch / Starting HEAD:** `codex/acmmm-audit` / `ef239d9801520bbce536539a1f048508c792b8ac`  
**Protocol SHA-256:** `b6a2871c984a390f6f8387df28dea0a38038313c815400acb526c213247483a9`  
**Artifacts:** [Novelty Matrix](A3_8A_NOVELTY_MATRIX.md) · [Certification Report](A3_8A_CERTIFICATION_REPORT.md) · [Reconstruction & Feasibility](A3_8A_RECONSTRUCTION_AND_FEASIBILITY_REPORT.md) · [A3-8B Design](A3_8A_A3_8B_DESIGN.md) · [Failure Log](A3_8A_FAILURE_LOG.md)  
**Receipts:** `receipts/A3_8A_PREFLIGHT_RECEIPT.json`, `A3_8A_GATE1_NOVELTY_RECEIPT.json`, `A3_8A_FROZEN_PROTOCOL_RECEIPT.json`, `A3_8A_CERTIFICATION_RECEIPT.json`, `A3_8A_RECONSTRUCTION_FEASIBILITY_RECEIPT.json`, `A3_8A_GATE4_VERIFY_RECEIPT.json`, `A3_8A_RESOURCE_ACCOUNTING_RECEIPT.json`

**Label:** bounded certification/reconstruction/feasibility audit; CPU-only; no training, datasets, installs, sealed access, manuscript, ICME, or Paper B work; historical artifacts preserved.

---

## 1. Novelty verdict and neutral-donor reconciliation

- **Novelty verdict: `ESTABLISHED_PHENOMENON_WITH_NEW_CERTIFICATION_AND_DESIGN`.** Non-monotonicity of information-geometric complexity under local transformations/particle discarding/coarse graining is established by **Galla & Gühne (arXiv:1107.1180)**; clean additive excess risk equals **Olbrich (2015)** $S^{(2)}/D(p\|E^{(2)})$; EMAP and PID are distinct estimands (Hessel & Lee 2020; Liang et al. 2023). A3-8A does not claim a new general theorem; its new contributions are identical-example CREMA-D certification, the neutral-donor support correction, nonlinear-output-collapse taxonomy, general $k$ verification and the prospective A3-8B design.
- **SynIB Appendix H vs official clone (`3f3d3b86…`):** Appendix H says NEU has no opposite and is paired with any non-matching label uniformly at random; pinned clone `Irony_Cremad/dataloader.py` implements `contradiction_map[0]=[]` followed by fallback `donor_candidates = np.where(labels_np != src_label)[0]` (row-uniform over non-neutral rows, excluding self), and uses `round(alpha*mean)` versus Appendix's `floor(alpha*Nbar)`. Both imply **19 occupied support cells** including five neutral-base off-diagonal cells.
- **A3-P discrepancy reconciled:** A3-P used the 14-cell map with `0:[]` and did not apply the clone fallback; its 14 cells omit `(0,1)…(0,5)`, which carry real cached counts in every role (`source_train 73`, `source_select 21`, `source_assess 18`, `development_assess 23` rows). **LP decisions are unchanged** across 14/19/36 supports, but empirical binary additive NLL differs (`0.4844` on 14, `0.3570` on 19, `0.4506` on 36 uniform) and Farkas witness support changes (`4` cells on 14/19 vs `12` on full 36). A3-P historical files remain unmodified; A3-8A records the qualification.

---

## 2. Identical-example CREMA-D certification

On the **same examples** (identical rows/splits/features; all four cached roles support 19 cells identically):

- **Seven-class task** ($K=7$, diagonal emotion class or irony 6): **LP feasible on all three supports** (primal min margin `1.0`; explicit construction min margin `2.0`, stable finite-scale $t=50$ NLL `~1e-44`, mean on `CACHED19` `1.17e-44`); additive NLL infimum `0`.
- **Direct binary task** (same examples, mismatch 0/1): **LP infeasible on all three supports** with Farkas witnesses (`CACHED19`: residual `0.0`, support 4; `CARTESIAN36`: residual `1.39e-17`, support 12). Population additive NLL is strictly positive: uniform `0.4844` (14), **`0.3570` (19)**, `0.4506` (36); role empirical on `CACHED19` `0.2631/0.2458/0.2576/0.2910` (train/select/assess/develop). Support/weights matter.
- **Collapsed seven-class task:** label-level collapse `{0..5}->0,{6}->1` is identical to direct binary and LP-infeasible. **Output-level collapse** of the explicit 7-class additive construction gives:
  - **argmax, logsumexp, max-margin**: **100%** binary accuracy on every support (logsumexp min signed margin `+1.00008` at $t=0.5$, `+100.0` at $t=50$);
  - **mean-probability collapse**: exact only at large logit scale (`t=50`: 100%, margin `+0.1667`; at $t=0.5$: `0.571/0.684/0.833`);
  - **linear logit-group collapse**: remains additive and **cannot** represent the binary mismatch decision (`0.571/0.684/0.833` across 14/19/36; negative margins `-8.17` at $t=0.5$, `-816.7` at $t=50$), matching LP infeasibility.
- **General $k$-category construction:** for all $k\in\{2,3,4,5,6,10\}$, $k$ base classes + 1 contradiction class on full $k\times k$ support is LP-feasible (min margin `1.0`; explicit construction argmax margin `2.0`), direct binary mismatch is LP-infeasible (Farkas residual `0.0`/`1.39e-17`), and logsumexp collapse of the additive $(k+1)$-class construction achieves 100% binary accuracy with signed min margin `+2.0000001`.
- **Supervision effect:** on the same examples, 7-class CE supervision admits exact additive-logit separation while direct binary CE incurs positive additive excess NLL; coarsening labels from 7 to 2 makes the additive expressivity problem strictly harder. Nonlinear aggregation (argmax/logsumexp/max) of fine-class additive logits recovers the coarse decision; linear aggregation does not.

---

## 3. Historical reconstruction and prospective feasibility

- **A3-6R task-specific noise gains (560 raw files, exact `D_arch` reconstruction error `5.55e-17`, σ=0 difference `0.0`):** clean architecture gains $G_{\mathrm{Task\_A}}=-0.0534$, $G_{\mathrm{Task\_B}}=+0.2423$ (D_arch `+0.295649`). Noise shifts the two tasks in opposite directions: Task_A gain rises under noise (historical `+0.1255` at σ1; new OCC +0.1317, STDVAR +0.1276, IMG +0.0048), while Task_B gain erodes at σ2 (`IMG_SHARED -0.2424 [-0.3477,-0.1372]`, p_bonf=`0.0368`; OCC -0.1838 p_bonf=0.091; STDVAR -0.1658 p_bonf=0.111). Condition-vs-HIST contrasts are all non-significant after Bonf `m=12` (smallest IMG Task_A σ1 -0.1207 p_bonf=0.0701). **D_arch attenuation is a composition of opposite task-specific noise responses, not a uniform loss.**
- **A3-7 CORR invariance verified:** across 36 groups/180 rows, max `|M-M0| = 4.44e-16`, max `|ΔA_repr−Δjoint_MI| = 4.44e-16`, max `|ΔA_repr+ΔB| = 4.44e-16`, max `|MI−(H_y−B)| = 2.22e-16`; fixed marginal confusion matrices leave additive NLL and $H_y$ invariant so `A_repr` and joint MI shift identically.
- **Cached CREMA-D feasibility:** all four roles match feature arrays (`2753/628/661/878` rows, 512-D audio/video, finite, unique video clips, repeated donor audio features identical), speaker-disjoint video and audio-source sets (`43/10/10/14` speakers, all overlap 0), identical 19-cell support, counts match A1-E1C construction, all 7 labels present. **Feasible with sparsity caveat:** min cell counts `8/2/3/3` (train/select/assess/develop); neutral-base rows only `73/21/18/23`.
- **Four matched strata feasibility:** all four A3-6 mixed strata (`mixed_26_41`, `mixed_45_59`, `mixed_60_63_70`, `mixed_67_74`) structurally valid (matching keys, feasible/infeasible orbits, 5/5 feasible–infeasible reversals). Cached CREMA-D balanced `6→3` grouping (`90` ordered maps per modality): `2,808/8,100` map pairs cover all 9 grouped cells in all four roles; **0** pairs have equal raw counts; best pair (`video [0,0,1,1,2,2]`, `audio [0,0,1,2,2,1]`) has min cell counts `58/18/18/22`, allowing max balanced subsample **162 examples per assessment role** (9 cells ×18); exact matched strata require uniform cell weighting or balanced subsampling.

---

## 4. Gate 4 independent verification

`A3_8A_GATE4_VERIFIED` (13/13 checks; zero production imports; `receipts/A3_8A_GATE4_VERIFY_RECEIPT.json`):
- Protocol/freeze/preflight/novelty hashes and official pins; SynIB clone/Appendix neutral behavior; support 19 & A3-P14 omission.
- Independent LP/Farkas reconstruction all 9 support×task certificates; explicit constructions/collapse; binary additive NLL independently recomputed (`max_err = 4.12e-12`); general k certificates and collapse all k.
- A3-6R paired task-specific noise gains independently reconstructed (`max_err = 0.0`); A3-7 CORR maxima reproduced; cached CREMA-D feasibility and four-strata enumeration reproduced exactly (`90` maps, `2,808` covering pairs, `0` equal, best min `18`, role mins `58/18/18/22`).
- Five tamper tests (LP feasibility flip, noise gain offset, CORR residual offset, strata count offset, support cell removal) all rejected.
- Preserved script-side failures/corrections and substantive neutral-donor discrepancy documented in `A3_8A_FAILURE_LOG.md`.

---

## 5. A3-8B design, compute estimate, and falsification criteria

Full design: [A3_8A_A3_8B_DESIGN.md](A3_8A_A3_8B_DESIGN.md). Summary:
- **Experiments:** (A) identical-example cached CREMA-D `ADD7/BIN2/FUSE7/FUSE2`, 7-class vs direct binary supervision and nonlinear vs linear collapse; support variants `CACHED19/A3P14/CARTESIAN36`; (B) all four matched strata × 9 orbits on the same grouped CREMA-D examples with balanced cell weighting/balanced subsampling, matched additive `NL_ADD` vs nonlinear fusion `CONCAT` and optional SynIB/MSCR selective-improvement controls.
- **Controls:** identical rows/features/splits/budgets/optimizer/early-stopping/seed grid `[42,1027,3407,67,666]`, speaker-disjoint roles, cell weighting, support sensitivity, label/random/label-permutation controls, no historical-outcome fitting.
- **Compute estimate:** `~4 CPU core-hours` for core ~110 fits (conservative `≤10–12` CPU core-h incl. sensitivity/optional methods), `0` GPU-h required, `≤100 MiB` storage, `0` downloads/installs/datasets/sealed access.
- **Explicit falsification criteria:** F1 nonlinear collapsed 7-class additive must beat direct binary additive by ≥`0.02` nats held-out with CI excluding 0 (and beat linear collapse) else label-coarsening effect falsified at finite-learner level; F2 nonlinear collapse vs supervision direction; F3 support/neutral sensitivity must not flip; F4 no selective infeasible-over-feasible advantage (raw/calibrated) rejects matched-strata utility; F5 finite-learner failure attribution; F6 leakage invalidation; F7 support/power adequacy (`162` max balanced eval per assessment role).

---

## 6. Resources and STOP

- **Resources:** CPU-only; conservative total `~0.0044` core-hours recorded across certification/reconstruction/verification plus preserved failed attempts (`≤0.01`; exact receipt `A3_8A_RESOURCE_ACCOUNTING_RECEIPT.json`; cap `12`); `0` GPU-hours; private stage `paper_a-a3_8a` `~11.3 KiB` apparent (`208K` du); public new files `<1 MiB`; `0` new binary downloads (A3-6 refs reused; web abstracts/metadata only; cap `30 MiB`); `0` datasets, installs, training, sealed access; seeds exactly `[42,1027,3407,67,666]`.
- **Explicit STOP after A3-8A.** No manuscript, ICME, Paper B, new datasets, installs, training, sealed access, or force-push.
