# A3-7 Scientific Report — Representation-Conditioned Interaction Utility Feasibility

**Status:** `A3_7_COMPLETE_VERIFIED_STOP_AFTER_A3_7`  
**Final classification:** **`INSUFFICIENT_IDENTIFIABILITY`**  
**Branch / Starting HEAD:** `codex/acmmm-audit` / `a9bfa7f4e10edce231910e39e452b6e1ee682dc8`  
**Frozen protocol SHA-256:** `06b0a015a601ead219062353a5e19bd2186a5cb9d9836f6de9f5fcd1b20bd49e`  
**Artifacts:** [Novelty Matrix](A3_7_NOVELTY_MATRIX.md) · [Mathematical Feasibility](A3_7_MATHEMATICAL_FEASIBILITY_REPORT.md) · [Synthetic Evidence](A3_7_SYNTHETIC_EVIDENCE_REPORT.md) · [Aggregate Tables](A3_7_AGGREGATE_TABLES.md) · [Synthetic CSV](A3_7_SYNTHETIC_EVIDENCE.csv) · [Prospective A3-8 Design](A3_7_PROSPECTIVE_A3_8_DESIGN.md) · [Frozen Protocol](A3_7_FROZEN_PROTOCOL.json)  
**Receipts:** `receipts/A3_7_PREFLIGHT_RECEIPT.json`, `A3_7_GATE1_NOVELTY_RECEIPT.json`, `A3_7_MATH_FEASIBILITY_RECEIPT.json`, `A3_7_FROZEN_PROTOCOL_RECEIPT.json`, `A3_7_GATE3_SYNTHETIC_RECEIPT.json`, `A3_7_SYNTHETIC_SENSITIVITY_RECEIPT.json`, `A3_7_GATE4_VERIFY_RECEIPT.json`, `A3_7_RESOURCE_ACCOUNTING_RECEIPT.json`

**Label:** bounded mathematical/synthetic feasibility audit; all A3-4R/A3-6R evidence is retrospective context only; no fitting against historical architecture outcomes; no neural training, new datasets, installs, sealed access, manuscript, ICME, or Paper B work.

---

## 1. Executive summary

We investigated whether representation-conditioned additive excess risk
$$A_{\mathrm{repr}}(p_K)=\inf_{a\text{ additive logits}}\mathbb E_{p_K}[-\log q_a(Y\mid R_1,R_2)]-H_{p_K}(Y\mid R_1,R_2)$$
on the distribution induced by modality confusion channels can predict interaction-capable fusion utility before training.

**Findings:**
1. **Core math is established, not novel:** $A_{\mathrm{repr}}$ is a conditional KL/I-projection onto additive logistic family; under clean identity channels it equals Olbrich's $S^{(2)}$ / A3-6 $A_{\mathrm{add}}$. Gate 4 independently verified maximum-entropy identity on all nine A3-6 mixed-stratum orbits (`A` error `4.88e-13`, marginal consistency `1.13e-9`, entropy gap error `1.42e-11`; $A_{\mathrm{add}}\le S_{\mathrm{BROJA}}$ 9/9).
2. **Not monotone under stochastic degradation:** a local degradation of one modality can **increase** $A_{\mathrm{repr}}$ while joint predictive information/accuracy decrease. Explicit Gate-2 binary counterexample: $A_{\mathrm{repr}}: 0\to0.001556$ while $I(R_1,R_2;Y):0.39979\to0.27551$ and accuracy $0.95\to0.905$. Gate 3 found **28 material monotonicity violations** across 72 Blackwell-ordered chains on 3-class orbits, all at the first degradation step of LP-feasible clean tasks (e.g., `LOCAL2_CHAIN` orbit 70 $A:0\to+0.10642$ while $B:0\to0.41630$).
3. **Not identifiable from marginal confusion matrices:** identical marginal confusion matrices with different error coupling give very different $A_{\mathrm{repr}}$ (`XOR eps=.3`: $0.01286\to0.69315$; `AND eps=.2`: $0.00131\to0.17629$ with identical additive NLL `M=0.426486`). Gate 3 `CORR` family: 36/36 groups have identical marginal probe accuracy/MI (max difference `2.78e-16`) but $A_{\mathrm{repr}}$ range up to **`0.327011 nats`**.
4. **Depends on support and probe choice:** on a forest support $A_{\mathrm{repr}}\equiv0$ for any conditional; XOR full support $A=0.69315$ drops to $\approx0$ when one cell is removed. Two probes with identical accuracy `0.90` yield $A=0.22175$ vs $0.26417$ (XOR) and `0.00156` vs `0.02256` (AND). Continuous-representation vs discrete-probe quantities are distinct (containment inequalities only, no ordering of differences).
5. **Conventional diagnostics fail to distinguish $A_{\mathrm{repr}}$:** across the frozen 702-evaluation grid, rank correlations with $A_{\mathrm{repr}}$ are low (max `joint_bayes_acc 0.432`; `MI_R1R2_Y 0.368`; `latent_A_add 0.264`; `probe_acc1 0.069`); frozen matched diagnostic pairs give `122` pairs with $|\Delta A_{\mathrm{repr}}|\ge0.01$ (max `0.3081`) at tolerance `0.005`; post-hoc stronger matching including latent $A_{\mathrm{add}}$/$S_{\mathrm{BROJA}}$ leaves `4` pairs at `0.005` (max `ΔA 0.0519`).
6. **Finite-learner link is conditional:** exact identity $U_{\mathrm{finite}}=R(\hat h_A)-R(\hat h_F)=A_{\mathrm{repr}}+\varepsilon_A-\varepsilon_F$; equality to $A_{\mathrm{repr}}$ requires matching excess gaps/oracle learners; $A_{\mathrm{repr}}>0$ is necessary but not sufficient for positive realized fusion utility under finite optimization/capacity.

**Final classification:** **`INSUFFICIENT_IDENTIFIABILITY`** under the frozen Gate-3 hierarchy (not `PROMISING_DISTINCT_PREDICTIVE_DIAGNOSTIC` because core theory established and monotonicity/identifiability fail; not `ESTABLISHED_METHOD_WITH_NEW_APPLICATION` at this decision point because marginal/aggregate pre-training diagnostics cannot identify $A_{\mathrm{repr}}$ — full joint representation-label distribution would reduce to the established conditional projection and is left to prospective A3-8; not `REDIRECTION_REQUIRED` because the mathematical object and counterexamples are valid and verified).

---

## 2. Preflight, skills and historical safeguards

- **Preflight verified:** clean tracked worktree, local = remote HEAD `a9bfa7f4e10edce231910e39e452b6e1ee682dc8`, branch `codex/acmmm-audit`; no Paper A jobs active (only unrelated user `bash` job `15544376` on `cn1278`); `receipts/A3_7_PREFLIGHT_RECEIPT.json`.
- **Skills activated and read** (SHA-256 recorded): source-driven-development `36d95022…`, verification-before-completion `2befe7fc…`, systematic-debugging `4dde5f76…`, execution-efficiency `24239c4c…`.
- **Documents read:** `MEMORY.md`, `AGENTS.md`, planning records (`HANDOFF.md`, `DECISION_LOG.md`, `PROGRESS_TRACKER.md`), A3-4, A3-4R, A3-5, A3-6, A3-6R reports, A2-S9A/B/C conclusions.
- **Historical qualification recorded:** CREMA-D `MSCR_RELEASED` selected epoch 1 before its epoch-3 activation; its FSR penalty never activated at the selected checkpoint on CREMA-D (15/15 cells selected epoch 1). It is used only as retrospective motivation, never fitted or re-analysed as an outcome.

---

## 3. Gate 1 — Adversarial novelty

Full source-by-source matrix: [A3_7_NOVELTY_MATRIX.md](A3_7_NOVELTY_MATRIX.md); receipt `A3_7_GATE1_NOVELTY_RECEIPT.json`.

- **Preserved primary pins and A3-6 references:** MSCR `bba18bae…` (arXiv:2610.24395v2), SynIB `3f3d3b86…` (arXiv:2606.09853), PID `a4d9eef8…` (arXiv:2302.12247v5), EMAP `b14bed3d…` (arXiv:2010.06572), CoMM `f1fc87f8…`; Olbrich DOI `10.3390/e17053501`; BROJA `arXiv:1311.2852`; connected information `physics/0307072`; Banerjee 2025 channel ordering DOI `10.3390/e27010029`.
- **Current 2025–2026 literature reviewed:** Wen et al. survey arXiv:2609.14421; Fang et al. Sensory PID arXiv:2606.00959; InfMasking arXiv:2611.07702; Yang et al. DMIL arXiv:2606.11614; HRIL arXiv:2610.12393; Rheude et al. *Fusion or Confusion?* arXiv:2512.22991 (NeurIPS 2026); Hashmani et al. controllable-MI datasets arXiv:2510.21686; Lin et al. arXiv:2511.14157; *Towards Physics of Multimodal Pretraining* arXiv:2608.05000; plus context works arXiv:2609.10798 and arXiv:2506.20494.
- **Novelty separation:** established theory = conditional KL/I-projection/additive exponential family, clean identity $=S^{(2)}$/A3-6 $A_{\mathrm{add}}$, BROJA nesting/data processing; existing applications = post-hoc EMAP/PID, training methods (SynIB/MSCR/InfMasking/DMIL/HRIL), architecture benchmarks (Fusion or Confusion), controlled-MI datasets; genuinely new opportunity = representation-channel formulation, explicit counterexamples/matched-control falsification and prospective held-out test. No located prior work defines $A_{\mathrm{repr}}$ over modality confusion channels or tests its pre-training fusion-utility prediction. `distinct_novel_theory=false`, `core_established_equivalence=true`, application candidate exists but is identifiability-limited.

---

## 4. Gate 2 — Mathematical feasibility

Full derivations, counterexamples and five-question answers: [A3_7_MATHEMATICAL_FEASIBILITY_REPORT.md](A3_7_MATHEMATICAL_FEASIBILITY_REPORT.md); receipt `A3_7_MATH_FEASIBILITY_RECEIPT.json` (`A3_7_MATH_FEASIBILITY_VERIFIED`, 7/7).

- **Definitions separated:** latent $p_0(x_1,x_2,y)$; discrete-probe $p_K(r_1,r_2,y)$ via independent/asymmetric/class-dependent/correlated confusion channels; continuous-representation $A_{\mathrm{repr}}^{\mathrm{cont}}$ over measurable additive functions; finite-learner $U_{\mathrm{finite}}$.
- **Proved:** projection identity/nonnegativity/zero conditions; clean identity equals max-entropy $S^{(2)}$; data processing for $B$/$I$/Bayes accuracy; deterministic coarsening $M$ nondecreasing; forest-support collapse $A_{\mathrm{repr}}=0$; exact finite-learner decomposition $U_{\mathrm{finite}}=A_{\mathrm{repr}}+\varepsilon_A-\varepsilon_F$ and conditions.
- **Counterexamples verified:** local degradation non-monotonicity with decreasing joint MI (binary table above); identical-marginal correlated-error non-identifiability (XOR/AND); support forest collapse; same-accuracy probe choice; Blackwell chain factorization `1.11e-16`.
- **No assumed equivalence:** discrete-probe, continuous-representation, latent and finite-learner quantities remain distinct; only containment inequalities for deterministic probes and conditional links are asserted.

---

## 5. Gate 3 — Frozen synthetic investigation

Protocol frozen before Gate-3 outcomes (`06b0a015…`); full evidence: [A3_7_SYNTHETIC_EVIDENCE_REPORT.md](A3_7_SYNTHETIC_EVIDENCE_REPORT.md), [A3_7_SYNTHETIC_EVIDENCE.csv](A3_7_SYNTHETIC_EVIDENCE.csv), [aggregate tables](A3_7_AGGREGATE_TABLES.md); receipt `A3_7_GATE3_SYNTHETIC_RECEIPT.json` (`A3_7_GATE3_SYNTHETIC_VERIFIED`, 11/11).

- **Coverage:** all 9 A3-6 mixed-stratum orbits (`26,41,45,59,60,63,67,70,74`) × 2 modality orientations = 18 ordered tasks × 39 channel evaluations = **702 rows**; 0 nonconverged; identity fixture max error `6.76e-9`.
- **Monotonicity:** 28/72 chain sequences material violations (>1e-4), all at level `0→1` on LP-feasible clean orbits; max increases `+0.10642` (LOCAL1/LOCAL2), `+0.07012` (SYM), `+0.04123` (MIXED); $B$ nondecreasing everywhere (max B decrease 0).
- **Correlated controls:** 36/36 groups marginal probe invariance (`max diff 2.78e-16`), max $A_{\mathrm{repr}}$ range `0.327011`; 36/36 >1e-3.
- **Matched controls:** primary `tol=0.005`: 451 pairs within tolerance, **122** with $|\Delta A|\ge0.01$ (max `0.308065`), 0 same-task pairs; sensitivity `tol=0.001`: 419 within, 114 separated. Post-hoc exploratory matching including latent $A_{\mathrm{add}}$/$S_{\mathrm{BROJA}}$: `4` separated pairs at `0.005` (max `0.0519`) and `20` at `0.02` (max `0.0551`).
- **Rank correlations:** no conventional diagnostic close to determining $A_{\mathrm{repr}}$ (best `joint_bayes_acc ρ=0.432`; `MI_R1R2_Y 0.368`; `latent_A_add 0.264`; `probe_acc2 0.168`; `probe_acc1 0.069`; `latent_S_BROJA −0.205`).
- **Asymmetric orientation effects:** modest on average (`mean |ΔA|=0.0015`, max `0.0107`, 3/81 >0.01).
- **Classification:** frozen hierarchy → **`INSUFFICIENT_IDENTIFIABILITY`**.

---

## 6. Gate 4 — Independent verification and decision

`A3_7_GATE4_VERIFIED` (12/12 checks; `receipts/A3_7_GATE4_VERIFY_RECEIPT.json`; zero production imports).

- Independent gauge-fixed additive-logit optimizer recomputed all **702 rows**: max $A$ error `3.70e-11`, max metric error `0.0` (B, probe accuracies/MIs, joint Bayes accuracy/MI).
- Maximum-entropy identities recomputed on 9 clean orbits: max $A$ error `4.88e-13`, max pairwise-marginal mismatch `1.13e-9`, max entropy-gap error `1.42e-11`; $A_{\mathrm{add}}\le S_{\mathrm{BROJA}}$ 9/9.
- Gate-2 counterexamples independently regenerated and matched; chain factorization `1.11e-16`; classification hierarchy reconstructed; summary counts, chain violations, CORR range, matched pair counts, Spearman correlations all reconstructed (`0` errors at stated tolerances).
- Tamper rejection: four real tampers (CSV row $A$, receipt classification, Gate-2 degradation sign, maximum-entropy table value) all detected.
- **Final classification confirmed:** **`INSUFFICIENT_IDENTIFIABILITY`**.

---

## 7. Separate verdicts

| Dimension | Verdict | Evidence / qualification |
|---|---|---|
| Implementation/verification defects | **NONE** (`A3_7_GATE4_VERIFIED`, 12/12) | All fixtures, optimization, counterexamples, decisions and tampers verified |
| Novelty of core math | **ESTABLISHED_THEORY / APPLICATION-LEVEL NOVELTY** | Conditional KL/additive excess; clean identity $=S^{(2)}$; no new general theorem; new representation-channel formulation/benchmark |
| Mathematical feasibility/definitions | **VALID WITH COUNTEREXAMPLES** | Projection, support and finite-learner identities proved; non-monotonicity and non-identifiability demonstrated |
| Monotonicity under local stochastic degradation | **REFUTED IN GENERAL** | Binary local counterexample; 28 Gate-3 material violations; $B$/MI/accuracy monotone, $A_{\mathrm{repr}}$ not |
| Identifiability from marginal confusion matrices | **INSUFFICIENT** | Identical-marginal XOR/AND counterexamples; CORR 36/36 groups max range 0.327 |
| Conventional cheap diagnostics vs $A_{\mathrm{repr}}$ | **FAIL TO DETERMINE** | Low rank correlations; 122 frozen matched separated pairs; post-hoc 4 including latent A/BROJA |
| Support/probe/continuous distinctions | **NOT EQUIVALENT** | Forest collapse; same-accuracy probes differ; continuous vs discrete containment only |
| Finite-learner utility link | **CONDITIONAL ONLY** | Exact decomposition $U=A_{\mathrm{repr}}+\varepsilon_A-\varepsilon_F$; oracle/matching/consistency conditions; retired A3-6R optimization caveat retrospective |
| Overall A3-7 classification | **`INSUFFICIENT_IDENTIFIABILITY`** | Frozen Gate-3 rule; core established; marginal/aggregate diagnostics insufficient; full-joint estimation left to prospective A3-8 |

---

## 8. Limitations, resources and stop boundary

- **Limitations:** synthetic finite 3×3/3-class discrete probes; continuous-representation quantity defined/proved relationally but not numerically simulated; support counterexample is exact binary/mathematical; finite-learner utility not empirically trained here (proposed for A3-8); literature search adversarial but not exhaustive beyond current 2025–2026 sources; non-significant controls are not reported as equivalence; A3-4R/A3-6R are retrospective only.
- **Resources:** CPU-only; total recorded CPU `~0.13` core-hours conservatively including preserved failed/diagnostic attempts (`~0.044` successful main runs Gate 2/3/4; cap `30`), `0` GPU-hours; private stage `paper_a-a3_7` `~66,700` bytes apparent (`412 KiB` du; cap `2 GiB`); public new files `<1 MiB`; `0` new binary downloads (reused A3-6 local refs; cap `30 MiB`); `0` datasets, installs, neural training, sealed access; seeds exactly `[42,1027,3407,67,666]`.
- **Prospective next step:** [A3_7_PROSPECTIVE_A3_8_DESIGN.md](A3_7_PROSPECTIVE_A3_8_DESIGN.md) — held-out task/channel families, competitive cheap baselines, matched-capacity finite learners, explicit falsification criteria; no execution in A3-7.
- **Explicit STOP after A3-7.** No manuscript, ICME, Paper B, new datasets, installs, neural training, sealed access, or force-push.
