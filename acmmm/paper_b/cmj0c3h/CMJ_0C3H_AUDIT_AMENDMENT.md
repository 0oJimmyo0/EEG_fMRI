# CMJ-0C3-H-P Audit Amendment — Independent Review of CMJ-0C3-P and Scope of Intervention Headroom Qualification

**Stage:** CMJ-0C3-H-P — Intervention Headroom Qualification (preparation only)
**Status:** `PREPARATION_ONLY_AWAITING_RESEARCHER_APPROVAL`
**Base/expected HEAD:** `7e1695a31674bee5a7de76b2463a8543664cb9ea` (verified equal to `origin/codex/acmmm-robust-fusion` at start)
**Preservation statement:** The original CMJ-0C3-P draft, its verification receipt, all historical receipts and all frozen CMJ-0C2 outcomes are preserved unchanged. This amendment records independent-review findings and governs only the new CMJ-0C3-H-P preparation; it does not retroactively edit `acmmm/paper_b/cmj0c3/` or `acmmm/paper_b/cmj0c2/`.

## 1. Disposition of prior stages

- **CMJ-0C3-P preparation accepted.** Its deliverables, 12 unresolved decisions and 27/27 preparation verification remain in force as historical records.
- **CMJ-0C3-E deferred** because of unresolved novelty/preemption risk identified in the CMJ-0C3-P literature review and mathematical analysis. No CMJ-0C3-E execution is authorized or initiated.
- **Current purpose:** qualify task-aware intervention headroom using existing frozen artifacts before committing to further reliability, reconstruction or adaptation development. This is a diagnostic, CPU-first qualification, not a new deployable method claim.

## 2. Independent-review findings and required amendments for future protocols

### 2.1 Incident-edge maximum aggregation creates pre-normalization ties and attribution ambiguity

**Finding.** CMJ-0C3-P proposed C2 node evidence as the maximum over the six incident directed pairwise edge residuals:

`E_2,m = max_{j != m} { e_{m<-j}, e_{j<-m} }`.

Because each directed edge score `e_{i<-j}` enters the maximum for both endpoint nodes `i` and `j`, a single dominant edge `e_{a<-b}` can be the maximum for both nodes simultaneously. Before per-node normalization, this produces equal node evidence `E_2,a = E_2,b` (and after normalization can still produce tied ratios whenever normalizers or edge patterns coincide). The argmax modality is then determined by an arbitrary canonical tie rule rather than by distinct node evidence. Maximum aggregation also discards distributed fault-signature evidence across multiple incident edges, making node attribution depend on one extreme residual.

**Future amendment.** Any future C2 protocol (and any CMJ-0C3-H-E use of pairwise graph attribution, if added later) must evaluate at least:

- **`incident_mean` aggregation:** mean of all six incident directed edge scores for node `m` (three target-`m` edges `m<-j` plus three donor-`m` edges `j<-m`), optionally after the predeclared edge calibration/scaling; and
- **`incoming_mean` aggregation:** mean of the three incoming target-`m` edges `m<-j`, `j != m` (equivalently, the three predictors whose target embedding is modality `m`), which does not assign a corrupted donor's effect symmetrically to clean target nodes.

Legacy maximum aggregation may be retained only as an explicitly labeled comparator, never as the sole C2 primary rule. Aggregation choice, edge standardization and tie handling remain unresolved decisions for a future C2 protocol and must not be silently adopted. The original CMJ-0C3-P draft and its unresolved `PAIR-GRAPH-01` are preserved unchanged.

### 2.2 Existing E3/S3 recovery thresholds are poorly motivated against near-oracle quality-guided ridge

**Finding.** CMJ-0C3-P proposed E3/S3 recovery gates requiring a `+0.03` F1 gain over the strongest matched control, where the control set includes quality-guided ridge (`predicted_latent_ridge_quality_guided`). In CMJ-0C2, quality-guided ridge already achieved near-oracle recovery on multiple conditions (for example, `EEG_dropout` F1 `0.654712` and `EEG_noise` F1 `0.654718` in the E/S table, and it was the strongest control on six of the eight E/S conditions). Requiring a further `+0.03` gain over a near-oracle baseline on existing EEG/EOG corruptions conflates reliability improvement with baseline saturation, yields an arbitrarily strict bar, and provides little information about whether a mechanism has useful task headroom. It also mixes existing corruptions where quality detection is extremely strong with quality-insensitive failure modes.

**Future amendment.** Any future recovery/reliability protocol should separate:

- **Non-inferiority on existing EEG/EOG corruptions** relative to quality-guided ridge/strongest reference: require that the deployable arm is not worse than the reference by more than a predeclared non-inferiority margin `delta` (e.g., point estimate lower 95% CI bound above `-delta`, or a predeclared paired CI rule). The margin and one- versus two-sided formulation are unresolved and must be approved before execution.
- **Superiority on quality-insensitive conditions** (e.g., CMJ-0C3-P's proposed quality-insensitive suite Q or separately approved conditions) where quality-only C0 has no systematic signal; require a predeclared paired gain threshold and CI support.
- **Clean preservation** (clean deficit and clean false-positive rate) as a separate mandatory requirement.
- **Action/headroom diagnostics** (this CMJ-0C3-H-P protocol) reported separately from deployable gates; never use oracle or label-informed diagnostics as deployable evidence.

The original CMJ-0C3-P E3/S3 wording, thresholds and unresolved `GATE-01` are retained unchanged for historical traceability; no CMJ-0C3-E execution is authorized.

### 2.3 Corruption-oracle replacement is not a theoretical upper bound

**Finding.** CMJ-0C2 and CMJ-0C3-P refer to clean-latent replacement / corruption-oracle interventions in ways that can invite misinterpretation. CMJ-0C2's clean-latent replacement oracle replaces the true corrupted modality embedding with the true clean embedding and matches the clean-stream Source-Only logits (parity `0.0`). That is a **reference intervention**, not a theoretical upper bound on achievable performance:

1. It returns the frozen model's clean-stream Source-Only predictions, which still have classification errors and are not optimal for any metric.
2. The action space is restricted to replacing one modality in a frozen latent with frozen gates/classifier; other actions (masking, partial blending, different modality actions, task-aware selection, or model adaptation) could perform better on task loss or Macro-F1.
3. Clean-latent replacement requires access to the uncorrupted signal and is non-deployable; corruption-oracle target selection requires knowing the corrupted modality and is also non-deployable for unknown corruptions.
4. Per-epoch label-informed oracle selection still operates within a fixed action set and frozen model; it can overfit validation labels and does not bound what an adapted model or richer action space could achieve.
5. The single-modality corruption conditions and 20 validation participants are finite samples; no universal upper-bound claim is justified.

**Required terminology:** call these **diagnostic references/headroom probes**, never “theoretical upper bounds,” “achievable deployable performance,” or “oracle evidence of deployability.” Label-informed task-loss oracle results must be clearly separated and never used as deployable evidence.

### 2.4 Preserve original draft, historical receipts and frozen CMJ-0C2 outcomes

- CMJ-0C2 frozen outcomes remain **P PASS, R PASS, D PASS; L FAIL, E FAIL, S FAIL**; its protocols, results, reports and receipts are unchanged.
- CMJ-0C3-P original draft, literature review, mathematical analysis, gap report, protocol proposal, audit and 27/27 verification receipt under `acmmm/paper_b/cmj0c3/` are unchanged; this amendment is stored in the new directory `acmmm/paper_b/cmj0c3h/`.
- Historical failed logs and provisional receipts remain preserved privately; no historical failures or frozen results are rewritten or deleted.
- No refitting, new feature extraction, validation rescoring, dev_test/sealed access, CMJ-0C3-E, CMJ-0M, online adaptation or SIGReg work is authorized by this preparation.

## 3. Audit-closeout checks performed in CMJ-0C3-H-P

- Read `AGENTS.md`, root `MEMORY.md`, CMJ-0C2/0C3 protocols, reports, gap report and verification/score/model receipts.
- Verified base/expected HEAD and remote equality at start: `7e1695a31674bee5a7de76b2463a8543664cb9ea`.
- Verified public historical hashes (CMJ-0C3-P and CMJ-0C2) remain unchanged; original draft preserved.
- Verified private artifact availability/provenance read-only without loading validation labels or performing feature extraction/refit/scoring; details and counts are in `CMJ_0C3H_READINESS_REPORT.md` and `CMJ_0C3H_PREPARATION_VERIFICATION.json`.
