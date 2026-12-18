# P5-A — Confirmatory Validation Strategy Comparison and Recommendation

Status: **P5-A preparation and read-only audit only (2026-12-18); no
execution, locked/development access, acquisition, extraction, role release,
fitting or scoring.** Starting verified commit
`6caa52f7842ea94cab95b9e2896034e0ed773e93` on `codex/t0-transfer`, draft PR #3.
P4-S0 is accepted as **NO-GO under current authorization**; all previous
qualification decisions/receipts are preserved. This document compares three
validation strategies and recommends one next executable stage with exact
authorization requirements.

## 1. Current evidence and constraints

- **Discovery evidence:** P1–P3 and P4-B0 are same-cohort discovery results on
  the verified NeuroBOLT training-role caches (12 participants/15 scans). P3
  found negative representation-by-allocation interaction across 32 cells
  (`I=-0.07283..-0.02664`, 9–12/12 negative participants), with B1440 primary;
  P2 showed sampling sensitivity and P4-B0 B360 fixed-complexity failed
  (`I=-0.00516`, 8/12 negative; absolute df 14.4→3.6). No independent external
  validation result exists; P4-B0 does not isolate causal supervision budget.
- **Role/exposure audit (P5-A):** immutable participant-disjoint split is 12
  training/15 scans, 5 **exposed** development/6 scans, 5 **locked-test**/8
  scans. No authorized/recorded prior experiment accessed locked-test
  outcomes; development is fully exposed and excluded from confirmation. Details
  in [P5A_LOCKED_TEST_EXPOSURE_AUDIT.md](P5A_LOCKED_TEST_EXPOSURE_AUDIT.md).
- **External ds006040:** P4-S0 is accepted **NO-GO** under current
  authorization: technical eligibility is `UNKNOWN` from metadata alone, exact
  B1440/N3 fails arithmetically, committed ACM MM docs show 16/28 participants
  previously exposed and 12 sealed/unavailable, and ≥20 eligible /≥10 untouched
  evaluation is not currently met. Conditional role feasibility, selection-bias
  and continuing-need audit are in
  [P5A_EXTERNAL_ROLE_FEASIBILITY.md](P5A_EXTERNAL_ROLE_FEASIBILITY.md).
- **Decision standard:** prefer a next executable stage that is faithful to
  the central representation × allocation question, respects role/exposure
  isolation, has bounded honest inference, and does not require unauthorized
  cross-project release or acquisition.

## 2. Comparison of validation strategies

| Dimension | **A. Frozen NeuroBOLT held-out internal confirmation** | **B. Conditional ds006040 external validation after cross-project release and technical qualification** | **C. Discovery-only ICME submission with transparent limitations** |
|---|---|---|---|
| Scientific value | Direct prospective held-out test of the discovery-informed primary interaction on 5 untouched same-release participants/8 scans; tests whether the P1–P3 effect transfers to unseen participants within the same cohort/site/atlas/TR. Does not test acquisition-site/task/reference/preprocessing transportability (26-ch, 200 Hz, 2.1 s, release-direct unchanged) | Highest potential generalizability: truly separate site/cohort/release (SKKU vs VU), new participants, rest EO/EC; but 16/28 exposed training pool vs 12 sealed evaluation pool is nonrandom/unbalanced and technical eligibility is UNKNOWN; matched 19-ch/5000-Hz/TR2.0/FASTR+PAS fresh features and 19-channel discovery bridge add transport/protocol complexity. Only rests on 12 sealed candidates for ≥10 untouched eval | No new data risk or execution; preserves the entire verified discovery evidence (P1–P3 + P4-B0). Cannot claim held-out or independent confirmation; paper scope is bounded same-cohort discovery mechanism/decomposition with explicit P2 sampling sensitivity and P4-B0 caveats |
| Implementation fidelity | **Highest:** exact P0/P3/T1 verified 26-channel/200 Hz/16-s 0.5-Hz upstream contract, release-direct DiFuMo-64 targets, TR 2.1 s, frozen fixed Ridge readout, verified official CBraMod/LaBraM checkpoints/caches, four P0/P3 folds, BIBD fullsup design and selected-alpha/fixed-complexity controls can be frozen without changing scientific contract. Exact official paper reproduction remains partial/blocked (paper split intersects locked test; historical environment/cache caveats), but P5-B tests the same project-matched contract as discovery. Test features/targets require fresh pinned extraction/checksum/readiness receipts | **Lower / more deviations:** requires new 19-channel standard-10–20 montage (fresh frozen features; pooled 26-ch cannot convert), 5000-Hz original derivative/FASTR+PAS/reference lineage, native TR 2.0 s (120 frames 240 vs 252 s), fMRIPrep MNI BOLD/confounds DiFuMo extraction, and mandatory matched NeuroBOLT discovery bridge **before** external outcome scoring. P4-S0 source contradictions (channel count/trigger/duration) require empirical resolution. P4-S0 NO-GO cannot be bypassed by this proposal | **Highest fidelity to already verified outputs:** reuses committed P1–P3/P4-B0 results unchanged, no new extraction/fitting; no new implementation risk. Scope/claims limited accordingly |
| Statistical power / inference | **Low / insufficient for population claims:** n=5 independent locked-test participants; participant-level t planning proxy (P3 SD .03752) MDD80 ≈.0631 two-sided / .0510 one-sided; nominal power at .01–.05 ≈7.5–61.4% two-sided; exact sign-flip min one-sided p=.03125 (all 5/5 negative), two-sided min p=.0625 (cannot reach α=.05 two-sided); bootstrap n=5 has only 126 distinct resamples and is coarse/descriptive; 4/5 negative cannot reach exact one-sided α=.05. Five held-out participants are not an independent external cohort; no adequate-power claim. Exact-test resolution/reporting rule frozen in SAP | **Potentially better if it passes:** nominal 10–12 evaluation participants (P4 protocol planning n=12 MDD80 ~0.030 under P3 SD proxy; n=10 ~.033), but actual eligible count is UNKNOWN, sealed attrition tolerance is ≤2/12, and participant composition is nonrandom/quality-unknown; even if ≥10/10 eligible, power is modest and population/training-pool uncertainty remains. Selection bias/non-exchangeability from exposed-vs-sealed role split limits population inference | **No new inferential precision:** only existing discovery same-cohort evidence; overlapping folds/draws/windows are descriptive, no independent confirmation or external transport claim. Transparent limitation/publication scope narrower |
| Publication scope | Can add a bounded prospective **held-out internal confirmation** with explicit n=5/exact-test/uncertainty limitations; still not external-cohort or generalizable transport claim, and still limited to one cohort, two primary families, one atlas/readout setting. If result positive all-5-negative, adds meaningful but limited confirmation; if null/inconclusive, cannot rescue with controls or dev | Could support a stronger **external-cohort** claim if all governance/technical/matched-bridge gates pass and evaluation ≥10 sealed participants remain untouched; but current authorization/exposure/technical blockers make it non-executable now. Risk of selective/biased external claim if selection nonrandom; requires explicit disclosure and conditional interpretation | Reports discovery mechanism/decomposition transparently with P2/P4-B0 caveats; no external/held-out confirmation. Suitable fallback if locked-test access is denied/withheld or if resource/timeline priority favors honest narrowing; reviewers may require independent validation for strong general claims |
| Resource cost | **Low/bounded:** existing training features/caches reused; locked-test future access limited to 5 participants/8 scans (~354,483,104 B estimated raw if not already local; ≤1 GB cap proposed); frozen test feature extraction GPU ≤0.5 A6000 GPU-h (single bounded job, no training/new checkpoints; 3 neural models estimated ~119 s compute at historical D1 rate); CPU ≤8 CPU-core-h (768 outer/1,152 Arm-A inner fits + independent replay; expected ~1–3 CPU-h class based P3 332 s wall/960 units); peak storage ≤5 GiB. No external dataset/governance negotiation beyond locked-test authorization | **High / uncertain:** P4-S0 Q0 644 objects/466,843,377 B and Q1 224 objects/16,190,249,905 B qualification payload; ≤40 GB peak storage, ≤4 CPU-h qualification; plus fresh 19-ch features/bridge/external test ≤24 CPU-h/≤0.5 A6000 GPU-h; plus cross-project governance/ACM release and possible Q0→Q1/ECON expansion; longer timeline and many stop gates | **Zero new data/compute cost:** no acquisition, extraction, GPU, or new fitting; only writing/public-safety work within existing artifacts. Could be completed fastest |
| Risks / failure modes | One-shot test lock consumed; low power/inconclusive or all-5-negative could be overclaimed if wording not bounded; discovery-informed condition selection/winner's curse; any test leak or dev use invalidates; code/feature extraction errors on test scans (guarded by fresh readiness/parity/independent replay); public exposure of test details must stay private | Current P4-S0 NO-GO/authorization failure; no release of 12 sealed participants; technical eligibility attrition >2 causes stop; cross-project exposure/selection bias/nonrandom role split; 16 exposed training pool may have quality flags; matched 19-ch bridge/feature/atlas/timing gates fail; high resource cost; ACM active branch policy preserves sealed splits; risk of overclaiming external generalization from conditional biased pool | Scientific scope limited; no held-out confirmation may weaken publication venue fit/claims; risk understating that discovery is robust only same-cohort; cannot answer independent transportability question |

## 3. Recommendation: one next executable stage

**Recommend Strategy A as the next executable stage: P5-B bounded, frozen,
one-shot NeuroBOLT locked-test internal confirmation**, while preserving
P4-S0 NO-GO and keeping Strategy C as the transparent fallback if locked-test
authorization is not granted. Strategy B remains conditional/proposal-only
until an explicit cross-project release and P4-S0 technical qualification
change its authorization status; it is not recommended for execution now.

**Why A:** it is the only currently feasible stage that adds genuinely new
prospective held-out participant evidence while preserving implementation
fidelity to the verified discovery contract, bounding resources, and avoiding
unauthorized cross-project release/acquisition. Its limitations are severe and
must be stated up front: five same-cohort participants, exact-test resolution
minimum one-sided p=.03125 / two-sided p=.0625, low power, discovery-informed
condition selection, no external-cohort or population claim. A positive
bounded result would be reported as `INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED`
under the prespecified SAP; a null/inconclusive result is reported honestly
and is not rescued by C-fixed/B720/controls or development data.

### Exact authorization requirements requested for P5-B (not granted by P5-A)

P5-A explicitly requests **separate** reviewer authorization for only:

1. **Role/test access:** access to the **5 locked-test NeuroBOLT participants /
   8 locked-test scans** of pinned release revision
   `dcec0d2c7fb2e8902b54f5b0245e847667937ea4` (official code
   `b51b966516a9b0c0a87e6ee6a7b997101a443394`), after a fresh PASS readiness
   receipt freezes this protocol/SAP/code/config/seeds/role manifest digest,
   source hashes, checkpoint hashes and exact private 8-scan allowlist. Only
   source files required for the frozen contract (EEG `.set`/`.fdt` and
   release-direct DiFuMo-64 targets; 24 objects estimated **354,483,104 B** if
   transfer is needed) may be accessed. **Zero development-role signal/feature/
   target/prediction/outcome/private-manifest access** (development exposed;
   excluded completely). No external dataset/ds006040/ds003768 access; no ACM
   MM modification or private/sealed data access.
2. **Frozen one-shot execution only:** allow frozen feature/target extraction
   for locked test (CPU band power; GPU frozen inference only using existing
   verified checkpoints, **0 new checkpoints, 0 training/fine-tuning**), then
   the single prespecified 768-outer/1,152-inner-Ridge target configuration
   (`B=1440` primary Arm A BP vs PT; prespecified Arm C-fixed and B=720
   controls), common-reference NMSE/evaluation, and independent replay. No
   exploratory sweep, condition/draw/budget/arm/feature switch, extra
   checkpoints/training, test-based QC exclusion/replacement, or post-test
   tuning. No development-role use in any fit/selection/QA/reference.
3. **Bounded resources:** transfer cap **≤1,000,000,000 B** only if test files
   are not already local; peak private storage **≤5 GiB**; CPU cap
   **≤8 CPU-core-hours** including readiness/tests/fits/independent replay/
   postverify; GPU cap **≤0.5 A6000 GPU-hour**, one bounded job maximum, no
   training/new checkpoints; no Slurm/GPU jobs during P5-A. All raw data,
   private manifests, test predictions/targets, per-participant mappings and
   logs remain outside Git under a fresh owner-only private namespace; public
   outputs anonymized aggregate only.
4. **Evaluation isolation/verification:** fail-closed role guard rejecting
   development/locked-test access outside designated isolated paths; test
   targets never in scaling/selection/training reference/fitting; readiness
   receipt PASS before any test signal/target read; synthetic parity/negative
   tests; predictions archived/checksummed; independent post-verification
   replay and privacy audit; one-shot scoring; stop after P5-B decision report.
   Any readiness/technical/QA/replay failure causes immediate stop/review,
   preserving receipts and no retuning.
5. **Explicitly excluded from P5-B request:** access to the 12 sealed ds006040
   participants or any ds006040 payload; ACM MM changes/private data; model
   training/fine-tuning/new checkpoints; external cohort acquisition; use of
   development data; condition selection or threshold lowering after test
   access; automatic progression to external validation or manuscript claims
   beyond bounded internal confirmation.

P5-A stops here. No P5-B or other execution begins until that separate explicit
authorization is recorded in `CURRENT_STAGE.md` and a fresh readiness receipt
passes.
