# TIL-1P Final Report — HAC Representation-Interface / Readout Retrospective Diagnostic

**Date:** 2026-12-18
**Branch / Worktree:** `codex/acmmm-mm11` / `.work/acmmm-mm11`
**Stage:** TIL-1P only (P0 implementation audit, P1 synthetic qualification, P2 HAC interface extraction/fidelity, P3 frozen factorial assessment, P4 independent verification). Historical TIL-1H decision **`HAC INTERACTION NOT ESTABLISHED`** preserved; **TIL-2 remains blocked**.
**Final Decision (exactly one of the five frozen outcomes):** **`MIXED OR INCONCLUSIVE EVIDENCE`**

## 1. Summary

TIL-1P tested whether weak HAC interaction utility could be explained by (a) representation/timing loss from historical global pooling and 24-fps timing (`representation_screen`) or (b) readout-limited accessibility under the historical feature interface (`readout_screen`), using frozen LODO configurations (`AC_TO_HUMAN`, `HC_TO_ANIMAL`, `HA_TO_CARTOON`), four representation interfaces (`R00/R10/R01/R11`), seeds `0..4`, and the versioned approved-only readout implementations in `models_v3p.py`.

- **P0 PASS:** confirmed two historical implementation defects (residual extension hardcoded to `add_cap` rather than source-selected additive; unapproved MRO trained) and fixed them only in new versioned code; historical artifacts preserved.
- **P1 PASS:** synthetic 10-regime analytic-oracle qualification passed all frozen G1–G10 gates after preserving and fixing the first-run oracle bug; independent replay `16,020` checks (`max_abs_diff=2.432e-11`) and `17/17` negative tests passed.
- **P2 PASS:** constructed and verified `R00/R10/R01/R11` feature interfaces; clean job `15448553` processed `3357/3357` clips with zero failures; R00 historical parity exact `0.0`; corrected physical timing uses decoded PyAV PTS + SoundFile metadata without interpolation/time warp; native temporal features flatten spatial/frequency axes and do not claim cross-modal bin-level correspondence.
- **P3:** frozen pre-score protocol was committed before scoring (`1b374f058697208e1dae99666d022a1884fbc4fd`); full assessment job `15448592` completed all 60 folds (3 configs × 4 interfaces × 5 seeds) in `00:33:52` exit `0:0`. No implementation/fidelity failure occurred.
- **P4 VERIFIED:** independent replay matched `96,767` value checks (`96,239` core checks exact `0.0`; `528` seed-0 provenance forward checks max `7.629e-06`), `61` gate checks, all `23/23` P4 negative/audit tests passed, and complete suites passed (`acmmm/til/tests` `99/99`; `acmmm/tests` `164/164`).

**Screening outcome:** `representation_screen=false` (all three representation-enrichment contrasts passed all four criteria in `0/3` configs) and `readout_screen=false` (both alternate readouts passed in `0/3` configs). Because partial positive signal rows exist by the frozen definition (source `timing_global` positive in all three configs; target `pooling_official` positive for AC/HA; target combined positive for HA; readout low-rank source AC/HC and target AC/HC/HA positive), the frozen precedence rule 5 yields **`MIXED OR INCONCLUSIVE EVIDENCE`**.

## 2. Key P3 Findings (detail in `TIL_1P_INTERACTION_RESULTS.md`)

- **Source primary interaction (`I` for `int_erm` vs selected additive):** R00 means `-0.0047/-0.0086/+0.0043`; R10 `-0.0266/-0.0232/-0.0222`; R01 `+0.0029/+0.0036/+0.0135`; R11 `-0.0177/+0.0120/-0.0259` (AC/HC/HA). Native temporal features generally did not improve source interaction utility; corrected physical timing gave small positive source gains in all configs (`timing_global` means `+0.0076/+0.0122/+0.0092`, positive `4/5,5/5,4/5` seeds), below the frozen `>=0.02` gain/new-I thresholds and without the required total-utility increase.
- **Target descriptive (`target_assess`, not used for qualification):** mixed signs; e.g., `I` R00 `+0.0407/+0.0310/+0.1025`; R10 `+0.0845/-0.0771/+0.2003`; R11 `+0.0273/-0.0571/+0.1782`, with high group/seed variability; no post-hoc target tuning or selection was performed.
- **Factorial contrasts:** no predeclared representation contrast met all criteria in `>=2/3` configs. `pooling_official` source means `-0.0219/-0.0147/-0.0265`; `timing_global` source means `+0.0076/+0.0122/+0.0092`; `combined_native_corrected` source means `-0.0130/+0.0206/-0.0302`.
- **Readout screen under R00:** `lowrank_bilinear` mean source `ΔI` `+0.0083/+0.0047/-0.0137`; `frozen_selected_add_plus_res` `+0.0043/+0.0075/-0.0018`; neither reached `>=0.02` gain and absolute interaction threshold. Under temporal interfaces the low-rank readout degraded strongly in NLL (`I_lowrank` source R10 `-0.3031/-0.1935/-0.2054`).
- **Diagnostics:** all `480` temperatures finite/positive, inside frozen `[-3,3]` log bounds (`T` range `0.955246..2.558969`, `0` boundary/near-flat flags); EMAP/CC/group-paired diagnostics persisted and replayed; CC shifts mostly negative for `int_erm`; all donor/role-closure checks passed.
- **Interpretation caution:** failure of these frozen screens is not proof that HAC lacks interaction information; it reflects the tested frozen interfaces/readouts, finite sample/seed variability, and unresolved benchmark limitations (rotating LODO development evidence, ambiguous physical group independence/duplicate clusters, official vs corrected timing discrepancy, no cross-modal one-to-one native bin correspondence).

## 3. Deliverables

- `acmmm/til/TIL_1P_IMPLEMENTATION_AUDIT.md` (P0)
- `acmmm/til/TIL_1P_SYNTHETIC_QUALIFICATION_REPORT.md` (P1)
- `acmmm/til/TIL_1P_FEATURE_FIDELITY_REPORT.md` (P2)
- `acmmm/til/TIL_1P_PRE_SCORE_PROTOCOL_FREEZE.md` (P3 frozen contract, SHA-256 `c7324bbaff0b1858973ffb900cef691c549b2ece1f9725f40472ca39c61a7d06`)
- `acmmm/til/TIL_1P_INTERACTION_RESULTS.md` (P3 results)
- `acmmm/til/TIL_1P_INDEPENDENT_VERIFICATION_REPORT.md` (P4)
- `acmmm/til/TIL_1P_FINAL_REPORT.md` (this report)
- Code: `acmmm/til/baselines/models_v3p.py`, `acmmm/til/diagnostics/til1p_p0_audit.py`, `til1p_synthetic_qual.py`, `til1p_hac_assessment.py`, `acmmm/til/adapters/hac_timing_adapter.py`, `acmmm/til/diagnostics/til1p_hac_representation_extract.py`, `acmmm/til/verification/til1p_synthetic_replay.py`, `til1p_hac_replay.py`, and tests under `acmmm/til/tests/`.
- Private artifacts (all outside Git under `acmmm-data/til1p-results/`): synthetic clean/failed-run artifacts, P2 feature arrays/interface manifest/smoke/full receipts, P3 private/public assessment JSONs (`38707de2...`/`2b93c827...`), private prediction NPZ (`09491429...`), `60` per-fold model state files (`2,450,208,749` B), preserved pre-`sd`-fix JSONs, P4 replay receipt (`5ff8cfa9...`), and all Slurm logs.
- Public-safe repo commits: P0 `649998b8...`, P1 `895c9951...`, P2 `797607a6...`, P3 freeze `1b374f058697208e1dae99666d022a1884fbc4fd`; **P4 final public milestone commit `294c330accfd4cb04d8bff8e4d7f41574e0272c1` pushed and verified on `origin/codex/acmmm-mm11`** (documentation closeout commit follows this report; verify `git rev-parse origin/codex/acmmm-mm11`).

## 4. Resources and Compliance

All TIL-1P work stayed within ceilings (`4` aggregate A6000 GPU-hours, `16` CPU-core-hours, `10 GiB` additional persistent storage, max `2` concurrent A6000 GPUs, zero new dataset/checkpoint downloads, zero new package installs):

| Stage | Slurm jobs | Slurm CPU-coreh | Slurm GPU-h | Notes |
|---|---|---:|---:|---|
| P1 | `15447949` (failed), `15447963` (clean) | `0.4411` | `0` | 4 CPUs each; failed run preserved |
| P2 | `15447993,15448028,15448092,15448125,15448326,15448390,15448550,15448553` | `1.1294` | `0.2953` | includes failed/cancelled/debug/smoke/full |
| P3 | `15448586` (profile), `15448592` (full) | `2.4044` | `0` | 4 CPUs; profile `132s`, full `2032s` |
| P4 | `15448649`, `15448657` | `0.3189` | `0` | 4 CPUs each; includes both successful replay jobs |
| **Total Slurm** | `14` jobs | **`4.2939`** | **`0.2953`** | within `16` CPUh / `4` A6000 GPUh |

- Additional local interactive CPU used for development/tests/analysis is not metered by Slurm; a conservative estimate is `<= ~2` extra core-hours (from short test/replay/analysis commands), so cumulative TIL-1P CPU is `~6.3/16` coreh worst-case and remains within ceiling.
- Private TIL-1P root total `3,353,237,080` B (`3.123 GiB` apparent) of `10 GiB` additional persistent storage: `assessment_v1` `2.345 GiB` (including `60` state files `2,450,208,749` B and preserved pre-fix JSONs), `features_v1` `0.769 GiB`, synthetic clean/failed `~10 MiB`, logs `~73 KB`.
- No new dataset/checkpoint downloads, no raw/private data committed, no historical files changed/deleted, no TIL-2 work.

## 5. Final Position

**TIL-1P COMPLETE — FINAL DECISION: `MIXED OR INCONCLUSIVE EVIDENCE`.** Both frozen representation and readout screens failed, with partial positive signals preventing the hypothesis-not-supported branch under the frozen precedence. **TIL-2 remains blocked; stop after TIL-1P pending researcher review.**
