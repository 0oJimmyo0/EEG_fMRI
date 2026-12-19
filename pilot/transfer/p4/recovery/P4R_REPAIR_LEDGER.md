# P4-R — Repair and Historical-Failure Ledger

Preserves P4-B1 original failure and receipt unchanged. P4-R is an independent
audit/diagnostic implementation; it does not overwrite the original
`p4b_qualify.py` or `P4B_B1_QUALIFICATION_RECEIPT.json`.

## A. Original P4-B1 implementation defects (recorded; original evidence preserved)

These defects were found by independent audit of `p4b_qualify.py` against
official EEGLAB/NATVIEW/MNE semantics and actual acquired files. They are
classified in `P4R_IMPLEMENTATION_AUDIT.md`; no original receipt was edited or
silently repaired.

| ID | Defect | Classification | Original consequence | Independent corrected diagnostic |
|---|---|---|---|---|
| P4R-D1 | Did not enforce boundary-restoration residual; used boundary shift condition `b < t` instead of official EEGLAB `event.latency > region_start = b + 0.5`; did not enforce retained R128 monotonic/duplicate order | Material timing-eligibility defect | Reported 37/40 timing-valid sessions although 37/40 have nonconstant reconstruction residual (range median 1,345.5 samples, max 20,055); residual recorded only | **3/40 sessions (3/22 participants)** timing-valid under constant-crop residual range ≤0.5 sample; 37 fail residual consistency |
| P4R-D2 | Described C0 as established from count consistency; no explicit C0/C5 provenance gate | Material provenance overstatement | C0 treated as decided; only 38/40 sessions have all four count fields 288; paper says first 5 volumes discarded; official NATVIEW source has no dummy policy | `c0_established=false`, status `count_consistent_only_not_independently_established`; open blocker |
| P4R-D3 | Boundary loop silently skipped all nonfinite/nonpositive durations (`if isfinite and >0`) | Fail-open robustness defect; no actual non-New-Segment invalid duration found | Actual only 18 `New Segment` NaN at latency~1; 0 invalid removal durations | Fail-closed parser allows only start-marker New Segment NaN at latency~1; rejects 0/negative/Inf/misplaced NaN (synthetic tests) |
| P4R-D4 | Window support used raw `t-4000` and `b>t-4000 and b<=t` without exact MNE annotation/resample mapping, 3201 inclusive endpoint, or required preprocessing edges | Material temporal-support methodology gap | Base longest blocks matched original 40/40, but required filter/resampling edges ignored; original yield for contiguous support optimistic | Base still 3/40 longest≥120; with required 3.358 s edges only 2/40 sessions longest≥120 (0/3 strict-timing sessions; longest 34,55,118) |
| P4R-D5 | File integrity checked manifest hash + file count/size but not raw content SHA-256 | Hardening gap | No corruption found independently | 436/436 raw files match private SHA-256 manifest; total 4,808,204,848 bytes |
| P4R-D6 | Channel audit read `channels.tsv` only, not `.set` `chanlocs` | Hardening gap | No actual mismatch | 40/40 exact `.set` label/order equality; units uV/250 Hz 40/40 |
| P4R-D7 | `contiguous_120_frame_eligibility.passed` compared session count to participant threshold 20 | Reporting/check defect; final verdict unaffected | 0 participants originally; participant logic in `eligible_full` otherwise correct | Corrected participant-level joint table; all combos ≤1 except montage-only12 / timing-only3 |
| P4R-D8 | Did not validate trigger sidecar JSON metadata/values/order; `trigger_hashes_identical` vacuous true for 0 files | Robustness gap | Original cluster/residual checks already caught missing/clock anomalies | Independent metadata/copy/value/order/cluster checks; 39 present pairs valid metadata, 37 pass clock/cluster; 3 failures documented |

**Original verdict preservation:** original `P4-B1` receipt remains
`BLOCKED_ELIGIBILITY_GATE` with `stop_required=true`; its hash
`49177cc42e5f67425778639d3385c9f931ec20f845a8f6785df2bf0c45b4ad75`
and `p4b_qualify.py` hash `85753596…` remain unchanged.

## B. P4-R independent recovery-script failures (repaired before final verification)

These are implementation defects in the new P4-R audit script only, caught and
fixed within the CPU cap before final acceptance. They did not alter original
artifacts or trigger any scientific fit/outcome scoring.

- **P4R-R1 — recovery script p4b-logic recreation flag bug.** In
  `p4r_qualify.py`, an intermediate check compared boolean
  `urevent_r128_unique` to integer `288`; the initial private diagnostic run
  therefore reported `independent_recreation_p4b_logic_valid_sessions=0`
  rather than the expected 37. Root cause: field stored as bool but compared as
  count. Minimal fix: compare `is True` plus keep count/unique fields explicit;
  reran production audit; reproduced exactly 37/40 old-logic and 3/40 strict
  timing-valid sessions. No original P4-B1 artifact changed.
- **P4R-R2 — public summary key omission after montage union extension.** A
  subsequent production run failed after completing all 40 sessions with
  `KeyError: 'participants_complete'` because the montage summary key had been
  renamed while the feasibility aggregation/printout still requested the old
  key. Minimal fix: retain `participants_complete` as the canonical alias and
  add `participants_complete_any_single_run` and session-union fields; reran
  full audit to exit 0; public JSON validated against private diagnostics.
  Final logs: private `recovery/logs/p4r_qualify.log` and
  `recovery/logs/p4r_qualify.time`.

## C. What was not done

- No original P4-B1 code/config/receipt was edited.
- No new dataset transfer, GPU job, target extraction, feature extraction,
  model fitting, role assignment, outcome scoring, locked/development
  NeuroBOLT access or ACM MM modification occurred.
- No automatic alternative-cohort substitution or revised protocol execution
  occurred; P4-R stops after reporting.
