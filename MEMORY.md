# MEMORY.md — ACM MM Paper B PB-N6A–PB-N6E (`codex/acmmm-robust-fusion`)

## Current status and stop state

- **Campaign complete — `VERIFIED`:** PB-N6A–PB-N6E executed under frozen pre-score protocol `acmmm/paper_b/pbn6a/CMJ_PBN6A_E_PROTOCOL_FROZEN.json` SHA `3930c968b4d741157ea0c5924ac979e2c8f353f47c38b95b75d516f93fc656ad` (`FROZEN_BEFORE_OUTCOME_SCORING`); base HEAD `28fb1648c7f922efda5babf15e5830081b824727`; prior verified stage HEAD `c56175f4532a9459caf61f6bd6d2ab3accd34c5a`; PB-N1–PB-N5F artifacts/results/failure evidence preserved unchanged.
- **STOP after PB-N6E:** executor-only development-only campaign; no PB-N7, recommendations, literature review, research decisions, `sbj_0`/test access, raw video, external data, new dataset/checkpoint acquisition, backbone retraining/tuning, TTA or hyperparameter search. Do not commit private data/labels/weights/logits/per-participant records.
- **Final deliverables:** `acmmm/paper_b/PB_N6A_PB_N6E_CONSOLIDATED_FINAL_REPORT.md`, `acmmm/paper_b/PB_N6A_PB_N6E_RESULTS.json`, `acmmm/paper_b/CMJ_PBN6_FINAL_VERIFICATION_RECEIPT.json`, `acmmm/paper_b/CMJ_PBN6_RESOURCE_ACCOUNTING.json`, checklist `acmmm/paper_b/pbn6/CMJ_PBN6_CHECKLIST.json`; stage artifacts under `pbn6a/`–`pbn6e/`; startup/job/resource records under `pbn6/`. Final commit/push and remote equality verified at completion.

## Stage outcomes (all stages independently verified; descriptive only, no research decision)

- **PB-N6A:** separate diagnostic/deployable paths, candidate losses/utilities, pre-read prefixes, sparse store; unit tests 6/6, real parity VERIFIED; max CE error `2.84e-6` within float32 tolerance; utilities/parity/corruption `0.0`.
- **PB-N6B:** E0–E5 dual/Gram ridge diagnostics all 12 budgets; unit tests 4/4; no-production-import checker VERIFIED (96 sampled blocks, exact metrics 0.0). Primary E2−E1 realized CE gain negative: K10 `-0.00113` (6/17 positive), K5 `-0.000676` (5/17); E5 exact diagnostic sign acc `0.994` K10. Historical verification failure fixed/preserved.
- **PB-N6C:** C1 rolling ridge, C2 OOF backward ridge, C3 OOF MLP all 12 budgets; unit tests 5/5; verifier VERIFIED (metric reconstruction max `1.11e-16`, 0 failures). K10 overall17 closed Macro-F1: C1 `.6397`, C2 `.6416`, C3 `.6386`.
- **PB-N6D:** all controls/ablations + oracle; unit tests 1/1; verifier VERIFIED (0 failures); historical parity vs PB-N3D/PB-N4 exact `0.0`. Flag-only correction preserved (`CMJ_PBN6D_PERIODIC_FLAG_CORRECTION.json`). K10 overall17 Macro-F1: periodic `.6386`, entropy `.6428`, signal `.6387`, PB-N4 B `.6425`, C `.6371`, C1 `.6397`, C2 `.6416`, C3 `.6386`, E1-only `.6383`, no-GRU `.6403`, delayed `.6392`, shuffled `.6405`, myopic `.6370`, oracle `.7386`. Delayed sensitivity K10 action agreement `.4479`, L1 `.2696`.
- **PB-N6E:** independent no-production-import checker VERIFIED, 0 failures; all metrics/trajectory logits/OOF target regeneration/unacquired-visual/future-inertial/static-unreachability errors all `0.0`; 768 sampled blocks, 4,608 OOF arm-block targets; first entropy-checker failure preserved in `pbn6e/CMJ_PBN6E_FAILURE_RECORD.json`. Primary K10 C2−periodic `+0.0030` (CI `[-0.0014,+0.0079]`, 9/17 positive); screens: only `C2 > C2_shuffled` passed; all others false. No research decision taken.

## Resources and guardrails

- All attempts including failed/retried counted: GPU **1.3753 A6000 h** / 16; CPU allocated+local **5.5241 core-h** / 100; max concurrent A6000 **2** / 2; new private storage **1,958,456,650 B (~1.96 GB)** / 15 GB; public additions **2,610,515 B (~2.6 MB)** / 30 MB; temporary reference source **46,200 B** / 50 MB; dataset/checkpoint acquisition **0 B**.
- Provenance flags preserved: I3D internal receptive field/optical-flow support/upstream normalization fit `UNVERIFIED`; nominal window-end availability used; no physical sensing/energy-saving/strict end-to-end causality/independent-test/competitor-equivalence/publication-success claims; shared-training dependence across rotations acknowledged; descriptive results only.
- Official pinned references inspected and documented in `acmmm/paper_b/pbn6/CMJ_PBN6_SOURCE_CORRESPONDENCE.md`.
- Previous PB-N5A–F campaign records preserved unchanged: prior reports/receipts under `acmmm/paper_b/pbn5a..f/` and `PB_N5A_PB_N5F_CONSOLIDATED_FINAL_REPORT.md`; stop after PB-N6E.
