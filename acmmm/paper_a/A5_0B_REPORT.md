# A5-0B — GQA Structured Relational Coverage Feasibility Audit

- **Status:** `A5_0B_AUDIT_COMPLETE` / `A5_0B_VERIFY_PASS`
- **Date:** 2026-12-31
- **Branch:** `codex/acmmm-audit` (starting HEAD `376a313584182c8a15fdb6d089492d8de6fd12aa`)
- **Pre-audit freeze commit:** `815ba7726dda388eb566a6229f4faa671b94d7d2` ([A5_0B_FROZEN_PROTOCOL.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A5_0B_FROZEN_PROTOCOL.json)).
- **Scope:** Metadata only, CPU-only compute node (`batch/neurogroup`, SLURM `15602768`), zero GPU/training/images/features. **Train metadata ONLY** — zero extraction or reading of validation, testdev, test, challenge, or submission files.

## 1. Official Source Acquisition & Integrity

- **Official page:** `https://cs.stanford.edu/people/dorarad/gqa/download.html` (**License:** CC BY 4.0).
- `sceneGraphs.zip` (v1.1, `42.7 MB`): `SHA-256 = 59f6a3f6ac5227bac6cc615508e542dd546e309c7dbbdb666de05e42d7c51989`, `CRC_BAD = None`. Extracted `readme.txt` and `train_sceneGraphs.json` only (`val_sceneGraphs.json` unextracted/sealed).
- `questions1.2.zip` (v1.2, `1,429 MB`): `SHA-256 = cffe92775624693799d70c15db631d4373e4d09b44153e1757ccf1d5fb3fc623`, `CRC_BAD = None`. Extracted `readme.txt` and `train_balanced_questions.json` only; streamed `train_all_questions_{0..9}.json` in memory. All val/testdev/test/challenge/submission members remain unextracted/sealed.

## 2. Full Training-Cohort Inventory ([A5_0B_INVENTORY.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A5_0B_INVENTORY.csv))

- **`train_balanced_questions.json` (primary):** **`943,000`** questions, **`72,140`** unique images, **`943,000 / 943,000` (`100%`) linked to `train_sceneGraphs.json`**, **`0` missing required fields**, `952` duplicate `(imageId, norm_q)` pairs.
  - `yes/no`: **`331,898`** (`165,681` yes / `166,217` no); non-`yes/no`: **`611,102`** (`1,833` unique answers total).
  - `types.structural`: `query 487,952`, `verify 195,084`, `choose 116,427`, `logical 114,029`, `compare 29,508`.
  - `types.semantic`: `rel 438,964`, `attr 300,329`, `obj 111,292`, `cat 63,240`, `global 29,175`.
  - Top predicates: `on` (`85,076`), `to the left of` (`64,605`), `to the right of` (`64,114`), `wearing` (`58,772`), `in front of` (`29,986`), `in` (`27,441`), `holding` (`16,890`), `behind` (`8,336`), `of` (`8,218`), `on top of` (`8,013`).
- **`train_sceneGraphs.json`:** `74,942` images, `1,231,134` objects, `3,795,907` relations.
- **`train_all_questions_{0..9}.json` (secondary, streamed):** **`14,305,356`** total questions (`11,077,125` `yes/no`).

## 3. Deterministic Relationship Keys & Leakage Audit

No `answer`, `fullAnswer`, `types.detailed`, `entailed`, or `equivalent` fields are used to construct any relationship key:
- **Key A (`norm_q`):** `537,837` unique (`18,543` map to `>1` Key D grounded composition).
- **Key B (`program_skeleton`):** `2,459` unique.
- **Key C (`predicate_program`):** `73,187` unique.
- **Key D (`grounded_composition`):** `368,719` unique.
- **Answer-leakage / polarity asymmetry audit:**
  - `types.detailed` encodes exact `yes/no` polarity (e.g., `relVerify: 27,777 yes / 0 no`; `relVerifyCo: 0 yes / 21,726 no`; `existRelS: 26,711 yes / 0 no`; `existRelSC: 0 yes / 19,663 no`; `existOr: 21,405 yes / 0 no`; `existOrC: 0 yes / 21,511 no`).
  - Among **`1,263` `Key C` programs with `n >= 20`**, **`595` (`47.1%`) are single-polarity** (`100%` yes or `100%` no). Future GQA splits must restrict to **two-polarity pairable `Key C` keys** and never expose `types.detailed`.

## 4. Complementary-Pair & Coverage/Transfer Feasibility

- **Natural opposite-answer `yes/no` pairs (distinct images; greedy LB vs trivial UB `min(|Y|, |N|)` — NOT certified maxima unless `LB == UB`):**
  - **Exact normalized question (Key A):** `15,570` pairable keys, `1,362,078` raw distinct-image pairs, **`greedy_lb = 31,680` == `trivial_ub = 31,680`** (exact tight bound!).
  - **Grounded semantics (Key D) with different wording (Key A):** `13,592` diff-wording keys; across all `8,737` pairable Key D groups, **`greedy_lb = 28,925`**, `trivial_ub = 29,012`.
- **Coverage grid (`R in [4, 8, 16, 32] × N in [128, 256, 512, 1024]`, Key C greedy LB; [A5_0B_COVERAGE_GRID.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A5_0B_COVERAGE_GRID.csv), [A5_0B_KEYC_CAPACITY_TOP50.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A5_0B_KEYC_CAPACITY_TOP50.csv)):**
  - **`16 / 16` cells feasible** with even per-relationship allocation (`min_rel_greedy_lb` = `3,870` at `R=4`, `2,069` at `R=8`, `949` at `R=16`, **`299` at `R=32`** vs required `32/rel` at `N=1,024`).
  - Note: Metadata feasibility establishes abundant pairable capacity for unseen-image, unseen-object-combination (`uniq_grounded_kd` = `369–22,749` in top 12), unseen-wording (`uniq_wording_ka` = `1,119–36,765`), withheld-relationship, and unrelated retention (`611,102` non-`yes/no` balanced questions). Model-dependent corrective eligibility requires a separate future stage once a GQA backbone/head is authorized.

## 5. Independent Verification & Resources

- **Standalone zero-import verifier (`a5_0b_verify.py`, `64.28s`):** Re-read original `train_balanced_questions.json` and archives; exact parity on `bal = 943,000`, `yn = 331,898`, `keys = (537,837, 2,459, 73,187, 368,719)`, `LB <= UB` on all top-50 rows.
- **Single-entrypoint `validate_bundle` mutations:** **`7 / 7` exact intended rejections** ([A5_0B_VERIFY_RECEIPT.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/receipts/A5_0B_VERIFY_RECEIPT.json)).
- **Resources:** SLURM `15602768` (`batch/neurogroup`) exited `0:0` in `00:12:15` (empty stderr; `664.35s` audit + `64.28s` verify, **`<0.9 / 20.0` CPU-core-h**, zero GPU); **`3.2 GiB / 25 GiB`** additional private storage.
- **Discrepancies / Blockers:** Initial sbatch used `neurogroup_acc` on `batch` (rejected by SLURM association policy); corrected to `neurogroup` on `batch`. No data discrepancies or blockers.

**STOP after A5-0B.**
