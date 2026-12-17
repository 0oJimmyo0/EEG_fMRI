# GT-1 Execution Report — Label-Scarce Cross-Modal Transfer Under Hierarchical Pairing Uncertainty

**Date:** 2026-12-17  
**Branch / Worktree:** `codex/acmmm-mm11` (`/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11`)  
**Decision (`D-083`):** **`SUPPORTED FOR REAL-DATA QUALIFICATION`** (all 4 prespecified Task E feasibility gates passed on `seeds 10..19`; `0` GPUh, `0.1672` CPUh, `676 KB` new results).

---

## 1. Feasibility Gate Outcome (Primary: `label_scarce`, `50%` `cross_event_mismatch`, `informative` teacher)

| Gate | Comparison (`10` fresh seeds `10..19`) | Result | Threshold | Status |
|---|---|---|---|---|
| **Gate 1** | `event_level_soft` (`0.5710`) vs strongest val-selected nonprivileged student | **`+0.1083 ± 0.0150` SE** (`10/10` wins, `0/10` neg) | `>= +0.0200`, `>= 7/10` wins | **PASS** |
| **Gate 2** | `event_level_soft` (`0.5710`) vs `exact_pair_soft` (`0.4647`) | **`+0.1063 ± 0.0104` SE** (`10/10` wins, `0/10` neg) | `>= +0.0100` | **PASS** |
| **Gate 3** | `event_level_soft` (`0.5710`) vs `shuffled_event_teacher` (`0.4320`) | **`+0.1390 ± 0.0188` SE** (`10/10` wins, `0/10` neg) | `> 0.0000` | **PASS** |
| **Gate 4** | Clean correspondence (`p = 0.00`) positive transfer | `exact_pair_hard +0.0993`, `exact_pair_soft +0.1103`, `event_level_hard +0.1080`, `event_level_soft +0.1083` | `>= 1` method `> 0` | **PASS** |

---

## 2. Complete Synthetic Result Matrix (`10` seeds `10..19`, `N_test = 400`)

### 2.1 Primary Budget: `label_scarce` (`32` labeled / `128` unlabeled) — `informative` teacher (`orig_val = 0.9838`)

| Condition | `p` | `labeled_only` | `labeled_only_ls` | `self_training` | `exact_pair_hard` | `exact_pair_soft` | `event_level_hard` | `event_level_soft` | `shuffled_event` | `uninformative` |
|---|---|---|---|---|---|---|---|---|---|---|
| `within_event` | `0.00` | `0.4572±0.0598` | `0.4482` (`-0.0090`) | `0.4660` (`+0.0087`) | `0.5620` (`+0.1048`) | `0.5730` (`+0.1157`) | `0.5707` (`+0.1135`) | `0.5710` (`+0.1137`) | `0.4320` (`-0.0253`) | `0.4473` (`-0.0100`) |
| `within_event` | `0.50` | `0.4572±0.0598` | `0.4482` (`-0.0090`) | `0.4660` (`+0.0087`) | `0.5622` (`+0.1050`) | `0.5750` (`+0.1177`) | `0.5707` (`+0.1135`) | `0.5710` (`+0.1137`) | `0.4320` (`-0.0253`) | `0.4473` (`-0.0100`) |
| `within_event` | `1.00` | `0.4572±0.0598` | `0.4482` (`-0.0090`) | `0.4660` (`+0.0087`) | `0.5697` (`+0.1125`) | `0.5640` (`+0.1068`) | `0.5707` (`+0.1135`) | `0.5710` (`+0.1137`) | `0.4320` (`-0.0253`) | `0.4473` (`-0.0100`) |
| **`cross_event`** | `0.00` | `0.4572±0.0598` | `0.4482` (`-0.0090`) | `0.4660` (`+0.0087`) | `0.5620` (`+0.1048`) | `0.5730` (`+0.1157`) | `0.5707` (`+0.1135`) | `0.5710` (`+0.1137`) | `0.4320` (`-0.0253`) | `0.4473` (`-0.0100`) |
| **`cross_event` (Primary)** | **`0.50`** | `0.4572±0.0598` | `0.4482` (`-0.0090`, `7/10` neg) | `0.4660` (`+0.0087`, `2/10` neg) | `0.4702` (`+0.0130`, `5/10` neg) | `0.4647` (`+0.0075`, `4/10` neg) | **`0.5707`** (`+0.1135`, `0/10` neg) | **`0.5710`** (`+0.1137`, `0/10` neg) | `0.4320` (`-0.0253`, `8/10` neg) | `0.4473` (`-0.0100`, `4/10` neg) |
| **`cross_event`** | `1.00` | `0.4572±0.0598` | `0.4482` (`-0.0090`) | `0.4660` (`+0.0087`) | `0.4105` (`-0.0468`, `10/10` neg) | `0.3808` (`-0.0765`, `10/10` neg) | **`0.5707`** (`+0.1135`, `0/10` neg) | **`0.5710`** (`+0.1137`, `0/10` neg) | `0.4320` (`-0.0253`) | `0.4473` (`-0.0100`) |
| `corrupted_event` | `0.00` | `0.4572±0.0598` | `0.4482` (`-0.0090`) | `0.4660` (`+0.0087`) | `0.5620` (`+0.1048`) | `0.5730` (`+0.1157`) | `0.5707` (`+0.1135`) | `0.5710` (`+0.1137`) | `0.4320` (`-0.0253`) | `0.4473` (`-0.0100`) |
| `corrupted_event` | `0.50` | `0.4572±0.0598` | `0.4482` (`-0.0090`) | `0.4660` (`+0.0087`) | `0.4672` (`+0.0100`, `4/10` neg) | `0.4915` (`+0.0342`, `2/10` neg) | `0.4750` (`+0.0177`, `3/10` neg) | `0.4853` (`+0.0280`, `2/10` neg) | `0.4372` (`-0.0200`) | `0.4442` (`-0.0130`) |
| `corrupted_event` | `1.00` | `0.4572±0.0598` | `0.4482` (`-0.0090`) | `0.4660` (`+0.0087`) | `0.3932` (`-0.0640`, `10/10` neg) | `0.3788` (`-0.0785`, `10/10` neg) | `0.3992` (`-0.0580`, `10/10` neg) | `0.3908` (`-0.0665`, `10/10` neg) | `0.4275` (`-0.0298`) | `0.4447` (`-0.0125`) |

### 2.2 Controls (`uninformative` teacher & `full_labeled` budget on `cross_event_mismatch`)

- **`label_scarce` | `uninformative` (`orig_val = 0.2992`) | `cross_event_mismatch` (`p = 0.50`):**
  - `labeled_only = 0.4572`, `exact_pair_hard = 0.4378` (`-0.0195`, `9/10` neg), `exact_pair_soft = 0.4508` (`-0.0065`, `7/10` neg), `event_level_hard = 0.4417` (`-0.0155`, `6/10` neg), `event_level_soft = 0.4520` (`-0.0053`, `7/10` neg), `shuffled_event = 0.4458` (`-0.0115`, `8/10` neg).
- **`full_labeled` (`160` labeled) | `informative` | `cross_event_mismatch`:**
  - `labeled_only = 0.5737±0.0275`; at `p = 0.50`, `exact_pair_hard = 0.5655` (`-0.0083`), `exact_pair_soft = 0.5643` (`-0.0095`), `event_level_hard = 0.5747` (`+0.0010`), `event_level_soft = 0.5853` (`+0.0115±0.0070`), `shuffled_event = 0.5485` (`-0.0253`).

---

## 3. Hard-vs-Soft Analysis & Key Takeaways

1. **Label scarcity unlocks strong positive cross-modal transfer:** Under `label_scarce` (`32` labeled / `128` unlabeled), `event_level_soft` improves test accuracy by `+0.1083` (`10/10` wins) over the strongest student baseline, whereas under `full_labeled` (`160` labeled) the gain is only `+0.0115`.
2. **Hard pseudo-labels vs soft KD:** On the primary `label_scarce` `50%` `cross_event_mismatch` condition, `event_level_hard` (`0.5707`, `f1=0.5693`) and `event_level_soft` (`0.5710`, `f1=0.5690`) achieve virtually identical performance (`0.0003` gap). Thus, in this label-scarce regime, the benefit comes primarily from **event-level teacher supervision/pseudo-labeling of unlabeled student observations**, rather than soft temperature dark knowledge alone. Under `full_labeled`, `event_level_soft` (`0.5853`) provides a modest `+0.0106` edge over `event_level_hard` (`0.5747`).
3. **Boundary condition (`corrupted_event_membership`):** When event-membership metadata itself is corrupted (`p=1.00`), event-level supervision collapses (`0.3908`–`0.3992`, `10/10` negative transfer), confirming that event-level transfer depends on intact event-membership correspondence.

---

## 4. Verification & Actual Resources

- **Task D Pre-Score Verification ([test_gt1.py](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/tests/test_gt1.py)):** `5/5` pass (`9.274s`).
- **Full Unit Test Suite:** `Ran 158 tests in 57.966s — OK` (verified after final edit; reconciled from typographical `153` without altering any experimental results).
- **GPU-hours:** `0.0` (`0` limit).
- **CPU-core-hours:** `592.53s` (`0.1646` CPUh) + `9.27s` (`0.0026` CPUh) = **`0.1672` CPUh** (`<= 2.0` CPUh limit).
- **Additional Persistent Storage:** **`676 KB`** (`acmmm-data/gt1-results/gt1_results.json` `<= 200 MB` limit).
- **Dataset downloads / real-data / foundation-model runs:** `0`.
