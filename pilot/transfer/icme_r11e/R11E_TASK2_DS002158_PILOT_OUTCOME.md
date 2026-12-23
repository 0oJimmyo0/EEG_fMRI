# ICME-R11E Task 2 — ds002158 Priority Recovery Pilot Outcome

**Decision:** `FAIL_PILOT_GATES; DS002158_NOT_QUALIFIED; NO_COHORT_ACQUISITION; PRESERVE_FAILURES`.

## Frozen protocol and acquisitions
- Pinned OpenNeuro `ds002158` v1.0.2 commit `56cd59a3022ed6a402e851867d9150da26e8c028`, CC0; all 118 raw BOLD headers/JSON gave **TR=1.28 s** (historical P7A0 TR=2.0 was wrong); 111 strict-eligible main runs across 20 participants; reference provenance unresolved (VHDR refs blank, no task-main_eeg.json/channels.tsv, README silent) → explicit average-reference harmonization over standard19 disclosed; fMRIPrep normalized `preproc.nii` exists (118 runs, 121×145×121, 1.5 mm float32, unique affine) but transforms/confound TSV/WM/CSF/cosine absent and only 6-column `headmove.txt`; response-epoched EEG excluded.
- Frozen config/protocol/manifest before payload; synthetic qualification PASS 2/2 seeds 5101–5102 (OBS3 rejected pre-freeze for synthetic neural loss; frozen protocol uses MNE SSP rank-2 + ICA). Two deterministic pilots acquired selectively: Pilot A 3,521,878,597 B, Pilot B 3,500,012,955 B (cumulative payload 7,021,891,552 B). Pilot aliases are private mapping; public outputs alias-only.

## Pilot results
| Pilot | Status | Frozen EEG gates | Failure detail |
|---|---|---|---|
| ds002158_pilot_A | **FAIL_EEG_GATES** | channel_neural=false only; all other EEG gates true (timing, QRS, gradient, BCG, lowpass, support_B360_N3, source_integrity) | cleaned channel/neural QC: 1 bad required channel (Fp2 1–15 Hz RMS 11.42 µV > median+6×IQR threshold 9.62 µV; unfiltered median std 6.21 µV, required19_good=false). Genuine participant/channel failure under frozen protocol; no threshold relaxation, no repair. |
| ds002158_pilot_B | **FAIL_EEG_GATES** | bcg=false only; all other EEG gates true | BCG matched-domain post/pre template ratio 0.33888 >0.30 (INPS 4.227≥4.0); all channel/neural QC pass (0 bad; median unfiltered std 7.00 µV). Genuine participant-level BCG suppression failure under frozen protocol. |

- Both pilots were mandatory; both failed frozen EEG gates, so BOLD stage was not admitted as qualification. Post-pilot technical BOLD diagnostic (`R11E_TASK2_DS002158_BOLD_DIAGNOSTIC.json`, diagnostic only; repair 001 fixed tuple-vs-list headmove shape assertion before execution) confirmed normalized preproc finite, DiFuMo64 coverage min 0.9001 (<1.0 full-coverage gate), ROIs finite/nonzero, independent LS verified (relative Frobenius ~1.4e-6), nuisance 35 columns rank 35 finite closure 0.0; BOLD also fails full-coverage gate (both pilots), so no hidden BOLD rescue.
- Conclusion: ds002158 is **not qualified**; no cohort acquisition or further participant payload. Failures and diagnostic preserved; frozen gate thresholds unchanged; Task5 allocation zero.
