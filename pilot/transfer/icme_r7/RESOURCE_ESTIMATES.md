# ICME-R7 Resource Estimates and Ledger

**Updated UTC:** 2026-12-22T05:19:13Z. R7 only; prior stages preserved.

## Caps and measured usage

| Resource | Cap | R7 measured/estimated usage | Status |
|---|---|---|---|

| CPU cores | ≤12 concurrent | max 4 acquisition threads; analysis and verification 1 process/1 BLAS thread | PASS |

| CPU-hours cumulative | ≤24 CPU-hours | small: acquisition wall 14.0 s (~≤4 cores), analysis 2.2 s, synthetic/report/verifier <10 s; conservative <0.05 CPU-hours | PASS |

| RAM | ≤32 GB | <1 GB peak (streamed MAT prefixes and header loads); published limit 32 GB | PASS |

| GPU | 0 | 0 GPU use; CPU-only | PASS |

| ds002739 pilot payload | ≤2 GB (2,000,000,000 B) | 1,221,822,402 B = 1.2218 GB decimal (includes full 13+6 files and 12 bounded EEG range chunks); within cap | PASS |

| Public metadata/source downloads | ≤500 MB | ~0.15 MB local official README/CHANGES/tree/pointers metadata; no atlas/source bundle download | PASS |

| Incremental private storage | ≤8 GB | 1,222,160,190 B (1.2222 GB apparent; `du -sh` ~1.5 GiB block usage) private payload + receipts | PASS |

| Public R7 artifacts | no cap stated | ~251.7 KB across 17 files at report generation (before final files) | PASS |


## Acquisition composition

- Full files: 19 (6 BOLD NIfTI, 6 BOLD events TSV, 6 EEG event MAT, 1 electrode ELP). Bounded EEG_data range chunks: 12 (prefix 32 MiB + suffix 4 MiB per each of 6 EEG_data MAT files). No full EEG_data file was downloaded; full selected payload would have been ~5.75 GB, exceeding cap.
- Private root path is not committed; raw payload and alias map remain outside Git. Acquisition run wall time 13.96 s.

## Failed attempts and repairs (preserved privately, counted)

| # | Stage | Failure | Repair | Methodology change |
|---|---|---|---|---|
| 1 | Acquisition launch | shell redirect log directory absent; script did not run; 0 payload bytes | create private logs dir and relaunch | none |
| 2 | Acquisition verification | 6 EEG_events MAT files misclassified metadata-only (suffix match); 13 full files valid | reclassified frozen paths as full, reacquired tiny events files after re-hash, updated receipt | none |
| 3 | ds002739 analysis first run | obliquity computation vector-to-scalar TypeError before outputs | compute max axis component before arccos; rerun | none |
| 4 | Synthetic tests first run | 4 test expectations/method bugs (resample filter test, slot key type, inclusive window arithmetic) | corrected synthetic test implementation; implementation resampler uses long FIR anti-alias decimation; rerun 43/0 | none on data/protocol |
| 5 | Pre-commit public-safety audit | selected accession subject labels present in public manifest/spec/receipt and repair-history paths | replaced with pilot_A/B/C aliases; preserved pre-redaction copies privately; updated manifest/spec hashes; no payload/method/QC change | none on data/protocol |
| 6 | Report script rerun | unescaped newline syntax error after ledger edit | escaped newline and reran; no output changed | none |
| 7 | Independent verifier first run | expected top-level doi key but manifest nests doi under providers | read providers.doi; reran | none |
| 8 | Independent verifier second run | 3 verifier string-expectation checks mismatched Unicode minus/capitalization; all numeric/hash/event/BOLD recomputations passed | normalized verifier expectations; reran 66/0 PASS | none |


## Planning arithmetic / attrition

- External nominal participants: ds002739 24 and MULTI-CLARID 34 = 58 nominal. Six permanently exposed technical pilots (3+3) reduce the nominal untouched pool to **52** (ds002739 21 + MULTI-CLARID 31; NeuroBOLT adds 0 accessible untouched evaluation because development closed and locked test exposed/unavailable). The >=20 eligible / >=10 untouched planning target would remain arithmetically reachable from 52 nominal external participants, **but 0 external participants are currently technically qualified** due to unresolved gates; nominal attrition does not equal eligibility. Future stage must re-verify qualification before counting any cohort.
- Payload needed for full ds002739 three-subject acquisition would be ~5.75 GB; R7 intentionally bounded EEG ranges to stay under 2 GB, which leaves full-record EEG QC unresolved. Future full-EEG acquisition would require explicit budget increase or a smaller subset.


## Independent verification

- `icme_r7_independent_verify.py` independently reverified manifest/spec hashes, 19 full files +12 range chunk hashes/ETags/magic, 6 BOLD headers, 6 event clock mappings, EEG prefix dims/sample hashes/duplicate anomaly, compatibility CSV, reports, public safety and frozen-artifact preservation: **66 checks / 0 failures**, decision `ICME_R7_COMPLETE_INDEPENDENTLY_VERIFIED` (receipt `ICME_R7_INDEPENDENT_VERIFICATION_RECEIPT.json`).
