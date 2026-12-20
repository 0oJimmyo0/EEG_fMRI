# CMJ-0A Independent Verification Report

**Stage:** CMJ-0A Task 5  
**Independent replay:** `acmmm/paper_b/cmj0a/replay_cmj0a_independent.py` — imports **no** production QA, split-generation, acquisition or guard modules (`sealed_guard`, `generate_partition`, `qa_recordings`, `acquire_hmc`); reads committed public-safe manifests/receipts, official persistent metadata, raw authorized private files, and environment/QA receipts only.  
**Deterministic synthetic tests:** `acmmm/paper_b/cmj0a/test_cmj0a_synthetic.py` (imports only the independent replay helper functions).  
**Final replay job:** Slurm `15456179` (`batch`, 4 CPUs, `/usr/bin/time -v python3 acmmm/paper_b/cmj0a/replay_cmj0a_independent.py --workers 4 --output <private>/qa/cmj0a_independent_replay_v1.json`), exit status `0`.

## 1. Final result

- **Independent replay status:** **`VERIFIED`**, **26/26 checks passed**, **`failure_count: 0`** (private full receipt `.../paper-b/cmj0a/qa/cmj0a_independent_replay_v1.json`; public-safe copy `acmmm/paper_b/cmj0a/CMJ_0A_INDEPENDENT_REPLAY_RECEIPT.json`).
- **Replay resources:** wall `3:04.14` (`184.14 s`), user `53.29 s`, sys `27.40 s` (process CPU `80.69 s`), peak parent RSS `1,019,772 KB`; Slurm AllocCPUS×Elapsed CPUTime `12:24` = `744 s` = `0.2067 coreh` (included in resource receipt); exit 0.
- **Synthetic unit tests:** fresh v2 run **4/4 pass** (`Ran 4 tests in 0.035 s — OK`), receipt private `.../paper-b/cmj0a/receipts/synthetic_unittest_v2.log`. Deterministic tests cover synthetic EDF channel/unit/sampling conversion, synthetic annotation/TAL alignment, exact independent partition reproduction, and independent sealed-rejection allowlist.

## 2. Checks covered (all passed)

1. **Frozen partition reproduction:** independent lexicographic sort from official `RECORDS` + `Generator(PCG64(2027)).permutation(np.array(sorted_ids))` reproduced exact 90/20/20/21 membership for all four partitions; payload SHA `936543aa0c3e3d780c2cd7f1923d8ef5198ebf6f426970acc64ec2153a487b94`; manifest SHA `d530c490162761aaccf1cd9abd71f9613f639dc1848527a1f9aed5c63e5c9d07`; counts 151 unique/exhaustive, authorized 130/sealed 21, disjoint.
2. **Sealed-access exclusion:** raw private tree contains exactly the 390-file allowlist derived from authorized subjects (`0` missing, `0` extra, `0` partials); zero sealed subject IDs occur in any raw path; acquisition manifest status `VERIFIED` with zero sealed subjects/files accessed.
3. **Acquisition allowlist and full downloaded-file integrity:** all **390/390** authorized files independently re-hashed against official `SHA256SUMS.txt` (`SHA-256` of sums file `8089d591...`), zero mismatches; total raw bytes `14,425,265,765 B`; public acquisition/provenance manifest verified.
4. **Synthetic EDF fixture:** independently generated 8-channel EDF fixture parsed by independent header/unit/sampling parser; exact expected channel order, 8 channels, `256.0 Hz` sampling (`samples_per_record / record_duration`), EDF linear physical-unit conversion verified (ECG digital `32767 -> +2400 uV`; channel midpoint formula verified); file-size/header consistency check passed.
5. **Synthetic annotation fixture:** independently generated text + EDF+/TAL fixtures parsed by independent parsers; header/schema, onset/duration/description counts, 30-s epoch rows, lights marker split, timestamp alignment and `0.050001 s` rounding tolerance all verified.
6. **All 130 EDF headers independently parsed:** version `0`, 8 signals, exact expected channel order/labels, uniform `256.0 Hz`, `1.0 s` records, physical units `uV`, expected per-channel physical ranges, declared file sizes, and durations all match private QA results; total EDF bytes match QA summary.
7. **Representative independent MNE header parsing (all partitions):** `SN001` (`source_train`), `SN008` (`validation`), `SN003` (`dev_test`) read with `mne.io.read_raw_edf(preload=False)`: 8 channels, `256.0 Hz`, durations `25650.0 / 25422.0 / 28636.0 s`, all match independent header parser.
8. **All 130 annotations independently replayed structurally:** text headers valid 130/130, total annotation rows `117,487`, malformed `0`; all timestamps align within `0.050001 s`; all stage rows `30 s` durations and contiguous 30-s grid; all EDF+ TAL blocks parsed and match text counts/descriptions/durations/onsets structurally with zero mismatches; lights marker counts/bounds valid 130/130.
9. **Stage mapping / withholding:** independent source-training-only stage mapping matches public QA summary exactly (`W=14,087`, `N1=8,956`, `N2=29,051`, `N3=16,515`, `R=12,089`); public summary marks validation/dev-test stage values withheld and contains no such stage distributions.
10. **Lights-duration anomalies:** independent replay matched the two nonzero-duration `Lights on` anomalies: `SN034` (`source_train`, durations `[0.0, 0.67]`) and `SN095` (`dev_test`, `[0.0, 0.41]`); no silent repair.
11. **Representative independent full signal QA recompute:** for `SN001`/`SN008`/`SN003`, independent int16 decode and statistics matched private QA per-channel digital min/max, clipped counts, max digital diff, half-range jump counts, and physical std (within tolerance) for all channels.
12. **Environment reproducibility:** current compute-node versions matched stored environment probe receipt (`Python 3.11.4`, `torch 2.12.1`, `numpy 2.4.2`, `scipy 1.17.0`, `sklearn 1.8.0`, `mne 1.12.1`, `h5py 3.16.0`, `pandas 3.0.0`, `einops 0.8.2`); EDF/determinism receipt flags true.
13. **Resource receipt schema/caps:** `CMJ_0A_RESOURCE_CONSUMPTION_RECEIPT.json` schema/classification valid; caps `8.0 CPU-coreh`, `0.25 GPU-h`, `20,000,000,000 B` network, `20,000,000,000 B` storage verified.

## 3. Preserved failed/pre-fix verification receipts

- **Synthetic test initial failure (preserved):** `test_cmj0a_synthetic.py` v1 failed one assertion because the synthetic fixture test expected digital `0` to map exactly to physical `0.0` despite the asymmetric EDF digital range `[-32768, 32767]`. Root cause was the test/fixture expectation, not the parser. Fixed by asserting the exact EDF linear conversion formula and endpoint mapping; v2 passed 4/4. Failed log preserved privately: `.../paper-b/cmj0a/receipts/synthetic_unittest_v1.log`.
- **QA pre-tolerance-fix run preserved:** earlier QA run flagged five timestamp-alignment boundary values at `0.05000000000291038 s` against a strict `0.05 s` comparator; root cause was 0.1 s text-onset rounding plus binary float comparison, not a data error. Tolerance corrected to `0.050001 s`; final QA and independent replay passed 130/130. Pre-fix QA results/log/public summary preserved under `.../paper-b/cmj0a/qa/pre_tolerance_fix/`.
- No unresolved verification discrepancy remains; all final fresh checks pass.

## 4. Scope/limitations

This verification confirms technical partition/guard/acquisition/QA/environment integrity only. It does not perform model training, adaptation evaluation, predictive metrics, preprocessing selection, subject exclusion, sealed-test access, or methodology approval. Data anomalies (clipping/saturation, large jumps, two nonzero-duration lights markers) remain explicitly documented for researcher review/remediation; see `CMJ_0A_RECORDING_AND_ANNOTATION_QA_REPORT.md`.
