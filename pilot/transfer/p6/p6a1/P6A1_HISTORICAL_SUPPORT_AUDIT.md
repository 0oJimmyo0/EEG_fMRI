# P6-A1 — Historical Temporal-Support and Alignment Audit

Status: **historical NeuroBOLT EEG window convention resolved from executable accepted code and verified with independent fixtures and bounded authorized-scan metadata checks.** This audit changes no historical P5/P4/P3/P2/P1 file, config, cache or result. The exposed locked-test partition and closed development partition were not accessed; only the three private-allowlist training-role scans were used for bounded metadata checks.

## 1. Frozen historical convention (executable source evidence)

- **Dataset/release:** `NeurdyLab/NeuroBOLT` revision `dcec0d2c7fb2e8902b54f5b0245e847667937ea4`.
- **Source and target sampling:** native EEGLAB release `.set/.fdt` at **250 Hz**, units microvolts (`µV`); event-preserving MNE resample to **200 Hz** with `R149` trigger event mapping (`pilot/transfer/p5/p5b1_production_loader.py` `_extract_raw_eeg`, lines 286–365). Historical context/fitting code uses the 200-Hz resampled samples and mapped triggers (`pilot/protocol.py` lines 29–39). Resampling itself is a full-record FIR operation and creates temporal dependence across the full recording, not an isolated 16-s window.
- **Trigger index `t`:** `t` denotes the **sample index of an R149 scanner trigger in the 200-Hz event-preserving resampled recording**, relative to `first_samp = 0` (`trigger_samples = events_resampled[:, 0] - first_samp`, P5 production loader line 317). It is not a frame-row index and not a trigger-event ordinal.
- **Frame selection/frame labels:** `pilot/protocol.py::frame_indices(triggers, samples, history=3200, interval=420)` and P5 production loader `_frame_indices` compute `np.flatnonzero((triggers >= 3200) & (triggers <= samples))`; all selected frames must be contiguous, count **567**, with trigger spacing **420 ± 2 samples** (TR 2.1 s at 200 Hz), and inclusive window bounds require `max(ends)+1 <= samples`. For the selected training scans, the 567 valid frame labels span **`8..574`** inclusive (first frame label `8`, last `574`) in the released trigger sequence: 8 earlier trigger events precede the 16-s history support and are excluded.
- **Window start/end and indexing:** `pilot/protocol.py::windows(eeg, ends, length=3200)` slices `eeg[:, end - 3200 : end]`. Therefore each nominal epoch end index `t` has:
  - **start sample index:** `t − 3200`
  - **end sample index (exclusive):** `t`
  - **inclusive retained samples:** `t − 3200 … t − 1` (3200 samples)
  - **interval:** `[t − 16 s, t)` at 200 Hz, **left-inclusive, right-exclusive**, a **16-s pre-trigger observation interval** ending at the trigger sample (not a trigger-centered `[-8 s, +8 s)` interval; no post-trigger samples retained, and no causal-only shorter window).
- **Inclusive extended support and epoch centering:** P5 production loader `_centered_windows` (lines 227–240) and Stage-D `tokens.py::waveforms` (`extended = windows(eeg, ends + 1, 3201); return extended[..., :-1] - extended.mean(axis=-1)`) extract the **inclusive 3201-sample extended interval** `[t − 3200, t]` including the trigger sample at `t`, subtract the per-channel mean over those **3201** samples, and then **discard the last sample** to retain the first **3200** samples `[t − 3200, t)`. Thus:
  - the trigger sample at `t` enters the centering mean only; it is **not** retained as an input sample;
  - this is **per-window epoch mean centering**, not temporal recentering or alignment shift;
  - retained waveform sample count is **3200** per channel per frame.
- **Historical high-pass filter:** P5 production loader `_extract_raw_eeg` (lines 343–347) applies `mne.filter.filter_data(eeg.astype(float64), 200, 0.5, None, verbose='ERROR')` as a **full-record** zero-phase FIR high-pass at **0.5 Hz** before window extraction/centering. MNE's default 0.5-Hz high-pass FIR at 200 Hz has length **1321 samples = 6.605 s** (half-support ~3.30 s each side plus boundary handling); together with full-record resampling this creates information dependence outside the nominal 16-s model input interval and justifies not claiming strict isolated/causal-window processing.
- **Historical support frame indices:** historical accepted code defines `SUPPORT = np.arange(33, 534)` (`pilot/transfer/p5/p5b0_config.py` lines 25–29; P5 stage C/D/E and fitting use `features[SUPPORT]`, `targets[SUPPORT]` and `slice(33, 534)`, e.g. `p5b0_stage_c_test_qualification.py` lines 52–58, `p5b0_fitting.py` lines 65–69/409, `p5b0_stage_e_scoring.py` lines 76–77/617). In the 567-row aligned feature/target sequence these are **support position/row indices 33–533 inclusive = 501 rows**. Because row index 0 corresponds to frame label 8, support rows 33–533 correspond to **underlying frame labels `frames[33:534] = 41..541` inclusive**; their window end sample indices are `trigger_samples[33:534]`. Both row indices and underlying frame labels/triggers are recorded and verified explicitly to prevent off-by-eight alignment confusion.
- **Nominal temporal bins (confirmed from the 16-s pre-trigger interval):** since `[t−16s,t)` is the observation interval, the four nominal 4-s bins are frozen as `[t−16,t−12)`, `[t−12,t−8)`, `[t−8,t−4)`, `[t−4,t)`, corresponding to retained window sample offsets `[0,800)`, `[800,1600)`, `[1600,2400)`, `[2400,3200)` at 200 Hz. Executable historical code confirms this is a pre-trigger interval, so no discrepancy stop is triggered and no causal-only, future-context, additional-sample or changed EEG–BOLD alignment window was introduced.

## 2. Distinguishing nominal duration, effective receptive field and information availability

| Concept | Historical contract |
|---|---|
| Nominal model observation duration | **16 s = 3200 samples** at 200 Hz, pre-trigger `[t−16 s, t)` per frame |
| Trigger sample retained? | No; sample `t` enters only the 3201-sample centering mean |
| Per-window centering | Mean over inclusive `[t−3200, t]` (3201 samples), subtracted from retained first 3200 samples |
| Full-record resampling | Native 250 Hz → event-preserving 200 Hz MNE resample over the full recording; anti-aliasing FIR context beyond the nominal window |
| Full-record high-pass | 0.5-Hz zero-phase FIR over the full recording (length 1321 samples ≈ 6.605 s per MNE default at 200 Hz); distant samples can affect nominal window values via the filter response and boundary handling |
| Effective preprocessing receptive field | Depends on full-record resampling filter, full-record 0.5-Hz FIR (edge/extended response), and centering; not strictly confined to 16 s even before model attention |
| Actual information availability | Every model observes the same 16-s nominal interval/support for input construction, but preprocessing dependence outside the interval and contextual model attention across the window (and UBM full-record RobustScaler) mean information dependence is broader than the nominal interval; no strict causal/isolated-window claim is made |

## 3. Independent synthetic fixture verification (no real scans)

Implemented in `pilot/transfer/p6/p6a1/p6a1_historical_support.py` and executed in `pilot/transfer/p6/p6a1/test_p6a1.py` and the conventional qualification receipt. Fixtures cover:

1. **Index-coded ramp/centering:** `centered_windows` matches an independently written explicit extended-window mean subtraction (atol `1e-3` for float32 ramp of magnitude ~8000); channel slopes remain monotone, detecting temporal reversal and channel-axis swaps.
2. **Inclusive trigger endpoint semantics:** an impulse at the inclusive endpoint `t=4000` produces `-1/3201` at every retained sample and zero spike in the retained window, confirming endpoint enters mean only; an impulse at window start `t−3200=800` produces `1−1/3201` at retained sample 0. Direct comparison against naive centering over only the first 3200 samples matches the exact analytical identity `(mean_retained − x[t]) / 3201` (max abs diff `<1e-6`).
3. **Boundary failures:** ends `-1`, `3199`, and beyond recording length fail closed with `DataContractError`; minimum valid end `3200` and near-end `4000`/valid bounds verified.
4. **Bin coverage and ordering:** sample offsets `[0,800),[800,1600),[1600,2400),[2400,3200)` cover exactly 3200 samples with no gap/overlap; ramp bin means are strictly increasing in chronological order.
5. **Impulse/index-coded off-by-one detection:** explicit first/last retained sample formulas verified against index-coded arrays; temporal reversal would violate monotone retained ramp checks.
6. **Context expansion full-record filter fixture:** a distant out-of-window impulse at sample 9900 (100 samples before the nominal window `[10000,13200)`) changes the window after full-record 0.5-Hz high-pass by max abs **≈2.06** (fixture value recorded in receipt; MNE default 1321-sample filter support spans it), directly demonstrating that full-record filtering creates information dependence outside the nominal 16-s window. A farther impulse at sample 9000 changes values by ≈1.0e-13 (nonzero tail), showing dependence decays with distance but is not exactly zero.
7. **Nominal pooling permutation fixture:** synthetic token bins `[1,10,100,1000]` produce ordered bin means preserving exact chronological order; bin-level permutation changes ordered output while global mean remains 277.75 (invariant), as expected for the separate mean operation.

All boolean fixtures passed (`checks` recorded in conventional qualification receipt; see `P6A1_CONVENTIONAL_BASELINE_VERIFICATION.md`).

## 4. Bounded authorized-scan support metadata verification

For each of the three private-allowlist training-role scans (`slot_1`, `slot_2`, `slot_3`; no scan/participant identifiers in public reports), `p6a1_qualify_conventional.py` verified before any feature use:

- source `.set/.fdt` LFS SHA-256 and byte sizes against the training-only release metadata digest (digest withheld from public artifacts) before decode (no BOLD target pickle opened);
- source sampling 250 Hz, event-preserving resample to 200 Hz with `R149` trigger remapping;
- contiguous 567 valid frames (`frames` labels `8..574`), first valid trigger sample ≥3200 and last ≤ source samples;
- support row indices exactly `33..533` inclusive (501 rows); support frame labels exactly `frames[33:534]` (contiguous `41..541`); support window end samples exactly `trigger_samples[33:534]` (strictly increasing, spacing 420 ± 2 samples);
- all 501 support window bounds satisfy `end ≥ 3200` and `end + 1 ≤ source_samples` (inclusive endpoint valid), and window index identity `start = end − 3200`, retained sample count `3200`;
- 19-channel harmonized order present/selected without duplication, finite source EEG;
- exact aggregate labels, trigger sample ranges and booleans are recorded per slot in the private conventional qualification receipt; public report includes aggregate counts/booleans and not private scan IDs. The historical 26-channel cache parity check additionally confirmed frame/trigger alignment for all 567 rows against committed historical caches using only training-role scans.

## 5. Implications and limits

- Nominal support contract remains 16-s pre-trigger `[t−16s,t)` with inclusive 3201-sample epoch-centering and support rows 33–533 (501 frames); historical bins are four ordered 4-s bins from this interval.
- Historical 26-channel P5-B1 result remains separate and unchanged; the new 19-channel qualification preserves the same nominal support but not the same channel count.
- Full-record resampling/filtering (and UBM full-record RobustScaler) mean no model path is claimed to be strictly causal-window isolated or free of information dependence outside the nominal interval; this is recorded as a preprocessing characteristic, not hidden.
- No causal-only window, future context, additional EEG samples or changed EEG–BOLD alignment was introduced.
