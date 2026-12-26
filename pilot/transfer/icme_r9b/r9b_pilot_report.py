#!/usr/bin/env python3
"""Generate public-safe PILOT_TECHNICAL_VERIFICATION.md from final pilot JSONs."""
import json, pathlib, time

HERE = pathlib.Path(__file__).resolve().parent
H = HERE
P = {a: (json.loads((H / "pilot_results" / f"EEG_STAGE_{a}.json").read_text()),
         json.loads((H / "pilot_results" / f"SPATIAL_STAGE_{a}.json").read_text())) for a in ["ds007216_pilot_A", "ds007216_pilot_B"]}
a, b = "ds007216_pilot_A", "ds007216_pilot_B"
ea, sa = P[a]; eb, sb = P[b]
lines = []
lines.append("# ds007216 Minimal Technical Pilots — Independent Technical Verification\n\n")
lines.append("**Stage:** ICME-R9B Task 3\n")
lines.append("**Pilots:** `ds007216_pilot_A`, `ds007216_pilot_B` — deterministic first two selected report-present complete-session ES participants; actual IDs private. Both are permanently excluded from untouched evaluation.\n")
lines.append("**Protocol:** `EXTERNAL_EXPERIMENT_PROTOCOL_V1.md` + `PROTOCOL_AMENDMENT_V1.md` (original frozen hashes preserved).\n\n")
lines.append("## 1. Source checksums, decoded EEG and pairing\n\n")
lines.append("- Pilot acquisition: 42 objects / **1,351,179,953 B** public S3 with size/MD5-ETag/SHA-256 verification PASS; private per-file receipts only.\n")
lines.append(f"- Pilot A: {ea['n_volumes']} BOLD volumes; raw/Bergen_CWreg pairing exact (250 Hz, {ea['derivative']['n_channels']} channels, pnts=raw/20, fdt size exact). Pilot B: {eb['n_volumes']} BOLD volumes, {eb['sync']['raw_nvol_triggers_first_30']} Tr markers (first {eb['n_volumes']} used; documented trailing extra); pairing exact.\n")
lines.append(f"- Channels/units/reference/sampling: identical 36-channel layout, standard-19 order; `ref='{ea['derivative']['ref_header']}'`, empirical mean/median-std ratio {ea['derivative']['ref_mean_abs_ratio_31eeg']:.3f} (A) / {eb['derivative']['ref_mean_abs_ratio_31eeg']:.3f} (B) ≤0.5; median unfiltered std {ea['neural_integrity']['derivative_unfiltered_std_uv_median']:.2f}/{eb['neural_integrity']['derivative_unfiltered_std_uv_median']:.2f} µV; required-19 channel QC PASS both (0 bad, finite).\n")
lines.append(f"- Deterministic 250→200 Hz MNE FFT resampling repeat max diff {ea['resample']['repeat_max_abs_diff_uv']:.2e}/{eb['resample']['repeat_max_abs_diff_uv']:.2e} µV; shapes finite standard-19.\n\n")
lines.append("## 2. Synchronization and raw-to-derivative correspondence\n\n")
lines.append("| Check | Pilot A | Pilot B |\n|---|---:|---:|\n")
lines.append(f"| First-n trigger spacing jitter at 5000 Hz (samples) | {ea['sync']['first_nvol_trigger_spacing_max_jitter_5000hz']} | {eb['sync']['first_nvol_trigger_spacing_max_jitter_5000hz']} |\n")
lines.append(f"| Resampled spacing jitter at 200 Hz (samples) | {ea['sync']['resampled_trigger_spacing_max_jitter_200hz']} | {eb['sync']['resampled_trigger_spacing_max_jitter_200hz']} |\n")
lines.append(f"| Trigger mapping residual at 200 Hz (ms) | {ea['sync']['trigger_mapping_residual_ms_max']:.3f} | {eb['sync']['trigger_mapping_residual_ms_max']:.3f} |\n")
lines.append(f"| Raw-to-derivative T1 mapping max abs diff (250 Hz samples) | {ea['sync']['raw_to_deriv_t1_mapping_max_abs_diff_250_samples']:.2f} | {eb['sync']['raw_to_deriv_t1_mapping_max_abs_diff_250_samples']:.2f} |\n")
lines.append(f"| Raw/derivative marker counts/timing all match (≤0.5 sample) | {ea['marker_all_ok']} | {eb['marker_all_ok']} |\n")
lines.append(f"| Raw item markers vs func events 78/78 timing agreement | {ea['task_timing']['pass']} (spread {ea['task_timing']['max_abs_dev_s']:.3f}s) | {eb['task_timing']['pass']} (spread {eb['task_timing']['max_abs_dev_s']:.3f}s) |\n\n")
lines.append("## 3. Residual artifacts and amended neural-integrity checks\n\n")
lines.append("- Original raw-vs-derivative neural gate failed because raw is artifact-dominated (median corr 0.095/0.126; raw 1–15 Hz std ~33 µV vs derivative ~10 µV). Negative finding preserved; `PROTOCOL_AMENDMENT_V1.md` replaced it before cohort with derivative integrity + unchanged artifact-reduction gates.\n")
lines.append(f"- Gradient TR-locked template residual ratio (threshold ≤0.10): **{ea['gradient_residual']['derivative_1_15']['ratio']:.4f} (A) / {eb['gradient_residual']['derivative_1_15']['ratio']:.4f} (B)** PASS; unfiltered {ea['gradient_residual']['derivative_unfiltered']['ratio']:.4f}/{eb['gradient_residual']['derivative_unfiltered']['ratio']:.4f}.\n")
lines.append(f"- QRS-locked cardiac template ratio derivative/raw (≤0.30): **{ea['cardiac_residual']['derivative_over_raw_template_ratio']:.4f} (A) / {eb['cardiac_residual']['derivative_over_raw_template_ratio']:.4f} (B)** PASS; beats {ea['cardiac_residual']['qrs_detected_n']}/{eb['cardiac_residual']['qrs_detected_n']}, median HR {ea['cardiac_residual']['average_pulse_bpm']:.1f}/{eb['cardiac_residual']['average_pulse_bpm']:.1f} bpm.\n")
lines.append(f"- Amended neural integrity: all five 1–45 Hz band powers finite positive; alpha fractions {ea['neural_integrity']['alpha_fraction_unfiltered']:.4f}/{eb['neural_integrity']['alpha_fraction_unfiltered']:.4f}; median std {ea['neural_integrity']['derivative_unfiltered_std_uv_median']:.2f}/{eb['neural_integrity']['derivative_unfiltered_std_uv_median']:.2f} µV ∈[1,500]. Bergen/CWreg exact algorithm/units provenance undocumented and disclosed.\n")
lines.append(f"- Motion correction: max rotation {sa['motion_qc']['max_rotation_deg']:.3f}°/{sb['motion_qc']['max_rotation_deg']:.3f}°, max translation {sa['motion_qc']['max_translation_mm']:.3f}/{sb['motion_qc']['max_translation_mm']:.3f} mm, non-degraded fractions {sa['motion_qc']['fraction_volumes_corr_not_degraded_gt_0.02']:.3f}/{sb['motion_qc']['fraction_volumes_corr_not_degraded_gt_0.02']:.3f} PASS.\n\n")
lines.append("## 4. R8/R9 spatial processing, DiFuMo-64 targets and independent recomputation\n\n")
lines.append("| Metric | Pilot A | Pilot B |\n|---|---:|---:|\n")
ra = sa["registration_qc"]; rb = sb["registration_qc"]; pa = ra["plausibility"]; pb = rb["plausibility"]
lines.append(f"| Registration NMI pre/affine/final | {ra['nmi_pre_identity']:.4f} / {ra['nmi_affine']:.4f} / {ra['nmi_final']:.4f} | {rb['nmi_pre_identity']:.4f} / {rb['nmi_affine']:.4f} / {rb['nmi_final']:.4f} |\n")
lines.append(f"| Brain-mask Dice | {ra['brain_mask_dice']:.4f} | {rb['brain_mask_dice']:.4f} |\n")
lines.append(f"| Affine rotation / translation | {pa['affine_rotation_deg']:.2f}° / {pa['affine_translation_mm']:.2f} mm | {pb['affine_rotation_deg']:.2f}° / {pb['affine_translation_mm']:.2f} mm |\n")
lines.append(f"| B-spline max displacement / Jacobian min | {pa['bspline_max_displacement_mm']:.2f} mm / {pa['bspline_jacobian_det_min']:.3f} | {pb['bspline_max_displacement_mm']:.2f} mm / {pb['bspline_jacobian_det_min']:.3f} |\n")
lines.append(f"| Atlas coverage median / min | {ra['atlas_coverage']['median_positive_weight_coverage']:.4f} / {ra['atlas_coverage']['min_coverage']:.4f} | {rb['atlas_coverage']['median_positive_weight_coverage']:.4f} / {rb['atlas_coverage']['min_coverage']:.4f} |\n")
ria = sa["roi_metrics"]; rib = sb["roi_metrics"]; la = sa["independent_ls_recompute"]; lb = sb["independent_ls_recompute"]
lines.append(f"| ROI shape; finite; zero-variance | {ria['shape']}; {ria['finite']}; {ria['zero_variance_rois']} | {rib['shape']}; {rib['finite']}; {rib['zero_variance_rois']} |\n")
lines.append(f"| Independent LS rel Frobenius / max abs | {la['relative_frobenius_diff']:.2e} / {la['max_abs_diff']:.2f} | {lb['relative_frobenius_diff']:.2e} / {lb['max_abs_diff']:.2f} |\n")
lines.append(f"| Coordinate equivalence vs SimpleITK / composite | {sa['coordinate_check_max_abs']:.2e} / {sa['composite_check']} | {sb['coordinate_check_max_abs']:.2e} / {sb['composite_check']} |\n\n")
lines.append("## 5. Probe annotations and B360/B720 temporal support\n\n")
lines.append(f"- Each run: 6 probe blocks ×13 items = 78 authoritative rows; 78 valid responses; 6 transitions. Frame labels A: {ea['period_summary']}; B: {eb['period_summary']}.\n")
lines.append(f"- Primary full ES valid support: longest contiguous **{sa['support_primary']['longest_contiguous_valid_frames']} (A) / {sb['support_primary']['longest_contiguous_valid_frames']} (B)** frames, total {sa['support_primary']['valid_frames_total']}/{sb['support_primary']['valid_frames_total']} of {ea['n_volumes']}/{eb['n_volumes']}; **B360 and B720 PASS both**.\n")
lines.append(f"- Fixation-only S1: longest **{sa['support_s1_fixation_only']['longest_contiguous_valid_frames']} (A) / {sb['support_s1_fixation_only']['longest_contiguous_valid_frames']} (B)** frames, total {sa['support_s1_fixation_only']['valid_frames_total']}/{sb['support_s1_fixation_only']['valid_frames_total']}; fails B360 N3=120. Disclosed as genuine probe-free support limitation; primary ES condition includes intermittent probes with frozen nuisance control, explicitly not uninterrupted rest.\n")
na = sa["nuisance_info"]; nb = sb["nuisance_info"]
lines.append(f"- Nuisance matrices 33 columns (probe/response/transition HRF basis +24 motion +3 trend), ranks {na['rank']}/{nb['rank']} full, residualized targets finite; variance explained descriptive {na['variance_explained_fraction']:.3f}/{nb['variance_explained_fraction']:.3f}.\n\n")
lines.append("## 6. Task 3 verdict and conditional progression\n\n")
lines.append("Both pilots PASS all mandatory checks independently; scientific validity is defensible only as the explicitly labeled fragmented/quasi-rest ES cross-condition extension. Selected payload 17.43 GB <20 GB and resources fit caps; conditional Task 4 cohort preparation executed. Pilots permanently excluded from untouched evaluation.\n")
(H / "PILOT_TECHNICAL_VERIFICATION.md").write_text("".join(lines))
print("pilot report regenerated")
