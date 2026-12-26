#!/usr/bin/env python3
"""P7-A2-R Task 1 independent analytical + MNE 1.13.2 implementation audit."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import json, math
from pathlib import Path
import numpy as np
from scipy import signal as sps
import mne
from mne.preprocessing._fmri_gradient import GradientRemover
from mne.preprocessing import remove_fmri_gradient_artifact

from p7a2r_preprocessing import (
    analytical_aas_response, apply_aas_ndarray, gradient_aas_crop,
    gradient_template_residual_ratio, gradient_temporal_residual_rms_ratio,
    max_possible_support_frames, minimum_volumes_for_support,
    expected_first_last_valid, support_from_actual_triggers,
    waveform_metrics,
)
from p7a2r_fixtures import generate_gradient_neural_fixture

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
TR = 1.94
FS = 200.0
SPACING = int(round(TR * FS))
WINDOWS = [(4, 4), (8, 8), (12, 12), (16, 16), (24, 24), (32, 32)]


def empirical_tone_response(K, freq, nvol=140, fs=FS, tr=TR, offset_samples=0):
    spacing = int(round(tr * fs))
    n = nvol * spacing
    t = np.arange(n) / float(fs)
    x = np.cos(2.0 * np.pi * freq * t)
    trig = np.arange(nvol, dtype=np.int64) * spacing + int(offset_samples)
    if offset_samples:
        x = np.cos(2.0 * np.pi * freq * (t - offset_samples / fs))
    gr = GradientRemover(x[None, :], trig, window=(K, K), tr_tol=1)
    y = gr.corrected[0]
    st = int(trig[K]); en = int(trig[nvol - K])
    tt = np.arange(en - st) / float(fs) + st / float(fs)
    A = np.column_stack([np.cos(2 * np.pi * freq * tt), np.sin(2 * np.pi * freq * tt)])
    coef = np.linalg.lstsq(A, y[st:en], rcond=None)[0]
    return float(np.hypot(coef[0], coef[1]))


def main():
    out = {
        "schema": "p7a2r-analytical-audit-v1",
        "stage": "P7-A2-R",
        "mne_version": mne.__version__,
        "tr_s": TR,
        "analytical_hypothesis": "H_K(f) = 1 - (1/K) sum_{k=1..K} cos(2*pi*f*k*TR) for MNE window=(K,K)",
        "key_values": {},
        "dense_frequency_response": {},
        "empirical_vs_analytical": {},
        "template_boundary_audit": {},
        "trigger_rounding_jitter_audit": {},
        "hardcoded_metadata_audit": {},
        "residual_contamination_audit": {},
        "support_arithmetic_audit": {},
        "separation_of_causes": {},
    }
    # Key values
    for K in (4, 8, 12, 16, 24, 32):
        h = float(analytical_aas_response([10.0], TR, K, K)[0])
        out["key_values"][f"K{K}_at_10Hz"] = h
    out["key_values"]["K4_exact_10Hz_expected_1.25_error"] = abs(out["key_values"]["K4_at_10Hz"] - 1.25)
    out["key_values"]["K8_exact_10Hz_expected_1.0238728757_error"] = abs(out["key_values"]["K8_at_10Hz"] - 1.0238728757031172)
    # Dense response: analytic reference and summary
    freqs_dense = np.linspace(0.2, 45.0, 22401)
    harmonics = np.arange(1, 100) / TR
    near_harm = np.zeros_like(freqs_dense, dtype=bool)
    for h in harmonics:
        near_harm |= np.abs(freqs_dense - h) < 0.02
    band_mask = (freqs_dense >= 1.0) & (~near_harm)
    sel_freqs = [1.0, 2.0, 3.0, 5.0, 8.0, 9.0, 9.5, 10.0, 10.5, 11.0, 12.0, 13.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0]
    for before, after in WINDOWS:
        K = before
        H = analytical_aas_response(freqs_dense, TR, before, after)
        hm = H[band_mask]
        fr = {}
        for f in sel_freqs:
            fr[str(f)] = float(analytical_aas_response([f], TR, before, after)[0])
        out["dense_frequency_response"][f"window_{before}_{after}"] = {
            "H_at_selected_freqs": fr,
            "max_abs_amplitude_away_0.02Hz_harmonics": float(hm.max()),
            "min_abs_amplitude_away_0.02Hz_harmonics": float(hm.min()),
            "p05_amplitude_away": float(np.percentile(hm, 5)),
            "p95_amplitude_away": float(np.percentile(hm, 95)),
            "fraction_outside_0.95_1.05_away": float(np.mean((hm < 0.95) | (hm > 1.05))),
            "fraction_outside_0.90_1.10_away": float(np.mean((hm < 0.90) | (hm > 1.10))),
            "exact_harmonic_notch_positions_Hz_first6": [float(x) for x in harmonics[:6]],
            "harmonics_are_zero": bool(np.allclose(analytical_aas_response(harmonics[:20], TR, before, after), 0.0, atol=1e-12)),
        }
        # alpha range separate
        fa = np.linspace(8.0, 12.0, 20001)
        near_a = np.zeros_like(fa, dtype=bool)
        for h in harmonics:
            near_a |= np.abs(fa - h) < 0.03
        ha = analytical_aas_response(fa[~near_a], TR, before, after)
        out["dense_frequency_response"][f"window_{before}_{after}"]["alpha_8_12_away_0.03Hz"] = {
            "max_amplitude": float(ha.max()), "min_amplitude": float(ha.min()),
            "max_power_ratio": float(ha.max() ** 2), "min_power_ratio": float(ha.min() ** 2),
            "max_at_Hz": float(fa[~near_a][int(np.argmax(ha))]),
        }
    # Empirical vs analytical pure tones
    tone_freqs = [1.0, 2.0, 3.0, 5.0, 8.0, 9.0, 9.5, 10.0, 10.5, 11.0, 12.0, 13.0, 15.0, 20.0, 30.0, 40.0, 45.0]
    for before, after in WINDOWS:
        emp = {}
        diffs = []
        for f in tone_freqs:
            e = empirical_tone_response(before, f, nvol=140, fs=FS, tr=TR)
            a = float(analytical_aas_response([f], TR, before, after)[0])
            emp[str(f)] = {"empirical_amplitude": e, "analytical_H": a,
                           "difference_empirical_minus_analytical": e - a}
            if f >= 3.0:
                diffs.append(abs(e - a))
        out["empirical_vs_analytical"][f"window_{before}_{after}"] = {
            "points": emp,
            "max_abs_diff_f_ge_3Hz": float(max(diffs)),
            "note": "Low-frequency (<3 Hz) differences reflect MNE per-TR linear detrending over TR=1.94s, not template arithmetic.",
        }
    # Template construction / boundary audit
    rng = np.random.RandomState(42)
    nvol = 60; spacing = 388; n = nvol * spacing
    x = rng.randn(3, n)
    trig = np.arange(nvol, dtype=np.int64) * spacing
    bounds = {}
    for K in (4, 8, 16):
        gr = GradientRemover(x.copy(), trig, window=(K, K), tr_tol=1)
        max_template_error = 0.0
        for n_idx in range(K, nvol - K):
            expected = 0.5 * np.mean([gr.get_tr_detrended(j) for j in range(n_idx - K, n_idx)], axis=0) \
                       + 0.5 * np.mean([gr.get_tr_detrended(j) for j in range(n_idx + 1, n_idx + K + 1)], axis=0)
            max_template_error = max(max_template_error, float(np.max(np.abs(gr.get_tr_template(n_idx) - expected))))
        edge_errors = []
        for n_idx in list(range(0, K)) + list(range(nvol - K, nvol)):
            edge_errors.append(float(np.max(np.abs(gr.get_tr_template(n_idx)))))
            det = sps.detrend(x[:, trig[n_idx]:trig[n_idx] + spacing], axis=-1)
            edge_errors.append(float(np.max(np.abs(gr.get_tr_corrected(n_idx) - det))))
        # Raw wrapper equality on short segment
        raw = mne.io.RawArray(x * 1e-6, mne.create_info(["A", "B", "C"], FS, ["eeg", "eeg", "eeg"], verbose="error"), verbose="error")
        raw_corr = remove_fmri_gradient_artifact(raw, trig, window=(K, K), tr_tol=1, picks=["A", "B", "C"], copy=True, verbose="error")
        wrapper_diff = float(np.max(np.abs(raw_corr.get_data() * 1e6 - gr.corrected)))
        bounds[f"K{K}"] = {
            "max_template_construction_abs_error": max_template_error,
            "max_edge_template_zero_or_detrended_error": float(max(edge_errors)),
            "raw_wrapper_vs_GradientRemover_max_abs_diff": wrapper_diff,
            "n_tr": nvol, "window": [K, K],
            "edge_uncorrected_or_detrended_only_tr_indices": {
                "leading": list(range(0, K)), "trailing": list(range(nvol - K, nvol))
            },
        }
    out["template_boundary_audit"] = bounds
    # Trigger offset, jitter and sample rounding
    def artifact_signal(seed, fs, tr, nvol, drift=0.08, jitter_deg=2.0):
        rng2 = np.random.RandomState(seed)
        spacing2 = int(round(tr * fs))
        n2 = nvol * spacing2
        base_t = np.arange(spacing2) / fs
        pat = rng2.randn(2); pat /= np.linalg.norm(pat)
        art = np.zeros((2, n2))
        for k in range(nvol):
            ph = np.deg2rad(jitter_deg) * rng2.randn()
            w = 0.7 * np.sin(2 * np.pi * 55 * base_t + ph) + 0.5 * np.sin(2 * np.pi * 23 * base_t + ph)
            art[:, k * spacing2:(k + 1) * spacing2] = np.outer(pat, 60 * w)
        return art, spacing2
    art200, sp200 = artifact_signal(9901, FS, TR, 100)
    ideal200 = np.arange(100, dtype=np.int64) * sp200
    gr_base = GradientRemover(art200, ideal200, window=(8, 8), tr_tol=1).corrected
    # global offset invariance
    art_off = np.concatenate([np.zeros((2, 5)), art200], axis=1)
    trig_off = ideal200 + 5
    gr_off = GradientRemover(art_off, trig_off, window=(8, 8), tr_tol=1).corrected
    offset_diff = float(np.max(np.abs(gr_off[:, 5:] - gr_base)))
    # Valid bounded trigger-onset jitter with tr_tol=1: gaps repeat [387,388,389]
    # (median 388, max deviation 1); trigger times stay within -1/0 sample of ideal grid.
    gaps = np.tile([387, 388, 389], 33)
    trig_jit = np.concatenate([[0], np.cumsum(gaps)]).astype(np.int64)
    jit_ok = bool(np.max(np.abs(np.diff(trig_jit) - int(np.median(np.diff(trig_jit))))) <= 1)
    gr_jit = GradientRemover(art200, trig_jit, window=(8, 8), tr_tol=1).corrected if jit_ok else None
    tr8 = 8; sp8 = 388
    # template residual for jitter
    def tpl_ratio_from_full(raw, post, trig, K):
        pre_acc = np.zeros((raw.shape[0], sp8)); post_acc = np.zeros_like(pre_acc)
        used = 0
        for k in range(K, len(trig) - K):
            st = int(trig[k]); en = st + sp8
            if en > raw.shape[1] or en > post.shape[1]:
                continue
            pre_acc += sps.detrend(raw[:, st:en], axis=-1)
            post_acc += sps.detrend(post[:, st:en], axis=-1)
            used += 1
        return float(np.sqrt(np.mean((post_acc / max(1, used)) ** 2)) / (np.sqrt(np.mean((pre_acc / max(1, used)) ** 2)) + 1e-12)), used
    base_ratio, _ = tpl_ratio_from_full(art200, gr_base, ideal200, 8)
    jit_ratio, _ = tpl_ratio_from_full(art200, gr_jit, trig_jit, 8) if gr_jit is not None else (None, 0)
    # sample rounding at native 5000 Hz with non-integer TR sample spacing
    fs_n = 5000.0
    tr_round = 1.9403
    sp_ideal = tr_round * fs_n  # 9701.5 samples
    nvol_n = 40
    trig_round = np.rint(np.arange(nvol_n) * sp_ideal).astype(np.int64)
    rng3 = np.random.RandomState(9903)
    spn = int(round(np.median(np.diff(trig_round))))
    n_n = nvol_n * spn + spn
    base_tn = np.arange(spn) / fs_n
    patn = np.array([0.8, 0.6])
    artn = np.zeros((2, n_n))
    for k in range(nvol_n):
        ph = np.deg2rad(1.0) * rng3.randn()
        w = 0.7 * np.sin(2 * np.pi * 55.0 * base_tn + ph) + 0.5 * np.sin(2 * np.pi * 23.0 * base_tn + ph)
        st = int(trig_round[k]); en = st + spn
        if en <= n_n:
            artn[:, st:en] = np.outer(patn, 60 * w)
    # MNE uses its own rounded median spacing; triggers anchored at rounded samples; use tr_tol=1
    gr_native_round = GradientRemover(artn[:, :int(trig_round[-1]) + spn], trig_round,
                                      window=(8, 8), tr_tol=1)
    native_round_spacing = int(gr_native_round.tr_spacing)
    n_unq_diffs = [int(x) for x in np.unique(np.diff(trig_round))]
    # Valid bounded native 5000 Hz trigger jitter: gaps repeat [9699,9700,9701]
    # (median 9700, max deviation 1); triggers within -1/0 native sample of ideal grid.
    ngaps = np.tile([9699, 9700, 9701], 13)
    trig_njit = np.concatenate([[0], np.cumsum(ngaps)]).astype(np.int64)
    jit_native_ok = True
    try:
        gr_njit = GradientRemover(artn[:, :int(trig_njit[-1]) + spn], trig_njit, window=(8, 8), tr_tol=1)
    except Exception as e:
        jit_native_ok = False; gr_njit = None; jit_native_err = str(e)
    out["trigger_rounding_jitter_audit"] = {
        "global_offset_5_samples_crop_invariance_max_abs_diff": offset_diff,
        "per_TR_trigger_jitter_200Hz": {
            "pattern": "valid bounded trigger-onset jitter: gaps repeat 387/388/389 samples (median 388, max deviation 1; triggers stay within -1/0 sample of ideal grid; <=5 ms at 200 Hz)",
            "accepted_by_tr_tol_1": jit_ok,
            "clean_template_residual_ratio": base_ratio,
            "jittered_template_residual_ratio": jit_ratio,
            "note": "Trigger onset jitter on top of an artifact fixed to scanner clock leaves residual; at native 5000 Hz one sample is 0.2 ms.",
        },
        "native_5000Hz_TR_1.9403s_noninteger_spacing": {
            "nominal_TR_samples": sp_ideal,
            "rounded_trigger_diffs_unique": n_unq_diffs,
            "GradientRemover_tr_spacing": native_round_spacing,
            "accepted_tr_tol_1": bool(native_round_spacing > 0),
            "note": "MNE anchors each epoch at its own integer trigger sample and uses int(round(median(diff))) as fixed epoch length; sample rounding error <=0.5 native sample =0.1 ms at 5000 Hz.",
        },
        "native_5000Hz_trigger_jitter_plusminus1_sample": {
            "pattern": "valid bounded native jitter: gaps repeat 9699/9700/9701 samples (median 9700, max deviation 1; triggers stay within -1/0 native sample of ideal grid; 0.2 ms/sample)",
            "accepted_tr_tol_1": bool(jit_native_ok),
            "error_if_any": None if jit_native_ok else jit_native_err,
        },
    }
    # Hardcoded metadata audit
    p7p = REPO / "pilot/transfer/p7/p7a2p/p7a2p_preprocessing.py"
    lines = p7p.read_text(encoding="utf-8").splitlines()
    hit = [{"line": i + 1, "text": l.strip()} for i, l in enumerate(lines) if "window=(4,4)" in l]
    out["hardcoded_metadata_audit"] = {
        "file": "pilot/transfer/p7/p7a2p/p7a2p_preprocessing.py",
        "matches": hit,
        "signal_processing_effect": "none for non-(4,4) development diagnostics: MNE window argument was taken from config; only returned provenance string lied.",
        "provenance_effect": "Recorded metadata could falsely claim configuration (4,4) when another window was used; V2 uses dynamic metadata.",
        "mne_default_window": [4, 4],
    }
    # Residual contamination audit on an overlap stress fixture
    cfg_dummy = {"contract": {"required19": [f"E{i:02d}" for i in range(1, 20)]}}
    spec = {
        "id": "audit_overlap_seed_9001", "seed": 9001, "fs_hz": 200.0, "tr_s": 1.94,
        "n_volumes": 100, "gradient_amp_uv": 70.0, "drift": 0.12,
        "phase_jitter_deg": 3.0, "alpha_f_hz": 10.0, "neural_amp_uv": 10.0,
        "noise_uv": 1.5, "gradient_neural_overlap_rho": 0.85,
    }
    fx = generate_gradient_neural_fixture(spec, cfg_dummy["contract"]["required19"])
    trig = fx["triggers"]; spacing = fx["spacing_samples"]; fs = fx["fs_hz"]
    audit_windows = (4, 8, 16, 32)
    rc = {}
    for K in audit_windows:
        gr_a = GradientRemover(fx["gradient"], trig, window=(K, K), tr_tol=1)
        gr_n = GradientRemover(fx["neural"], trig, window=(K, K), tr_tol=1)
        corr_a = gr_a.corrected; corr_n = gr_n.corrected
        # linearity check on one interior subset? full mixture is expensive; use neural+gradient full once for K=8 only? do full for all small arrays (100*388*19 ~0.7M)
        gr_m = GradientRemover(fx["gradient"] + fx["neural"], trig, window=(K, K), tr_tol=1)
        corr_m = gr_m.corrected
        st = int(trig[K]); en = int(trig[-K])
        truth = fx["neural"][:, st:en]
        paired = (corr_m - corr_a)[:, st:en]
        isolated = corr_n[:, st:en]
        naive = corr_m[:, st:en]
        tpl_ratio, _ = gradient_template_residual_ratio(fx["gradient"], corr_a, trig, K, K)
        rms_ratio = gradient_temporal_residual_rms_ratio(fx["gradient"], corr_a, trig, K, K)
        wm_paired = waveform_metrics(paired, truth)
        wm_iso = waveform_metrics(isolated, truth)
        wm_naive = waveform_metrics(naive, truth)
        # alpha component source projection
        q = fx["source_maps"]["alpha"]
        wm_alpha_paired = waveform_metrics(paired.T @ q, truth.T @ q)
        wm_alpha_naive = waveform_metrics(naive.T @ q, truth.T @ q)
        alpha_rho = float(q @ (fx["gradient"][:, st:en].mean(axis=1) / (np.linalg.norm(fx["gradient"][:, st:en].mean(axis=1)) + 1e-12)))
        rc[f"window_{K}_{K}"] = {
            "gradient_template_residual_ratio": tpl_ratio,
            "gradient_temporal_residual_rms_ratio": rms_ratio,
            "paired_vs_isolated_max_abs_diff": float(np.max(np.abs(paired - isolated))),
            "naive_mixture_retention_slope_whole": wm_naive["retention_slope"],
            "paired_counterfactual_retention_slope_whole": wm_paired["retention_slope"],
            "isolated_neural_only_retention_slope_whole": wm_iso["retention_slope"],
            "naive_mixture_correlation_whole": wm_naive["correlation"],
            "paired_counterfactual_correlation_whole": wm_paired["correlation"],
            "naive_mixture_relative_rms_error_whole": wm_naive["relative_rms_error"],
            "paired_counterfactual_relative_rms_error_whole": wm_paired["relative_rms_error"],
            "naive_mixture_retention_slope_alpha_component": wm_alpha_naive["retention_slope"],
            "paired_counterfactual_retention_slope_alpha_component": wm_alpha_paired["retention_slope"],
            "naive_mixture_correlation_alpha_component": wm_alpha_naive["correlation"],
            "paired_counterfactual_correlation_alpha_component": wm_alpha_paired["correlation"],
            "alpha_source_spatial_overlap_with_gradient_mean": alpha_rho,
            "gradient_residual_to_neural_rms_ratio": float(np.sqrt(np.mean(corr_a[:, st:en] ** 2)) / np.sqrt(np.mean(truth ** 2))),
        }
    out["residual_contamination_audit"] = {
        "fixture": spec, "results": rc,
        "conclusion": "AAS is linear in data; paired-counterfactual F(A+N)-F(A) equals isolated F(N) to numerical precision. Naive retention on mixture can be biased by residual artifact when residual shares spatial/spectral structure with neural truth; isolated transfer separates neural transfer from residual contamination.",
    }
    # Support arithmetic audit
    sup = {}
    for before, after in WINDOWS:
        K = before
        t = expected_first_last_valid(661, TR, 200.0, before, after)
        trig661 = np.arange(661, dtype=np.int64) * SPACING
        actual = support_from_actual_triggers(trig661, FS, before, after)
        sup[f"window_{before}_{after}"] = {
            **t,
            "actual_trigger_check": actual,
            "min_V_for_S501_equals_501_plus_edges_plus_history": bool(
                minimum_volumes_for_support(501, TR, before, after) == 501 + before + after + math.ceil(16.0 / TR - 1e-12)
            ),
            "max_support_at_V661": max_possible_support_frames(661, TR, before, after),
            "slack_frames_at_V661_vs_S501": max_possible_support_frames(661, TR, before, after) - 501,
        }
    out["support_arithmetic_audit"] = sup
    out["separation_of_causes"] = {
        "implementation_defects": [
            "P7-A2-P gradient_aas_crop metadata string hardcoded window=(4,4); signal processing used configured window correctly (provenance-only defect; fixed in V2 with dynamic metadata).",
            "P7-A2-P gradient_template_metric coupled pre/post detrending and used single combined regression slope, allowing frequency-specific distortion and residual artifact contamination to be conflated.",
        ],
        "intrinsic_algorithmic_limitations": [
            "Any periodic neighbor-template subtraction has exact zeros at TR harmonics m/TR (0.5155 Hz spacing at TR 1.94 s) for phase-coherent signal; no window removes this null space.",
            "Amplitude ripple is frequency-specific; (8,8) improves 10 Hz by coincidence (H=1.0239) while remaining up to ~1.296 at other frequencies; (4,4) has H(10Hz)=1.250 but also 1.380 peaks.",
            "Larger symmetric windows narrow notches and reduce ripple away from harmonics but increase edge loss and sensitivity to slow artifact drift/nonstationarity.",
            "Per-TR linear detrending in official MNE additionally attenuates low-frequency (<~2 Hz) signal and couples epoch boundaries.",
        ],
        "synthetic_fixture_limitations": [
            "Synthetic gradient/BCG artifacts cannot establish real scanner stability, head motion, electrode impedance or noise properties; synthetic pass only qualifies eligibility for future technical-pilot review.",
            "Stationary pure-tone sweep is a stress test; realistic stochastic 1/f + burst neural processes are required for preservation qualification.",
            "No synthetic fixture can validate real neural ground truth in EEG-fMRI because true neural signal is unobservable.",
        ],
    }
    (HERE / "P7A2R_ANALYTICAL_AUDIT_RESULTS.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({
        "key_values": out["key_values"],
        "template_max_errors": {k: {"template_err": v["max_template_construction_abs_error"],
                                    "wrapper_diff": v["raw_wrapper_vs_GradientRemover_max_abs_diff"]} for k, v in bounds.items()},
        "empirical_max_diff_f_ge3": {k: v["max_abs_diff_f_ge_3Hz"] for k, v in out["empirical_vs_analytical"].items()},
        "hardcoded_matches": hit,
        "support": {k: {"max661": v["max_support_at_V661"], "slack": v["slack_frames_at_V661_vs_S501"],
                        "minV": v["min_saved_volumes_for_S501"]} for k, v in sup.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
