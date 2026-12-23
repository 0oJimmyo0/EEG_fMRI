#!/usr/bin/env python3
"""ICME-R11E Task4 ds002725 distributed-EDF provenance / double-correction audit.

Reuses existing R11B/C private payloads only; no new participant signal acquisition.
Independent raw-EDF diagnostics are separated from exact R11B/C replay validation.
"""
from __future__ import annotations
import csv, json, os, pathlib, sys, time
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k] = '1'
import numpy as np
import mne
from scipy import signal
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'icme_r11b'))
from r11e_common import PRIV, utc, STD19, STD_IDX, sha
from r11e_ds002158_lib import bandpass_sos
import r11b_eeg_lib as r11b
mne.set_log_level('ERROR')

CFG4P = HERE / 'R11E_DS002725_PROVENANCE_CONFIG.json'
CFG4 = json.loads(CFG4P.read_text())
R11B_ROOT = PRIV.parent / 'icme-r11b-internal'
R11B_CFG = json.loads((HERE.parent / 'icme_r11b' / 'R11B_FROZEN_CONFIG.json').read_text())
ALIASES = {
    'ds002725_pilot_A': {
        'payload': R11B_ROOT / 'payload/pilots/ds002725_pilot_A',
        'stored': R11B_ROOT / 'outputs/eeg/ds002725_pilot_A/eeg_stage_metrics_private.json',
        'role': 'R11B technical pilot exposed; permanently excluded from untouched evaluation',
    },
    'ds002725_pilot_B': {
        'payload': R11B_ROOT / 'payload/pilots/ds002725_pilot_B',
        'stored': R11B_ROOT / 'outputs/eeg/ds002725_pilot_B/eeg_stage_metrics_private.json',
        'role': 'R11B technical pilot exposed; permanently excluded from untouched evaluation',
    },
    'ds002725_screen_01': {
        'payload': R11B_ROOT / 'payload/screen/ds002725_screen_01',
        'stored': R11B_ROOT / 'outputs/eeg_r11c/ds002725_screen_01/screen_metrics_private.json',
        'role': 'R11C exposed screen failure; preserved, not eligible as untouched evaluation',
    },
}

def parse_ttl(events_tsv: pathlib.Path, fs: float = 1000.0):
    rows = list(csv.DictReader(events_tsv.open(encoding='utf-8-sig'), delimiter='\t'))
    t = np.asarray([float(r['onset']) for r in rows if str(r['trial_type']) == '10'], dtype=np.float64)
    samp = np.round(t * fs).astype(np.int64)
    return t, samp

def detect_qrs_raw(ecg_uv: np.ndarray, fs: float = 1000.0):
    """Independent MNE find_ecg_events on native raw ECG with R11B/Protocol parameters."""
    med = float(np.median(ecg_uv)); mad = float(np.median(np.abs(ecg_uv - med)))
    lim = 8.0 * 1.4826 * max(mad, 1e-12)
    win = np.clip(ecg_uv, med - lim, med + lim)
    names = list(STD19) + ['ECG']
    types = ['eeg'] * 19 + ['ecg']
    arr = np.zeros((20, len(win)), dtype=np.float64)
    arr[19] = win
    raw = mne.io.RawArray(arr * 1e-6, mne.create_info(names, fs, types, verbose='ERROR'), verbose='ERROR')
    ev, _, _ = mne.preprocessing.find_ecg_events(
        raw, event_id=999, ch_name='ECG', tstart=0.0, l_freq=5.0, h_freq=35.0,
        qrs_threshold='auto', filter_length='10s', reject_by_annotation=False, verbose='ERROR')
    ds = np.sort(ev[:, 0].astype(np.int64))
    ef = mne.filter.filter_data(win[None, :], fs, 5.0, 35.0, verbose='ERROR')[0]
    refr = int(round(0.25 * fs))
    kept = []
    i = 0
    while i < len(ds):
        j = i + 1
        while j < len(ds) and ds[j] - ds[j - 1] < refr:
            j += 1
        cl = ds[i:j]
        kept.append(int(cl[np.argmax(np.abs(ef[cl]))] if len(cl) > 1 else cl[0]))
        i = j
    kept = np.asarray(kept, dtype=np.int64)
    q = kept.astype(np.float64) / fs
    rr = np.diff(q) if len(q) > 1 else np.array([])
    return q, {
        'n_detected': int(len(ds)), 'n_retained': int(len(kept)),
        'n_dropped_refractory': int(len(ds) - len(kept)),
        'average_pulse_bpm': float(60.0 / np.median(rr)) if len(rr) else None,
        'min_rr_s': float(rr.min()) if len(rr) else None,
        'winsor_median_uv': med, 'winsor_mad_uv': mad, 'winsor_limit_uv': lim,
    }

def filter_uv(x: np.ndarray, fs: float, lo: float, hi: float):
    return mne.filter.filter_data(np.asarray(x, dtype=np.float64), float(fs), float(lo), float(hi), verbose='ERROR')

def analyze_alias(alias: str, info: dict):
    t0 = time.time()
    pdir = info['payload']
    edfp = next(pdir.rglob('*_task-classicalMusic_eeg.edf'))
    eventsp = next(pdir.rglob('*_task-classicalMusic_events.tsv'))
    stored = json.loads(info['stored'].read_text())
    raw = mne.io.read_raw_edf(str(edfp), preload=True, verbose='ERROR')
    fs = float(raw.info['sfreq'])
    data_uv = raw.get_data() * 1e6
    if data_uv.shape[0] != 47 or abs(fs - 1000.0) > 1e-9:
        raise RuntimeError(f'unexpected EDF dimensions {data_uv.shape} fs={fs}')
    ttl_t, ttl_s = parse_ttl(eventsp, fs)
    raw_std19 = data_uv[STD_IDX, :].astype(np.float64)
    raw_ecg = data_uv[31, :].astype(np.float64)
    # ---------------- independent raw-native diagnostics ----------------
    raw_q, raw_qrs_meta = detect_qrs_raw(raw_ecg, fs)
    raw15 = filter_uv(raw_std19, fs, 1.0, 15.0)
    raw35 = filter_uv(raw_std19, fs, 1.0, 35.0)
    raw_grad_unf = r11b.frac_template_ratio(raw_std19, ttl_t, 0.0, 2.0, fs)
    raw_grad15 = r11b.frac_template_ratio(raw15, ttl_t, 0.0, 2.0, fs)
    raw_bcg = r11b.frac_template_ratio(raw35, raw_q, 0.2, 0.4, fs)
    raw_bcg_fraction = float(raw_bcg['template_rms'] / max(1e-12, raw_bcg['signal_rms'])) if raw_bcg['template_rms'] is not None else None
    # ---------------- exact historical R11B/C replay ----------------
    names46 = list(raw.ch_names[:46])
    types46 = ['eeg'] * 31 + ['ecg'] + ['misc'] * 14
    out46, trig200, trig_rel_s, aas_meta = r11b.aas_crop_resample(
        data_uv[:46, :], fs, ttl_s, R11B_CFG, ch_names=names46, ch_types=types46)
    names32 = names46[:32]; types32 = ['eeg'] * 31 + ['ecg']
    bcg_out, qrs_meta = r11b.qrs_detect_bcg_correct(out46[:32], 200.0, R11B_CFG, ch_names=names32, ch_types=types32, ecg_name='ECG')
    if bcg_out is None:
        raise RuntimeError(f'historical replay QRS/BCG failed: {qrs_meta}')
    clean200 = bcg_out['corrected_eeg_uv'][STD_IDX, :].astype(np.float64)
    raw19_aas = bcg_out['raw_eeg_uv'][STD_IDX, :].astype(np.float64)
    qc_replay = r11b.channel_qc(clean200, 200.0, R11B_CFG)
    eeg15_replay = qc_replay.pop('eeg15_uv')
    grad_clean = r11b.frac_template_ratio(eeg15_replay, trig200 / 200.0, 0.0, 2.0, 200.0)
    bcg_replay = r11b.bcg_metrics(raw19_aas, clean200, qrs_meta['qrs_times_s'], 200.0, R11B_CFG)
    # replay comparison against stored R11B/R11C private metrics
    sg = stored.get('gradient', {})
    sb = stored.get('bcg', {})
    sg_clean = sg.get('cleaned_1_15_template', {}).get('ratio')
    sb_ratio = sb.get('matched_domain_template_residual_ratio')
    sb_inps = sb.get('inps_harmonic_power_ratio')
    sb_pre = sb.get('pre_template', {}).get('template_rms')
    sb_post = sb.get('post_template', {}).get('template_rms')
    cmp = {
        'gradient_clean_ratio': {'stored': sg_clean, 'replay': grad_clean.get('ratio')},
        'bcg_ratio': {'stored': sb_ratio, 'replay': bcg_replay.get('matched_domain_template_residual_ratio')},
        'bcg_inps': {'stored': sb_inps, 'replay': bcg_replay.get('inps_harmonic_power_ratio')},
        'bcg_pre_template_rms': {'stored': sb_pre, 'replay': bcg_replay.get('pre_template', {}).get('template_rms')},
        'bcg_post_template_rms': {'stored': sb_post, 'replay': bcg_replay.get('post_template', {}).get('template_rms')},
    }
    max_diff = 0.0
    for k, v in cmp.items():
        a, b = v['stored'], v['replay']
        if a is None or b is None:
            continue
        v['abs_diff'] = abs(float(a) - float(b))
        v['rel_diff'] = abs(float(a) - float(b)) / max(1e-30, abs(float(a)))
        max_diff = max(max_diff, v['rel_diff'])
    replay_qrs_match = (
        stored.get('qrs', {}).get('n_detected') == qrs_meta.get('n_detected') and
        stored.get('qrs', {}).get('n_retained') == qrs_meta.get('n_retained') and
        stored.get('qrs', {}).get('projector_count') == qrs_meta.get('projector_count')
    )
    replay_qc_match = (
        stored.get('channel_qc', {}).get('n_bad_channels') == qc_replay.get('n_bad_channels') and
        stored.get('channel_qc', {}).get('required19_good') == qc_replay.get('required19_good')
    )
    replay_ok = bool(max_diff <= 1e-6 and replay_qrs_match and replay_qc_match)
    # ---------------- AAS-only diagnostics ----------------
    aas15 = filter_uv(raw19_aas, 200.0, 1.0, 15.0)
    aas35 = filter_uv(raw19_aas, 200.0, 1.0, 35.0)
    aas_grad = r11b.frac_template_ratio(aas15, trig200 / 200.0, 0.0, 2.0, 200.0)
    aas_bcg = r11b.frac_template_ratio(aas35, qrs_meta['qrs_times_s'], 0.2, 0.4, 200.0)
    aas_bcg_fraction = float(aas_bcg['template_rms'] / max(1e-12, aas_bcg['signal_rms'])) if aas_bcg['template_rms'] is not None else None
    # ---------------- harmonize-only NeuroSync-style approximation ----------------
    names20 = list(STD19) + ['ECG']; types20 = ['eeg'] * 19 + ['ecg']
    h_raw = mne.io.RawArray(data_uv[list(STD_IDX) + [31], :] * 1e-6, mne.create_info(names20, fs, types20, verbose='ERROR'), verbose='ERROR')
    h_rr = h_raw.resample(200.0, npad='auto', window='auto', pad='auto', method='fft', n_jobs=1, verbose='ERROR')
    if isinstance(h_rr, tuple): h_rr = h_rr[0]
    h_out = (h_rr.get_data() * 1e6).astype(np.float64)
    h_std19 = h_out[:19, :] - h_out[:19, :].mean(axis=0, keepdims=True)
    h_clean = bandpass_sos(h_std19, 0.5, 45.0, 200.0, 4)
    h_trig = np.rint(ttl_s.astype(np.float64) * 200.0 / fs).astype(np.int64)
    h15 = filter_uv(h_clean, 200.0, 1.0, 15.0)
    h35 = filter_uv(h_clean, 200.0, 1.0, 35.0)
    h_grad = r11b.frac_template_ratio(h15, h_trig / 200.0, 0.0, 2.0, 200.0)
    h_bcg = r11b.frac_template_ratio(h35, raw_q, 0.2, 0.4, 200.0)
    h_bcg_fraction = float(h_bcg['template_rms'] / max(1e-12, h_bcg['signal_rms'])) if h_bcg['template_rms'] is not None else None
    h_qc = r11b.channel_qc(h_clean, 200.0, R11B_CFG)
    h_qc.pop('eeg15_uv', None)
    # ---------------- frozen provenance classification ----------------
    raw_grad_artifact = bool(raw_grad15.get('ratio') is not None and raw_grad15['ratio'] > 0.10)
    raw_bcg_artifact = bool(raw_bcg_fraction is not None and raw_bcg_fraction > 0.05)
    if raw_grad_artifact and raw_bcg_artifact:
        classification = 'double_correction_not_supported_both_artifacts_present_in_raw_edf'
    elif raw_grad_artifact or raw_bcg_artifact:
        classification = 'mixed_or_ambiguous_single_artifact_present'
    else:
        classification = 'double_correction_supported_raw_appears_already_cleaned'
    out = {
        'alias': alias,
        'role': info['role'],
        'edf': {'n_channels': int(data_uv.shape[0]), 'sfreq_hz': fs, 'n_times': int(raw.n_times),
                'n_ttl_code10': int(len(ttl_t)), 'ttl_spacing_s_unique': sorted(set(np.round(np.diff(ttl_t), 6).tolist()))[:10],
                'std19_labels_and_indices_exact': bool([raw.ch_names.index(x) for x in STD19] == STD_IDX),
                'finite': bool(np.isfinite(data_uv).all())},
        'raw_native_1000hz': {
            'gradient_unfiltered_template': raw_grad_unf,
            'gradient_1_15hz_template': raw_grad15,
            'bcg_1_35hz_template': raw_bcg,
            'bcg_template_over_signal_fraction': raw_bcg_fraction,
            'qrs': raw_qrs_meta,
        },
        'aas_only_200hz': {
            'gradient_1_15hz_template': aas_grad,
            'bcg_1_35hz_template': aas_bcg,
            'bcg_template_over_signal_fraction': aas_bcg_fraction,
            'aas': aas_meta,
        },
        'aas_plus_ssp2_replay': {
            'gradient_1_15hz_template': grad_clean,
            'bcg': bcg_replay,
            'qrs': {k: v for k, v in qrs_meta.items() if k != 'qrs_times_s'},
            'channel_qc': qc_replay,
            'replay_comparison': cmp,
            'replay_max_rel_diff': max_diff,
            'replay_qrs_match': bool(replay_qrs_match),
            'replay_qc_match': bool(replay_qc_match),
            'replay_ok': replay_ok,
        },
        'harmonize_only_200hz': {
            'gradient_1_15hz_template': h_grad,
            'bcg_1_35hz_template': h_bcg,
            'bcg_template_over_signal_fraction': h_bcg_fraction,
            'channel_qc': h_qc,
            'trigger_mapping_spacing_jitter_samples': int(np.max(np.abs(np.diff(h_trig) - 400))) if len(h_trig) > 1 else None,
            'artifact_proxy_pass': bool(h_grad.get('ratio') is not None and h_grad['ratio'] <= 0.10 and h_bcg_fraction is not None and h_bcg_fraction <= 0.05),
        },
        'frozen_classification': {
            'raw_gradient_artifact_present_gt_0.10': raw_grad_artifact,
            'raw_bcg_artifact_present_gt_0.05': raw_bcg_artifact,
            'classification': classification,
            'double_correction_supported': bool(classification.startswith('double_correction_supported')),
        },
        'wall_seconds': round(time.time() - t0, 1),
    }
    return out

def main():
    out = {}
    for alias, info in ALIASES.items():
        print('RUN', alias, flush=True)
        out[alias] = analyze_alias(alias, info)
        r = out[alias]
        print(alias, r['frozen_classification']['classification'],
              'rawgrad', r['raw_native_1000hz']['gradient_1_15hz_template'].get('ratio'),
              'rawbcgfraction', r['raw_native_1000hz']['bcg_template_over_signal_fraction'],
              'replay_ok', r['aas_plus_ssp2_replay']['replay_ok'],
              'wall', r['wall_seconds'], flush=True)
    priv = {
        'schema': 'icme-r11e-ds002725-provenance-audit-private-v1', 'created_utc': utc(),
        'config_sha256': sha(CFG4P), 'results': out,
    }
    (PRIV / 'receipts/R11E_DS002725_PROVENANCE_AUDIT_PRIVATE.json').write_text(json.dumps(priv, indent=2, default=str) + '\n')
    all_raw_both = all(r['frozen_classification']['classification'] == 'double_correction_not_supported_both_artifacts_present_in_raw_edf' for r in out.values())
    all_replay = all(r['aas_plus_ssp2_replay']['replay_ok'] for r in out.values())
    all_supported_double = all(r['frozen_classification']['double_correction_supported'] for r in out.values())
    if all_raw_both and all_replay:
        dataset_status = 'SOURCE_SUPPORTED_SINGLE_CORRECTION_RAW_EDF_CONFIRMED_NO_DOUBLE_CORRECTION'
    elif all_supported_double:
        dataset_status = 'SOURCE_SUPPORTED_DOUBLE_CORRECTION_RISK_RAW_EDF_APPEARS_AUTHOR_CLEANED'
    else:
        dataset_status = 'MIXED_OR_UNRESOLVED_PROVENANCE'
    pub = {
        'schema': 'icme-r11e-ds002725-provenance-audit-v1',
        'stage': 'ICME-R11E Task4 ds002725 provenance / double-correction audit',
        'created_utc': utc(),
        'dataset': CFG4['dataset'],
        'evidence_scope': 'existing exposed R11B/C R11E-reused payloads only; no new participant signal acquisition; no outcome inspection',
        'source_audit_summary': {
            'paper_preprocessing_text': 'paper reports 5000 Hz recording without filtering, FCz reference, Vision Analyzer AAS for gradient and BCG, CAR, SOBI visual IC removal; Data Availability says available from corresponding author on reasonable request',
            'provider_documentation': 'OpenNeuro v1.0.0 README/CHANGES/dataset_description do not document EEG preprocessing; BIDS _eeg.json SoftwareFilters=n/a; EDF prefilter fields NaN; physical units uV; released code/load_EEG-fMRI.m loads local author cleaned .gdf but does not contain cleaning implementation; no cleaned EEG derivatives released',
            'software_availability': 'BrainVision Vision Analyzer / SOBI implementation not task-local; MNE 1.13.2 official GradientRemover/find_ecg_events/compute_proj_ecg used as project-compatible implementations for replay and independent raw diagnostics',
        },
        'frozen_config_sha256': sha(CFG4P),
        'results': out,
        'dataset_classification': dataset_status,
        'replay_all_ok': bool(all_replay),
        'further_participant_acquisition_authorized': False,
        'authorization_reason': 'Raw released EDF retains gradient and BCG artifacts (double-correction hypothesis unsupported) and R11C already confirmed a participant-level BCG-screen failure capping total eligible participants below cohort requirement; no source-supported provenance recovery is established. Task5 gates are not passed.',
    }
    (HERE / 'R11E_DS002725_PROVENANCE_AUDIT.json').write_text(json.dumps(pub, indent=2, default=str) + '\n')
    print('DATASET', dataset_status, 'replay_all_ok', all_replay, flush=True)

if __name__ == '__main__':
    main()
