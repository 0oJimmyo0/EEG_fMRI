#!/usr/bin/env python3
"""ICME-R11F ds003768 run-2 EEG primitives.

Frozen R11E source-derived OBS3+ICA primary arm and SSP2+ICA sensitivity arm
are implemented with official MNE 1.13.2 primitives. Target/cache/support
gates use the standard-19 contract; common-20 (standard19+Oz) is retained
internally for R11E source compatibility and explicit channel-integrity QC.
No scientific fitting/outcome processing.
"""
from __future__ import annotations
import json, os, pathlib, re
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k] = '1'
import numpy as np
import mne
from scipy import signal
from mne.preprocessing._fmri_gradient import GradientRemover
from mne.preprocessing import apply_pca_obs, find_ecg_events, compute_proj_ecg, ICA
from nilearn.glm.first_level import spm_hrf
from r11f_common import STD19, STD_IDX, COMMON, COMMON_IDX, RAW_LABELS
mne.set_log_level('ERROR')

def parse_vhdr(path):
    sec = None; out = {'channels': []}; info = {}
    for line in pathlib.Path(path).read_text(errors='ignore').splitlines():
        s = line.strip()
        if s.startswith('[') and s.endswith(']'):
            sec = s[1:-1]; continue
        if not s or s.startswith(';') or '=' not in line: continue
        k, v = line.split('=', 1)
        k = k.strip(); v = v.strip()
        if sec == 'Common Infos': info[k] = v
        elif sec == 'Binary Infos': info['Binary_' + k] = v
        elif sec == 'Channel Infos' and re.match(r'^Ch\d+$', k): out['channels'].append(v.split(',')[0].strip())
    return {'common': info, 'labels': out['channels']}

def parse_vmrk_r128(path):
    pos = []
    for line in pathlib.Path(path).read_text(errors='ignore').splitlines():
        if not line.startswith('Mk') or '=' not in line: continue
        parts = line.split('=', 1)[1].split(',')
        if len(parts) >= 3 and parts[0].strip() == 'Response' and parts[1].strip() == 'R128':
            pos.append(int(parts[2].strip()) - 1)  # 1-based VMRK -> zero-based sample
    return np.asarray(pos, dtype=np.int64)

def bandpass_sos(x, lo, hi, fs, order=4):
    x = np.asarray(x, dtype=np.float64)
    sos = signal.butter(order, [lo / (fs / 2.0), hi / (fs / 2.0)], btype='bandpass', output='sos')
    return signal.sosfiltfilt(sos, x, axis=-1)

def template_ratio(x, centers_s, pre_s, post_s, fs):
    segs = []; n = x.shape[1]
    for t in centers_s:
        c = int(round(float(t) * fs)); st = c - int(round(pre_s * fs)); en = c + int(round(post_s * fs))
        if st >= 0 and en <= n: segs.append(x[:, st:en])
    if not segs:
        return {'n_epochs': 0, 'template_rms': None, 'signal_rms': float(np.sqrt(np.mean(x ** 2))), 'ratio': None}
    tm = np.mean(np.stack(segs), axis=0); trms = float(np.sqrt(np.mean(tm ** 2)))
    srms = float(np.sqrt(np.mean(x ** 2)))
    return {'n_epochs': len(segs), 'template_rms': trms, 'signal_rms': srms, 'ratio': float(trms / max(1e-12, srms))}

def bcg_metrics(pre19, post19, qrs_times, fs, cfg):
    g = cfg['eeg']['gates']
    fpre = bandpass_sos(pre19, 1, 35, fs, 4); fpost = bandpass_sos(post19, 1, 35, fs, 4)
    pre_t = template_ratio(fpre, qrs_times, 0.2, 0.4, fs); post_t = template_ratio(fpost, qrs_times, 0.2, 0.4, fs)
    ratio = float(post_t['template_rms'] / pre_t['template_rms']) if pre_t['template_rms'] and post_t['template_rms'] is not None else None
    rr = np.diff(qrs_times); hr = float(1.0 / np.median(rr)) if len(rr) else None
    def harm(arr):
        if hr is None: return None
        f, P = signal.welch(arr, fs=fs, nperseg=min(1024, arr.shape[1]), axis=1); tot = 0.0
        for m in range(1, 6):
            fc = m * hr; mask = (f >= fc * 0.75) & (f <= fc * 1.25)
            if mask.any(): tot += float(np.sum(P[:, mask]))
        return tot
    hp_pre = harm(fpre); hp_post = harm(fpost)
    inps = float(hp_pre / max(1e-30, hp_post)) if (hp_pre is not None and hp_post is not None and hp_post > 0) else None
    def bp(arr, lo, hi):
        f, P = signal.welch(arr, fs=fs, nperseg=min(1024, arr.shape[1]), axis=1); m = (f >= lo) & (f < hi)
        return float(np.mean(np.sum(P[:, m], axis=1))) if m.any() else None
    ar = float(bp(fpost, 8, 12) / bp(fpre, 8, 12)) if bp(fpre, 8, 12) else None
    return {'pre_template': pre_t, 'post_template': post_t, 'matched_domain_template_residual_ratio': ratio,
            'inps_harmonic_power_ratio': inps, 'heart_rate_hz_estimate': hr,
            'alpha_power_ratio_post_over_pre_report_only': ar,
            'matched_domain_pass': bool(ratio is not None and ratio <= float(g['bcg_post_over_pre_ratio_max'])),
            'inps_pass': bool(inps is not None and inps >= float(g['bcg_inps_min'])),
            'overlap_alpha_adverse_report_only': bool(ar is not None and ar < 0.75)}

def qc_channels(x, fs, names):
    x = np.asarray(x, dtype=np.float64)
    x15 = bandpass_sos(x, 1, 15, fs, 4)
    std = np.std(x15, axis=1); rms = np.sqrt(np.mean(x15 ** 2, axis=1))
    med = float(np.median(rms)); iqr = float(np.percentile(rms, 75) - np.percentile(rms, 25)); thr = med + 6.0 * iqr
    bad = (std <= 1e-9) | (rms > thr) | (~np.isfinite(x15).all(axis=1))
    def bp(lo, hi):
        f, P = signal.welch(x, fs=fs, nperseg=400, axis=1); m = (f >= lo) & (f < hi)
        return float(np.mean(np.sum(P[:, m], axis=1))) if m.any() else None
    bands = {k: bp(lo, hi) for k, (lo, hi) in {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 12), 'beta': (12, 30), 'gamma': (30, 45)}.items()}
    med_std = float(np.median(np.std(x, axis=1)))
    bands_ok = bool(all(v is not None and np.isfinite(v) and v > 0 for v in bands.values()))
    neural_ok = bool(bands_ok and 1.0 <= med_std <= 500.0)
    return {'required_good': bool((not bad.any()) and np.isfinite(x15).all()),
            'bad_channels': [names[i] for i in np.where(bad)[0]], 'n_bad_channels': int(bad.sum()),
            'channel_std_min_median_max': [float(std.min()), float(np.median(std)), float(std.max())],
            'channel_rms_min_median_max': [float(rms.min()), med, float(rms.max())],
            'rms_threshold': thr, 'bands_1_45': bands, 'bands_ok': bands_ok,
            'median_unfiltered_std_uv': med_std, 'neural_gate_pass': neural_ok,
            'eeg15_uv': x15}

def lowpass_ratio(x, fs=200.0):
    f, P = signal.welch(x, fs=fs, nperseg=min(1024, x.shape[1]), axis=1)
    sig = (f >= 1.0) & (f <= 45.0); stop = (f >= 55.0) & (f <= 95.0)
    if not sig.any() or not stop.any(): return {'ratio': None, 'gate_pass': False}
    ratio = float(np.sum(P[:, stop]) / max(1e-30, np.sum(P[:, sig])))
    return {'ratio': ratio, 'gate_pass': bool(ratio <= 0.01)}

def support_qc(eeg15, starts, tr, fs=200.0):
    fl = int(round(tr * fs)); hist = int(round(16.0 * fs)); nf = len(starts)
    srms = np.sqrt(np.mean(eeg15 ** 2, axis=0)); amps = np.full(nf, np.nan); defined = np.zeros(nf, dtype=bool)
    for j, st in enumerate(starts):
        st = int(st); en = st + fl
        if st >= 0 and en <= srms.shape[0]:
            amps[j] = float(np.mean(srms[st:en])); defined[j] = True
    vals = amps[defined]
    thr = float(np.median(vals) + 6.0 * (np.percentile(vals, 75) - np.percentile(vals, 25))) if len(vals) else None
    direct = np.zeros(nf, dtype=bool)
    if thr is not None: direct[defined] = vals > thr
    h = np.asarray(spm_hrf(t_r=tr, oversampling=50, time_length=32.0, onset=0.0), dtype=np.float64)
    nb = len(h) // 50; hk = h[:nb * 50].reshape(nb, 50).sum(axis=1); hk /= max(1e-12, hk.sum())
    conv = np.convolve(direct.astype(float), hk)[:nf]; cont = direct | (conv > 0)
    contam_intervals = []
    for j in np.where(cont)[0]:
        st = int(starts[j]); en = st + fl
        if st >= 0 and en <= eeg15.shape[1]: contam_intervals.append((st, en))
    valid = np.zeros(nf, dtype=bool); reasons = [dict() for _ in range(nf)]
    for j, st0 in enumerate(starts):
        st = int(st0); en = st + fl; hs = st - hist; ok = True
        if hs < 0 or en > eeg15.shape[1]:
            ok = False; reasons[j]['outside_run_or_insufficient_16s_history'] = True
        if cont[j]:
            ok = False; reasons[j]['target_frame_contaminated'] = True
        for a, b in contam_intervals:
            if not (en <= a or hs >= b):
                ok = False; reasons[j]['contaminated_history_overlap'] = True
            if not (en <= a or st >= b):
                ok = False; reasons[j]['contaminated_target_overlap'] = True
        valid[j] = bool(ok)
    best = 0; cur = 0; span = None; start = None
    for j, v in enumerate(valid):
        if v:
            cur += 1
            if cur == 1: start = j
            if cur > best: best = cur; span = [int(start), int(j)]
        else: cur = 0
    reasons_summary = {}
    for r in reasons:
        for k in r: reasons_summary[k] = reasons_summary.get(k, 0) + 1
    return {'n_frames_total': int(nf), 'valid_frames_total': int(valid.sum()),
            'longest_contiguous_valid_frames': int(best), 'longest_seconds': float(best * tr),
            'longest_contiguous_valid_span_inclusive': span,
            'direct_outlier_frames_count': int(direct.sum()),
            'contaminated_frames_count': int(cont.sum()),
            'invalid_frames_by_reason': reasons_summary,
            'frame_rms_threshold_uv': thr,
            'frame_rms_min_median_max_uv': [float(np.min(vals)), float(np.median(vals)), float(np.max(vals))] if len(vals) else None,
            'B360': {'N3_120': bool(best >= 120), 'N6_60': bool(best >= 60), 'N9_40': bool(best >= 40)},
            'B720': {'N3_240': bool(best >= 240), 'N6_120': bool(best >= 120), 'N9_80': bool(best >= 80)},
            'B1440': {'N3_480': bool(best >= 480), 'N6_240': bool(best >= 240), 'N9_160': bool(best >= 160)},
            'primary_B360_N3_gate_pass': bool(best >= 120),
            'valid_mask': valid, 'direct_mask': direct, 'contaminated_mask': cont,
            'frame_amplitudes': amps}

def process_run(raw_eeg, vhdr, vmrk, bold_nvol, arm, cfg):
    """Process one run/arm. Returns metrics dict and private arrays."""
    vh = parse_vhdr(vhdr); labels = vh['labels']; common = vh['common']
    checks = {
        'vhdr_32_channels': len(labels) == 32,
        'vhdr_labels_exact': labels == RAW_LABELS,
        'vhdr_sampling_interval_200us': str(common.get('SamplingInterval', '')).strip() == '200',
        'vhdr_dataformat_BINARY': str(common.get('DataFormat', '')).strip().upper() == 'BINARY',
        'vhdr_dataorientation_MULTIPLEXED': str(common.get('DataOrientation', '')).strip().upper() == 'MULTIPLEXED',
        'vhdr_binaryformat_INT16': str(vh.get('Binary_INT_16', vh.get('Binary_BinaryFormat', ''))).strip().upper() == 'INT_16' or str(common.get('BinaryFormat', '')).strip().upper() == 'INT_16',
    }
    # parse binary format robustly from raw section
    for line in pathlib.Path(vhdr).read_text(errors='ignore').splitlines():
        if line.strip().lower().startswith('binaryformat='):
            checks['vhdr_binaryformat_INT16'] = line.split('=', 1)[1].strip().upper() == 'INT_16'
    trig = parse_vmrk_r128(vmrk)
    if pathlib.Path(raw_eeg).stat().st_size % (32 * 2) != 0:
        raise RuntimeError('raw file size not divisible by 32 INT16')
    ns = pathlib.Path(raw_eeg).stat().st_size // (32 * 2)
    spacing = np.diff(trig) if len(trig) > 1 else np.array([], dtype=np.int64)
    raw_spacing_jit = int(np.max(np.abs(spacing - 10500))) if len(spacing) else None
    sync = {
        'r128_count': int(len(trig)), 'bold_nvol': int(bold_nvol),
        'count_matches_bold_nvol': bool(len(trig) == int(bold_nvol)),
        'strictly_increasing': bool(len(spacing) > 0 and np.all(spacing > 0)),
        'raw_spacing_max_jitter_samples_from_10500': raw_spacing_jit,
        'raw_spacing_jitter_le_1_sample': bool(raw_spacing_jit is not None and raw_spacing_jit <= 1),
        'all_markers_within_recording': bool(len(trig) > 0 and trig[0] >= 0 and trig[-1] < ns),
        'complete_final_tr_interval': bool(len(trig) > 0 and trig[-1] + 10500 <= ns),
        'tr_s': 2.1, 'n_raw_samples': int(ns),
    }
    sync['ok'] = bool(checks['vhdr_32_channels'] and checks['vhdr_labels_exact'] and checks['vhdr_sampling_interval_200us'] and
                      checks['vhdr_dataformat_BINARY'] and checks['vhdr_dataorientation_MULTIPLEXED'] and checks['vhdr_binaryformat_INT16'] and
                      sync['count_matches_bold_nvol'] and sync['strictly_increasing'] and sync['raw_spacing_jitter_le_1_sample'] and
                      sync['all_markers_within_recording'] and sync['complete_final_tr_interval'])
    sel_orig = COMMON_IDX + [30, 31]; sel_names = [labels[i] for i in sel_orig]
    if sel_names != COMMON + ['EOG', 'ECG']:
        raise RuntimeError(f'channel label/index mapping mismatch {sel_names}')
    mm = np.memmap(raw_eeg, dtype='<i2', mode='r', shape=(ns, 32))
    data = np.asarray(mm[:, sel_orig].T, dtype=np.float64) * 0.5
    raw_finite = bool(np.isfinite(data).all())
    raw_std = np.std(data[:20], axis=1)
    flat20 = [COMMON[i] for i in range(20) if raw_std[i] <= 1e-9]
    flat19 = [STD19[i] for i in range(19) if raw_std[i] <= 1e-9]
    raw_integrity = {'finite': raw_finite, 'common20_flat_channels': flat20, 'standard19_flat_channels': flat19,
                     'min_std_common20_uv': float(raw_std.min()), 'min_std_standard19_uv': float(raw_std[:19].min()),
                     'common20_finite_nonflat': bool(raw_finite and not flat20),
                     'standard19_finite_nonflat': bool(raw_finite and not flat19),
                     'pass': bool(raw_finite and not flat20)}
    if not (sync['count_matches_bold_nvol'] and len(trig) > 22):
        return {'checks': checks, 'sync': sync, 'raw_integrity': raw_integrity, 'gates': {'sync': sync['ok'] if 'ok' in sync else False}, 'all_eeg_pass': False, 'failure_stage': 'sync_or_triggers'}
    Kb, Ka = [int(x) for x in cfg['eeg']['gradient_aas']['window']]; tr_tol = int(cfg['eeg']['gradient_aas']['tr_tol_samples_raw'])
    gr = GradientRemover(data, trig, window=(Kb, Ka), tr_tol=tr_tol); corrected = gr.corrected
    start = int(trig[Kb]); end = int(trig[len(trig) - Ka]); crop = np.ascontiguousarray(corrected[:, start:end]); del corrected, data
    trig_rel = trig[Kb:len(trig) - Ka] - start
    names = COMMON + ['EOG', 'ECG']; types = ['eeg'] * 20 + ['eog', 'ecg']; fs = 5000.0
    info = mne.create_info(names, fs, types, verbose='ERROR')
    raw = mne.io.RawArray(crop * 1e-6, info, verbose='ERROR')
    rr = raw.resample(500.0, npad='auto', window='auto', pad='auto', method='fft', n_jobs=1, verbose='ERROR')
    rr2 = rr.resample(200.0, npad='auto', window='auto', pad='auto', method='fft', n_jobs=1, verbose='ERROR')
    out = (rr2.get_data() * 1e6).astype(np.float64); fs2 = 200.0
    ideal = trig_rel.astype(float) * fs2 / fs; t200 = np.rint(ideal).astype(np.int64); sp = np.diff(t200)
    map_res = float(np.max(np.abs(t200.astype(float) - ideal)) / fs2 * 1000.0)
    timing = {'n_interior_frames': int(len(t200)), 'mapping_max_residual_ms': map_res,
              'spacing_unique_samples': sorted(set(int(x) for x in sp))[:20],
              'spacing_max_jitter_samples': int(np.max(np.abs(sp - 420))) if len(sp) else None,
              'ok': bool(map_res <= 2.5 and len(sp) > 0 and np.max(np.abs(sp - 420)) <= 1)}
    aas = {'window': [Kb, Ka], 'tr_tol_samples_raw': tr_tol, 'n_raw_triggers': int(len(trig)),
           'n_kept_triggers': int(len(trig_rel)), 'crop_start_raw': start, 'crop_end_raw_exclusive': end,
           'n_times_200': int(out.shape[1]), 'crop_duration_s': float((end - start) / fs),
           'trigger_mapping_max_residual_ms': map_res}
    # QRS
    ecg_i = 21; ecg = out[ecg_i].copy(); med = float(np.median(ecg)); mad = float(np.median(np.abs(ecg - med)))
    lim = 8.0 * 1.4826 * max(mad, 1e-12); win = np.clip(ecg, med - lim, med + lim)
    rawq = rr2.copy(); rawq._data[ecg_i] = (win * 1e-6).astype(float)
    ev, _, _ = find_ecg_events(rawq, event_id=999, ch_name='ECG', tstart=0.0, l_freq=5.0, h_freq=35.0,
                               qrs_threshold='auto', filter_length='10s', reject_by_annotation=False, verbose='ERROR')
    ds = np.sort(ev[:, 0].astype(np.int64)); ef = bandpass_sos(win[None, :], 5, 35, fs2, 3)[0]
    refr = int(round(cfg['eeg']['ecg_qrs']['refractory_s'] * fs2)); kept = []; i = 0
    while i < len(ds):
        j = i + 1
        while j < len(ds) and ds[j] - ds[j - 1] < refr: j += 1
        cl = ds[i:j]; kept.append(int(cl[np.argmax(np.abs(ef[cl]))] if len(cl) > 1 else cl[0])); i = j
    keep = np.asarray(kept, dtype=np.int64); q = keep / fs2; rri = np.diff(q)
    qrs = {'n_detected': int(len(ds)), 'n_retained': int(len(keep)), 'n_dropped_refractory': int(len(ds) - len(keep)),
           'average_pulse_bpm': float(60.0 / np.median(rri)) if len(rri) else None,
           'min_rr_s': float(rri.min()) if len(rri) else None,
           'qrs_gate_pass': bool(len(keep) >= 2 and len(rri) > 0 and 40.0 <= 60.0 / np.median(rri) <= 160.0 and rri.min() >= float(cfg['eeg']['ecg_qrs']['min_rr_s']))}
    pre19 = out[:19].copy()
    if arm == 'ssp2':
        p = cfg['eeg']['ssp2_params']
        po = compute_proj_ecg(rawq.copy(), ch_name='ECG', n_eeg=int(p['n_eeg']), tmin=float(p['tmin']), tmax=float(p['tmax']),
                              l_freq=float(p['l_freq']), h_freq=float(p['h_freq']), ecg_l_freq=float(p['ecg_l_freq']),
                              ecg_h_freq=float(p['ecg_h_freq']), average=bool(p['average']), avg_ref=bool(p['avg_ref']),
                              no_proj=bool(p['no_proj']), reject=None, filter_length=p['filter_length'], n_jobs=1, copy=True, verbose='ERROR')
        projs = list(po[0]) if isinstance(po, tuple) else list(po); ra = rawq.copy(); ra.add_proj(projs); ra.apply_proj()
        post20 = (ra.get_data() * 1e6).astype(np.float64)[:20]; arm_meta = {'n_projectors': int(len(projs))}
    elif arm == 'obs3':
        raw20 = mne.io.RawArray(out * 1e-6, mne.create_info(names, fs2, types, verbose='ERROR'), verbose='ERROR')
        obs = apply_pca_obs(raw20, picks=COMMON, qrs_times=q, n_components=int(cfg['eeg']['obs3_params']['n_components']),
                            n_jobs=1, copy=True, verbose='ERROR')
        post20 = (obs.get_data() * 1e6).astype(np.float64)[:20]; arm_meta = {'n_components': int(cfg['eeg']['obs3_params']['n_components'])}
    else:
        raise RuntimeError(f'unknown arm {arm}')
    post_ref = post20 - post20.mean(axis=0, keepdims=True)
    postf20 = bandpass_sos(post_ref, 0.5, 45.0, fs2, 4)
    eogf = bandpass_sos(out[20:21], 0.5, 45.0, fs2, 4)[0]
    ecgf = bandpass_sos(out[21:22], 0.5, 45.0, fs2, 4)[0]
    raw20 = mne.io.RawArray(postf20 * 1e-6, mne.create_info(COMMON, fs2, 'eeg', verbose='ERROR'), verbose='ERROR')
    ica = ICA(n_components=0.99, method='fastica', random_state=20261223, max_iter='auto', verbose='ERROR'); ica.fit(raw20)
    src = ica.get_sources(raw20).get_data()
    def corr_vec(s, r):
        r = np.asarray(r, float); r = r - r.mean()
        den = np.sqrt(np.sum((s - s.mean(axis=1, keepdims=True)) ** 2, axis=1) * np.sum(r ** 2))
        return (s - s.mean(axis=1, keepdims=True)) @ r / np.maximum(den, 1e-30)
    c1 = corr_vec(src, ecgf); c2 = corr_vec(src, eogf); excl = []; det = {}
    if len(c1) and np.max(np.abs(c1)) >= 0.80:
        ii = int(np.argmax(np.abs(c1))); excl.append(ii); det['cardiac'] = [ii, float(abs(c1[ii]))]
    if len(c2):
        c2n = c2.copy()
        for ii in excl: c2n[ii] = 0
        if np.max(np.abs(c2n)) >= 0.85:
            ii = int(np.argmax(np.abs(c2n))); excl.append(ii); det['ocular'] = [ii, float(abs(c2n[ii]))]
    ica.exclude = excl; clean20 = (ica.apply(raw20).get_data() * 1e6).astype(np.float64); clean19 = clean20[:19].copy()
    ica_meta = {'n_components': int(src.shape[0]), 'removed_indices': excl, 'detail': det,
                'max_abs_ecg_corr': float(np.max(np.abs(c1))) if len(c1) else None,
                'max_abs_ocular_corr': float(np.max(np.abs(c2))) if len(c2) else None}
    qc19 = qc_channels(clean19, fs2, STD19); e15_19 = qc19.pop('eeg15_uv')
    qc20 = qc_channels(clean20, fs2, COMMON); qc20.pop('eeg15_uv', None)
    grad = template_ratio(e15_19, t200 / fs2, 0.0, 2.1, fs2)
    grad['gate_pass'] = bool(grad['ratio'] is not None and grad['ratio'] <= float(cfg['eeg']['gates']['gradient_template_ratio_max']))
    bcg = bcg_metrics(pre19, clean19, q, fs2, cfg)
    lp = lowpass_ratio(clean19, fs2)
    sup = support_qc(e15_19, t200, 2.1, fs2)
    valid_mask = sup.pop('valid_mask'); sup.pop('direct_mask', None); sup.pop('contaminated_mask', None); sup.pop('frame_amplitudes', None)
    channel_gate = bool(raw_integrity['pass'] and qc19['required_good'] and qc19['bands_ok'] and qc19['neural_gate_pass'] and
                        qc20['required_good'] and qc20['bands_ok'] and qc20['neural_gate_pass'] and raw_integrity['standard19_finite_nonflat'])
    gates = {'sync': bool(sync['ok']), 'timing_resample': bool(timing['ok']), 'qrs': bool(qrs['qrs_gate_pass']),
             'gradient': bool(grad['gate_pass']), 'bcg': bool(bcg['matched_domain_pass'] and bcg['inps_pass']),
             'channel_neural': channel_gate, 'lowpass': bool(lp['gate_pass']),
             'support_B360_N3': bool(sup['primary_B360_N3_gate_pass'])}
    metrics = {'schema': 'icme-r11f-eeg-stage-private-v1', 'arm': arm, 'vhdr_checks': checks, 'sync': sync,
               'raw_integrity': raw_integrity, 'aas': aas, 'timing': timing, 'qrs': qrs, 'gradient': grad, 'bcg': bcg,
               'arm_meta': arm_meta, 'ica': ica_meta, 'lowpass': lp,
               'channel_qc_standard19': {k: v for k, v in qc19.items()},
               'channel_qc_common20': {k: v for k, v in qc20.items()},
               'support': sup, 'gates': gates, 'all_eeg_pass': bool(all(gates.values()))}
    arrays = {'clean19_200_uv': clean19.astype(np.float32), 'eeg15_19_uv': e15_19.astype(np.float32),
              'valid_mask': valid_mask.astype(bool), 'triggers200': t200.astype(np.int64),
              'n_frames': np.array([len(t200)], dtype=np.int64)}
    return {'metrics': metrics, 'arrays': arrays}
