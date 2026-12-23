#!/usr/bin/env python3
"""ICME-R11F pre-payload synthetic qualification for both frozen EEG arms.

Uses deterministic synthetic BrainVision 32-channel fixtures with known neural
broadband+alpha truth, gradient, BCG, ECG and noise; evaluates both OBS3+ICA
and SSP2+ICA arms. No participant data enter this fixture.
"""
from __future__ import annotations
import json, os, pathlib, sys, time
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[k] = '1'
import numpy as np, mne
from scipy import signal
from r11f_common import PRIV, HERE, utc, check_freeze, STD19, STD_IDX, COMMON, RAW_LABELS
from r11f_eeg_lib import process_run, bandpass_sos
mne.set_log_level('ERROR')

def make_fixture(seed, cfg):
    rng = np.random.default_rng(seed); fs = 5000.0; TR = 2.1; tr_samp = 10500; n_tr = 170; pre = 6400; tail = 20000
    total = pre + n_tr * tr_samp + tail
    trig = pre + np.arange(n_tr) * tr_samp
    V = np.linalg.qr(rng.normal(size=(19, 3)))[0]
    def neural_pair():
        white = rng.normal(size=(19, total)); freqs = np.fft.rfftfreq(total, d=1.0 / fs)
        shape = np.zeros_like(freqs); mask = (freqs >= 1.0) & (freqs <= 45.0); shape[mask] = 1.0 / np.sqrt(np.maximum(freqs[mask], 1.0))
        bb = np.fft.irfft(np.fft.rfft(white, axis=1) * shape[None, :], n=total, axis=1)
        bb = bb / np.std(bb, axis=1, keepdims=True) * 2.2
        t = np.arange(total) / fs
        alpha = np.sin(2 * np.pi * 10.37 * t + rng.uniform(0, 2 * np.pi, size=(19, 1))) * 2.2
        n = bb + alpha; n = n - V @ (V.T @ n)
        return n
    neural = neural_pair(); neural_oz = neural_pair()[0]
    g = np.zeros(tr_samp)
    for sl in range(16):
        idx = int(round(sl * tr_samp / 16.0)); g[idx:idx + 45] += rng.normal(size=45) * 650.0
    gw = rng.uniform(0.8, 1.2, size=20); grad = np.zeros((20, total))
    for k in range(-1, n_tr + 1):
        st = pre + k * tr_samp
        if st >= 0 and st + tr_samp <= total: grad[:, st:st + tr_samp] = gw[:, None] * g[None, :]
    ecg = np.zeros(total); qrs = []; tq = 0.8 + rng.uniform(0, 0.2)
    while tq < (total - 1000) / fs:
        qrs.append(tq); qs = int(round(tq * fs)); tt = np.arange(-300, 600)
        wave = (0.25 * np.exp(-((tt + 140) / 50.0) ** 2) - np.exp(-(tt / 16.0) ** 2) +
                0.35 * np.exp(-((tt - 60) / 24.0) ** 2) + 0.25 * np.exp(-((tt - 360) / 90.0) ** 2))
        st = qs - 300; en = qs + 600
        if st >= 0 and en <= total: ecg[st:en] += wave * 1200.0
        tq += rng.uniform(0.72, 0.98)
    ecg += rng.normal(scale=5.0, size=total); qrs = np.asarray(qrs)
    bcg = np.zeros((19, total))
    for qi, tq in enumerate(qrs):
        lat = int(round(rng.normal(0, 0.006) * fs)); st = int(round(tq * fs)) - 1000 + lat; en = st + 3000
        if st < 0 or en > total: continue
        tt = np.arange(-1000, 2000) / fs; amp = 1.0 + 0.15 * np.sin(2 * np.pi * qi / 17.0)
        w1 = (0.9 * np.exp(-np.maximum(tt, 0) / 0.45) * np.sin(2 * np.pi * 2.1 * tt) * (tt >= 0) + 0.45 * np.exp(-((tt + 0.04) / 0.12) ** 2)) * 90.0
        w2 = (0.6 * np.exp(-np.maximum(tt, 0) / 0.35) * np.sin(2 * np.pi * 3.0 * tt + 0.5) * (tt >= 0) + 0.25 * np.exp(-((tt - 0.15) / 0.16) ** 2)) * 90.0
        bcg[:, st:en] += V[:, 0:1] * (amp * 0.7 * w1[None, :]) + V[:, 1:2] * (amp * 0.45 * w2[None, :])
    noise = rng.normal(scale=0.6, size=(19, total)); eeg19 = neural + grad[:19] + bcg + noise
    eeg_oz = neural_oz + grad[19] + rng.normal(scale=0.6, size=total)
    datdir = PRIV / 'attempts' / f'synth_r11f_{seed}'; datdir.mkdir(parents=True, exist_ok=True)
    mm = np.memmap(datdir / 'synth.eeg', dtype='<i2', mode='w+', shape=(total, 32)); mm[:] = 0
    for i, raw_idx in enumerate(STD_IDX): mm[:, raw_idx] = np.clip(np.rint(eeg19[i] / 0.5), -32768, 32767).astype('<i2')
    mm[:, 19] = np.clip(np.rint(eeg_oz / 0.5), -32768, 32767).astype('<i2')
    mm[:, 30] = np.clip(np.rint(noise[0] / 0.5), -32768, 32767).astype('<i2')  # quiet EOG reference
    mm[:, 31] = np.clip(np.rint(ecg / 0.5), -32768, 32767).astype('<i2'); mm.flush(); del mm
    vh = datdir / 'synth.vhdr'
    lines = ['Brain Vision Data Exchange Header File Version 1.0', '[Common Infos]', 'DataFile=synth.eeg', 'MarkerFile=synth.vmrk',
             'DataFormat=BINARY', 'DataOrientation=MULTIPLEXED', 'NumberOfChannels=32', 'SamplingInterval=200',
             '[Binary Infos]', 'BinaryFormat=INT_16', '[Channel Infos]'] + [f'Ch{i+1}={RAW_LABELS[i]},,0.5,µV' for i in range(32)]
    vh.write_text('\n'.join(lines) + '\n')
    vm = datdir / 'synth.vmrk'; vl = ['Brain Vision Data Exchange Marker File, Version 1.0', '[Common Infos]', 'DataFile=synth.eeg', '[Marker Infos]']
    for i, p in enumerate(trig, 1): vl.append(f'Mk{i}=Response,R128,{int(p)+1},1,0')
    vm.write_text('\n'.join(vl) + '\n')
    return datdir, total, trig, neural

def eval_seed(seed, cfg):
    t0 = time.time(); datdir, total, trig, neural = make_fixture(seed, cfg)
    truth_crop = neural[:, int(trig[10]):int(trig[170 - 11])]
    truth_crop = truth_crop - truth_crop.mean(axis=0, keepdims=True)
    info = mne.create_info(STD19, 5000.0, 'eeg', verbose='ERROR')
    rr = mne.io.RawArray(truth_crop * 1e-6, info, verbose='ERROR').resample(200.0, npad='auto', window='auto', pad='auto', method='fft', n_jobs=1, verbose='ERROR')
    truth = (rr.get_data() * 1e6).astype(np.float64)
    out = {'seed': seed, 'arms': {}}
    for arm in ['obs3', 'ssp2']:
        res = process_run(datdir / 'synth.eeg', datdir / 'synth.vhdr', datdir / 'synth.vmrk', 170, arm, cfg)
        met = res['metrics']; clean = res['arrays']['clean19_200_uv'].astype(np.float64)
        def slope(a, b):
            a = a.ravel(); b = b.ravel(); return float(np.dot(a, b) / max(1e-12, np.dot(b, b)))
        tb = bandpass_sos(truth, 0.5, 45.0, 200.0, 4); cb = bandpass_sos(clean, 0.5, 45.0, 200.0, 4)
        broad = slope(cb, tb); alpha = slope(bandpass_sos(cb, 9, 12, 200, 4), bandpass_sos(tb, 9, 12, 200, 4))
        gates = met['gates']; art_ok = bool(all(gates.values()))
        retention_ok = bool(0.85 <= broad <= 1.15 and 0.85 <= alpha <= 1.15)
        checks = dict(gates); checks.update({'neural_broadband_0.85_1.15': bool(0.85 <= broad <= 1.15), 'neural_alpha_0.85_1.15': bool(0.85 <= alpha <= 1.15)})
        out['arms'][arm] = {'ok': bool(art_ok and retention_ok), 'artifact_and_qc_gates_pass': art_ok,
                            'synthetic_neural_retention_pass': retention_ok, 'checks': checks,
                            'gates': gates, 'neural_retention': {'broadband_slope': broad, 'alpha_slope': alpha},
                            'gradient_ratio': met['gradient'].get('ratio'), 'bcg_ratio': met['bcg'].get('matched_domain_template_residual_ratio'),
                            'inps': met['bcg'].get('inps_harmonic_power_ratio'), 'support_longest': met['support'].get('longest_contiguous_valid_frames'),
                            'ica': met['ica']}
    out['wall_seconds'] = round(time.time() - t0, 1)
    return out

def main():
    cfg, man = check_freeze()
    seeds = [int(x) for x in cfg['synthetic']['seeds']]
    results = [eval_seed(s, cfg) for s in seeds]
    arm_summary = {}
    for arm in ['obs3','ssp2']:
        rows = [r['arms'][arm] for r in results]
        arm_summary[arm] = {'synthetic_pass_all_seeds': bool(all(x['ok'] for x in rows)),
                            'artifact_and_qc_gates_pass_all_seeds': bool(all(x['artifact_and_qc_gates_pass'] for x in rows)),
                            'synthetic_neural_retention_pass_all_seeds': bool(all(x['synthetic_neural_retention_pass'] for x in rows)),
                            'broadband_slopes': [round(x['neural_retention']['broadband_slope'],6) for x in rows],
                            'alpha_slopes': [round(x['neural_retention']['alpha_slope'],6) for x in rows]}
    status = 'PASS' if all(v['synthetic_pass_all_seeds'] for v in arm_summary.values()) else 'ARM_FAIL_NEURAL_RETENTION'
    rep = {'schema':'icme-r11f-synthetic-qualification-results-v1','created_utc':utc(),'status':status,
           'seed_list':seeds,'neural_retention_thresholds':[0.85,1.15],'fixtures':results,'arm_summary':arm_summary,
           'note':'OBS3/SSP2 arms are both evaluated; synthetic neural-retention failure is preserved and is not relaxed. See frozen protocol for arm qualification/progression rule.'}
    (HERE / 'R11F_SYNTHETIC_QUALIFICATION_RESULTS.json').write_text(json.dumps(rep,indent=2,default=str)+'\n')
    print(json.dumps({'status':status,'arm_summary':arm_summary},indent=2))
if __name__ == '__main__': main()
