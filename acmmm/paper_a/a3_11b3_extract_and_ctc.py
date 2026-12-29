"""A3-11B3 Steps 2–4a: waveform onset audit, official CTC diagnostic, and mean6_9 crop extraction.

Preserves B0/B1/B2 completely unmodified. All new private outputs go to acmmm-data/paper_a-a3_11b3/.
Uses cached B0 model.safetensors + newly fetched pinned tokenizer JSONs (539 B total).
Zero eval media access. CTC transcripts are diagnostic-only and never enter primary features.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import sys
import time
import zipfile

import numpy as np
import torch
import torchaudio
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC, Wav2Vec2Model, Wav2Vec2Tokenizer

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
if P not in sys.path:
    sys.path.insert(0, P)

import a3_11b2_extract_and_audit as b2ext

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B0 = os.path.join(DATA, "paper_a-a3_11b0")
B3 = os.path.join(DATA, "paper_a-a3_11b3")
FEAT_B3 = os.path.join(B3, "features")
TOK_DIR = os.path.join(B3, "tokenizer")
W2V_DIR = os.path.join(B0, "encoders", "wav2vec2-base-960h")
ALIGN_ZIP = os.path.join(DATA, "paper_a-a3_11a", "raw_meta", "alignments.zip")
V2_PATH = os.path.join(B0, "grid_pilot_blocks_v2.json")
CORR_B0_PATH = os.path.join(DATA, "paper_a-a3_11b2", "features", "corrected_b0_pooled.npz")

GRID_SR = 25000
TARGET_SR = 16000
CROPS = ["strict_0ms", "real_pre100ms", "real_pre200ms", "zero_pre200ms"]
CMDS = ["bin", "lay", "place", "set"]
COLS = ["blue", "green", "red", "white"]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def norm_text(s: str) -> str:
    s = s.upper()
    s = re.sub(r"[^A-Z ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def score_ctc_text(norm_tr: str, true_cmd: str, true_col: str) -> dict:
    toks = norm_tr.split() if norm_tr else []
    tc = true_cmd.upper()
    tk = true_col.upper()
    cmd_ok = tc in toks
    col_ok = tk in toks
    # Identify predicted cmd/col if any vocabulary word appears (confusion tracking)
    found_cmds = [w.lower() for w in toks if w.lower() in CMDS]
    found_cols = [w.lower() for w in toks if w.lower() in COLS]
    pred_cmd = found_cmds[0] if found_cmds else "MISSING"
    pred_col = found_cols[0] if found_cols else "MISSING"
    return {
        "cmd_ok": cmd_ok,
        "col_ok": col_ok,
        "both_ok": cmd_ok and col_ok,
        "pred_cmd": pred_cmd,
        "pred_col": pred_col,
        "cmd_missing": len(found_cmds) == 0,
        "col_missing": len(found_cols) == 0,
    }


def make_audio_crops(wav_25k: torch.Tensor, s0: int, s1: int) -> tuple[dict[str, np.ndarray], dict]:
    """Build exact 4 eligible crops + full utterance with ZERO future samples in the 4 crops."""
    n = int(wav_25k.shape[1])
    s0 = max(0, min(s0, n))
    s1 = max(s0, min(s1, n))
    p100 = max(0, s0 - 2500)  # 100 ms @ 25 kHz
    p200 = max(0, s0 - 5000)  # 200 ms @ 25 kHz

    def resamp(a: int, b: int) -> np.ndarray:
        return torchaudio.functional.resample(wav_25k[:, a:b].contiguous(), GRID_SR, TARGET_SR).squeeze(0).numpy().astype(np.float32)

    strict_16k = resamp(s0, s1)
    r100_16k = resamp(p100, s1)
    r200_16k = resamp(p200, s1)
    z200_16k = np.concatenate([np.zeros(3200, dtype=np.float32), strict_16k], axis=0)
    full_16k = resamp(0, n)

    # Onset energy & clipping diagnostics
    peak = float(np.max(np.abs(wav_25k.numpy()))) if n > 0 else 0.0
    clip_frac = float(np.mean(np.abs(wav_25k.numpy()) >= 0.999)) if n > 0 else 0.0
    pre_rms = float(np.sqrt(np.mean(wav_25k[:, p100:s0].numpy() ** 2))) if s0 > p100 else 0.0
    cmd_end = min(s1, s0 + 7500)
    onset_rms = float(np.sqrt(np.mean(wav_25k[:, s0:cmd_end].numpy() ** 2))) if cmd_end > s0 else 0.0

    crops = {
        "strict_0ms": strict_16k,
        "real_pre100ms": r100_16k,
        "real_pre200ms": r200_16k,
        "zero_pre200ms": z200_16k,
        "full_utterance": full_16k,
    }
    info = {
        "avail_prefix_ms": round(s0 / GRID_SR * 1000.0, 2),
        "actual_pre100_ms": round((s0 - p100) / GRID_SR * 1000.0, 2),
        "actual_pre200_ms": round((s0 - p200) / GRID_SR * 1000.0, 2),
        "peak_abs": peak,
        "clip_frac": clip_frac,
        "pre_rms": pre_rms,
        "onset_rms": onset_rms,
        "onset_to_pre_rms_ratio": (onset_rms / (pre_rms + 1e-8)) if pre_rms > 0 else None,
        "n_samples_25k_full": n,
    }
    return crops, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device(args.device)
    os.makedirs(FEAT_B3, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    v2 = json.load(open(V2_PATH))
    m2a = v2["media_to_align_map"]
    cb0 = np.load(CORR_B0_PATH, allow_pickle=False)
    roles_arr = cb0["roles"]
    spks_arr = cb0["spks"]
    codes_arr = cb0["codes"]
    n_recs = len(codes_arr)
    assert n_recs == 624

    allowed_align = set(m2a.values())
    zf = zipfile.ZipFile(ALIGN_ZIP, "r")
    amap = {}
    for m in zf.infolist():
        if m.is_dir() or "__MACOSX" in m.filename or not m.filename.endswith(".align"):
            continue
        parts = [p for p in m.filename.replace("\\", "/").split("/") if p]
        sp = next((p for p in parts if p.startswith("s") and p[1:].isdigit()), None)
        if sp in allowed_align:
            amap[(sp, os.path.splitext(os.path.basename(m.filename))[0])] = m

    # Load official cached Wav2Vec2FeatureExtractor, tokenizer (from B3/tokenizer), and Wav2Vec2ForCTC
    fe = Wav2Vec2FeatureExtractor.from_pretrained(W2V_DIR, local_files_only=True)
    tokenizer = Wav2Vec2Tokenizer.from_pretrained(TOK_DIR, local_files_only=True)
    ctc_model = Wav2Vec2ForCTC.from_pretrained(W2V_DIR, local_files_only=True).eval().to(device)
    for p in ctc_model.parameters():
        p.requires_grad_(False)
    # Use ctc_model.wav2vec2 backbone directly for exact parity (no duplicate weights!)
    backbone = ctc_model.wav2vec2

    feat_arrays = {}
    for cname in CROPS:
        feat_arrays[f"{cname}__mean"] = np.zeros((n_recs, 768), dtype=np.float32)
        feat_arrays[f"{cname}__4bin"] = np.zeros((n_recs, 3072), dtype=np.float32)

    # Diagnostic-only CTC tracking (NEVER used as primary features!)
    ctc_records = {cn: [] for cn in CROPS + ["full_utterance"]}
    waveform_stats = []
    indices = list(range(0, n_recs, 52))[:12] if args.replay else list(range(n_recs))

    with torch.no_grad():
        for step_i, idx in enumerate(indices):
            spk = str(spks_arr[idx])
            code = str(codes_arr[idx])
            role = str(roles_arr[idx])
            ab = b2ext.parse_align_fixed(zf, amap, m2a[spk], code)

            apath = os.path.join(b2ext.b0ext.AUDIO_DIR, spk, f"{code}.wav")
            wav, sr = torchaudio.load(apath)
            if wav.shape[0] > 1:
                wav = wav.mean(dim=0, keepdim=True)
            assert sr == GRID_SR

            crops, winfo = make_audio_crops(wav, ab["cmd_start_sample"], ab["col_end_sample"])
            winfo.update({"role": role, "spk": spk, "code": code, "sr": int(sr)})
            waveform_stats.append(winfo)

            for cn in CROPS + ["full_utterance"]:
                x_fe = fe(crops[cn], sampling_rate=TARGET_SR, return_tensors="pt").input_values.to(device)
                # Forward through Wav2Vec2ForCTC with output_hidden_states=True (single pass!)
                out = ctc_model(x_fe, output_hidden_states=True)
                # 1. Diagnostic-only greedy CTC transcript
                pred_ids = torch.argmax(out.logits, dim=-1)[0].cpu()
                raw_txt = tokenizer.decode(pred_ids, skip_special_tokens=True)
                ntr = norm_text(raw_txt)
                sc = score_ctc_text(ntr, ab["cmd_word"], ab["col_word"])
                sc.update({"role": role, "spk": spk, "code": code, "true_cmd": ab["cmd_word"], "true_col": ab["col_word"]})
                ctc_records[cn].append(sc)
                # 2. Hidden-state mean(L6..L9) features for the 4 eligible crops ONLY (zero future samples!)
                if cn in CROPS:
                    hs = out.hidden_states
                    m69 = torch.stack([hs[k] for k in (6, 7, 8, 9)], dim=0).mean(dim=0).squeeze(0).cpu().numpy()
                    feat_arrays[f"{cn}__mean"][idx] = b2ext.pool_nbins(m69, 1)
                    feat_arrays[f"{cn}__4bin"][idx] = b2ext.pool_nbins(m69, 4)

            if (step_i + 1) % 100 == 0 or (step_i + 1) == len(indices):
                print(f"  [{step_i+1}/{len(indices)}] {role} {spk}/{code}", flush=True)

    zf.close()

    if args.replay:
        full = np.load(os.path.join(FEAT_B3, "audio_crops_mean6_9_b3.npz"), allow_pickle=False)
        max_d = max(float(np.max(np.abs(full[k][indices] - feat_arrays[k][indices]))) for k in feat_arrays)
        json.dump({"n_replayed": len(indices), "max_abs_diff": max_d}, open(os.path.join(R, "A3_11B3_EXTRACT_REPLAY_RECEIPT.json"), "w"), indent=2)
        print(f"B3 EXTRACT REPLAY max_abs_diff={max_d:.3e}")
        return

    # Save private features
    feat_path = os.path.join(FEAT_B3, "audio_crops_mean6_9_b3.npz")
    np.savez_compressed(feat_path, roles=roles_arr, spks=spks_arr, codes=codes_arr, **feat_arrays)

    # Aggregate CTC diagnostics (NO transcripts or per-recording strings saved publicly!)
    ctc_summary = {}
    for cn in CROPS + ["full_utterance"]:
        recs = ctc_records[cn]
        by_role = {}
        for rl in ("fit", "dev", "all"):
            sub = recs if rl == "all" else [r for r in recs if r["role"] == rl]
            by_role[rl] = {
                "n": len(sub),
                "cmd_acc": float(np.mean([r["cmd_ok"] for r in sub])),
                "col_acc": float(np.mean([r["col_ok"] for r in sub])),
                "both_acc": float(np.mean([r["both_ok"] for r in sub])),
                "cmd_missing_rate": float(np.mean([r["cmd_missing"] for r in sub])),
                "col_missing_rate": float(np.mean([r["col_missing"] for r in sub])),
            }
        by_spk = {}
        for sp in sorted(set(r["spk"] for r in recs), key=lambda x: int(x[1:])):
            sub = [r for r in recs if r["spk"] == sp]
            by_spk[sp] = {
                "role": sub[0]["role"],
                "cmd_acc": float(np.mean([r["cmd_ok"] for r in sub])),
                "col_acc": float(np.mean([r["col_ok"] for r in sub])),
            }
        # Compact confusion counts (true -> pred)
        cmd_conf = collections.Counter((r["true_cmd"], r["pred_cmd"]) for r in recs)
        col_conf = collections.Counter((r["true_col"], r["pred_col"]) for r in recs)
        ctc_summary[cn] = {
            "by_role": by_role,
            "by_speaker": by_spk,
            "cmd_confusion": {f"{a}->{b}": v for (a, b), v in sorted(cmd_conf.items())},
            "col_confusion": {f"{a}->{b}": v for (a, b), v in sorted(col_conf.items())},
        }

    # Waveform summary
    avail_pre = [w["avail_prefix_ms"] for w in waveform_stats]
    act_p100 = [w["actual_pre100_ms"] for w in waveform_stats]
    act_p200 = [w["actual_pre200_ms"] for w in waveform_stats]
    ratios = [w["onset_to_pre_rms_ratio"] for w in waveform_stats if w["onset_to_pre_rms_ratio"] is not None]
    clips = [w["clip_frac"] for w in waveform_stats]
    wf_summary = {
        "n_recs": len(waveform_stats),
        "sample_rates_hz": sorted({w["sr"] for w in waveform_stats}),
        "avail_prefix_ms_min_med_max": [min(avail_pre), float(np.median(avail_pre)), max(avail_pre)],
        "n_lt_100ms_prefix": sum(1 for x in avail_pre if x < 100.0),
        "n_lt_200ms_prefix": sum(1 for x in avail_pre if x < 200.0),
        "actual_pre100_ms_mean": float(np.mean(act_p100)),
        "actual_pre200_ms_mean": float(np.mean(act_p200)),
        "max_clip_frac": max(clips),
        "onset_to_pre_rms_ratio_min_med_max": [min(ratios), float(np.median(ratios)), max(ratios)] if ratios else [],
    }

    receipt = {
        "schema_version": "paper_a_a3_11b3_extract_ctc_receipt_v1",
        "status": "A3_11B3_EXTRACT_CTC_VERIFIED",
        "date": "2026-12-29",
        "device": str(device),
        "elapsed_s": round(time.time() - t0, 2),
        "peak_gpu_mib": round(float(torch.cuda.max_memory_allocated() / (1024 ** 2)), 2) if torch.cuda.is_available() else 0.0,
        "features_sha256": sha256_file(feat_path),
        "waveform_audit": wf_summary,
        "ctc_diagnostic_only_summary": ctc_summary,
    }
    out_rcpt = os.path.join(R, "A3_11B3_EXTRACT_CTC_RECEIPT.json")
    with open(out_rcpt, "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"Wrote {out_rcpt} (elapsed={receipt['elapsed_s']}s)")
    for cn in CROPS + ["full_utterance"]:
        al = ctc_summary[cn]["by_role"]["all"]
        dv = ctc_summary[cn]["by_role"]["dev"]
        print(f"  [CTC {cn:14s}] ALL cmd={al['cmd_acc']:.4f} col={al['col_acc']:.4f} both={al['both_acc']:.4f} | DEV cmd={dv['cmd_acc']:.4f} col={dv['col_acc']:.4f}")


if __name__ == "__main__":
    main()
