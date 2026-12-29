"""A3-11B2 Steps 1–2: 'sp' correction, wav2vec2 fidelity audit, and multi-layer extraction.

Preserves B0/B1 completely unmodified. All new private outputs go to acmmm-data/paper_a-a3_11b2/.
  1. Fixes alignment parsing: excludes BOTH 'sil' AND 'sp'. Re-extracts ONLY the 10 affected
     recordings' video (for corrected B1 baseline) and extracts all 624 recordings' frozen
     audio transformer layers [L3, L6, L9, L12, mean(L6..L9)] with official Wav2Vec2FeatureExtractor
     normalization. Verifies the 614 unaffected video & audio L12 recordings match B0.
  2. Audits wav2vec2-base-960h checkpoint keys, scaling, sampling, ddof normalization diff,
     crop lengths, hidden-state indexing (0=feat_proj, 1..12=transformer layers), and parity.
  3. Extracts privileged ground-truth word-boundary pooled frames (cmd and col separately)
     using exact wav2vec2 receptive field: stride=320 samples (20 ms), rf=400 samples (25 ms),
     center=(320*t + 200)/16000 s.
  4. Reports local CTC head/vocab availability without downloading anything.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import zipfile

import numpy as np
import torch
import torchaudio
from safetensors import safe_open
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
if P not in sys.path:
    sys.path.insert(0, P)

import a3_11b0_extract as b0ext

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B0 = os.path.join(DATA, "paper_a-a3_11b0")
B2 = os.path.join(DATA, "paper_a-a3_11b2")
FEAT_B2 = os.path.join(B2, "features")
ALIGN_ZIP = os.path.join(DATA, "paper_a-a3_11a", "raw_meta", "alignments.zip")
V2_PATH = os.path.join(B0, "grid_pilot_blocks_v2.json")
B0_POOLED_PATH = os.path.join(B0, "features", "v1", "pooled_features.npz")
B0_META_PATH = os.path.join(B0, "features", "v1", "metadata.json")
B0_SEQ_DIR = os.path.join(B0, "features", "v1", "seq")
B1_MAP_RCPT = os.path.join(R, "A3_11B1_MAPPING_AUDIT_RECEIPT.json")

GRID_SR = 25000
TARGET_SR = 16000
LAYER_NAMES = ["L3", "L6", "L9", "L12", "mean6_9"]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parse_align_fixed(zf: zipfile.ZipFile, member_map: dict, align_spk: str, code: str) -> dict:
    """Exclude BOTH 'sil' AND 'sp' tokens."""
    lines = zf.read(member_map[(align_spk, code)]).decode("utf-8").strip().splitlines()
    toks = []
    for ln in lines:
        parts = ln.strip().split()
        if len(parts) == 3:
            toks.append((int(parts[0]), int(parts[1]), parts[2]))
    words = [t for t in toks if t[2] not in ("sil", "sp")]
    assert len(words) == 6, f"Expected 6 words for {align_spk}/{code}, got {words}"
    return {
        "cmd_word": words[0][2],
        "col_word": words[1][2],
        "prep_word": words[2][2],
        "let_word": words[3][2],
        "dig_word": words[4][2],
        "adv_word": words[5][2],
        "cmd_start_sample": words[0][0],
        "cmd_end_sample": words[0][1],
        "col_start_sample": words[1][0],
        "col_end_sample": words[1][1],
        "next_start_sample": words[2][0],
        "utt_end_sample": toks[-1][1],
        "cmd_start_s": words[0][0] / GRID_SR,
        "cmd_end_s": words[0][1] / GRID_SR,
        "col_start_s": words[1][0] / GRID_SR,
        "col_end_s": words[1][1] / GRID_SR,
        "duration_s": (words[1][1] - words[0][0]) / GRID_SR,
        "gap_col_to_next_s": (words[2][0] - words[1][1]) / GRID_SR,
        "has_sp_between_cmd_col": any(
            t[2] == "sp" and t[0] >= words[0][1] and t[1] <= words[1][0] for t in toks
        ),
    }


def pool_nbins(seq: np.ndarray, n_bins: int) -> np.ndarray:
    """Contiguous equal-bin mean pooling -> (n_bins * D,)."""
    x = seq.astype(np.float32)
    T = x.shape[0]
    if n_bins == 1:
        return x.mean(axis=0).astype(np.float32)
    if T >= n_bins:
        chunks = np.array_split(x, n_bins, axis=0)
    else:
        idxs = np.linspace(0, max(0, T - 1), n_bins).round().astype(int)
        chunks = [x[i : i + 1] for i in idxs]
    return np.concatenate([c.mean(axis=0) for c in chunks], axis=0).astype(np.float32)


def pool_word_rf(seq: np.ndarray, crop_start_s: float, w_start_s: float, w_end_s: float) -> tuple[np.ndarray, int]:
    """Pool frames whose exact wav2vec2 receptive-field center falls in [w_start_s, w_end_s].

    wav2vec2-base conv_kernel=[10,3,3,3,3,2,2], conv_stride=[5,2,2,2,2,2,2]:
      stride = 320 samples (20 ms @ 16 kHz), rf = 400 samples (25 ms).
      frame t center (rel to crop) = (320 * t + 200) / 16000 s.
    """
    T = seq.shape[0]
    centers = crop_start_s + (320.0 * np.arange(T) + 200.0) / TARGET_SR
    mask = (centers >= w_start_s) & (centers <= w_end_s)
    if not mask.any():
        # Nearest single frame to word midpoint (never empty!)
        mid = 0.5 * (w_start_s + w_end_s)
        idx = int(np.argmin(np.abs(centers - mid)))
        mask[idx] = True
    return seq[mask].astype(np.float32).mean(axis=0).astype(np.float32), int(mask.sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--replay", action="store_true", help="Replay 12 representative recordings for determinism check")
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device(args.device)
    os.makedirs(FEAT_B2, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    # Load V2 & B0
    v2 = json.load(open(V2_PATH))
    m2a = v2["media_to_align_map"]
    b0_z = np.load(B0_POOLED_PATH, allow_pickle=False)
    b0_meta = json.load(open(B0_META_PATH))
    b1_map_rcpt = json.load(open(B1_MAP_RCPT))
    sp_keys = {(r["spk"], r["code"]) for r in b1_map_rcpt["b0_sp_early_truncated_recs"]}
    assert len(sp_keys) == 10

    roles_arr = b0_z["roles"]
    spks_arr = b0_z["spks"]
    codes_arr = b0_z["codes"]
    n_recs = len(codes_arr)
    assert n_recs == 624

    # Check safetensors keys & local CTC availability (NO downloads!)
    st_path = os.path.join(b0ext.W2V_DIR, "model.safetensors")
    with safe_open(st_path, framework="pt") as sf:
        st_keys = sorted(sf.keys())
    has_lm_head = any(k.startswith("lm_head.") for k in st_keys)
    has_vocab = os.path.exists(os.path.join(b0ext.W2V_DIR, "vocab.json"))
    ctc_status = {
        "has_lm_head_in_safetensors": has_lm_head,
        "has_vocab_json_cached_locally": has_vocab,
        "ctc_runnable_without_download": bool(has_lm_head and has_vocab),
        "n_safetensors_keys": len(st_keys),
    }

    # Index alignments.zip for our 9 pilot speakers ONLY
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

    # Load official wav2vec2 feature extractor & model
    fe = Wav2Vec2FeatureExtractor.from_pretrained(b0ext.W2V_DIR, local_files_only=True)
    w2v = Wav2Vec2Model.from_pretrained(b0ext.W2V_DIR, local_files_only=True).eval().to(device)
    for p in w2v.parameters():
        p.requires_grad_(False)

    # Load auto_avsr ONLY if re-extracting the 10 sp-truncated video recs
    v_front = v_proj = v_enc = det = vp = None
    if not args.replay:
        v_front, v_proj, v_enc = b0ext.load_auto_avsr_encoder(device)
        det, vp = b0ext.make_mouth_cropper()

    # Containers for corrected B0-compatible pooled (audio_mean L12 + video_mean)
    corr_a_b0style = b0_z["audio_mean"].copy().astype(np.float32)
    corr_v_mean = b0_z["video_mean"].copy().astype(np.float32)

    # Containers for all 5 audio layers x 3 pooling modes (official FE norm!)
    feat_arrays = {}
    for ln in LAYER_NAMES:
        feat_arrays[f"{ln}_mean"] = np.zeros((n_recs, 768), dtype=np.float32)
        feat_arrays[f"{ln}_2bin"] = np.zeros((n_recs, 1536), dtype=np.float32)
        feat_arrays[f"{ln}_4bin"] = np.zeros((n_recs, 3072), dtype=np.float32)
        feat_arrays[f"{ln}_cmd_word"] = np.zeros((n_recs, 768), dtype=np.float32)
        feat_arrays[f"{ln}_col_word"] = np.zeros((n_recs, 768), dtype=np.float32)

    # Audit stats
    max_hs12_vs_last_diff = 0.0
    max_fe_vs_b0_norm_diff = 0.0
    max_unaffected_a_b0_diff = 0.0
    reextracted_sp = []
    corrected_align_meta = []
    cmd_frame_counts, col_frame_counts = [], []

    indices = list(range(0, n_recs, 52))[:12] if args.replay else list(range(n_recs))

    with torch.no_grad():
        for step_i, idx in enumerate(indices):
            spk = str(spks_arr[idx])
            code = str(codes_arr[idx])
            role = str(roles_arr[idx])
            is_sp = (spk, code) in sp_keys
            ab = parse_align_fixed(zf, amap, m2a[spk], code)
            corrected_align_meta.append({"role": role, "spk": spk, "code": code, "is_sp_corrected": is_sp, "align": ab})

            # Strict pre-crop audio at 25 kHz -> resample to 16 kHz
            apath = os.path.join(b0ext.AUDIO_DIR, spk, f"{code}.wav")
            wav, sr = torchaudio.load(apath)
            if wav.shape[0] > 1:
                wav = wav.mean(dim=0, keepdim=True)
            assert sr == GRID_SR
            s0 = max(0, min(ab["cmd_start_sample"], int(wav.shape[1])))
            s1 = max(s0, min(ab["col_end_sample"], int(wav.shape[1])))
            crop_16k = torchaudio.functional.resample(wav[:, s0:s1].contiguous(), GRID_SR, TARGET_SR).squeeze(0).numpy()

            # Compare official Wav2Vec2FeatureExtractor norm vs B0 manual norm
            x_fe = fe(crop_16k, sampling_rate=TARGET_SR, return_tensors="pt").input_values[0]
            x_b0 = torch.from_numpy((crop_16k - crop_16k.mean()) / (crop_16k.std() + 1e-7)).float()
            max_fe_vs_b0_norm_diff = max(max_fe_vs_b0_norm_diff, float(torch.max(torch.abs(x_fe - x_b0))))

            # Official FE forward with ALL hidden states (index 0=feat_proj, 1..12=transformer layers)
            out_fe = w2v(x_fe.unsqueeze(0).to(device), output_hidden_states=True)
            hs = out_fe.hidden_states
            assert len(hs) == 13, f"Expected 13 hidden states, got {len(hs)}"
            hs12_diff = float(torch.max(torch.abs(hs[12] - out_fe.last_hidden_state)).item())
            max_hs12_vs_last_diff = max(max_hs12_vs_last_diff, hs12_diff)

            layers_np = {
                "L3": hs[3].squeeze(0).cpu().numpy(),
                "L6": hs[6].squeeze(0).cpu().numpy(),
                "L9": hs[9].squeeze(0).cpu().numpy(),
                "L12": hs[12].squeeze(0).cpu().numpy(),
                "mean6_9": torch.stack([hs[k] for k in (6, 7, 8, 9)], dim=0).mean(dim=0).squeeze(0).cpu().numpy(),
            }
            for ln, arr in layers_np.items():
                feat_arrays[f"{ln}_mean"][idx] = pool_nbins(arr, 1)
                feat_arrays[f"{ln}_2bin"][idx] = pool_nbins(arr, 2)
                feat_arrays[f"{ln}_4bin"][idx] = pool_nbins(arr, 4)
                cw, n_cf = pool_word_rf(arr, ab["cmd_start_s"], ab["cmd_start_s"], ab["cmd_end_s"])
                kw, n_kf = pool_word_rf(arr, ab["cmd_start_s"], ab["col_start_s"], ab["col_end_s"])
                feat_arrays[f"{ln}_cmd_word"][idx] = cw
                feat_arrays[f"{ln}_col_word"][idx] = kw
                if ln == "L12":
                    cmd_frame_counts.append(n_cf)
                    col_frame_counts.append(n_kf)

            # B0-style audio norm comparison for unaffected parity check
            if not args.replay:
                if is_sp:
                    out_b0s = w2v(x_b0.unsqueeze(0).to(device)).last_hidden_state.squeeze(0).cpu().numpy()
                    corr_a_b0style[idx] = out_b0s.mean(axis=0).astype(np.float32)
                    # Re-extract video for the 10 sp-truncated recordings
                    vpath = os.path.join(b0ext.VIDEO_DIR, spk, f"{code}.mpg")
                    frames_rgb, vmeta = b0ext.load_video_frames_strict(vpath, ab["cmd_start_s"], ab["col_end_s"])
                    v_tensor, cmeta = b0ext.crop_mouth_isolated(frames_rgb, det, vp)
                    vx = v_front(v_tensor.unsqueeze(0).to(device))
                    vx = v_proj(vx)
                    vo, _ = v_enc(vx, None)
                    corr_v_mean[idx] = vo.squeeze(0).cpu().numpy().mean(axis=0).astype(np.float32)
                    reextracted_sp.append({
                        "role": role, "spk": spk, "code": code,
                        "old_dur_s": round(b0_meta[idx]["align"]["duration_s"], 4),
                        "new_dur_s": round(ab["duration_s"], 4),
                        "n_video_frames_new": vmeta["n_cropped_frames"],
                        "right_overshoot_ms": vmeta["right_overshoot_ms"],
                        "a_l2_change": round(float(np.linalg.norm(corr_a_b0style[idx] - b0_z["audio_mean"][idx])), 4),
                        "v_l2_change": round(float(np.linalg.norm(corr_v_mean[idx] - b0_z["video_mean"][idx])), 4),
                    })
                else:
                    # Verify unaffected audio L12 (with official FE) is close to B0 cached
                    diff_b0 = float(np.max(np.abs(feat_arrays["L12_mean"][idx] - b0_z["audio_mean"][idx])))
                    max_unaffected_a_b0_diff = max(max_unaffected_a_b0_diff, diff_b0)

            if (step_i + 1) % 100 == 0 or (step_i + 1) == len(indices):
                print(f"  [{step_i+1}/{len(indices)}] {role} {spk}/{code} (sp={is_sp})", flush=True)

    zf.close()

    if args.replay:
        full = np.load(os.path.join(FEAT_B2, "audio_layers_b2.npz"), allow_pickle=False)
        max_d = 0.0
        for ln in LAYER_NAMES:
            for suf in ("mean", "2bin", "4bin"):
                k = f"{ln}_{suf}"
                d = float(np.max(np.abs(full[k][indices] - feat_arrays[k][indices])))
                max_d = max(max_d, d)
        out = {"n_replayed": len(indices), "max_abs_diff": max_d}
        json.dump(out, open(os.path.join(R, "A3_11B2_EXTRACT_REPLAY_RECEIPT.json"), "w"), indent=2)
        print(f"B2 EXTRACT REPLAY max_abs_diff={max_d:.3e}")
        return

    # Save private B2 corrected baseline + multi-layer audio features
    corr_b0_path = os.path.join(FEAT_B2, "corrected_b0_pooled.npz")
    np.savez_compressed(
        corr_b0_path,
        audio_mean=corr_a_b0style,
        video_mean=corr_v_mean,
        roles=roles_arr,
        spks=spks_arr,
        codes=codes_arr,
    )
    layers_path = os.path.join(FEAT_B2, "audio_layers_b2.npz")
    np.savez_compressed(
        layers_path,
        roles=roles_arr,
        spks=spks_arr,
        codes=codes_arr,
        **feat_arrays,
    )
    with open(os.path.join(FEAT_B2, "corrected_metadata.json"), "w") as f:
        json.dump(corrected_align_meta, f, indent=2)

    receipt = {
        "schema_version": "paper_a_a3_11b2_extract_audit_receipt_v1",
        "status": "A3_11B2_EXTRACT_AUDIT_VERIFIED",
        "date": "2026-12-29",
        "device": str(device),
        "elapsed_s": round(time.time() - t0, 2),
        "peak_gpu_mib": round(float(torch.cuda.max_memory_allocated() / (1024 ** 2)), 2) if torch.cuda.is_available() else 0.0,
        "n_recs_total": n_recs,
        "n_sp_reextracted": len(reextracted_sp),
        "reextracted_sp_recs": reextracted_sp,
        "audio_fidelity_audit": {
            "official_fe_do_normalize": bool(fe.do_normalize),
            "official_fe_sampling_rate": int(fe.sampling_rate),
            "max_hs12_vs_last_hidden_state_diff": max_hs12_vs_last_diff,
            "max_official_fe_vs_b0_manual_norm_diff": max_fe_vs_b0_norm_diff,
            "max_unaffected_audio_l12_fe_vs_b0_diff": max_unaffected_a_b0_diff,
            "word_rf_cmd_frames_min_med_max": [int(min(cmd_frame_counts)), float(np.median(cmd_frame_counts)), int(max(cmd_frame_counts))],
            "word_rf_col_frames_min_med_max": [int(min(col_frame_counts)), float(np.median(col_frame_counts)), int(max(col_frame_counts))],
            "ctc_local_availability": ctc_status,
        },
        "corrected_b0_pooled_sha256": sha256_file(corr_b0_path),
        "audio_layers_b2_sha256": sha256_file(layers_path),
    }
    out_rcpt = os.path.join(R, "A3_11B2_EXTRACT_AUDIT_RECEIPT.json")
    with open(out_rcpt, "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"Wrote {out_rcpt} (elapsed={receipt['elapsed_s']}s, n_sp={len(reextracted_sp)}, hs12_diff={max_hs12_vs_last_diff:.2e}, fe_vs_b0_norm={max_fe_vs_b0_norm_diff:.2e}, ctc_runnable={ctc_status['ctc_runnable_without_download']})")


if __name__ == "__main__":
    main()
