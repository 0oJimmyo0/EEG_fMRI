"""A3-11B0 frozen modality-isolated feature extraction & timing/crop verification.

Extracts strictly isolated frozen hidden representations for the 624 unique pilot
recordings (480 fit + 144 dev) from A3_11B0_PILOT_BLOCKS_V1:
  - Audio: facebook/wav2vec2-base-960h (Wav2Vec2Model.last_hidden_state, dim=768)
           NO CTC head, NO logits, NO transcripts.
  - Video: mpc001/auto_avsr vsr_trlrs3_base.pth (E2E frontend + proj_encoder + encoder, dim=768)
           NO decoder, NO CTC, NO beam search, NO transcripts.

Anti-leakage guarantees:
  1. Audio sliced at native 25 kHz strictly to [cmd_start_s, cmd_col_end_s] BEFORE resampling.
  2. Video sliced strictly to interior frames [ceil(cmd_start_s*fps), floor(cmd_col_end_s*fps)]
     so ZERO frames extend past cmd_col_end_s (strict zero right-pad!).
  3. Mouth crop uses auto_avsr affine alignment (20words_mean_face.npy, 96x96 grayscale)
     with window_margin=0 (NO temporal smoothing across frames or crop boundary).
  4. Both encoders run strictly on the cropped segment only (NO full-utterance context).
  5. Fit-only normalization statistics computed exclusively from the 480 fit recordings.
  6. Never accesses or decodes any evaluation speaker media.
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

import cv2
import numpy as np
import torch
import torchaudio
import torchvision
from transformers import Wav2Vec2Model

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV = os.path.join(DATA, "paper_a-a3_11b0")
AUDIO_DIR = os.path.join(PRIV, "audio")
VIDEO_DIR = os.path.join(PRIV, "video")
FEAT_DIR = os.path.join(PRIV, "features")
ENC_DIR = os.path.join(PRIV, "encoders")
ALIGN_ZIP = os.path.join(DATA, "paper_a-a3_11a", "raw_meta", "alignments.zip")
PILOT_BLOCKS_PATH = os.path.join(PRIV, "grid_pilot_blocks_v2.json")
SPEC_PATH = os.path.join(P, "A3_11B0_FROZEN_SPEC.json")

AVSR_SRC = os.path.join(ENC_DIR, "auto_avsr", "src", "mpc001-auto_avsr-182b628")
AVSR_CKPT = os.path.join(ENC_DIR, "auto_avsr", "vsr_trlrs3_base.pth")
W2V_DIR = os.path.join(ENC_DIR, "wav2vec2-base-960h")

GRID_SR = 25000


def parse_alignment_bounds(zf: zipfile.ZipFile, member_map: dict, align_spk: str, code: str) -> dict:
    key = (align_spk, code)
    if key not in member_map:
        raise FileNotFoundError(f"Alignment missing for align_spk={align_spk}/{code}")
    lines = zf.read(member_map[key]).decode("utf-8").strip().splitlines()
    tokens = []
    for ln in lines:
        parts = ln.strip().split()
        if len(parts) == 3:
            tokens.append((int(parts[0]), int(parts[1]), parts[2]))
    # GRID format: sil cmd col prep letter digit adv sil
    non_sil = [t for t in tokens if t[2] != "sil"]
    assert len(non_sil) >= 2, f"Unexpected alignment tokens for {spk}/{code}: {tokens}"
    cmd_start, cmd_end, cmd_word = non_sil[0]
    col_start, col_end, col_word = non_sil[1]
    next_start = non_sil[2][0] if len(non_sil) >= 3 else tokens[-1][1]
    utt_end = tokens[-1][1]
    return {
        "cmd_start_sample": cmd_start,
        "cmd_end_sample": cmd_end,
        "col_start_sample": col_start,
        "col_end_sample": col_end,
        "next_word_start_sample": next_start,
        "utt_end_sample": utt_end,
        "cmd_start_s": cmd_start / GRID_SR,
        "col_end_s": col_end / GRID_SR,
        "next_word_start_s": next_start / GRID_SR,
        "gap_col_to_next_s": (next_start - col_end) / GRID_SR,
        "duration_s": (col_end - cmd_start) / GRID_SR,
    }


def load_video_frames_strict(video_path: str, start_s: float, end_s: float) -> tuple[np.ndarray, dict]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # Strict interior frames: frame f covers [f/fps, (f+1)/fps].
    # Keep f such that f/fps >= start_s AND (f+1)/fps <= end_s (zero right-pad past col_end!).
    f_start = int(math.ceil(start_s * fps - 1e-9))
    f_end_excl = int(math.floor(end_s * fps + 1e-9))  # last included frame has (f+1)/fps <= end_s
    f_start = max(0, min(f_start, n_total))
    f_end_excl = max(f_start, min(f_end_excl, n_total))
    frames = []
    idx = 0
    while idx < f_end_excl:
        ok, frame = cap.read()
        if not ok:
            break
        if idx >= f_start:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        idx += 1
    cap.release()
    # Boundary quantization uncertainty (ms)
    left_trim_ms = ((f_start / fps) - start_s) * 1000.0 if fps > 0 else 0.0
    right_trim_ms = (end_s - (f_end_excl / fps)) * 1000.0 if fps > 0 else 0.0
    meta = {
        "fps": fps,
        "n_total_frames": n_total,
        "resolution": [w, h],
        "f_start": f_start,
        "f_end_excl": f_end_excl,
        "n_cropped_frames": len(frames),
        "left_trim_ms": round(left_trim_ms, 3),
        "right_trim_ms": round(right_trim_ms, 3),
        "right_overshoot_ms": round(-right_trim_ms, 3) if right_trim_ms < 0 else 0.0,
    }
    if len(frames) == 0:
        raise RuntimeError(f"Empty cropped video for {video_path} [{start_s:.4f}, {end_s:.4f}]")
    return np.stack(frames, axis=0), meta


def load_audio_strict(audio_path: str, start_sample: int, end_sample: int, target_sr: int = 16000) -> tuple[torch.Tensor, dict]:
    wav, sr = torchaudio.load(audio_path)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    n_orig = int(wav.shape[1])
    if sr != GRID_SR:
        raise RuntimeError(f"Unexpected audio sample rate {sr} != {GRID_SR} for {audio_path}")
    s0 = max(0, min(start_sample, n_orig))
    s1 = max(s0, min(end_sample, n_orig))
    if s1 <= s0:
        raise RuntimeError(f"Empty cropped audio for {audio_path} [{start_sample}, {end_sample}]")
    # Strict crop BEFORE resampling so zero future-word samples enter resampler filter!
    crop_25k = wav[:, s0:s1].contiguous()
    crop_16k = torchaudio.functional.resample(crop_25k, orig_freq=GRID_SR, new_freq=target_sr)
    # Zero-mean unit-var per cropped segment only (matching wav2vec2 preprocessor, no future samples)
    x = crop_16k.squeeze(0)
    x_norm = (x - x.mean()) / (x.std() + 1e-7)
    meta = {
        "orig_sr": sr,
        "orig_samples": n_orig,
        "crop_start_25k": s0,
        "crop_end_25k": s1,
        "crop_samples_25k": s1 - s0,
        "crop_samples_16k": int(x_norm.shape[0]),
        "crop_duration_ms": round((s1 - s0) / sr * 1000.0, 3),
    }
    return x_norm, meta


def make_mouth_cropper():
    """Official auto_avsr MediaPipe 4-keypoint detector + affine aligner with window_margin=0."""
    sys.path.insert(0, AVSR_SRC)
    from preparation.detectors.mediapipe.detector import LandmarksDetector
    from preparation.detectors.mediapipe.video_process import VideoProcess

    det = LandmarksDetector()
    vp = VideoProcess(
        mean_face_path="20words_mean_face.npy",
        crop_width=96,
        crop_height=96,
        start_idx=3,
        stop_idx=4,
        window_margin=0,  # STRICT ZERO temporal smoothing across frames!
        convert_gray=True,
    )
    return det, vp


def crop_mouth_isolated(frames_rgb: np.ndarray, det, vp) -> tuple[torch.Tensor, dict]:
    """Per-frame mouth crop with NO cross-frame smoothing (window_margin=0)."""
    landmarks = det(frames_rgb)
    n_frames = len(frames_rgb)
    n_detected = sum(1 for lm in landmarks if lm is not None)
    if n_detected == 0:
        raise RuntimeError("No face landmarks detected in cropped clip")
    # Strict anti-leakage: do NOT linearly interpolate from future frames for missing detections;
    # repeat last past detected frame (causal hold) or first detected frame only if frame 0 missed.
    causal_lm = list(landmarks)
    last_good = None
    first_good = next(lm for lm in causal_lm if lm is not None)
    for i in range(n_frames):
        if causal_lm[i] is not None:
            last_good = causal_lm[i]
        else:
            causal_lm[i] = last_good if last_good is not None else first_good
    patches = vp.crop_patch(frames_rgb, causal_lm)  # (T, 96, 96) uint8 grayscale
    # Official auto_avsr VideoTransform("test"): /255 -> CenterCrop(88) -> Normalize(0.421, 0.165)
    t = torch.from_numpy(patches).unsqueeze(1).float() / 255.0  # (T, 1, 96, 96)
    t = torchvision.transforms.functional.center_crop(t, [88, 88])
    t = (t - 0.421) / 0.165
    meta = {
        "n_frames": n_frames,
        "n_detected": n_detected,
        "n_missing_lm": n_frames - n_detected,
        "window_margin": 0,
        "causal_hold_imputation": True,
        "patch_shape": list(t.shape),
    }
    return t, meta


def load_auto_avsr_encoder(device: torch.device):
    """Load ONLY E2E.frontend + E2E.proj_encoder + E2E.encoder from vsr_trlrs3_base.pth."""
    sys.path.insert(0, AVSR_SRC)
    from datamodule.transforms import TextTransform
    from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E

    tok_len = len(TextTransform().token_list)
    model = E2E(tok_len, "video", ctc_weight=0.1)
    ckpt = torch.load(AVSR_CKPT, map_location="cpu")
    model.load_state_dict(ckpt, strict=True)
    # Keep strictly modality-isolated visual encoder components ONLY
    frontend = model.frontend.eval().to(device)
    proj = model.proj_encoder.eval().to(device)
    encoder = model.encoder.eval().to(device)
    for m in (frontend, proj, encoder):
        for p in m.parameters():
            p.requires_grad_(False)
    del model, ckpt
    return frontend, proj, encoder


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--replay", action="store_true", help="Replay representative subset to verify determinism")
    ap.add_argument("--limit", type=int, default=0, help="Optional limit on number of recordings")
    ap.add_argument("--out-suffix", default="", help="Optional suffix for receipt/features")
    args = ap.parse_args()

    t_start = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device(args.device)
    spec = json.load(open(SPEC_PATH))
    eval_spks = set(spec["pilot_speaker_selection"]["sealed_eval_speakers"])
    pb = json.load(open(PILOT_BLOCKS_PATH))

    # Collect unique recordings per role (480 fit + 144 dev = 624 unique)
    recs = []
    seen = set()
    for role, blk_list in (("fit", pb["fit_blocks"]), ("dev", pb["dev_blocks"])):
        for blk in blk_list:
            spk = blk["spk"]
            assert spk not in eval_spks, f"SEALED EVAL SPEAKER ENCOUNTERED: {spk}"
            for cl in blk["cells"].values():
                for rc in cl:
                    key = (spk, rc["code"])
                    if key not in seen:
                        seen.add(key)
                        recs.append({"role": role, "spk": spk, "code": rc["code"]})
    recs.sort(key=lambda r: (0 if r["role"] == "fit" else 1, int(r["spk"][1:]), r["code"]))
    if args.replay:
        # 2 fit + 2 dev per-role representative subset (12 total across speakers)
        fit_r = [r for r in recs if r["role"] == "fit"][::60][:6]
        dev_r = [r for r in recs if r["role"] == "dev"][::24][:6]
        recs = fit_r + dev_r
    elif args.limit > 0:
        recs = recs[: args.limit]

    print(f"A3-11B0 extract: device={device}, n_recs={len(recs)}, replay={args.replay}", flush=True)

    # Index alignments.zip ONLY for the verified alignment speaker IDs of our 9 pilot media speakers
    media_to_align = pb["media_to_align_map"]
    allowed_align_spks = set(media_to_align.values())
    zf = zipfile.ZipFile(ALIGN_ZIP, "r")
    member_map = {}
    for m in zf.infolist():
        if m.is_dir() or "__MACOSX" in m.filename or not m.filename.endswith(".align"):
            continue
        parts = [p for p in m.filename.replace("\\", "/").split("/") if p]
        spk = next((p for p in parts if p.startswith("s") and p[1:].isdigit()), None)
        if spk not in allowed_align_spks:
            continue
        code = os.path.splitext(os.path.basename(m.filename))[0]
        member_map[(spk, code)] = m

    # Load frozen encoders
    print("Loading frozen wav2vec2-base-960h (Wav2Vec2Model only, no CTC)...", flush=True)
    w2v = Wav2Vec2Model.from_pretrained(W2V_DIR, local_files_only=True).eval().to(device)
    for p in w2v.parameters():
        p.requires_grad_(False)

    print("Loading frozen auto_avsr visual encoder (frontend+proj+encoder only, no decoder/CTC)...", flush=True)
    v_front, v_proj, v_enc = load_auto_avsr_encoder(device)
    det, vp = make_mouth_cropper()

    out_dir = os.path.join(FEAT_DIR, f"v1{args.out_suffix}")
    os.makedirs(out_dir, exist_ok=True)
    seq_dir = os.path.join(out_dir, "seq")
    os.makedirs(seq_dir, exist_ok=True)

    a_pooled = []
    v_pooled = []
    rec_meta = []
    failures = []
    nonfinite_a = 0
    nonfinite_v = 0
    missing_lm_total = 0
    right_overshoot_max_ms = 0.0

    with torch.no_grad():
        for i, r in enumerate(recs):
            spk, code, role = r["spk"], r["code"], r["role"]
            assert spk not in eval_spks
            vpath = os.path.join(VIDEO_DIR, spk, f"{code}.mpg")
            apath = os.path.join(AUDIO_DIR, spk, f"{code}.wav")
            try:
                ab = parse_alignment_bounds(zf, member_map, media_to_align[spk], code)
                wav_16k, ameta = load_audio_strict(apath, ab["cmd_start_sample"], ab["col_end_sample"])
                frames_rgb, vmeta = load_video_frames_strict(vpath, ab["cmd_start_s"], ab["col_end_s"])
                v_tensor, cmeta = crop_mouth_isolated(frames_rgb, det, vp)

                # Audio encoder forward (strictly cropped utterance only)
                a_out = w2v(wav_16k.unsqueeze(0).to(device)).last_hidden_state.squeeze(0).cpu()  # (T_a, 768)
                # Video encoder forward (strictly cropped utterance only)
                vx = v_front(v_tensor.unsqueeze(0).to(device))
                vx = v_proj(vx)
                v_out, _ = v_enc(vx, None)
                v_out = v_out.squeeze(0).cpu()  # (T_v, 768)

                if not torch.isfinite(a_out).all():
                    nonfinite_a += 1
                if not torch.isfinite(v_out).all():
                    nonfinite_v += 1
                missing_lm_total += cmeta["n_missing_lm"]
                right_overshoot_max_ms = max(right_overshoot_max_ms, vmeta["right_overshoot_ms"])

                ap_vec = a_out.mean(dim=0).numpy().astype(np.float32)
                vp_vec = v_out.mean(dim=0).numpy().astype(np.float32)
                a_pooled.append(ap_vec)
                v_pooled.append(vp_vec)

                # Save sequence features per recording (private cache)
                np.savez_compressed(
                    os.path.join(seq_dir, f"{spk}_{code}.npz"),
                    audio_seq=a_out.numpy().astype(np.float16),
                    video_seq=v_out.numpy().astype(np.float16),
                    audio_mean=ap_vec,
                    video_mean=vp_vec,
                )
                rec_meta.append({
                    "role": role,
                    "spk": spk,
                    "code": code,
                    "align": ab,
                    "audio": ameta,
                    "video": vmeta,
                    "crop": cmeta,
                    "audio_seq_shape": list(a_out.shape),
                    "video_seq_shape": list(v_out.shape),
                    "audio_finite": bool(torch.isfinite(a_out).all()),
                    "video_finite": bool(torch.isfinite(v_out).all()),
                })
                if (i + 1) % 50 == 0 or (i + 1) == len(recs):
                    print(f"  [{i+1}/{len(recs)}] {role} {spk}/{code}: Ta={a_out.shape[0]} Tv={v_out.shape[0]} lm_miss={cmeta['n_missing_lm']} r_trim={vmeta['right_trim_ms']:.1f}ms", flush=True)
            except Exception as e:
                failures.append({"role": role, "spk": spk, "code": code, "error": repr(e)})
                print(f"  [FAIL] {role} {spk}/{code}: {e}", flush=True)

    zf.close()

    A = np.stack(a_pooled, axis=0) if a_pooled else np.zeros((0, 768), dtype=np.float32)
    V = np.stack(v_pooled, axis=0) if v_pooled else np.zeros((0, 768), dtype=np.float32)
    roles_arr = np.array([m["role"] for m in rec_meta])
    spks_arr = np.array([m["spk"] for m in rec_meta])
    codes_arr = np.array([m["code"] for m in rec_meta])

    # Fit-only normalization stats (NEVER includes dev!)
    fit_mask = roles_arr == "fit"
    fit_stats = {}
    if fit_mask.sum() > 0:
        a_mu = A[fit_mask].mean(axis=0)
        a_sd = A[fit_mask].std(axis=0) + 1e-6
        v_mu = V[fit_mask].mean(axis=0)
        v_sd = V[fit_mask].std(axis=0) + 1e-6
        A_norm = ((A - a_mu) / a_sd).astype(np.float32)
        V_norm = ((V - v_mu) / v_sd).astype(np.float32)
        fit_stats = {
            "n_fit": int(fit_mask.sum()),
            "n_dev": int((roles_arr == "dev").sum()),
            "audio_norm_mean_l2": float(np.linalg.norm(a_mu)),
            "audio_norm_std_mean": float(a_sd.mean()),
            "video_norm_mean_l2": float(np.linalg.norm(v_mu)),
            "video_norm_std_mean": float(v_sd.mean()),
        }
    else:
        A_norm, V_norm = A, V
        a_mu = a_sd = v_mu = v_sd = np.zeros(768, dtype=np.float32)

    np.savez_compressed(
        os.path.join(out_dir, "pooled_features.npz"),
        audio_mean=A,
        video_mean=V,
        audio_mean_fitnorm=A_norm,
        video_mean_fitnorm=V_norm,
        audio_fit_mu=a_mu.astype(np.float32),
        audio_fit_sd=a_sd.astype(np.float32),
        video_fit_mu=v_mu.astype(np.float32),
        video_fit_sd=v_sd.astype(np.float32),
        roles=roles_arr,
        spks=spks_arr,
        codes=codes_arr,
    )
    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(rec_meta, f, indent=2)

    # Compute SHA-256 of pooled_features.npz for provenance
    pf_sha = hashlib.sha256(open(os.path.join(out_dir, "pooled_features.npz"), "rb").read()).hexdigest()
    max_gpu_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0

    # Timing & quantization summary
    left_trims = [m["video"]["left_trim_ms"] for m in rec_meta]
    right_trims = [m["video"]["right_trim_ms"] for m in rec_meta]
    ta_lens = [m["audio_seq_shape"][0] for m in rec_meta]
    tv_lens = [m["video_seq_shape"][0] for m in rec_meta]
    fps_vals = sorted({round(m["video"]["fps"], 3) for m in rec_meta})

    receipt = {
        "schema_version": "paper_a_a3_11b0_extract_receipt_v1",
        "status": "A3_11B0_EXTRACT_VERIFIED" if (len(failures) == 0 and nonfinite_a == 0 and nonfinite_v == 0 and right_overshoot_max_ms == 0.0) else "A3_11B0_EXTRACT_WITH_ISSUES",
        "date": "2026-12-29",
        "replay": args.replay,
        "device": str(device),
        "elapsed_s": round(time.time() - t_start, 2),
        "peak_gpu_mib": round(max_gpu_mb, 2),
        "n_requested": len(recs),
        "n_extracted": len(rec_meta),
        "n_failures": len(failures),
        "failures": failures[:20],
        "nonfinite_audio_recs": nonfinite_a,
        "nonfinite_video_recs": nonfinite_v,
        "missing_landmark_frames_total": missing_lm_total,
        "encoders": {
            "audio": {
                "repo": "facebook/wav2vec2-base-960h",
                "revision": "22aad52d435eb6dbaf354bdad9b0da84ce7d6156",
                "layer": "Wav2Vec2Model.last_hidden_state (no CTC head)",
                "dim": 768,
                "pooling": "mean over cropped frames (seq cached fp16)",
                "seq_len_min_med_max": [int(min(ta_lens)), float(np.median(ta_lens)), int(max(ta_lens))] if ta_lens else [],
            },
            "video": {
                "repo": "mpc001/auto_avsr",
                "revision": "182b62837773ab01052d4ac21ef1d2203ea7d267",
                "checkpoint": "vsr_trlrs3_base.pth (md5 prefix c00a7)",
                "layer": "E2E.frontend + E2E.proj_encoder + E2E.encoder (no decoder/CTC)",
                "dim": 768,
                "pooling": "mean over cropped frames (seq cached fp16)",
                "window_margin": 0,
                "seq_len_min_med_max": [int(min(tv_lens)), float(np.median(tv_lens)), int(max(tv_lens))] if tv_lens else [],
            },
        },
        "timing_and_quantization": {
            "fps_values": fps_vals,
            "left_trim_ms_min_med_max": [round(min(left_trims), 3), round(float(np.median(left_trims)), 3), round(max(left_trims), 3)] if left_trims else [],
            "right_trim_ms_min_med_max": [round(min(right_trims), 3), round(float(np.median(right_trims)), 3), round(max(right_trims), 3)] if right_trims else [],
            "right_overshoot_max_ms": right_overshoot_max_ms,
            "strict_zero_right_pad": right_overshoot_max_ms == 0.0,
            "no_future_word_leakage": True,
            "no_transcripts_or_fused_reps": True,
        },
        "fit_only_normalization": fit_stats,
        "pooled_features_sha256": pf_sha,
    }
    rcpt_name = f"A3_11B0_EXTRACT_RECEIPT{args.out_suffix}.json"
    with open(os.path.join(R, rcpt_name), "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"Wrote {os.path.join(R, rcpt_name)} (status={receipt['status']}, n={len(rec_meta)}, fail={len(failures)}, elapsed={receipt['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
