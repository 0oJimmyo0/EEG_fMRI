"""A3-11B5A Step 6 — Extract frozen features for union of verified feasible 20-fit inventories + unchanged dev.

Fixed B3 representation (NO reselection):
  - Audio: wav2vec2-base-960h real_pre200ms, exact col_end cutoff (zero future samples),
           mean(L6..L9), 4bin (3072-d), official Wav2Vec2FeatureExtractor norm, sil/sp excluded.
  - Video: auto_avsr vsr_trlrs3_base.pth strict [cmd_start, col_end], zero right-pad,
           window_margin=0, causal-hold landmarks, mean-pooled (768-d), sil/sp excluded.

Reuses verified B4 cached vectors (which include B2/B3 pilot vectors) for any matching recording key;
extracts ONLY new fit recordings once and caches privately under acmmm-data/paper_a-a3_11b5a/features/.
Preserves zero evaluation speaker access.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import zipfile

import numpy as np
import torch
import torchaudio
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
if P not in sys.path:
    sys.path.insert(0, P)

import a3_11b0_extract as b0ext
import a3_11b2_extract_and_audit as b2ext

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B0 = os.path.join(DATA, "paper_a-a3_11b0")
B4 = os.path.join(DATA, "paper_a-a3_11b4")
B5A = os.path.join(DATA, "paper_a-a3_11b5a")
FEAT_B5A = os.path.join(B5A, "features")
MAN_PATH = os.path.join(B5A, "nested_inventories_20fit_v1.json")
ALIGN_ZIP = os.path.join(DATA, "paper_a-a3_11a", "raw_meta", "alignments.zip")

GRID_SR = 25000
TARGET_SR = 16000


def media_root_for(spk: str) -> str:
    return B0 if os.path.isdir(os.path.join(B0, "video", spk)) else B5A


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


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
    os.makedirs(FEAT_B5A, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    man = json.load(open(MAN_PATH))
    m2a = man["media_to_align_map_23"]
    eval10 = set(man["sealed_eval_speakers"])
    recs_dict = man["recordings"]

    all_keys = sorted(
        recs_dict.keys(),
        key=lambda k: (0 if recs_dict[k]["role"] == "fit" else 1, int(recs_dict[k]["spk"][1:]), recs_dict[k]["code"]),
    )
    # Hard safety check: zero sealed eval speakers
    for k in all_keys:
        assert recs_dict[k]["spk"] not in eval10, f"Sealed eval speaker leaked into manifest: {k}"
        assert recs_dict[k]["role"] in ("fit", "dev")
    n_total = len(all_keys)
    n_fit = sum(1 for k in all_keys if recs_dict[k]["role"] == "fit")
    n_dev = sum(1 for k in all_keys if recs_dict[k]["role"] == "dev")

    # Reuse exact cached B4 features (which already include B2/B3 pilot features)
    fb4 = np.load(os.path.join(B4, "features", "b4_all_features_private.npz"), allow_pickle=False)
    b4_idx = {f"{str(s)}/{str(c)}": i for i, (s, c) in enumerate(zip(fb4["spks"], fb4["codes"]))}

    A_all = np.zeros((n_total, 3072), dtype=np.float32)
    V_all = np.zeros((n_total, 768), dtype=np.float32)
    roles_arr = np.array([recs_dict[k]["role"] for k in all_keys])
    spks_arr = np.array([recs_dict[k]["spk"] for k in all_keys])
    codes_arr = np.array([recs_dict[k]["code"] for k in all_keys])
    source_arr = np.empty(n_total, dtype="U16")

    to_extract = []
    n_reused = 0
    for i, k in enumerate(all_keys):
        if k in b4_idx:
            ci = b4_idx[k]
            A_all[i] = fb4["audio_4bin"][ci]
            V_all[i] = fb4["video_mean"][ci]
            source_arr[i] = "reused_b4"
            n_reused += 1
        else:
            source_arr[i] = "extracted_b5a"
            to_extract.append((i, k))

    print(
        f"A3-11B5A extract: total={n_total} (fit={n_fit}, dev={n_dev}), reused_b4={n_reused}, "
        f"to_extract={len(to_extract)}, replay={args.replay}, device={device}",
        flush=True,
    )

    out_npz = os.path.join(FEAT_B5A, "b5a_all_features_private.npz")
    if args.replay:
        step = max(1, len(to_extract) // 12)
        run_list = to_extract[::step][:12]
        assert len(run_list) >= 1, "No newly extracted recordings to replay"
    else:
        run_list = to_extract

    # Index alignments.zip for our 23 allowlisted align speakers ONLY
    allowed_align = set(m2a.values())
    zf = zipfile.ZipFile(ALIGN_ZIP, "r")
    amap = {
        (next(p for p in m.filename.split("/") if p.startswith("s") and p[1:].isdigit()), os.path.splitext(os.path.basename(m.filename))[0]): m
        for m in zf.infolist()
        if not m.is_dir() and "__MACOSX" not in m.filename and m.filename.endswith(".align")
        and next((p for p in m.filename.split("/") if p.startswith("s") and p[1:].isdigit()), None) in allowed_align
    }

    fe = Wav2Vec2FeatureExtractor.from_pretrained(b0ext.W2V_DIR, local_files_only=True)
    w2v = Wav2Vec2Model.from_pretrained(b0ext.W2V_DIR, local_files_only=True).eval().to(device)
    for p in w2v.parameters():
        p.requires_grad_(False)
    v_front, v_proj, v_enc = b0ext.load_auto_avsr_encoder(device)
    det, vp = b0ext.make_mouth_cropper()

    failures = []
    missing_lm_total = 0
    max_overshoot = 0.0
    nonfinite_a = 0
    nonfinite_v = 0
    pre_ms_list = []
    clip_list = []
    n_pre_short = 0

    with torch.no_grad():
        for step_i, (i, k) in enumerate(run_list):
            spk = recs_dict[k]["spk"]
            code = recs_dict[k]["code"]
            root = media_root_for(spk)
            try:
                ab = b2ext.parse_align_fixed(zf, amap, m2a[spk], code)
                apath = os.path.join(root, "audio", spk, f"{code}.wav")
                wav, sr = torchaudio.load(apath)
                if wav.shape[0] > 1:
                    wav = wav.mean(dim=0, keepdim=True)
                assert sr == GRID_SR, f"Unexpected sr={sr} for {k}"
                n_s = int(wav.shape[1])
                s0 = max(0, min(ab["cmd_start_sample"], n_s))
                s1 = max(s0, min(ab["col_end_sample"], n_s))
                p200 = max(0, s0 - 5000)
                pre_ms = (s0 - p200) / GRID_SR * 1000.0
                pre_ms_list.append(pre_ms)
                if pre_ms < 200.0 - 1e-6:
                    n_pre_short += 1
                clip_list.append(float(np.mean(np.abs(wav.numpy()) >= 0.999)))

                crop_16k = torchaudio.functional.resample(wav[:, p200:s1].contiguous(), GRID_SR, TARGET_SR).squeeze(0).numpy().astype(np.float32)
                x_fe = fe(crop_16k, sampling_rate=TARGET_SR, return_tensors="pt").input_values.to(device)
                hs = w2v(x_fe, output_hidden_states=True).hidden_states
                m69 = torch.stack([hs[j] for j in (6, 7, 8, 9)], dim=0).mean(dim=0).squeeze(0).cpu().numpy()
                a_vec = b2ext.pool_nbins(m69, 4)

                vpath = os.path.join(root, "video", spk, f"{code}.mpg")
                frames_rgb, vmeta = b0ext.load_video_frames_strict(vpath, ab["cmd_start_s"], ab["col_end_s"])
                v_tensor, cmeta = b0ext.crop_mouth_isolated(frames_rgb, det, vp)
                vx = v_front(v_tensor.unsqueeze(0).to(device))
                vx = v_proj(vx)
                vo, _ = v_enc(vx, None)
                v_vec = vo.squeeze(0).cpu().numpy().mean(axis=0).astype(np.float32)

                if not np.isfinite(a_vec).all():
                    nonfinite_a += 1
                if not np.isfinite(v_vec).all():
                    nonfinite_v += 1
                missing_lm_total += cmeta["n_missing_lm"]
                max_overshoot = max(max_overshoot, vmeta["right_overshoot_ms"])
                A_all[i] = a_vec
                V_all[i] = v_vec
            except Exception as e:
                failures.append({"key": k, "error": repr(e)})
                print(f"  [FAIL] {k}: {e}", flush=True)

            if (step_i + 1) % 500 == 0 or (step_i + 1) == len(run_list):
                print(f"  [{step_i+1}/{len(run_list)}] {k} (elapsed={time.time()-t0:.1f}s)", flush=True)

    zf.close()

    if args.replay:
        full = np.load(out_npz, allow_pickle=False)
        idxs = [i for i, _ in run_list]
        da = float(np.max(np.abs(full["audio_4bin"][idxs] - A_all[idxs])))
        dv = float(np.max(np.abs(full["video_mean"][idxs] - V_all[idxs])))
        rcpt = {
            "schema_version": "paper_a_a3_11b5a_extract_replay_receipt_v1",
            "status": "A3_11B5A_EXTRACT_REPLAY_EXACT" if (da == 0.0 and dv == 0.0 and len(failures) == 0) else "A3_11B5A_EXTRACT_REPLAY_DRIFT",
            "n_replayed": len(run_list),
            "replayed_keys": [k for _, k in run_list],
            "n_failures": len(failures),
            "max_abs_diff_audio": da,
            "max_abs_diff_video": dv,
        }
        out_r = os.path.join(R, "A3_11B5A_EXTRACT_REPLAY_RECEIPT.json")
        with open(out_r, "w") as f:
            json.dump(rcpt, f, indent=2, sort_keys=True)
        print(f"B5A EXTRACT REPLAY status={rcpt['status']} max_diff_a={da:.3e} max_diff_v={dv:.3e}")
        return

    np.savez_compressed(
        out_npz,
        audio_4bin=A_all,
        video_mean=V_all,
        roles=roles_arr,
        spks=spks_arr,
        codes=codes_arr,
        sources=source_arr,
    )
    receipt = {
        "schema_version": "paper_a_a3_11b5a_extract_receipt_v1",
        "status": "A3_11B5A_EXTRACT_VERIFIED" if (len(failures) == 0 and nonfinite_a == 0 and nonfinite_v == 0 and max_overshoot == 0.0) else "A3_11B5A_EXTRACT_WITH_ISSUES",
        "date": "2026-12-29",
        "device": str(device),
        "elapsed_s": round(time.time() - t0, 2),
        "peak_gpu_mib": round(float(torch.cuda.max_memory_allocated() / (1024 ** 2)), 2) if torch.cuda.is_available() else 0.0,
        "n_total": n_total,
        "n_fit": n_fit,
        "n_dev": n_dev,
        "n_reused_from_b4": n_reused,
        "n_newly_extracted": len(to_extract),
        "n_failures": len(failures),
        "failures": failures[:20],
        "nonfinite_audio": nonfinite_a,
        "nonfinite_video": nonfinite_v,
        "missing_landmark_frames_total": missing_lm_total,
        "max_right_overshoot_ms": max_overshoot,
        "actual_pre200_ms_mean": float(np.mean(pre_ms_list)) if pre_ms_list else 0.0,
        "actual_pre200_ms_min": float(min(pre_ms_list)) if pre_ms_list else 0.0,
        "n_pre_short_under_200ms": n_pre_short,
        "max_clip_frac": float(max(clip_list)) if clip_list else 0.0,
        "features_sha256": sha256_file(out_npz),
        "features_size_mib": round(os.path.getsize(out_npz) / (1024 ** 2), 2),
    }
    out_rcpt = os.path.join(R, "A3_11B5A_EXTRACT_RECEIPT.json")
    with open(out_rcpt, "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"Wrote {out_rcpt} (status={receipt['status']}, elapsed={receipt['elapsed_s']}s, fail={len(failures)})")


if __name__ == "__main__":
    main()
