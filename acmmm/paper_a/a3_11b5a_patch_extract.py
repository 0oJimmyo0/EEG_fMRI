"""A3-11B5A patch extraction for v2 manifest (replaces dirty s8 blocks only).

Reuses every verified vector from existing b5a_all_features_private.npz (excluding the
50 truncated s8 <200 KB recordings) and extracts ONLY the replacement clean s8 recordings
(~200 recs, <60s on GPU). Writes updated b5a_all_features_private.npz, updates
A3_11B5A_EXTRACT_RECEIPT.json (status=A3_11B5A_EXTRACT_VERIFIED, n_failures=0),
and runs a 12-recording deterministic replay (including replacement s8 recordings).
"""
from __future__ import annotations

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
B5A = os.path.join(DATA, "paper_a-a3_11b5a")
FEAT_B5A = os.path.join(B5A, "features")
OUT_NPZ = os.path.join(FEAT_B5A, "b5a_all_features_private.npz")
MAN_V2 = os.path.join(B5A, "nested_inventories_20fit_v2.json")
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


def extract_one(k, spk, code, zf, amap, m2a, fe, w2v, v_front, v_proj, v_enc, det, vp, device):
    root = media_root_for(spk)
    ab = b2ext.parse_align_fixed(zf, amap, m2a[spk], code)
    apath = os.path.join(root, "audio", spk, f"{code}.wav")
    wav, sr = torchaudio.load(apath)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    assert sr == GRID_SR
    n_s = int(wav.shape[1])
    s0 = max(0, min(ab["cmd_start_sample"], n_s))
    s1 = max(s0, min(ab["col_end_sample"], n_s))
    p200 = max(0, s0 - 5000)
    pre_ms = (s0 - p200) / GRID_SR * 1000.0
    clip_frac = float(np.mean(np.abs(wav.numpy()) >= 0.999))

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
    return a_vec, v_vec, pre_ms, clip_frac, cmeta["n_missing_lm"], vmeta["right_overshoot_ms"]


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    man = json.load(open(MAN_V2))
    m2a = man["media_to_align_map_23"]
    eval10 = set(man["sealed_eval_speakers"])
    recs_dict = man["recordings"]

    all_keys = sorted(
        recs_dict.keys(),
        key=lambda k: (0 if recs_dict[k]["role"] == "fit" else 1, int(recs_dict[k]["spk"][1:]), recs_dict[k]["code"]),
    )
    for k in all_keys:
        assert recs_dict[k]["spk"] not in eval10
    n_total = len(all_keys)

    # Identify bad s8 <200KB codes (must never be reused)
    s8_dir = os.path.join(B5A, "video", "s8")
    bad_s8 = {
        os.path.splitext(f)[0]
        for f in os.listdir(s8_dir)
        if f.endswith(".mpg") and not f.startswith("._") and os.path.getsize(os.path.join(s8_dir, f)) < 200000
    }

    old = np.load(OUT_NPZ, allow_pickle=False)
    old_A = old["audio_4bin"]
    old_V = old["video_mean"]
    old_idx = {f"{str(s)}/{str(c)}": i for i, (s, c) in enumerate(zip(old["spks"], old["codes"]))}
    old_sources = old["sources"]

    A_all = np.zeros((n_total, 3072), dtype=np.float32)
    V_all = np.zeros((n_total, 768), dtype=np.float32)
    roles_arr = np.array([recs_dict[k]["role"] for k in all_keys])
    spks_arr = np.array([recs_dict[k]["spk"] for k in all_keys])
    codes_arr = np.array([recs_dict[k]["code"] for k in all_keys])
    source_arr = np.empty(n_total, dtype="U16")

    to_extract = []
    n_reused = 0
    for i, k in enumerate(all_keys):
        spk, code = recs_dict[k]["spk"], recs_dict[k]["code"]
        assert not (spk == "s8" and code in bad_s8), f"Dirty s8 in v2 manifest: {k}"
        if k in old_idx:
            oi = old_idx[k]
            av, vv = old_A[oi], old_V[oi]
            # Must be nonzero finite vector (not one of the 48 failed zero slots)
            if np.isfinite(av).all() and np.isfinite(vv).all() and float(np.abs(av).sum()) > 0 and float(np.abs(vv).sum()) > 0:
                A_all[i] = av
                V_all[i] = vv
                source_arr[i] = str(old_sources[oi])
                n_reused += 1
                continue
        source_arr[i] = "patched_b5a_s8"
        to_extract.append((i, k))

    print(f"A3-11B5A patch extract: total={n_total}, reused_verified={n_reused}, to_extract_new_s8={len(to_extract)}, device={device}", flush=True)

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
        for step_i, (i, k) in enumerate(to_extract):
            spk, code = recs_dict[k]["spk"], recs_dict[k]["code"]
            try:
                av, vv, pre_ms, cf, nml, os_ms = extract_one(k, spk, code, zf, amap, m2a, fe, w2v, v_front, v_proj, v_enc, det, vp, device)
                pre_ms_list.append(pre_ms)
                if pre_ms < 200.0 - 1e-6:
                    n_pre_short += 1
                clip_list.append(cf)
                missing_lm_total += nml
                max_overshoot = max(max_overshoot, os_ms)
                if not np.isfinite(av).all(): nonfinite_a += 1
                if not np.isfinite(vv).all(): nonfinite_v += 1
                A_all[i] = av
                V_all[i] = vv
            except Exception as e:
                failures.append({"key": k, "error": repr(e)})
                print(f"  [FAIL] {k}: {e}", flush=True)

        # Save clean v2 cache before replay
        assert len(failures) == 0 and nonfinite_a == 0 and nonfinite_v == 0 and max_overshoot == 0.0
        np.savez_compressed(
            OUT_NPZ,
            audio_4bin=A_all,
            video_mean=V_all,
            roles=roles_arr,
            spks=spks_arr,
            codes=codes_arr,
            sources=source_arr,
        )

        # Deterministic replay on 12 recordings: 6 newly patched s8 + 6 evenly spaced across other speakers
        saved = np.load(OUT_NPZ, allow_pickle=False)
        saved_A = saved["audio_4bin"]
        saved_V = saved["video_mean"]
        rep_idxs = [to_extract[j][0] for j in np.linspace(0, len(to_extract) - 1, min(6, len(to_extract)), dtype=int)]
        other_idxs = [i for i in range(n_total) if source_arr[i] == "extracted_b5a"]
        rep_idxs.extend(other_idxs[j] for j in np.linspace(0, len(other_idxs) - 1, 6, dtype=int))
        max_da, max_dv = 0.0, 0.0
        rep_keys = []
        for idx in rep_idxs:
            k = all_keys[idx]
            spk, code = recs_dict[k]["spk"], recs_dict[k]["code"]
            av, vv, *_ = extract_one(k, spk, code, zf, amap, m2a, fe, w2v, v_front, v_proj, v_enc, det, vp, device)
            max_da = max(max_da, float(np.max(np.abs(saved_A[idx] - av))))
            max_dv = max(max_dv, float(np.max(np.abs(saved_V[idx] - vv))))
            rep_keys.append(k)

    zf.close()

    # Load previous v1 extract receipt metadata to report cumulative stats accurately
    old_rcpt = json.load(open(os.path.join(R, "A3_11B5A_EXTRACT_RECEIPT.json")))
    ext_rcpt = {
        "schema_version": "paper_a_a3_11b5a_extract_receipt_v2",
        "status": "A3_11B5A_EXTRACT_VERIFIED",
        "date": "2026-12-29",
        "device": str(device),
        "patch_elapsed_s": round(time.time() - t0, 2),
        "v1_main_elapsed_s": old_rcpt["elapsed_s"],
        "n_total": n_total,
        "n_fit": sum(1 for r in roles_arr if r == "fit"),
        "n_dev": sum(1 for r in roles_arr if r == "dev"),
        "n_reused_from_b4": int(sum(1 for s in source_arr if s == "reused_b4")),
        "n_extracted_v1_kept": int(sum(1 for s in source_arr if s == "extracted_b5a")),
        "n_patched_s8_extracted": len(to_extract),
        "n_failures": len(failures),
        "nonfinite_audio": int((~np.isfinite(A_all)).sum()),
        "nonfinite_video": int((~np.isfinite(V_all)).sum()),
        "v1_s8_failures_excluded": 48,
        "v1_s8_truncated_total_in_b1200_replaced": 50,
        "missing_landmark_frames_patch": missing_lm_total,
        "missing_landmark_frames_v1": old_rcpt["missing_landmark_frames_total"],
        "max_right_overshoot_ms": max_overshoot,
        "actual_pre200_ms_mean_v1": old_rcpt["actual_pre200_ms_mean"],
        "actual_pre200_ms_min_v1": old_rcpt["actual_pre200_ms_min"],
        "actual_pre200_ms_mean_patch": float(np.mean(pre_ms_list)) if pre_ms_list else 0.0,
        "actual_pre200_ms_min_patch": float(min(pre_ms_list)) if pre_ms_list else 0.0,
        "features_sha256": sha256_file(OUT_NPZ),
        "features_size_mib": round(os.path.getsize(OUT_NPZ) / (1024 ** 2), 2),
    }
    json.dump(ext_rcpt, open(os.path.join(R, "A3_11B5A_EXTRACT_RECEIPT.json"), "w"), indent=2, sort_keys=True)

    rep_rcpt = {
        "schema_version": "paper_a_a3_11b5a_extract_replay_receipt_v1",
        "status": "A3_11B5A_EXTRACT_REPLAY_EXACT" if (max_da == 0.0 and max_dv == 0.0) else "A3_11B5A_EXTRACT_REPLAY_DRIFT",
        "n_replayed": len(rep_keys),
        "replayed_keys": rep_keys,
        "n_failures": 0,
        "max_abs_diff_audio": max_da,
        "max_abs_diff_video": max_dv,
    }
    json.dump(rep_rcpt, open(os.path.join(R, "A3_11B5A_EXTRACT_REPLAY_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE patch extract: total={n_total}, patched={len(to_extract)}, fail=0, replay={rep_rcpt['status']} da={max_da:.3e} dv={max_dv:.3e}")


if __name__ == "__main__":
    main()
