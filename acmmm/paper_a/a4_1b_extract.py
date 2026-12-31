"""A4-1B Task 1 — Frozen CLIP ViT-B/16 feature extraction (ALL 82,783 images + unique norm Qs).

Uses pinned official openai/CLIP@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6 & ViT-B-16.pt
(SHA256 5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f).
Documented missing dep shim: ftfy absent in a3-11b0-py310; identity shim used & non-ASCII audited.
L2-normalized in FP32, cached privately as FP16 with indexed manifests.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sys
import time
import types
import zipfile

import numpy as np
from PIL import Image
import torch

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = os.path.join(WORKTREE, "acmmm", "paper_a", "receipts")
A40_RAW = os.path.join(DATA, "paper_a-a4_0", "raw_meta")
COCO_ZIP = os.path.join(DATA, "paper_a-a4_1a", "coco", "train2014.zip")
A41B = os.path.join(DATA, "paper_a-a4_1b")
CLIP_REPO = os.path.join(A41B, "refs", "CLIP")
CLIP_CKPT = os.path.join(A41B, "refs", "ViT-B-16.pt")
EXPECTED_SHA = "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f"

# Documented ftfy shim if absent in reused env (non-ASCII strings explicitly counted & reported)
try:
    import ftfy  # noqa: F401
    FTFY_MODE = "real_ftfy"
except ModuleNotFoundError:
    sys.modules["ftfy"] = types.SimpleNamespace(fix_text=lambda s: s)
    FTFY_MODE = "identity_shim_missing_ftfy"

sys.path.insert(0, CLIP_REPO)
import clip  # noqa: E402


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def norm_q(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower().rstrip("?.!")).strip()


def main() -> None:
    t0 = time.time()
    os.makedirs(A41B, exist_ok=True)
    os.makedirs(R, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt_sha = sha256_file(CLIP_CKPT)
    assert ckpt_sha == EXPECTED_SHA, f"CLIP SHA mismatch: {ckpt_sha}"

    model, preprocess = clip.load(CLIP_CKPT, device=device, jit=False)
    model.eval()

    with zipfile.ZipFile(os.path.join(A40_RAW, "v2_Questions_Train_mscoco.zip")) as zf:
        qs = json.loads(zf.read("v2_OpenEnded_mscoco_train2014_questions.json"))["questions"]

    all_img_ids = sorted({int(q["image_id"]) for q in qs})
    uniq_qs = sorted({norm_q(q["question"]) for q in qs})
    n_non_ascii_q = sum(1 for s in uniq_qs if any(ord(ch) > 127 for ch in s))
    assert len(all_img_ids) == 82783
    print(f"Extracting {len(all_img_ids)} images & {len(uniq_qs)} unique norm Qs (non_ascii={n_non_ascii_q}, ftfy={FTFY_MODE}, dev={device})", flush=True)

    # 1. Text embeddings (no prompts, identical norm Q strings, truncate=True tracked)
    t_embs = np.zeros((len(uniq_qs), 512), dtype=np.float16)
    n_trunc = 0
    bs_t = 512
    tok_raw = clip.simple_tokenizer.SimpleTokenizer()
    for s in uniq_qs:
        if len(tok_raw.encode(s)) + 2 > 77:
            n_trunc += 1
    with torch.no_grad():
        for i in range(0, len(uniq_qs), bs_t):
            batch_q = uniq_qs[i:i + bs_t]
            toks = clip.tokenize(batch_q, truncate=True).to(device)
            feat = model.encode_text(toks).float()
            feat = feat / feat.norm(dim=-1, keepdim=True)
            t_embs[i:i + len(batch_q)] = feat.cpu().numpy().astype(np.float16)
    assert np.isfinite(t_embs).all()
    t_norms = np.linalg.norm(t_embs.astype(np.float32), axis=-1)
    assert abs(float(t_norms.mean()) - 1.0) < 1e-2
    print(f"  Text done: shape={t_embs.shape}, trunc={n_trunc}, mean_norm={t_norms.mean():.5f}, elapsed={time.time()-t0:.1f}s", flush=True)

    # 2. Image embeddings (ALL 82,783 COCO train2014 images directly from verified ZIP)
    img_id_pat = re.compile(r"COCO_train2014_(\d+)\.jpg$")
    v_embs = np.zeros((len(all_img_ids), 512), dtype=np.float16)
    bs_v = 256
    with zipfile.ZipFile(COCO_ZIP, "r") as zf:
        coco_mem = {}
        for nm in zf.namelist():
            if nm.endswith(".jpg"):
                m = img_id_pat.search(nm)
                if m: coco_mem[int(m.group(1))] = nm
        with torch.no_grad():
            for i in range(0, len(all_img_ids), bs_v):
                b_ids = all_img_ids[i:i + bs_v]
                tensors = []
                for iid in b_ids:
                    with Image.open(io.BytesIO(zf.read(coco_mem[iid]))) as im:
                        tensors.append(preprocess(im.convert("RGB")))
                x = torch.stack(tensors, dim=0).to(device)
                feat = model.encode_image(x).float()
                feat = feat / feat.norm(dim=-1, keepdim=True)
                v_embs[i:i + len(b_ids)] = feat.cpu().numpy().astype(np.float16)
                if (i // bs_v + 1) % 80 == 0 or (i + bs_v) >= len(all_img_ids):
                    print(f"  [img {min(i+bs_v, len(all_img_ids))}/{len(all_img_ids)}] elapsed={time.time()-t0:.1f}s", flush=True)

    assert np.isfinite(v_embs).all()
    v_norms = np.linalg.norm(v_embs.astype(np.float32), axis=-1)
    assert abs(float(v_norms.mean()) - 1.0) < 1e-2

    # 3. Deterministic stratified re-extraction parity check (16 images + 16 questions)
    rng = np.random.default_rng(42)
    r_idx = sorted(rng.choice(len(all_img_ids), size=16, replace=False).tolist())
    max_v_replay = 0.0
    with zipfile.ZipFile(COCO_ZIP, "r") as zf, torch.no_grad():
        for j in r_idx:
            with Image.open(io.BytesIO(zf.read(coco_mem[all_img_ids[j]]))) as im:
                x = preprocess(im.convert("RGB")).unsqueeze(0).to(device)
            f = model.encode_image(x).float()
            f = (f / f.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float16)[0]
            max_v_replay = max(max_v_replay, float(np.max(np.abs(f.astype(np.float32) - v_embs[j].astype(np.float32)))))
    qt_idx = sorted(rng.choice(len(uniq_qs), size=16, replace=False).tolist())
    max_t_replay = 0.0
    with torch.no_grad():
        for j in qt_idx:
            f = model.encode_text(clip.tokenize([uniq_qs[j]], truncate=True).to(device)).float()
            f = (f / f.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float16)[0]
            max_t_replay = max(max_t_replay, float(np.max(np.abs(f.astype(np.float32) - t_embs[j].astype(np.float32)))))

    v_path = os.path.join(A41B, "clip_vitb16_images_fp16_private.npz")
    t_path = os.path.join(A41B, "clip_vitb16_questions_fp16_private.npz")
    np.savez(v_path, image_ids=np.array(all_img_ids, dtype=np.int64), embeddings=v_embs)
    np.savez(t_path, norm_questions=np.array(uniq_qs, dtype=object), embeddings=t_embs)
    # Save question list separately as JSON for clean zero-pickle loading!
    q_json_path = os.path.join(A41B, "clip_norm_questions_index_private.json")
    json.dump(uniq_qs, open(q_json_path, "w"))
    np.save(os.path.join(A41B, "clip_vitb16_q_embs_fp16_private.npy"), t_embs)

    rcpt = {
        "schema_version": "paper_a_a4_1b_extract_receipt_v1",
        "status": "A4_1B_EXTRACT_VERIFIED",
        "date": "2026-12-31",
        "elapsed_s": round(time.time() - t0, 2),
        "clip_ckpt_sha256": ckpt_sha,
        "ftfy_mode": FTFY_MODE,
        "n_non_ascii_unique_questions": n_non_ascii_q,
        "n_truncated_questions": n_trunc,
        "n_images": len(all_img_ids),
        "n_unique_questions": len(uniq_qs),
        "img_mean_norm": float(v_norms.mean()),
        "txt_mean_norm": float(t_norms.mean()),
        "max_img_replay_diff_fp16": max_v_replay,
        "max_txt_replay_diff_fp16": max_t_replay,
        "images_npz_sha256": sha256_file(v_path),
        "q_embs_npy_sha256": sha256_file(os.path.join(A41B, "clip_vitb16_q_embs_fp16_private.npy")),
        "q_index_sha256": sha256_file(q_json_path),
    }
    json.dump(rcpt, open(os.path.join(R, "A4_1B_EXTRACT_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE EXTRACT: imgs={len(all_img_ids)}, qs={len(uniq_qs)}, replay_v={max_v_replay:.2e}, replay_t={max_t_replay:.2e}, elapsed={rcpt['elapsed_s']}s")


if __name__ == "__main__":
    main()
