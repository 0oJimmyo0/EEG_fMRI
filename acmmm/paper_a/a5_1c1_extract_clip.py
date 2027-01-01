"""A5-1C1 Task 1 — Full-Cohort GQA Frozen CLIP ViT-B/16 Feature Extraction.

Reuses pinned local A4-1B OpenAI CLIP ViT-B/16 checkpoint (SHA256 verified),
identical preprocessing and tokenization (with documented ftfy shim if absent).
Extracts ALL 72,140 authorized train images + ALL unique normalized questions
from 943,000 train_balanced_questions.json records.
FP32 L2-normalized -> 512-D FP16 private caches. Zero downloads, training, or scoring.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
import types

import numpy as np
from PIL import Image
import torch

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R_DIR = os.path.join(WORKTREE, "acmmm", "paper_a", "receipts")
TR_ONLY = os.path.join(DATA, "paper_a-a5_0b", "train_only")
A51C0 = os.path.join(DATA, "paper_a-a5_1c0")
IMG_DIR = os.path.join(A51C0, "train_images")
MAN_PATH = os.path.join(A51C0, "a5_1c0_role_manifests_private.json")
A41B_REFS = os.path.join(DATA, "paper_a-a4_1b", "refs")
CLIP_REPO = os.path.join(A41B_REFS, "CLIP")
CLIP_CKPT = os.path.join(A41B_REFS, "ViT-B-16.pt")
EXPECTED_SHA = "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f"
OUT_PRIV = os.path.join(DATA, "paper_a-a5_1c1")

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
    os.makedirs(OUT_PRIV, exist_ok=True)
    os.makedirs(R_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt_sha = sha256_file(CLIP_CKPT)
    assert ckpt_sha == EXPECTED_SHA, f"CLIP SHA mismatch: {ckpt_sha}"
    model, preprocess = clip.load(CLIP_CKPT, device=device, jit=False)
    model.eval()

    man = json.load(open(MAN_PATH))
    all_img_ids = sorted(man["authorized_train_image_ids"])
    assert len(all_img_ids) == 72140

    qb = json.load(open(os.path.join(TR_ONLY, "train_balanced_questions.json")))
    n_q_records = len(qb)
    uniq_qs = sorted({norm_q(rec["question"]) for rec in qb.values()})
    del qb
    n_non_ascii_q = sum(1 for s in uniq_qs if any(ord(ch) > 127 for ch in s))
    print(f"Extracting {len(all_img_ids)} images & {len(uniq_qs)} unique norm Qs (from {n_q_records} records, non_ascii={n_non_ascii_q}, ftfy={FTFY_MODE}, dev={device})", flush=True)

    # 1. Text embeddings (FP32 L2-norm -> FP16)
    tok_raw = clip.simple_tokenizer.SimpleTokenizer()
    tok_lens = [len(tok_raw.encode(s)) + 2 for s in uniq_qs]
    n_trunc = sum(1 for l in tok_lens if l > 77)
    t_embs = np.zeros((len(uniq_qs), 512), dtype=np.float16)
    bs_t = 1024
    with torch.no_grad():
        for i in range(0, len(uniq_qs), bs_t):
            bq = uniq_qs[i:i + bs_t]
            toks = clip.tokenize(bq, truncate=True).to(device)
            feat = model.encode_text(toks).float()
            feat = feat / feat.norm(dim=-1, keepdim=True)
            t_embs[i:i + len(bq)] = feat.cpu().numpy().astype(np.float16)
    assert np.isfinite(t_embs).all()
    t_norms = np.linalg.norm(t_embs.astype(np.float32), axis=-1)
    assert abs(float(t_norms.mean()) - 1.0) < 1e-2
    print(f"  Text done: shape={t_embs.shape}, trunc={n_trunc}, mean_tok_len={np.mean(tok_lens):.2f}, mean_norm={t_norms.mean():.5f}, elapsed={time.time()-t0:.1f}s", flush=True)

    # 2. Image embeddings (all 72,140 verified extracted train JPEGs)
    v_embs = np.zeros((len(all_img_ids), 512), dtype=np.float16)
    bs_v = 256
    with torch.no_grad():
        for i in range(0, len(all_img_ids), bs_v):
            b_ids = all_img_ids[i:i + bs_v]
            tensors = []
            for iid in b_ids:
                with Image.open(os.path.join(IMG_DIR, f"{iid}.jpg")) as im:
                    tensors.append(preprocess(im.convert("RGB")))
            x = torch.stack(tensors, dim=0).to(device)
            feat = model.encode_image(x).float()
            feat = feat / feat.norm(dim=-1, keepdim=True)
            v_embs[i:i + len(b_ids)] = feat.cpu().numpy().astype(np.float16)
            if (i // bs_v + 1) % 60 == 0 or (i + bs_v) >= len(all_img_ids):
                print(f"  [img {min(i+bs_v, len(all_img_ids))}/{len(all_img_ids)}] elapsed={time.time()-t0:.1f}s", flush=True)

    assert np.isfinite(v_embs).all()
    v_norms = np.linalg.norm(v_embs.astype(np.float32), axis=-1)
    assert abs(float(v_norms.mean()) - 1.0) < 1e-2

    v_path = os.path.join(OUT_PRIV, "gqa_clip_vitb16_images_fp16_private.npy")
    v_idx_path = os.path.join(OUT_PRIV, "gqa_clip_image_ids_private.json")
    t_path = os.path.join(OUT_PRIV, "gqa_clip_vitb16_q_embs_fp16_private.npy")
    t_idx_path = os.path.join(OUT_PRIV, "gqa_clip_norm_questions_index_private.json")
    np.save(v_path, v_embs)
    json.dump(all_img_ids, open(v_idx_path, "w"))
    np.save(t_path, t_embs)
    json.dump(uniq_qs, open(t_idx_path, "w"))

    rcpt = {
        "schema_version": "paper_a_a5_1c1_extract_receipt_v1",
        "stage": "A5-1C1",
        "status": "A5_1C1_EXTRACT_COMPLETE",
        "date": "2027-01-01",
        "generated_by": "acmmm/paper_a/a5_1c1_extract_clip.py",
        "script_sha256": sha256_file(__file__),
        "clip_ckpt_sha256": ckpt_sha,
        "ftfy_mode": FTFY_MODE,
        "n_q_records": n_q_records,
        "n_unique_norm_questions": len(uniq_qs),
        "n_dup_norm_questions": n_q_records - len(uniq_qs),
        "n_non_ascii_unique_questions": n_non_ascii_q,
        "n_truncated_questions": n_trunc,
        "mean_token_len": round(float(np.mean(tok_lens)), 3),
        "max_token_len": int(max(tok_lens)),
        "n_images": len(all_img_ids),
        "img_norm_mean": float(v_norms.mean()),
        "img_norm_min": float(v_norms.min()),
        "img_norm_max": float(v_norms.max()),
        "txt_norm_mean": float(t_norms.mean()),
        "txt_norm_min": float(t_norms.min()),
        "txt_norm_max": float(t_norms.max()),
        "images_npy_sha256": sha256_file(v_path),
        "image_ids_sha256": sha256_file(v_idx_path),
        "q_embs_npy_sha256": sha256_file(t_path),
        "q_index_sha256": sha256_file(t_idx_path),
        "elapsed_s": round(time.time() - t0, 2),
    }
    json.dump(rcpt, open(os.path.join(R_DIR, "A5_1C1_EXTRACT_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE A5-1C1 EXTRACT: imgs={len(all_img_ids)}, qs={len(uniq_qs)}, trunc={n_trunc}, elapsed={rcpt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
