"""A5-1C2 Task 1 — Preflight verification of CLIP caches, v2 roles, probes, and CONTROLLED-only vocabulary.

CPU-only. Builds and saves the frozen CONTROLLED-only answer vocabulary privately.
Zero training or scoring.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import time

import numpy as np

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R_DIR = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
TR_Q = os.path.join(DATA, "paper_a-a5_0b", "train_only", "train_balanced_questions.json")
A51B_DES = os.path.join(DATA, "paper_a-a5_1b", "a5_1b_designs_private.json")
A51C1 = os.path.join(DATA, "paper_a-a5_1c1")
OUT_PRIV = os.path.join(DATA, "paper_a-a5_1c2")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def norm_q(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower().rstrip("?.!")).strip()


def norm_ans(a: str) -> str:
    return a.strip().lower()


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_PRIV, exist_ok=True)
    os.makedirs(R_DIR, exist_ok=True)

    ext_r = json.load(open(os.path.join(R_DIR, "A5_1C1_EXTRACT_RECEIPT.json")))
    prb_r = json.load(open(os.path.join(R_DIR, "A5_1C1_PROBES_V2_RECEIPT.json")))

    # 1. Verify CLIP cache hashes
    cache_files = {
        "images_npy": ("gqa_clip_vitb16_images_fp16_private.npy", ext_r["images_npy_sha256"]),
        "q_embs_npy": ("gqa_clip_vitb16_q_embs_fp16_private.npy", ext_r["q_embs_npy_sha256"]),
        "image_ids": ("gqa_clip_image_ids_private.json", ext_r["image_ids_sha256"]),
        "q_index": ("gqa_clip_norm_questions_index_private.json", ext_r["q_index_sha256"]),
    }
    cache_shas = {}
    for k, (fn, exp) in cache_files.items():
        got = sha256_file(os.path.join(A51C1, fn))
        assert got == exp, f"Hash mismatch for {k}: {got} != {exp}"
        cache_shas[k] = got

    img_ids = json.load(open(os.path.join(A51C1, "gqa_clip_image_ids_private.json")))
    q_list = json.load(open(os.path.join(A51C1, "gqa_clip_norm_questions_index_private.json")))
    assert len(img_ids) == len(set(img_ids)) == 72140
    assert len(q_list) == len(set(q_list)) == 537837
    img_set = set(str(x) for x in img_ids)
    q_set = set(q_list)

    # 2. Load raw balanced train questions & check complete cache coverage
    raw_q = json.load(open(TR_Q))
    assert len(raw_q) == 943000
    raw_imgs = set()
    raw_qs = set()
    for qid, rec in raw_q.items():
        raw_imgs.add(str(rec["imageId"]))
        raw_qs.add(norm_q(rec["question"]))
    assert raw_imgs == img_set, f"Image mismatch: {len(raw_imgs ^ img_set)}"
    assert raw_qs == q_set, f"Question mismatch: {len(raw_qs ^ q_set)}"

    # 3. Verify v2 role manifests & disjointness
    m_path = os.path.join(A51C1, "a5_1c1_role_manifests_v2_private.json")
    p_path = os.path.join(A51C1, "a5_1c1_balanced_probes_private.json")
    assert sha256_file(m_path) == prb_r["private_manifests_v2_sha256"]
    assert sha256_file(p_path) == prb_r["private_probes_sha256"]

    man = json.load(open(m_path))
    probes = json.load(open(p_path))
    designs = json.load(open(A51B_DES))["designs"]

    d_imgs = set(man["design_v2_union_image_ids"])
    r_imgs = set(man["retention_image_ids"])
    b_imgs = set(man["bg_pool_v2_image_ids"])
    assert not (d_imgs & r_imgs) and not (d_imgs & b_imgs) and not (r_imgs & b_imgs)
    assert len(d_imgs | r_imgs | b_imgs) == 72140

    # Verify probe quotas & endpoints
    uc_bal = probes["uc_bal"]
    wp_bal = probes["wp_bal"]
    assert len(uc_bal) == 128 and len(wp_bal) == 128
    uc_c = collections.Counter(row[5] for row in uc_bal)
    wp_c = collections.Counter(row[6] for row in wp_bal)
    assert len(uc_c) == 4 and set(uc_c.values()) == {32}
    assert len(wp_c) == 4 and set(wp_c.values()) == {32}
    assert not (set(wp_c.keys()) & set(probes["fit_base_preds"]))

    for name, plist in [("UC_bal", uc_bal), ("WP_bal", wp_bal)]:
        seen_p_imgs = set()
        for row in plist:
            q1, i1, q2, i2 = row[0], row[1], row[2], row[3]
            a1, a2 = norm_ans(raw_q[q1]["answer"]), norm_ans(raw_q[q2]["answer"])
            assert {a1, a2} == {"yes", "no"}, f"{name} bad polarity: {a1}, {a2}"
            assert str(raw_q[q1]["imageId"]) == i1 and str(raw_q[q2]["imageId"]) == i2
            assert i1 != i2 and i1 not in seen_p_imgs and i2 not in seen_p_imgs
            assert i1 in d_imgs and i2 in d_imgs
            seen_p_imgs.add(i1); seen_p_imgs.add(i2)

    # 4. Build fixed CONTROLLED-only answer vocabulary
    ctrl_qids = man["bg_CONTROLLED_v2_qids"]
    nat_qids = man["bg_NATURAL_v2_qids"]
    ret_qids = man["retention_qids"]
    ans_freq = collections.Counter(norm_ans(raw_q[qid]["answer"]) for qid in ctrl_qids)
    # Deterministic order: freq desc, lexical asc
    vocab = [w for w, _ in sorted(ans_freq.items(), key=lambda kv: (-kv[1], kv[0]))]
    assert "yes" in ans_freq and "no" in ans_freq
    v2i = {w: i for i, w in enumerate(vocab)}

    vocab_path = os.path.join(OUT_PRIV, "gqa_controlled_vocab_private.json")
    with open(vocab_path, "w") as f:
        json.dump(vocab, f)
    vocab_sha = sha256_file(vocab_path)

    def oov_stats(qids):
        tot = len(qids)
        oov = sum(1 for qid in qids if norm_ans(raw_q[qid]["answer"]) not in v2i)
        yn = sum(1 for qid in qids if norm_ans(raw_q[qid]["answer"]) in ("yes", "no"))
        return {"n": tot, "oov": oov, "oov_rate": round(oov / max(1, tot), 6), "yes_no": yn, "non_yes_no": tot - yn}

    def pair_qids(plist):
        out = []
        for row in plist:
            out.append(row[0]); out.append(row[2])
        return out

    fit_all_qids = []
    ui_all_qids = []
    for dk in sorted(designs.keys()):
        dd = designs[dk]
        for comp, plist in dd["control_K8_N256"].items():
            fit_all_qids.extend(pair_qids(plist))
        for comp, plist in dd["ui_bank_per_comp"].items():
            ui_all_qids.extend(pair_qids(plist))

    oov_report = {
        "bg_CONTROLLED_v2": oov_stats(ctrl_qids),
        "bg_NATURAL_v2": oov_stats(nat_qids),
        "retention_v2": oov_stats(ret_qids),
        "fit_banks_all_draws_unique_qids": oov_stats(sorted(set(fit_all_qids))),
        "ui_banks_all_draws_unique_qids": oov_stats(sorted(set(ui_all_qids))),
        "uc_bal": oov_stats(pair_qids(uc_bal)),
        "wp_bal": oov_stats(pair_qids(wp_bal)),
    }

    receipt = {
        "schema_version": "paper_a_a5_1c2_preflight_receipt_v1",
        "stage": "A5-1C2",
        "date": "2027-01-01",
        "status": "A5_1C2_PREFLIGHT_PASS",
        "generated_by": "acmmm/paper_a/a5_1c2_preflight.py",
        "script_sha256": sha256_file(__file__),
        "cache_shas": cache_shas,
        "n_raw_questions": len(raw_q),
        "n_unique_images": len(img_ids),
        "n_unique_norm_questions": len(q_list),
        "role_overlaps": {"design_vs_ret": 0, "design_vs_bg": 0, "ret_vs_bg": 0},
        "vocab_source": "bg_CONTROLLED_v2 ONLY",
        "vocab_size": len(vocab),
        "vocab_yes_idx": v2i["yes"],
        "vocab_no_idx": v2i["no"],
        "vocab_private_sha256": vocab_sha,
        "oov_by_role": oov_report,
        "uc_bal_pred_dist": dict(sorted(uc_c.items())),
        "wp_bal_base_pred_dist": dict(sorted(wp_c.items())),
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(os.path.join(R_DIR, "A5_1C2_PREFLIGHT_RECEIPT.json"), "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"DONE A5-1C2 PREFLIGHT: vocab={len(vocab)}, yes_idx={v2i['yes']}, no_idx={v2i['no']}, "
          f"nat_oov={oov_report['bg_NATURAL_v2']['oov']}, ret_oov={oov_report['retention_v2']['oov']}, "
          f"elapsed={receipt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
