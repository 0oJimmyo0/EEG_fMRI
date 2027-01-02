"""A7-2 Step 0 — Materialize Compact Model-Independent Prediction Cache from Existing A7-1B Checkpoints.

CPU-only, zero training, zero new arms, zero new feature extraction.
Scores existing retained A7-1B checkpoints (plus A5-1C2 u0 and A5-2A REPLAY128)
ONLY on fixed target pairs and substituted slots, producing a compact NPZ+JSON
cache compatible with a7_benchmark_cli.py and downstream A7-2 analyses.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
TR_Q = os.path.join(DATA, "paper_a-a5_0b", "train_only", "train_balanced_questions.json")
A51C1 = os.path.join(DATA, "paper_a-a5_1c1")
A51C2 = os.path.join(DATA, "paper_a-a5_1c2")
A52A_CKPT = os.path.join(DATA, "paper_a-a5_2a", "checkpoints")
A71A_BUNDLE = os.path.join(DATA, "paper_a-a7_1a", "a7_1a_manifests_and_schedules_private.json")
A71B_CKPT = os.path.join(DATA, "paper_a-a7_1b", "checkpoints")
OUT_DIR = os.path.join(DATA, "paper_a-a7_2")

SEEDS = [42, 1027, 3407, 67, 666]
UPDATES = [80, 160]
MODEL_ID = "gqa_tier_b_clip_vitb16_mul_v1"


class VQAHead(nn.Module):
    def __init__(self, n_cls: int):
        super().__init__()
        self.pv = nn.Linear(512, 512)
        self.lnv = nn.LayerNorm(512)
        self.pq = nn.Linear(512, 512)
        self.lnq = nn.LayerNorm(512)
        self.cls = nn.Linear(1536, n_cls)

    def forward(self, v: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        hv = F.gelu(self.lnv(self.pv(v)))
        hq = F.gelu(self.lnq(self.pq(q)))
        return self.cls(torch.cat([hv, hq, hv * hq], dim=-1))


def norm_q(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower().rstrip("?.!")).strip()


def norm_ans(a: str) -> str:
    return a.strip().lower()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


@torch.no_grad()
def eval_pairs_2x2(
    model: VQAHead,
    V_t: torch.Tensor,
    Q_t: torch.Tensor,
    vy: np.ndarray,
    qyi: np.ndarray,
    vn: np.ndarray,
    qni: np.ndarray,
    yes_idx: int,
    no_idx: int,
) -> dict[str, np.ndarray]:
    vy_t = torch.from_numpy(vy)
    qyi_t = torch.from_numpy(qyi)
    vn_t = torch.from_numpy(vn)
    qni_t = torch.from_numpy(qni)
    L11 = model(V_t[vy_t], Q_t[qyi_t])
    L22 = model(V_t[vn_t], Q_t[qni_t])
    L12 = model(V_t[vy_t], Q_t[qni_t])
    L21 = model(V_t[vn_t], Q_t[qyi_t])
    d11 = (L11[:, yes_idx] - L11[:, no_idx]).numpy().astype(np.float32)
    d22 = (L22[:, yes_idx] - L22[:, no_idx]).numpy().astype(np.float32)
    d12 = (L12[:, yes_idx] - L12[:, no_idx]).numpy().astype(np.float32)
    d21 = (L21[:, yes_idx] - L21[:, no_idx]).numpy().astype(np.float32)
    p11 = L11.argmax(-1).numpy()
    p22 = L22.argmax(-1).numpy()
    p12 = L12.argmax(-1).numpy()
    p21 = L21.argmax(-1).numpy()
    orig_full = ((p11 == yes_idx) & (p22 == no_idx)).astype(np.uint8)
    swap_full = ((p12 == yes_idx) & (p21 == no_idx)).astype(np.uint8)
    orig_yn = ((d11 >= 0.0) & (d22 < 0.0)).astype(np.uint8)
    swap_yn = ((d12 >= 0.0) & (d21 < 0.0)).astype(np.uint8)
    return {
        "orig_full": orig_full,
        "swap_full": swap_full,
        "orig_yn": orig_yn,
        "swap_yn": swap_yn,
        "d11": d11,
        "d22": d22,
        "d12": d12,
        "d21": d21,
    }


def main() -> None:
    t0 = time.time()
    torch.set_num_threads(1)
    os.makedirs(OUT_DIR, exist_ok=True)
    print("A7-2 CACHE PREDICTIONS START (CPU-only, zero training, 1-thread)", flush=True)

    bundle_sha = sha256_file(A71A_BUNDLE)
    assert bundle_sha == "7f4e2bc8a6c854c53bdd529afa55eb0f85d788b3f1861b923f23a14716c54c15", bundle_sha

    vocab = json.load(open(os.path.join(A51C2, "gqa_controlled_vocab_private.json")))
    v2i = {w: i for i, w in enumerate(vocab)}
    yes_idx, no_idx = v2i["yes"], v2i["no"]
    n_cls = len(vocab)

    img_idx = {str(x): i for i, x in enumerate(json.load(open(os.path.join(A51C1, "gqa_clip_image_ids_private.json"))))}
    q_idx = {s: i for i, s in enumerate(json.load(open(os.path.join(A51C1, "gqa_clip_norm_questions_index_private.json"))))}
    V_t = torch.from_numpy(np.load(os.path.join(A51C1, "gqa_clip_vitb16_images_fp16_private.npy")).astype(np.float32))
    Q_t = torch.from_numpy(np.load(os.path.join(A51C1, "gqa_clip_vitb16_q_embs_fp16_private.npy")).astype(np.float32))
    raw_q = json.load(open(TR_Q))
    bundle = json.load(open(A71A_BUNDLE))
    arm_by_id = {v["arm_id"]: v for v in bundle["unique_arms"].values()}

    pair_tuple_by_pk = {}

    def reg_pair(p_rec):
        q1, q2 = p_rec[0], p_rec[1]
        pk = f"{q1}__{q2}" if q1 < q2 else f"{q2}__{q1}"
        if pk not in pair_tuple_by_pk:
            a1 = norm_ans(raw_q[q1]["answer"])
            qy, qn = (q1, q2) if a1 == "yes" else (q2, q1)
            pair_tuple_by_pk[pk] = (
                img_idx[str(raw_q[qy]["imageId"])],
                q_idx[norm_q(raw_q[qy]["question"])],
                img_idx[str(raw_q[qn]["imageId"])],
                q_idx[norm_q(raw_q[qn]["question"])],
            )
        return pk

    arm_needed_pks = collections.defaultdict(set)
    families = [
        ("FAMILY_A_B60P4", bundle["family_a_interventions"], 60),
        ("FAMILY_B_B60P4", bundle["family_b_b60p4"], 60),
        ("FAMILY_B_B62P2", bundle["family_b_b62p2"], 62),
    ]
    for _fn, lst, core_n in families:
        for r in lst:
            for pr in r["target_pairs"]:
                pk = reg_pair(pr)
                arm_needed_pks[r["local_arm_id"]].add(pk)
                arm_needed_pks[r["distant_arm_id"]].add(pk)
            for aid in (r["local_arm_id"], r["distant_arm_id"]):
                for p_rec in arm_by_id[aid]["pairs"][core_n:]:
                    pk = reg_pair(p_rec)
                    arm_needed_pks[aid].add(pk)

    all_pks = sorted(pair_tuple_by_pk.keys())
    pk_to_pos = {pk: i for i, pk in enumerate(all_pks)}
    vy_all = np.array([pair_tuple_by_pk[pk][0] for pk in all_pks], dtype=np.int64)
    qyi_all = np.array([pair_tuple_by_pk[pk][1] for pk in all_pks], dtype=np.int64)
    vn_all = np.array([pair_tuple_by_pk[pk][2] for pk in all_pks], dtype=np.int64)
    qni_all = np.array([pair_tuple_by_pk[pk][3] for pk in all_pks], dtype=np.int64)
    print(f"Indexed {len(all_pks)} unique pairs, {len(arm_needed_pks)} unique arms", flush=True)

    # Storage: flat arrays indexed by row tables
    model = VQAHead(n_cls)
    model.eval()

    # 1. u0: (5, N_pairs)
    u0_orig_full = np.zeros((len(SEEDS), len(all_pks)), dtype=np.uint8)
    u0_swap_full = np.zeros((len(SEEDS), len(all_pks)), dtype=np.uint8)
    u0_orig_yn = np.zeros((len(SEEDS), len(all_pks)), dtype=np.uint8)
    u0_swap_yn = np.zeros((len(SEEDS), len(all_pks)), dtype=np.uint8)
    u0_d = np.zeros((len(SEEDS), len(all_pks), 4), dtype=np.float32)

    # 2. replay: (5, 2, N_pairs)
    rp_orig_full = np.zeros((len(SEEDS), len(UPDATES), len(all_pks)), dtype=np.uint8)
    rp_swap_full = np.zeros((len(SEEDS), len(UPDATES), len(all_pks)), dtype=np.uint8)
    rp_orig_yn = np.zeros((len(SEEDS), len(UPDATES), len(all_pks)), dtype=np.uint8)
    rp_swap_yn = np.zeros((len(SEEDS), len(UPDATES), len(all_pks)), dtype=np.uint8)
    rp_d = np.zeros((len(SEEDS), len(UPDATES), len(all_pks), 4), dtype=np.float32)

    for si, sd in enumerate(SEEDS):
        st0 = torch.load(os.path.join(A51C2, "checkpoints", f"CONTROLLED__MUL__s{sd}__e10.pt"),
                         map_location="cpu", weights_only=True)
        model.load_state_dict(st0)
        res = eval_pairs_2x2(model, V_t, Q_t, vy_all, qyi_all, vn_all, qni_all, yes_idx, no_idx)
        u0_orig_full[si] = res["orig_full"]
        u0_swap_full[si] = res["swap_full"]
        u0_orig_yn[si] = res["orig_yn"]
        u0_swap_yn[si] = res["swap_yn"]
        u0_d[si] = np.stack([res["d11"], res["d22"], res["d12"], res["d21"]], axis=-1)

        for ui, u in enumerate(UPDATES):
            st_r = torch.load(os.path.join(A52A_CKPT, f"REPLAY128__s{sd}__u{u}.pt"),
                              map_location="cpu", weights_only=True)
            model.load_state_dict(st_r)
            res = eval_pairs_2x2(model, V_t, Q_t, vy_all, qyi_all, vn_all, qni_all, yes_idx, no_idx)
            rp_orig_full[si, ui] = res["orig_full"]
            rp_swap_full[si, ui] = res["swap_full"]
            rp_orig_yn[si, ui] = res["orig_yn"]
            rp_swap_yn[si, ui] = res["swap_yn"]
            rp_d[si, ui] = np.stack([res["d11"], res["d22"], res["d12"], res["d21"]], axis=-1)
    print(f"  cached u0+REPLAY128 ({time.time() - t0:.1f}s)", flush=True)

    # 3. arms: ragged CSR arrays over (arm_idx, pair_idx)
    all_aids = sorted(arm_needed_pks.keys())
    arm_offsets = [0]
    arm_pair_ids = []
    for aid in all_aids:
        pks_list = sorted(arm_needed_pks[aid])
        arm_pair_ids.extend(pk_to_pos[pk] for pk in pks_list)
        arm_offsets.append(len(arm_pair_ids))
    n_rows = len(arm_pair_ids)
    arm_offsets_arr = np.array(arm_offsets, dtype=np.int32)
    arm_pair_ids_arr = np.array(arm_pair_ids, dtype=np.int32)

    arm_orig_full = np.zeros((len(UPDATES), n_rows), dtype=np.uint8)
    arm_swap_full = np.zeros((len(UPDATES), n_rows), dtype=np.uint8)
    arm_orig_yn = np.zeros((len(UPDATES), n_rows), dtype=np.uint8)
    arm_swap_yn = np.zeros((len(UPDATES), n_rows), dtype=np.uint8)
    arm_d = np.zeros((len(UPDATES), n_rows, 4), dtype=np.float32)

    for ai, aid in enumerate(all_aids):
        s_off, e_off = int(arm_offsets_arr[ai]), int(arm_offsets_arr[ai + 1])
        idxs = arm_pair_ids_arr[s_off:e_off]
        for ui, u in enumerate(UPDATES):
            ckpt_path = os.path.join(A71B_CKPT, f"{aid}__u{u}.pt")
            st = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model.load_state_dict(st)
            res = eval_pairs_2x2(model, V_t, Q_t, vy_all[idxs], qyi_all[idxs], vn_all[idxs], qni_all[idxs], yes_idx, no_idx)
            arm_orig_full[ui, s_off:e_off] = res["orig_full"]
            arm_swap_full[ui, s_off:e_off] = res["swap_full"]
            arm_orig_yn[ui, s_off:e_off] = res["orig_yn"]
            arm_swap_yn[ui, s_off:e_off] = res["swap_yn"]
            arm_d[ui, s_off:e_off] = np.stack([res["d11"], res["d22"], res["d12"], res["d21"]], axis=-1)
        if (ai + 1) % 100 == 0 or (ai + 1) == 10 or (ai + 1) == len(all_aids):
            print(f"  cached {ai + 1}/{len(all_aids)} unique arms ({time.time() - t0:.1f}s)", flush=True)

    npz_path = os.path.join(OUT_DIR, "a7_1b_predictions_cache_private.npz")
    np.savez_compressed(
        npz_path,
        u0_orig_full=u0_orig_full,
        u0_swap_full=u0_swap_full,
        u0_orig_yn=u0_orig_yn,
        u0_swap_yn=u0_swap_yn,
        u0_d=u0_d,
        rp_orig_full=rp_orig_full,
        rp_swap_full=rp_swap_full,
        rp_orig_yn=rp_orig_yn,
        rp_swap_yn=rp_swap_yn,
        rp_d=rp_d,
        arm_offsets=arm_offsets_arr,
        arm_pair_ids=arm_pair_ids_arr,
        arm_orig_full=arm_orig_full,
        arm_swap_full=arm_swap_full,
        arm_orig_yn=arm_orig_yn,
        arm_swap_yn=arm_swap_yn,
        arm_d=arm_d,
    )
    meta_path = os.path.join(OUT_DIR, "a7_1b_predictions_index_private.json")
    meta = {
        "schema_version": "a7_predictions_cache_v1",
        "model_id": MODEL_ID,
        "a7_1a_bundle_sha256": bundle_sha,
        "seeds": SEEDS,
        "updates": UPDATES,
        "pair_keys": all_pks,
        "arm_ids": all_aids,
        "d_order": ["d11", "d22", "d12", "d21"],
        "n_pairs": len(all_pks),
        "n_arms": len(all_aids),
        "n_arm_pair_rows": n_rows,
        "npz_file": os.path.basename(npz_path),
        "npz_sha256": sha256_file(npz_path),
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"DONE in {time.time() - t0:.1f}s | npz={os.path.getsize(npz_path)/1e6:.2f} MB | sha256={meta['npz_sha256']}", flush=True)


if __name__ == "__main__":
    main()
