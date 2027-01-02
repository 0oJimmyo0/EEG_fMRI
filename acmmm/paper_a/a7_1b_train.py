"""A7-1B Step 2 — Train all 1,796 verified unique arms reusing exact A5-2B MUL training loop.

Retains u80 and u160 checkpoints atomically (skips completed arms on resume).
GPU: <= 1 A6000. Decoupled from CPU analysis/scoring.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R_DIR = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
TR_Q = os.path.join(DATA, "paper_a-a5_0b", "train_only", "train_balanced_questions.json")
A51C1 = os.path.join(DATA, "paper_a-a5_1c1")
A51C2 = os.path.join(DATA, "paper_a-a5_1c2")
A52A_MAN = os.path.join(DATA, "paper_a-a5_2a", "a5_2a_manifests_and_schedules_private.json")
A71A_BUNDLE = os.path.join(DATA, "paper_a-a7_1a", "a7_1a_manifests_and_schedules_private.json")
OUT_PRIV = os.path.join(DATA, "paper_a-a7_1b")
CKPT_DIR = os.path.join(OUT_PRIV, "checkpoints")

SEEDS = [42, 1027, 3407, 67, 666]
UPDATES = 160
RETAIN_UPDATES = {80, 160}
ALPHA = 0.10
LR = 1e-4
WD = 1e-4


class VQAHead(nn.Module):
    def __init__(self, mode: str, n_cls: int):
        super().__init__()
        self.mode = mode
        self.pv = nn.Linear(512, 512)
        self.lnv = nn.LayerNorm(512)
        self.pq = nn.Linear(512, 512)
        self.lnq = nn.LayerNorm(512)
        in_d = 512 if mode in ("QONLY", "IONLY") else (1024 if mode == "ADD" else 1536)
        self.cls = nn.Linear(in_d, n_cls)

    def forward(self, v: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        hv = F.gelu(self.lnv(self.pv(v)))
        hq = F.gelu(self.lnq(self.pq(q)))
        if self.mode == "QONLY": z = hq
        elif self.mode == "IONLY": z = hv
        elif self.mode == "ADD": z = torch.cat([hv, hq], dim=-1)
        elif self.mode == "MUL": z = torch.cat([hv, hq, hv * hq], dim=-1)
        else: raise ValueError(self.mode)
        return self.cls(z)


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


def atomic_save(obj: dict, path: str) -> None:
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(R_DIR, exist_ok=True)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"A7-1B TRAIN START: device={device} ({gpu_name})", flush=True)

    vocab = json.load(open(os.path.join(A51C2, "gqa_controlled_vocab_private.json")))
    v2i = {w: i for i, w in enumerate(vocab)}
    n_cls = len(vocab)

    img_idx = {str(x): i for i, x in enumerate(json.load(open(os.path.join(A51C1, "gqa_clip_image_ids_private.json"))))}
    q_idx = {s: i for i, s in enumerate(json.load(open(os.path.join(A51C1, "gqa_clip_norm_questions_index_private.json"))))}
    V_t = torch.from_numpy(np.load(os.path.join(A51C1, "gqa_clip_vitb16_images_fp16_private.npy")).astype(np.float32)).to(device)
    Q_t = torch.from_numpy(np.load(os.path.join(A51C1, "gqa_clip_vitb16_q_embs_fp16_private.npy")).astype(np.float32)).to(device)

    raw_q = json.load(open(TR_Q))
    man = json.load(open(os.path.join(A51C1, "a5_1c1_role_manifests_v2_private.json")))
    a52a = json.load(open(A52A_MAN))
    bundle = json.load(open(A71A_BUNDLE))

    ctrl_qids = man["bg_CONTROLLED_v2_qids"]
    bg_vi = np.array([img_idx[str(raw_q[q]["imageId"])] for q in ctrl_qids], dtype=np.int64)
    bg_qi = np.array([q_idx[norm_q(raw_q[q]["question"])] for q in ctrl_qids], dtype=np.int64)
    bg_yi = np.array([v2i[norm_ans(raw_q[q]["answer"])] for q in ctrl_qids], dtype=np.int64)

    # Pre-index unique arms by seed for fast init reuse
    arms_by_seed = {sd: [] for sd in SEEDS}
    for rec in bundle["unique_arms"].values():
        arms_by_seed[rec["seed"]].append(rec)
    for sd in SEEDS:
        arms_by_seed[sd].sort(key=lambda r: r["arm_id"])

    scheds = bundle["schedules"]
    criterion = nn.CrossEntropyLoss(reduction="mean")

    n_trained = 0
    n_skipped = 0
    total_arms = sum(len(v) for v in arms_by_seed.values())

    for sd in SEEDS:
        t_sd = time.time()
        init_state = torch.load(
            os.path.join(A51C2, "checkpoints", f"CONTROLLED__MUL__s{sd}__e10.pt"),
            map_location=device,
            weights_only=True,
        )
        bg_sched = np.array(a52a["bg_sched_idx"][str(sd)], dtype=np.int64)  # (160, 128)
        bg_vi_t = torch.from_numpy(bg_vi[bg_sched]).to(device)
        bg_qi_t = torch.from_numpy(bg_qi[bg_sched]).to(device)
        bg_yi_t = torch.from_numpy(bg_yi[bg_sched]).to(device, dtype=torch.long)

        for idx_in_sd, rec in enumerate(arms_by_seed[sd]):
            aid = rec["arm_id"]
            p80 = os.path.join(CKPT_DIR, f"{aid}__u80.pt")
            p160 = os.path.join(CKPT_DIR, f"{aid}__u160.pt")
            if os.path.exists(p80) and os.path.exists(p160):
                n_skipped += 1
                continue

            sel_list = rec["pairs"]
            c_vi1 = np.array([img_idx[str(raw_q[r[0]]["imageId"])] for r in sel_list], dtype=np.int64)
            c_qi1 = np.array([q_idx[norm_q(raw_q[r[0]]["question"])] for r in sel_list], dtype=np.int64)
            c_y1 = np.array([v2i[norm_ans(raw_q[r[0]]["answer"])] for r in sel_list], dtype=np.int64)
            c_vi2 = np.array([img_idx[str(raw_q[r[1]]["imageId"])] for r in sel_list], dtype=np.int64)
            c_qi2 = np.array([q_idx[norm_q(raw_q[r[1]]["question"])] for r in sel_list], dtype=np.int64)
            c_y2 = np.array([v2i[norm_ans(raw_q[r[1]]["answer"])] for r in sel_list], dtype=np.int64)

            c_sched = np.array(scheds[rec["schedule_key"]], dtype=np.int64)  # (160, 8)
            c_vi1_t = torch.from_numpy(c_vi1).to(device)
            c_qi1_t = torch.from_numpy(c_qi1).to(device)
            c_y1_t = torch.from_numpy(c_y1).to(device, dtype=torch.long)
            c_vi2_t = torch.from_numpy(c_vi2).to(device)
            c_qi2_t = torch.from_numpy(c_qi2).to(device)
            c_y2_t = torch.from_numpy(c_y2).to(device, dtype=torch.long)
            c_sched_t = torch.from_numpy(c_sched).to(device)

            model = VQAHead("MUL", n_cls).to(device)
            model.load_state_dict(init_state)
            opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
            model.train()

            for u in range(1, UPDATES + 1):
                ci = c_sched_t[u - 1]
                cv = torch.cat([bg_vi_t[u - 1], c_vi1_t[ci], c_vi2_t[ci]])
                cq = torch.cat([bg_qi_t[u - 1], c_qi1_t[ci], c_qi2_t[ci]])
                cy = torch.cat([bg_yi_t[u - 1], c_y1_t[ci], c_y2_t[ci]])
                opt.zero_grad(set_to_none=True)
                lg = model(V_t[cv], Q_t[cq])
                loss = (1.0 - ALPHA) * criterion(lg[:128], cy[:128]) + ALPHA * criterion(lg[128:], cy[128:])
                loss.backward()
                opt.step()
                if u == 80:
                    atomic_save(model.state_dict(), p80)
                elif u == 160:
                    atomic_save(model.state_dict(), p160)
            n_trained += 1
            if (idx_in_sd + 1) % 100 == 0 or (idx_in_sd + 1) == len(arms_by_seed[sd]):
                print(f"  s{sd}: {idx_in_sd + 1}/{len(arms_by_seed[sd])} (trained={n_trained}, skipped={n_skipped}, elapsed={time.time()-t0:.1f}s)", flush=True)
        print(f"DONE seed {sd} ({len(arms_by_seed[sd])} arms) in {time.time() - t_sd:.1f}s", flush=True)

    # Compute exact checkpoint count and storage bytes
    ckpt_files = [f for f in os.listdir(CKPT_DIR) if f.endswith(".pt")]
    assert len(ckpt_files) == total_arms * 2, f"Expected {total_arms * 2} ckpts, got {len(ckpt_files)}"
    total_bytes = sum(os.path.getsize(os.path.join(CKPT_DIR, f)) for f in ckpt_files)

    elapsed = time.time() - t0
    receipt = {
        "schema_version": "paper_a_a7_1b_train_receipt_v1",
        "stage": "A7-1B",
        "date": "2027-01-01",
        "status": "A7_1B_TRAIN_COMPLETE",
        "generated_by": "acmmm/paper_a/a7_1b_train.py",
        "script_sha256": sha256_file(__file__),
        "a7_1a_bundle_sha256": sha256_file(A71A_BUNDLE),
        "gpu_name": gpu_name,
        "total_unique_arms": total_arms,
        "n_trained": n_trained,
        "n_skipped_resume": n_skipped,
        "n_retained_ckpts": len(ckpt_files),
        "total_ckpt_bytes": total_bytes,
        "total_ckpt_gib": round(total_bytes / (1024 ** 3), 4),
        "elapsed_s": round(elapsed, 2),
        "est_gpu_hours": round(elapsed / 3600.0, 4),
    }
    with open(os.path.join(R_DIR, "A7_1B_TRAIN_RECEIPT.json"), "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"A7_1B_TRAIN_COMPLETE: arms={total_arms}, ckpts={len(ckpt_files)}, gib={receipt['total_ckpt_gib']}, elapsed={receipt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
