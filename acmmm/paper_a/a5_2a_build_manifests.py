"""A5-2A Task 1 — Construct exact counterbalanced K2/K4 manifests and deterministic schedules.

CPU-only, outcome-independent permutation of A5-1D ELIGIBLE FAM_N16_K24 witnesses.
Saves private manifests & schedules and public build receipt with SHA-256 hashes.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import time

import numpy as np

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R_DIR = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
TR_Q = os.path.join(DATA, "paper_a-a5_0b", "train_only", "train_balanced_questions.json")
A51B_DES = os.path.join(DATA, "paper_a-a5_1b", "a5_1b_designs_private.json")
A51C1 = os.path.join(DATA, "paper_a-a5_1c1")
A51D_WIT = os.path.join(DATA, "paper_a-a5_1d", "a5_1d_feasibility_witnesses_private.json")
OUT_PRIV = os.path.join(DATA, "paper_a-a5_2a")

SEEDS = [42, 1027, 3407, 67, 666]
DRAWS = ["TB_R4_d0", "TB_R4_d1", "TB_R4_d2"]
UPDATES = 160
SAVE_UPDATES = [0, 10, 20, 40, 80, 160]
BG_BATCH = 128
CORR_PAIRS_BATCH = 8


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_PRIV, exist_ok=True)
    os.makedirs(R_DIR, exist_ok=True)

    w_all = json.load(open(A51D_WIT))
    man = json.load(open(os.path.join(A51C1, "a5_1c1_role_manifests_v2_private.json")))
    probes = json.load(open(os.path.join(A51C1, "a5_1c1_balanced_probes_private.json")))
    designs = json.load(open(A51B_DES))["designs"]
    raw_q = json.load(open(TR_Q))

    # Protected probe + retention images
    ret_imgs = set(man["retention_image_ids"])
    probe_imgs = set()
    for row in probes["uc_bal"] + probes["wp_bal"]:
        probe_imgs.add(row[1]); probe_imgs.add(row[3])
    for dk in DRAWS:
        for comp, pl in designs[dk]["ui_bank_per_comp"].items():
            for row in pl:
                probe_imgs.add(row[1]); probe_imgs.add(row[3])

    # Background schedules: 160 updates x 128 CONTROLLED_v2 qids per seed (shared across arms/draws + REPLAY128)
    ctrl_qids = list(man["bg_CONTROLLED_v2_qids"])
    n_ctrl = len(ctrl_qids)
    bg_sched_idx = {}
    for sd in SEEDS:
        rng = np.random.default_rng(sd + 52000)
        # Draw complete shuffled stream without replacement across 160 * 128 = 20,480 << 575,831
        perm = rng.permutation(n_ctrl)[:UPDATES * BG_BATCH]
        assert len(set(perm.tolist())) == UPDATES * BG_BATCH
        bg_sched_idx[str(sd)] = perm.reshape(UPDATES, BG_BATCH).tolist()

    instances = {}
    for di, dk in enumerate(DRAWS):
        for sd in SEEDS:
            wk = f"{dk}__s{sd}__ELIGIBLE__FAM_N16_K24"
            assert wk in w_all, f"Missing witness {wk}"
            by_p = w_all[wk]
            preds = sorted(by_p.keys())
            assert len(preds) == 4

            arms = {"K2-A": [], "K2-B": [], "K4-A": [], "K4-B": []}
            arm_comps = {"K2-A": set(), "K2-B": set(), "K4-A": set(), "K4-B": set()}
            all32 = []
            seen_imgs = set()

            for pi, pr in enumerate(preds):
                rng = np.random.default_rng(sd * 1000 + di * 100 + pi * 10 + 7)
                comps = sorted(by_p[pr].keys())
                assert len(comps) == 4
                c_perm = [comps[i] for i in rng.permutation(4)]
                pair_orders = {}
                for ci, c in enumerate(c_perm):
                    pl = by_p[pr][c]
                    assert len(pl) == 2
                    po = [pl[i] for i in rng.permutation(2)]
                    pair_orders[c] = po
                    for q1, q2 in po:
                        i1, i2 = str(raw_q[q1]["imageId"]), str(raw_q[q2]["imageId"])
                        assert i1 not in seen_imgs and i2 not in seen_imgs and i1 != i2
                        assert i1 not in probe_imgs and i2 not in probe_imgs
                        assert i1 not in ret_imgs and i2 not in ret_imgs
                        seen_imgs.add(i1); seen_imgs.add(i2)
                        rec = [q1, q2, c, pr]
                        all32.append(rec)

                # K2-A: comps [0,1], both pairs; K2-B: comps [2,3], both pairs
                for c in c_perm[:2]:
                    arm_comps["K2-A"].add(c)
                    for q1, q2 in pair_orders[c]:
                        arms["K2-A"].append([q1, q2, c, pr])
                for c in c_perm[2:]:
                    arm_comps["K2-B"].add(c)
                    for q1, q2 in pair_orders[c]:
                        arms["K2-B"].append([q1, q2, c, pr])
                # K4-A: all 4 comps, pair 0; K4-B: all 4 comps, pair 1
                for c in c_perm:
                    arm_comps["K4-A"].add(c)
                    arm_comps["K4-B"].add(c)
                    q1a, q2a = pair_orders[c][0]
                    q1b, q2b = pair_orders[c][1]
                    arms["K4-A"].append([q1a, q2a, c, pr])
                    arms["K4-B"].append([q1b, q2b, c, pr])

            # Verify exact counterbalancing invariants
            pk_set = lambda lst: {(min(x[0], x[1]), max(x[0], x[1])) for x in lst}
            s2a, s2b = pk_set(arms["K2-A"]), pk_set(arms["K2-B"])
            s4a, s4b = pk_set(arms["K4-A"]), pk_set(arms["K4-B"])
            assert len(s2a) == len(s2b) == len(s4a) == len(s4b) == 16
            assert not (s2a & s2b) and not (s4a & s4b)
            assert (s2a | s2b) == (s4a | s4b) and len(s2a | s2b) == 32
            for an, al in arms.items():
                pc = collections.Counter(x[3] for x in al)
                assert len(pc) == 4 and set(pc.values()) == {4}

            # Corrective schedules: 160 updates x 8 pairs = 80 complete shuffled cycles of 16 pairs
            corr_sched = {}
            for ai, an in enumerate(["K2-A", "K2-B", "K4-A", "K4-B"]):
                srng = np.random.default_rng(sd * 10000 + di * 1000 + ai * 100 + 3)
                batches = []
                for cyc in range(80):
                    perm = srng.permutation(16).tolist()
                    batches.append(perm[:8])
                    batches.append(perm[8:])
                assert len(batches) == UPDATES
                for u in SAVE_UPDATES:
                    if u == 0:
                        continue
                    vc = collections.Counter(idx for b in batches[:u] for idx in b)
                    assert len(vc) == 16 and set(vc.values()) == {u // 2}
                corr_sched[an] = batches

            instances[f"{dk}__s{sd}"] = {
                "draw": dk, "seed": sd,
                "arms": arms,
                "arm_comps": {k: sorted(v) for k, v in arm_comps.items()},
                "all32": all32,
                "corr_schedules": corr_sched,
            }

    out_path = os.path.join(OUT_PRIV, "a5_2a_manifests_and_schedules_private.json")
    with open(out_path, "w") as f:
        json.dump({"bg_sched_idx": bg_sched_idx, "instances": instances}, f)

    receipt = {
        "schema_version": "paper_a_a5_2a_build_receipt_v1",
        "stage": "A5-2A",
        "date": "2027-01-01",
        "status": "A5_2A_BUILD_COMPLETE",
        "generated_by": "acmmm/paper_a/a5_2a_build_manifests.py",
        "script_sha256": sha256_file(__file__),
        "n_instances": len(instances),
        "n_arms_total": len(instances) * 4,
        "n_bg_seeds": len(bg_sched_idx),
        "updates": UPDATES,
        "save_updates": SAVE_UPDATES,
        "bg_batch": BG_BATCH,
        "corr_pairs_per_update": CORR_PAIRS_BATCH,
        "private_bundle_sha256": sha256_file(out_path),
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(os.path.join(R_DIR, "A5_2A_BUILD_RECEIPT.json"), "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"DONE A5-2A BUILD: instances={len(instances)}, sha={receipt['private_bundle_sha256'][:16]}..., elapsed={receipt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
