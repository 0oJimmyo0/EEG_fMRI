"""A5-2B Task 1 — Exact aggregate pair-counterbalanced construction across 5 conditions (15 arms x 3 draws).

Reuses A5-1B groups_by_p (G0..G3) and control_K8_N256 (256 pairs) verbatim.
Deterministic outcome-independent pair permutation within each composition shared across conditions.
Reuses exact A5-2A background schedules.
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
A52A_MAN = os.path.join(DATA, "paper_a-a5_2a", "a5_2a_manifests_and_schedules_private.json")
OUT_PRIV = os.path.join(DATA, "paper_a-a5_2b")

SEEDS = [42, 1027, 3407, 67, 666]
DRAWS = ["TB_R4_d0", "TB_R4_d1", "TB_R4_d2"]
UPDATES = 160
SAVE_UPDATES = [0, 10, 20, 40, 80, 160]
CORR_BATCH = 8

COND_ARMS = {
    "K2_N64": ["K2_N64_g0", "K2_N64_g1", "K2_N64_g2", "K2_N64_g3"],
    "K4_N64": ["K4_N64_g01_h0", "K4_N64_g01_h1", "K4_N64_g23_h0", "K4_N64_g23_h1"],
    "K8_N64": ["K8_N64_q0", "K8_N64_q1", "K8_N64_q2", "K8_N64_q3"],
    "K8_N128": ["K8_N128_h0", "K8_N128_h1"],
    "K8_N256": ["K8_N256_all"],
}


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

    designs = json.load(open(A51B_DES))["designs"]
    probes = json.load(open(os.path.join(A51C1, "a5_1c1_balanced_probes_private.json")))
    man = json.load(open(os.path.join(A51C1, "a5_1c1_role_manifests_v2_private.json")))
    a52a = json.load(open(A52A_MAN))
    raw_q = json.load(open(TR_Q))

    ret_imgs = set(man["retention_image_ids"])
    probe_imgs = {r[1] for r in probes["uc_bal"] + probes["wp_bal"]} | {r[3] for r in probes["uc_bal"] + probes["wp_bal"]}

    draw_data = {}
    schedules = {}

    for di, dk in enumerate(DRAWS):
        dd = designs[dk]
        preds = list(dd["selected_ps"])
        groups_by_p = dd["groups_by_p"]
        bank = dd["control_K8_N256"]

        # Deterministic permutation of 8 pairs within each comp (shared across all conditions/arms)
        perm_bank = {}
        bank_pks = set()
        seen_imgs = set()
        for ci, (comp, plist) in enumerate(sorted(bank.items())):
            assert len(plist) == 8
            rng = np.random.default_rng(70000 + di * 1000 + ci * 13)
            order = rng.permutation(8).tolist()
            reord = []
            for idx in order:
                r = plist[idx]
                q1, i1, q2, i2, c, pr = r[0], r[1], r[2], r[3], r[4], r[5]
                assert i1 not in seen_imgs and i2 not in seen_imgs and i1 != i2
                assert i1 not in probe_imgs and i2 not in probe_imgs
                assert i1 not in ret_imgs and i2 not in ret_imgs
                seen_imgs.add(i1); seen_imgs.add(i2)
                reord.append([q1, q2, c, pr])
                bank_pks.add((min(q1, q2), max(q1, q2)))
            perm_bank[comp] = reord
        assert len(bank_pks) == 256

        arms = {an: [] for an_list in COND_ARMS.values() for an in an_list}
        for pr in preds:
            gs = groups_by_p[pr]  # 4 groups of 2 comps each
            assert len(gs) == 4
            for gi, grp in enumerate(gs):
                for c in grp:
                    pl = perm_bank[c]
                    arms[f"K2_N64_g{gi}"].extend(pl)
                    if gi in (0, 1):
                        arms["K4_N64_g01_h0"].extend(pl[0:4])
                        arms["K4_N64_g01_h1"].extend(pl[4:8])
                    else:
                        arms["K4_N64_g23_h0"].extend(pl[0:4])
                        arms["K4_N64_g23_h1"].extend(pl[4:8])
                    arms["K8_N64_q0"].extend(pl[0:2])
                    arms["K8_N64_q1"].extend(pl[2:4])
                    arms["K8_N64_q2"].extend(pl[4:6])
                    arms["K8_N64_q3"].extend(pl[6:8])
                    arms["K8_N128_h0"].extend(pl[0:4])
                    arms["K8_N128_h1"].extend(pl[4:8])
                    arms["K8_N256_all"].extend(pl)

        # Verify exact partition of identical 256-pair bank inside EVERY condition
        pk_set = lambda lst: {(min(x[0], x[1]), max(x[0], x[1])) for x in lst}
        for cond, an_list in COND_ARMS.items():
            union = set()
            exp_n = 256 // len(an_list)
            for an in an_list:
                s = pk_set(arms[an])
                assert len(s) == exp_n, f"{dk} {an}: {len(s)} != {exp_n}"
                assert not (union & s), f"{dk} {cond}: overlap!"
                union |= s
                pc = collections.Counter(x[3] for x in arms[an])
                assert len(pc) == 4 and set(pc.values()) == {exp_n // 4}
            assert union == bank_pks, f"{dk} {cond}: union mismatch!"

        draw_data[dk] = {
            "arms": arms,
            "arm_comps": {an: sorted({x[2] for x in al}) for an, al in arms.items()},
        }

        # Deterministic shuffled complete cycles per (draw, seed, arm)
        for sd in SEEDS:
            for ai, (an, al) in enumerate(sorted(arms.items())):
                n_pairs = len(al)
                n_batches_per_cyc = n_pairs // CORR_BATCH
                n_cycs = UPDATES // n_batches_per_cyc
                assert n_cycs * n_batches_per_cyc == UPDATES
                srng = np.random.default_rng(sd * 100000 + di * 10000 + ai * 100 + 19)
                batches = []
                for _ in range(n_cycs):
                    p = srng.permutation(n_pairs).tolist()
                    for b in range(n_batches_per_cyc):
                        batches.append(p[b * CORR_BATCH:(b + 1) * CORR_BATCH])
                assert len(batches) == UPDATES
                for u in SAVE_UPDATES:
                    if u == 0:
                        continue
                    vc = collections.Counter(idx for b in batches[:u] for idx in b)
                    assert len(vc) <= n_pairs
                    vals = [vc[i] for i in range(n_pairs)]
                    assert max(vals) - min(vals) <= 1, f"{dk} s{sd} {an} u{u}: min={min(vals)} max={max(vals)}"
                schedules[f"{dk}__s{sd}__{an}"] = batches

    out_path = os.path.join(OUT_PRIV, "a5_2b_manifests_and_schedules_private.json")
    with open(out_path, "w") as f:
        json.dump({"cond_arms": COND_ARMS, "draws": draw_data, "schedules": schedules}, f)

    receipt = {
        "schema_version": "paper_a_a5_2b_build_receipt_v1",
        "stage": "A5-2B",
        "date": "2027-01-01",
        "status": "A5_2B_BUILD_COMPLETE",
        "generated_by": "acmmm/paper_a/a5_2b_build_manifests.py",
        "script_sha256": sha256_file(__file__),
        "reused_a5_2a_bg_sha256": sha256_file(A52A_MAN),
        "n_draws": len(DRAWS),
        "n_arms_per_draw": 15,
        "n_total_runs": len(DRAWS) * len(SEEDS) * 15,
        "updates": UPDATES,
        "private_bundle_sha256": sha256_file(out_path),
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(os.path.join(R_DIR, "A5_2B_BUILD_RECEIPT.json"), "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"DONE A5-2B BUILD: runs={receipt['n_total_runs']}, sha={receipt['private_bundle_sha256'][:16]}..., elapsed={receipt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
