"""A7-1A — Independent zero-production-import verifier with genuine mutation rejection tests.

Does NOT import a7_1a_build, a7_1a_validate, or any acmmm production module.
Reconstructs raw pair metadata, u0 failure flags, shared cores, substitutions,
exposure balance, image disjointness, schedule parity, and reference mappings
directly from raw inputs and authorized frozen checkpoints/predictions.
"""
from __future__ import annotations

import collections
import copy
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
PROTO_PATH = os.path.join(P, "A7_1A_FROZEN_PROTOCOL.json")
TR_Q = os.path.join(DATA, "paper_a-a5_0b", "train_only", "train_balanced_questions.json")
A51B_DES = os.path.join(DATA, "paper_a-a5_1b", "a5_1b_designs_private.json")
A51C1 = os.path.join(DATA, "paper_a-a5_1c1")
A51C2 = os.path.join(DATA, "paper_a-a5_1c2")
A52A_DIR = os.path.join(DATA, "paper_a-a5_2a")
A52B_DIR = os.path.join(DATA, "paper_a-a5_2b")
OUT_PRIV = os.path.join(DATA, "paper_a-a7_1a")

SEEDS = [42, 1027, 3407, 67, 666]
DRAWS = ["TB_R4_d0", "TB_R4_d1", "TB_R4_d2"]
PREDS = ["in|s", "of|s", "on|s", "wearing|o"]
SAVE_UPDATES = [0, 10, 20, 40, 80, 160]


class A71AError(Exception):
    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def norm_ans(a: str) -> str:
    return a.strip().lower()


def pair_key(q1: str, q2: str) -> str:
    return f"{q1}__{q2}" if q1 < q2 else f"{q2}__{q1}"


def validate_bundle(stats: dict) -> dict:
    if stats["shared_core_mismatch"] > 0:
        raise A71AError("SHARED_CORE_MISMATCH", f"n={stats['shared_core_mismatch']}")
    if stats["focal_alt_in_shared_core"] > 0:
        raise A71AError("FOCAL_ALT_IN_SHARED_CORE", f"n={stats['focal_alt_in_shared_core']}")
    if stats["predicate_imbalance"] > 0:
        raise A71AError("PREDICATE_IMBALANCE", f"n={stats['predicate_imbalance']}")
    if stats["target_leakage"] > 0:
        raise A71AError("TARGET_LEAKAGE", f"n={stats['target_leakage']}")
    if stats["image_disjointness_violation"] > 0:
        raise A71AError("IMAGE_DISJOINTNESS_VIOLATION", f"n={stats['image_disjointness_violation']}")
    if stats["schedule_parity_violation"] > 0:
        raise A71AError("SCHEDULE_PARITY_VIOLATION", f"n={stats['schedule_parity_violation']}")
    if stats["mastered_in_failure_block"] > 0:
        raise A71AError("MASTERED_IN_FAILURE_BLOCK", f"n={stats['mastered_in_failure_block']}")
    if stats["substitution_size_pooling"] > 0:
        raise A71AError("SUBSTITUTION_SIZE_POOLING", f"n={stats['substitution_size_pooling']}")
    return {"ok": True}


def audit_bundle(
    bundle: dict,
    pair_imgs: dict[str, tuple[str, str]],
    probe_imgs_by_draw: dict[str, set[str]],
    ret_imgs: set[str],
    u0_fail: dict[tuple[int, str, str], bool],
    bank_by_draw: dict[str, dict[str, set[str]]],
) -> dict:
    arm_by_id = {v["arm_id"]: v for v in bundle["unique_arms"].values()}
    scheds = bundle["schedules"]
    stats = {
        "shared_core_mismatch": 0,
        "focal_alt_in_shared_core": 0,
        "predicate_imbalance": 0,
        "target_leakage": 0,
        "image_disjointness_violation": 0,
        "schedule_parity_violation": 0,
        "mastered_in_failure_block": 0,
        "substitution_size_pooling": 0,
    }

    # Audit every schedule for exposure parity
    for sk, batches in scheds.items():
        if len(batches) != 160 or any(len(b) != 8 for b in batches):
            stats["schedule_parity_violation"] += 1
            continue
        for u in SAVE_UPDATES:
            if u == 0:
                continue
            vc = collections.Counter(idx for b in batches[:u] for idx in b)
            vals = [vc[i] for i in range(64)]
            if max(vals) - min(vals) > 1 or any(idx < 0 or idx >= 64 for b in batches[:u] for idx in b):
                stats["schedule_parity_violation"] += 1
                break

    def check_record(r: dict, exp_core: int, exp_sub: int, exp_tgt: int, is_fam_b: bool) -> None:
        if r["shared_core_size"] != exp_core or r["substitution_size"] != exp_sub:
            stats["substitution_size_pooling"] += 1
            return
        la = arm_by_id[r["local_arm_id"]]
        da = arm_by_id[r["distant_arm_id"]]
        if len(la["pair_keys"]) != 64 or len(da["pair_keys"]) != 64:
            stats["substitution_size_pooling"] += 1
            return
        if la["pair_keys"][:exp_core] != da["pair_keys"][:exp_core]:
            stats["shared_core_mismatch"] += 1
        core_comps = {p[2] for p in la["pairs"][:exp_core]}
        if r["focal_comp"] in core_comps or r["alt_comp"] in core_comps:
            stats["focal_alt_in_shared_core"] += 1
        lp = collections.Counter(p[3] for p in la["pairs"])
        dp = collections.Counter(p[3] for p in da["pairs"])
        if len(lp) != 4 or set(lp.values()) != {16} or len(dp) != 4 or set(dp.values()) != {16}:
            stats["predicate_imbalance"] += 1
        if la["schedule_key"] != da["schedule_key"] or la["schedule_key"] != r["schedule_key"]:
            stats["schedule_parity_violation"] += 1
        t_pks = set(r["target_pair_keys"])
        if len(t_pks) != exp_tgt:
            stats["substitution_size_pooling"] += 1
        if (t_pks & set(la["pair_keys"])) or (t_pks & set(da["pair_keys"])):
            stats["target_leakage"] += 1
        t_imgs = set()
        for pk in t_pks:
            i1, i2 = pair_imgs[pk]
            t_imgs.add(i1)
            t_imgs.add(i2)
        probe_imgs = probe_imgs_by_draw[r["draw"]]
        for arm in (la, da):
            seen = set()
            for pk in arm["pair_keys"]:
                i1, i2 = pair_imgs[pk]
                if i1 == i2 or i1 in seen or i2 in seen or i1 in t_imgs or i2 in t_imgs:
                    stats["image_disjointness_violation"] += 1
                if i1 in probe_imgs or i2 in probe_imgs or i1 in ret_imgs or i2 in ret_imgs:
                    stats["image_disjointness_violation"] += 1
                seen.add(i1)
                seen.add(i2)
        if is_fam_b:
            sd, dk = r["seed"], r["draw"]
            for pk in la["pair_keys"][exp_core:]:
                if not u0_fail[(sd, dk, pk)]:
                    stats["mastered_in_failure_block"] += 1
            for pk in da["pair_keys"][exp_core:]:
                if not u0_fail[(sd, dk, pk)]:
                    stats["mastered_in_failure_block"] += 1

    for r in bundle["family_a_interventions"]:
        check_record(r, 60, 4, 4, False)
    for r in bundle["family_b_b60p4"]:
        check_record(r, 60, 4, 4, True)
    for r in bundle["family_b_b62p2"]:
        check_record(r, 62, 2, 6, True)
    return stats


def main() -> None:
    t0 = time.time()
    bld = json.load(open(os.path.join(R_DIR, "A7_1A_BUILD_RECEIPT.json")))
    proto_sha = sha256_file(PROTO_PATH)
    assert proto_sha == bld["protocol_sha256"], "Protocol SHA mismatch"

    bundle_path = os.path.join(OUT_PRIV, "a7_1a_manifests_and_schedules_private.json")
    assert sha256_file(bundle_path) == bld["private_bundle_sha256"], "Private bundle SHA mismatch"
    bundle = json.load(open(bundle_path))

    for fname, exp_sha in bld["public_csv_sha256"].items():
        assert sha256_file(os.path.join(P, fname)) == exp_sha, f"Public file SHA mismatch: {fname}"

    raw_q = json.load(open(TR_Q))
    designs = json.load(open(A51B_DES))["designs"]
    man = json.load(open(os.path.join(A51C1, "a5_1c1_role_manifests_v2_private.json")))
    probes = json.load(open(os.path.join(A51C1, "a5_1c1_balanced_probes_private.json")))
    vocab = json.load(open(os.path.join(A51C2, "gqa_controlled_vocab_private.json")))
    v2i = {w: i for i, w in enumerate(vocab)}
    a52b = json.load(open(os.path.join(A52B_DIR, "a5_2b_manifests_and_schedules_private.json")))

    ret_imgs = set(man["retention_image_ids"])
    ucwp_imgs = {str(r[1]) for r in probes["uc_bal"] + probes["wp_bal"]} | {
        str(r[3]) for r in probes["uc_bal"] + probes["wp_bal"]
    }
    probe_imgs_by_draw = {}
    for dk in DRAWS:
        ui_imgs = set()
        for _comp, plist in designs[dk]["ui_bank_per_comp"].items():
            for r in plist:
                ui_imgs.add(str(r[1]))
                ui_imgs.add(str(r[3]))
        probe_imgs_by_draw[dk] = ucwp_imgs | ui_imgs

    # Reconstruct raw pair images & u0 failure masks independently
    pair_imgs = {}
    bank_by_draw = {}
    u0_fail = {}
    for dk in DRAWS:
        bank = designs[dk]["control_K8_N256"]
        ordered_pks = []
        ordered_y12 = []
        bmap = {}
        for comp, plist in sorted(bank.items()):
            s = set()
            for r in plist:
                q1, i1, q2, i2 = r[0], str(r[1]), r[2], str(r[3])
                pk = pair_key(q1, q2)
                pair_imgs[pk] = (i1, i2)
                s.add(pk)
                ordered_pks.append(pk)
                ordered_y12.append((v2i[norm_ans(raw_q[q1]["answer"])], v2i[norm_ans(raw_q[q2]["answer"])]))
            bmap[comp] = s
        bank_by_draw[dk] = bmap
        for sd in SEEDS:
            z = np.load(os.path.join(A51C2, "predictions", f"CONTROLLED__MUL__s{sd}__e10.npz"))
            p1, p2 = z[f"fit_{dk}_p1"], z[f"fit_{dk}_p2"]
            for idx, (pk, (y1, y2)) in enumerate(zip(ordered_pks, ordered_y12)):
                u0_fail[(sd, dk, pk)] = not ((int(p1[idx]) == y1) and (int(p2[idx]) == y2))

    # Full audit of genuine bundle
    clean_stats = audit_bundle(bundle, pair_imgs, probe_imgs_by_draw, ret_imgs, u0_fail, bank_by_draw)
    validate_bundle(clean_stats)

    # Check Family A 100% target coverage & 1:1 role counterbalancing
    for dk in DRAWS:
        fa_d = [r for r in bundle["family_a_interventions"] if r["draw"] == dk and r["seed"] == SEEDS[0]]
        assert len(fa_d) == 64, f"Expected 64 FA interventions per draw/seed, got {len(fa_d)}"
        all_tgts = {pk for r in fa_d for pk in r["target_pair_keys"]}
        assert len(all_tgts) == 256, f"Expected 256 unique target pairs in {dk}, got {len(all_tgts)}"
        fc = collections.Counter(r["focal_comp"] for r in fa_d)
        ac = collections.Counter(r["alt_comp"] for r in fa_d)
        assert set(fc.values()) == {2} and set(ac.values()) == {2}

    # Check Family B complete partition of all 5*3*32 = 480 (seed, draw, comp) triples
    seen_fb = set()
    for r in bundle["family_b_b60p4"]:
        key = (r["seed"], r["draw"], r["focal_comp"])
        assert key not in seen_fb
        seen_fb.add(key)
    for r in bundle["family_b_b62p2"]:
        key = (r["seed"], r["draw"], r["focal_comp"])
        assert key not in seen_fb
        seen_fb.add(key)
    for r in bundle["family_b_infeasible"]:
        key = (r["seed"], r["draw"], r["focal_comp"])
        assert key not in seen_fb
        seen_fb.add(key)
        # Verify infeasibility genuinely holds
        sd, dk, fc = r["seed"], r["draw"], r["focal_comp"]
        pr = r["predicate"]
        n_fc = sum(1 for pk in bank_by_draw[dk][fc] if u0_fail[(sd, dk, pk)])
        assert n_fc == r["focal_n_failures_u0"]
        if r["b62p2_infeasible_reason"] == "FOCAL_LT_2_FAILURES":
            assert n_fc < 2
        else:
            comp_to_p = {comp: plist[0][5] for comp, plist in designs[dk]["control_K8_N256"].items()}
            same_p_alts = [c for c in bank_by_draw[dk] if c != fc and comp_to_p[c] == pr]
            assert all(sum(1 for pk in bank_by_draw[dk][a] if u0_fail[(sd, dk, pk)]) < 2 for a in same_p_alts)
    assert len(seen_fb) == len(SEEDS) * len(DRAWS) * 32

    # Check reference checkpoints exist & A5-2B overlaps match
    for sd in SEEDS:
        for u in (80, 160):
            assert os.path.exists(os.path.join(A52A_DIR, "checkpoints", f"REPLAY128__s{sd}__u{u}.pt"))
    for r in bundle["family_a_interventions"][:16]:
        dk = r["draw"]
        tset = set(r["target_pair_keys"])
        for an, cnt in r["references"]["direct_target_overlap_counts"].items():
            arm_pks = {pair_key(x[0], x[1]) for x in a52b["draws"][dk]["arms"][an]}
            assert len(tset & arm_pks) == cnt

    # Check exact deduplication arithmetic
    fa_ids = {r["local_arm_id"] for r in bundle["family_a_interventions"]} | {r["distant_arm_id"] for r in bundle["family_a_interventions"]}
    fb4_ids = {r["local_arm_id"] for r in bundle["family_b_b60p4"]} | {r["distant_arm_id"] for r in bundle["family_b_b60p4"]}
    fb2_ids = {r["local_arm_id"] for r in bundle["family_b_b62p2"]} | {r["distant_arm_id"] for r in bundle["family_b_b62p2"]}
    assert len(fa_ids) == bld["counts"]["family_a_unique_arms"]
    assert len(fa_ids | fb4_ids | fb2_ids) == len(bundle["unique_arms"])

    # ------------------------------------------------------------------
    # 8 GENUINE ARTIFACT MUTATION REJECTION TESTS
    # ------------------------------------------------------------------
    mutations = {}

    def run_mut(name: str, expected_reason: str, mutate_fn) -> None:
        mb = copy.deepcopy(bundle)
        mutate_fn(mb)
        ms = audit_bundle(mb, pair_imgs, probe_imgs_by_draw, ret_imgs, u0_fail, bank_by_draw)
        try:
            validate_bundle(ms)
            raise AssertionError(f"Mutation {name} was NOT rejected!")
        except A71AError as e:
            assert e.reason == expected_reason, f"Mutation {name}: expected {expected_reason}, got {e.reason}"
            mutations[name] = {"rejected": True, "reason": e.reason}

    def m_shared_core(mb):
        rec = mb["family_a_interventions"][0]
        arm_by_id = {v["arm_id"]: v for v in mb["unique_arms"].values()}
        arm_by_id[rec["distant_arm_id"]]["pair_keys"][0] = arm_by_id[rec["distant_arm_id"]]["pair_keys"][1]

    def m_focal_in_core(mb):
        rec = mb["family_a_interventions"][0]
        arm_by_id = {v["arm_id"]: v for v in mb["unique_arms"].values()}
        arm_by_id[rec["local_arm_id"]]["pairs"][0][2] = rec["focal_comp"]

    def m_pred_imb(mb):
        rec = mb["family_a_interventions"][0]
        arm_by_id = {v["arm_id"]: v for v in mb["unique_arms"].values()}
        other_p = next(p for p in PREDS if p != rec["predicate"])
        arm_by_id[rec["local_arm_id"]]["pairs"][0][3] = other_p

    def m_target_leak(mb):
        rec = mb["family_a_interventions"][0]
        arm_by_id = {v["arm_id"]: v for v in mb["unique_arms"].values()}
        arm_by_id[rec["local_arm_id"]]["pair_keys"][60] = rec["target_pair_keys"][0]

    def m_img_disjoint(mb):
        rec = mb["family_a_interventions"][0]
        arm_by_id = {v["arm_id"]: v for v in mb["unique_arms"].values()}
        arm_by_id[rec["local_arm_id"]]["pair_keys"][1] = arm_by_id[rec["local_arm_id"]]["pair_keys"][0]
        arm_by_id[rec["distant_arm_id"]]["pair_keys"][1] = arm_by_id[rec["distant_arm_id"]]["pair_keys"][0]

    def m_sched_parity(mb):
        sk = next(iter(mb["schedules"]))
        mb["schedules"][sk][0][0] = mb["schedules"][sk][0][1]

    def m_mastered_in_fb(mb):
        # Inject a u0-mastered pair from alt_comp (outside target & outside arm) into local's failure block
        arm_by_id = {v["arm_id"]: v for v in mb["unique_arms"].values()}
        for rec in mb["family_b_b60p4"]:
            sd, dk = rec["seed"], rec["draw"]
            la = arm_by_id[rec["local_arm_id"]]
            da = arm_by_id[rec["distant_arm_id"]]
            used = set(la["pair_keys"]) | set(da["pair_keys"]) | set(rec["target_pair_keys"])
            cand = [pk for pk in sorted(bank_by_draw[dk][rec["alt_comp"]]) if (pk not in used) and (not u0_fail[(sd, dk, pk)])]
            if cand:
                la["pair_keys"][60] = cand[0]
                return
        raise AssertionError("No unused mastered alt pair found for mutation test")

    def m_size_pooling(mb):
        mb["family_b_b62p2"][0]["shared_core_size"] = 60

    run_mut("SHARED_CORE_MISMATCH", "SHARED_CORE_MISMATCH", m_shared_core)
    run_mut("FOCAL_ALT_IN_SHARED_CORE", "FOCAL_ALT_IN_SHARED_CORE", m_focal_in_core)
    run_mut("PREDICATE_IMBALANCE", "PREDICATE_IMBALANCE", m_pred_imb)
    run_mut("TARGET_LEAKAGE", "TARGET_LEAKAGE", m_target_leak)
    run_mut("IMAGE_DISJOINTNESS_VIOLATION", "IMAGE_DISJOINTNESS_VIOLATION", m_img_disjoint)
    run_mut("SCHEDULE_PARITY_VIOLATION", "SCHEDULE_PARITY_VIOLATION", m_sched_parity)
    run_mut("MASTERED_IN_FAILURE_BLOCK", "MASTERED_IN_FAILURE_BLOCK", m_mastered_in_fb)
    run_mut("SUBSTITUTION_SIZE_POOLING", "SUBSTITUTION_SIZE_POOLING", m_size_pooling)

    receipt = {
        "schema_version": "paper_a_a7_1a_verify_receipt_v1",
        "stage": "A7-1A",
        "date": "2027-01-01",
        "status": "A7_1A_VERIFY_PASS",
        "generated_by": "acmmm/paper_a/a7_1a_verify.py",
        "script_sha256": sha256_file(__file__),
        "zero_production_imports": True,
        "protocol_sha256_verified": proto_sha,
        "private_bundle_sha256_verified": bld["private_bundle_sha256"],
        "clean_audit_stats": clean_stats,
        "coverage_checks": {
            "family_a_unique_targets_per_draw": 256,
            "family_a_total_draw_pairs": 768,
            "family_a_unique_arms": len(fa_ids),
            "family_b_total_triples_partitioned": len(seen_fb),
            "family_b_b60p4_arms": len(fb4_ids),
            "family_b_b62p2_arms": len(fb2_ids),
            "total_unique_arms_dedup": len(bundle["unique_arms"]),
        },
        "mutation_tests": mutations,
        "n_mutations_passed": len(mutations),
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(os.path.join(R_DIR, "A7_1A_VERIFY_RECEIPT.json"), "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"A7_1A_VERIFY_PASS: mutations={len(mutations)}/8, uniq_arms={len(bundle['unique_arms'])}, elapsed={receipt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
