"""A3-11A-R3 independent zero-production-import verifier.

Replays raw alignments.zip, private manifest, and build receipt directly through a SINGLE
full verifier function `verify_bundle(raw, manifest, receipt)` across ALL 3 assignments x
8 schedules = 24 schedules.

Injects 7 actual corrupted manifest/schedule/receipt mutations through `verify_bundle(...)`
and asserts each is rejected with its exact intended reason string.
"""
from __future__ import annotations

import collections
import copy
import hashlib
import json
import math
import os
import re
import time
import zipfile

import numpy as np

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
ZIP_PATH = os.path.join(DATA, "paper_a-a3_11a", "raw_meta", "alignments.zip")

COMMANDS = ["bin", "lay", "place", "set"]
COLORS = ["blue", "green", "red", "white"]
STATE_ORDER = ["00", "01", "10", "11"]
ATTR_CHANCE = {"prep": 0.25, "let": 0.04, "dig": 0.10, "adv": 0.25}


def parse_raw() -> dict:
    pat = re.compile(r"^alignments/(s\d+)/([a-z0-9]+)\.align$")
    out = {}
    with zipfile.ZipFile(ZIP_PATH) as z:
        for n in sorted(z.namelist()):
            m = pat.match(n)
            if not m:
                continue
            lines = z.read(n).decode("utf-8", "replace").strip().splitlines()
            words = []
            file_end = None
            for ln in lines:
                a, b, w = ln.strip().split()
                file_end = int(b)
                if w.lower() not in ("sil", "sp"):
                    words.append(w.lower())
            out[(m.group(1), m.group(2))] = {
                "spk": m.group(1),
                "code": m.group(2),
                "cmd": words[0],
                "col": words[1],
                "prep": words[2],
                "let": words[3],
                "dig": words[4],
                "adv": words[5],
                "end_sample": file_end,
            }
    return out


def block_sig(b: dict) -> tuple:
    codes = tuple(sorted(r["code"] for cr in b["cells"].values() for r in cr))
    return (b["spk"], codes)


def build_block_supports(b: dict, raw: dict) -> tuple[bool, str, list[dict], list[dict]]:
    c0, c1 = b["cmd_pair"]
    k0, k1 = b["col_pair"]
    C = []
    for c in (c0, c1):
        for k in (k0, k1):
            pair = b["cells"][f"{c}_{k}"]
            if len(pair) != 2:
                return False, "cell_size_error", [], []
            if pair[0]["code"] == pair[1]["code"]:
                return False, "self_pair_error", [], []
            key0 = (b["spk"], pair[0]["code"])
            key1 = (b["spk"], pair[1]["code"])
            if key0 not in raw or key1 not in raw:
                return False, "missing_raw_recording", [], []
            C.append([raw[key0], raw[key1]])

    def mk_row(a, v, st_expected):
        if a["code"] == v["code"]:
            return None, "self_pair_error"
        yc = int(a["cmd"] != v["cmd"])
        yk = int(a["col"] != v["col"])
        st_true = f"{yc}{yk}"
        if st_true != st_expected:
            return None, "conditional_label_mismatch"
        return {"a": a, "v": v, "state": st_true, "yC": yc, "yK": yk}, "ok"

    q0, q1 = [], []
    for ci in range(4):
        for r0, r1 in ((C[ci][0], C[ci][1]), (C[ci][1], C[ci][0])):
            rr, msg = mk_row(r0, r1, "00")
            if rr is None:
                return False, msg, [], []
            q0.append(rr)
    for (i, j) in ((0, 3), (1, 2)):
        for ri in (0, 1):
            for r0, r1 in ((C[i][ri], C[j][ri]), (C[j][ri], C[i][ri])):
                rr, msg = mk_row(r0, r1, "11")
                if rr is None:
                    return False, msg, [], []
                q0.append(rr)
    for (i, j) in ((0, 1), (2, 3)):
        for ri in (0, 1):
            for r0, r1 in ((C[i][ri], C[j][ri]), (C[j][ri], C[i][ri])):
                rr, msg = mk_row(r0, r1, "01")
                if rr is None:
                    return False, msg, [], []
                q1.append(rr)
    for (i, j) in ((0, 2), (1, 3)):
        for ri in (0, 1):
            for r0, r1 in ((C[i][ri], C[j][ri]), (C[j][ri], C[i][ri])):
                rr, msg = mk_row(r0, r1, "10")
                if rr is None:
                    return False, msg, [], []
                q1.append(rr)
    return True, "ok", q0, q1


def verify_bundle(raw: dict, manifest: dict, receipt: dict) -> tuple[bool, str, dict]:
    if len(raw) != 34000:
        return False, "raw_alignment_count_error", {}
    if {v["end_sample"] for v in raw.values()} != {74500}:
        return False, "timestamp_end_sample_error", {}

    fit_s = set(manifest["fit_speakers"])
    dev_s = set(manifest["dev_speakers"])
    eval_s = set(manifest["eval_speakers"])
    if (len(fit_s), len(dev_s), len(eval_s)) != (20, 3, 10):
        return False, "speaker_role_count_error", {}
    if (fit_s & dev_s) or (fit_s & eval_s) or (dev_s & eval_s) or ("s21" in (fit_s | dev_s | eval_s)):
        return False, "speaker_role_overlap_or_s21", {}

    max_p_err_all = 0.0
    max_grad_all = 0.0
    n_sched_ok = 0

    for ag in range(3):
        akey = f"assign{ag}"
        ap = manifest["assignments"][akey]
        k20, k200, sched = ap["k20_blocks"], ap["k200_blocks"], ap["schedule"]

        if len(k20) != 20 or len(k200) != 200:
            return False, "block_count_error", {}

        # Build supports first so self-pairs / label errors inside blocks are caught directly
        k20_sup = []
        for b in k20:
            ok, msg, q0, q1 = build_block_supports(b, raw)
            if not ok:
                return False, msg, {}
            k20_sup.append((q0, q1))
        k200_sup = []
        for b in k200:
            ok, msg, q0, q1 = build_block_supports(b, raw)
            if not ok:
                return False, msg, {}
            k200_sup.append((q0, q1))

        # Check nesting k20 subset k200
        sig20 = {block_sig(b) for b in k20}
        sig200 = {block_sig(b) for b in k200}
        if not sig20.issubset(sig200):
            return False, "nesting_violation", {}

        # Recording disjointness in k200
        seen_recs = set()
        for b in k200:
            for cr in b["cells"].values():
                for r in cr:
                    key = (b["spk"], r["code"])
                    if key in seen_recs:
                        return False, "duplicate_recording_in_k200", {}
                    seen_recs.add(key)

        # Exact speaker & cmd/col incidence balance
        for blks, per_spk, cc in ((k20, 1, 10), (k200, 10, 100)):
            sc = collections.Counter(b["spk"] for b in blks)
            if set(sc.keys()) != fit_s or any(v != per_spk for v in sc.values()):
                return False, "speaker_incidence_error", {}
            cmd_c = collections.Counter(c for b in blks for c in b["cmd_pair"])
            col_c = collections.Counter(k for b in blks for k in b["col_pair"])
            if set(cmd_c.keys()) != set(COMMANDS) or any(v != cc for v in cmd_c.values()):
                return False, "command_incidence_error", {}
            if set(col_c.keys()) != set(COLORS) or any(v != cc for v in col_c.values()):
                return False, "color_incidence_error", {}

        # Background coverage
        bg_groups = sched["bg_groups"]
        flat_bg = [x for g in bg_groups for x in g]
        if len(bg_groups) != 20 or any(len(g) != 10 for g in bg_groups) or len(set(flat_bg)) != 200 or set(flat_bg) != set(range(200)):
            return False, "background_coverage_error", {}
        if len(sched["upd_bg_group"]) != 200 or any(c != 10 for c in collections.Counter(sched["upd_bg_group"]).values()):
            return False, "background_update_error", {}

        # Schedule length, repeat counts, speaker parity
        upd20, upd200 = sched["upd_k20"], sched["upd_k200"]
        if len(upd20) != 200 or len(upd200) != 200:
            return False, "schedule_length_error", {}
        if any(c != 10 for c in collections.Counter(upd20).values()) or any(c != 1 for c in collections.Counter(upd200).values()):
            return False, "schedule_repeat_error", {}
        if not all(k20[a]["spk"] == k200[b]["spk"] for a, b in zip(upd20, upd200)):
            return False, "schedule_speaker_parity_mismatch", {}

        # Nuisance summary match vs build receipt
        for bname, sups in (("k200", k200_sup), ("k20", k20_sup)):
            all_rows = [r for q0, q1 in sups for r in (q0 + q1)]
            max_dev = 0.0
            for attr, ch in ATTR_CHANCE.items():
                for st in STATE_ORDER:
                    sub = [r for r in all_rows if r["state"] == st]
                    mr = float(np.mean([r["a"][attr] == r["v"][attr] for r in sub]))
                    max_dev = max(max_dev, abs(mr - ch))
            claimed = receipt["assignments_summary"][akey][f"{bname}_max_cat_dev"]
            if abs(max_dev - claimed) > 1e-12:
                return False, "nuisance_report_mismatch", {}

        # Verify ALL 8 schedules for this assignment (24 total)
        for k_name, upd, sups in (("k20", upd20, k20_sup), ("k200", upd200, k200_sup)):
            for direction in ("up", "down"):
                for alpha in (0.01, 0.10):
                    p_emp = np.zeros(4, dtype=np.float64)
                    g = {(slot, yk): collections.defaultdict(float) for slot in ("a", "v") for yk in ("yC", "yK")}
                    n_pres = 0
                    total_w = 0.0
                    for t in range(200):
                        for bi in bg_groups[sched["upd_bg_group"][t]]:
                            w = (1.0 - alpha) / (200.0 * 160.0)
                            for r in k200_sup[bi][0 if direction == "up" else 1]:
                                p_emp[STATE_ORDER.index(r["state"])] += w
                                total_w += w
                                n_pres += 1
                                for slot in ("a", "v"):
                                    rk = (r[slot]["spk"], r[slot]["code"])
                                    g[(slot, "yC")][rk] += w * (r["yC"] - 0.5)
                                    g[(slot, "yK")][rk] += w * (r["yK"] - 0.5)
                        w = alpha / (200.0 * 16.0)
                        for r in sups[upd[t]][1 if direction == "up" else 0]:
                            p_emp[STATE_ORDER.index(r["state"])] += w
                            total_w += w
                            n_pres += 1
                            for slot in ("a", "v"):
                                rk = (r[slot]["spk"], r[slot]["code"])
                                g[(slot, "yC")][rk] += w * (r["yC"] - 0.5)
                                g[(slot, "yK")][rk] += w * (r["yK"] - 0.5)

                    if n_pres != 35200 or abs(total_w - 1.0) > 1e-12:
                        return False, "presentation_or_weight_error", {}
                    p_ref = (
                        np.array([(1 - alpha) / 2, alpha / 2, alpha / 2, (1 - alpha) / 2])
                        if direction == "up"
                        else np.array([alpha / 2, (1 - alpha) / 2, (1 - alpha) / 2, alpha / 2])
                    )
                    perr = float(np.max(np.abs(p_emp - p_ref)))
                    if perr > 1e-12:
                        return False, "state_mass_error", {}
                    max_p_err_all = max(max_p_err_all, perr)

                    # All 16 Boolean risks & singleton check
                    Cbits = np.array([0, 0, 1, 1], dtype=int)
                    Kbits = np.array([0, 1, 0, 1], dtype=int)
                    zc, zk = [], []
                    for code in range(16):
                        tb = np.array([(code >> (3 - i)) & 1 for i in range(4)], dtype=int)
                        if abs(float(np.sum(p_emp * (tb != Cbits)))) < 1e-12:
                            zc.append("".join(map(str, tb)))
                        if abs(float(np.sum(p_emp * (tb != Kbits)))) < 1e-12:
                            zk.append("".join(map(str, tb)))
                    skey = f"{akey}|{k_name}|{direction}|a{alpha:.2f}"
                    sc = receipt["schedules"][skey]
                    if zc != ["0011"] or zk != ["0101"] or sc["zero_risk_C"] != zc or sc["zero_risk_K"] != zk:
                        return False, "boolean_risk_mismatch", {}

                    # Convexity certificate (zero gradient at s=0 in both slots & both targets)
                    mg = max(max(abs(v) for v in d.values()) for d in g.values())
                    max_grad_all = max(max_grad_all, mg)
                    if mg > 1e-12 or (not sc["convex_nll_ge_ln2_certified"]) or abs(sc["max_abs_recording_gradient_at_zero"] - mg) > 1e-12:
                        return False, "convexity_certificate_mismatch", {}

                    n_sched_ok += 1

    return True, "ok", {
        "n_schedules_verified": n_sched_ok,
        "max_p_err_all_24": float(max_p_err_all),
        "max_abs_recording_gradient_at_zero_all_24": float(max_grad_all),
    }


def main() -> None:
    t0 = time.time()
    rec_path = os.path.join(R, "A3_11A_R3_BUILD_RECEIPT.json")
    receipt = json.load(open(rec_path))
    manifest = json.load(open(receipt["manifest_path"]))
    raw = parse_raw()

    ok, msg, stats = verify_bundle(raw, manifest, receipt)
    if not ok:
        raise SystemExit(f"CLEAN BUNDLE FAILED: {msg}")

    # 7 ACTUAL CORRUPTED MANIFEST/SCHEDULE/RECEIPT INJECTIONS THROUGH verify_bundle(...)
    tests = []

    def run_mut(name: str, mutate_fn, expected_reason: str):
        m = copy.deepcopy(manifest)
        r = copy.deepcopy(receipt)
        mutate_fn(m, r)
        mok, mmsg, _ = verify_bundle(raw, m, r)
        tests.append({
            "mutation": name,
            "expected_reason": expected_reason,
            "actual_reason": mmsg,
            "rejected": not mok,
            "exact_reason_ok": (not mok) and (mmsg == expected_reason),
        })

    # 1. Schedule speaker parity swap
    def mut_sched(m, r):
        ap = m["assignments"]["assign0"]
        u = ap["schedule"]["upd_k20"]
        k20 = ap["k20_blocks"]
        j = next(i for i in range(1, 200) if k20[u[i]]["spk"] != k20[u[0]]["spk"])
        u[0], u[j] = u[j], u[0]
    run_mut("corrupted_schedule_parity", mut_sched, "schedule_speaker_parity_mismatch")

    # 2. Background coverage duplicate
    def mut_bg(m, r):
        bg = m["assignments"]["assign0"]["schedule"]["bg_groups"]
        bg[0][0] = bg[1][0]
    run_mut("corrupted_background", mut_bg, "background_coverage_error")

    # 3. Broken nesting (replace k20[0] cell recording with another valid recording from same speaker & cell? Or copy k200[199] code -> break nesting)
    def mut_nest(m, r):
        # Swap a k20 block's cells with a valid block from same speaker outside k200
        a0 = m["assignments"]["assign0"]
        k20_0 = a0["k20_blocks"][0]
        spk = k20_0["spk"]
        used = {x["code"] for b in a0["k200_blocks"] if b["spk"] == spk for cr in b["cells"].values() for x in cr}
        c0, c1 = k20_0["cmd_pair"]
        k0, k1 = k20_0["col_pair"]
        cell_key = f"{c0}_{k0}"
        repl = next(v["code"] for (sp, _), v in raw.items() if sp == spk and v["cmd"] == c0 and v["col"] == k0 and v["code"] not in used)
        k20_0["cells"][cell_key][0]["code"] = repl
    run_mut("corrupted_nesting", mut_nest, "nesting_violation")

    # 4. Self-pair inside a block cell
    def mut_self(m, r):
        b0 = m["assignments"]["assign0"]["k20_blocks"][0]
        ck = next(iter(b0["cells"].keys()))
        b0["cells"][ck][1]["code"] = b0["cells"][ck][0]["code"]
    run_mut("corrupted_self_pair", mut_self, "self_pair_error")

    # 5. Tampered Boolean risk in receipt
    def mut_bool(m, r):
        r["schedules"]["assign0|k200|up|a0.10"]["zero_risk_C"] = ["0101"]
    run_mut("corrupted_bool_risk", mut_bool, "boolean_risk_mismatch")

    # 6. Tampered convexity certificate in receipt
    def mut_conv(m, r):
        r["schedules"]["assign0|k200|down|a0.01"]["max_abs_recording_gradient_at_zero"] = 0.01
    run_mut("corrupted_convexity_receipt", mut_conv, "convexity_certificate_mismatch")

    # 7. Tampered nuisance summary in receipt
    def mut_nuis(m, r):
        r["assignments_summary"]["assign0"]["k200_max_cat_dev"] += 0.01
    run_mut("corrupted_nuisance_receipt", mut_nuis, "nuisance_report_mismatch")

    all_mut_ok = all(t["exact_reason_ok"] for t in tests)
    checks = {
        "raw_alignments_34000": len(raw) == 34000,
        "all_24_schedules_reconstructed_from_raw": stats["n_schedules_verified"] == 24,
        "all_24_state_mass_exact": stats["max_p_err_all_24"] <= 1e-12,
        "all_24_convexity_gradient_zero": stats["max_abs_recording_gradient_at_zero_all_24"] <= 1e-12,
        "all_7_full_verifier_mutations_rejected_for_intended_reason": all_mut_ok,
    }
    status = "A3_11A_R3_VERIFY_VERIFIED" if all(checks.values()) else "A3_11A_R3_VERIFY_FAILED"
    out = {
        "schema_version": "paper_a_a3_11a_r3_verify_receipt_v1",
        "status": status,
        "date": "2026-12-28",
        "zero_production_imports": True,
        "checks": checks,
        "stats": stats,
        "mutations": tests,
        "elapsed_s": time.time() - t0,
    }
    out_path = os.path.join(R, "A3_11A_R3_VERIFY_RECEIPT.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print(f"STATUS={status} n_sched={stats['n_schedules_verified']} max_p_err={stats['max_p_err_all_24']:.3e} max_grad={stats['max_abs_recording_gradient_at_zero_all_24']:.3e} mut_ok={sum(t['exact_reason_ok'] for t in tests)}/7 wall={time.time()-t0:.1f}s")
    if status != "A3_11A_R3_VERIFY_VERIFIED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
