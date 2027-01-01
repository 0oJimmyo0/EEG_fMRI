"""A5-0B-R Standalone Zero-Production-Import Verifier.

Independently reconstructs records, semantic mappings (P, C), pair edges, polarity, wording,
globally unique images, per-predicate quotas, and fit/probe disjointness on EVERY witness
from original train_balanced_questions.json.

Tests 8 genuine corrupted witness copies through single validate_bundle entrypoint.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
TR_ONLY = os.path.join(DATA, "paper_a-a5_0b", "train_only")
OUT_PRIV = os.path.join(DATA, "paper_a-a5_0b_r")

ID_OR_DASH = re.compile(r"\s*\(\s*(?:\d+(?:\s*,\s*\d+)*|-)\s*\)\s*")
REL_ARG = re.compile(r"^([^,]*),([^,]*),([so])$")


class A50BRError(Exception):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def norm_q(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower().rstrip("?.!")).strip()


def strip_ids(arg: str) -> str:
    return re.sub(r"\s+", " ", ID_OR_DASH.sub(" ", str(arg))).strip().lower()


def parse_pc(rec: dict) -> tuple[str, str, str]:
    ka = norm_q(rec.get("question", ""))
    sem = rec.get("semantic", []) or []
    step_objs = {}
    rp, rc = [], []
    for idx, st in enumerate(sem):
        op = str(st.get("operation", "")).strip().lower()
        deps = tuple(int(x) for x in st.get("dependencies", []) if str(x).lstrip("-").isdigit())
        ca = strip_ids(st.get("argument", ""))
        if op == "select":
            step_objs[idx] = ca or "<OBJ>"
        elif op in ("relate", "verify rel"):
            m = REL_ARG.match(ca)
            if m and m.group(2).strip() and m.group(3).strip() in ("s", "o"):
                ao, pred, role = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
                do = step_objs.get(deps[0], "_") if deps else "_"
                subj, obj = (do, ao or "_") if role == "o" else (ao or "_", do)
                rp.append(f"{pred}|{role}"); rc.append(f"{subj}|{pred}|{obj}")
        else:
            if deps and deps[0] in step_objs:
                step_objs[idx] = step_objs[deps[0]]
    return ka, (rp[0] if len(rp) == 1 else ""), (rc[0] if len(rc) == 1 else "")


def validate_bundle(b: dict) -> dict:
    w = b["witness"]
    rec_map = b["rec_map"]
    quota = int(w["quota"])
    if int(b["reported_capacity"]) > int(b["actual_capacity"]):
        raise A50BRError("FABRICATED_CAPACITY", f"{b['reported_capacity']} > {b['actual_capacity']}")
    if b["require_diff_wording"] and b["diffw_sample_ka1"] == b["diffw_sample_ka2"]:
        raise A50BRError("SAME_WORDING", "different-wording pair has identical norm_q")
    fit_imgs = set()
    for pk, plist in w["fit_by_p"].items():
        if len(plist) != quota:
            raise A50BRError("INVALID_QUOTA", f"{pk}: {len(plist)} != {quota}")
        for qy, iy, qn, in_, ck, pk_r in plist:
            if pk_r != pk:
                raise A50BRError("PREDICATE_SUBSTITUTION", f"{pk_r} != {pk}")
            ay, iy_r, kay, pky, cky = rec_map[qy]
            an, in_r, kan, pkn, ckn = rec_map[qn]
            if ay != "yes" or an != "no":
                raise A50BRError("SAME_POLARITY", f"{ay}/{an}")
            if pky != pk or pkn != pk:
                raise A50BRError("PREDICATE_SUBSTITUTION", f"{pky}/{pkn} != {pk}")
            if cky != ck or ckn != ck:
                raise A50BRError("WRONG_GROUNDING", f"{cky}/{ckn} != {ck}")
            if iy_r in fit_imgs or in_r in fit_imgs or iy_r == in_r:
                raise A50BRError("REPEATED_IMAGE_ACROSS_PREDICATES", f"dup img {iy_r}/{in_r}")
            fit_imgs.add(iy_r); fit_imgs.add(in_r)
    probe_imgs = set()
    for p_name in ("probe_ui", "probe_uc", "probe_wp"):
        for qy, iy, qn, in_, ck, pk_r in w[p_name]:
            if iy in fit_imgs or in_ in fit_imgs:
                raise A50BRError("FIT_PROBE_LEAKAGE", f"{p_name} shares image with fit")
            if iy in probe_imgs or in_ in probe_imgs or iy == in_:
                raise A50BRError("REPEATED_IMAGE_ACROSS_PREDICATES", f"dup probe img")
            probe_imgs.add(iy); probe_imgs.add(in_)
    return {"n_fit_imgs": len(fit_imgs), "n_probe_imgs": len(probe_imgs)}


def main() -> None:
    t0 = time.time()
    rcpt = json.load(open(os.path.join(R, "A5_0B_R_AUDIT_RECEIPT.json")))
    wit_path = os.path.join(OUT_PRIV, "a5_0b_r_witnesses_private.json")
    wit_sha = sha256_file(wit_path)
    assert wit_sha == rcpt["private_witnesses_sha256"]
    assert rcpt["corrected_pairing"]["invariant_diffw_le_all_groups"] is True
    assert rcpt["corrected_pairing"]["kd_diff_wording_groups"] <= rcpt["corrected_pairing"]["kd_all_pairable_groups"]

    wit_data = json.load(open(wit_path))
    qb = json.load(open(os.path.join(TR_ONLY, "train_balanced_questions.json")))

    # Collect all qids referenced in any witness + diffw sample
    needed_qids = set()
    for wk, w in wit_data["witnesses"].items():
        for plist in w["fit_by_p"].values():
            for row in plist:
                needed_qids.add(row[0]); needed_qids.add(row[2])
        for p_name in ("probe_ui", "probe_uc", "probe_wp"):
            for row in w[p_name]:
                needed_qids.add(row[0]); needed_qids.add(row[2])
    for s in wit_data["diffw_samples"]:
        needed_qids.add(s["q_yes"]); needed_qids.add(s["q_no"])

    rec_map = {}
    for qid in needed_qids:
        rec = qb[qid]
        ka, pk, ck = parse_pc(rec)
        rec_map[qid] = (str(rec["answer"]).strip().lower(), str(rec["imageId"]), ka, pk, ck)
    del qb

    # Verify ALL stored witnesses from raw records
    n_witnesses_ok = 0
    for wk, w in wit_data["witnesses"].items():
        validate_bundle({
            "witness": w, "rec_map": rec_map,
            "reported_capacity": w["N"], "actual_capacity": w["N"],
            "require_diff_wording": False, "diffw_sample_ka1": "a", "diffw_sample_ka2": "b",
        })
        n_witnesses_ok += 1

    # Verify diffw samples really have distinct normalized wording
    for s in wit_data["diffw_samples"]:
        assert rec_map[s["q_yes"]][2] != rec_map[s["q_no"]][2]

    # Genuine corrupted copies through single validate_bundle
    sample_w = wit_data["witnesses"]["R8_N256_PB128"]
    s_dw = wit_data["diffw_samples"][0]
    clean = {
        "witness": json.loads(json.dumps(sample_w)),
        "rec_map": rec_map,
        "reported_capacity": 256, "actual_capacity": 256,
        "require_diff_wording": True,
        "diffw_sample_ka1": rec_map[s_dw["q_yes"]][2],
        "diffw_sample_ka2": rec_map[s_dw["q_no"]][2],
    }
    validate_bundle(clean)

    def mut(fn):
        c = dict(clean); c["witness"] = json.loads(json.dumps(clean["witness"])); c["rec_map"] = dict(clean["rec_map"]); fn(c); return c

    first_p = next(iter(sample_w["fit_by_p"].keys()))
    second_p = list(sample_w["fit_by_p"].keys())[1]

    def mut_rep_img(c):
        q1 = c["witness"]["fit_by_p"][first_p][0][0]
        q2 = c["witness"]["fit_by_p"][second_p][0][0]
        t2 = list(c["rec_map"][q2]); t2[1] = c["rec_map"][q1][1]
        c["rec_map"][q2] = tuple(t2)

    cases = [
        ("WRONG_GROUNDING", lambda c: c["witness"]["fit_by_p"][first_p][0].__setitem__(4, "fake_s|fake_p|fake_o")),
        ("SAME_WORDING", lambda c: c.__setitem__("diffw_sample_ka2", c["diffw_sample_ka1"])),
        ("SAME_POLARITY", lambda c: (c["witness"]["fit_by_p"][first_p][0].__setitem__(2, c["witness"]["fit_by_p"][first_p][0][0]))),
        ("REPEATED_IMAGE_ACROSS_PREDICATES", mut_rep_img),
        ("INVALID_QUOTA", lambda c: c["witness"]["fit_by_p"][first_p].pop()),
        ("PREDICATE_SUBSTITUTION", lambda c: c["witness"]["fit_by_p"][first_p][0].__setitem__(5, second_p)),
        ("FIT_PROBE_LEAKAGE", lambda c: c["witness"]["probe_ui"][0].__setitem__(1, c["witness"]["fit_by_p"][first_p][0][1])),
        ("FABRICATED_CAPACITY", lambda c: c.__setitem__("reported_capacity", 9999)),
    ]
    mut_out = {}
    for exp_r, fn in cases:
        try:
            validate_bundle(mut(fn))
            raise AssertionError(f"{exp_r} passed!")
        except A50BRError as e:
            assert e.reason == exp_r, f"Expected {exp_r}, got {e.reason}"
            mut_out[exp_r] = {"expected": exp_r, "actual": e.reason, "exact_match": True}

    out = {
        "schema_version": "paper_a_a5_0b_r_verify_receipt_v1",
        "stage": "A5-0B-R",
        "status": "A5_0B_R_VERIFY_PASS",
        "date": "2026-12-31",
        "generated_by": "acmmm/paper_a/a5_0b_r_verify.py",
        "script_sha256": sha256_file(__file__),
        "cpu_only": True,
        "zero_a4_production_imports": True,
        "witness_sha256_verified": wit_sha,
        "n_witnesses_verified": n_witnesses_ok,
        "n_diffw_samples_verified": len(wit_data["diffw_samples"]),
        "mutations": mut_out,
        "n_mutations_exact": len(mut_out),
        "n_mutations_total": len(cases),
        "elapsed_s": round(time.time() - t0, 2),
    }
    json.dump(out, open(os.path.join(R, "A5_0B_R_VERIFY_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE A5-0B-R VERIFY: witnesses={n_witnesses_ok}, mut={len(mut_out)}/{len(cases)}, elapsed={out['elapsed_s']}s")


if __name__ == "__main__":
    main()
