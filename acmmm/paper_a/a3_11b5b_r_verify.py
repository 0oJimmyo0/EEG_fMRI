"""A3-11B5B-R Task 2 — Repaired independent verifier (ZERO production imports).

Uses a SINGLE validation entrypoint `validate_bundle(bundle)` invoked on both:
  1. The clean authoritative artifact bundle
  2. 11 genuinely corrupted artifact copies (no tautological Booleans!)

Requires exact intended rejection reason codes for every single corruption class.
Preserves historical A3_11B5B_VERIFY_RECEIPT.json unmodified.
"""
from __future__ import annotations

import collections
import copy
from fractions import Fraction
import hashlib
import json
import math
import os
import zipfile

import numpy as np
from scipy.optimize import minimize_scalar

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B5A = os.path.join(DATA, "paper_a-a3_11b5a")
B5B = os.path.join(DATA, "paper_a-a3_11b5b")
B5BR = os.path.join(DATA, "paper_a-a3_11b5b_r")
ALIGN_ZIP = os.path.join(DATA, "paper_a-a3_11a", "raw_meta", "alignments.zip")

TARGETS = ("cmd_mismatch", "col_mismatch")
SEEDS = (42, 1027, 3407, 67, 666)
CAND_UPDATES = (20, 40, 80, 120, 160)
ATTRS = ("prep", "let", "dig", "adv")
CHANCE = {"prep": Fraction(1, 4), "let": Fraction(1, 25), "dig": Fraction(1, 10), "adv": Fraction(1, 4)}
THRESH = Fraction(3, 100)


class ValidationError(Exception):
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


def blk_sig(b: dict) -> tuple:
    return (b["spk"], tuple(sorted((k, tuple(sorted(rc["code"] for rc in v))) for k, v in b["cells"].items())))


def roc_auc_indep(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n1 = int(y.sum())
    n0 = len(y) - n1
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    s_ord = s[order]
    i = 0
    while i < len(s_ord):
        j = i
        while j + 1 < len(s_ord) and s_ord[j + 1] == s_ord[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n0 * n1))


def speaker_macro(y: np.ndarray, s: np.ndarray, spks: np.ndarray) -> dict:
    aucs, accs, nlls, us = [], [], [], []
    for sp in sorted(set(str(x) for x in spks), key=lambda x: int(x[1:])):
        m = np.array([str(x) == sp for x in spks])
        ys, ss = y[m].astype(np.float64), np.clip(s[m].astype(np.float64), -50.0, 50.0)
        p = 1.0 / (1.0 + np.exp(-ss))
        aucs.append(roc_auc_indep(ys, ss))
        accs.append(float(np.mean((p >= 0.5) == (ys >= 0.5))))
        nll = float(np.mean(np.logaddexp(0.0, ss) - ys * ss))
        nlls.append(nll)
        us.append(math.log(2.0) - nll)
    return {"auroc": float(np.mean(aucs)), "acc": float(np.mean(accs)), "nll": float(np.mean(nlls)), "u": float(np.mean(us))}


def solve_temp(y: np.ndarray, s: np.ndarray) -> float:
    def nll_t(log_t: float) -> float:
        z = np.clip(s / math.exp(log_t), -50.0, 50.0)
        return float(np.mean(np.logaddexp(0.0, z) - y * z))
    res = minimize_scalar(nll_t, bounds=(-3.0, 4.0), method="bounded")
    return float(math.exp(res.x))


def audit_blocks_exact(blks: list[dict], raw_words: dict, exp_per_spk: int) -> tuple[bool, float]:
    n = len(blks)
    recs = set()
    spk_cnt = collections.Counter()
    cmd_cnt = collections.Counter()
    col_cnt = collections.Counter()
    mc = collections.Counter()
    for b in blks:
        s = b["spk"]
        spk_cnt[s] += 1
        for c in b["cmd_pair"]: cmd_cnt[c] += 1
        for k in b["col_pair"]: col_cnt[k] += 1
        for cl in b["cells"].values():
            for rc in cl:
                key = (s, rc["code"])
                if key in recs:
                    return False, 999.0
                recs.add(key)
        c0, c1 = b["cmd_pair"]
        k0, k1 = b["col_pair"]
        C = [[raw_words[(s, r["code"])] for r in b["cells"][f"{c}_{k}"]] for c in (c0, c1) for k in (k0, k1)]
        sp = {
            "00": [(C[ci][0], C[ci][1]) for ci in range(4)],
            "11": [(C[i][ri], C[j][ri]) for (i, j) in ((0, 3), (1, 2)) for ri in (0, 1)],
            "01": [(C[i][ri], C[j][ri]) for (i, j) in ((0, 1), (2, 3)) for ri in (0, 1)],
            "10": [(C[i][ri], C[j][ri]) for (i, j) in ((0, 2), (1, 3)) for ri in (0, 1)],
        }
        for si, st in enumerate(("00", "11", "01", "10")):
            for ra, rv in sp[st]:
                for attr in ATTRS:
                    if ra[attr] == rv[attr]:
                        mc[(si, attr)] += 1
    denom = 4 * n
    max_dev = Fraction(0)
    for si in range(4):
        for attr in ATTRS:
            max_dev = max(max_dev, abs(Fraction(mc[(si, attr)], denom) - CHANCE[attr]))
    tgt_inc = (n * 2) // 4
    ok = (
        max_dev <= THRESH
        and set(spk_cnt.values()) == {exp_per_spk}
        and set(cmd_cnt.values()) == {tgt_inc}
        and set(col_cnt.values()) == {tgt_inc}
    )
    return ok, float(max_dev)


def build_labels(blks: list[dict], raw_words: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    yc, yk, spk = [], [], []
    for b in blks:
        c0, c1 = b["cmd_pair"]
        k0, k1 = b["col_pair"]
        C = [[raw_words[(b["spk"], r["code"])] for r in b["cells"][f"{c}_{k}"]] for c in (c0, c1) for k in (k0, k1)]
        q0 = [(C[ci][0], C[ci][1]) for ci in range(4)] + [(C[i][ri], C[j][ri]) for (i, j) in ((0, 3), (1, 2)) for ri in (0, 1)]
        q1 = [(C[i][ri], C[j][ri]) for (i, j) in ((0, 1), (2, 3)) for ri in (0, 1)] + [(C[i][ri], C[j][ri]) for (i, j) in ((0, 2), (1, 3)) for ri in (0, 1)]
        for ra, rv in q0 + q1:
            for xa, xv in ((ra, rv), (rv, ra)):
                yc.append(1 if xa["cmd"] != xv["cmd"] else 0)
                yk.append(1 if xa["col"] != xv["col"] else 0)
                spk.append(b["spk"])
    return np.array(yc, dtype=np.int64), np.array(yk, dtype=np.int64), np.array(spk)


def parse_raw_words_from_zip(m2a: dict) -> dict:
    inv = {v: k for k, v in m2a.items()}
    out = {}
    with zipfile.ZipFile(ALIGN_ZIP, "r") as zf:
        for m in zf.infolist():
            if m.is_dir() or "__MACOSX" in m.filename or not m.filename.endswith(".align"):
                continue
            sp = next((p for p in m.filename.split("/") if p.startswith("s") and p[1:].isdigit()), None)
            if sp not in inv:
                continue
            mspk = inv[sp]
            code = os.path.splitext(os.path.basename(m.filename))[0]
            toks = [
                ln.strip().split()[2]
                for ln in zf.read(m).decode("utf-8").splitlines()
                if ln.strip() and len(ln.strip().split()) == 3 and ln.strip().split()[2] not in ("sil", "sp")
            ]
            if len(toks) == 6:
                out[(mspk, code)] = {"cmd": toks[0], "col": toks[1], "prep": toks[2], "let": toks[3], "dig": toks[4], "adv": toks[5]}
    return out


def validate_bundle(bundle: dict) -> dict:
    """SINGLE authoritative validation entrypoint for both clean and corrupted copies."""
    eval10 = set(bundle["eval10"])
    man = bundle["man"]
    kman = bundle["kman"]
    rcpt = bundle["rcpt"]
    raw_words = bundle["raw_words"]
    hist_logits = bundle["hist_logits"]
    oof_all = bundle["oof_all"]
    feat_spks = bundle["feat_spks"]
    feat_codes = bundle["feat_codes"]

    # 1. Role isolation
    if not set(man["fit_speakers"]).isdisjoint(eval10) or not set(man["dev_speakers"]).isdisjoint(eval10):
        raise ValidationError("ROLE_LEAK_SEALED_EVAL", "sealed eval speaker present in fit/dev roles")
    if not set(str(s) for s in feat_spks).isdisjoint(eval10):
        raise ValidationError("ROLE_LEAK_SEALED_EVAL", "sealed eval speaker present in feature rows")

    # 2. Feature-row mapping check against manifest recordings
    feat_keys = {(str(s), str(c)) for s, c in zip(feat_spks, feat_codes)}
    man_keys = {(r["spk"], r["code"]) for r in man["recordings"].values()}
    if len(feat_keys) != len(feat_spks) or feat_keys != man_keys:
        raise ValidationError("FEATURE_ROW_MAPPING_INVALID", f"feat_n={len(feat_keys)} vs man_n={len(man_keys)}")

    # 3. Fold assignment verification (exact deterministic round-robin)
    fit20 = sorted(man["fit_speakers"], key=lambda x: int(x[1:]))
    exp_folds = {str(f): fit20[f::5] for f in range(5)}
    if rcpt["cv_folds_round_robin"] != exp_folds:
        raise ValidationError("FOLD_ASSIGNMENT_INVALID", "cv_folds_round_robin != deterministic round-robin")

    # 4. Nesting + overlap + exact <=3/100 nuisance verification
    b200_sigs = {blk_sig(b) for b in man["inventories"]["B200"]}
    b600_sigs = {blk_sig(b) for b in man["inventories"]["B600"]}
    if not b200_sigs.issubset(b600_sigs):
        raise ValidationError("NESTING_BROKEN", "B200 not subset of B600")
    ok200, d200 = audit_blocks_exact(man["inventories"]["B200"], raw_words, 10)
    ok600, d600 = audit_blocks_exact(man["inventories"]["B600"], raw_words, 30)
    ok1200, d1200 = audit_blocks_exact(man["inventories"]["B1200"], raw_words, 60)
    if not (ok200 and ok600 and ok1200):
        raise ValidationError("NUISANCE_EXCEEDS_03", f"devs=({d200:.5f},{d600:.5f},{d1200:.5f})")

    k_sets = []
    for a in kman["assignments"]:
        ks = {blk_sig(b) for b in a["k20_blocks"]}
        if not ks.issubset(b200_sigs):
            raise ValidationError("NESTING_BROKEN", f"k20 assign {a['assignment_id']} not subset of B200")
        k_sets.append(ks)
    for i in range(len(k_sets)):
        for j in range(i + 1, len(k_sets)):
            if len(k_sets[i] & k_sets[j]) > 0:
                raise ValidationError("K20_OVERLAP_NONZERO", f"overlap between a{i} and a{j}")
    for a in kman["assignments"]:
        ok20, d20 = audit_blocks_exact(a["k20_blocks"], raw_words, 1)
        if not ok20:
            raise ValidationError("NUISANCE_EXCEEDS_03", f"k20 assign {a['assignment_id']} dev={d20:.5f}")

    # 5. Raw label reconstruction
    yc_dv, yk_dv, sp_dv = build_labels(man["dev_blocks"], raw_words)
    yc_f6, yk_f6, sp_f6 = build_labels(man["inventories"]["B600"], raw_words)
    if not (np.array_equal(yc_dv, hist_logits["dev_cmd_mismatch"]) and np.array_equal(yk_dv, hist_logits["dev_col_mismatch"])):
        raise ValidationError("LABEL_MISMATCH", "dev labels mismatch raw alignments")
    if not (np.array_equal(yc_f6, hist_logits["fit_b600_cmd_mismatch"]) and np.array_equal(yk_f6, hist_logits["fit_b600_col_mismatch"])):
        raise ValidationError("LABEL_MISMATCH", "fit B600 labels mismatch raw alignments")

    # 6. Full candidate CV OOF logit agreement + CV score reconstruction + duration selection
    oof_spks = oof_all["spk"]
    max_oof_sel_diff = 0.0
    max_cv_err = 0.0
    cv_re = []
    for u in CAND_UPDATES:
        u_vals = {}
        a_vals = {}
        for t, y_f in (("cmd_mismatch", yc_f6), ("col_mismatch", yk_f6)):
            us, aucs = [], []
            for sd in SEEDS:
                arr = oof_all[f"oof__{t}__seed{sd}__u{u}"]
                if u == 80:
                    max_oof_sel_diff = max(max_oof_sel_diff, float(np.max(np.abs(arr - hist_logits[f"oof_b600__{t}__seed{sd}"]))))
                for f in range(5):
                    fm = oof_all["fold_id"] == f
                    m = speaker_macro(y_f[fm], arr[fm], oof_spks[fm])
                    us.append(m["u"]); aucs.append(m["auroc"])
            u_vals[t] = float(np.mean(us))
            a_vals[t] = float(np.mean(aucs))
        row_re = {"updates": u, "cv_cmd_u": u_vals["cmd_mismatch"], "cv_col_u": u_vals["col_mismatch"], "cv_mean_u": 0.5 * (u_vals["cmd_mismatch"] + u_vals["col_mismatch"]), "cv_cmd_auroc": a_vals["cmd_mismatch"], "cv_col_auroc": a_vals["col_mismatch"]}
        cv_re.append(row_re)
        exp_row = next(r for r in rcpt["cv_duration_table"] if r["updates"] == u)
        for key in ("cv_mean_u", "cv_cmd_u", "cv_col_u", "cv_cmd_auroc", "cv_col_auroc"):
            max_cv_err = max(max_cv_err, abs(row_re[key] - exp_row[key]))

    if max_oof_sel_diff > 1e-3:
        raise ValidationError("CV_LOGITS_MISMATCH", f"max_oof_sel_diff={max_oof_sel_diff}")
    if max_cv_err > 1e-4:
        raise ValidationError("CV_SCORE_MISMATCH", f"max_cv_err={max_cv_err}")

    best_cv = max(cv_re, key=lambda r: (round(r["cv_mean_u"], 12), -r["updates"]))
    if int(best_cv["updates"]) != int(rcpt["selected_duration_updates"]):
        raise ValidationError("CV_SCORE_MISMATCH", f"selected {best_cv['updates']} != {rcpt['selected_duration_updates']}")

    # 7. Primary/secondary metrics & gate decisions
    max_metric_err = 0.0
    for bk in ("B200", "B600", "B1200"):
        arms = ("AUDIO_ONLY", "VIDEO_ONLY", "ADD2", "FUSE2") if bk == "B600" else ("ADD2", "FUSE2")
        for target, y_dv in (("cmd_mismatch", yc_dv), ("col_mismatch", yk_dv)):
            for arm in arms:
                ms = [speaker_macro(y_dv, hist_logits[f"{bk}__{arm}__{target}__seed{sd}__dv"], sp_dv) for sd in SEEDS]
                exp = rcpt["results"][bk]["targets"][target][arm]
                for km, ke in (("auroc", "dev_auroc"), ("acc", "dev_acc"), ("nll", "dev_nll"), ("u", "dev_u")):
                    max_metric_err = max(max_metric_err, abs(float(np.mean([m[km] for m in ms])) - exp[ke]))
            f2 = rcpt["results"][bk]["targets"][target]["FUSE2"]
            a2 = rcpt["results"][bk]["targets"][target]["ADD2"]
            exp_pass = (f2["dev_auroc"] >= 0.80) and ((f2["dev_auroc"] - a2["dev_auroc"]) >= 0.10) and (f2["dev_u"] > 0.0)
            if rcpt["results"][bk]["gates"][target]["primary_pass"] != exp_pass:
                raise ValidationError("GATE_DECISION_MISMATCH", f"{bk}/{target} gate mismatch")

    # 8. Secondary OOF temperature calibration verification
    max_temp_err = 0.0
    for target, y_f6 in (("cmd_mismatch", yc_f6), ("col_mismatch", yk_f6)):
        exp_ts = rcpt["oof_calibration_secondary_b600"][target]["temperatures_per_seed"]
        for si, sd in enumerate(SEEDS):
            t_re = solve_temp(y_f6, hist_logits[f"oof_b600__{target}__seed{sd}"])
            max_temp_err = max(max_temp_err, abs(t_re - exp_ts[si]))
    if max_temp_err > 1e-4:
        raise ValidationError("TEMPERATURE_MISMATCH", f"max_temp_err={max_temp_err}")

    return {
        "max_oof_sel_diff": max_oof_sel_diff,
        "max_cv_err": max_cv_err,
        "max_metric_err": max_metric_err,
        "max_temp_err": max_temp_err,
    }


def main() -> None:
    proto = json.load(open(os.path.join(P, "A3_11B5B_FROZEN_PROTOCOL.json")))
    man = json.load(open(os.path.join(B5A, "nested_inventories_20fit_v2.json")))
    k_rcpt = json.load(open(os.path.join(R, "A3_11B5B_NESTED_K_RECEIPT.json")))
    kman = json.load(open(k_rcpt["private_manifest_path"]))
    rcpt = json.load(open(os.path.join(R, "A3_11B5B_RECEIPT.json")))
    raw_words = parse_raw_words_from_zip(man["media_to_align_map_23"])

    feat_npz = np.load(os.path.join(B5A, "features", "b5a_all_features_private.npz"), allow_pickle=False)
    hist_npz = np.load(os.path.join(B5B, "runs", "all_logits_b5b_private.npz"), allow_pickle=False)
    oof_npz = np.load(os.path.join(B5BR, "b600_cv_all_oof_private.npz"), allow_pickle=False)

    clean = {
        "eval10": proto["inputs"]["sealed_eval_10"],
        "man": man,
        "kman": kman,
        "rcpt": rcpt,
        "raw_words": raw_words,
        "hist_logits": {k: hist_npz[k].copy() for k in hist_npz.files},
        "oof_all": {k: oof_npz[k].copy() for k in oof_npz.files},
        "feat_spks": feat_npz["spks"].copy(),
        "feat_codes": feat_npz["codes"].copy(),
    }

    # 1. Clean validation pass
    clean_stats = validate_bundle(clean)
    print(f"CLEAN VALIDATION PASS: {clean_stats}")

    # 2. 11 genuinely corrupted artifact copies through the SAME validate_bundle entrypoint
    def make_mut(fn):
        b = {
            "eval10": list(clean["eval10"]),
            "man": copy.deepcopy(clean["man"]),
            "kman": copy.deepcopy(clean["kman"]),
            "rcpt": copy.deepcopy(clean["rcpt"]),
            "raw_words": clean["raw_words"],
            "hist_logits": {k: v.copy() for k, v in clean["hist_logits"].items()},
            "oof_all": {k: v.copy() for k, v in clean["oof_all"].items()},
            "feat_spks": clean["feat_spks"].copy(),
            "feat_codes": clean["feat_codes"].copy(),
        }
        fn(b)
        return b

    cases = [
        ("FOLD_ASSIGNMENT_INVALID", lambda b: b["rcpt"]["cv_folds_round_robin"].__setitem__("0", ["s4", "s10", "s20", "s27"])),
        ("CV_SCORE_MISMATCH", lambda b: b["rcpt"]["cv_duration_table"][2].__setitem__("cv_mean_u", 0.999)),
        ("CV_LOGITS_MISMATCH", lambda b: b["oof_all"]["oof__cmd_mismatch__seed42__u80"].__setitem__(0, 99.0)),
        ("ROLE_LEAK_SEALED_EVAL", lambda b: b["man"]["fit_speakers"].append("s2")),
        ("NESTING_BROKEN", lambda b: next(iter(b["kman"]["assignments"][0]["k20_blocks"][0]["cells"].values())).__setitem__(0, {"code": "zz9999"})),
        ("K20_OVERLAP_NONZERO", lambda b: b["kman"]["assignments"][1]["k20_blocks"].__setitem__(0, copy.deepcopy(b["kman"]["assignments"][0]["k20_blocks"][0]))),
        ("LABEL_MISMATCH", lambda b: b["hist_logits"]["dev_cmd_mismatch"].__setitem__(0, 1 - int(b["hist_logits"]["dev_cmd_mismatch"][0]))),
        ("NUISANCE_EXCEEDS_03", lambda b: b["man"]["inventories"]["B200"].__setitem__(0, copy.deepcopy(b["man"]["inventories"]["B200"][1]))),
        ("TEMPERATURE_MISMATCH", lambda b: b["rcpt"]["oof_calibration_secondary_b600"]["cmd_mismatch"]["temperatures_per_seed"].__setitem__(0, 9.99)),
        ("GATE_DECISION_MISMATCH", lambda b: b["rcpt"]["results"]["B600"]["gates"]["col_mismatch"].__setitem__("primary_pass", False)),
        ("FEATURE_ROW_MAPPING_INVALID", lambda b: b["feat_codes"].__setitem__(0, "XXXXXX")),
    ]

    mut_results = {}
    for exp_reason, fn in cases:
        bad = make_mut(fn)
        try:
            validate_bundle(bad)
            raise AssertionError(f"Mutation {exp_reason} unexpectedly PASSED!")
        except ValidationError as e:
            matched = (e.reason == exp_reason)
            mut_results[exp_reason] = {"expected": exp_reason, "actual": e.reason, "exact_reason_match": matched, "detail": e.detail}
            assert matched, f"Expected {exp_reason}, got {e.reason} ({e.detail})"

    out_r = {
        "schema_version": "paper_a_a3_11b5b_r_verify_receipt_v1",
        "status": "A3_11B5B_R_REPAIRED_VERIFIER_PASS",
        "date": "2026-12-29",
        "single_entrypoint": "validate_bundle(bundle)",
        "zero_production_imports": True,
        "clean_stats": clean_stats,
        "mutations": mut_results,
        "n_mutations_exact_reason_matched": sum(1 for v in mut_results.values() if v["exact_reason_match"]),
        "n_mutations_total": len(mut_results),
        "historical_b5b_verify_receipt_preserved_note": (
            "Historical A3_11B5B_VERIFY_RECEIPT.json (7/7) is preserved unmodified; "
            "it used standalone Boolean checks rather than routing corrupted artifact copies "
            "through a single validate_bundle() entrypoint."
        ),
    }
    out_p = os.path.join(R, "A3_11B5B_R_VERIFY_RECEIPT.json")
    json.dump(out_r, open(out_p, "w"), indent=2, sort_keys=True)
    print(f"Wrote {out_p} (status={out_r['status']}, mutations={out_r['n_mutations_exact_reason_matched']}/{out_r['n_mutations_total']})")


if __name__ == "__main__":
    main()
