"""ICME-R2B-R4 E3: participant-level statistical robustness using existing effects.

Uses committed public-safe participant-level effect distributions (sorted
anonymized values) only; no private predictions/targets and no exclusions.
Computes participant-level distributions, leave-one-participant-out influence
and sign reversals, participant-cluster descriptive bootstrap (10,000
resamples, frozen seed 20261222), fold/draw/random-seed variability where
published, reproduces P6-B1 primary sign-flip/Holm and P5 exact sign-flip,
and flags influential participants/sign reversals without excluding anyone.
Writes PARTICIPANT_ROBUSTNESS.csv and an E3 verification receipt.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
BOOTSTRAP_SEED = 20261222
BOOTSTRAP_RESAMPLES = 10000

FIELDS = [
    "record_type", "source_stage", "contract_id", "effect_type", "contrast_id", "representation",
    "reference", "arm", "budget", "pca_rank", "n_participants", "effect_mean", "effect_sd_sample",
    "effect_median", "effect_min", "effect_max", "negative_count", "positive_count", "sign",
    "loo_mean_min", "loo_mean_max", "loo_mean_range", "loo_mean_sd", "loo_sign_reversal_count",
    "loo_influential_rank_ascending", "loo_influential_value", "loo_influential_loo_mean",
    "loo_influential_abs_shift", "bootstrap_seed", "bootstrap_resamples", "bootstrap_ci_low",
    "bootstrap_ci_high", "bootstrap_prob_le_zero", "fold_means", "fold_range", "fold_sd",
    "per_draw_range", "per_draw_sd", "signflip_n_assignments", "signflip_one_sided_count",
    "signflip_one_sided_p", "signflip_two_sided_count", "signflip_two_sided_p",
    "holm_stepdown_value", "seed_means", "seed_range", "seed_sd", "leave_one_seed_out_range",
    "participant_values_sorted_anonymized", "notes",
]


def sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def bootstrap_ci(vals: np.ndarray, seed: int = BOOTSTRAP_SEED, n_resamples: int = BOOTSTRAP_RESAMPLES):
    v = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, v.size, size=(int(n_resamples), v.size))
    means = v[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), float(np.mean(means <= 0.0))


def signflip_exact(vals: np.ndarray, observed_mean: float | None = None):
    v = np.asarray(vals, dtype=np.float64)
    n = v.size
    patterns = np.array([[(1 if (mask >> j) & 1 else -1) for j in range(n)] for mask in range(1 << n)], dtype=np.float64)
    means = (patterns @ v) / n
    obs = float(v.mean()) if observed_mean is None else float(observed_mean)
    if obs < 0:
        one_count = int(np.sum(means <= obs + 1e-15))
    else:
        one_count = int(np.sum(means >= obs - 1e-15))
    two_count = int(np.sum(np.abs(means) >= abs(obs) - 1e-15))
    total = int(1 << n)
    return {
        "n_assignments": total,
        "one_sided_count": one_count,
        "one_sided_p": float(one_count / total),
        "two_sided_count": two_count,
        "two_sided_p": float(two_count / total),
    }


def holm_stepdown(pvals: dict[str, float]):
    m = len(pvals)
    items = sorted(pvals.items(), key=lambda kv: (kv[1], kv[0]))
    adjusted = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        raw = min(1.0, (m - i) * p)
        running = max(running, raw)
        adjusted[k] = float(running)
    return adjusted


def robustify(vals, *, fold_dict=None, draw_dict=None, signflip=None, holm_value=None,
              seed_means=None, leave_one_seed_range=None):
    v = np.asarray(vals, dtype=np.float64)
    n = v.size
    mean = float(v.mean())
    sd = float(v.std(ddof=1)) if n > 1 else 0.0
    loo = np.array([(v.sum() - v[i]) / (n - 1) for i in range(n)]) if n > 1 else np.array([mean])
    shifts = np.abs(loo - mean)
    infl_idx = int(np.argmax(shifts))
    rank_asc = int(np.where(np.sort(v) == v[infl_idx])[0][-1] + 1)
    loo_sign_rev = int(sum(1 for x in loo if (x == 0) != (mean == 0) or (x * mean < 0)))
    ci_lo, ci_hi, prob_le0 = bootstrap_ci(v)
    fmeans = None; frange = None; fsd = None
    if fold_dict:
        fv = np.array([float(x) for x in fold_dict.values()], dtype=np.float64)
        fmeans = [float(x) for x in fv]
        frange = float(fv.max() - fv.min())
        fsd = float(fv.std(ddof=1)) if fv.size > 1 else 0.0
    drange = None; dsd = None
    if draw_dict:
        dv = np.array([float(x) for x in draw_dict.values()], dtype=np.float64)
        drange = float(dv.max() - dv.min())
        dsd = float(dv.std(ddof=1)) if dv.size > 1 else 0.0
    sf = signflip or {}
    return {
        "effect_mean": mean, "effect_sd_sample": sd, "effect_median": float(np.median(v)),
        "effect_min": float(v.min()), "effect_max": float(v.max()),
        "negative_count": int(np.sum(v < 0.0)), "positive_count": int(np.sum(v > 0.0)),
        "sign": int(np.sign(mean)) if abs(mean) > 1e-15 else 0,
        "loo_mean_min": float(loo.min()), "loo_mean_max": float(loo.max()),
        "loo_mean_range": float(loo.max() - loo.min()),
        "loo_mean_sd": float(loo.std(ddof=1)) if loo.size > 1 else 0.0,
        "loo_sign_reversal_count": loo_sign_rev,
        "loo_influential_rank_ascending": rank_asc,
        "loo_influential_value": float(v[infl_idx]),
        "loo_influential_loo_mean": float(loo[infl_idx]),
        "loo_influential_abs_shift": float(shifts[infl_idx]),
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_ci_low": ci_lo, "bootstrap_ci_high": ci_hi, "bootstrap_prob_le_zero": prob_le0,
        "fold_means": json.dumps(fmeans) if fmeans is not None else None,
        "fold_range": frange, "fold_sd": fsd,
        "per_draw_range": drange, "per_draw_sd": dsd,
        "signflip_n_assignments": sf.get("n_assignments"),
        "signflip_one_sided_count": sf.get("one_sided_count"),
        "signflip_one_sided_p": sf.get("one_sided_p"),
        "signflip_two_sided_count": sf.get("two_sided_count"),
        "signflip_two_sided_p": sf.get("two_sided_p"),
        "holm_stepdown_value": holm_value,
        "seed_means": json.dumps([float(x) for x in seed_means]) if seed_means is not None else None,
        "seed_range": (float(max(seed_means) - min(seed_means)) if seed_means else None),
        "seed_sd": (float(np.std(seed_means, ddof=1)) if seed_means and len(seed_means) > 1 else None),
        "leave_one_seed_out_range": (float(max(leave_one_seed_range) - min(leave_one_seed_range)) if leave_one_seed_range else None),
        "participant_values_sorted_anonymized": json.dumps([float(x) for x in np.sort(v)]),
    }


def base_row(**kw):
    r = {k: None for k in FIELDS}
    r.update({"record_type": "effect_robustness"})
    r.update(kw)
    return r


def main() -> int:
    t0 = time.time()
    checks = []
    def ck(name, cond, detail=""):
        checks.append({"name": str(name), "passed": bool(cond), "detail": str(detail)})
        if not cond:
            print("FAIL", name, detail)

    master = json.loads((HERE / "MASTER_FROZEN_SPEC.json").read_text())
    for rel, info in master["public_input_manifest"].items():
        ck(f"input_hash_{rel}", sha256_file(WT / rel) == info["sha256"])
    rows = []
    signflip_reproduced = 0
    sign_reversals_total = 0

    p6b1 = json.loads((WT / "pilot/transfer/p6/p6b1/P6B1_SCIENTIFIC_RESULTS.json").read_text())

    def parse_key(k):
        parts = k.split("|")
        npair = None
        if len(parts) == 4:
            g, fam, arm, b = parts
            if g in ("pca64", "pca128"):
                pca = g.replace("pca", "")
                gbase = "pca"
            else:
                pca = None
                gbase = g
        elif len(parts) == 5:
            if parts[0] == "primary_Npair":
                gbase, fam, arm, b, npair = parts
                pca = None
            else:
                gbase, fam, arm, pca, b = parts
        else:
            raise ValueError(k)
        return gbase, fam, arm, pca, b, npair

    pub_signflip = {r["contrast_id"]: r for r in p6b1["assumption_conditional_sign_flip_holm_diagnostics_not_gates"]["rows"]}
    primary_map = {}
    for fam in ("C2", "F1", "F2", "M1", "M2"):
        for b in (1440, 720):
            primary_map[f"I_{fam}({b})"] = f"primary|{fam}|A|B{b}"
    pvals_one = {}
    for pkey, ckey in primary_map.items():
        c = p6b1["contrasts"][ckey]
        vals = np.asarray(c["I"]["sorted_anonymized_values"], dtype=np.float64)
        sf = signflip_exact(vals, float(c["I"]["mean"]))
        pvals_one[pkey] = sf["one_sided_p"]
        pub = pub_signflip[pkey]
        ck(f"P6B1_signflip_one_count_{pkey}", sf["one_sided_count"] == int(pub["one_sided_extreme_count_of_4096"]),
           f"ours={sf['one_sided_count']} pub={pub['one_sided_extreme_count_of_4096']}")
        ck(f"P6B1_signflip_two_count_{pkey}", sf["two_sided_count"] == int(pub["two_sided_extreme_count_of_4096"]),
           f"ours={sf['two_sided_count']} pub={pub['two_sided_extreme_count_of_4096']}")
        ck(f"P6B1_signflip_one_p_{pkey}", abs(sf["one_sided_p"] - float(pub["one_sided_signflip_p_arithmetic"])) <= 1e-15)
        ck(f"P6B1_signflip_two_p_{pkey}", abs(sf["two_sided_p"] - float(pub["two_sided_signflip_p_arithmetic"])) <= 1e-15)
        signflip_reproduced += 1
    holm = holm_stepdown(pvals_one)
    for pkey, ckey in primary_map.items():
        pub = pub_signflip[pkey]
        ck(f"P6B1_holm_value_{pkey}", abs(holm[pkey] - float(pub["holm_stepdown_value_arithmetic"])) <= 1e-15,
           f"ours={holm[pkey]} pub={pub['holm_stepdown_value_arithmetic']}")

    for key, c in p6b1["contrasts"].items():
        group, tgt_fam, arm, pca, bstr, npair = parse_key(key)
        budget = int(bstr[1:])
        contract = "P6B1_primary_ordered_19ch" if group in ("primary", "primary_Npair") else (
            "P6B1_bridge26_historical26ch" if group == "bridge26" else (
                "P6B1_global_pooling_19ch" if group == "global" else "P6B1_pca_control_19ch"))
        note_extra = ""
        if group == "primary_Npair":
            note_extra = f"; pair={npair}; N_first={c.get('N_first')}; N_second={c.get('N_second')}"
            i_name = f"I_pair_{npair}"
            g_name = f"G_target_pair_{npair}"
        else:
            i_name = "I"
            g_name = "G_target"
        for field, et in (("I", i_name), ("G_target", g_name)):
            stat = c.get(field)
            if not isinstance(stat, dict) or "sorted_anonymized_values" not in stat:
                continue
            vals = np.asarray(stat["sorted_anonymized_values"], dtype=np.float64)
            pub_mean = float(stat["mean"])
            ck(f"P6B1_mean_from_values_{key}_{field}", abs(float(vals.mean()) - pub_mean) <= 1e-10)
            fold = None; draw = None
            if field == "I" and group == "primary" and pca is None:
                if c.get("I_fold_means_outer_u0_to_u3"):
                    fold = {str(i): v for i, v in enumerate(c["I_fold_means_outer_u0_to_u3"])}
                if "I_per_draw_values" in c:
                    draw = {str(i): v for i, v in enumerate(c["I_per_draw_values"])}
                if draw:
                    ck(f"P6B1_draw_mean_equals_effect_{key}",
                       abs(float(np.mean(list(draw.values()))) - pub_mean) <= 1e-10)
            sf = None; hv = None
            pkey = None
            if field == "I" and group == "primary" and arm == "A" and pca is None and budget in (1440, 720):
                pkey = f"I_{tgt_fam}({budget})"
            if pkey in pub_signflip:
                sf = signflip_exact(vals, pub_mean)
                hv = holm[pkey]
            r = base_row(
                source_stage="P6-B1", contract_id=contract, effect_type=et,
                contrast_id=key, representation=tgt_fam,
                reference=c.get("ref_family") if field == "I" else None,
                arm=arm, budget=budget, pca_rank=int(pca) if pca else None, n_participants=12,
                notes=f"P6-B1 contrast key {key}; group={group}; sorted anonymized participant values; no exclusions{note_extra}",
            )
            r.update(robustify(vals, fold_dict=fold, draw_dict=draw, signflip=sf, holm_value=hv))
            loo_ref = c.get("leave_one_participant_out_mean_range") if field == "I" else None
            if loo_ref and len(loo_ref) == 2:
                ck(f"P6B1_loo_range_{key}", abs(float(r["loo_mean_range"]) - (max(loo_ref) - min(loo_ref))) <= 1e-10)
            if r["loo_sign_reversal_count"] > 0:
                sign_reversals_total += 1
            rows.append(r)

    p6c = json.loads((WT / "pilot/transfer/p6/p6c/P6C_SCIENTIFIC_RESULTS.json").read_text())
    for arch, ab in p6c["analysis_results"]["architectures"].items():
        for bstr, bb in ab["budgets"].items():
            budget = int(bstr[1:])
            for arm, av in bb["arms"].items():
                for field, et in (("J", "J"), ("G_pretrained", "G"), ("mean_seed_G_random_participant_values", "G_random_mean_seed")):
                    stat = av.get(field)
                    if not isinstance(stat, dict) or "sorted_anonymized_values" not in stat:
                        continue
                    vals = np.asarray(stat["sorted_anonymized_values"], dtype=np.float64)
                    ck(f"P6C_mean_from_values_{arch}_{bstr}_{arm}_{field}",
                       abs(float(vals.mean()) - float(stat["mean"])) <= 1e-10)
                    fold = None; draw = None; seed_means = None; loo_seed = None
                    if field == "J":
                        if av.get("J_fold_means_universe0_to_u3"):
                            fold = {str(i): v for i, v in enumerate(av["J_fold_means_universe0_to_u3"])}
                        if "J_per_draw_values" in av:
                            draw = {str(i): v for i, v in enumerate(av["J_per_draw_values"])}
                        seed_means = av.get("seed_J_seed_means")
                        loo_seed = av.get("leave_one_seed_out", {}).get("J_loo_mean_range")
                    elif field == "G_pretrained":
                        if av.get("G_pretrained_fold_means_universe0_to_u3"):
                            fold = {str(i): v for i, v in enumerate(av["G_pretrained_fold_means_universe0_to_u3"])}
                        if "G_pretrained_per_draw_values" in av:
                            draw = {str(i): v for i, v in enumerate(av["G_pretrained_per_draw_values"])}
                    else:
                        seed_means = av.get("seed_G_random_means")
                        loo_seed = av.get("leave_one_seed_out", {}).get("G_random_loo_mean_range")
                    r = base_row(
                        source_stage="P6-C", contract_id="P6C_random_control_19ch", effect_type=et,
                        contrast_id=f"{arch}|{bstr}|{arm}|{field}", representation=arch,
                        reference="mean_seed_random" if field == "J" else None,
                        arm=arm, budget=budget, n_participants=12,
                        notes=f"P6-C {field}; seeds [11,23,47,89,137] are repeated initialization controls, not participants",
                    )
                    r.update(robustify(vals, fold_dict=fold, draw_dict=draw, signflip=None, holm_value=None,
                                       seed_means=seed_means, leave_one_seed_range=loo_seed))
                    if r["loo_sign_reversal_count"] > 0:
                        sign_reversals_total += 1
                    rows.append(r)

    p2 = json.loads((WT / "pilot/transfer/p2/P2_RESULTS.json").read_text())
    for block in ("p2b", "p2c"):
        for bstr, iv in p2[block]["interactions"].items():
            pl = iv.get("participant_level")
            if not isinstance(pl, dict) or "values_anonymized_sorted" not in pl:
                continue
            vals = np.asarray(pl["values_anonymized_sorted"], dtype=np.float64)
            ck(f"P2_mean_{block}_{bstr}", abs(float(vals.mean()) - float(pl["mean"])) <= 1e-10)
            r = base_row(
                source_stage="P2", contract_id="P2_26ch_historical_bridge", effect_type="I",
                contrast_id=f"{block}|{bstr}", representation="F1", reference="C1", arm=f"A_selected_alpha_{block}",
                budget=int(bstr[1:]), n_participants=12,
                notes=f"P2 {block} interaction; formula={iv.get('formula')}; distinct P2 sampling/selection contract",
            )
            r.update(robustify(vals, fold_dict=iv.get("per_fold_interaction"), draw_dict=iv.get("per_draw_interaction")))
            loo_ref = iv.get("leave_one_participant_out_mean") or {}
            if "range" in loo_ref:
                ck(f"P2_loo_range_{block}_{bstr}", abs(float(r["loo_mean_range"]) - float(loo_ref["range"])) <= 1e-10)
            if r["loo_sign_reversal_count"] > 0:
                sign_reversals_total += 1
            rows.append(r)

    p3 = json.loads((WT / "pilot/transfer/p3/P3_RESULTS.json").read_text())
    for cell_key, cell in p3["cells"].items():
        iv = cell.get("interaction", {})
        pl = iv.get("participant_level")
        if not isinstance(pl, dict) or "values_anonymized_sorted" not in pl:
            continue
        vals = np.asarray(pl["values_anonymized_sorted"], dtype=np.float64)
        ck(f"P3_mean_{cell_key}", abs(float(vals.mean()) - float(pl["mean"])) <= 1e-10)
        r = base_row(
            source_stage="P3", contract_id="P3_26ch_allocation_mechanism", effect_type="I",
            contrast_id=cell_key, representation="F1", reference="C1",
            arm=cell.get("arm"), budget=int(cell.get("budget", 0)), pca_rank=None, n_participants=12,
            notes=f"P3 cell {cell_key}; placement={cell.get('placement')}; allocation_policy={cell.get('allocation_policy')}",
        )
        r.update(robustify(vals, fold_dict=iv.get("per_fold_interaction"), draw_dict=iv.get("per_draw_interaction")))
        loo_ref = iv.get("leave_one_participant_out_mean") or {}
        if "range" in loo_ref:
            ck(f"P3_loo_range_{cell_key}", abs(float(r["loo_mean_range"]) - float(loo_ref["range"])) <= 1e-10)
        if r["loo_sign_reversal_count"] > 0:
            sign_reversals_total += 1
        rows.append(r)

    p4 = json.loads((WT / "pilot/transfer/p4/P4B_BRIDGE_RESULTS.json").read_text())
    for arm_key, iv in p4["interactions"].items():
        pl = iv.get("participant_level")
        if not isinstance(pl, dict) or "values_anonymized_sorted" not in pl:
            continue
        vals = np.asarray(pl["values_anonymized_sorted"], dtype=np.float64)
        ck(f"P4_mean_{arm_key}", abs(float(vals.mean()) - float(pl["mean"])) <= 1e-10)
        r = base_row(
            source_stage="P4-B0", contract_id="P4B_B360_26ch_budget_transport", effect_type="I",
            contrast_id=f"P4B|{arm_key}", representation="F1", reference="C1", arm=arm_key, budget=360,
            n_participants=12, notes="P4-B0 B360 120-frame support discovery budget-transport bridge",
        )
        r.update(robustify(vals, fold_dict=iv.get("per_fold_interaction"), draw_dict=iv.get("per_draw_interaction")))
        loo_ref = iv.get("leave_one_participant_out_mean") or {}
        if "range" in loo_ref:
            ck(f"P4_loo_range_{arm_key}", abs(float(r["loo_mean_range"]) - float(loo_ref["range"])) <= 1e-10)
        if r["loo_sign_reversal_count"] > 0:
            sign_reversals_total += 1
        rows.append(r)

    p5 = json.loads((WT / "pilot/transfer/p5/P5B1_RESULTS.json").read_text())
    p5_configs = [("primary", p5["primary"])] + list(p5["controls"].items())
    for cfg_name, v in p5_configs:
        vals_list = v.get("participant_interactions_sorted")
        if not vals_list:
            continue
        vals = np.asarray(vals_list, dtype=np.float64)
        obs_mean = float(v.get("interaction"))
        ck(f"P5_mean_{cfg_name}", abs(float(vals.mean()) - obs_mean) <= 1e-10)
        sf_pub = v.get("exact_sign_flip")
        sf = None
        if isinstance(sf_pub, dict) and int(sf_pub.get("n_participants", 0)) == len(vals):
            sf = signflip_exact(vals, obs_mean)
            ck(f"P5_signflip_one_{cfg_name}", sf["one_sided_count"] == int(sf_pub.get("one_sided_count", -1)),
               f"ours={sf['one_sided_count']} pub={sf_pub.get('one_sided_count')}")
            ck(f"P5_signflip_two_{cfg_name}", sf["two_sided_count"] == int(sf_pub.get("two_sided_count", -1)),
               f"ours={sf['two_sided_count']} pub={sf_pub.get('two_sided_count')}")
            ck(f"P5_signflip_p_{cfg_name}",
               abs(sf["one_sided_p"] - float(sf_pub.get("one_sided_p", -1))) <= 1e-15 and
               abs(sf["two_sided_p"] - float(sf_pub.get("two_sided_p", -1))) <= 1e-15)
            signflip_reproduced += 1
        r = base_row(
            source_stage="P5-B1", contract_id="P5_B1_locked_test_26ch_one_shot_EXPOSED",
            effect_type="I", contrast_id=f"P5B1|{cfg_name}", representation="F1", reference="C1",
            arm=v.get("arm"), budget=int(v.get("budget", 0)), n_participants=len(vals),
            notes=f"P5 locked-test public-safe aggregate only (EXPOSED, unavailable); config={cfg_name}; n=5 participants",
        )
        fold = None
        draw = v.get("per_draw_interaction") if isinstance(v.get("per_draw_interaction"), dict) else None
        r.update(robustify(vals, fold_dict=fold, draw_dict=draw, signflip=sf, holm_value=None))
        if r["loo_sign_reversal_count"] > 0:
            sign_reversals_total += 1
        rows.append(r)

    with (HERE / "PARTICIPANT_ROBUSTNESS.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in FIELDS})
    reversal_rows = [
        {"source_stage": r["source_stage"], "contrast_id": r["contrast_id"], "effect_type": r["effect_type"],
         "effect_mean": r["effect_mean"], "loo_sign_reversal_count": r["loo_sign_reversal_count"],
         "loo_mean_min": r["loo_mean_min"], "loo_mean_max": r["loo_mean_max"],
         "influential_rank": r["loo_influential_rank_ascending"],
         "influential_loo_mean": r["loo_influential_loo_mean"]}
        for r in rows if (r["loo_sign_reversal_count"] or 0) > 0
    ]
    failures = sum(1 for x in checks if not x["passed"])
    receipt = {
        "schema": "icme-r2b-r4-e3-verification-receipt-v1",
        "stage": "ICME-R2B-R4_E3",
        "decision": "E3_ROBUSTNESS_VERIFIED" if failures == 0 else "E3_ROBUSTNESS_FAIL",
        "verification_passed": failures == 0,
        "checks_total": len(checks), "failures_total": failures,
        "counts": {
            "effect_rows": len(rows),
            "by_source": {s: sum(1 for r in rows if r["source_stage"] == s) for s in sorted({r["source_stage"] for r in rows})},
            "signflip_effects_reproduced": signflip_reproduced,
            "P6B1_Holm_primary_contrasts_reproduced": len(primary_map),
            "rows_with_loo_sign_reversal": len(reversal_rows),
        },
        "bootstrap": {"unit": "participant_cluster", "seed": BOOTSTRAP_SEED, "resamples": BOOTSTRAP_RESAMPLES,
                      "descriptive_only": True,
                      "note": "Public P6-B1 bootstrap used seed 20261222 on private participant order; this public-value bootstrap uses sorted anonymized values with the same frozen seed; small CI differences from order are expected and not a discrepancy gate."},
        "sign_reversal_examples": reversal_rows,
        "interpretation_limit": "Descriptive robustness only; participants are the independent evaluation unit; shared training core, overlapping outer-fit universes and non-independent draws/seeds are preserved; no new confirmatory claim.",
        "runtime": {"wall_seconds": float(time.time() - t0)},
        "checks": checks,
    }
    (HERE / "ICME_R2B_R4_E3_VERIFICATION_RECEIPT.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"decision": receipt["decision"], "checks_total": len(checks), "failures_total": failures,
                      "rows": len(rows), "sign_reversal_rows": len(reversal_rows)}))
    for x in checks:
        if not x["passed"]:
            print("FAIL", x["name"], x["detail"])
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
