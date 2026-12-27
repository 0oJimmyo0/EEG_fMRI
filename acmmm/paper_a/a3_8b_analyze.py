"""A3-8B analysis: primary speaker-aware paired contrasts, donor-cluster robustness,
secondary metrics, collapse, shortcuts, support/weighting sensitivities, decisions."""
from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import t as student_t

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
if P not in sys.path:
    sys.path.insert(0, P)
import a3_8b_core as C  # noqa: E402

R = C.R
STAGE = C.STAGE
PROTO = os.path.join(P, "A3_8B_FROZEN_PROTOCOL.json")
FREEZE = os.path.join(R, "A3_8B_FROZEN_PROTOCOL_RECEIPT.json")
SEL_DIR = os.path.join(STAGE, "selected")
OUT = os.path.join(R, "A3_8B_ANALYSIS_RECEIPT.json")
ARMS = C.ARMS; SEEDS = C.SEEDS
PRIMARY_PAIRS = [("ADD2", "ADD7", "ADD2_minus_ADD7", ">"),
                 ("ADD2", "ADD7_BIN", "ADD2_minus_ADD7_BIN", ">"),
                 ("ADD7_BIN", "ADD7", "ADD7_BIN_minus_ADD7", "<")]
FUSION_PAIRS = [("FUSE2", "ADD2", "FUSE2_minus_ADD2"),
                ("FUSE7", "ADD7", "FUSE7_minus_ADD7")]
MARGIN = 0.01
M_PRIMARY = 3


def sha_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def logit_nll(s, y, T=1.0):
    z = np.asarray(s, dtype=np.float64) / float(T)
    yb = np.asarray(y, dtype=np.float64)
    # stable log(1+exp(z)) - y z
    return np.logaddexp(0.0, z) - yb * z


def speaker_tests(delta_by_example, speakers, donor_clips, active_mask=None, weights_mode="speaker", margin=MARGIN,
                  m_bonf=M_PRIMARY, hypothesis_sign=">"):
    """delta_by_example: seed-averaged paired difference per eval example."""
    d = np.asarray(delta_by_example, dtype=np.float64)
    sp = np.asarray(speakers)
    dn = np.asarray(donor_clips)
    if active_mask is None:
        active_mask = np.ones(len(d), dtype=bool)
    mask = np.asarray(active_mask, dtype=bool)
    d = d[mask]; sp = sp[mask]; dn = dn[mask]
    # speaker-equal weights
    uniq_sp = sorted(set(sp.tolist()))
    n_sp = len(uniq_sp)
    counts = {k: int(np.sum(sp == k)) for k in uniq_sp}
    if weights_mode == "speaker":
        w = np.asarray([1.0 / (n_sp * counts[k]) for k in sp])
    elif weights_mode == "example":
        w = np.full(len(d), 1.0 / len(d))
    else:
        raise ValueError
    mu = float(np.sum(w * d))
    # speaker-level paired t (only when speaker weighting)
    sp_means = np.asarray([float(np.mean(d[sp == k])) for k in uniq_sp])
    n = len(sp_means); df = n - 1
    sd = float(np.std(sp_means, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 0 else 0.0
    if se > 0:
        t = mu / se
        p_two = float(2 * (1 - student_t.cdf(abs(t), df=df)))
        p_dir = float(1 - student_t.cdf(t, df=df)) if hypothesis_sign == ">" else float(student_t.cdf(t, df=df))
        p_two_b = min(1.0, m_bonf * p_two)
        p_dir_b = min(1.0, m_bonf * p_dir)
        p_lo = float(1 - student_t.cdf((mu + margin) / se, df=df))
        p_hi = float(student_t.cdf((mu - margin) / se, df=df))
        tost_b = min(1.0, m_bonf * max(p_lo, p_hi))
        tc_nom = float(student_t.ppf(0.975, df=df))
        tc_bon = float(student_t.ppf(1 - 0.05 / (2 * m_bonf), df=df))
    else:
        t = float("inf") if mu != 0 else 0.0
        p_two = p_dir = p_two_b = p_dir_b = 0.0 if mu != 0 else 1.0
        tost_b = 0.0 if abs(mu) < margin else 1.0
        tc_nom = tc_bon = 0.0
    # two-way cluster-robust SE (video speaker x donor clip), CGM
    r = d - mu
    wr = w * r

    def cluster_var(labels):
        groups = defaultdict(float)
        for lab, val in zip(labels, wr):
            groups[lab] += float(val)
        vals = np.asarray(list(groups.values()), dtype=np.float64)
        G = len(vals)
        if G <= 1:
            return 0.0, G
        return float((G / (G - 1.0)) * np.sum(vals ** 2)), G

    vs, Gs = cluster_var(sp)
    vd, Gd = cluster_var(dn)
    inter = defaultdict(float)
    for s_, d_, val in zip(sp, dn, wr):
        inter[(s_, d_)] += float(val)
    vi = float(sum(v * v for v in inter.values()))
    v_two = max(0.0, vs + vd - vi)
    se_two = math.sqrt(v_two)
    df_two = min(Gs, Gd) - 1 if min(Gs, Gd) > 1 else 1
    if se_two > 0:
        tc2_nom = float(student_t.ppf(0.975, df=df_two))
        tc2_bon = float(student_t.ppf(1 - 0.05 / (2 * m_bonf), df=df_two))
        ci_two_nom = [mu - tc2_nom * se_two, mu + tc2_nom * se_two]
        ci_two_bon = [mu - tc2_bon * se_two, mu + tc2_bon * se_two]
        p_two_way = float(2 * (1 - student_t.cdf(abs(mu / se_two), df=df_two)))
        donor_robust_pass = bool((ci_two_bon[0] > 0) if hypothesis_sign == ">" else (ci_two_bon[1] < 0))
    else:
        ci_two_nom = [mu, mu]; ci_two_bon = [mu, mu]; p_two_way = 0.0 if mu != 0 else 1.0
        donor_robust_pass = bool(mu != 0 and ((mu > 0) if hypothesis_sign == ">" else (mu < 0)))
    equiv_b = bool(tost_b < 0.05)
    if equiv_b:
        decision = "EQUIVALENT_WITHIN_MARGIN"
    elif p_dir_b < 0.05 and abs(mu) >= margin and donor_robust_pass:
        decision = "SUPPORTED_MEANINGFUL"
    elif p_dir_b < 0.05 and abs(mu) < margin:
        decision = "DETECTED_BELOW_MEANINGFUL_MARGIN"
    elif p_dir_b < 0.05 and abs(mu) >= margin and not donor_robust_pass:
        decision = "SPEAKER_ONLY_DONOR_SENSITIVE"
    else:
        decision = "INCONCLUSIVE"
    return {
        "n_examples": int(len(d)), "n_speakers": int(n), "weights_mode": weights_mode,
        "mean": mu, "speaker_sd": sd, "speaker_se": se, "speaker_t": t, "df": int(df),
        "ci95_nominal": [mu - tc_nom * se, mu + tc_nom * se],
        "ci95_bonf": [mu - tc_bon * se, mu + tc_bon * se],
        "p_two": p_two, "p_two_bonf": p_two_b, "p_dir": p_dir, "p_dir_bonf": p_dir_b,
        "tost_p_bonf": tost_b, "equiv_bonf": equiv_b,
        "two_way_se": se_two, "two_way_df": int(df_two), "two_way_ci95_nominal": ci_two_nom,
        "two_way_ci95_bonf": ci_two_bon, "two_way_p_two": p_two_way,
        "n_donor_clusters": int(Gd), "donor_robust_pass": donor_robust_pass,
        "decision": decision, "signed_hypothesis": hypothesis_sign,
        "speaker_level_means": [float(x) for x in sp_means],
        "speaker_ids_local": uniq_sp,
    }


def main():
    t0 = __import__("time").time()
    proto = json.load(open(PROTO)); fr = json.load(open(FREEZE))
    assert sha_file(PROTO) == fr["protocol_sha256"]
    data = C.load_cremad_data()
    # load all selected predictions
    S = {}
    for seed in SEEDS:
        for arm in ARMS:
            p = os.path.join(SEL_DIR, f"seed{seed}_{arm}.npz")
            j = os.path.join(SEL_DIR, f"seed{seed}_{arm}.json")
            assert os.path.exists(p) and os.path.exists(j), f"missing selected {seed} {arm}"
            S[(seed, arm)] = {"npz": np.load(p, allow_pickle=False), "meta": json.load(open(j))}
    # eval labels/speakers/donor cells (identical across arms/seeds)
    ref = S[(SEEDS[0], ARMS[0])]["npz"]
    y_eval = ref["y_bin_eval"].astype(np.int64)
    sp_eval = ref["video_speaker_development_assess"].astype(str)
    dn_eval = ref["donor_clip_development_assess"].astype(str)
    cell_eval = ref["cell_development_assess"].astype(str)
    neutral_eval = ref["neutral_base_cell_development_assess"].astype(bool)
    y_cal = ref["y_bin_cal"].astype(np.int64)
    sp_cal = ref["video_speaker_source_assess"].astype(str)
    cell_cal = ref["cell_source_assess"].astype(str)
    neutral_cal = ref["neutral_base_cell_source_assess"].astype(bool)
    # verify identities across files
    ident_ok = True
    for seed in SEEDS:
        for arm in ARMS:
            z = S[(seed, arm)]["npz"]
            ident_ok = ident_ok and np.array_equal(z["y_bin_eval"], ref["y_bin_eval"])
            ident_ok = ident_ok and np.array_equal(z["video_speaker_development_assess"], ref["video_speaker_development_assess"])
            ident_ok = ident_ok and np.array_equal(z["donor_clip_development_assess"], ref["donor_clip_development_assess"])
            ident_ok = ident_ok and np.array_equal(z["cell_development_assess"], ref["cell_development_assess"])
            ident_ok = ident_ok and np.array_equal(z["y_bin_cal"], ref["y_bin_cal"])
    # per-arm/seed raw/cal losses and metrics
    losses = {}; metrics_by_arm = defaultdict(list); per_seed_selected = {}
    for arm in ARMS:
        for seed in SEEDS:
            z = S[(seed, arm)]["npz"]; meta = S[(seed, arm)]["meta"]
            s_eval = z["s_development_assess"].astype(np.float64)
            p_raw = C.prob_from_logit(s_eval, 1.0)
            p_cal = C.prob_from_logit(s_eval, float(z["T"]))
            loss = logit_nll(s_eval, y_eval, 1.0)
            loss_cal = logit_nll(s_eval, y_eval, float(z["T"]))
            losses[(arm, seed, "raw")] = loss
            losses[(arm, seed, "cal")] = loss_cal
            m_raw = C.binary_metrics(y_eval, p_raw)
            m_cal = C.binary_metrics(y_eval, p_cal)
            rec = {"seed": seed, "raw": m_raw, "calibrated": {**m_cal, "calibrated_nll": m_cal["raw_nll"]},
                   "T": float(z["T"])}
            same_mask = sp_eval == ref["audio_speaker_development_assess"].astype(str)
            rec["shortcut_same_speaker_subset"] = C.binary_metrics(y_eval[same_mask], p_raw[same_mask])
            rec["shortcut_diff_speaker_subset"] = C.binary_metrics(y_eval[~same_mask], p_raw[~same_mask])
            if arm in ("ADD7", "FUSE7"):
                logits = z["logits_development_assess"]
                hard = (np.argmax(logits, axis=1) == 6).astype(np.int64)
                rec["hard_collapse"] = C.hard_collapse_metrics(y_eval, hard)
                s_lin = z["s_lin_development_assess"].astype(np.float64)
                p_lin_raw = C.prob_from_logit(s_lin, 1.0)
                p_lin_cal = C.prob_from_logit(s_lin, float(z["T_lin"]))
                rec["linear_collapse_raw"] = C.binary_metrics(y_eval, p_lin_raw)
                rec["linear_collapse_calibrated"] = C.binary_metrics(y_eval, p_lin_cal)
                rec["T_lin"] = float(z["T_lin"])
            metrics_by_arm[arm].append(rec)
            per_seed_selected[f"seed{seed}_{arm}"] = {
                "selected_lr": meta["selected_lr"], "selected_epoch": meta["selected_epoch"],
                "selected_val_nll": meta["selected_val_nll"], "T": float(z["T"]),
                **({"T_lin": float(z["T_lin"])} if "T_lin" in z.files else {})}
    # aggregate per-arm metrics across seeds (mean/sd across seeds)
    arm_summary = {}
    for arm in ARMS:
        keys = ["raw_nll", "acc", "balanced_acc", "macro_f1", "auroc", "brier", "ece"]
        d = {}
        for k in keys:
            vals = [r["raw"][k] for r in metrics_by_arm[arm]]
            d[f"raw_{k}"] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)),
                             "seed_values": [float(v) for v in vals]}
        for k in keys:
            vals = [r["calibrated"][k] for r in metrics_by_arm[arm]]
            d[f"cal_{k}"] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)),
                             "seed_values": [float(v) for v in vals]}
        for sub in ("shortcut_same_speaker_subset", "shortcut_diff_speaker_subset"):
            for k in ("raw_nll", "acc", "balanced_acc", "macro_f1", "auroc", "brier", "ece"):
                vals = [r[sub][k] for r in metrics_by_arm[arm]]
                d[f"{sub}_{k}"] = {"mean": float(np.nanmean(vals)), "sd": float(np.nanstd(vals, ddof=1)),
                                   "seed_values": [float(v) if not (isinstance(v, float) and math.isnan(v)) else None for v in vals]}
        if arm in ("ADD7", "FUSE7"):
            for k in ("acc", "balanced_acc", "macro_f1"):
                vals = [r["hard_collapse"][k] for r in metrics_by_arm[arm]]
                d[f"hard_{k}"] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)),
                                  "seed_values": [float(v) for v in vals]}
            for prefix in ("linear_collapse_raw", "linear_collapse_calibrated"):
                for k in keys:
                    vals = [r[prefix][k] for r in metrics_by_arm[arm]]
                    d[f"{prefix}_{k}"] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)),
                                          "seed_values": [float(v) for v in vals]}
        arm_summary[arm] = d
    # primary contrasts: seed-averaged per-example losses
    def contrast_delta(armA, armB, kind="raw"):
        return np.mean(np.stack([losses[(armA, s, kind)] - losses[(armB, s, kind)] for s in SEEDS], axis=0), axis=0)

    primary = {}
    for armA, armB, name, sign in PRIMARY_PAIRS:
        delta = contrast_delta(armA, armB, "raw")
        res = speaker_tests(delta, sp_eval, dn_eval, hypothesis_sign=sign, m_bonf=3)
        # per-seed speaker-equal means
        per_seed = []
        for s in SEEDS:
            d_s = losses[(armA, s, "raw")] - losses[(armB, s, "raw")]
            spm = np.asarray([np.mean(d_s[sp_eval == k]) for k in res["speaker_ids_local"]])
            per_seed.append(float(np.mean(spm)))
        res["per_seed_speaker_equal_means"] = per_seed
        res["seed_mean"] = float(np.mean(per_seed)); res["seed_sd"] = float(np.std(per_seed, ddof=1))
        # calibrated contrast secondary
        delta_cal = contrast_delta(armA, armB, "cal")
        res["calibrated_contrast"] = speaker_tests(delta_cal, sp_eval, dn_eval, hypothesis_sign=sign, m_bonf=3)
        primary[name] = res
    # fusion contrasts secondary
    fusion = {}
    for armA, armB, name in FUSION_PAIRS:
        dr = contrast_delta(armA, armB, "raw")
        dc = contrast_delta(armA, armB, "cal")
        fr_raw = speaker_tests(dr, sp_eval, dn_eval, hypothesis_sign=">", m_bonf=2)
        fr_cal = speaker_tests(dc, sp_eval, dn_eval, hypothesis_sign=">", m_bonf=2)
        for x in (fr_raw, fr_cal):
            x["direction"] = "negative (second arm lower NLL)" if x["mean"] < 0 else "positive (first arm lower NLL)"
            x["two_sided_significant_bonf"] = bool(x["p_two_bonf"] < 0.05)
        fusion[name] = {"raw": fr_raw, "calibrated": fr_cal}
    # support/weighting sensitivities for primary contrasts
    sensitivities = {}
    mask_a3p14_eval = ~neutral_eval
    mask_a3p14_cal = ~neutral_cal
    for armA, armB, name, sign in PRIMARY_PAIRS:
        delta = contrast_delta(armA, armB, "raw")
        ex_weight = speaker_tests(delta, sp_eval, dn_eval, weights_mode="example", hypothesis_sign=sign, m_bonf=3)
        # cell-equal weighting over 19 cells
        cells_u = sorted(set(cell_eval.tolist()))
        cell_counts = {c: int(np.sum(cell_eval == c)) for c in cells_u}
        n_c = len(cells_u)
        w_cell = np.asarray([1.0 / (n_c * cell_counts[c]) for c in cell_eval])
        mu_cell = float(np.sum(w_cell * delta))
        # two-way cluster robust for cell weighting (custom weights)
        r = delta - mu_cell; wr = w_cell * r
        def cvar(labels):
            g = defaultdict(float)
            for lab, val in zip(labels, wr):
                g[lab] += float(val)
            vals = np.asarray(list(g.values())); G = len(vals)
            return float((G / (G - 1.0)) * np.sum(vals ** 2)), G
        vs, Gs = cvar(sp_eval); vd, Gd = cvar(dn_eval)
        inter = defaultdict(float)
        for s_, d_, val in zip(sp_eval, dn_eval, wr):
            inter[(s_, d_)] += float(val)
        vi = float(sum(v * v for v in inter.values()))
        se_cell = math.sqrt(max(0.0, vs + vd - vi)); dfc = min(Gs, Gd) - 1
        tcc = float(student_t.ppf(1 - 0.05 / (2 * 3), df=dfc))
        cell_res = {"mean": mu_cell, "two_way_se": se_cell,
                    "two_way_ci95_bonf": [mu_cell - tcc * se_cell, mu_cell + tcc * se_cell]}
        # A3P14 support sensitivity: restrict example mask and speakers with rows
        sp_keep = sorted(set(sp_eval[mask_a3p14_eval].tolist()))
        delta_a = contrast_delta(armA, armB, "raw")
        a_res = speaker_tests(delta_a, sp_eval, dn_eval, active_mask=mask_a3p14_eval,
                              hypothesis_sign=sign, m_bonf=3)
        # calibration subset refit for calibrated contrast on A3P14 (same selected states):
        # recompute per-arm T_refit on source_assess restricted; need saved s_source_assess
        s_cal_by = {}
        for arm in (armA, armB):
            vals = []
            for s in SEEDS:
                z = S[(s, arm)]["npz"]
                s_cal = z["s_source_assess"].astype(np.float64)[mask_a3p14_cal]
                yc = y_cal[mask_a3p14_cal].astype(np.float64)
                vals.append(C.fit_temperature_binary(s_cal, yc)["T"])
            s_cal_by[arm] = vals
        sensitivities[name] = {"example_weighted": ex_weight, "cell_equal_weighted_19": cell_res,
                               "A3P14_support": a_res,
                               "A3P14_n_eval_examples": int(mask_a3p14_eval.sum()),
                               "A3P14_n_speakers": len(sp_keep),
                               "A3P14_T_refit": s_cal_by}
    # shortcuts
    from sklearn.linear_model import LogisticRegression
    tr = data["source_train"]; ev = data["development_assess"]
    shortcuts = {}
    for name, Xtr, Xev in (("video_probe", tr["video"], ev["video"]),
                           ("audio_probe", tr["audio"], ev["audio"])):
        clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
        clf.fit(Xtr, tr["y_bin"])
        p = clf.predict_proba(Xev)[:, 1]
        shortcuts[name] = C.binary_metrics(ev["y_bin"], p)
    # same-speaker shortcut probability estimated on source_train only
    same_tr = tr["video_speaker"] == tr["audio_speaker"]
    ytr = tr["y_bin"]
    p_same = float(np.mean(ytr[same_tr])) if np.any(same_tr) else 0.0
    p_diff = float(np.mean(ytr[~same_tr])) if np.any(~same_tr) else 0.0
    same_ev = ev["video_speaker"] == ev["audio_speaker"]
    p_short = np.where(same_ev, p_same, p_diff)
    shortcuts["same_speaker_shortcut"] = {
        **C.binary_metrics(ev["y_bin"], p_short),
        "p_same_train": p_same, "p_diff_train": p_diff,
        "n_same_train": int(np.sum(same_tr)), "n_diff_train": int(np.sum(~same_tr)),
        "n_same_eval": int(np.sum(same_ev)), "n_diff_eval": int(np.sum(~same_ev)),
        "same_speaker_eval_ironic": int(np.sum((ev["y_bin"] == 1) & same_ev)),
        "same_speaker_eval_nonironic": int(np.sum((ev["y_bin"] == 0) & same_ev)),
    }
    prior = float(np.mean(ytr))
    shortcuts["majority_prior"] = C.binary_metrics(ev["y_bin"], np.full(len(ev["y_bin"]), prior))
    shortcuts["majority_prior"]["prior"] = prior
    # shortcut dominance summary
    best_model_nll = min(arm_summary[a]["raw_raw_nll"]["mean"] for a in ARMS)
    best_model_acc = max(arm_summary[a]["raw_acc"]["mean"] for a in ARMS)
    shortcut_summary = {
        "same_speaker_raw_nll": shortcuts["same_speaker_shortcut"]["raw_nll"],
        "same_speaker_acc": shortcuts["same_speaker_shortcut"]["acc"],
        "same_speaker_auroc": shortcuts["same_speaker_shortcut"]["auroc"],
        "best_model_raw_nll": best_model_nll, "best_model_acc": best_model_acc,
        "shortcut_nll_advantage_vs_best_model": best_model_nll - shortcuts["same_speaker_shortcut"]["raw_nll"],
        "shortcut_acc_advantage_vs_best_model": shortcuts["same_speaker_shortcut"]["acc"] - best_model_acc,
        "evaluation_composition": {"n_same_speaker": int(np.sum(ev["video_speaker"] == ev["audio_speaker"])),
                                   "n_diff_speaker": int(np.sum(ev["video_speaker"] != ev["audio_speaker"])),
                                   "same_speaker_ironic": shortcuts["same_speaker_shortcut"]["same_speaker_eval_ironic"],
                                   "same_speaker_nonironic": shortcuts["same_speaker_shortcut"]["same_speaker_eval_nonironic"],
                                   "diff_speaker_ironic": int(np.sum((ev["video_speaker"] != ev["audio_speaker"]) & (ev["y_bin"] == 1))),
                                   "diff_speaker_nonironic": int(np.sum((ev["video_speaker"] != ev["audio_speaker"]) & (ev["y_bin"] == 0)))},
        "verdict": "SEVERE_SAME_SPEAKER_SHORTCUT_CONFOUND" if shortcuts["same_speaker_shortcut"]["acc"] > best_model_acc + 0.1 else "NO_SEVERE_SHORTCUT",
    }
    # build receipt
    status = "A3_8B_ANALYSIS_VERIFIED" if ident_ok else "A3_8B_ANALYSIS_FAILED"
    rec = {"schema_version": "paper_a_a3_8b_analysis_v1", "status": status,
           "protocol_sha256": sha_file(PROTO), "identity_checks_ok": bool(ident_ok),
           "counts": {"arms": ARMS, "seeds": SEEDS, "eval_n": int(len(y_eval)),
                      "eval_speakers": int(len(set(sp_eval.tolist()))),
                      "eval_unique_donor_clips": int(len(set(dn_eval.tolist()))),
                      "cal_n": int(len(y_cal)), "neutral_base_eval_rows": int(np.sum(neutral_eval))},
           "primary_contrasts": primary, "fusion_contrasts": fusion,
           "arm_summary": arm_summary, "per_seed_selected": per_seed_selected,
           "shortcuts": shortcuts, "shortcut_dominance_summary": shortcut_summary,
           "sensitivities": sensitivities,
           "support_note": "36-cell analysis remains categorical only from A3-8A; empirical primary is CACHED19 cache support.",
           "elapsed_s": __import__("time").time() - t0}
    def sanitize(obj):
        if isinstance(obj, dict):
            return {k: sanitize(v) for k, v in obj.items() if k not in ("speaker_ids_local", "speaker_level_means")}
        if isinstance(obj, list):
            return [sanitize(v) for v in obj]
        return obj
    rec = sanitize(rec)
    json.dump(rec, open(OUT, "w"), indent=2, sort_keys=True, default=str)
    print(json.dumps({"status": status, "identity_ok": ident_ok, "counts": rec["counts"],
                      "primary": {k: {kk: (round(v[kk], 6) if isinstance(v[kk], float) else v[kk]) for kk in
                                      ("mean", "ci95_bonf", "p_dir_bonf", "p_two_bonf", "tost_p_bonf",
                                       "two_way_ci95_bonf", "donor_robust_pass", "decision")}
                                  for k, v in primary.items()},
                      "elapsed_s": rec["elapsed_s"]}, indent=2, default=str))


if __name__ == "__main__":
    main()
