"""A3-9D Part 1: CREMA-D posterior compatibility diagnostic (frozen protocol; no new training)."""
from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import re
import time

import numpy as np
from scipy.stats import kendalltau, rankdata, spearmanr

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV_9CD = os.path.join(DATA, "paper_a-a3_9c_d")
PRIV = os.path.join(DATA, "paper_a-a3_9d")
PROTO = os.path.join(P, "A3_9D_FROZEN_PROTOCOL.json")
FREEZE_RECEIPT = os.path.join(R, "A3_9D_FREEZE_RECEIPT.json")
OUT_RECEIPT = os.path.join(R, "A3_9D_CREMA_POSTERIOR_RECEIPT.json")
SEEDS = [42, 1027, 3407, 67, 666]
CLIP_RE = re.compile(r"^(?P<speaker>[0-9]+)_(?P<sentence>[A-Z]{3})_(?P<emotion>[A-Z]{3})_(?P<intensity>[A-Z]{2})\.wav$")


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parse_clip(cid):
    m = CLIP_RE.match(cid)
    if not m:
        raise ValueError(cid)
    return {"speaker": int(m.group("speaker")), "emotion": m.group("emotion")}


def auroc(score, y):
    y = np.asarray(y, dtype=np.int64)
    s = np.asarray(score, dtype=np.float64)
    pos = y == 1; neg = y == 0
    n1 = int(pos.sum()); n0 = int(neg.sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s, method="average")
    return float((r[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def block_equal_auroc(score, y, block_groups, keep_blocks=None):
    vals = []
    for bi, idx in enumerate(block_groups):
        if keep_blocks is not None and bi not in keep_blocks:
            continue
        vals.append(auroc(score[idx], y[idx]))
    return float(np.mean(vals)), vals


def state_stats(score, E, S):
    out = {}
    for e, s in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        mask = (E == e) & (S == s)
        v = np.asarray(score)[mask]
        out[f"E{e}S{s}"] = {"n": int(mask.sum()), "mean": float(np.mean(v)), "std": float(np.std(v)),
                            "median": float(np.median(v))}
    return out


def eval_metrics(score, E, S, block_groups):
    be, per_block = block_equal_auroc(score, S, block_groups)
    e_strat = {}
    for e in (0, 1):
        vals = []
        for idx in block_groups:
            sub = idx[E[idx] == e]
            vals.append(auroc(score[sub], S[sub]))
        e_strat[f"E{e}"] = {"block_equal_auroc": float(np.mean(vals)), "per_block_min": float(np.min(vals)),
                             "per_block_max": float(np.max(vals)), "n_rows_per_block": int(len(block_groups[0][E[block_groups[0]] == e]))}
    return {"block_equal_auroc": be, "per_block_auroc_min": float(np.min(per_block)),
            "per_block_auroc_max": float(np.max(per_block)), "global_auroc": auroc(score, S),
            "e_stratified_block_equal_auroc": e_strat, "state_stats": state_stats(score, E, S)}


def main():
    t0 = time.time(); c0 = time.process_time()
    proto = json.load(open(PROTO)); freeze = json.load(open(FREEZE_RECEIPT))
    checks = {"protocol_pin": sha_file(PROTO) == freeze["protocol_sha256"],
              "freeze_status": freeze["status"] == "A3_9D_PROTOCOL_FROZEN_VERIFIED"}
    os.makedirs(PRIV, exist_ok=True)
    meta = json.load(open(os.path.join(PRIV_9CD, "diagnostic_metadata_private_v1.json")))
    probe = np.load(os.path.join(PRIV_9CD, "probes_private_v1.npz"))
    probe_test = list(meta["split"]["probe_test"])
    head_fit = set(meta["split"]["head_fit"])
    checks["split_counts"] = bool(len(probe_test) == 941 and len(head_fit) == 1416 and not (set(probe_test) & head_fit))
    # class alignment and probability checks
    audio_classes = probe["audio_classes"].astype(np.int64)
    video_classes = probe["video_classes"].astype(np.int64)
    speaker_order = [parse_clip(c)["speaker"] for c in probe_test]
    checks["class_alignment"] = bool(np.array_equal(audio_classes, video_classes) and
                                     np.array_equal(audio_classes, np.asarray(sorted(set(speaker_order)))) and
                                     np.array_equal(probe["audio_test_speaker"], np.asarray(speaker_order)) and
                                     np.array_equal(probe["video_test_speaker"], np.asarray(speaker_order)))
    p_audio = probe["audio_test_proba"].astype(np.float64)
    p_video = probe["video_test_proba"].astype(np.float64)
    prob_checks = {}
    for mod, p in [("audio", p_audio), ("video", p_video)]:
        prob_checks[mod] = {"finite": bool(np.isfinite(p).all()), "nonnegative": bool((p >= 0).all()),
                            "row_sum_max_abs_dev": float(np.max(np.abs(p.sum(1) - 1.0))),
                            "min": float(p.min()), "max": float(p.max())}
    checks["probability_normalization"] = all(v["finite"] and v["nonnegative"] and v["row_sum_max_abs_dev"] <= 1e-5 for v in prob_checks.values())
    # recompute probabilities from saved parameters + raw features
    man = json.load(open(os.path.join(DATA, "paper_a-a1e0r2/role_dataset/protocol_r_role_manifest_private_v1.json")))["rows"]
    tr_rows = sorted([r for r in man if r["role"] == "source_train"], key=lambda r: int(r["row_index_in_role"]))
    recompute = {}
    for mod, saved_p in [("audio", p_audio), ("video", p_video)]:
        raw_feat = np.load(os.path.join(DATA, f"paper_a-a1e1a/features/features_v1/{mod}/source_train_features.npy")).astype(np.float64)
        mp = {}
        for i, r in enumerate(tr_rows):
            cid = str(r["audio_source_clip_id"] if mod == "audio" else r["video_clip_id"])
            mp.setdefault(cid, i)
        X = np.stack([raw_feat[mp[c]] for c in probe_test])
        mu = probe[f"{mod}_mean"].astype(np.float64); sd = probe[f"{mod}_scale"].astype(np.float64)
        coef = probe[f"{mod}_coef"].astype(np.float64); b = probe[f"{mod}_intercept"].astype(np.float64)
        Xs = (X - mu) / sd
        lg = Xs @ coef.T + b
        lg -= lg.max(1, keepdims=True)
        pr = np.exp(lg); pr /= pr.sum(1, keepdims=True)
        recompute[mod] = {"max_abs_prob_diff": float(np.max(np.abs(pr - saved_p))),
                          "argmax_agreement": float(np.mean(np.argmax(pr, 1) == np.argmax(saved_p, 1)))}
    checks["clip_mapping_recompute"] = all(v["max_abs_prob_diff"] <= 1e-5 and v["argmax_agreement"] == 1.0 for v in recompute.values())
    # reconstruct 98 familiar probe_test fully crossed blocks
    blocks = sorted(meta["familiar_blocks"]["probe_test"], key=lambda b: b["block_id"])
    checks["probe_test_block_count"] = len(blocks) == 98
    clip_to_probe_index = {c: i for i, c in enumerate(probe_test)}
    rows = []
    all_block_clips = set()
    for bi, b in enumerate(blocks):
        cell_clips = {cid for cell in b["cells"].values() for cid in (cell["video_clip_id"], cell["audio_clip_id"])}
        all_block_clips |= cell_clips
        sp = list(b["speaker_pair"]); em = list(b["emotion_pair"])
        for E, S in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            for sv in sp:
                for ev in em:
                    sa = sv if S == 0 else [x for x in sp if x != sv][0]
                    ea = ev if E == 0 else [x for x in em if x != ev][0]
                    vid = b["cells"][f"{sv}|{ev}"]["video_clip_id"]
                    aid = b["cells"][f"{sa}|{ea}"]["audio_clip_id"]
                    pv, pa = parse_clip(vid), parse_clip(aid)
                    truth_S = int(pv["speaker"] != pa["speaker"])
                    truth_E = int(pv["emotion"] != pa["emotion"])
                    if (vid not in cell_clips) or (aid not in cell_clips) or (vid not in clip_to_probe_index) or (aid not in clip_to_probe_index):
                        checks["split_isolation"] = False
                    if truth_S != S or truth_E != E or pv["speaker"] != int(sv) or pv["emotion"] != ev or pa["speaker"] != int(sa) or pa["emotion"] != ea:
                        checks["pair_row_truth_consistency"] = False
                    rows.append({"block_index": bi, "block_id": b["block_id"], "E": E, "S": S,
                                 "video_clip_id": vid, "audio_clip_id": aid,
                                 "video_probe_index": clip_to_probe_index[vid], "audio_probe_index": clip_to_probe_index[aid]})
    checks.setdefault("split_isolation", True)
    checks.setdefault("pair_row_truth_consistency", True)
    checks["split_isolation"] = bool(checks["split_isolation"] and not (all_block_clips & head_fit)
                                     and all_block_clips <= set(probe_test) and not (all_block_clips & set(meta["split"]["head_fit"])))
    # Also verify familiar head_fit blocks exclude probe_test clips; use metadata only (no recompute of fit)
    head_block_clips = {c for b in meta["familiar_blocks"]["head_fit"] for cell in b["cells"].values()
                        for c in (cell["video_clip_id"], cell["audio_clip_id"])}
    checks["fit_probe_block_isolation"] = bool(not (head_block_clips & all_block_clips) and not (head_block_clips & set(probe_test)))
    checks["row_count_1568"] = len(rows) == 1568
    # duplicate pair check
    pair_keys = [(r["video_clip_id"], r["audio_clip_id"]) for r in rows]
    checks["no_duplicate_pair_rows"] = len(set(pair_keys)) == len(pair_keys) and all(a != b for a, b in pair_keys)
    E = np.asarray([r["E"] for r in rows], dtype=np.int64)
    S = np.asarray([r["S"] for r in rows], dtype=np.int64)
    block_arr = np.asarray([r["block_index"] for r in rows], dtype=np.int64)
    block_groups = [np.where(block_arr == bi)[0] for bi in range(len(blocks))]
    checks["state_counts_balanced"] = bool(all(np.sum((E == e) & (S == s)) == 392 for e in (0, 1) for s in (0, 1))
                                           and all(len(idx) == 16 for idx in block_groups))
    vidx = np.asarray([r["video_probe_index"] for r in rows], dtype=np.int64)
    aidx = np.asarray([r["audio_probe_index"] for r in rows], dtype=np.int64)
    p_a_rows = p_audio[aidx]
    p_v_rows = p_video[vidx]
    mismatch = 1.0 - np.sum(p_a_rows * p_v_rows, axis=1)
    posterior_metrics = eval_metrics(mismatch, E, S, block_groups)
    # saved familiar FUSE2-S predictions
    fuse_scores = {}
    fuse_metrics = {}
    ranking = {}
    for seed in SEEDS:
        fp = os.path.join(PRIV_9CD, "familiar_s", f"seed{seed}", "logits.npz")
        meta_f = json.load(open(os.path.join(PRIV_9CD, "familiar_s", f"seed{seed}", "meta.json")))
        logits = np.load(fp)["probe_test_epoch20"].astype(np.float64)
        checks[f"fuse2_shape_seed{seed}"] = bool(logits.shape == (1568, 2) and np.isfinite(logits).all() and meta_f["n_probe_test_blocks"] == 98)
        s_f = logits[:, 1] - logits[:, 0]
        fuse_scores[seed] = s_f
        fuse_metrics[str(seed)] = eval_metrics(s_f, E, S, block_groups)
        rho, pval = spearmanr(mismatch, s_f)
        tau, tpval = kendalltau(mismatch, s_f)
        block_rhos = []
        for idx in block_groups:
            rr, _ = spearmanr(mismatch[idx], s_f[idx])
            block_rhos.append(float(rr) if np.isfinite(rr) else float("nan"))
        ranking[str(seed)] = {"overall_spearman_rho": float(rho), "overall_spearman_p": float(pval),
                              "overall_kendall_tau": float(tau), "overall_kendall_p": float(tpval),
                              "block_equal_spearman_rho": float(np.nanmean(block_rhos)),
                              "block_spearman_min": float(np.nanmin(block_rhos)),
                              "block_spearman_max": float(np.nanmax(block_rhos))}
    # mean FUSE2 metrics and posterior differences
    mean_fuse = {}
    for key_path in [("block_equal_auroc",), ("global_auroc",), ("e_stratified_block_equal_auroc", "E0", "block_equal_auroc"),
                     ("e_stratified_block_equal_auroc", "E1", "block_equal_auroc")]:
        vals = []
        for seed in SEEDS:
            x = fuse_metrics[str(seed)]
            for k in key_path:
                x = x[k]
            vals.append(float(x))
        name = "_".join(key_path)
        mean_fuse[name] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)), "values_by_seed": vals}
    post_vs_fuse = {
        "posterior_block_equal_auroc_minus_mean_fuse2": posterior_metrics["block_equal_auroc"] - mean_fuse["block_equal_auroc"]["mean"],
        "posterior_global_auroc_minus_mean_fuse2": posterior_metrics["global_auroc"] - mean_fuse["global_auroc"]["mean"],
        "posterior_E0_auroc_minus_mean_fuse2": posterior_metrics["e_stratified_block_equal_auroc"]["E0"]["block_equal_auroc"] - mean_fuse["e_stratified_block_equal_auroc_E0_block_equal_auroc"]["mean"],
        "posterior_E1_auroc_minus_mean_fuse2": posterior_metrics["e_stratified_block_equal_auroc"]["E1"]["block_equal_auroc"] - mean_fuse["e_stratified_block_equal_auroc_E1_block_equal_auroc"]["mean"],
    }
    # posterior class deletion sensitivity
    class_del = {}
    for k, spk in enumerate(audio_classes.tolist()):
        pa = p_audio.copy(); pv = p_video.copy()
        pa[:, k] = 0.0; pv[:, k] = 0.0
        pa /= pa.sum(1, keepdims=True); pv /= pv.sum(1, keepdims=True)
        sc = 1.0 - np.sum(pa[aidx] * pv[vidx], axis=1)
        be, _ = block_equal_auroc(sc, S, block_groups)
        class_del[str(int(spk))] = {"block_equal_auroc": be, "global_auroc": auroc(sc, S),
                                     "state_means": {kk: vv["mean"] for kk, vv in state_stats(sc, E, S).items()}}
    cd_vals = [v["block_equal_auroc"] for v in class_del.values()]
    cd_min_spk = min(class_del, key=lambda s: class_del[s]["block_equal_auroc"])
    cd_max_spk = max(class_del, key=lambda s: class_del[s]["block_equal_auroc"])
    class_del_summary = {
        "n_speakers": len(class_del), "mean_block_equal_auroc": float(np.mean(cd_vals)),
        "std_block_equal_auroc": float(np.std(cd_vals, ddof=1)), "min_block_equal_auroc": float(np.min(cd_vals)),
        "max_block_equal_auroc": float(np.max(cd_vals)), "min_speaker": int(cd_min_spk), "max_speaker": int(cd_max_spk),
        "max_abs_delta_from_baseline": float(np.max(np.abs(np.asarray(cd_vals) - posterior_metrics["block_equal_auroc"]))),
    }
    # block-level speaker deletion sensitivity
    block_del = {}
    all_speakers = sorted({int(x) for b in blocks for x in b["speaker_pair"]})
    for spk in all_speakers:
        keep = {bi for bi, b in enumerate(blocks) if str(spk) not in [str(x) for x in b["speaker_pair"]]}
        sc = mismatch
        be, _ = block_equal_auroc(sc, S, block_groups, keep_blocks=keep)
        block_del[str(spk)] = {"block_equal_auroc": be, "n_blocks_retained": len(keep)}
    bd_vals = [v["block_equal_auroc"] for v in block_del.values()]
    bd_min = min(block_del, key=lambda s: block_del[s]["block_equal_auroc"])
    bd_max = max(block_del, key=lambda s: block_del[s]["block_equal_auroc"])
    block_del_summary = {
        "n_speakers": len(block_del), "mean_block_equal_auroc": float(np.mean(bd_vals)),
        "std_block_equal_auroc": float(np.std(bd_vals, ddof=1)), "min_block_equal_auroc": float(np.min(bd_vals)),
        "max_block_equal_auroc": float(np.max(bd_vals)), "min_speaker": int(bd_min), "max_speaker": int(bd_max),
        "n_blocks_retained_min": int(min(v["n_blocks_retained"] for v in block_del.values())),
        "n_blocks_retained_max": int(max(v["n_blocks_retained"] for v in block_del.values())),
        "max_abs_delta_from_baseline": float(np.max(np.abs(np.asarray(bd_vals) - posterior_metrics["block_equal_auroc"]))),
    }
    # deterministic class permutation negative controls
    rng = np.random.default_rng(20261228)
    perm_aurocs = []; perm_globals = []
    for _ in range(200):
        perm = rng.permutation(len(audio_classes))
        sc = 1.0 - np.sum(p_a_rows * p_v_rows[:, perm], axis=1)
        be, _ = block_equal_auroc(sc, S, block_groups)
        perm_aurocs.append(be); perm_globals.append(auroc(sc, S))
    perm_aurocs = np.asarray(perm_aurocs); perm_globals = np.asarray(perm_globals)
    p_emp = (1 + int(np.sum(perm_aurocs >= posterior_metrics["block_equal_auroc"]))) / 201.0
    perm_summary = {
        "K": 200, "rng_seed": 20261228, "block_equal_auroc_mean": float(perm_aurocs.mean()),
        "block_equal_auroc_std": float(perm_aurocs.std(ddof=1)), "block_equal_auroc_min": float(perm_aurocs.min()),
        "block_equal_auroc_max": float(perm_aurocs.max()),
        "block_equal_auroc_q025": float(np.quantile(perm_aurocs, 0.025)),
        "block_equal_auroc_q975": float(np.quantile(perm_aurocs, 0.975)),
        "empirical_p_ge_baseline": float(p_emp),
        "global_auroc_mean": float(perm_globals.mean()), "global_auroc_std": float(perm_globals.std(ddof=1)),
    }
    cyc_aurocs = []; cyc_globals = []
    for shift in range(1, len(audio_classes)):
        sc = 1.0 - np.sum(p_a_rows * np.roll(p_v_rows, shift, axis=1), axis=1)
        be, _ = block_equal_auroc(sc, S, block_groups)
        cyc_aurocs.append(be); cyc_globals.append(auroc(sc, S))
    cyc_aurocs = np.asarray(cyc_aurocs); cyc_globals = np.asarray(cyc_globals)
    cyclic_summary = {
        "K": 42, "block_equal_auroc_mean": float(cyc_aurocs.mean()),
        "block_equal_auroc_std": float(cyc_aurocs.std(ddof=1)), "block_equal_auroc_min": float(cyc_aurocs.min()),
        "block_equal_auroc_max": float(cyc_aurocs.max()),
        "global_auroc_mean": float(cyc_globals.mean()), "global_auroc_std": float(cyc_globals.std(ddof=1)),
    }
    checks["all_metric_checks"] = bool(all(v for k, v in checks.items() if k.startswith("fuse2_shape_")) and
                                       all(np.isfinite([posterior_metrics["block_equal_auroc"], posterior_metrics["global_auroc"]])))
    status = "A3_9D_CREMA_POSTERIOR_VERIFIED" if all(checks.values()) else "A3_9D_CREMA_POSTERIOR_FAILED"
    # private outputs
    private = {
        "schema_version": "paper_a_a3_9d_crema_posterior_private_v1",
        "rows": rows,
        "posterior_mismatch_score": mismatch.tolist(),
        "fuse2_s_scores_by_seed": {str(s): fuse_scores[s].tolist() for s in SEEDS},
        "class_deletion_by_speaker": class_del,
        "block_deletion_by_speaker": block_del,
        "random_permutation_block_equal_auroc": perm_aurocs.tolist(),
        "cyclic_shift_block_equal_auroc": cyc_aurocs.tolist(),
        "recompute": recompute,
    }
    private_path = os.path.join(PRIV, "crema_posterior_private_v1.json")
    json.dump(private, open(private_path, "w"), indent=2, sort_keys=True)
    receipt = {
        "schema_version": "paper_a_a3_9d_crema_posterior_receipt_v1",
        "status": status, "date": "2026-12-28", "starting_head": "6f6f129eb81627dc86513cf97a3b3bdd1f8" if False else "6f6f129eb81627dc86513cf97e649ba3a3bdd1f8",
        "protocol_sha256": sha_file(PROTO), "checks": checks,
        "artifact_verification": {"probability_checks": prob_checks, "recompute_from_saved_parameters": recompute},
        "dataset": {"n_blocks": len(blocks), "n_rows": len(rows), "n_probe_test_clips": len(probe_test),
                    "probe_test_used_clips": len(all_block_clips), "state_counts": dict(collections.Counter(f"E{int(e)}S{int(s)}" for e, s in zip(E, S)))},
        "posterior_metrics": posterior_metrics,
        "fuse2_s_metrics_by_seed": fuse_metrics, "fuse2_s_mean_metrics": mean_fuse,
        "posterior_vs_fuse2": post_vs_fuse, "ranking": ranking,
        "speaker_deletion": {"posterior_class_deletion": class_del_summary, "block_speaker_deletion": block_del_summary},
        "class_permutation_controls": {"random_global_permutations": perm_summary, "cyclic_shifts": cyclic_summary},
        "interpretation": "Descriptive compatibility only: mismatch score is 1-dot of two probe softmax outputs, not a calibrated probability; probes/familiar FUSE2-S both trained on familiar source_train speakers and cannot support unseen-speaker transfer claims.",
        "elapsed_s": time.time() - t0, "cpu_s": time.process_time() - c0,
    }
    json.dump(receipt, open(OUT_RECEIPT, "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": status, "checks": checks,
                      "posterior_be_auroc": posterior_metrics["block_equal_auroc"],
                      "posterior_global_auroc": posterior_metrics["global_auroc"],
                      "posterior_E0_E1": {k: v["block_equal_auroc"] for k, v in posterior_metrics["e_stratified_block_equal_auroc"].items()},
                      "fuse2_mean_be_auroc": mean_fuse["block_equal_auroc"]["mean"],
                      "ranking_mean_rho": float(np.mean([v["overall_spearman_rho"] for v in ranking.values()])),
                      "class_del_range": [class_del_summary["min_block_equal_auroc"], class_del_summary["max_block_equal_auroc"]],
                      "block_del_range": [block_del_summary["min_block_equal_auroc"], block_del_summary["max_block_equal_auroc"]],
                      "perm_mean_std": [perm_summary["block_equal_auroc_mean"], perm_summary["block_equal_auroc_std"]],
                      "cyclic_mean_std": [cyclic_summary["block_equal_auroc_mean"], cyclic_summary["block_equal_auroc_std"]],
                      "elapsed_s": receipt["elapsed_s"]}, indent=1))
    if status != "A3_9D_CREMA_POSTERIOR_VERIFIED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
