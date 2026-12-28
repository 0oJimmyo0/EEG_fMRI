"""Independent verifier for A3-9D (CREMA-D posterior compatibility, erratum, CoMM construction)."""
from __future__ import annotations

import collections
import glob
import hashlib
import json
import math
import os
import re
import sys
import time

import numpy as np
from scipy.stats import kendalltau, rankdata, spearmanr

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV_9CD = os.path.join(DATA, "paper_a-a3_9c_d")
PRIV_8G = os.path.join(DATA, "paper_a-a3_8g")
PRIV_8F = os.path.join(DATA, "paper_a-a3_8f")
PRIV_9C = os.path.join(DATA, "paper_a-a3_9c")
PRIV = os.path.join(DATA, "paper_a-a3_9d")
PROTO = os.path.join(P, "A3_9D_FROZEN_PROTOCOL.json")
FREEZE_R = os.path.join(R, "A3_9D_FREEZE_RECEIPT.json")
POST_R = os.path.join(R, "A3_9D_CREMA_POSTERIOR_RECEIPT.json")
COMM_R = os.path.join(R, "A3_9D_COMM_CONSTRUCTION_RECEIPT.json")
ERR_R = os.path.join(R, "A3_9D_ERRATUM_RECEIPT.json")
OUT_R = os.path.join(R, "A3_9D_VERIFY_RECEIPT.json")
SEEDS = [42, 1027, 3407, 67, 666]
Q_GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
ROLES = ["fit", "selection", "calibration", "evaluation"]
FIXED_ROLES = ["selection", "calibration", "evaluation"]
STATE_PAIR = {"A": ("00", "11"), "B": ("01", "10")}
STATE_ORDER = ["00", "01", "10", "11"]
LN2 = math.log(2.0)
CLIP_RE = re.compile(r"^(?P<speaker>[0-9]+)_(?P<sentence>[A-Z]{3})_(?P<emotion>[A-Z]{3})_(?P<intensity>[A-Z]{2})\.wav$")


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_obj(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def entropy_binary(q):
    if q <= 0.0 or q >= 1.0:
        return 0.0
    return float(-q * math.log(q) - (1.0 - q) * math.log(1.0 - q))


def parse_clip(cid):
    m = CLIP_RE.match(cid)
    if not m:
        raise ValueError(cid)
    return {"speaker": int(m.group("speaker")), "emotion": m.group("emotion")}


def auroc(score, y):
    y = np.asarray(y, dtype=np.int64); s = np.asarray(score, dtype=np.float64)
    pos = y == 1; neg = y == 0; n1 = int(pos.sum()); n0 = int(neg.sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s, method="average")
    return float((r[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def block_equal_auroc(score, y, groups, keep=None):
    vals = []
    for bi, idx in enumerate(groups):
        if keep is not None and bi not in keep:
            continue
        vals.append(auroc(score[idx], y[idx]))
    return float(np.mean(vals)), vals


def compare_num(label, got, want, tol, errs, count_holder):
    count_holder[0] += 1
    if isinstance(want, bool) or isinstance(got, bool):
        if bool(got) != bool(want):
            errs.append(f"{label}: {got} != {want}")
        return
    if isinstance(want, (int, float)) and isinstance(got, (int, float)):
        if not (math.isfinite(float(got)) and math.isfinite(float(want))) or abs(float(got) - float(want)) > tol:
            errs.append(f"{label}: {got} vs {want}")
        return
    if got != want:
        errs.append(f"{label}: {got} != {want}")


def resolve_label(label):
    if label.startswith("private:"):
        return os.path.join(DATA, label[len("private:"):])
    return os.path.join(WORKTREE, label)


def verify_posterior(post_r):
    errs = []; cnt = [0]
    meta = json.load(open(os.path.join(PRIV_9CD, "diagnostic_metadata_private_v1.json")))
    probe = np.load(os.path.join(PRIV_9CD, "probes_private_v1.npz"))
    probe_test = list(meta["split"]["probe_test"])
    pA = probe["audio_test_proba"].astype(np.float64); pV = probe["video_test_proba"].astype(np.float64)
    classes = probe["audio_classes"].astype(np.int64)
    sp = [parse_clip(c)["speaker"] for c in probe_test]
    if not (np.array_equal(probe["video_classes"].astype(np.int64), classes) and np.array_equal(classes, np.asarray(sorted(set(sp))))
            and np.array_equal(probe["audio_test_speaker"].astype(np.int64), np.asarray(sp))
            and np.array_equal(probe["video_test_speaker"].astype(np.int64), np.asarray(sp))):
        errs.append("posterior class alignment failed")
    if not (np.isfinite(pA).all() and np.isfinite(pV).all() and (pA >= 0).all() and (pV >= 0).all()
            and np.max(np.abs(pA.sum(1) - 1)) <= 1e-5 and np.max(np.abs(pV.sum(1) - 1)) <= 1e-5):
        errs.append("posterior normalization failed")
    blocks = sorted(meta["familiar_blocks"]["probe_test"], key=lambda b: b["block_id"])
    probe_index = {c: i for i, c in enumerate(probe_test)}
    rows = []
    for bi, b in enumerate(blocks):
        spk = list(b["speaker_pair"]); emo = list(b["emotion_pair"])
        for E, S in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            for sv in spk:
                for ev in emo:
                    sa = sv if S == 0 else [x for x in spk if x != sv][0]
                    ea = ev if E == 0 else [x for x in emo if x != ev][0]
                    vid = b["cells"][f"{sv}|{ev}"]["video_clip_id"]; aid = b["cells"][f"{sa}|{ea}"]["audio_clip_id"]
                    rows.append((bi, E, S, vid, aid, probe_index[vid], probe_index[aid]))
    E = np.asarray([r[1] for r in rows]); S = np.asarray([r[2] for r in rows])
    bidx = np.asarray([r[0] for r in rows]); vidx = np.asarray([r[5] for r in rows]); aidx = np.asarray([r[6] for r in rows])
    groups = [np.where(bidx == bi)[0] for bi in range(len(blocks))]
    score = 1.0 - np.sum(pA[aidx] * pV[vidx], axis=1)
    be, per = block_equal_auroc(score, S, groups)
    compare_num("posterior.be", be, post_r["posterior_metrics"]["block_equal_auroc"], 1e-12, errs, cnt)
    compare_num("posterior.global", auroc(score, S), post_r["posterior_metrics"]["global_auroc"], 1e-12, errs, cnt)
    for e in (0, 1):
        vals = [auroc(score[idx[E[idx] == e]], S[idx[E[idx] == e]]) for idx in groups]
        compare_num(f"posterior.E{e}", np.mean(vals), post_r["posterior_metrics"]["e_stratified_block_equal_auroc"][f"E{e}"]["block_equal_auroc"], 1e-12, errs, cnt)
    for e, s in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        m = (E == e) & (S == s)
        compare_num(f"posterior.state{e}{s}", np.mean(score[m]), post_r["posterior_metrics"]["state_stats"][f"E{e}S{s}"]["mean"], 1e-12, errs, cnt)
    # FUSE2 metrics and rankings
    fuse_scores = {}
    for seed in SEEDS:
        lg = np.load(os.path.join(PRIV_9CD, "familiar_s", f"seed{seed}", "logits.npz"))["probe_test_epoch20"].astype(np.float64)
        sf = lg[:, 1] - lg[:, 0]; fuse_scores[seed] = sf
        be_f, _ = block_equal_auroc(sf, S, groups)
        compare_num(f"fuse2_be_{seed}", be_f, post_r["fuse2_s_metrics_by_seed"][str(seed)]["block_equal_auroc"], 1e-12, errs, cnt)
        for e in (0, 1):
            vals = [auroc(sf[idx[E[idx] == e]], S[idx[E[idx] == e]]) for idx in groups]
            compare_num(f"fuse2_E{e}_{seed}", np.mean(vals), post_r["fuse2_s_metrics_by_seed"][str(seed)]["e_stratified_block_equal_auroc"][f"E{e}"]["block_equal_auroc"], 1e-12, errs, cnt)
        rho, _ = spearmanr(score, sf); tau, _ = kendalltau(score, sf)
        compare_num(f"rank_rho_{seed}", rho, post_r["ranking"][str(seed)]["overall_spearman_rho"], 1e-9, errs, cnt)
        compare_num(f"rank_tau_{seed}", tau, post_r["ranking"][str(seed)]["overall_kendall_tau"], 1e-9, errs, cnt)
    # deletion sensitivity summaries
    cd = []
    for k in range(len(classes)):
        pa = pA.copy(); pv = pV.copy(); pa[:, k] = 0; pv[:, k] = 0
        pa /= pa.sum(1, keepdims=True); pv /= pv.sum(1, keepdims=True)
        sc = 1.0 - np.sum(pa[aidx] * pv[vidx], axis=1)
        cd.append(block_equal_auroc(sc, S, groups)[0])
    s = post_r["speaker_deletion"]["posterior_class_deletion"]
    compare_num("class_del_mean", np.mean(cd), s["mean_block_equal_auroc"], 1e-12, errs, cnt)
    compare_num("class_del_max", np.max(cd), s["max_block_equal_auroc"], 1e-12, errs, cnt)
    bd = []
    for spk in sorted({int(x) for b in blocks for x in b["speaker_pair"]}):
        keep = {bi for bi, b in enumerate(blocks) if str(spk) not in [str(x) for x in b["speaker_pair"]]}
        bd.append(block_equal_auroc(score, S, groups, keep=keep)[0])
    s2 = post_r["speaker_deletion"]["block_speaker_deletion"]
    compare_num("block_del_mean", np.mean(bd), s2["mean_block_equal_auroc"], 1e-12, errs, cnt)
    compare_num("block_del_min", np.min(bd), s2["min_block_equal_auroc"], 1e-12, errs, cnt)
    # permutation controls
    p_a_rows = pA[aidx]; p_v_rows = pV[vidx]
    rng = np.random.default_rng(20261228)
    perm_auroc = []
    for _ in range(200):
        perm = rng.permutation(len(classes))
        sc = 1.0 - np.sum(p_a_rows * p_v_rows[:, perm], axis=1)
        perm_auroc.append(block_equal_auroc(sc, S, groups)[0])
    ps = post_r["class_permutation_controls"]["random_global_permutations"]
    compare_num("perm_mean", np.mean(perm_auroc), ps["block_equal_auroc_mean"], 1e-12, errs, cnt)
    compare_num("perm_std", np.std(perm_auroc, ddof=1), ps["block_equal_auroc_std"], 1e-12, errs, cnt)
    cyc = []
    for shift in range(1, len(classes)):
        sc = 1.0 - np.sum(p_a_rows * np.roll(p_v_rows, shift, axis=1), axis=1)
        cyc.append(block_equal_auroc(sc, S, groups)[0])
    cs = post_r["class_permutation_controls"]["cyclic_shifts"]
    compare_num("cyclic_mean", np.mean(cyc), cs["block_equal_auroc_mean"], 1e-12, errs, cnt)
    compare_num("cyclic_std", np.std(cyc, ddof=1), cs["block_equal_auroc_std"], 1e-12, errs, cnt)
    return errs, cnt[0]


def verify_erratum(er_r):
    errs = []
    base = os.path.join(PRIV_9C, "runs")
    counts = collections.Counter(); by_d = collections.defaultdict(collections.Counter); total = 0
    for p in sorted(glob.glob(base + "/*/FUSE2/*/q*/seed*/meta.json")):
        m = json.load(open(p)); sec = m.get("secondary")
        if not sec:
            continue
        total += 1; se = int(sec["selected_epoch"]); counts[se] += 1; by_d[m["design"]][se] += 1
    if not (total == 70 and counts[2] == 59 and counts[1] == 6 and counts[3] == 5
            and by_d["unrestricted_intensity_slot_sentence"][2] == 35
            and by_d["xx_slot_sentence"][2] == 24):
        errs.append("erratum counts mismatch")
    s = er_r["summary"]
    if not (s["total_fuse2_runs_with_secondary"] == total and s["selected_epoch_counts"] == {str(k): v for k, v in sorted(counts.items())}):
        errs.append("erratum receipt summary mismatch")
    md = os.path.join(P, "A3_9D_ERRATUM_ALL_EPOCH2.md")
    if not os.path.exists(md) or "59 of 70" not in open(md).read():
        errs.append("erratum file missing/incorrect")
    return errs


def verify_comm(comm_r):
    errs = []; cnt = [0]
    # load A3-8G fit/roles
    feat = np.load(os.path.join(PRIV_8F, "coMM_content_unique_features_private_v1.npz"))
    hashes = [str(x) for x in feat["image_hash"].tolist()]
    feature_index = {h: i for i, h in enumerate(hashes)}
    source_seed = feat["source_seed"].astype(np.int64)
    role_rows = {}; role_groups = {}
    for role in ROLES:
        obj = json.load(open(os.path.join(PRIV_8G, "blocks", f"{role}_blocks.json")))
        rows = sorted(obj["rows"], key=lambda r: int(r["row_index"]))
        role_rows[role] = rows
        groups = collections.OrderedDict()
        for r in rows:
            groups.setdefault((int(r["block_index"]), int(r["block_instance"])), []).append(r)
        role_groups[role] = groups
    fit_groups = role_groups["fit"]
    # independent inventory selection
    cur = {f"{k[0]}:{k[1]}": {"key": k, "rows": rs} for k, rs in fit_groups.items()}
    # derive attrs from row0
    for bid, b in cur.items():
        r0 = b["rows"][0]
        b.update({"block_id": bid, "shape": int(r0["shape"]), "color1": int(r0["color1"]), "color2": int(r0["color2"]),
                  "texture1": int(r0["texture1"]), "texture2": int(r0["texture2"])})
    B_train = 20 * (len(cur) // 20)
    while len(cur) > B_train:
        sc = collections.Counter(); cc = collections.Counter(); tc = collections.Counter()
        for b in cur.values():
            sc[b["shape"]] += 1; cc[b["color1"]] += 1; cc[b["color2"]] += 1; tc[b["texture1"]] += 1; tc[b["texture2"]] += 1
        best = None; best_key = None
        for bid, b in cur.items():
            harm = sum((1000000.0 if cnt <= 1 else 1.0 / cnt) for cnt in
                       [sc[b["shape"]], cc[b["color1"]], cc[b["color2"]], tc[b["texture1"]], tc[b["texture2"]]])
            key = (round(harm, 12), b["key"][0], b["key"][1])
            if best_key is None or key < best_key:
                best_key = key; best = bid
        cur.pop(best)
    selected_ids = sorted(cur.keys(), key=lambda bid: tuple(int(x) for x in bid.split(":")))
    blocks_manifest = json.load(open(os.path.join(PRIV, "comm_blocks_private_v1.json")))
    manifest_ids = [b["block_id"] for b in blocks_manifest["inventory"]["blocks"]]
    if manifest_ids != selected_ids:
        errs.append("inventory selection mismatch")
    excluded_manifest = sorted(b["block_id"] for b in blocks_manifest["inventory"]["excluded_blocks"])
    excluded_ind = sorted(set(f"{k[0]}:{k[1]}" for k in fit_groups) - set(selected_ids))
    if excluded_manifest != excluded_ind:
        errs.append("excluded inventory mismatch")
    selected_shape_counts = collections.Counter(int(cur[bid]["shape"]) for bid in selected_ids)
    shape_weight = {str(s): 1.0 / (10.0 * selected_shape_counts[s] * 16.0) for s in sorted(selected_shape_counts)}
    if blocks_manifest["inventory"]["shape_weight_q"] != shape_weight:
        errs.append("shape weight manifest mismatch")
    # assignments independent check
    asg_doc = json.load(open(os.path.join(PRIV, "comm_assignments_private_v1.json")))
    asg = asg_doc["assignments"]
    hashes_set = set()
    for seed in SEEDS:
        a = asg[str(seed)]
        q_m = [int(round(q * 1700)) for q in Q_GRID]
        if a["q_m"] != q_m or a["layer_sizes"] != [q_m[i + 1] - q_m[i] for i in range(6)]:
            errs.append(f"assignment sizes seed{seed}")
        layers = a["layers_sorted"]
        flat = [bid for layer in layers for bid in layer]
        if sorted(flat, key=lambda x: tuple(int(y) for y in x.split(":"))) != selected_ids or any(len(layers[i]) != q_m[i + 1] - q_m[i] for i in range(6)):
            errs.append(f"assignment partition seed{seed}")
        for l in layers:
            if l != sorted(l, key=lambda x: tuple(int(y) for y in x.split(":"))):
                errs.append(f"layer sorting seed{seed}")
        conf_by_q = []
        for qi, q in enumerate(Q_GRID):
            if qi == 0:
                conf = []
            else:
                conf = [bid for l in range(min(qi, 6)) for bid in layers[l]]
                conf.sort(key=lambda x: tuple(int(y) for y in x.split(":")))
            conf_by_q.append(conf)
            if conf != a["q_conflicts"][qi]["conflict_block_ids"] or len(conf) != int(round(q * 1700)):
                errs.append(f"conflict set seed{seed} q{q}")
        payload = {"seed": seed, "q_grid": Q_GRID, "q_m": q_m, "layers_sorted": layers, "conflict_block_ids_by_q": conf_by_q}
        h = sha_obj(payload)
        if h != a["assignment_hash"]:
            errs.append(f"assignment hash seed{seed}")
        hashes_set.add(h)
        # balance metrics recompute
        for t, q in enumerate(Q_GRID[1:6]):
            conf = set(conf_by_q[t + 1]); agree = set(selected_ids) - conf
            m = len(conf); n = len(agree)
            shape_c = np.zeros(10); shape_a = np.zeros(10)
            color_c = np.zeros(10); color_a = np.zeros(10)
            tex_c = np.zeros(10); tex_a = np.zeros(10)
            for bid in selected_ids:
                b = cur[bid]
                target_s = shape_c if bid in conf else shape_a
                target_c = color_c if bid in conf else color_a
                target_t = tex_c if bid in conf else tex_a
                target_s[b["shape"]] += 1; target_c[b["color1"]] += 1; target_c[b["color2"]] += 1
                target_t[b["texture1"]] += 1; target_t[b["texture2"]] += 1
            tot_s = shape_c + shape_a; tot_c = color_c + color_a; tot_t = tex_c + tex_a
            tv_s = 0.5 * np.abs(shape_c / m - shape_a / n).sum()
            tv_c = 0.5 * np.abs(color_c / (2 * m) - color_a / (2 * n)).sum()
            tv_t = 0.5 * np.abs(tex_c / (2 * m) - tex_a / (2 * n)).sum()
            st = a["balance_by_q"][str(q)]
            compare_num(f"balance_shape_{seed}_{q}", tv_s, st["shape_tv"], 1e-12, errs, cnt)
            compare_num(f"balance_color_{seed}_{q}", tv_c, st["color_tv"], 1e-12, errs, cnt)
            compare_num(f"balance_tex_{seed}_{q}", tv_t, st["texture_tv"], 1e-12, errs, cnt)
    if len(hashes_set) != 5:
        errs.append("assignment hashes not unique")
    # precompute image id map and K22 structural map once
    all_img_ids = sorted({str(r["slot1_image_id"]) for bid in selected_ids for r in cur[bid]["rows"]}
                         | {str(r["slot2_image_id"]) for bid in selected_ids for r in cur[bid]["rows"]})
    img_to_int = {h: i for i, h in enumerate(all_img_ids)}
    def k22_block_ok(rows, btype):
        rs = [r for r in rows if r["state"] in STATE_PAIR[btype]]
        edges = set(frozenset((str(r["slot1_image_id"]), str(r["slot2_image_id"]))) for r in rs)
        nodes = set(str(r["slot1_image_id"]) for r in rs) | set(str(r["slot2_image_id"]) for r in rs)
        if len(rs) != 16 or len(edges) != 8 or len(nodes) != 8:
            return False
        adj = collections.defaultdict(set)
        for e in edges:
            a, b = tuple(e); adj[a].add(b); adj[b].add(a)
        seen = set(); comps = []
        for node in nodes:
            if node in seen:
                continue
            stack = [node]; seen.add(node); comp = []
            while stack:
                u = stack.pop(); comp.append(u)
                for v in adj[u]:
                    if v not in seen:
                        seen.add(v); stack.append(v)
            comps.append(comp)
        if len(comps) != 2:
            return False
        for comp in comps:
            if len(comp) != 4:
                return False
            ce = [e for e in edges if tuple(e)[0] in comp]
            if len(ce) != 4:
                return False
            degs = [len(adj[n]) for n in comp]
            if any(x != 2 for x in degs):
                return False
        return True
    k22_map = {}
    for bid in selected_ids:
        for btype in ("A", "B"):
            k22_map[(bid, btype)] = k22_block_ok(cur[bid]["rows"], btype)
    def indep_wm(y, p, w):
        y = np.asarray(y, dtype=np.int64); p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
        w = np.asarray(w, dtype=np.float64); sw = float(w.sum())
        nll = float(np.sum(w * (-(y * np.log(p) + (1 - y) * np.log(1 - p)))) / sw)
        pred = (p >= 0.5).astype(np.int64)
        tp = float(np.sum(w * ((pred == 1) & (y == 1)))); fn = float(np.sum(w * ((pred == 0) & (y == 1))))
        tn = float(np.sum(w * ((pred == 0) & (y == 0)))); fp = float(np.sum(w * ((pred == 1) & (y == 0))))
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        return {"nll": nll, "balanced_accuracy": 0.5 * (tpr + tnr), "accuracy": float(np.sum(w * (pred == y)) / sw),
                "nll_gain_vs_ln2": LN2 - nll}
    def indep_lookup(y, weights, keys, block_idx, use_w):
        y = np.asarray(y, dtype=np.int64); keys = np.asarray(keys, dtype=np.int64)
        w = np.asarray(weights if use_w else np.ones_like(weights), dtype=np.float64)
        K = int(keys.max()) + 1; B = int(block_idx.max()) + 1
        c1 = np.bincount(keys, weights=w * y, minlength=K)
        c0 = np.bincount(keys, weights=w * (1 - y), minlength=K)
        p_sup = np.where(c1 + c0 > 0, c1 / (c1 + c0), 0.5)
        ms = indep_wm(y, p_sup[keys], w)
        bc1 = np.zeros((B, K)); bc0 = np.zeros((B, K))
        np.add.at(bc1, (block_idx, keys), w * y); np.add.at(bc0, (block_idx, keys), w * (1 - y))
        c1e = c1[keys] - bc1[block_idx, keys]; c0e = c0[keys] - bc0[block_idx, keys]
        p_l = np.where(c1e + c0e > 0, (c1e + 0.5) / (c1e + c0e + 1.0), 0.5)
        ml = indep_wm(y, p_l, w)
        flags = {"lobo_balanced_accuracy_deviation_ge_0.05": bool(abs(ml["balanced_accuracy"] - 0.5) >= 0.05),
                 "lobo_nll_improvement_ge_0.02": bool(ml["nll_gain_vs_ln2"] >= 0.02),
                 "material_chance_deviation": bool(abs(ml["balanced_accuracy"] - 0.5) >= 0.05 or ml["nll_gain_vs_ln2"] >= 0.02)}
        return ms, ml, flags
    # support files and certificates
    certs = json.load(open(os.path.join(PRIV, "comm_certificates_private_v1.json")))["supports"]
    qtable = {f"{r['seed']}_{r['q']}": r for r in comm_r["q_conflict_table"]}
    n_nuisance_flags = 0
    for seed in SEEDS:
        a = asg[str(seed)]
        for qi, q in enumerate(Q_GRID):
            conf = set(a["q_conflicts"][qi]["conflict_block_ids"])
            # reconstruct expected rows from original manifest
            exp_rows = []
            for bid in selected_ids:
                b = cur[bid]
                btype = "B" if bid in conf else "A"
                for r in b["rows"]:
                    if r["state"] in STATE_PAIR[btype]:
                        exp_rows.append((b, r))
            N = len(exp_rows)
            qtag = f"q{q:g}".replace(".", "p")
            sp = os.path.join(PRIV, "comm_supports_private", f"seed{seed}_{qtag}.npz")
            z = np.load(sp)
            cert_entry = certs[f"seed{seed}_q{q:g}"]
            if sha_file(sp) != cert_entry["support_file_sha256"]:
                errs.append(f"support file hash {seed} {q}")
            # compare keys/elements independently
            if len(z["block_id"]) != N:
                errs.append(f"support N {seed} {q}")
            if [str(x) for x in z["block_id"].tolist()] != [b["block_id"] for b, _ in exp_rows]:
                errs.append(f"support block order {seed} {q}")
            for field in ["state", "orientation", "slot1_image_id", "slot2_image_id", "slot1_feature_index",
                          "slot2_feature_index", "slot1_render_set", "slot2_render_set", "slot1_color", "slot2_color",
                          "slot1_texture", "slot2_texture", "y_color_diff", "y_texture_diff", "original_fit_row_index"]:
                exp_vals = []
                for b, r in exp_rows:
                    if field == "original_fit_row_index":
                        exp_vals.append(int(r["row_index"]))
                    elif field in r:
                        exp_vals.append(str(r[field]) if isinstance(r[field], str) else int(r[field]))
                    else:
                        exp_vals.append(None)
                got = [str(x) for x in z[field].tolist()] if z[field].dtype.kind in "US" else z[field].astype(np.int64).tolist()
                if got != exp_vals:
                    errs.append(f"support field {field} {seed} {q}")
            exp_w = np.asarray([1.0 / (10.0 * selected_shape_counts[int(r["shape"])] * 16.0) for _, r in exp_rows])
            if not np.allclose(z["weight_q"], exp_w, atol=1e-18, rtol=0):
                errs.append(f"support weights {seed} {q}")
            yC = z["y_color_diff"].astype(np.int64); yT = z["y_texture_diff"].astype(np.int64); w = z["weight_q"].astype(np.float64)
            q_unw = float(np.mean(yC != yT)); q_w = float(np.sum(w * (yC != yT)) / np.sum(w))
            row = qtable[f"{seed}_{q}"]
            compare_num(f"q_unw_{seed}_{q}", q_unw, row["unweighted_q"], 1e-12, errs, cnt)
            compare_num(f"q_w_{seed}_{q}", q_w, row["weighted_q"], 1e-12, errs, cnt)
            if abs(q_unw - q) > 1e-12 or row["weighted_conflict"] != (abs(q_w - q) > 1e-12):
                errs.append(f"q conflict flag {seed} {q}")
            b = cert_entry["basic"]
            compare_num(f"cert_N_{seed}_{q}", N, b["N"], 0, errs, cnt)
            compare_num(f"cert_nblocks_{seed}_{q}", 1700, b["n_blocks"], 0, errs, cnt)
            compare_num(f"cert_unwq_{seed}_{q}", q_unw, b["unweighted_q"], 1e-12, errs, cnt)
            compare_num(f"cert_wq_{seed}_{q}", q_w, b["weighted_q"], 1e-12, errs, cnt)
            compare_num(f"cert_wsum_{seed}_{q}", float(w.sum()), b["weights_sum"], 1e-12, errs, cnt)
            # state counts
            sc = collections.Counter(z["state"].tolist())
            if {s: int(sc.get(s, 0)) for s in STATE_ORDER} != b["state_counts"]:
                errs.append(f"state counts {seed} {q}")
            # vectorized block structure, unimodal balance, K22, multiplicity
            nb = 1700
            state_arr = z["state"].astype(str).reshape(nb, 16)
            scounts = np.stack([(state_arr == s).sum(1) for s in STATE_ORDER], axis=1)
            states_ok = bool(np.all(np.all((scounts == np.array([8, 0, 0, 8])) | (scounts == np.array([0, 8, 8, 0])), axis=1)))
            orient = z["orientation"].astype(np.int64).reshape(nb, 16)
            orient_ok = bool(np.all(((orient == 0).sum(1) == 8) & ((orient == 1).sum(1) == 8)))
            combo = np.stack([((state_arr == s) & (orient == o)).sum(1) for s in STATE_ORDER for o in (0, 1)], axis=1)
            combo_ok = bool(np.all(np.isin(combo, [0, 4])) and np.all(combo.sum(1) == 16))
            ids1 = np.asarray([img_to_int[str(x)] for x in z["slot1_image_id"].tolist()], dtype=np.int64).reshape(nb, 16)
            ids2 = np.asarray([img_to_int[str(x)] for x in z["slot2_image_id"].tolist()], dtype=np.int64).reshape(nb, 16)
            o1 = np.argsort(ids1, axis=1); o2 = np.argsort(ids2, axis=1)
            s1ids = np.take_along_axis(ids1, o1, axis=1); s2ids = np.take_along_axis(ids2, o2, axis=1)
            uniq1 = 1 + np.sum(np.diff(s1ids, axis=1) != 0, axis=1)
            uniq2 = 1 + np.sum(np.diff(s2ids, axis=1) != 0, axis=1)
            pair_ok_1 = np.all(s1ids[:, 0::2] == s1ids[:, 1::2], axis=1)
            pair_ok_2 = np.all(s2ids[:, 0::2] == s2ids[:, 1::2], axis=1)
            sets_ok = np.all(s1ids[:, 0::2] == s2ids[:, 0::2], axis=1)
            img_struct_ok = bool(np.all(uniq1 == 8) and np.all(uniq2 == 8) and np.all(pair_ok_1) and np.all(pair_ok_2) and np.all(sets_ok))
            yCb = yC.reshape(nb, 16); yTb = yT.reshape(nb, 16)
            unimo_parts = []
            for yb in (yCb, yTb):
                for order in (o1, o2):
                    lab = np.take_along_axis(yb, order, axis=1)
                    unimo_parts.append(np.all((lab[:, 0::2] + lab[:, 1::2]) == 1))
            unimo_ok = bool(all(unimo_parts))
            blocks_ok = bool(states_ok and orient_ok and combo_ok and img_struct_ok)
            k22_ok = bool(all(k22_map.values()))
            if not (blocks_ok == b["block_structure_ok"] and k22_ok == b["block_K22_two_components_ok"] and unimo_ok == b["unimodal_all_image_slot_balanced"]):
                errs.append(f"structural cert mismatch {seed} {q}")
            if not (blocks_ok and k22_ok and unimo_ok):
                errs.append(f"structural cert false {seed} {q}")
            allids_flat = np.concatenate([ids1.ravel(), ids2.ravel()])
            img_counts = np.bincount(allids_flat, minlength=len(img_to_int))
            hist = {str(int(k)): int(v) for k, v in zip(*np.unique(img_counts[img_counts > 0], return_counts=True))}
            if hist != b["image_multiplicity_histogram"]:
                errs.append(f"multiplicity hist mismatch {seed} {q}")
            # alt metrics unweighted and weighted vs cert formulas
            ones = np.ones(N); W = w / w.sum()
            for mode, ww in [("unweighted", ones), ("weighted", w)]:
                WW = ww / ww.sum()
                eq = (yC == yT)
                rule_acc = float(np.sum(WW * eq))
                joint = {}
                for aa in (0, 1):
                    for bb in (0, 1):
                        joint[f"{aa}{bb}"] = float(np.sum(WW * ((yC == aa) & (yT == bb))))
                cond_h = 0.0; opt_acc = 0.0
                for bb in (0, 1):
                    wb = joint[f"0{bb}"] + joint[f"1{bb}"]
                    if wb <= 0:
                        continue
                    p1 = joint[f"1{bb}"] / wb
                    cond_h += wb * entropy_binary(p1); opt_acc += max(joint[f"0{bb}"], joint[f"1{bb}"])
                hC = entropy_binary(joint["10"] + joint["11"]); hT = entropy_binary(joint["01"] + joint["11"])
                hjoint = -sum(v * math.log(v) for v in joint.values() if v > 0)
                I = hC + hT - hjoint
                got = {"rule_accuracy_other_to_target": rule_acc, "optimal_accuracy": float(opt_acc),
                       "optimal_nll": float(cond_h), "mutual_information": float(I)}
                want = b[f"alternative_rule_{mode}"]
                for k in got:
                    compare_num(f"alt_{mode}_{k}_{seed}_{q}", got[k], want[k], 1e-12, errs, cnt)
            # nuisance exact meta and lookup independently recomputed
            nu = cert_entry["nuisance"]
            sh_arr = z["shape"].astype(np.int64); or_arr = z["orientation"].astype(np.int64)
            for cue, cue_arr in [("shape", sh_arr), ("orientation", or_arr), ("shape_orientation", sh_arr * 2 + or_arr)]:
                dev_w = 0.0; dev_u = 0.0
                for cc in np.unique(cue_arr):
                    mm = cue_arr == cc
                    for yy in (yC, yT):
                        dev_w = max(dev_w, abs(float(np.sum(w[mm] * yy[mm]) / np.sum(w[mm])) - 0.5))
                        dev_u = max(dev_u, abs(float(np.mean(yy[mm])) - 0.5))
                v = nu["exact_balance_cues"][cue]
                compare_num(f"nuis_exact_w_{cue}_{seed}_{q}", dev_w, v["max_abs_label_fraction_deviation_weighted"], 1e-12, errs, cnt)
                compare_num(f"nuis_exact_u_{cue}_{seed}_{q}", dev_u, v["max_abs_label_fraction_deviation_unweighted"], 1e-12, errs, cnt)
            seed1 = np.asarray([int(source_seed[feature_index[str(x)]]) for x in z["slot1_image_id"].tolist()], dtype=np.int64)
            seed2 = np.asarray([int(source_seed[feature_index[str(x)]]) for x in z["slot2_image_id"].tolist()], dtype=np.int64)
            pkeys = [(int(min(a, b)), int(max(a, b))) for a, b in zip(seed1.tolist(), seed2.tolist())]
            upairs = sorted(set(pkeys)); pmap = {k: i for i, k in enumerate(upairs)}
            pair_code = np.asarray([pmap[k] for k in pkeys], dtype=np.int64)
            skeys = [(int(sh_arr[i]), a, b) for i, (a, b) in enumerate(pkeys)]
            uskeys = sorted(set(skeys)); smap = {k: i for i, k in enumerate(uskeys)}
            ss_code = np.asarray([smap[k] for k in skeys], dtype=np.int64)
            bid_order = selected_ids; bid_index = {bid: i for i, bid in enumerate(bid_order)}
            block_idx_v = np.asarray([bid_index[str(x)] for x in z["block_id"].tolist()], dtype=np.int64)
            for cue_name, codes in [("source_seed_pair", pair_code), ("shape_source_seed_pair", ss_code)]:
                for tname, yv in [("color_diff", yC), ("texture_diff", yT)]:
                    for mode, use_w in [("weighted", True), ("unweighted", False)]:
                        ms, ml, fl = indep_lookup(yv, w, codes, block_idx_v, use_w)
                        rec_nu = nu["lookup_cues"][cue_name][tname][mode]
                        for met in ("nll", "balanced_accuracy", "accuracy"):
                            compare_num(f"nuis_{cue_name}_{tname}_{mode}_{met}_sup_{seed}_{q}", ms[met], rec_nu["support_metrics"][met], 1e-12, errs, cnt)
                            compare_num(f"nuis_{cue_name}_{tname}_{mode}_{met}_lobo_{seed}_{q}", ml[met], rec_nu["lobo_metrics"][met], 1e-12, errs, cnt)
                        for fk in ("lobo_balanced_accuracy_deviation_ge_0.05", "lobo_nll_improvement_ge_0.02", "material_chance_deviation"):
                            compare_num(f"nuis_flag_{cue_name}_{tname}_{mode}_{fk}_{seed}_{q}", fl[fk], rec_nu["flags"][fk], 0, errs, cnt)
                        if fl["material_chance_deviation"]:
                            n_nuisance_flags += 1
    # fixed role rows/cert
    fixed_summary = json.load(open(os.path.join(PRIV, "comm_fixed_blocks_private_v1.json")))
    fixed_certs = json.load(open(os.path.join(PRIV, "comm_certificates_private_v1.json")))["fixed_roles"]
    for role in FIXED_ROLES:
        rows = role_rows[role]
        sp = os.path.join(PRIV, "comm_supports_private", f"fixed_{role}_rows.npz")
        z = np.load(sp)
        if len(z["y_color_diff"]) != len(rows) or len(fixed_summary["roles"][role]["blocks"]) != len(role_groups[role]):
            errs.append(f"fixed role shape {role}")
        if [str(x) for x in z["block_id"].tolist()] != [f"{int(r['block_index'])}:{int(r['block_instance'])}" for r in rows]:
            errs.append(f"fixed role block order {role}")
        if not np.array_equal(z["y_color_diff"].astype(np.int64), np.asarray([int(r["y_color_diff"]) for r in rows], dtype=np.int64)):
            errs.append(f"fixed labels {role}")
        if not np.allclose(z["weight"].astype(np.float64), np.asarray([float(r["weight_shape_equal"]) for r in rows]), atol=1e-18, rtol=0):
            errs.append(f"fixed weights {role}")
        cert = fixed_certs[role]
        if cert["private_rows_file_sha256"] != sha_file(sp) or cert["N"] != len(rows) or cert["n_blocks"] != len(role_groups[role]):
            errs.append(f"fixed cert shape/hash {role}")
        compare_num(f"fixed_weights_sum_{role}", float(np.sum([float(r["weight_shape_equal"]) for r in rows])), cert["weights_sum"], 1e-12, errs, cnt)
        if not (cert["block_structure_all_ok"] and cert["unimodal_slot_balance_ok"] and abs(cert["nuisance_exact_max_label_fraction_deviation"]) < 1e-12):
            errs.append(f"fixed cert false {role}")
    if comm_r["nuisance_summary"]["material_flag_counts_by_cue_target_mode"] != {} or n_nuisance_flags != 0:
        errs.append("nuisance flags mismatch")
    # private manifest hashes
    for key, rec in comm_r["private_manifest_hashes"].items():
        if key == "support_files_count":
            continue
        p = resolve_label(rec["label"])
        if sha_file(p) != rec["sha256"] or os.path.getsize(p) != rec["bytes"]:
            errs.append(f"private manifest hash {key}")
    return errs, cnt[0]


def main():
    t0 = time.time(); c0 = time.process_time()
    proto = json.load(open(PROTO)); fr = json.load(open(FREEZE_R)); post_r = json.load(open(POST_R))
    comm_r = json.load(open(COMM_R)); er_r = json.load(open(ERR_R))
    checks = {}
    errs_all = []
    checks["protocol_pin"] = sha_file(PROTO) == fr["protocol_sha256"] and fr["status"] == "A3_9D_PROTOCOL_FROZEN_VERIFIED"
    # preserved artifact hashes
    preserved_errs = []
    for rec in fr["preserved_artifacts"]["public"] + fr["preserved_artifacts"]["private"]:
        p = resolve_label(rec["label"])
        if not os.path.exists(p) or sha_file(p) != rec["sha256"] or os.path.getsize(p) != rec["bytes"]:
            preserved_errs.append(rec["label"])
    checks["preserved_historical_artifacts_unchanged"] = len(preserved_errs) == 0
    if preserved_errs:
        errs_all.append(f"preserved changed: {preserved_errs[:5]}")
    checks["posterior_receipt_status"] = post_r["status"] == "A3_9D_CREMA_POSTERIOR_VERIFIED" and all(post_r["checks"].values())
    e_post, n_post = verify_posterior(post_r)
    checks["posterior_metrics_recomputed"] = len(e_post) == 0
    if e_post:
        errs_all.extend(e_post[:10])
    e_err = verify_erratum(er_r)
    checks["erratum_counts_and_file"] = len(e_err) == 0
    if e_err:
        errs_all.extend(e_err)
    checks["comm_receipt_status"] = comm_r["status"] == "A3_9D_COMM_CONSTRUCTION_VERIFIED" and all(comm_r["checks"].values())
    e_comm, n_comm = verify_comm(comm_r)
    checks["comm_manifests_certificates_recomputed"] = len(e_comm) == 0
    if e_comm:
        errs_all.extend(e_comm[:20])
    # public sanitization (docs/receipts only, scripts excluded)
    pub_files = sorted(set(glob.glob(os.path.join(P, "A3_9D_*.md")) + glob.glob(os.path.join(P, "A3_9D_*.json"))
                           + glob.glob(os.path.join(P, "A3_9D_*.csv")) + glob.glob(os.path.join(R, "A3_9D_*.json"))))
    pub_files = [fp for fp in pub_files if os.path.abspath(fp) != os.path.abspath(OUT_R)]
    bad = [os.path.basename(fp) for fp in pub_files if any(tok in open(fp, errors="ignore").read() for tok in ["/panfs", "/home/", "acmmm-data"])]
    checks["public_reports_receipts_sanitized"] = len(bad) == 0
    if bad:
        errs_all.append(f"public leak files {bad}")
    checks["all_verification_checks_passed"] = all(v for k, v in checks.items() if k != "all_verification_checks_passed")
    status = "A3_9D_VERIFY_VERIFIED" if checks["all_verification_checks_passed"] else "A3_9D_VERIFY_FAILED"
    receipt = {"schema_version": "paper_a_a3_9d_verify_receipt_v1", "status": status, "date": "2026-12-28",
               "starting_head": "6f6f129eb81627dc86513cf97e649ba3a3bdd1f8",
               "protocol_sha256": sha_file(PROTO), "freeze_receipt_sha256": sha_file(FREEZE_R),
               "posterior_receipt_sha256": sha_file(POST_R), "comm_construction_receipt_sha256": sha_file(COMM_R),
               "erratum_receipt_sha256": sha_file(ERR_R), "checks": checks,
               "counts": {"posterior_comparisons": n_post, "comm_recomputed_checks": n_comm},
               "errors": errs_all[:50], "n_errors": len(errs_all),
               "elapsed_s": time.time() - t0, "cpu_s": time.process_time() - c0}
    json.dump(receipt, open(OUT_R, "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": status, "checks": checks, "counts": receipt["counts"],
                      "errors": errs_all[:20], "elapsed_s": receipt["elapsed_s"], "cpu_s": receipt["cpu_s"]}, indent=1))
    if status != "A3_9D_VERIFY_VERIFIED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
