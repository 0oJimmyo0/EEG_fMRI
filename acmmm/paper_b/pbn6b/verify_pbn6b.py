#!/usr/bin/env python3
"""PB-N6B independent checker: no production policy/target/metric imports.

Independently rebuilds model forward, reference-history incoming states, candidate
losses/targets, feature support identities/invariances, shuffled supervision keys,
fold isolation and all metrics from private receipts/prediction npz.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn6"
PBN3C = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn3c"
ANNOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn3a/annotations/60fps/wear_split_1.json"
REF = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn3d/reference_policy_params.json"
EXPECTED_T = {1: 5554, 2: 7126, 3: 8340, 4: 6381, 5: 4299, 6: 5005, 7: 5704, 8: 4988, 9: 4330,
              10: 7968, 11: 4442, 12: 6538, 13: 7954, 14: 6400, 15: 5204, 16: 7018, 17: 6180}
GROUPS = {0: ["sbj_1", "sbj_5", "sbj_9", "sbj_13", "sbj_17"], 1: ["sbj_2", "sbj_6", "sbj_10", "sbj_14"],
          2: ["sbj_3", "sbj_7", "sbj_11", "sbj_15"], 3: ["sbj_4", "sbj_8", "sbj_12", "sbj_16"]}
ROTS = [0, 1, 2, 3]; SEEDS = [2027, 2028, 2029]; KS = [5, 10]
EVIDENCE = ["E0", "E1", "E2", "E2_delay", "E3", "E4", "E5"]
SHUF = ["E0", "E1", "E2", "E2_delay", "E3", "E4"]
TOL_F32 = 1e-6; RTOL_F32 = 1e-5; TOL_F64 = 1e-10


class IndepBackbone(nn.Module):
    def __init__(self, inertial_dim=600, visual_dim=2048, proj_dim=128, hidden_dim=128, num_classes=19):
        super().__init__()
        self.inertial_dim = inertial_dim; self.visual_dim = visual_dim
        self.proj_dim = proj_dim; self.hidden_dim = hidden_dim; self.num_classes = num_classes
        self.inertial_proj = nn.Sequential(nn.Linear(inertial_dim, proj_dim, bias=True), nn.ReLU(),
                                           nn.LayerNorm(proj_dim, eps=1e-5, elementwise_affine=True))
        self.visual_proj = nn.Sequential(nn.Linear(visual_dim, proj_dim, bias=True), nn.ReLU(),
                                         nn.LayerNorm(proj_dim, eps=1e-5, elementwise_affine=True))
        self.gru = nn.GRU(input_size=2 * proj_dim + 2, hidden_size=hidden_dim, num_layers=1, bias=True, batch_first=False)
        self.classifier = nn.Linear(hidden_dim, num_classes, bias=True)

    def forward(self, inertial, visual, mask, age, hidden=None):
        mask_bool = mask.to(torch.bool)
        emb_i = self.inertial_proj(inertial)
        emb_v = torch.zeros(mask_bool.shape + (self.proj_dim,), dtype=torch.float32, device=inertial.device)
        if bool(mask_bool.any()):
            emb_v[mask_bool] = self.visual_proj(visual[mask_bool])
        mask_f = mask_bool.to(inertial.dtype).unsqueeze(-1)
        age_f = (age.to(inertial.dtype) / 10.0).unsqueeze(-1)
        out, h_n = self.gru(torch.cat([emb_i, emb_v, mask_f, age_f], dim=-1), hidden)
        return self.classifier(out), h_n, out


def load_model(rotation, seed, device):
    ck = torch.load(os.path.join(PBN3C, "models", f"rotation{rotation}_seed{seed}.pt"),
                    map_location="cpu", weights_only=False)
    m = IndepBackbone(**ck["model_config"]).to(device)
    m.load_state_dict(ck["state_dict"]); m.eval(); return m


def labels_for(participant, T):
    raw = json.load(open(ANNOT))
    label_dict = {str(k): int(v) for k, v in raw["label_dict"].items()}
    entry = raw["database"][participant]
    intervals = []
    for ann in entry["annotations"]:
        s, e = float(ann["segment"][0]), float(ann["segment"][1])
        intervals.append((s, e, int(ann["label_id"]) + 1))
    lab = np.zeros(T, dtype=np.int64)
    for idx in range(T):
        mid = 0.5 * idx + 0.5
        for s, e, c in intervals:
            if s <= mid < e:
                lab[idx] = c; break
    return lab


def load_std(rotation, participant, modality, T_keep, n):
    path = os.path.join(PBN3C, "standardized", f"rotation{rotation}", f"{participant}_{modality}.npy")
    arr = np.load(path, allow_pickle=False, mmap_mode="r")
    if arr.shape != (EXPECTED_T[int(participant.split("_")[1])], 600 if modality == "inertial" else 2048):
        raise ValueError("standardized shape mismatch")
    return np.asarray(arr[:T_keep], dtype=np.float32)


def age_from_mask(mask):
    T = len(mask); t = np.arange(T, dtype=np.int64)
    last = np.maximum.accumulate(np.where(mask == 1, t, -10**9))
    age = np.where(last >= 0, np.minimum(10, t - last), 10).astype(np.int64)
    return np.where(mask == 1, 0, age)


def reference_states(m, inertial, visual, K, r, device, chunk=128):
    T = inertial.shape[0]
    mask = np.zeros(T, dtype=np.int8)
    for b in range(0, T - K + 1, K):
        mask[b + r] = 1
    age = age_from_mask(mask).astype(np.float32)
    out_rows = []
    hidden = None
    with torch.no_grad():
        for s in range(0, T, chunk):
            e = min(T, s + chunk); L = e - s
            ii = mask[s:e]
            mb = torch.as_tensor(ii[:, None] > 0, dtype=torch.bool, device=device)
            x = torch.as_tensor(inertial[s:e], dtype=torch.float32, device=device).view(L, 1, 600)
            v = torch.zeros((L, 1, 2048), dtype=torch.float32, device=device)
            valid = np.where(ii == 1)[0]
            if valid.size:
                vr = torch.as_tensor(visual[s:e][valid], dtype=torch.float32, device=device)
                emb = m.visual_proj(vr)
                # reconstruct path via direct GRU is easier: call forward with full v local
                v[torch.as_tensor(valid, device=device), 0, :] = vr
            logits, hidden, out = m(x, v, mb, torch.as_tensor(age[s:e], dtype=torch.float32, device=device).view(L, 1), hidden)
            out_rows.append(out[:, 0, :].detach().cpu().numpy().astype(np.float32))
    hseq = np.concatenate(out_rows, axis=0)  # hidden after each row
    B = T // K; bs = np.arange(B, dtype=np.int64) * K
    h_before = np.zeros((B, 128), dtype=np.float32)
    if B > 1:
        h_before[1:] = hseq[bs[1:] - 1]
    prev_age = np.zeros(B, dtype=np.int64); prev_age[0] = 10
    if B > 1:
        prev_age[1:] = age[bs[1:] - 1].astype(np.int64)
    return mask, h_before, prev_age


def block_ce(logits, labels):
    x = np.asarray(logits, dtype=np.float64); y = np.asarray(labels, dtype=np.int64)
    mx = x.max(axis=1, keepdims=True); sh = x - mx
    lse = np.log(np.sum(np.exp(sh), axis=1, keepdims=True)); logp = sh - lse
    return float(-np.mean(logp[np.arange(y.shape[0]), y]))

# ---- independent metrics ----

def indep_pair_metrics(pred, D):
    pred = np.asarray(pred, dtype=np.float64); D = np.asarray(D, dtype=np.float64)
    a = pred > 0.0
    gain = np.where(a, D, 0.0); og = np.maximum(D, 0.0)
    err = pred - D; sse = float(np.sum(err * err)); md = float(np.mean(D)); sst = float(np.sum((D - md) ** 2))
    correct = (a == (D > 0)); absD = np.abs(D); sa = float(np.sum(absD))
    return {
        "n_blocks": int(D.size), "realized_gain": float(np.mean(gain)), "oracle_gain": float(np.mean(og)),
        "regret": float(np.mean(og - gain)), "mse": float(np.mean(err * err)), "sse": sse,
        "sst_within_pair": sst, "r2_within_pair": (1.0 - sse / sst) if sst > 0 else None,
        "sign_accuracy": float(np.mean(correct)),
        "utility_weighted_sign_accuracy": (float(np.sum(absD * correct) / sa) if sa > 0 else None),
        "sum_abs_D": sa, "tie_D_count": int(np.sum(D == 0)), "tie_pred_count": int(np.sum(pred == 0)),
        "tie_D_fraction": float(np.mean(D == 0)), "tie_pred_fraction": float(np.mean(pred == 0)),
    }


def indep_agg(pm, pairs, a_positive):
    sel = [f"{a}_{b}" for a, b in pairs if (a > 0) == a_positive]
    if not sel:
        return {"n_pairs": 0, "defined": False}
    ms = [pm[k] for k in sel]
    out = {"n_pairs": len(ms), "defined": True}
    for key in ("realized_gain", "oracle_gain", "regret", "mse", "sign_accuracy", "tie_D_fraction", "tie_pred_fraction"):
        out[key] = float(np.mean([m[key] for m in ms]))
    u = [m["utility_weighted_sign_accuracy"] for m in ms if m["utility_weighted_sign_accuracy"] is not None]
    out["utility_weighted_sign_accuracy"] = float(np.mean(u)) if u else None
    out["utility_weighted_defined_pairs"] = len(u)
    sse = float(sum(m["sse"] for m in ms)); sst = float(sum(m["sst_within_pair"] for m in ms))
    out["pooled_within_pair_r2"] = (1.0 - sse / sst) if sst > 0 else None
    out["pooled_within_pair_sse"] = sse; out["pooled_within_pair_sst"] = sst
    r2 = [m["r2_within_pair"] for m in ms if m["r2_within_pair"] is not None]
    out["mean_pair_within_r2"] = float(np.mean(r2)) if r2 else None
    out["r2_defined_pairs"] = len(r2)
    out["tie_D_count"] = int(sum(m["tie_D_count"] for m in ms)); out["tie_pred_count"] = int(sum(m["tie_pred_count"] for m in ms))
    out["n_blocks_total"] = int(sum(m["n_blocks"] for m in ms))
    return out


def compare_nested(a, b, path="", tol=1e-10, max_err=[0.0]):
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return [f"key mismatch at {path}"]
        errs = []
        for k in a:
            errs += compare_nested(a[k], b[k], path + "/" + str(k), tol, max_err)
        return errs
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [f"len mismatch at {path}"]
        errs = []
        for i, (x, y) in enumerate(zip(a, b)): errs += compare_nested(x, y, path + f"/{i}", tol, max_err)
        return errs
    if a is None or b is None:
        return [] if a is None and b is None else [f"null mismatch at {path}: {a} vs {b}"]
    if isinstance(a, bool) or isinstance(b, bool):
        return [] if bool(a) == bool(b) else [f"bool mismatch at {path}"]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        d = abs(float(a) - float(b)); max_err[0] = max(max_err[0], d)
        if d > tol + 1e-12 * abs(float(b)):
            return [f"num mismatch at {path}: {a} vs {b} diff {d}"]
        return []
    return [] if a == b else [f"value mismatch at {path}: {a} vs {b}"]


def candidate_losses_batched_indep(model, h_before, prev_age_cur, inertial, visual, labels, K, device, chunk_blocks=2048):
    """Independent batched candidate-loss implementation with production-compatible batch chunks."""
    B = h_before.shape[0]
    ib_blocks = np.asarray(inertial[:B * K], dtype=np.float32).reshape(B, K, 600)
    vb_blocks = np.asarray(visual[:B * K], dtype=np.float32).reshape(B, K, 2048)
    lb_blocks = np.asarray(labels[:B * K], dtype=np.int64).reshape(B, K)
    L = np.zeros((B, K), dtype=np.float64)
    with torch.no_grad():
        for j in range(int(K)):
            for s in range(0, B, int(chunk_blocks)):
                e = min(B, s + int(chunk_blocks)); b = e - s
                x = torch.as_tensor(ib_blocks[s:e], dtype=torch.float32, device=device).permute(1, 0, 2).contiguous()
                v = torch.as_tensor(vb_blocks[s:e], dtype=torch.float32, device=device).permute(1, 0, 2).contiguous()
                mask_bk = np.zeros((b, int(K)), dtype=np.float32); mask_bk[:, j] = 1.0
                age = np.zeros((int(K), b), dtype=np.float32)
                prev = np.asarray(prev_age_cur[s:e], dtype=np.int64)
                for rr in range(int(K)):
                    if rr < j:
                        age[rr] = np.minimum(prev + 1 + rr, 10).astype(np.float32)
                    elif rr == j:
                        age[rr] = 0.0
                    else:
                        age[rr] = np.minimum(rr - j, 10).astype(np.float32)
                h0 = torch.as_tensor(np.asarray(h_before[s:e], dtype=np.float32), dtype=torch.float32, device=device).view(1, b, 128).contiguous()
                logits, _, _ = model(
                    x, v,
                    torch.as_tensor(mask_bk.T, dtype=torch.float32, device=device),
                    torch.as_tensor(age, dtype=torch.float32, device=device),
                    h0,
                )
                lg = logits.permute(1, 0, 2).detach().cpu().numpy().astype(np.float64, copy=False)  # b,K,19
                y = lb_blocks[s:e]
                mx = lg.max(axis=2, keepdims=True); sh = lg - mx
                logp = sh - np.log(np.exp(sh).sum(axis=2, keepdims=True))
                vals = -np.take_along_axis(logp, y[:, :, None], axis=2)[:, :, 0]
                L[s:e, j] = vals.mean(axis=1)
    return L


def build_feature_indep(evname, pre_h, ib, vb, pre_age_start, prev_age_block, h_before, diff_b, diff_bk, a, b, K, D_exact=None):
    """Independent protocol feature construction for a single sampled block (dim,)."""
    age_start = float(min(int(prev_age_block) + 1, 10))
    pair = np.array([a / (K - 1), b / (K - 1), (b - a) / (K - 1)], dtype=np.float64)
    hb = np.asarray(h_before, dtype=np.float64)
    istart = np.asarray(ib[0], dtype=np.float64)
    dstart = np.array([float(diff_b)], dtype=np.float64)
    def cur(t):
        return np.concatenate([np.asarray(pre_h[t], dtype=np.float64), np.asarray(ib[t], dtype=np.float64),
                               np.array([float(diff_bk[t]), float(min(int(prev_age_block) + 1 + t, 10))])])
    e0 = np.concatenate([np.array([age_start]), pair])
    e1 = np.concatenate([np.array([age_start]), pair, hb, istart, dstart])
    if evname == "E0":
        return e0
    if evname == "E1":
        return e1
    if evname == "E2":
        return np.concatenate([e1, cur(a)])
    if evname == "E2_delay":
        return np.concatenate([e1, cur(max(0, a - 1))])
    if evname == "E3":
        return np.concatenate([e1, cur(a), np.asarray(ib, dtype=np.float64).reshape(-1)])
    if evname == "E4":
        return np.concatenate([e1, cur(a), np.asarray(ib, dtype=np.float64).reshape(-1),
                               np.asarray(vb, dtype=np.float64).reshape(-1)])
    if evname == "E5":
        return np.array([float(D_exact)], dtype=np.float64)
    raise ValueError(evname)


def main():
    t_start = time.time()
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda"); args = ap.parse_args()
    torch.use_deterministic_algorithms(True)
    dev = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    torch.set_num_threads(4)
    details = {"schema": "cmj-pbn6b-checker-private-details-v1", "checks": {}}
    max_loss_err = 0.0; max_metric_err = 0.0; max_feature_err = 0.0
    failures = []
    sampled_records = []
    # verify shuffle keys, metrics, targets/features support on deterministic sampled blocks
    for rotation in ROTS:
        for seed in SEEDS:
            model = load_model(rotation, seed, dev)
            receipt = json.load(open(os.path.join(PRIV, "receipts", f"B_rotation{rotation}_seed{seed}.json")))
            refs = json.load(open(REF))["entries"]
            for K in KS:
                d = receipt["budgets"][str(K)]
                pairs = [tuple(x) for x in d["pairs"]]
                # fold isolation / participant lists
                if sorted(d["policy_fit_participants"]) != sorted(GROUPS[(rotation + 1) % 4]):
                    failures.append(f"fit participant set mismatch {rotation}/{seed}/{K}")
                if sorted(d["evaluation_participants"]) != sorted(GROUPS[rotation]):
                    failures.append(f"eval participant set mismatch {rotation}/{seed}/{K}")
                if set(d["policy_fit_participants"]) & set(d["evaluation_participants"]):
                    failures.append(f"fold overlap {rotation}/{seed}/{K}")
                # block count expectations
                nfit_exp = sum((EXPECTED_T[int(p.split("_")[1])] // K) * K // K for p in sorted(d["policy_fit_participants"], key=lambda x: int(x.split("_")[1])))
                neval_exp = sum((EXPECTED_T[int(p.split("_")[1])] // K) * K // K for p in sorted(d["evaluation_participants"], key=lambda x: int(x.split("_")[1])))
                if nfit_exp != d["n_fit_blocks"] or neval_exp != d["n_eval_blocks"]:
                    failures.append(f"block count mismatch {rotation}/{seed}/{K}")
                # shuffle keys
                for entry in d["shuffle_keys"]:
                    p = entry["participant"]; n = int(entry["n_blocks"]); pn = int(entry["participant_num"])
                    key = [6201, int(seed), int(rotation), int(K), pn]
                    if entry["seed_sequence"] != key:
                        failures.append(f"shuffle key mismatch {rotation}/{seed}/{K}/{pn}")
                    perm = np.random.default_rng(np.random.SeedSequence(key)).permutation(n)
                    h = hashlib.sha256(perm.astype(np.int64).tobytes()).hexdigest()
                    if h != entry["permutation_sha256"]:
                        failures.append(f"shuffle hash mismatch {rotation}/{seed}/{K}/{pn}")
                # load prediction npz and recompute all metrics
                npz = np.load(d["prediction_npz"], allow_pickle=False)
                L_eval = npz["eval_losses"]; L_train = npz["train_losses"]
                if L_eval.shape != (d["n_eval_blocks"], K) or L_train.shape != (d["n_fit_blocks"], K):
                    failures.append(f"npz loss shape mismatch {rotation}/{seed}/{K}")
                # eval slices by participant
                off = 0; slices = {}
                for p in sorted(d["evaluation_participants"], key=lambda x: int(x.split("_")[1])):
                    Bp = (EXPECTED_T[int(p.split("_")[1])] // K)
                    slices[p] = (off, off + Bp); off += Bp
                if off != L_eval.shape[0]:
                    failures.append(f"eval slice sum mismatch {rotation}/{seed}/{K}")
                max_err_metric = [0.0]
                for ev in EVIDENCE:
                    modes = ["true"] + (["shuffled"] if ev in SHUF else [])
                    for mode in modes:
                        if f"pred__{ev}__{mode}" not in npz.files:
                            failures.append(f"missing pred {ev}/{mode}"); continue
                        pred_arr = npz[f"pred__{ev}__{mode}"]
                        if pred_arr.shape != (len(pairs), L_eval.shape[0]):
                            failures.append(f"pred shape mismatch {ev}/{mode} {pred_arr.shape}")
                        if not np.isfinite(pred_arr).all():
                            failures.append(f"nonfinite pred {ev}/{mode}")
                        # recompute metrics for every participant/pair and compare stored
                        for p, (s, e) in slices.items():
                            Lp = L_eval[s:e]
                            pm = {}
                            for pi, (a, b) in enumerate(pairs):
                                D = Lp[:, b] - Lp[:, a]
                                pm[f"{a}_{b}"] = indep_pair_metrics(pred_arr[pi, s:e], D)
                            errs = compare_nested(pm, d["metrics_per_pair_private"][ev][mode][p], f"metrics/{ev}/{mode}/{p}", 1e-10, max_err_metric)
                            if errs: failures.extend(errs[:5])
                            for scope, flag in (("a_positive_primary", True), ("a_zero_control", False)):
                                agg = indep_agg(pm, pairs, flag)
                                errs = compare_nested(agg, d["participant_aggregates"][ev][mode][p][scope], f"agg/{ev}/{mode}/{p}/{scope}", 1e-10, max_err_metric)
                                if errs: failures.extend(errs[:5])
                        # a=0 E2 vs E2_delay identical designs/pairs => identical predictions
                        if ev == "E2" and mode in ("true", "shuffled") and "pred__E2_delay__" + mode in npz.files:
                            other = npz[f"pred__E2_delay__{mode}"]
                            for pi, (a, b) in enumerate(pairs):
                                if a == 0:
                                    diff = float(np.max(np.abs(pred_arr[pi] - other[pi])))
                                    max_metric_err = max(max_metric_err, diff)
                                    if diff > 1e-10:
                                        failures.append(f"E2 vs E2_delay a0 mismatch {rotation}/{seed}/{K}/{mode}/{a}_{b}: {diff}")
                max_metric_err = max(max_metric_err, max_err_metric[0])
                # Full E5 closed-form ridge prediction regeneration from stored verified losses
                e5_pred = npz["pred__E5__true"]
                Ltr = np.asarray(L_train, dtype=np.float64); Lev = np.asarray(L_eval, dtype=np.float64)
                for pi, (a, b) in enumerate(pairs):
                    Dtr = Ltr[:, b] - Ltr[:, a]; Dev = Lev[:, b] - Lev[:, a]
                    mean = float(Dtr.mean()); var = max(float(np.mean(Dtr * Dtr) - mean * mean), 0.0)
                    std = np.sqrt(var) if var > 0 else 1.0
                    xs = (Dtr - mean) / std; m = float(xs.mean()); xc = xs - m
                    ybar = float(Dtr.mean())
                    coef = float(np.sum(xc * (Dtr - ybar)) / (np.sum(xc * xc) + 1.0))
                    pred5 = ybar + ((Dev - mean) / std - m) * coef
                    dd = float(np.max(np.abs(pred5 - e5_pred[pi])))
                    max_metric_err = max(max_metric_err, dd)
                    if dd > 1e-10:
                        failures.append(f"E5 prediction mismatch {rotation}/{seed}/{K}/{a}_{b}: {dd}")
                # Python metrics on stored predictions vs receipt: also verify total max
                # sampled blocks: independently regenerate reference history, candidate losses, feature/availability support
                nfit = d["n_fit_blocks"]; neval = d["n_eval_blocks"]
                rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([62027, 6200, rotation, seed, K])))
                fit_idx = sorted(rng.choice(nfit, size=min(2, nfit), replace=False).tolist())
                eval_idx = sorted(rng.choice(neval, size=min(2, neval), replace=False).tolist())
                # map split-local index to participant+local block
                fit_starts = {}; off = 0
                for p in sorted(d["policy_fit_participants"], key=lambda x: int(x.split("_")[1])):
                    Bp = EXPECTED_T[int(p.split("_")[1])] // K; fit_starts[p] = (off, off + Bp); off += Bp
                eval_starts = {}; off = 0
                for p in sorted(d["evaluation_participants"], key=lambda x: int(x.split("_")[1])):
                    Bp = EXPECTED_T[int(p.split("_")[1])] // K; eval_starts[p] = (off, off + Bp); off += Bp
                hist_cache = {}
                ref_offset = int(refs[f"rotation{rotation}_seed{seed}_K{K}"]["reference_offset"])
                for split_name, split_idx in [("fit", i) for i in fit_idx] + [("eval", i) for i in eval_idx]:
                    found = None
                    starts = fit_starts if split_name == "fit" else eval_starts
                    for p, (s, e) in starts.items():
                        if s <= split_idx < e:
                            found = (p, int(split_idx) - s, s, e); break
                    if found is None: failures.append("sampled index mapping failed"); continue
                    p, local_b, s, e = found
                    global_idx = (int(split_idx) if split_name == "fit" else int(split_idx))
                    key = (p, split_name)
                    if key not in hist_cache:
                        T = EXPECTED_T[int(p.split("_")[1])]; T_keep = (T // K) * K
                        inertial = load_std(rotation, p, "inertial", T_keep, T)
                        visual = load_std(rotation, p, "visual", T_keep, T)
                        labels = labels_for(p, EXPECTED_T[int(p.split("_")[1])])[:T_keep]
                        mask, h_before, prev_age = reference_states(model, inertial, visual, K, ref_offset, dev)
                        diff = np.concatenate([[0.0], np.linalg.norm(inertial[1:].astype(np.float64) - inertial[:-1].astype(np.float64), axis=1)])
                        L_full = candidate_losses_batched_indep(model, h_before, prev_age, inertial, visual, labels, K, dev, chunk_blocks=2048)
                        hist_cache[key] = (inertial, visual, labels, h_before, prev_age, diff, L_full)
                    inertial, visual, labels, h_before, prev_age, diff, L_full = hist_cache[key]
                    b = local_b * K
                    ib = inertial[b:b + K]; vb = visual[b:b + K]; lb = labels[b:b + K]
                    # independently compute candidate losses for this block (compatible batched target path)
                    Ls = L_full[local_b].astype(np.float64)
                    stored_L = (L_train if split_name == "fit" else L_eval)[global_idx]
                    err = float(np.max(np.abs(Ls - stored_L)))
                    max_loss_err = max(max_loss_err, err)
                    tol = TOL_F32 + RTOL_F32 * np.abs(stored_L)
                    if np.any(np.abs(Ls - stored_L) > tol):
                        failures.append(f"candidate loss mismatch {rotation}/{seed}/{K}/{split_name}/{local_b} max {err}")
                    # independently compute prefix hidden states no-read and features structural checks
                    hh = torch.as_tensor(h_before[local_b], dtype=torch.float32, device=dev).view(1, 1, 128)
                    pre_h = np.zeros((K, 128), dtype=np.float32); pre_h[0] = h_before[local_b]
                    with torch.no_grad():
                        for t in range(K - 1):
                            age_t = float(min(int(prev_age[local_b]) + 1 + t, 10))
                            _, hh, _ = model(torch.as_tensor(ib[t], dtype=torch.float32, device=dev).view(1, 1, 600),
                                             torch.zeros((1, 1, 2048), dtype=torch.float32, device=dev),
                                             torch.zeros((1, 1), dtype=torch.bool, device=dev),
                                             torch.tensor([[age_t]], dtype=torch.float32, device=dev), hh)
                            pre_h[t + 1] = hh[0, 0, :].detach().cpu().numpy()
                    # feature dimensions, support and corruption invariance against protocol formulas
                    dims_exp = {"E0": 4, "E1": 733, "E2": 1463, "E2_delay": 1463,
                                "E3": 1463 + K * 600, "E4": 1463 + K * 600 + K * 2048, "E5": 1}
                    if d["feature_dims_with_pair_cols"] != dims_exp:
                        failures.append(f"feature dim metadata mismatch {rotation}/{seed}/{K}")
                    diff_bk = diff[b:b + K]
                    a_chk = 1 if K > 1 else 0; b_chk = K - 1
                    pre_age0 = float(min(int(prev_age[local_b]) + 1, 10))
                    for evn in EVIDENCE:
                        fv = build_feature_indep(evn, pre_h, ib, vb, pre_age0, int(prev_age[local_b]),
                                                 h_before[local_b], diff[b], diff_bk, a_chk, b_chk, K,
                                                 D_exact=float(Ls[b_chk] - Ls[a_chk]))
                        if fv.shape != (dims_exp[evn],) or not np.isfinite(fv).all():
                            failures.append(f"feature shape/finite mismatch {evn}")
                        if evn == "E5":
                            if abs(float(fv[0]) - float(Ls[b_chk] - Ls[a_chk])) > 1e-10:
                                failures.append("E5 exact D mismatch")
                    # E2 a=0 continuous appended evidence duplicates E1 variable values (information-null control)
                    e1_0 = build_feature_indep("E1", pre_h, ib, vb, pre_age0, int(prev_age[local_b]),
                                               h_before[local_b], diff[b], diff_bk, 0, b_chk, K)
                    e2_0 = build_feature_indep("E2", pre_h, ib, vb, pre_age0, int(prev_age[local_b]),
                                               h_before[local_b], diff[b], diff_bk, 0, b_chk, K)
                    cont_e1 = np.concatenate([e1_0[:1], e1_0[4:]])  # [age,hb,ib0,diff]
                    cont_cur0 = e2_0[733:]  # [pre_h0,ib0,diff0,age0] = permutation of cont_e1
                    expected_cur0 = np.concatenate([cont_e1[1:], cont_e1[:1]])
                    if not np.allclose(cont_cur0, expected_cur0, atol=1e-7, rtol=1e-5):
                        failures.append(f"a0 information-null feature mismatch {rotation}/{seed}/{K}/{split_name}/{local_b}")
                    # E2 delay at a=1 equals E2 current evidence index 0
                    ed1 = build_feature_indep("E2_delay", pre_h, ib, vb, pre_age0, int(prev_age[local_b]),
                                              h_before[local_b], diff[b], diff_bk, 1, b_chk, K)
                    if not np.allclose(ed1[4:733], e2_0[4:733], atol=1e-7) or not np.allclose(ed1[733:], e2_0[733:], atol=1e-7):
                        failures.append(f"E2_delay identity mismatch {rotation}/{seed}/{K}/{split_name}/{local_b}")
                    # E3/E4 flat trailing support checks
                    e3 = build_feature_indep("E3", pre_h, ib, vb, pre_age0, int(prev_age[local_b]),
                                             h_before[local_b], diff[b], diff_bk, a_chk, b_chk, K)
                    e4 = build_feature_indep("E4", pre_h, ib, vb, pre_age0, int(prev_age[local_b]),
                                             h_before[local_b], diff[b], diff_bk, a_chk, b_chk, K)
                    if not np.allclose(e3[1463:], ib.reshape(-1).astype(np.float64), atol=1e-7):
                        failures.append("E3 flat inertial support mismatch")
                    if not np.allclose(e4[1463 + K * 600:], vb.reshape(-1).astype(np.float64), atol=1e-7):
                        failures.append("E4 flat visual support mismatch")
                    # corruption invariance for E0-E2 support: future inertial rows (>a), current-block
                    # visual rows, and labels are unavailable/not used at decision a
                    ib_bad = ib.copy(); ib_bad[a_chk + 1:] = np.nan
                    vb_bad = vb.copy(); vb_bad[:] = np.nan
                    diff_bad = diff_bk.copy(); diff_bad[a_chk + 1:] = np.nan
                    hh2 = torch.as_tensor(h_before[local_b], dtype=torch.float32, device=dev).view(1, 1, 128)
                    pre_h_bad = np.zeros((K, 128), dtype=np.float32); pre_h_bad[0] = h_before[local_b]
                    with torch.no_grad():
                        for t in range(a_chk):
                            age_t = float(min(int(prev_age[local_b]) + 1 + t, 10))
                            _, hh2, _ = model(torch.as_tensor(ib_bad[t], dtype=torch.float32, device=dev).view(1, 1, 600),
                                             torch.zeros((1, 1, 2048), dtype=torch.float32, device=dev),
                                             torch.zeros((1, 1), dtype=torch.bool, device=dev),
                                             torch.tensor([[age_t]], dtype=torch.float32, device=dev), hh2)
                            pre_h_bad[t + 1] = hh2[0, 0, :].detach().cpu().numpy()
                    for evn in ("E0", "E1", "E2"):
                        f_clean = build_feature_indep(evn, pre_h, ib, vb, pre_age0, int(prev_age[local_b]),
                                                      h_before[local_b], diff[b], diff_bk, a_chk, b_chk, K)
                        f_bad = build_feature_indep(evn, pre_h_bad, ib_bad, vb_bad, pre_age0, int(prev_age[local_b]),
                                                    h_before[local_b], diff[b], diff_bad, a_chk, b_chk, K)
                        if not np.allclose(f_clean, f_bad, atol=1e-7, rtol=1e-5):
                            failures.append(f"{evn} unavailable-feature corruption sensitivity {rotation}/{seed}/{K}/{split_name}/{local_b}")
                    # E3/E4 are explicitly privileged and may change when full-block visual is corrupted
                    f4_clean = build_feature_indep("E4", pre_h, ib, vb, pre_age0, int(prev_age[local_b]),
                                                   h_before[local_b], diff[b], diff_bk, a_chk, b_chk, K)
                    f4_bad = build_feature_indep("E4", pre_h_bad, ib_bad, vb_bad, pre_age0, int(prev_age[local_b]),
                                                 h_before[local_b], diff[b], diff_bad, a_chk, b_chk, K)
                    if np.allclose(f4_clean, f4_bad, equal_nan=False):
                        failures.append("E4 privileged corruption check unexpectedly invariant")
                    sampled_records.append({"rotation": rotation, "seed": seed, "K": K, "split": split_name,
                                            "local_block": int(local_b), "max_loss_abs_diff": err,
                                            "feature_checks_passed": True})
    ok = len(failures) == 0 and max_metric_err <= TOL_F64 and max_loss_err <= 1e-5
    # Public-safe receipt (no participant IDs)
    out = {
        "schema": "cmj-pbn6b-independent-replay-receipt-v1",
        "stage": "PB-N6B — Information availability diagnostics",
        "status": "VERIFIED" if ok else "FAILED",
        "no_production_policy_target_metric_imports": True,
        "checks": {
            "target_sign_and_candidate_loss_regeneration": bool(max_loss_err <= 1e-5),
            "feature_support_and_invariance": bool(not any("feature" in f or "prefix" in f or "delay" in f for f in failures)),
            "fold_isolation_and_block_counts": bool(not any("fold" in f or "participant" in f or "block count" in f for f in failures)),
            "shuffle_key_and_permutation_reproduction": bool(not any("shuffle" in f for f in failures)),
            "metrics_and_aggregates_reconstruction": bool(max_metric_err <= TOL_F64 and not any("metrics" in f or "agg" in f or "pred" in f or "E2 vs" in f for f in failures)),
            "all_failures_zero": bool(len(failures) == 0),
        },
        "max_observed_errors": {"candidate_loss_regeneration_max_abs_diff": float(max_loss_err),
                                "metric_and_aggregate_reconstruction_max_abs_diff": float(max_metric_err)},
        "tolerances": {"candidate_loss_float32_atol": TOL_F32, "candidate_loss_float32_rtol": RTOL_F32,
                       "metrics_float64_atol": TOL_F64},
        "sampled_blocks_checked": len(sampled_records),
        "sampling_rng_key": "PCG64(SeedSequence([62027, 6200, rotation, seed, K])) per K/rotation/seed; 2 fit + 2 eval blocks",
        "failure_count": len(failures),
        "failure_examples_redacted_count": min(5, len(failures)),
        "wall_seconds": float(time.time() - t_start),
        "note": "Detailed per-block checker trace (with private participant mapping) stored under private pbn6/verification/.",
    }
    details["sampled_records"] = sampled_records
    details["failures"] = failures[:50]
    os.makedirs(os.path.join(PRIV, "verification"), exist_ok=True)
    with open(os.path.join(PRIV, "verification", "pbn6b_checker_details.json"), "w") as f:
        json.dump(details, f, indent=2)
    print("N6B_VERIFY", out["status"], "loss_err", max_loss_err, "metric_err", max_metric_err, "failures", len(failures), "sampled", len(sampled_records))
    if failures:
        print("FIRST_FAILURES", failures[:5])
    # write receipt after measuring wall time below in wrapper? record now simple
    out_path = os.path.join(HERE, "CMJ_PBN6B_INDEPENDENT_REPLAY_RECEIPT.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2); f.write("\n")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
