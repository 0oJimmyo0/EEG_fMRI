#!/usr/bin/env python3
"""PB-N6E independent verification core. No production policy/target/metric imports."""
from __future__ import annotations
import hashlib, json, os, time
import numpy as np
import torch
import torch.nn as nn

PRIV_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
PBN3C = os.path.join(PRIV_ROOT, "pbn3c")
PBN3D = os.path.join(PRIV_ROOT, "pbn3d")
PBN4 = os.path.join(PRIV_ROOT, "pbn4")
P6 = os.path.join(PRIV_ROOT, "pbn6")
ANNOT = os.path.join(PRIV_ROOT, "pbn3a/annotations/60fps/wear_split_1.json")
REF = os.path.join(PBN3D, "reference_policy_params.json")
EXPECTED_T = {1: 5554, 2: 7126, 3: 8340, 4: 6381, 5: 4299, 6: 5005, 7: 5704, 8: 4988, 9: 4330,
              10: 7968, 11: 4442, 12: 6538, 13: 7954, 14: 6400, 15: 5204, 16: 7018, 17: 6180}
GROUPS = {0: ["sbj_1", "sbj_5", "sbj_9", "sbj_13", "sbj_17"], 1: ["sbj_2", "sbj_6", "sbj_10", "sbj_14"],
          2: ["sbj_3", "sbj_7", "sbj_11", "sbj_15"], 3: ["sbj_4", "sbj_8", "sbj_12", "sbj_16"]}
ROTS = [0, 1, 2, 3]; SEEDS = [2027, 2028, 2029]; KS = [5, 10]
ALL_ARMS = ["optimized_periodic", "uniform_random_historical_10", "entropy_heuristic", "signal_change_heuristic",
            "PB_N4_B_ridge", "PB_N4_C_mlp", "C1", "C2", "C3", "C2_E1_only", "C2_no_GRU", "C2_delayed",
            "C2_shuffled", "myopic_ridge", "exact_min_block_CE_oracle"]
LEARNED_ARMS = ["C1", "C2", "C3", "C2_E1_only", "C2_no_GRU", "C2_delayed", "C2_shuffled", "myopic_ridge"]
OOF_ARMS = ["C2", "C3", "C2_E1_only", "C2_no_GRU", "C2_delayed", "C2_shuffled"]
HISTORICAL_ARMS = ["optimized_periodic", "uniform_random_historical_10", "entropy_heuristic",
                   "signal_change_heuristic", "PB_N4_B_ridge", "PB_N4_C_mlp", "exact_min_block_CE_oracle"]
VARIANT_BY_ARM = {"C1": "e2", "C2": "e2", "C3": "e2", "C2_E1_only": "e1", "C2_no_GRU": "no_gru",
                  "C2_delayed": "e2_delayed", "C2_shuffled": "e2", "myopic_ridge": "e2"}
KIND_BY_ARM = {"C1": "rolling_utility_ridge", "C2": "sequential_advantage_ridge",
               "C3": "sequential_advantage_mlp", "C2_E1_only": "sequential_advantage_ridge",
               "C2_no_GRU": "sequential_advantage_ridge", "C2_delayed": "sequential_advantage_ridge",
               "C2_shuffled": "sequential_advantage_ridge", "myopic_ridge": "myopic_ridge"}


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

    def forward(self, inertial, visual, mask, age, hidden=None, embeddings=False, vis_emb=None):
        mask_bool = mask.to(torch.bool)
        emb_i = self.inertial_proj(inertial)
        if embeddings:
            if vis_emb is None:
                vis_emb = torch.zeros((inertial.shape[0], inertial.shape[1], self.proj_dim), dtype=torch.float32, device=inertial.device)
            ev = vis_emb
        else:
            ev = torch.zeros(mask_bool.shape + (self.proj_dim,), dtype=torch.float32, device=inertial.device)
            if bool(mask_bool.any()):
                ev[mask_bool] = self.visual_proj(visual[mask_bool])
        mask_f = mask_bool.to(inertial.dtype).unsqueeze(-1)
        age_f = (age.to(inertial.dtype) / 10.0).unsqueeze(-1)
        out, h_n = self.gru(torch.cat([emb_i, ev, mask_f, age_f], dim=-1), hidden)
        return self.classifier(out), h_n, out


class IndepMLP(nn.Module):
    def __init__(self, input_dim, hidden1=128, hidden2=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(int(input_dim), hidden1), nn.ReLU(),
                                 nn.Linear(hidden1, hidden2), nn.ReLU(), nn.Linear(hidden2, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def load_model(rotation, seed, device):
    ck = torch.load(os.path.join(PBN3C, "models", f"rotation{rotation}_seed{seed}.pt"),
                    map_location="cpu", weights_only=False)
    m = IndepBackbone(**ck["model_config"]).to(device)
    m.load_state_dict(ck["state_dict"]); m.eval(); return m


def load_reference_params():
    return json.load(open(REF))["entries"]


def labels_for(participant, T):
    raw = json.load(open(ANNOT))
    intervals = [(float(a["segment"][0]), float(a["segment"][1]), int(a["label_id"]) + 1)
                 for a in raw["database"][participant]["annotations"]]
    lab = np.zeros(int(T), dtype=np.int64)
    for i in range(int(T)):
        mid = 0.5 * i + 0.5
        for s, e, c in intervals:
            if s <= mid < e:
                lab[i] = c; break
    return lab


def load_std(rotation, participant, modality, T_keep):
    p = os.path.join(PBN3C, "standardized", f"rotation{rotation}", f"{participant}_{modality}.npy")
    arr = np.load(p, allow_pickle=False, mmap_mode="r")
    dim = 600 if modality == "inertial" else 2048
    if tuple(arr.shape) != (EXPECTED_T[int(participant.split("_")[1])], dim):
        raise ValueError("standardized shape mismatch")
    return np.asarray(arr[:int(T_keep)], dtype=np.float32).copy()


def diff_norm_from_inertial(inertial):
    x = np.asarray(inertial, dtype=np.float64)
    return np.concatenate([[0.0], np.linalg.norm(x[1:] - x[:-1], axis=1)])


def age_from_mask(mask):
    m = np.asarray(mask, dtype=np.int8)
    T = m.shape[0]; t = np.arange(T, dtype=np.int64)
    last = np.maximum.accumulate(np.where(m == 1, t, -10**9))
    age = np.where(last >= 0, np.minimum(10, t - last), 10).astype(np.int64)
    return np.where(m == 1, 0, age)


def make_periodic_mask(T, K, offset):
    m = np.zeros(int(T), dtype=np.int8)
    for b in range(0, int(T) - int(K) + 1, int(K)):
        m[b + int(offset)] = 1
    return m


def reference_states_indep(model, inertial, visual, K, r, device, chunk=128):
    T = inertial.shape[0]
    mask = make_periodic_mask(T, K, r)
    age = age_from_mask(mask).astype(np.float32)
    outs = []; hidden = None
    with torch.no_grad():
        for s in range(0, T, int(chunk)):
            e = min(T, s + int(chunk)); L = e - s
            ii = mask[s:e]
            mb = torch.as_tensor(ii[:, None] > 0, dtype=torch.bool, device=device)
            x = torch.as_tensor(np.asarray(inertial[s:e], dtype=np.float32), dtype=torch.float32, device=device).view(L, 1, 600)
            v = torch.zeros((L, 1, 2048), dtype=torch.float32, device=device)
            valid = np.where(ii == 1)[0]
            if valid.size:
                vr = torch.as_tensor(np.asarray(visual[s:e][valid], dtype=np.float32), dtype=torch.float32, device=device)
                v[torch.as_tensor(valid, device=device), 0, :] = vr
            logits, hidden, out = model(
                x, v, mb, torch.as_tensor(age[s:e], dtype=torch.float32, device=device).view(L, 1), hidden,
            )
            outs.append(out[:, 0, :].detach().cpu().numpy().astype(np.float32))
    hseq = np.concatenate(outs, axis=0)
    B = T // int(K); bs = np.arange(B, dtype=np.int64) * int(K)
    h_before = np.zeros((B, 128), dtype=np.float32)
    if B > 1: h_before[1:] = hseq[bs[1:] - 1]
    prev_age = np.zeros(B, dtype=np.int64); prev_age[0] = 10
    if B > 1: prev_age[1:] = age[bs[1:] - 1].astype(np.int64)
    return mask, h_before, prev_age, age


def candidate_losses_batched_indep(model, h_before, prev_age, inertial, visual, labels, K, device, chunk_blocks=2048):
    B = h_before.shape[0]; K = int(K)
    ib = np.asarray(inertial[:B * K], dtype=np.float32).reshape(B, K, 600)
    vb = np.asarray(visual[:B * K], dtype=np.float32).reshape(B, K, 2048)
    lb = np.asarray(labels[:B * K], dtype=np.int64).reshape(B, K)
    L = np.zeros((B, K), dtype=np.float64)
    with torch.no_grad():
        for j in range(K):
            for s in range(0, B, int(chunk_blocks)):
                e = min(B, s + int(chunk_blocks)); b = e - s
                x = torch.as_tensor(ib[s:e], dtype=torch.float32, device=device).permute(1, 0, 2).contiguous()
                v = torch.as_tensor(vb[s:e], dtype=torch.float32, device=device).permute(1, 0, 2).contiguous()
                mb = np.zeros((b, K), dtype=np.float32); mb[:, j] = 1.0
                age = np.zeros((K, b), dtype=np.float32)
                prev = np.asarray(prev_age[s:e], dtype=np.int64)
                for rr in range(K):
                    if rr < j: age[rr] = np.minimum(prev + 1 + rr, 10)
                    elif rr == j: age[rr] = 0.0
                    else: age[rr] = np.minimum(rr - j, 10)
                h0 = torch.as_tensor(np.asarray(h_before[s:e], dtype=np.float32), dtype=torch.float32, device=device).view(1, b, 128).contiguous()
                logits, _, _ = model(
                    x, v, torch.as_tensor(mb.T, dtype=torch.float32, device=device),
                    torch.as_tensor(age, dtype=torch.float32, device=device), h0,
                )
                lg = logits.permute(1, 0, 2).detach().cpu().numpy().astype(np.float64, copy=False)
                y = lb[s:e]
                mx = lg.max(axis=2, keepdims=True); sh = lg - mx
                logp = sh - np.log(np.exp(sh).sum(axis=2, keepdims=True))
                vals = -np.take_along_axis(logp, y[:, :, None], axis=2)[:, :, 0]
                L[s:e, j] = vals.mean(axis=1)
    return L


# ---- independent policy prediction / runtime ----

def ridge_predict(model, X):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1: X = X[None, :]
    Xs = (X - model["mean"][None, :]) / model["std"][None, :]
    return Xs @ model["coef"] + model["intercept"][None, :]


def mlp_predict(model, X, device, obj=None):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1: X = X[None, :]
    Xs = ((X - model["mean"][None, :]) / model["std"][None, :]).astype(np.float32)
    if obj is None:
        obj = IndepMLP(model["state_dict"]["net.0.weight"].shape[1]).to(device)
        obj.load_state_dict(model["state_dict"]); obj.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, Xs.shape[0], 4096):
            xt = torch.as_tensor(Xs[s:s + 4096], dtype=torch.float32, device=device)
            outs.append(obj(xt).detach().cpu().numpy().astype(np.float64))
    return np.concatenate(outs, axis=0).reshape(-1, 1)


def model_predict(model, X, device, obj=None):
    if model["type"] == "ridge":
        return ridge_predict(model, X)
    if model["type"] == "mlp_scalar":
        return mlp_predict(model, X, device, obj)
    raise ValueError(model["type"])


class IndepSparseStore:
    def __init__(self, visual_np, device):
        self.visual_np = np.asarray(visual_np); self.device = device
        self.fetch_indices = []; self.bytes_fetched = 0; self.fetch_calls = 0
    def fetch(self, indices):
        idx = np.asarray(indices, dtype=np.int64).reshape(-1)
        arr = np.array(self.visual_np[idx], dtype=np.float32, copy=True)
        self.fetch_indices.extend([int(x) for x in idx.tolist()])
        self.bytes_fetched += int(arr.size * 4); self.fetch_calls += 1
        return torch.as_tensor(arr, dtype=torch.float32, device=self.device)


def sparse_project(model, store, idx):
    rows = store.fetch([int(idx)])
    return model.visual_proj(rows)


def forward_emb_indep(model, x, vis_emb, mask_bool, age, hidden):
    mask_f = mask_bool.to(x.dtype).unsqueeze(-1)
    out, hn = model.gru(torch.cat([model.inertial_proj(x), vis_emb, mask_f, (age.to(x.dtype) / 10.0).unsqueeze(-1)], dim=-1), hidden)
    return model.classifier(out), hn, out


def sparse_block_indep(model, store, ib, hidden, prev_age, action, abs_rows, device):
    K = ib.shape[0]; action = int(action)
    age = np.zeros((K, 1), dtype=np.float32)
    for rr in range(K):
        if rr < action: age[rr, 0] = min(int(prev_age) + 1 + rr, 10)
        elif rr == action: age[rr, 0] = 0.0
        else: age[rr, 0] = min(rr - action, 10)
    x = torch.as_tensor(ib, dtype=torch.float32, device=device).view(K, 1, 600)
    vis_emb = torch.zeros((K, 1, model.proj_dim), dtype=torch.float32, device=device)
    auth = int(list(abs_rows)[action])
    emb = sparse_project(model, store, auth)
    vis_emb[action, 0, :] = emb[0]
    mb = torch.zeros((K, 1), dtype=torch.bool, device=device); mb[action, 0] = True
    with torch.no_grad():
        logits, hnew, _ = forward_emb_indep(model, x, vis_emb, mb, torch.as_tensor(age, dtype=torch.float32, device=device), hidden)
    return logits[:, 0, :].detach().cpu().numpy().astype(np.float32), hnew, auth


def sparse_sequence_indep(model, inertial, store, idx, device, chunk_rows=128):
    T = inertial.shape[0]; idx = np.asarray(idx, dtype=np.int64)
    mask = (idx >= 0).astype(np.int8)
    age = age_from_mask(mask).astype(np.float32)
    hidden = None; outs = []
    with torch.no_grad():
        for s in range(0, T, int(chunk_rows)):
            e = min(T, s + int(chunk_rows)); L = e - s
            ii = idx[s:e]; valid = ii >= 0
            mb = torch.as_tensor(valid, dtype=torch.bool, device=device).view(L, 1)
            x = torch.as_tensor(np.asarray(inertial[s:e], dtype=np.float32), dtype=torch.float32, device=device).view(L, 1, 600)
            vis_emb = torch.zeros((L, 1, model.proj_dim), dtype=torch.float32, device=device)
            if bool(valid.any()):
                auth = [int(v) for v in ii[valid].tolist()]
                rows = store.fetch(auth)
                emb = model.visual_proj(rows)
                vis_emb[torch.as_tensor(valid, device=device), 0, :] = emb
            logits, hidden, _ = forward_emb_indep(
                model, x, vis_emb, mb,
                torch.as_tensor(age[s:e], dtype=torch.float32, device=device).view(L, 1), hidden,
            )
            outs.append(logits[:, 0, :].detach().cpu())
    return torch.cat(outs, dim=0).numpy().astype(np.float32)


def feature_variant_indep(variant, t, K, pre_age_block, h_before, istart, dstart,
                          hist_h, hist_inertial, hist_diff, hist_age):
    age_t = hist_age[t]
    if variant == "e2":
        return np.concatenate([np.array([pre_age_block], dtype=np.float64), h_before.astype(np.float64),
                               istart.astype(np.float64), np.array([dstart], dtype=np.float64),
                               hist_h[t].astype(np.float64), hist_inertial[t].astype(np.float64),
                               np.array([hist_diff[t], age_t], dtype=np.float64)])
    if variant == "e1":
        return np.concatenate([np.array([pre_age_block], dtype=np.float64), h_before.astype(np.float64),
                               istart.astype(np.float64), np.array([dstart], dtype=np.float64)])
    if variant == "no_gru":
        return np.concatenate([np.array([pre_age_block], dtype=np.float64), istart.astype(np.float64),
                               np.array([dstart], dtype=np.float64), hist_inertial[t].astype(np.float64),
                               np.array([hist_diff[t], age_t], dtype=np.float64)])
    if variant == "e2_delayed":
        t2 = max(0, int(t) - 1)
        return np.concatenate([np.array([pre_age_block], dtype=np.float64), h_before.astype(np.float64),
                               istart.astype(np.float64), np.array([dstart], dtype=np.float64),
                               hist_h[t2].astype(np.float64), hist_inertial[t2].astype(np.float64),
                               np.array([hist_diff[t2], hist_age[t2]], dtype=np.float64)])
    raise ValueError(variant)


def run_learned_trajectory_indep(model, bundle_runtime, arm, K, inertial, visual, diff_norm, device,
                                 corrupt_future_inertial=False, store_visual=None):
    """Independent deployable trajectory using only runtime fields (final_models, kind, variant, model_type, K)."""
    kind = KIND_BY_ARM[arm]; variant = VARIANT_BY_ARM[arm]; K = int(K)
    final_models = bundle_runtime["final_models"]
    mlp_objs = {}
    if bundle_runtime["model_type"] == "mlp":
        for t, m in enumerate(final_models):
            obj = IndepMLP(m["state_dict"]["net.0.weight"].shape[1]).to(device)
            obj.load_state_dict(m["state_dict"]); obj.eval(); mlp_objs[t] = obj
    store = IndepSparseStore(visual if store_visual is None else store_visual, device)
    T = inertial.shape[0]; B = T // K
    logits_out = np.zeros((T, 19), dtype=np.float32); actions = np.zeros(B, dtype=np.int64)
    hidden = torch.zeros((1, 1, 128), dtype=torch.float32, device=device); prev_age = 10
    queries = 0
    block_hidden_start = []; block_prev_age = []
    for bi in range(B):
        b = bi * K
        ib = inertial[b:b + K]; diffb = diff_norm[b:b + K]
        block_hidden_start.append(hidden[0, 0, :].detach().cpu().numpy().astype(np.float32).copy())
        block_prev_age.append(int(prev_age))
        h_before = hidden[0, 0, :].detach().cpu().numpy().astype(np.float32)
        istart = ib[0].astype(np.float32); dstart = float(diffb[0])
        pre_age_block = float(min(prev_age + 1, 10))
        h = hidden
        hist_h = []; hist_in = []; hist_diff = []; hist_age = []
        action = K - 1
        for t in range(K):
            hpref = h[0, 0, :].detach().cpu().numpy().astype(np.float32)
            inr = ib[t].astype(np.float32); dft = float(diffb[t]); age_t = float(min(prev_age + 1 + t, 10))
            hist_h.append(hpref); hist_in.append(inr); hist_diff.append(dft); hist_age.append(age_t)
            if t == K - 1:
                action = K - 1; break
            feat = feature_variant_indep(variant, t, K, pre_age_block, h_before, istart, dstart,
                                         hist_h, hist_in, hist_diff, hist_age)
            m = final_models[t]
            pred = model_predict(m, feat[None, :], device, mlp_objs.get(t) if bundle_runtime["model_type"] == "mlp" else None)
            queries += 1
            if kind == "rolling_utility_ridge":
                rel = np.concatenate([pred[0].astype(np.float64), np.zeros(1)])
                jrel = int(np.argmin(rel))
                acq = (jrel == 0)
            else:
                acq = bool(float(pred[0, 0]) > 0.0)
            if acq:
                action = t; break
            # commit no-read row t
            with torch.no_grad():
                age_t_t = torch.tensor([[age_t]], dtype=torch.float32, device=device)
                x = torch.as_tensor(inr, dtype=torch.float32, device=device).view(1, 1, 600)
                v0 = torch.zeros((1, 1, model.proj_dim), dtype=torch.float32, device=device)
                mb0 = torch.zeros((1, 1), dtype=torch.bool, device=device)
                _, h, _ = forward_emb_indep(model, x, v0, mb0, age_t_t, h)
        actions[bi] = action
        lg, hnew, auth = sparse_block_indep(model, store, ib, hidden, prev_age, int(action), list(range(b, b + K)), device)
        logits_out[b:b + K] = lg; hidden = hnew
        prev_age = min(K - 1 - int(action), 10)
    return {"logits": logits_out, "actions": actions, "fetch_indices": list(store.fetch_indices),
            "bytes_fetched": int(store.bytes_fetched), "queries": int(queries),
            "block_hidden_start": block_hidden_start, "block_prev_age": block_prev_age}


# ---- frozen historical independent reimplementations ----

def periodic_trajectory_indep(model, inertial, visual, diff_norm, labels, K, offset, device, chunk_rows=128):
    T = inertial.shape[0]; K = int(K); B = T // K
    mask = make_periodic_mask(T, K, int(offset))
    idx = np.where(mask == 1, np.arange(T, dtype=np.int64), -1)
    store = IndepSparseStore(visual, device)
    logits = sparse_sequence_indep(model, inertial, store, idx, device, chunk_rows=chunk_rows)
    actions = np.full(B, int(offset), dtype=np.int64)
    return {"logits": logits, "actions": actions, "fetch_indices": list(store.fetch_indices),
            "bytes_fetched": int(store.bytes_fetched)}


def signal_trajectory_indep(model, inertial, visual, diff_norm, labels, K, threshold, device):
    T = inertial.shape[0]; K = int(K); B = T // K
    idx = np.full(T, -1, dtype=np.int64); actions = np.zeros(B, dtype=np.int64)
    for bi in range(B):
        b = bi * K; chosen = b + K - 1
        for r in range(b, b + K):
            if r == b + K - 1 or diff_norm[r] > threshold:
                chosen = r; break
        idx[chosen] = chosen; actions[bi] = chosen - b
    store = IndepSparseStore(visual, device)
    logits = sparse_sequence_indep(model, inertial, store, idx, device)
    return {"logits": logits, "actions": actions, "fetch_indices": list(store.fetch_indices),
            "bytes_fetched": int(store.bytes_fetched)}


def entropy_trajectory_indep(model, inertial, visual, diff_norm, labels, K, threshold, device):
    T = inertial.shape[0]; K = int(K); B = T // K
    store = IndepSparseStore(visual, device)
    logits_out = np.zeros((T, 19), dtype=np.float32); actions = np.zeros(B, dtype=np.int64)
    hidden = torch.zeros((1, 1, 128), dtype=torch.float32, device=device); prev_age = 10
    def step_no(r, age_val):
        x = torch.as_tensor(inertial[r], dtype=torch.float32, device=device).view(1, 1, 600)
        v = torch.zeros((1, 1, model.proj_dim), dtype=torch.float32, device=device)
        mb = torch.zeros((1, 1), dtype=torch.bool, device=device)
        with torch.no_grad():
            lg, hnew, _ = forward_emb_indep(model, x, v, mb, torch.tensor([[float(age_val)]], dtype=torch.float32, device=device), hidden)
        return lg[0, 0, :].detach().cpu().numpy().astype(np.float32), hnew
    def probs_entropy(logits):
        x = np.asarray(logits, dtype=np.float64); sh = x - x.max(); lp = sh - np.log(np.exp(sh).sum())
        return float(-np.sum(np.exp(lp) * lp))
    with torch.no_grad():
        for bi in range(B):
            b = bi * K; chosen = None
            for r in range(b, b + K):
                pre_age = min(prev_age + 1, 10)
                if r == b + K - 1:
                    chosen = r; break
                cand, cand_hidden = step_no(r, pre_age)
                if probs_entropy(cand) > threshold:
                    chosen = r; break
                logits_out[r] = cand; hidden = cand_hidden; prev_age = pre_age
            # acquire at row chosen from state before chosen row
            x = torch.as_tensor(inertial[chosen], dtype=torch.float32, device=device).view(1, 1, 600)
            emb = sparse_project(model, store, chosen)
            v = emb.view(1, 1, model.proj_dim); mb = torch.ones((1, 1), dtype=torch.bool, device=device)
            with torch.no_grad():
                lg, hidden, _ = forward_emb_indep(model, x, v, mb, torch.tensor([[0.0]], dtype=torch.float32, device=device), hidden)
            logits_out[chosen] = lg[0, 0, :].detach().cpu().numpy().astype(np.float32)
            actions[bi] = chosen - b; prev_age = 0
            for rr in range(chosen + 1, b + K):
                pre_rr = min(prev_age + 1, 10)
                rr_logits, hidden = step_no(rr, pre_rr); logits_out[rr] = rr_logits; prev_age = pre_rr
    return {"logits": logits_out, "actions": actions, "fetch_indices": list(store.fetch_indices),
            "bytes_fetched": int(store.bytes_fetched)}


def pbn4_cont_features(base_pre, K):
    base = np.asarray(base_pre, dtype=np.float64)
    offs = np.arange(K, dtype=np.float64) / float(K - 1 if K > 1 else 1)
    N = base.shape[0]
    rep = np.broadcast_to(base[:, None, :], (N, K, 730)).copy()
    off = np.broadcast_to(offs[None, :, None], (N, K, 1)).copy()
    return np.concatenate([rep, off], axis=2)  # N,K,731


def pbn4_ridge_predict(policy, base_pre, K):
    cont = pbn4_cont_features(base_pre, K)
    x = (cont - policy["mean"][None, None, :]) / policy["std"][None, None, :]
    N, Kk, dx = x.shape
    onehot = np.zeros((N, Kk, Kk), dtype=np.float64)
    for j in range(Kk): onehot[:, j, j] = 1.0
    M = N * Kk
    design = np.zeros((M, dx + Kk + dx * Kk), dtype=np.float64)
    xf = x.reshape(M, dx); ohf = onehot.reshape(M, Kk)
    design[:, :dx] = xf; design[:, dx:dx + Kk] = ohf
    for j in range(Kk):
        rows = np.arange(N) * Kk + j
        design[rows, dx + Kk + j * dx: dx + Kk + (j + 1) * dx] = xf[rows]
    return (design @ policy["coef"] + policy["intercept"]).reshape(N, Kk)


def pbn4_mlp_predict(policy, base_pre, K, device, obj=None):
    cont = pbn4_cont_features(base_pre, K)
    xstd = ((cont - policy["mean"][None, None, :]) / policy["std"][None, None, :]).reshape(-1, policy["continuous_dim"] if "continuous_dim" in policy else 731)
    onehot = np.tile(np.eye(K, dtype=np.float64), (base_pre.shape[0], 1))
    X = np.concatenate([xstd, onehot], axis=1).astype(np.float32)
    if obj is None:
        obj = IndepMLP(policy["input_dim"]).to(device)
        obj.load_state_dict(policy["state_dict"]); obj.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, X.shape[0], 4096):
            outs.append(obj(torch.as_tensor(X[s:s + 4096], dtype=torch.float32, device=device)).detach().cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float64).reshape(base_pre.shape[0], K)


def pbn4_choose(pred, ref_offset):
    p = np.asarray(pred, dtype=np.float64)
    acts = np.argmax(p, axis=1)
    maxv = p.max(axis=1)
    acts[p[:, int(ref_offset)] == maxv] = int(ref_offset)
    return acts.astype(np.int64)


def pbn4_trajectory_indep(model, policy_name, rotation, seed, inertial, visual, diff_norm, labels, K, ref_offset, device):
    p = os.path.join(PBN4, "policies", f"rotation{rotation}", f"seed{seed}", f"K{K}", f"{policy_name}.pt")
    policy = torch.load(p, map_location="cpu", weights_only=False)
    T = inertial.shape[0]; B = T // K
    store = IndepSparseStore(visual, device)
    logits_out = np.zeros((T, 19), dtype=np.float32); actions = np.zeros(B, dtype=np.int64)
    hidden = torch.zeros((1, 1, 128), dtype=torch.float32, device=device); prev_age = 10
    mlp_obj = None
    if policy["type"] == "utility_mlp":
        mlp_obj = IndepMLP(policy["input_dim"]).to(device); mlp_obj.load_state_dict(policy["state_dict"]); mlp_obj.eval()
    for bi in range(B):
        b = bi * K; pre_age = min(prev_age + 1, 10)
        base = np.zeros((1, 730), dtype=np.float32)
        base[0, 0:128] = hidden[0, 0, :].detach().cpu().numpy().astype(np.float32)
        base[0, 128:728] = inertial[b]; base[0, 728] = float(diff_norm[b]); base[0, 729] = float(pre_age)
        if policy["type"] == "ridge":
            pred = pbn4_ridge_predict(policy, base, K)
        elif policy["type"] == "utility_mlp":
            pred = pbn4_mlp_predict(policy, base, K, device, mlp_obj)
        else:
            raise ValueError(policy["type"])
        action = int(pbn4_choose(pred, ref_offset)[0]); actions[bi] = action
        lg, hnew, auth = sparse_block_indep(model, store, inertial[b:b + K], hidden, prev_age, action, list(range(b, b + K)), device)
        logits_out[b:b + K] = lg; hidden = hnew; prev_age = min(K - 1 - action, 10)
    return {"logits": logits_out, "actions": actions, "fetch_indices": list(store.fetch_indices),
            "bytes_fetched": int(store.bytes_fetched)}


def oracle_candidate_losses_indep(model, ib, vb, hidden, prev_age, labels, K, device):
    K = int(K)
    x = torch.as_tensor(ib, dtype=torch.float32, device=device).view(K, 1, 600).expand(K, K, 600).contiguous()
    v = torch.as_tensor(vb, dtype=torch.float32, device=device).view(K, 1, 2048).expand(K, K, 2048).contiguous()
    mask = torch.eye(K, dtype=torch.bool, device=device)
    age = np.zeros((K, K), dtype=np.float32)
    for j in range(K):
        for rr in range(K):
            if rr < j: age[rr, j] = min(int(prev_age) + 1 + rr, 10)
            elif rr == j: age[rr, j] = 0.0
            else: age[rr, j] = min(rr - j, 10)
    h0 = hidden.view(1, 1, hidden.shape[-1]).expand(1, K, hidden.shape[-1]).contiguous()
    with torch.no_grad():
        logits, _, _ = model(x, v, mask.to(torch.float32), torch.as_tensor(age, dtype=torch.float32, device=device), h0)
    lg = logits.permute(1, 0, 2).detach().cpu().numpy().astype(np.float64)
    y = np.broadcast_to(np.asarray(labels, dtype=np.int64)[None, :], (K, K))
    mx = lg.max(axis=2, keepdims=True); sh = lg - mx
    logp = sh - np.log(np.exp(sh).sum(axis=2, keepdims=True))
    vals = -np.take_along_axis(logp, y[:, :, None], axis=2)[:, :, 0]
    return vals.mean(axis=1)


# ---- metrics / statistics ----

def ev_metrics_indep(logits, labels):
    x = np.asarray(logits, dtype=np.float64); y = np.asarray(labels, dtype=np.int64)
    m = x.max(axis=1, keepdims=True); sh = x - m
    logp = sh - np.log(np.exp(sh).sum(axis=1, keepdims=True))
    ce = float(-np.mean(logp[np.arange(y.size), y]))
    pred = np.argmax(x, axis=1); acc = float(np.mean(pred == y))
    cm = np.zeros((19, 19), dtype=np.int64); np.add.at(cm, (y, pred), 1)
    def macro(ids):
        vals = []
        for c in ids:
            tp = cm[c, c]; fp = cm[:, c].sum() - tp; fn = cm[c, :].sum() - tp
            den = 2 * tp + fp + fn
            vals.append(2 * tp / den if den > 0 else 0.0)
        return float(np.mean(vals))
    return {"ce": ce, "accuracy": acc, "macro_f1_19": macro(range(19)),
            "foreground_macro_f1_18": macro(range(1, 19)), "n_rows": int(y.size)}


def transition_indep(logits, labels, K, stored=None):
    T = labels.shape[0]; B = T // int(K)
    lb = labels.reshape(B, int(K)); trans = np.any(lb[:, 1:] != lb[:, :-1], axis=1)
    out = {"n_blocks": int(B), "n_transition_blocks": int(trans.sum()),
           "n_nontransition_blocks": int((~trans).sum()),
           "transition_fraction": float(trans.mean()) if B else None}
    for name, mask in (("transition", trans), ("nontransition", ~trans)):
        if bool(mask.any()):
            rows = np.repeat(mask, int(K))
            m = ev_metrics_indep(logits[rows], labels[rows])
            out[name] = {k: float(m[k]) for k in ("ce", "accuracy", "macro_f1_19", "foreground_macro_f1_18")}
            out[name]["n_blocks"] = int(mask.sum()); out[name]["n_rows"] = int(rows.sum())
        else:
            out[name] = None
    return out
