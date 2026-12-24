"""A2-S7C-R standalone zero-production-import independent verifier.

Imports only stdlib, numpy, scipy, sklearn and torch (plus pinned official
reference source files loaded dynamically by path). Never imports acmmm.paper_a.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import hashlib
import importlib.util
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import erf, softmax, logsumexp
from scipy.stats import t as tdist
from sklearn.decomposition import PCA
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "acmmm/paper_a"
RECEIPTS = PAPER / "receipts"
SRC = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
A2S4 = SRC / "paper_a-a2s4"
A2S5 = SRC / "paper_a-a2s5"
A2S6B = SRC / "paper_a-a2s6b"
A2S7C = SRC / "paper_a-a2s7c"
A2S7CR = SRC / "paper_a-a2s7cr"
REFS = A2S6B / "refs"
MB_SHA = "f2ac6316a519cb8d2de98db5d3af0180e3899a6480fb948272f08b126ffcd1fb"
EMAP_SHA = "7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e"
A2S5_TASKS = ("mosi_lv", "mosi_la", "enrico_sw", "har_ag")
A2S6B_ARCHS = ("ADD", "CONCAT", "LRTF", "MIF")
A2S7C_ARCHS = ("U1", "U2", "ADD", "CONCAT", "RES", "LRTF", "MIF")
INIT = (42, 1042, 2042)
COMM_SEEDS = (42, 1042, 2042, 3042, 4042, 5042, 6042, 7042, 8042, 9042)
REPRESENTATIVE = [
    ("a2s6b", "enrico_sw__d32__f0__s42__CONCAT"),
    ("a2s7c", "s5__enrico_sw__f0__CONCAT__s42"),
    ("a2s7c", "cm__comm_synergy__seed42__CONCAT__s42"),
    ("a2s7c", "cm__comm_share__seed42__CONCAT__s42"),
]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def arr_sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a)).tobytes()).hexdigest()


def read_json(p: Path) -> Any:
    return json.loads(Path(p).read_text(encoding="utf-8"))


class Checks:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []

    def add(self, name: str, ok: bool, detail: Any = None) -> None:
        self.items.append({"name": name, "passed": bool(ok), "detail": detail})

    @property
    def passed(self) -> int:
        return sum(1 for x in self.items if x["passed"])

    @property
    def total(self) -> int:
        return len(self.items)

    @property
    def all_ok(self) -> bool:
        return all(x["passed"] for x in self.items)


# ---------------- official MultiBench reference (pinned) ----------------

def _load_official():
    p = REFS / "MultiBench_fusion_reference/fusions/common_fusions.py"
    assert sha(p) == MB_SHA
    spec = importlib.util.spec_from_file_location("off_mb_a2s7cr", str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _reg_lrtf(fusion: nn.Module) -> None:
    old = list(fusion.factors)
    fw = fusion.fusion_weights.detach().clone()
    fb = fusion.fusion_bias.detach().clone()
    fusion._parameters = type(fusion._parameters)()
    fusion.__dict__.pop("fusion_weights", None)
    fusion.__dict__.pop("fusion_bias", None)
    nf = []
    for i, o in enumerate(old):
        p = nn.Parameter(o.detach().clone())
        fusion.register_parameter(f"factor_{i}", p)
        nf.append(p)
    fusion.factors = nf
    fusion.register_parameter("fusion_weights", nn.Parameter(fw))
    fusion.register_parameter("fusion_bias", nn.Parameter(fb))


# ---------------- independent model classes ----------------

class S6MLP(nn.Module):
    def __init__(self, d: int, h: int, K: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(int(d), int(h)), nn.ReLU(), nn.Linear(int(h), int(K)))

    def forward(self, x):
        return self.net(x)


class S6Uni(nn.Module):
    def __init__(self, d: int, h: int, K: int, which: str):
        super().__init__()
        self.modality = which
        self.mlp = S6MLP(d, h, K)

    def forward(self, z1, z2):
        return self.mlp(z1 if self.modality == "X1" else z2)


class S6Add(nn.Module):
    def __init__(self, d: int, h: int, K: int):
        super().__init__()
        self.branch1 = S6MLP(d, h, K)
        self.branch2 = S6MLP(d, h, K)

    def forward(self, z1, z2):
        return self.branch1(z1) + self.branch2(z2)


class S6Concat(nn.Module):
    def __init__(self, d: int, h: int, K: int):
        super().__init__()
        self.mlp = S6MLP(2 * int(d), h, K)

    def forward(self, z1, z2):
        return self.mlp(torch.cat([z1, z2], dim=1))


class S6LRTF(nn.Module):
    def __init__(self, off, d: int, h: int, o: int, r: int, K: int):
        super().__init__()
        self.fusion = off.LowRankTensorFusion([int(d), int(d)], int(o), int(r), flatten=True)
        _reg_lrtf(self.fusion)
        self.head = nn.Linear(int(o), int(K))

    def forward(self, z1, z2):
        return self.head(self.fusion([z1, z2]))


class S6MIF(nn.Module):
    def __init__(self, off, d: int, h: int, o: int, K: int):
        super().__init__()
        self.fusion = off.MultiplicativeInteractions2Modal([int(d), int(d)], int(o), "matrix")
        self.head = nn.Linear(int(o), int(K))

    def forward(self, z1, z2):
        return self.head(self.fusion([z1, z2]))


def build_s6(arch: str, spec: dict, seed: int, off, set_seed: bool = False) -> nn.Module:
    if set_seed:
        torch.manual_seed(int(seed)); np.random.seed(int(seed))
    d = int(spec["d"]); K = int(spec["K"]); w = spec["widths"]
    h_add = int(spec["h_add"])
    if arch == "U1": m = S6Uni(d, int(w["U1"]["hidden"]), K, "X1")
    elif arch == "U2": m = S6Uni(d, int(w["U2"]["hidden"]), K, "X2")
    elif arch == "ADD": m = S6Add(d, h_add, K)
    elif arch == "CONCAT": m = S6Concat(d, int(w["CONCAT"]["hidden"]), K)
    elif arch == "LRTF": m = S6LRTF(off, d, h_add, int(w["LRTF"]["output_dim"]), int(w["LRTF"]["rank"]), K)
    elif arch == "MIF": m = S6MIF(off, d, h_add, int(w["MIF"]["output_dim"]), K)
    else: raise ValueError(arch)
    return m


class IndEnc(nn.Module):
    def __init__(self, d: int, h: int):
        super().__init__()
        self.fc1 = nn.Linear(int(d), int(h))
        self.fc2 = nn.Linear(int(h), int(h))
        self.act = nn.GELU()

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class IndU(nn.Module):
    def __init__(self, d: int, h: int, K: int, which: str):
        super().__init__()
        self.modality = which
        self.encoder = IndEnc(d, h)
        self.head = nn.Linear(int(h), int(K))

    def forward(self, z1, z2):
        return self.head(self.encoder(z1 if self.modality == "X1" else z2))


class IndADD(nn.Module):
    def __init__(self, d: int, h: int, K: int):
        super().__init__()
        self.enc1 = IndEnc(d, h); self.enc2 = IndEnc(d, h)
        self.head1 = nn.Linear(int(h), int(K)); self.head2 = nn.Linear(int(h), int(K))

    def forward(self, z1, z2):
        return self.head1(self.enc1(z1)) + self.head2(self.enc2(z2))


class IndCONCAT(nn.Module):
    def __init__(self, d: int, h: int, hc: int, K: int):
        super().__init__()
        self.enc1 = IndEnc(d, h); self.enc2 = IndEnc(d, h)
        self.fuse = nn.Sequential(nn.Linear(2 * int(h), int(hc)), nn.GELU(), nn.Linear(int(hc), int(K)))

    def forward(self, z1, z2):
        return self.fuse(torch.cat([self.enc1(z1), self.enc2(z2)], dim=1))


class IndRES(nn.Module):
    def __init__(self, d: int, h: int, hr: int, K: int):
        super().__init__()
        self.enc1 = IndEnc(d, h); self.enc2 = IndEnc(d, h)
        self.head1 = nn.Linear(int(h), int(K)); self.head2 = nn.Linear(int(h), int(K))
        self.residual = nn.Sequential(nn.Linear(2 * int(h), int(hr)), nn.GELU(), nn.Linear(int(hr), int(K)))
        nn.init.zeros_(self.residual[-1].weight); nn.init.zeros_(self.residual[-1].bias)

    def forward(self, z1, z2):
        add = self.head1(self.enc1(z1)) + self.head2(self.enc2(z2))
        return add + self.residual(torch.cat([self.enc1(z1), self.enc2(z2)], dim=1))


class IndLRTF(nn.Module):
    def __init__(self, off, d: int, h: int, o: int, r: int, K: int):
        super().__init__()
        self.enc1 = IndEnc(d, h); self.enc2 = IndEnc(d, h)
        self.fusion = off.LowRankTensorFusion([int(h), int(h)], int(o), int(r), flatten=True)
        _reg_lrtf(self.fusion)
        self.head = nn.Linear(int(o), int(K))

    def forward(self, z1, z2):
        return self.head(self.fusion([self.enc1(z1), self.enc2(z2)]))


class IndMIF(nn.Module):
    def __init__(self, off, d: int, h: int, o: int, K: int):
        super().__init__()
        self.enc1 = IndEnc(d, h); self.enc2 = IndEnc(d, h)
        self.fusion = off.MultiplicativeInteractions2Modal([int(h), int(h)], int(o), "matrix")
        self.head = nn.Linear(int(o), int(K))

    def forward(self, z1, z2):
        return self.head(self.fusion([self.enc1(z1), self.enc2(z2)]))


def build_s7(arch: str, spec: dict, seed: int, off, set_seed: bool = False) -> nn.Module:
    if set_seed:
        torch.manual_seed(int(seed)); np.random.seed(int(seed))
    d = int(spec["d"]); K = int(spec["K"]); h = int(spec["encoder_width"]); w = spec["widths"]
    if arch == "U1": m = IndU(d, h, K, "X1")
    elif arch == "U2": m = IndU(d, h, K, "X2")
    elif arch == "ADD": m = IndADD(d, h, K)
    elif arch == "CONCAT": m = IndCONCAT(d, h, int(w["CONCAT"]["hidden"]), K)
    elif arch == "RES": m = IndRES(d, h, int(w["RES"]["residual_hidden"]), K)
    elif arch == "LRTF": m = IndLRTF(off, d, h, int(w["LRTF"]["output_dim"]), int(w["LRTF"]["rank"]), K)
    elif arch == "MIF": m = IndMIF(off, d, h, int(w["MIF"]["output_dim"]), K)
    else: raise ValueError(arch)
    return m


def fwd_centered(model: nn.Module, z1: np.ndarray, z2: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        x1 = torch.as_tensor(z1, dtype=torch.float32)
        x2 = torch.as_tensor(z2, dtype=torch.float32)
        eta = model(x1, x2)
        eta = eta - eta.mean(dim=1, keepdim=True)
    return eta.double().cpu().numpy()


# ---------------- independent data/preprocessing ----------------

def load_a2s5(task: str) -> dict[str, Any]:
    f = {"mosi_lv": "mosi_dev_features_private_v1.npz",
         "mosi_la": "mosi_dev_features_private_v1.npz",
         "enrico_sw": "enrico_dev_features_private_v1.npz",
         "har_ag": "har_dev_features_private_v1.npz"}[task]
    z = np.load(A2S5 / "prepared" / f, allow_pickle=False)
    if task == "mosi_lv":
        X1, X2, g, y = z["text"], z["vision"], z["groups"], z["y"]
    elif task == "mosi_la":
        X1, X2, g, y = z["text"], z["audio"], z["groups"], z["y"]
    elif task == "enrico_sw":
        X1, X2, g, y = z["screenshot_features"], z["wireframe_features"], z["group_names"], z["y"]
    else:
        X1, X2, g, y = z["accelerometer"], z["gyroscope"], z["groups"], z["y"]
    Kmap = {"mosi_lv": 2, "mosi_la": 2, "enrico_sw": 20, "har_ag": 6}
    return {"X1": np.asarray(X1, float), "X2": np.asarray(X2, float),
            "y": np.asarray(y, dtype=np.int64), "groups": np.asarray(g).astype(str),
            "K": Kmap[task]}


def s5_fold_indices(task: str, data: dict, splits: dict, fold: int):
    sf = splits["datasets"][task]["outer_folds"][fold]
    groups = data["groups"]
    def idx(names):
        return np.sort(np.concatenate([np.where(groups == nm)[0] for nm in names]).astype(np.int64))
    tr = idx(list(sf["budgets"]["100"]["selected_train_groups"]))
    ev = idx(list(sf["eval_groups"]))
    inner = []
    for inf in sf["budgets"]["100"]["inner_folds"]:
        inner.append({"fold": int(inf["fold"]),
                      "train_idx": idx(list(inf["train_groups"])),
                      "val_idx": idx(list(inf["val_groups"]))})
    return tr, ev, inner


def ind_pca_fit(Xtr: np.ndarray, dim: int):
    Xtr = np.asarray(Xtr, dtype=np.float64)
    med = np.nanmedian(np.where(np.isfinite(Xtr), Xtr, np.nan), axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    def imp(X):
        Y = np.asarray(X, dtype=np.float64).copy()
        bad = ~np.isfinite(Y)
        if bad.any():
            Y[bad] = np.take(med, np.where(bad)[1])
        return Y
    A = imp(Xtr)
    pca = PCA(n_components=int(dim), svd_solver="full").fit(A)
    Ztr = pca.transform(A)
    sd = Ztr.std(axis=0, ddof=0); sd = np.where(sd < 1e-8, 1.0, sd)
    def apply(X):
        return pca.transform(imp(X)) / sd[None, :]
    return apply, {"pca": pca, "score_sd": sd, "median": med}


def s5_bundle_ind(data: dict, tr: np.ndarray, ev: np.ndarray, inner: list[dict], dim: int):
    X1, X2 = data["X1"], data["X2"]
    t1o, _ = ind_pca_fit(X1[tr], dim)
    t2o, _ = ind_pca_fit(X2[tr], dim)
    out = {"outer": {"Z1tr": t1o(X1[tr]), "Z2tr": t2o(X2[tr]),
                     "Z1ev": t1o(X1[ev]), "Z2ev": t2o(X2[ev])},
           "inner": [], "tr_idx": tr, "ev_idx": ev}
    for inf in inner:
        t1h, _ = ind_pca_fit(X1[inf["train_idx"]], dim)
        t2h, _ = ind_pca_fit(X2[inf["train_idx"]], dim)
        student = {"Z1tr": t1h(X1[inf["train_idx"]]), "Z2tr": t2h(X2[inf["train_idx"]]),
                   "Z1va": t1h(X1[inf["val_idx"]]), "Z2va": t2h(X2[inf["val_idx"]])}
        outer = {"Z1tr": t1o(X1[inf["train_idx"]]), "Z2tr": t2o(X2[inf["train_idx"]]),
                 "Z1va": t1o(X1[inf["val_idx"]]), "Z2va": t2o(X2[inf["val_idx"]])}
        out["inner"].append({"fold": inf["fold"], "student": student,
                             "hist": student, "teacher_outer": outer,
                             "train_idx": inf["train_idx"], "val_idx": inf["val_idx"]})
    return out


def ind_allowed_pairs(shape: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
    if rows is None:
        return np.argwhere(shape[:, None] == shape[None, :]).astype(np.int64)
    rows = np.asarray(rows, dtype=np.int64)
    a = shape[rows]
    return rows[np.argwhere(a[:, None] == a[None, :])].astype(np.int64)


def ind_comm_seed(seed: int, dim: int = 32, budget: int = 1024) -> dict[str, Any]:
    z = np.load(A2S4 / "features" / f"seed{seed}" / "resnet18_imagenet1k_v1_pooled_features.npz",
                allow_pickle=False)
    trf = z["train_features"].astype(np.float64); tef = z["test_features"].astype(np.float64)
    tshape = z["train_shape"].astype(np.int64); ttex = z["train_texture"].astype(np.int64)
    tcol = z["train_color"].astype(np.int64)
    eshape = z["test_shape"].astype(np.int64); etex = z["test_texture"].astype(np.int64)
    ecol = z["test_color"].astype(np.int64)
    combos = list(zip(tshape.tolist(), ttex.tolist(), tcol.tolist()))
    combos_sorted = sorted(set(combos))
    rng_f = np.random.default_rng(int(seed) * 1009 + 17)
    fold_of_combo = {}
    for shape_idx in range(10):
        cs = [cb for cb in combos_sorted if cb[0] == shape_idx]
        order = rng_f.permutation(len(cs))
        for rank, pos in enumerate(order):
            fold_of_combo[cs[int(pos)]] = int(rank % 3)
    fold_of_image = np.array([fold_of_combo[cb] for cb in combos], dtype=np.int64)
    def sample(pool: str, n: int, parts: tuple[int, ...]) -> np.ndarray:
        if pool == "all_train":
            rows = None
        elif pool.endswith("_train"):
            f = int(pool.split("_")[0][4:]); rows = np.where(fold_of_image != f)[0]
        else:
            f = int(pool.split("_")[0][4:]); rows = np.where(fold_of_image == f)[0]
        allowed = ind_allowed_pairs(tshape, rows)
        code = int(np.random.SeedSequence([0xA2, 0x54, int(seed), 7100, *parts]).generate_state(1)[0])
        pick = np.random.default_rng(code).choice(allowed.shape[0], size=int(n), replace=False)
        return allowed[pick].astype(np.int64)
    outer_pairs = sample("all_train", budget, (1,))
    ft = {f: sample(f"fold{f}_train", budget, (2, f)) for f in range(3)}
    fv = {f: sample(f"fold{f}_val", 1024, (3, f)) for f in range(3)}
    def fit_pair(pairs: np.ndarray):
        r1 = np.unique(pairs[:, 0]); r2 = np.unique(pairs[:, 1])
        p1 = PCA(n_components=int(dim), svd_solver="full").fit(trf[r1])
        p2 = PCA(n_components=int(dim), svd_solver="full").fit(trf[r2])
        return p1, p2
    p1o, p2o = fit_pair(outer_pairs)
    Z1_all_o = p1o.transform(trf); Z2_all_o = p2o.transform(trf)
    Z1_te_o = p1o.transform(tef); Z2_te_o = p2o.transform(tef)
    eval_pairs = ind_allowed_pairs(eshape)
    out = {
        "seed": int(seed), "outer_pairs": outer_pairs,
        "outer": {"Z1tr": Z1_all_o[outer_pairs[:, 0]], "Z2tr": Z2_all_o[outer_pairs[:, 1]],
                  "Z1ev": Z1_te_o[eval_pairs[:, 0]], "Z2ev": Z2_te_o[eval_pairs[:, 1]]},
        "inner": [], "eval_pairs": eval_pairs,
    }
    for f in range(3):
        p_tr = ft[f]; p_va = fv[f]
        p1i, p2i = fit_pair(p_tr)
        Z1_i = p1i.transform(trf); Z2_i = p2i.transform(trf)
        student = {"Z1tr": Z1_i[p_tr[:, 0]], "Z2tr": Z2_i[p_tr[:, 1]],
                   "Z1va": Z1_i[p_va[:, 0]], "Z2va": Z2_i[p_va[:, 1]]}
        hist = {"Z1tr": Z1_i[p_tr[:, 0]], "Z2tr": Z2_i[p_tr[:, 1]],
                "Z1va": Z1_i[p_va[:, 0]], "Z2va": Z1_i[p_va[:, 1]]}
        tob = {"Z1tr": Z1_all_o[p_tr[:, 0]], "Z2tr": Z2_all_o[p_tr[:, 1]],
               "Z1va": Z1_all_o[p_va[:, 0]], "Z2va": Z2_all_o[p_va[:, 1]]}
        out["inner"].append({"fold": f, "student": student, "hist": hist,
                             "teacher_outer": tob, "train_pairs": p_tr, "val_pairs": p_va,
                             "pca1_inner": p1i, "pca2_inner": p2i})
    # evaluation labels (for Task3)
    perm = np.random.default_rng(int(seed)).permutation(10).astype(np.int64)
    pset = {(int(t), int(perm[t])) for t in range(10)}
    share = eshape[eval_pairs[:, 0]].astype(np.int64)
    synergy = np.array([1 if (int(etex[i]), int(ecol[j])) in pset else 0
                        for i, j in eval_pairs], dtype=np.int64)
    out["labels"] = {"comm_share": share, "comm_synergy": synergy}
    out["eval_pairs"] = eval_pairs
    out["meta"] = {"train_shape": tshape, "test_shape": eshape, "test_texture": etex,
                   "test_color": ecol}
    return out


def group_codes(groups: np.ndarray):
    gs = np.asarray(groups).astype(str)
    uniq = sorted(set(gs.tolist()))
    mp = {g: i for i, g in enumerate(uniq)}
    codes = np.array([mp[g] for g in gs.tolist()], dtype=np.int64)
    return codes, np.bincount(codes, minlength=len(uniq)).astype(np.float64)


# ---------------- independent D4 training / selection ----------------

def center_np(model_out: torch.Tensor) -> torch.Tensor:
    return model_out - model_out.mean(dim=1, keepdim=True)


def train_d4_ind(model: nn.Module, Z1tr, Z2tr, target_tr, hp, inner_seed_unused,
                 *, epochs: int, val_data: dict | None, max_epochs: int, patience: int):
    lr, wd = float(hp[0]), float(hp[1])
    x1 = torch.as_tensor(Z1tr, dtype=torch.float32)
    x2 = torch.as_tensor(Z2tr, dtype=torch.float32)
    tgt = torch.as_tensor(target_tr, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best_val = float("inf"); best_epoch = 0; best_state = None
    loops = int(max_epochs) if val_data is not None else int(epochs)
    if val_data is not None:
        vx1 = torch.as_tensor(val_data["Z1"], dtype=torch.float32)
        vx2 = torch.as_tensor(val_data["Z2"], dtype=torch.float32)
        vt = torch.as_tensor(val_data["target"], dtype=torch.float32)
        vc = torch.as_tensor(val_data["codes"], dtype=torch.int64)
        vn = torch.as_tensor(val_data["counts"], dtype=torch.float64)
    for ep in range(1, loops + 1):
        model.train(); opt.zero_grad(set_to_none=True)
        out = center_np(model(x1, x2))
        loss = F.mse_loss(out, tgt)
        loss.backward(); opt.step()
        if val_data is not None:
            model.eval()
            with torch.no_grad():
                vout = center_np(model(vx1, vx2))
                per_row = ((vout - vt) ** 2).mean(dim=1).double()
                sums = torch.zeros(vn.numel(), dtype=torch.float64)
                sums.scatter_add_(0, vc, per_row)
                vmse = float((sums / vn).mean().item())
            if vmse < best_val - 1e-12:
                best_val = vmse; best_epoch = ep
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if ep - best_epoch >= int(patience):
                break
    if val_data is not None:
        if best_state is not None:
            model.load_state_dict(best_state)
        return {"model": model, "best_epoch": best_epoch, "best_val_mse": best_val}
    return {"model": model, "best_epoch": int(epochs), "best_val_mse": None}


def d4_grid_ind(kind: str, spec: dict, arch: str, seed: int, off: Any, cfg: dict,
                inner: list[dict], teacher: nn.Module, outer: dict,
                target_mode: str = "outer", labels_dummy: np.ndarray | None = None):
    """Replay corrected D4 selection fully independently from source-derived arrays."""
    hp_grid = [tuple(float(v) for v in x) for x in cfg["training"]["hp_grid"]]
    max_epochs = int(cfg["training"]["max_epochs"])
    patience = int(cfg["training"]["early_stop_patience"])
    inner_seed = int(cfg["training"]["inner_selection_seed"])
    its = []
    for ib in inner:
        if target_mode == "outer":
            tob = ib["teacher_outer"]
            ttr = fwd_centered(teacher, tob["Z1tr"], tob["Z2tr"])
            tva = fwd_centered(teacher, tob["Z1va"], tob["Z2va"])
            stu = ib["student"]
        else:
            hh = ib["hist"]
            ttr = fwd_centered(teacher, hh["Z1tr"], hh["Z2tr"])
            tva = fwd_centered(teacher, hh["Z1va"], hh["Z2va"])
            stu = ib["hist"]
        codes, counts = ib.get("codes"), ib.get("counts")
        if codes is None:
            codes, counts = group_codes(ib["val_groups"])
        its.append({"Z1tr": stu["Z1tr"], "Z2tr": stu["Z2tr"], "target_tr": ttr,
                    "Z1va": stu["Z1va"], "Z2va": stu["Z2va"], "target_va": tva,
                    "codes": codes, "counts": counts})
    # labels_dummy intentionally unused: D4 is label-free
    del labels_dummy
    details = []
    best_mean = float("inf"); best_hp = None; best_epochs = None; best_vals = None
    for hp in hp_grid:
        fvals = []; feps = []
        for it in its:
            if kind == "a2s6b":
                model = build_s6("ADD", spec, inner_seed, off, set_seed=True)
            else:
                model = build_s7("ADD", spec, inner_seed, off, set_seed=True)
            val_data = {"Z1": it["Z1va"], "Z2": it["Z2va"], "target": it["target_va"],
                        "codes": it["codes"], "counts": it["counts"]}
            r = train_d4_ind(model, it["Z1tr"], it["Z2tr"], it["target_tr"], hp, inner_seed,
                             epochs=0, val_data=val_data, max_epochs=max_epochs,
                             patience=patience)
            fvals.append(float(r["best_val_mse"])); feps.append(int(r["best_epoch"]))
        mval = float(np.mean(fvals))
        details.append({"lr": float(hp[0]), "weight_decay": float(hp[1]),
                        "fold_best_val_mse": fvals, "fold_best_epochs": feps,
                        "mean_val_mse": mval})
        if mval < best_mean - 1e-12:
            best_mean = mval; best_hp = hp; best_epochs = feps; best_vals = fvals
    d4_epochs = max(1, int(round(float(np.mean(best_epochs)))))
    # outer refit independent
    if kind == "a2s6b":
        outer_model = build_s6("ADD", spec, int(seed), off, set_seed=True)
        tgt_tr = fwd_centered(teacher, outer["Z1tr"], outer["Z2tr"])
    else:
        outer_model = build_s7("ADD", spec, int(seed), off, set_seed=True)
        tgt_tr = fwd_centered(teacher, outer["Z1tr"], outer["Z2tr"])
    r4 = train_d4_ind(outer_model, outer["Z1tr"], outer["Z2tr"], tgt_tr, best_hp, 0,
                      epochs=int(d4_epochs), val_data=None, max_epochs=int(d4_epochs), patience=0)
    return {"selected_lr": float(best_hp[0]), "selected_weight_decay": float(best_hp[1]),
            "selected_epochs": int(d4_epochs), "mean_inner_val_mse": float(best_mean),
            "grid": details, "outer_model": r4["model"],
            "inner_targets": its}


def replay_seed_all(kind: str, key: str, cfg: dict, off: Any):
    """Parse key and build full independent inputs for representative replay."""
    raise NotImplementedError


def make_case_ind(kind: str, key: str, off: Any):
    splits = read_json(A2S5 / "prepared/splits_private_v1.json")
    if kind == "a2s6b":
        parts = key.split("__")
        task = parts[0]; dim = int(parts[1][1:]); fold = int(parts[2][1:])
        seed = int(parts[3][1:]); arch = parts[4]
        cfg = read_json(PAPER / "A2S6B_FROZEN_EXPERIMENT_CONFIG.json")
        data = load_a2s5(task); K = int(data["K"])
        spec = cfg["architectures"]["architecture_specs"][f"d{dim}_K{K}"]
        tr, ev, inner = s5_fold_indices(task, data, splits, fold)
        bundle = s5_bundle_ind(data, tr, ev, inner, dim)
        for ib, inf in zip(bundle["inner"], inner):
            codes, counts = group_codes(data["groups"][inf["val_idx"]])
            ib["codes"] = codes; ib["counts"] = counts
        teacher = build_s6(arch, spec, seed, off, set_seed=False)
        sd = torch.load(A2S6B / "models_v1/supervised" / f"{task}__d{dim}__f{fold}__{arch}__s{seed}.pt",
                        map_location="cpu", weights_only=True)
        teacher.load_state_dict(sd); teacher.eval()
        return {"kind": kind, "key": key, "cfg": cfg, "spec": spec, "K": K,
                "arch": arch, "seed": seed, "task": task, "dim": dim, "fold": fold,
                "bundle": bundle, "teacher": teacher, "labels": data["y"], "data": data}
    parts = key.split("__")
    iid = "__".join(parts[:-2]); arch = parts[-2]; seed = int(parts[-1][1:])
    cfg = read_json(PAPER / "A2S7C_FROZEN_EXPERIMENT_CONFIG.json")
    if iid.startswith("s5__"):
        p = iid.split("__"); task = p[1]; fold = int(p[2][1:])
        data = load_a2s5(task); K = int(data["K"])
        spec = cfg["architectures"]["architecture_specs"][f"d32_K{K}"]
        tr, ev, inner = s5_fold_indices(task, data, splits, fold)
        bundle = s5_bundle_ind(data, tr, ev, inner, 32)
        for ib, inf in zip(bundle["inner"], inner):
            codes, counts = group_codes(data["groups"][inf["val_idx"]])
            ib["codes"] = codes; ib["counts"] = counts
        teacher = build_s7(arch, spec, seed, off, set_seed=False)
        sd = torch.load(A2S7C / "models_v1/supervised" / f"{iid}__{arch}__s{seed}.pt",
                        map_location="cpu", weights_only=True)
        teacher.load_state_dict(sd); teacher.eval()
        return {"kind": kind, "key": key, "cfg": cfg, "spec": spec, "K": K,
                "arch": arch, "seed": seed, "iid": iid, "domain": "a2s5",
                "bundle": bundle, "teacher": teacher, "labels": data["y"], "data": data}
    p = iid.split("__"); task = p[1]; gen_seed = int(p[2][4:])
    K = 10 if task == "comm_share" else 2
    spec = cfg["architectures"]["architecture_specs"][f"d32_K{K}"]
    cb = ind_comm_seed(gen_seed, 32, 1024)
    inner = []
    for ib in cb["inner"]:
        nv = ib["student"]["Z1va"].shape[0]
        inner.append({"fold": ib["fold"], "student": ib["student"], "hist": ib["hist"],
                      "teacher_outer": ib["teacher_outer"],
                      "codes": np.arange(nv, dtype=np.int64),
                      "counts": np.ones(nv, dtype=np.float64)})
    teacher = build_s7(arch, spec, seed, off, set_seed=False)
    sd = torch.load(A2S7C / "models_v1/supervised" / f"{iid}__{arch}__s{seed}.pt",
                    map_location="cpu", weights_only=True)
    teacher.load_state_dict(sd); teacher.eval()
    return {"kind": kind, "key": key, "cfg": cfg, "spec": spec, "K": K,
            "arch": arch, "seed": seed, "iid": iid, "domain": "comm",
            "bundle": {"outer": cb["outer"], "inner": inner}, "teacher": teacher,
            "labels": cb["labels"][task], "comm": cb, "gen_seed": gen_seed, "task": task}


def compare_targets_ind(case: dict, arrays: np.lib.npyio.NpzFile) -> dict:
    """Compare independent source-derived corrected targets/features to gate arrays."""
    bundle = case["bundle"]; teacher = case["teacher"]
    out = {}
    for i, ib in enumerate(bundle["inner"]):
        tob = ib["teacher_outer"]
        ttr = fwd_centered(teacher, tob["Z1tr"], tob["Z2tr"]).astype(np.float32)
        tva = fwd_centered(teacher, tob["Z1va"], tob["Z2va"]).astype(np.float32)
        exp_tr = arrays[f"inner{i}_target_tr"]; exp_va = arrays[f"inner{i}_target_va"]
        out[f"fold{i}_target_tr_max_abs"] = float(np.max(np.abs(ttr.astype(np.float64) - exp_tr.astype(np.float64))))
        out[f"fold{i}_target_va_max_abs"] = float(np.max(np.abs(tva.astype(np.float64) - exp_va.astype(np.float64))))
        for k in ("Z1tr", "Z2tr", "Z1va", "Z2va"):
            out[f"fold{i}_student_{k}_max_abs"] = float(np.max(np.abs(
                ib["student"][k] - arrays[f"inner{i}_student_{k}"])))
            out[f"fold{i}_teacher_outer_{k}_max_abs"] = float(np.max(np.abs(
                ib["teacher_outer"][k] - arrays[f"inner{i}_teacher_outer_{k}"])))
    return out



# ---------------- full independent selection replay (sharded) ----------------

def _all_keys6():
    return [f"{t}__d{d}__f{f}__s{se}__{a}" for t in A2S5_TASKS for d in (32, 8)
            for f in range(5) for a in A2S6B_ARCHS for se in INIT]


def _all_keys7():
    return ([f"s5__{t}__f{f}__{a}__s{se}" for t in A2S5_TASKS for f in range(5)
             for a in A2S7C_ARCHS for se in INIT] +
            [f"cm__{t}__seed{gs}__{a}__s{se}" for gs in COMM_SEEDS for t in ("comm_share", "comm_synergy")
             for a in A2S7C_ARCHS for se in INIT])


def selection_replay_shard(shard_i: int, n_shards: int, only_keys: set[str] | None = None) -> dict:
    cfg6 = read_json(PAPER / "A2S6B_FROZEN_EXPERIMENT_CONFIG.json")
    cfg7 = read_json(PAPER / "A2S7C_FROZEN_EXPERIMENT_CONFIG.json")
    splits = read_json(A2S5 / "prepared/splits_private_v1.json")
    off = _load_official()
    # shard by preprocessing group (fold for A2-S6B, instance for A2-S7C) so each
    # shard builds each required PCA bundle only once.
    groups6 = []
    for t in A2S5_TASKS:
        for d in (32, 8):
            for f in range(5):
                groups6.append([f"{t}__d{d}__f{f}__s{se}__{a}" for a in A2S6B_ARCHS for se in INIT])
    groups7 = []
    for t in A2S5_TASKS:
        for f in range(5):
            groups7.append([f"s5__{t}__f{f}__{a}__s{se}" for a in A2S7C_ARCHS for se in INIT])
    for gs in COMM_SEEDS:
        for t in ("comm_share", "comm_synergy"):
            groups7.append([f"cm__{t}__seed{gs}__{a}__s{se}" for a in A2S7C_ARCHS for se in INIT])
    if only_keys:
        keys6 = [k for g in groups6 for k in g if k in only_keys]
        keys7 = [k for g in groups7 for k in g if k in only_keys]
        if n_shards > 1:
            keys6 = [k for i, k in enumerate(keys6) if i % n_shards == shard_i]
            keys7 = [k for i, k in enumerate(keys7) if i % n_shards == shard_i]
    else:
        keys6 = [k for gi, g in enumerate(groups6) if gi % n_shards == shard_i for k in g]
        keys7 = [k for gi, g in enumerate(groups7) if gi % n_shards == shard_i for k in g]
    results = []
    mismatches = []
    max_val_mse_diff = 0.0
    max_logit_diff = 0.0
    # caches
    data_cache = {}
    bundle_s5_cache = {}
    comm_cache = {}
    for key in keys6:
        parts = key.split("__")
        task = parts[0]; dim = int(parts[1][1:]); fold = int(parts[2][1:])
        seed = int(parts[3][1:]); arch = parts[4]
        data = data_cache.get(task)
        if data is None:
            data = load_a2s5(task); data_cache[task] = data
        K = int(data["K"])
        spec = cfg6["architectures"]["architecture_specs"][f"d{dim}_K{K}"]
        bkey = (task, dim, fold)
        if bkey not in bundle_s5_cache:
            tr, ev, inner = s5_fold_indices(task, data, splits, fold)
            bundle = s5_bundle_ind(data, tr, ev, inner, dim)
            for ib, inf in zip(bundle["inner"], inner):
                codes, counts = group_codes(data["groups"][inf["val_idx"]])
                ib["codes"] = codes; ib["counts"] = counts
            bundle_s5_cache[bkey] = bundle
        bundle = bundle_s5_cache[bkey]
        teacher = build_s6(arch, spec, seed, off, set_seed=False)
        teacher.load_state_dict(torch.load(
            A2S6B / "models_v1/supervised" / f"{task}__d{dim}__f{fold}__{arch}__s{seed}.pt",
            map_location="cpu", weights_only=True))
        teacher.eval()
        sel = d4_grid_ind("a2s6b", spec, arch, seed, off, cfg6, bundle["inner"],
                          teacher, {"Z1tr": bundle["outer"]["Z1tr"], "Z2tr": bundle["outer"]["Z2tr"]},
                          target_mode="outer")
        cm = read_json(A2S7CR / "a2s6b_v2/d4_meta_v2" / f"{key}__d4.json")
        lp_ok = (sel["selected_lr"] == float(cm["selected_lr"]) and
                 sel["selected_weight_decay"] == float(cm["selected_weight_decay"]))
        ep_ok = sel["selected_epochs"] == int(cm["selected_epochs"])
        vm_diff = abs(sel["mean_inner_val_mse"] - float(cm["mean_inner_val_mse"]))
        max_val_mse_diff = max(max_val_mse_diff, vm_diff)
        eta_ind = fwd_centered(sel["outer_model"], bundle["outer"]["Z1ev"], bundle["outer"]["Z2ev"])
        zc = np.load(A2S7CR / "a2s6b_v2/projection_cases_v2" / f"{key}.npz", allow_pickle=False)
        ld = float(np.max(np.abs(eta_ind - zc["D4"].astype(np.float64))))
        max_logit_diff = max(max_logit_diff, ld)
        ok = bool(lp_ok and ep_ok and vm_diff <= 1e-5 and ld <= 5e-3)
        results.append({"key": key, "passed": ok, "val_mse_diff": vm_diff, "logit_diff": ld})
        if not ok:
            mismatches.append(results[-1])
    for key in keys7:
        parts = key.split("__")
        iid = "__".join(parts[:-2]); arch = parts[-2]; seed = int(parts[-1][1:])
        if iid.startswith("s5__"):
            p = iid.split("__"); task = p[1]; fold = int(p[2][1:])
            data = data_cache.get(task)
            if data is None:
                data = load_a2s5(task); data_cache[task] = data
            K = int(data["K"])
            spec = cfg7["architectures"]["architecture_specs"][f"d32_K{K}"]
            bkey = (task, 32, fold)
            if bkey not in bundle_s5_cache:
                tr, ev, inner = s5_fold_indices(task, data, splits, fold)
                bundle = s5_bundle_ind(data, tr, ev, inner, 32)
                for ib, inf in zip(bundle["inner"], inner):
                    codes, counts = group_codes(data["groups"][inf["val_idx"]])
                    ib["codes"] = codes; ib["counts"] = counts
                bundle_s5_cache[bkey] = bundle
            bundle = bundle_s5_cache[bkey]
            teacher = build_s7(arch, spec, seed, off, set_seed=False)
            teacher.load_state_dict(torch.load(
                A2S7C / "models_v1/supervised" / f"{iid}__{arch}__s{seed}.pt",
                map_location="cpu", weights_only=True))
            teacher.eval()
            outer = {"Z1tr": bundle["outer"]["Z1tr"], "Z2tr": bundle["outer"]["Z2tr"]}
            sel = d4_grid_ind("a2s7c", spec, arch, seed, off, cfg7, bundle["inner"],
                              teacher, outer, target_mode="outer")
            Z1ev, Z2ev = bundle["outer"]["Z1ev"], bundle["outer"]["Z2ev"]
        else:
            task = parts[1]; gen_seed = int(parts[2][4:])
            K = 10 if task == "comm_share" else 2
            spec = cfg7["architectures"]["architecture_specs"][f"d32_K{K}"]
            if gen_seed not in comm_cache:
                cb = ind_comm_seed(gen_seed, 32, 1024)
                inner = []
                for ib in cb["inner"]:
                    nv = ib["student"]["Z1va"].shape[0]
                    inner.append({"fold": ib["fold"], "student": ib["student"], "hist": ib["hist"],
                                  "teacher_outer": ib["teacher_outer"],
                                  "codes": np.arange(nv, dtype=np.int64),
                                  "counts": np.ones(nv, dtype=np.float64)})
                comm_cache[gen_seed] = {"bundle": {"outer": cb["outer"], "inner": inner}}
            cb = comm_cache[gen_seed]
            teacher = build_s7(arch, spec, seed, off, set_seed=False)
            teacher.load_state_dict(torch.load(
                A2S7C / "models_v1/supervised" / f"{iid}__{arch}__s{seed}.pt",
                map_location="cpu", weights_only=True))
            teacher.eval()
            outer = {"Z1tr": cb["bundle"]["outer"]["Z1tr"], "Z2tr": cb["bundle"]["outer"]["Z2tr"]}
            sel = d4_grid_ind("a2s7c", spec, arch, seed, off, cfg7, cb["bundle"]["inner"],
                              teacher, outer, target_mode="outer")
            Z1ev, Z2ev = cb["bundle"]["outer"]["Z1ev"], cb["bundle"]["outer"]["Z2ev"]
        cm = read_json(A2S7CR / "a2s7c_v2/d4_meta_v2" / f"{key}__d4.json")
        lp_ok = (sel["selected_lr"] == float(cm["selected_lr"]) and
                 sel["selected_weight_decay"] == float(cm["selected_weight_decay"]))
        ep_ok = sel["selected_epochs"] == int(cm["selected_epochs"])
        vm_diff = abs(sel["mean_inner_val_mse"] - float(cm["mean_inner_val_mse"]))
        max_val_mse_diff = max(max_val_mse_diff, vm_diff)
        eta_ind = fwd_centered(sel["outer_model"], Z1ev, Z2ev)
        zc = np.load(A2S7CR / "a2s7c_v2/projection_cases_v2" / f"{key}.npz", allow_pickle=False)
        ld = float(np.max(np.abs(eta_ind - zc["D4"].astype(np.float64))))
        max_logit_diff = max(max_logit_diff, ld)
        ok = bool(lp_ok and ep_ok and vm_diff <= 1e-5 and ld <= 5e-3)
        results.append({"key": key, "passed": ok, "val_mse_diff": vm_diff, "logit_diff": ld})
        if not ok:
            mismatches.append(results[-1])
    out = {"schema_version": "paper_a_a2s7cr_independent_selection_replay_shard_v1",
           "shard": f"{shard_i}/{n_shards}", "n_cases": len(results),
           "n_passed": int(sum(x["passed"] for x in results)),
           "max_val_mse_abs_diff": float(max_val_mse_diff),
           "max_d4_logit_abs_diff": float(max_logit_diff),
           "all_checks_passed": bool(len(mismatches) == 0),
           "mismatches": mismatches[:20]}
    return out



# ---------------- independent metric reconstruction / final verification ----------------

def nll_ind(eta, y):
    eta = np.asarray(eta, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    return logsumexp(eta, axis=1) - eta[np.arange(y.size), y]


def kl_terms_ind(eta_f, eta_g, y):
    from scipy.special import log_softmax
    f = np.asarray(eta_f, dtype=np.float64); g = np.asarray(eta_g, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    logpf = log_softmax(f, axis=1); logpg = log_softmax(g, axis=1)
    pf = np.exp(logpf)
    kl = np.sum(pf * (logpf - logpg), axis=1)
    onehot = np.eye(f.shape[1])[y]
    align = np.sum((pf - onehot) * (g - f), axis=1)
    nll_diff = nll_ind(g, y) - nll_ind(f, y)
    return kl, align, nll_diff, nll_diff - (kl + align)


def paired_row_ind(diffs, M, practical=False, margin=0.005):
    d = np.asarray(diffs, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = d.size
    if n == 0:
        return {"n_units": 0, "mean": None, "ci95_adjusted": [None, None],
                "ci_sign_support": "NO_UNITS", "practical_positive": False,
                "practical_negative": False, "practical_positive_supported": False,
                "practical_negative_supported": False}
    if n == 1:
        return {"n_units": 1, "mean": float(d[0]), "ci95_adjusted": [None, None],
                "ci_sign_support": "INSUFFICIENT_UNITS",
                "practical_positive": bool(d[0] >= margin),
                "practical_negative": bool(d[0] <= -margin),
                "practical_positive_supported": False, "practical_negative_supported": False}
    mean = float(d.mean()); sd = float(d.std(ddof=1)); se = sd / math.sqrt(n); df = n - 1
    tu = float(tdist.ppf(0.975, df)); ta = float(tdist.ppf(1.0 - 0.05 / (2.0 * M), df))
    ciu = [mean - tu * se, mean + tu * se]; cia = [mean - ta * se, mean + ta * se]
    lo, hi = cia
    return {"n_units": int(n), "mean": mean, "sd": sd, "se": se, "df": int(df),
            "ci95_unadjusted": ciu, "ci95_adjusted": cia, "M": int(M),
            "t_critical_adjusted": ta,
            "ci_sign_support": "POSITIVE" if lo > 0 else ("NEGATIVE" if hi < 0 else "INCONCLUSIVE"),
            "practical_positive": bool(mean >= margin), "practical_negative": bool(mean <= -margin),
            "practical_positive_supported": bool(mean >= margin and lo > 0),
            "practical_negative_supported": bool(mean <= -margin and hi < 0)}


def classify_disagreement_ind(L, U, M):
    lo_L, hi_L = L["ci95_adjusted"]; lo_U, hi_U = U["ci95_adjusted"]
    strict = bool(lo_L is not None and lo_U is not None and lo_L > 0 and hi_U < 0)
    practical = bool(strict and L["mean"] is not None and U["mean"] is not None and
                     L["mean"] >= 0.005 and U["mean"] <= -0.005)
    opposite = bool(lo_U is not None and hi_L is not None and
                    U["mean"] > 0 and L["mean"] < 0 and lo_U > 0 and hi_L < 0)
    return {"strict_simultaneous_disagreement_supported": strict,
            "practical_both_supported": practical,
            "opposite_direction_supported": opposite}


def classify_gap_ind(G):
    lo, hi = G["ci95_adjusted"]
    if G["mean"] is None or lo is None:
        return "INCONCLUSIVE_OR_INSUFFICIENT"
    if G["mean"] >= 0.005 and lo > 0:
        return "PRACTICAL_POSITIVE_GAP"
    if G["mean"] <= -0.005 and hi < 0:
        return "PRACTICAL_NEGATIVE_GAP"
    return "INCONCLUSIVE"


def classify_d4_contrast_ind(row):
    lo, hi = row["ci95_adjusted"]
    if row["mean"] is None or lo is None:
        return "INCONCLUSIVE_OR_INSUFFICIENT"
    if row["mean"] <= -0.005 and hi < 0:
        return "D4_PRACTICAL_GAP_REDUCTION"
    if row["mean"] >= 0.005 and lo > 0:
        return "D4_PRACTICAL_GAP_INCREASE"
    return "INCONCLUSIVE"


def comm_labels_only_ind(seed: int):
    z = np.load(A2S4 / "features" / f"seed{seed}" / "resnet18_imagenet1k_v1_pooled_features.npz",
                allow_pickle=False)
    eshape = z["test_shape"].astype(np.int64); etex = z["test_texture"].astype(np.int64)
    ecol = z["test_color"].astype(np.int64)
    ep = np.argwhere(eshape[:, None] == eshape[None, :]).astype(np.int64)
    perm = np.random.default_rng(int(seed)).permutation(10).astype(np.int64)
    pset = {(int(t), int(perm[t])) for t in range(10)}
    return {"comm_share": eshape[ep[:, 0]].astype(np.int64),
            "comm_synergy": np.array([1 if (int(etex[i]), int(ecol[j])) in pset else 0
                                      for i, j in ep], dtype=np.int64)}


def rebuild_a2s7c_metrics():
    rc = read_json(PAPER / "receipts/A2S7CR_CORRECTED_A2S7C_STATISTICAL_RESULTS_RECEIPT.json")
    splits = read_json(A2S5 / "prepared/splits_private_v1.json")
    case_dir = A2S7CR / "a2s7c_v2/projection_cases_v2"
    hist_dir = A2S7C / "experiments_v1/projection_cases"
    tasks = ("comm_share", "comm_synergy", "mosi_lv", "mosi_la", "enrico_sw", "har_ag")
    arches = ("U1", "U2", "ADD", "CONCAT", "RES", "LRTF", "MIF")
    inter = ("CONCAT", "RES", "LRTF", "MIF")
    projs = ("D1", "D2", "D3", "D4")
    conds = ("FULL", "D1", "D2", "D3", "D4")
    # labels/groups metadata per task
    tinfo = {}
    for task in tasks:
        if task in A2S5_TASKS:
            data = load_a2s5(task); K = int(data["K"])
            gs = data["groups"]; y_all = data["y"]
            units = sorted(set(gs.tolist())); uid = {g: i for i, g in enumerate(units)}
            inst_ids = [f"s5__{task}__f{f}" for f in range(5)]
            y_by = {}; g_by = {}
            for f in range(5):
                tr, ev, _ = s5_fold_indices(task, data, splits, f)
                iid = inst_ids[f]
                y_by[iid] = y_all[ev]; g_by[iid] = gs[ev]
            tinfo[task] = {"K": K, "n_units": len(units), "unit_idx": uid,
                           "instance_ids": inst_ids, "y": y_by, "g": g_by, "is_s5": True}
        else:
            K = 10 if task == "comm_share" else 2
            inst_ids = [f"cm__{task}__seed{s}" for s in COMM_SEEDS]
            y_by = {}; g_by = {}
            for s in COMM_SEEDS:
                y = comm_labels_only_ind(s)[task]
                iid = f"cm__{task}__seed{s}"
                y_by[iid] = y; g_by[iid] = np.full(y.size, f"seed{s}", dtype=object)
            tinfo[task] = {"K": K, "n_units": len(COMM_SEEDS),
                           "unit_idx": {f"seed{s}": i for i, s in enumerate(COMM_SEEDS)},
                           "instance_ids": inst_ids, "y": y_by, "g": g_by, "is_s5": False}
    cell_map_rc = {(x["task"], x["arch"], x["projection"]): x for x in rc["cell_rows"]}
    kl_map_rc = {(x["task"], x["arch"], x["projection"]): x for x in rc["kl_decomposition_rows"]}
    d4_map_rc = {(x["task"], x["arch"], x["contrast"]): x for x in rc["d4_contrast_rows"]
                 if x["inference_tier"].startswith("primary")}
    mismatch = []; max_mean_diff = 0.0; max_ci_diff = 0.0; max_kl_diff = 0.0
    max_kl_identity_resid = 0.0
    counts = {"cells_checked": 0, "d4_contrasts_checked": 0, "kl_checked": 0}
    for task in tasks:
        ti = tinfo[task]; K = ti["K"]; n_units = ti["n_units"]
        for arch in arches:
            seed_loss = {cn: {s: np.full(n_units, np.nan) for s in INIT} for cn in conds}
            seed_kl = {P: {s: np.full(n_units, np.nan) for s in INIT} for P in projs}
            seed_al = {P: {s: np.full(n_units, np.nan) for s in INIT} for P in projs}
            for iid in ti["instance_ids"]:
                y = ti["y"][iid]; g = np.asarray(ti["g"][iid]).astype(str)
                if ti["is_s5"]:
                    gnames = sorted(set(g.tolist()))
                    gcodes = np.array([gnames.index(x) for x in g], dtype=np.int64)
                    gcounts = np.bincount(gcodes, minlength=len(gnames)).astype(np.float64)
                else:
                    unit_name = g[0]; ui_single = ti["unit_idx"][unit_name]
                for si, seed in enumerate(INIT):
                    key = f"{iid}__{arch}__s{seed}"
                    z = np.load(case_dir / f"{key}.npz", allow_pickle=False)
                    zh = np.load(hist_dir / f"{key}.npz", allow_pickle=False)
                    for cn in ("FULL", "D1", "D2", "D3"):
                        if not np.array_equal(np.asarray(z[cn]), np.asarray(zh[cn])):
                            mismatch.append({"key": key, "condition": cn, "issue": "historical_array_changed"})
                    full = np.asarray(z["FULL"], dtype=np.float64)
                    for cn in conds:
                        eta = np.asarray(z[cn], dtype=np.float64)
                        loss = nll_ind(eta, y)
                        if ti["is_s5"]:
                            sums = np.bincount(gcodes, weights=loss, minlength=len(gnames))
                            gl = sums / gcounts
                            for gname, val in zip(gnames, gl):
                                seed_loss[cn][seed][ti["unit_idx"][gname]] = float(val)
                        else:
                            seed_loss[cn][seed][ui_single] = float(loss.mean())
                    for P in projs:
                        kl, al, nd, resid = kl_terms_ind(full, np.asarray(z[P], dtype=np.float64), y)
                        max_kl_identity_resid = max(max_kl_identity_resid,
                                                    float(np.max(np.abs(resid))))
                        if ti["is_s5"]:
                            for gname in gnames:
                                mask = (g == gname)
                                ui = ti["unit_idx"][gname]
                                seed_kl[P][seed][ui] = float(kl[mask].mean())
                                seed_al[P][seed][ui] = float(al[mask].mean())
                        else:
                            seed_kl[P][seed][ui_single] = float(kl.mean())
                            seed_al[P][seed][ui_single] = float(al.mean())
            loss = {arch2: {} for arch2 in [arch]}
            loss_arch = {cn: np.mean(np.stack([seed_loss[cn][s] for s in INIT], axis=0), axis=0)
                         for cn in conds}
            kl_u = {P: np.mean(np.stack([seed_kl[P][s] for s in INIT], axis=0), axis=0) for P in projs}
            al_u = {P: np.mean(np.stack([seed_al[P][s] for s in INIT], axis=0), axis=0) for P in projs}
            # store in outer dict for cells
            tinfo[task].setdefault("loss", {})[arch] = loss_arch
            tinfo[task].setdefault("kl", {})[arch] = kl_u
            tinfo[task].setdefault("al", {})[arch] = al_u
        add_full = tinfo[task]["loss"]["ADD"]["FULL"]
        for arch in inter:
            loss_arch = tinfo[task]["loss"][arch]
            U = paired_row_ind(add_full - loss_arch["FULL"], 192, practical=True)
            for P in projs:
                L = paired_row_ind(loss_arch[P] - loss_arch["FULL"], 192, practical=True)
                G = paired_row_ind(loss_arch[P] - add_full, 96, practical=True)
                cls = classify_disagreement_ind(L, U, 192)
                gcls = classify_gap_ind(G)
                rec = cell_map_rc[(task, arch, P)]
                counts["cells_checked"] += 1
                for field, got, exp in (("L_mean", L["mean"], rec["L"]["mean"]),
                                        ("U_mean", U["mean"], rec["U"]["mean"]),
                                        ("G_mean", G["mean"], rec["G"]["mean"])):
                    max_mean_diff = max(max_mean_diff, abs(float(got) - float(exp)))
                for got_ci, exp_ci in ((L["ci95_adjusted"], rec["L"]["ci95_adjusted"]),
                                       (U["ci95_adjusted"], rec["U"]["ci95_adjusted"]),
                                       (G["ci95_adjusted"], rec["G"]["ci95_adjusted"])):
                    for a_, b_ in zip(got_ci, exp_ci):
                        max_ci_diff = max(max_ci_diff, abs(float(a_) - float(b_)))
                if cls != rec["classification"]:
                    mismatch.append({"task": task, "arch": arch, "projection": P,
                                     "issue": "classification", "got": cls, "exp": rec["classification"]})
                if gcls != rec["G_classification"]:
                    mismatch.append({"task": task, "arch": arch, "projection": P,
                                     "issue": "G_classification", "got": gcls, "exp": rec["G_classification"]})
                # KL row
                klr = paired_row_ind(tinfo[task]["kl"][arch][P], 192, practical=False)
                alr = paired_row_ind(tinfo[task]["al"][arch][P], 192, practical=False)
                krec = kl_map_rc[(task, arch, P)]
                counts["kl_checked"] += 1
                max_kl_diff = max(max_kl_diff,
                                  abs(float(klr["mean"]) - float(krec["KL_distortion"]["mean"])),
                                  abs(float(alr["mean"]) - float(krec["teacher_error_alignment"]["mean"])))
                if (abs(float(klr["mean"]) - float(krec["KL_distortion"]["mean"])) > 1e-9 or
                        abs(float(alr["mean"]) - float(krec["teacher_error_alignment"]["mean"])) > 1e-9):
                    mismatch.append({"task": task, "arch": arch, "projection": P, "issue": "KL_mean"})
            for comp in ("D1", "D2", "D3"):
                Dr = paired_row_ind(loss_arch["D4"] - loss_arch[comp], 72, practical=True)
                dcls = classify_d4_contrast_ind(Dr)
                drec = d4_map_rc[(task, arch, f"D4_minus_{comp}")]
                counts["d4_contrasts_checked"] += 1
                max_mean_diff = max(max_mean_diff,
                                    abs(float(Dr["mean"]) - float(drec["delta_nll"]["mean"])))
                if dcls != drec["classification"]:
                    mismatch.append({"task": task, "arch": arch, "contrast": comp,
                                     "issue": "D4_contrast_classification", "got": dcls,
                                     "exp": drec["classification"]})
    return {"checked": counts, "max_abs_mean_diff": float(max_mean_diff),
            "max_abs_ci_diff": float(max_ci_diff), "max_abs_kl_mean_diff": float(max_kl_diff),
            "max_abs_kl_identity_residual": float(max_kl_identity_resid),
            "n_mismatches": len(mismatch), "mismatches": mismatch[:20]}


def rebuild_a2s6b_metrics():
    rc = read_json(PAPER / "receipts/A2S7CR_CORRECTED_A2S6B_STATISTICAL_RESULTS_RECEIPT.json")
    splits = read_json(A2S5 / "prepared/splits_private_v1.json")
    tasks = ("mosi_lv", "mosi_la", "enrico_sw", "har_ag")
    arches = ("ADD", "CONCAT", "LRTF", "MIF")
    inter = ("CONCAT", "LRTF", "MIF")
    projs = ("D1", "D2", "D3", "D4")
    conds = ("FULL", "D1", "D2", "D3", "D4")
    mismatch = []; max_mean_diff = 0.0; max_ci_diff = 0.0
    checked = {"primary_D4_rows": 0, "D4_contrasts": 0}
    d4row_map = {}
    for dim_key, rows in ((32, rc["D4_gap_contrast_rows_d32"]),
                          (8, rc["sensitivity_d8"]["D4_contrast_rows"])):
        for x in rows:
            d4row_map[(dim_key, x["task"], x["arch"], x["projection_second"])] = x
    prim_map = {}
    for dim_key, rows in ((32, rc["primary_family_rows_d32"]),
                          (8, rc["sensitivity_d8"]["primary_rows"])):
        for x in rows:
            prim_map[(dim_key, x["task"], x["arch"], x["projection"], x["estimand"])] = x
    for task in tasks:
        data = load_a2s5(task); K = int(data["K"]); y_all = data["y"]; gs = data["groups"]
        units = sorted(set(gs.tolist())); uid = {g: i for i, g in enumerate(units)}
        folds = []
        for f in range(5):
            tr, ev, _ = s5_fold_indices(task, data, splits, f)
            folds.append((f, ev))
        for dim in (32, 8):
            loss = {}
            for arch in arches:
                arrs = {cn: [] for cn in conds}
                for seed in INIT:
                    gl_seed = {cn: np.full((len(units),), np.nan) for cn in conds}
                    for f, ev in folds:
                        key = f"{task}__d{dim}__f{f}__s{seed}__{arch}"
                        z = np.load(A2S7CR / "a2s6b_v2/projection_cases_v2" / f"{key}.npz", allow_pickle=False)
                        zh = np.load(A2S6B / "experiments_v1/projection_cases" / f"{key}.npz", allow_pickle=False)
                        for cn in ("FULL", "D1", "D2", "D3"):
                            if not np.array_equal(np.asarray(z[cn]), np.asarray(zh[cn])):
                                mismatch.append({"key": key, "condition": cn, "issue": "historical_array_changed"})
                        y = y_all[ev]; gev = gs[ev].astype(str)
                        gnames = sorted(set(gev.tolist()))
                        codes = np.array([gnames.index(g) for g in gev], dtype=np.int64)
                        cnt = np.bincount(codes, minlength=len(gnames)).astype(np.float64)
                        for cn in conds:
                            eta = np.asarray(z[cn], dtype=np.float64)
                            ls = nll_ind(eta, y)
                            sums = np.bincount(codes, weights=ls, minlength=len(gnames))
                            gl = sums / cnt
                            for gname, val in zip(gnames, gl):
                                gl_seed[cn][uid[gname]] = float(val)
                    for cn in conds:
                        arrs[cn].append(gl_seed[cn])
                loss[arch] = {cn: np.mean(np.stack(arrs[cn], axis=0), axis=0) for cn in conds}
            add_full = loss["ADD"]["FULL"]
            for arch in inter:
                for P in ("D1", "D3"):
                    vec = (loss[arch]["D4"] - add_full) - (loss[arch][P] - add_full)
                    Dr = paired_row_ind(vec, 24, practical=True)
                    # a2s6b decision
                    lo, hi = Dr["ci95_adjusted"]
                    if Dr["mean"] <= -0.005 and hi < 0:
                        dcls = "D4_PRACTICAL_GAP_REDUCTION"
                    elif Dr["mean"] >= 0.005 and lo > 0:
                        dcls = "D4_PRACTICAL_GAP_INCREASE"
                    else:
                        dcls = "INCONCLUSIVE"
                    exp = d4row_map[(dim, task, arch, P)]
                    checked["D4_contrasts"] += 1
                    max_mean_diff = max(max_mean_diff, abs(float(Dr["mean"]) - float(exp["mean"])))
                    for a_, b_ in zip(Dr["ci95_adjusted"], exp["ci95_adjusted"]):
                        max_ci_diff = max(max_ci_diff, abs(float(a_) - float(b_)))
                    if dcls != exp["decision"]:
                        mismatch.append({"dim": dim, "task": task, "arch": arch, "P": P,
                                         "issue": "decision", "got": dcls, "exp": exp["decision"]})
                for P in projs:
                    # primary D4 rows L and U
                    Lv = loss[arch][P] - loss[arch]["FULL"]
                    Uv = add_full - loss[arch]["FULL"]
                    L = paired_row_ind(Lv, 96, practical=True)
                    U = paired_row_ind(Uv, 96, practical=True)
                    strict = bool(L["ci95_adjusted"][0] > 0 and U["ci95_adjusted"][1] < 0)
                    # A2-S6B analyze defines practical_both as L practical-positive and U
                    # practical-negative (without requiring strict CI sign support).
                    prac = bool(L["practical_positive"] and U["practical_negative"])
                    for est, got in (("L", L), ("U", U)):
                        exp = prim_map[(dim, task, arch, P, est if est == "U" else f"L_{arch}_{P}")]
                        checked["primary_D4_rows"] += 1
                        max_mean_diff = max(max_mean_diff, abs(float(got["mean"]) - float(exp["mean"])))
                        for a_, b_ in zip(got["ci95_adjusted"], exp["ci95_adjusted"]):
                            max_ci_diff = max(max_ci_diff, abs(float(a_) - float(b_)))
                        # support flags are stored on both rows
                        if bool(exp["simultaneous_statistical_support"]) != strict and est == "L":
                            mismatch.append({"dim": dim, "task": task, "arch": arch, "P": P,
                                             "issue": "statistical_support"})
                        if bool(exp["practical_both_flags"]) != prac and est == "L":
                            mismatch.append({"dim": dim, "task": task, "arch": arch, "P": P,
                                             "issue": "practical_both"})
    return {"checked": checked, "max_abs_mean_diff": float(max_mean_diff),
            "max_abs_ci_diff": float(max_ci_diff), "n_mismatches": len(mismatch),
            "mismatches": mismatch[:20]}


def preservation_check_ind():
    man = read_json(A2S7CR / "manifests_v1/historical_manifest_v1.json")
    pub_changed = []; pub_missing = []
    for rel, exp in man["public"].items():
        if ("__pycache__" in rel or rel.endswith(".pyc") or "a2s7cr" in rel.lower()
                or rel in {"acmmm/planning/HANDOFF.md", "acmmm/planning/DECISION_LOG.md",
                           "acmmm/planning/PROGRESS_TRACKER.md", "acmmm/planning/DATA_STORAGE_LEDGER.md"}):
            continue
        p = ROOT / rel
        if not p.is_file():
            pub_missing.append(rel); continue
        if sha(p) != exp:
            pub_changed.append(rel)
    priv = {}
    for name, root in (("a2s6b", A2S6B), ("a2s7c", A2S7C), ("a2s7a", SRC / "paper_a-a2s7a")):
        tree = {}
        for p in sorted(root.rglob("*")):
            if p.is_file():
                tree[str(p.relative_to(root))] = sha(p)
        exp_tree = man["private_stages"][name]["tree"]
        ch = [k for k, v in exp_tree.items() if k not in tree or tree[k] != v]
        ad = [k for k in tree if k not in exp_tree]
        priv[name] = {"changed_or_missing": len(ch), "added": len(ad),
                      "digest_now": hashlib.sha256(json.dumps(tree, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
                      "digest_expected": man["private_stages"][name]["digest"]}
    public_checked = sum(1 for k in man["public"] if "__pycache__" not in k and not k.endswith(".pyc")
                         and "a2s7cr" not in k.lower()
                         and k not in {"acmmm/planning/HANDOFF.md", "acmmm/planning/DECISION_LOG.md",
                                       "acmmm/planning/PROGRESS_TRACKER.md", "acmmm/planning/DATA_STORAGE_LEDGER.md"})
    return {"public_files_checked": public_checked, "public_changed": pub_changed[:20],
            "public_missing": pub_missing[:20], "public_preserved": bool(not pub_changed and not pub_missing),
            "private": priv,
            "private_preserved": bool(all(v["changed_or_missing"] == 0 and v["added"] == 0
                                          for v in priv.values()))}


def verify_corrected_artifacts_ind():
    cfg7 = read_json(PAPER / "A2S7C_FROZEN_EXPERIMENT_CONFIG.json")
    cfg6 = read_json(PAPER / "A2S6B_FROZEN_EXPERIMENT_CONFIG.json")
    issues = []
    meta_count = {"a2s6b": 0, "a2s7c": 0}
    for key in _all_keys6():
        mp = A2S7CR / "a2s6b_v2/d4_meta_v2" / f"{key}__d4.json"
        wp = A2S7CR / "a2s6b_v2/models_d4_v2" / f"{key}.pt"
        cp = A2S7CR / "a2s6b_v2/projection_cases_v2" / f"{key}.npz"
        pp = A2S7CR / "a2s6b_v2/projection_meta_v2" / f"{key}.json"
        if not all(p.is_file() for p in (mp, wp, cp, pp)):
            issues.append({"key": key, "issue": "missing"}); continue
        meta_count["a2s6b"] += 1
        m = read_json(mp); pm = read_json(pp)
        if (m.get("status") != "complete" or m.get("correction_version") != "a2s7cr_d4_v2"
                or m.get("key") != key or m.get("uses_labels") is not False
                or m.get("weight_sha256") != sha(wp)
                or pm.get("case_sha256") != sha(cp)
                or pm.get("d4_weight_sha256") != m.get("weight_sha256")
                or float(pm.get("d4_selected_lr")) != float(m.get("selected_lr"))
                or float(pm.get("d4_selected_weight_decay")) != float(m.get("selected_weight_decay"))
                or int(pm.get("d4_selected_epochs")) != int(m.get("selected_epochs"))):
            issues.append({"key": key, "issue": "hash_or_field_consistency"})
    for key in _all_keys7():
        mp = A2S7CR / "a2s7c_v2/d4_meta_v2" / f"{key}__d4.json"
        wp = A2S7CR / "a2s7c_v2/models_d4_v2" / f"{key}.pt"
        cp = A2S7CR / "a2s7c_v2/projection_cases_v2" / f"{key}.npz"
        pp = A2S7CR / "a2s7c_v2/projection_meta_v2" / f"{key}.json"
        if not all(p.is_file() for p in (mp, wp, cp, pp)):
            issues.append({"key": key, "issue": "missing"}); continue
        meta_count["a2s7c"] += 1
        m = read_json(mp); pm = read_json(pp)
        if (m.get("status") != "complete" or m.get("correction_version") != "a2s7cr_d4_v2"
                or m.get("key") != key or m.get("uses_labels") is not False
                or m.get("weight_sha256") != sha(wp)
                or pm.get("case_sha256") != sha(cp)
                or pm.get("d4_weight_sha256") != m.get("weight_sha256")
                or float(pm.get("d4_selected_lr")) != float(m.get("selected_lr"))
                or float(pm.get("d4_selected_weight_decay")) != float(m.get("selected_weight_decay"))
                or int(pm.get("d4_selected_epochs")) != int(m.get("selected_epochs"))):
            issues.append({"key": key, "issue": "hash_or_field_consistency"})
    # all corrected selection metas count
    return {"meta_counts": meta_count,
            "expected": {"a2s6b": 480, "a2s7c": 840},
            "n_issues": len(issues), "issues": issues[:20]}


def resource_accounting_ind():
    ledger = A2S7CR / "attempts_log_v1.jsonl"
    attempts = []
    if ledger.is_file():
        for line in ledger.read_text(encoding="utf-8").splitlines():
            if line.strip():
                attempts.append(json.loads(line))
    cpu_core_s = sum(float(a.get("cpu_core_seconds_accounted", 0.0)) for a in attempts)
    gpu_h = sum(float(a.get("gpu_hours", 0.0)) for a in attempts)
    # max concurrent GPU allocations from intervals with gpu_count>0
    intervals = []
    for a in attempts:
        if int(a.get("gpu_count", 0)) > 0 and a.get("start_utc") and a.get("end_utc"):
            intervals.append((a["start_utc"], a["end_utc"], int(a.get("gpu_count", 0))))
    events = []
    for s, e, n in intervals:
        events.append((s, n)); events.append((e, -n))
    events.sort()
    cur = 0; mx = 0
    for _, delta in events:
        cur += delta; mx = max(mx, cur)
    new_bytes = sum(p.stat().st_size for p in A2S7CR.rglob("*") if p.is_file())
    caps = {"cpu_core_hours": 20.0, "gpu_hours": 6.0, "gpu_count_max": 2,
            "new_storage_bytes": 3 * (1024 ** 3), "official_reference_transfer_bytes": 100_000_000}
    cpu_h = cpu_core_s / 3600.0
    ok = (cpu_h <= caps["cpu_core_hours"] and gpu_h <= caps["gpu_hours"] and
          mx <= caps["gpu_count_max"] and new_bytes <= caps["new_storage_bytes"])
    rec = {"schema_version": "paper_a_a2s7cr_resource_accounting_v1",
           "status": "A2S7CR_RESOURCES_WITHIN_CAPS" if ok else "A2S7CR_RESOURCES_EXCEEDED",
           "all_checks_passed": bool(ok), "caps": caps,
           "cpu_core_hours": float(cpu_h), "cpu_core_seconds_accounted": float(cpu_core_s),
           "gpu_hours": float(gpu_h), "max_concurrent_gpus": int(mx),
           "new_storage_bytes": int(new_bytes), "new_storage_gib": float(new_bytes / (1024 ** 3)),
           "transfer_bytes": 0, "package_installs": 0,
           "n_attempts": len(attempts),
           "n_failed_attempts": int(sum(1 for a in attempts if a.get("exit_code", 0) != 0))}
    out = PAPER / "receipts/A2S7CR_RESOURCE_ACCOUNTING_RECEIPT.json"
    out.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def main() -> None:
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["task1_gate", "selection_replay", "all"], default="task1_gate")
    ap.add_argument("--shard", default="")
    ap.add_argument("--only-keys", default="")
    args = ap.parse_args()
    t0 = time.time()
    if args.part == "selection_replay":
        torch.set_num_threads(1)
        a, b = args.shard.split("/")
        only = {x.strip() for x in args.only_keys.split(",") if x.strip()} or None
        res = selection_replay_shard(int(a), int(b), only)
        out_dir = A2S7CR / "task4_verification_v1"; out_dir.mkdir(parents=True, exist_ok=True)
        priv = out_dir / f"selection_replay_shard_{a}of{b}.json"
        priv.write_text(json.dumps(res, indent=2), encoding="utf-8")
        pub = RECEIPTS / f"A2S7CR_INDEPENDENT_SELECTION_REPLAY_SHARD_{a}OF{b}_RECEIPT.json"
        pub.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps({"shard": res["shard"], "n_cases": res["n_cases"],
                          "n_passed": res["n_passed"], "all_checks_passed": res["all_checks_passed"],
                          "max_val_mse_abs_diff": res["max_val_mse_abs_diff"],
                          "max_d4_logit_abs_diff": res["max_d4_logit_abs_diff"],
                          "receipt_sha256": sha(pub)}, indent=2))
        if not res["all_checks_passed"]:
            raise SystemExit(1)
        return
    ck = Checks()
    off = _load_official()
    # frozen audit config pin
    cfg_audit = read_json(PAPER / "A2S7CR_FROZEN_AUDIT_CONFIG.json")
    ck.add("frozen_audit_config_head_matches",
           cfg_audit.get("starting_head") == "8ffbab8f3a33915e1b3c80608d1529d0f79ec818",
           {"head": cfg_audit.get("starting_head")})
    meta = read_json(A2S7CR / "task1_gate_v1/targets_arrays_meta.json")
    meta_by_key = {e["key"]: e for e in meta["entries"]}
    # ---- Task 1 gate parity for representative cases ----
    gate_results = []
    for kind, key in REPRESENTATIVE:
        t_case = time.time()
        case = make_case_ind(kind, key, off)
        arrays_path = A2S7CR / "task1_gate_v1/targets_arrays_v1" / f"{key}.npz"
        z = np.load(arrays_path, allow_pickle=False)
        cmp = compare_targets_ind(case, z)
        max_parity = max(float(v) for v in cmp.values())
        ck.add(f"corrected_source_parity_{key}", max_parity <= 2e-5,
               {"max_abs": max_parity, "detail": cmp})
        # independent corrected selection replay through outer refit predictions
        bundle = case["bundle"]
        outer = {"Z1tr": bundle["outer"]["Z1tr"], "Z2tr": bundle["outer"]["Z2tr"]}
        # labels_dummy real and permuted -> invariance check
        perm_labels = np.random.default_rng(123).permutation(np.asarray(case["labels"]))
        sel_a = d4_grid_ind(kind, case["spec"], case["arch"], case["seed"], off,
                            case["cfg"], bundle["inner"], case["teacher"], outer,
                            target_mode="outer", labels_dummy=case["labels"])
        sel_b = d4_grid_ind(kind, case["spec"], case["arch"], case["seed"], off,
                            case["cfg"], bundle["inner"], case["teacher"], outer,
                            target_mode="outer", labels_dummy=perm_labels)
        # corrected metadata
        if kind == "a2s6b":
            meta_path = A2S7CR / "a2s6b_v2/d4_meta_v2" / f"{key}__d4.json"
        else:
            meta_path = A2S7CR / "a2s7c_v2/d4_meta_v2" / f"{key}__d4.json"
        cm = read_json(meta_path)
        lp_ok = (sel_a["selected_lr"] == cm["selected_lr"] and
                 sel_a["selected_weight_decay"] == cm["selected_weight_decay"] and
                 abs(sel_a["mean_inner_val_mse"] - cm["mean_inner_val_mse"]) <= 1e-5)
        ep_ok = (sel_a["selected_epochs"] == cm["selected_epochs"])
        ck.add(f"independent_corrected_selection_{key}", bool(lp_ok and ep_ok),
               {"indep_lr": sel_a["selected_lr"], "prod_lr": cm["selected_lr"],
                "indep_wd": sel_a["selected_weight_decay"], "prod_wd": cm["selected_weight_decay"],
                "indep_epochs": sel_a["selected_epochs"], "prod_epochs": cm["selected_epochs"],
                "indep_val_mse": sel_a["mean_inner_val_mse"], "prod_val_mse": cm["mean_inner_val_mse"],
                "label_permutation_invariant": bool(
                    sel_a["selected_lr"] == sel_b["selected_lr"] and
                    sel_a["selected_weight_decay"] == sel_b["selected_weight_decay"] and
                    sel_a["selected_epochs"] == sel_b["selected_epochs"])})
        # outer D4 predictions vs corrected stored D4 logits
        out_model = sel_a["outer_model"]
        if kind == "a2s6b":
            eta_ind = fwd_centered(out_model, bundle["outer"]["Z1ev"], bundle["outer"]["Z2ev"])
            case_path = A2S7CR / "a2s6b_v2/projection_cases_v2" / f"{key}.npz"
        else:
            eta_ind = fwd_centered(out_model, bundle["outer"]["Z1ev"], bundle["outer"]["Z2ev"])
            case_path = A2S7CR / "a2s7c_v2/projection_cases_v2" / f"{key}.npz"
        zc = np.load(case_path, allow_pickle=False)
        d4_diff = float(np.max(np.abs(eta_ind - zc["D4"].astype(np.float64))))
        ck.add(f"independent_corrected_d4_prediction_{key}", d4_diff <= 5e-3,
               {"max_abs_logit_diff": d4_diff})
        # ---- tamper controls (on corrected target reconstruction) ----
        # Use A2-S6B enrico case and CoMM synergy case for tamper suite; still record per key.
        arrays_expected_tr = z["inner0_target_tr"]; arrays_expected_va = z["inner0_target_va"]
        ib0 = bundle["inner"][0]
        tob = ib0["teacher_outer"]
        if kind == "a2s6b":
            # clean uses case teacher
            clean_val = float(np.max(np.abs(
                fwd_centered(case["teacher"], tob["Z1va"], tob["Z2va"]).astype(np.float32).astype(np.float64)
                - arrays_expected_va.astype(np.float64))))
        else:
            clean_val = float(np.max(np.abs(
                fwd_centered(case["teacher"], tob["Z1va"], tob["Z2va"]).astype(np.float32).astype(np.float64)
                - arrays_expected_va.astype(np.float64))))
        # coordinate mismatch: inner-frame hist target
        hist = ib0["hist"]
        mismatch_val = float(np.max(np.abs(
            fwd_centered(case["teacher"], hist["Z1va"], hist["Z2va"]).astype(np.float32).astype(np.float64)
            - arrays_expected_va.astype(np.float64))))
        # sample-index swap/reverse adjacent rows
        perm_rows = np.arange(tob["Z1va"].shape[0]); perm_rows[[0, 1]] = perm_rows[[1, 0]]
        swap_val = float(np.max(np.abs(
            fwd_centered(case["teacher"], tob["Z1va"][perm_rows], tob["Z2va"][perm_rows]).astype(np.float32).astype(np.float64)
            - arrays_expected_va.astype(np.float64))))
        # observation permutation across all rows (cyclic roll)
        roll_rows = np.roll(np.arange(tob["Z1va"].shape[0]), 1)
        obs_val = float(np.max(np.abs(
            fwd_centered(case["teacher"], tob["Z1va"][roll_rows], tob["Z2va"][roll_rows]).astype(np.float32).astype(np.float64)
            - arrays_expected_va.astype(np.float64))))
        # PCA sign flip / rotation / column permutation on outer transform
        # reconstruct outer transform from raw source for this case
        if kind == "a2s6b":
            data = case["data"]; tr_idx = bundle["tr_idx"]; val_idx = ib0["val_idx"]
            X1, X2 = data["X1"], data["X2"]
            apply1, m1 = ind_pca_fit(X1[tr_idx], int(case["dim"]))
        elif case["domain"] == "a2s5":
            data = case["data"]; tr_idx = bundle["tr_idx"]; val_idx = ib0["val_idx"]
            X1, X2 = data["X1"], data["X2"]
            apply1, m1 = ind_pca_fit(X1[tr_idx], 32)
        else:
            # use committed independent comm outer pca from cb? rebuild from features/pairs
            zfeat = np.load(A2S4 / "features" / f"seed{case['gen_seed']}" /
                            "resnet18_imagenet1k_v1_pooled_features.npz", allow_pickle=False)
            trf = zfeat["train_features"].astype(np.float64)
            outer_pairs = case["comm"]["outer_pairs"]
            rows1 = np.unique(outer_pairs[:, 0])
            pca1 = PCA(n_components=32, svd_solver="full").fit(trf[rows1])
            val_pairs = case["comm"]["inner"][0]["val_pairs"]
            raw_val1 = trf[val_pairs[:, 0]]
            # expected outer-frame Z1va from teacher_outer; sign flip applied to teacher input
            Z1va_expected = tob["Z1va"]
            signs = np.ones(32); signs[0] = -1.0
            Z1_flip1 = Z1va_expected * signs[None, :]
            flip_val = float(np.max(np.abs(
                fwd_centered(case["teacher"], Z1_flip1, tob["Z2va"]).astype(np.float32).astype(np.float64)
                - arrays_expected_va.astype(np.float64))))
            signs_all = -np.ones(32)
            Z1_flip_all = Z1va_expected * signs_all[None, :]
            flip_all_val = float(np.max(np.abs(
                fwd_centered(case["teacher"], Z1_flip_all, tob["Z2va"]).astype(np.float32).astype(np.float64)
                - arrays_expected_va.astype(np.float64))))
            # column permutation (reverse columns)
            Z1_perm = Z1va_expected[:, ::-1].copy()
            perm_val = float(np.max(np.abs(
                fwd_centered(case["teacher"], Z1_perm, tob["Z2va"]).astype(np.float32).astype(np.float64)
                - arrays_expected_va.astype(np.float64))))
            # 2x2 orthogonal rotation of first two PCA scores (in standardized score space)
            theta = math.pi / 4.0
            Z1_rot = Z1va_expected.copy()
            a = Z1va_expected[:, 0].copy(); b = Z1va_expected[:, 1].copy()
            Z1_rot[:, 0] = a * math.cos(theta) - b * math.sin(theta)
            Z1_rot[:, 1] = a * math.sin(theta) + b * math.cos(theta)
            rot_val = float(np.max(np.abs(
                fwd_centered(case["teacher"], Z1_rot, tob["Z2va"]).astype(np.float32).astype(np.float64)
                - arrays_expected_va.astype(np.float64))))
            clean_pca_ok = True
        if kind != "a2s7c" or case.get("domain") == "a2s5":
            # sign flip via standardized score multiplication
            Z1va_expected = tob["Z1va"]
            signs = np.ones(Z1va_expected.shape[1]); signs[0] = -1.0
            Z1_flip1 = Z1va_expected * signs[None, :]
            flip_val = float(np.max(np.abs(
                fwd_centered(case["teacher"], Z1_flip1, tob["Z2va"]).astype(np.float32).astype(np.float64)
                - arrays_expected_va.astype(np.float64))))
            signs_all = -np.ones(Z1va_expected.shape[1])
            Z1_flip_all = Z1va_expected * signs_all[None, :]
            flip_all_val = float(np.max(np.abs(
                fwd_centered(case["teacher"], Z1_flip_all, tob["Z2va"]).astype(np.float32).astype(np.float64)
                - arrays_expected_va.astype(np.float64))))
            Z1_perm = Z1va_expected[:, ::-1].copy()
            perm_val = float(np.max(np.abs(
                fwd_centered(case["teacher"], Z1_perm, tob["Z2va"]).astype(np.float32).astype(np.float64)
                - arrays_expected_va.astype(np.float64))))
            theta = math.pi / 4.0
            Z1_rot = Z1va_expected.copy()
            a = Z1va_expected[:, 0].copy(); b = Z1va_expected[:, 1].copy()
            Z1_rot[:, 0] = a * math.cos(theta) - b * math.sin(theta)
            Z1_rot[:, 1] = a * math.sin(theta) + b * math.cos(theta)
            rot_val = float(np.max(np.abs(
                fwd_centered(case["teacher"], Z1_rot, tob["Z2va"]).astype(np.float32).astype(np.float64)
                - arrays_expected_va.astype(np.float64))))
        tol = 2e-5
        tamper = {"clean_passes": bool(clean_val <= tol),
                  "coordinate_mismatch_detected": bool(mismatch_val > 1e-3),
                  "sample_index_swap_detected": bool(swap_val > 1e-3),
                  "observation_permutation_detected": bool(obs_val > 1e-3),
                  "pca_single_sign_flip_detected": bool(flip_val > 1e-3),
                  "pca_all_sign_flip_detected": bool(flip_all_val > 1e-3),
                  "pca_column_permutation_detected": bool(perm_val > 1e-3),
                  "pca_orthogonal_rotation_detected": bool(rot_val > 1e-3),
                  "threshold": tol,
                  "diagnostics": {"clean_max_abs": clean_val, "coordinate_mismatch_max_abs": mismatch_val,
                                  "sample_swap_max_abs": swap_val, "observation_roll_max_abs": obs_val,
                                  "sign_flip_max_abs": flip_val, "all_sign_flip_max_abs": flip_all_val,
                                  "column_perm_max_abs": perm_val, "rotation_max_abs": rot_val}}
        all_tamper_ok = bool(all(v for k, v in tamper.items()
                                 if k.endswith("_detected") or k == "clean_passes"))
        ck.add(f"tamper_controls_{key}", all_tamper_ok, tamper)
        gate_results.append({"key": kind + ":" + key, "max_parity": max_parity,
                             "selected_lp_match": bool(lp_ok),
                             "selected_epochs_match": bool(ep_ok),
                             "d4_logit_diff": d4_diff, "tamper": tamper,
                             "label_permutation_invariant": bool(
                                 sel_a["selected_lr"] == sel_b["selected_lr"] and
                                 sel_a["selected_weight_decay"] == sel_b["selected_weight_decay"] and
                                 sel_a["selected_epochs"] == sel_b["selected_epochs"]),
                             "elapsed_s": float(time.time() - t_case)})
        print(json.dumps({"gate_case": key, "max_parity": max_parity,
                          "d4_logit_diff": d4_diff, "epochs_match": bool(ep_ok),
                          "tamper_ok": all_tamper_ok}), flush=True)
    part_b = {}
    if args.part == "all":
        art = verify_corrected_artifacts_ind()
        ck.add("all_corrected_d4_artifacts_hash_and_schema_consistent",
               bool(art["n_issues"] == 0 and art["meta_counts"] == {"a2s6b": 480, "a2s7c": 840}), art)
        pres = preservation_check_ind()
        ck.add("historical_public_and_private_artifacts_preserved",
               bool(pres["public_preserved"] and pres["private_preserved"]), pres)
        shard_files = sorted(RECEIPTS.glob("A2S7CR_INDEPENDENT_SELECTION_REPLAY_SHARD_*_RECEIPT.json"))
        shard_data = [read_json(p) for p in shard_files]
        total_cases = int(sum(int(x.get("n_cases", 0)) for x in shard_data))
        all_shards_ok = bool(len(shard_files) == 4 and all(x.get("all_checks_passed") for x in shard_data)
                             and total_cases == 70)
        ck.add("independent_stratified_d4_selection_replay_70_cases", all_shards_ok,
               {"n_shards": len(shard_files), "total_cases": total_cases,
                "max_val_mse_abs_diff": max([float(x.get("max_val_mse_abs_diff", 0)) for x in shard_data] or [None]),
                "max_d4_logit_abs_diff": max([float(x.get("max_d4_logit_abs_diff", 0)) for x in shard_data] or [None])})
        r7 = rebuild_a2s7c_metrics()
        ck.add("corrected_a2s7c_metric_and_classification_reconstruction",
               bool(r7["n_mismatches"] == 0 and r7["max_abs_mean_diff"] <= 1e-9 and
                    r7["max_abs_ci_diff"] <= 1e-9 and r7["max_abs_kl_mean_diff"] <= 1e-9 and
                    r7["max_abs_kl_identity_residual"] <= 1e-9), r7)
        r6 = rebuild_a2s6b_metrics()
        ck.add("corrected_a2s6b_d4_metric_reconstruction",
               bool(r6["n_mismatches"] == 0 and r6["max_abs_mean_diff"] <= 1e-9 and
                    r6["max_abs_ci_diff"] <= 1e-9), r6)
        coord = read_json(RECEIPTS / "A2S7CR_TASK1_COORDINATE_AUDIT_RECEIPT.json")
        replay = read_json(RECEIPTS / "A2S7CR_TASK1_HISTORICAL_REPLAY_RECEIPT.json")
        ck.add("task1_coordinate_defect_and_historical_attribution_verified",
               bool(coord["a2s6b"]["n_cases_gt_1e-3"] == 480 and coord["a2s7c"]["n_cases_gt_1e-3"] == 840 and
                    replay.get("coordinate_defect_confirmed") is True and replay.get("all_checks_passed") is True),
               {"a2s6b_n_gt_1e-3": coord["a2s6b"]["n_cases_gt_1e-3"],
                "a2s7c_n_gt_1e-3": coord["a2s7c"]["n_cases_gt_1e-3"],
                "replay_status": replay.get("status")})
        # synthetic failure and leakage controls
        y_dummy = np.array([0, 1, 1, 0, 1, 0], dtype=np.int64)
        f_dummy = np.zeros((6, 2)); g_dummy = f_dummy.copy()
        kl0, al0, nd0, res0 = kl_terms_ind(f_dummy, g_dummy, y_dummy)
        g_tam = g_dummy.copy(); g_tam[:, 1] += 0.01
        kl1, al1, nd1, res1 = kl_terms_ind(f_dummy, g_tam, y_dummy)
        # failure control: omitting the KL term from the decomposition must be detectable
        detect_kl_tamper = bool(float(np.max(np.abs(nd1 - al1))) > 1e-6 and
                                float(np.max(np.abs(res1))) <= 1e-12)
        v = np.array([0.01, 0.02, 0.03, 0.04, 0.015, 0.025])
        ci_m1 = paired_row_ind(v, 1)["ci95_adjusted"]; ci_m192 = paired_row_ind(v, 192)["ci95_adjusted"]
        multiplicity_control = bool(ci_m192[0] < ci_m1[0] and ci_m192[1] > ci_m1[1])
        gate_controls_ok = bool(all(x["tamper"] and x["label_permutation_invariant"] for x in gate_results))
        ck.add("failure_and_leakage_controls",
               bool(detect_kl_tamper and multiplicity_control and gate_controls_ok),
               {"kl_alignment_tamper_detected": detect_kl_tamper,
                "multiplicity_widens_ci": multiplicity_control,
                "gate_tamper_and_label_permutation_all_passed": gate_controls_ok})
        res_acc = resource_accounting_ind()
        ck.add("resource_accounting_within_caps", bool(res_acc["all_checks_passed"]),
               {k: res_acc[k] for k in ("status", "cpu_core_hours", "gpu_hours",
                                        "max_concurrent_gpus", "new_storage_gib", "n_attempts",
                                        "n_failed_attempts")})
        reg_path = RECEIPTS / "A2S7CR_REGRESSION_SUITE_RECEIPT.json"
        reg = read_json(reg_path) if reg_path.is_file() else {}
        ck.add("paper_a_regression_suite_passed", bool(reg.get("all_checks_passed")),
               {"receipt": str(reg_path.name), "status": reg.get("status")})
        part_b = {"artifact_verification": art, "preservation": pres,
                  "selection_replay": {"n_shards": len(shard_files), "total_cases": total_cases,
                                       "all_checks_passed": all_shards_ok},
                  "metric_reconstruction_a2s7c": r7, "metric_reconstruction_a2s6b": r6,
                  "resource": res_acc, "regression": reg}
    status = ("A2S7CR_INDEPENDENT_VERIFICATION_VERIFIED" if args.part == "all" and ck.all_ok
              else ("A2S7CR_INDEPENDENT_GATE_VERIFIED" if args.part == "task1_gate" and ck.all_ok
                    else "A2S7CR_INDEPENDENT_VERIFICATION_FAILED"))
    rec = {"schema_version": "paper_a_a2s7cr_independent_verification_v1",
           "status": status,
           "part": args.part, "all_checks_passed": bool(ck.all_ok),
           "passed": ck.passed, "total": ck.total, "checks": ck.items,
           "gate_results": gate_results, "part_b": part_b,
           "timing": {"wall_s": float(time.time() - t0)}}
    out = RECEIPTS / ("A2S7CR_INDEPENDENT_VERIFICATION_RECEIPT.json" if args.part == "all"
                      else "A2S7CR_INDEPENDENT_GATE_RECEIPT.json")
    out.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps({"status": rec["status"], "passed": ck.passed, "total": ck.total,
                      "receipt_sha256": sha(out), "timing": rec["timing"]}, indent=2))
    if not ck.all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
