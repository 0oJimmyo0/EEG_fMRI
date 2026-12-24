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


def main() -> None:
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["task1_gate", "all"], default="task1_gate")
    args = ap.parse_args()
    t0 = time.time()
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
    rec = {"schema_version": "paper_a_a2s7cr_independent_verification_v1",
           "status": "A2S7CR_INDEPENDENT_GATE_VERIFIED" if ck.all_ok else "A2S7CR_INDEPENDENT_GATE_FAILED",
           "part": args.part, "all_checks_passed": bool(ck.all_ok),
           "passed": ck.passed, "total": ck.total, "checks": ck.items,
           "gate_results": gate_results,
           "timing": {"wall_s": float(time.time() - t0)}}
    out = RECEIPTS / "A2S7CR_INDEPENDENT_GATE_RECEIPT.json"
    out.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps({"status": rec["status"], "passed": ck.passed, "total": ck.total,
                      "receipt_sha256": sha(out), "timing": rec["timing"]}, indent=2))
    if not ck.all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
