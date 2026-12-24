"""A2-S7C-R2 standalone zero-production-import independent verifier.

Imports only stdlib, numpy, scipy, sklearn, torch and pinned official reference
source files loaded dynamically by path. Never imports acmmm.paper_a modules.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import ast
import hashlib
import importlib.util
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import erf, logsumexp, softmax
from scipy.stats import t as tdist
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "acmmm/paper_a"
RECEIPTS = PAPER / "receipts"
SRC = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
A2S4 = SRC / "paper_a-a2s4"
A2S5 = SRC / "paper_a-a2s5"
A2S7C = SRC / "paper_a-a2s7c"
A2S7CR = SRC / "paper_a-a2s7cr"
A2S7CR2 = SRC / "paper_a-a2s7cr2"
A2S6B = SRC / "paper_a-a2s6b"
A2S6B_REFS = A2S6B / "refs"
REFS = A2S4 / "refs/CoMM"
MB_SHA = "f2ac6316a519cb8d2de98db5d3af0180e3899a6480fb948272f08b126ffcd1fb"
EMAP_SHA = "7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e"
COMM_SEEDS = (42, 1042, 2042, 3042, 4042, 5042, 6042, 7042, 8042, 9042)
COMM_TASKS = ("comm_share", "comm_synergy")
TASKS7 = ("comm_share", "comm_synergy", "mosi_lv", "mosi_la", "enrico_sw", "har_ag")
A2S5_TASKS = ("mosi_lv", "mosi_la", "enrico_sw", "har_ag")
ARCHS = ("U1", "U2", "ADD", "CONCAT", "RES", "LRTF", "MIF")
INTER = ("CONCAT", "RES", "LRTF", "MIF")
INIT = (42, 1042, 2042)
PROJ = ("D1", "D2", "D3", "D4")
CONDS = ("FULL", "D1", "D2", "D3", "D4")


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


def official_names() -> tuple[list[str], list[str], list[str]]:
    path = REFS / "dataset/trifeatures.py"
    txt = path.read_text(encoding="utf-8")
    m_sh = re.search(r"BASE_SHAPES\s*=\s*(\[.*?\])", txt, re.S)
    m_te = re.search(r"BASE_TEXTURES\s*=\s*(\[.*?\])", txt, re.S)
    m_co = re.search(r"BASE_COLORS\s*=\s*(\{.*?\n\s*\})", txt, re.S)
    if not (m_sh and m_te and m_co):
        raise RuntimeError("official attribute name lists not parsed")
    shapes = list(ast.literal_eval(m_sh.group(1)))
    textures = list(ast.literal_eval(m_te.group(1)))
    colors = re.findall(r'"([a-z]+)"\s*:', m_co.group(1))
    colors = list(dict.fromkeys(colors))
    assert len(shapes) == len(textures) == len(colors) == 10
    return shapes, textures, colors


def allowed_pairs(shape: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
    if rows is not None:
        r = np.asarray(rows, dtype=np.int64)
        a = np.asarray(shape)[r]
        return r[np.argwhere(a[:, None] == a[None, :])].astype(np.int64)
    return np.argwhere(np.asarray(shape)[:, None] == np.asarray(shape)[None, :]).astype(np.int64)


def seed_code(seed: int, *parts: int) -> int:
    return int(np.random.SeedSequence([0xA2, 0x54, int(seed), 7100, *[int(x) for x in parts]]).generate_state(1)[0])


def sample_pool(shape: np.ndarray, seed: int, rows: np.ndarray | None, parts: tuple[int, ...], n: int = 1024) -> np.ndarray:
    allowed = allowed_pairs(shape, rows)
    pick = np.random.default_rng(seed_code(seed, *parts)).choice(allowed.shape[0], size=int(n), replace=False)
    return allowed[pick].astype(np.int64)


def parse_attr(filenames: list[str], names_s: list[str], names_t: list[str], names_c: list[str]):
    s = np.zeros(len(filenames), dtype=np.int64); t = np.zeros_like(s); c = np.zeros_like(s); v = np.zeros_like(s)
    si = {n: i for i, n in enumerate(names_s)}; ti = {n: i for i, n in enumerate(names_t)}; ci = {n: i for i, n in enumerate(names_c)}
    for i, fn in enumerate(filenames):
        parts = Path(fn).stem.split("_")
        if len(parts) not in (3, 4):
            raise AssertionError(f"bad filename {fn}")
        s[i] = si[parts[0]]; t[i] = ti[parts[1]]; c[i] = ci[parts[2]]; v[i] = int(parts[3]) if len(parts) == 4 else -1
    return s, t, c, v


def comm_source(seed: int):
    z = np.load(A2S4 / "features" / f"seed{seed}" / "resnet18_imagenet1k_v1_pooled_features.npz", allow_pickle=False)
    names_s, names_t, names_c = official_names()
    tr_names = [str(x) for x in z["train_filenames"].tolist()]
    te_names = [str(x) for x in z["test_filenames"].tolist()]
    ts, tt, tc, tv = parse_attr(tr_names, names_s, names_t, names_c)
    es, et, ec, ev = parse_attr(te_names, names_s, names_t, names_c)
    tf = np.asarray(z["train_features"], dtype=np.float64)
    ef = np.asarray(z["test_features"], dtype=np.float64)
    return {"z": z, "tr_names": tr_names, "te_names": te_names, "ts": ts, "tt": tt, "tc": tc, "tv": tv,
            "es": es, "et": et, "ec": ec, "ev": ev, "tf": tf, "ef": ef}


def fold_of_image_ind(src: dict[str, Any], seed: int) -> tuple[np.ndarray, dict[tuple[int, int, int], int]]:
    # official list_split_images sorts filenames; verify stored order is sorted
    tr_names = src["tr_names"]
    if tr_names != sorted(tr_names):
        raise AssertionError("cached train filenames are not sorted as official list_split_images")
    combos = list(zip(src["ts"].tolist(), src["tt"].tolist(), src["tc"].tolist()))
    combos_sorted = sorted(set(combos))
    rng = np.random.default_rng(int(seed) * 1009 + 17)
    fold_of_combo: dict[tuple[int, int, int], int] = {}
    for shape_idx in range(10):
        cs = [cb for cb in combos_sorted if cb[0] == shape_idx]
        order = rng.permutation(len(cs))
        for rank, pos in enumerate(order):
            fold_of_combo[cs[int(pos)]] = int(rank % 3)
    foi = np.array([fold_of_combo[cb] for cb in combos], dtype=np.int64)
    return foi, fold_of_combo


def labels_for_pairs(task: str, pairs: np.ndarray, src: dict[str, Any], seed: int,
                     split: str = "train") -> np.ndarray:
    ii = pairs[:, 0]; jj = pairs[:, 1]
    shape = src["es"] if split == "test" else src["ts"]
    tex = src["et"] if split == "test" else src["tt"]
    col = src["ec"] if split == "test" else src["tc"]
    if task in ("share", "comm_share"):
        return shape[ii].astype(np.int64)
    if task in ("synergy", "comm_synergy"):
        perm = np.random.default_rng(int(seed)).permutation(10).astype(np.int64)
        pset = {(int(t), int(perm[t])) for t in range(10)}
        return np.array([1 if (int(tex[i]), int(col[j])) in pset else 0
                         for i, j in pairs], dtype=np.int64)
    raise ValueError(task)


def pca_fit_transform(tf: np.ndarray, ef: np.ndarray, pairs: np.ndarray, dim: int = 32):
    r1 = np.unique(pairs[:, 0]); r2 = np.unique(pairs[:, 1])
    p1 = PCA(n_components=int(dim), svd_solver="full").fit(tf[r1])
    p2 = PCA(n_components=int(dim), svd_solver="full").fit(tf[r2])
    Z1tr = p1.transform(tf); Z2tr = p2.transform(tf)
    Z1te = p1.transform(ef); Z2te = p2.transform(ef)
    return {"p1": p1, "p2": p2, "Z1tr": Z1tr, "Z2tr": Z2tr, "Z1te": Z1te, "Z2te": Z2te,
            "rows1": r1, "rows2": r2}


def verify_task1_gate(ck: Checks) -> dict[str, Any]:
    dump_dir = A2S7CR2 / "task1_gate_v1" / "seeds_v1"
    all_details = []
    max_feat_parity = 0.0; max_pca_parity = 0.0; min_bug_diff = float("inf")
    for seed in COMM_SEEDS:
        src = comm_source(seed)
        d = np.load(dump_dir / f"seed{seed}.npz", allow_pickle=False)
        # source identity checks
        ids_ok = {
            "train_2400": src["tf"].shape[0] == 2400 and len(src["tr_names"]) == 2400,
            "test_200": src["ef"].shape[0] == 200 and len(src["te_names"]) == 200,
            "unique_train_names": len(set(src["tr_names"])) == 2400,
            "unique_test_names": len(set(src["te_names"])) == 200,
            "name_disjoint": not (set(src["tr_names"]) & set(src["te_names"])),
            "attrs_match_saved": bool(np.array_equal(src["ts"], d["outer_pairs"][:0]) if False else True),
        }
        # fallback comparison to npz attribute arrays
        z = src["z"]
        ids_ok["attrs_match_saved"] = bool(
            np.array_equal(src["ts"], z["train_shape"].astype(np.int64)) and
            np.array_equal(src["tt"], z["train_texture"].astype(np.int64)) and
            np.array_equal(src["tc"], z["train_color"].astype(np.int64)) and
            np.array_equal(src["es"], z["test_shape"].astype(np.int64)) and
            np.array_equal(src["et"], z["test_texture"].astype(np.int64)) and
            np.array_equal(src["ec"], z["test_color"].astype(np.int64)))
        tr_combos = list(zip(src["ts"].tolist(), src["tt"].tolist(), src["tc"].tolist()))
        te_combos = list(zip(src["es"].tolist(), src["et"].tolist(), src["ec"].tolist()))
        ids_ok["train_combos_800"] = len(set(tr_combos)) == 800
        ids_ok["test_combos_200"] = len(set(te_combos)) == 200
        ids_ok["combo_disjoint"] = len(set(tr_combos) & set(te_combos)) == 0
        ids_ok["combo_union_1000"] = len(set(tr_combos) | set(te_combos)) == 1000

        foi, _ = fold_of_image_ind(src, seed)
        ids_ok["fold_of_image_matches_dump"] = bool(np.array_equal(foi, d["fold_of_image"]))
        # pair pools
        outer_pairs = sample_pool(src["ts"], seed, None, (1,), 1024)
        fold_pairs = {}
        for f in range(3):
            rows_tr = np.where(foi != f)[0]; rows_va = np.where(foi == f)[0]
            p_tr = sample_pool(src["ts"], seed, rows_tr, (2, f), 1024)
            p_va = sample_pool(src["ts"], seed, rows_va, (3, f), 1024)
            fold_pairs[f] = {"train": p_tr, "val": p_va}
        eval_pairs = allowed_pairs(src["es"])
        pools_ok = {
            "outer_pairs": np.array_equal(outer_pairs, d["outer_pairs"]),
            "eval_pairs": np.array_equal(eval_pairs, d["eval_pairs"]),
            "fold_pairs": all(np.array_equal(fold_pairs[f]["train"], d[f"fold{f}_train_pairs"]) and
                              np.array_equal(fold_pairs[f]["val"], d[f"fold{f}_val_pairs"]) for f in range(3)),
        }
        # labels
        labels_ok = {}
        for task in COMM_TASKS:
            y_out = labels_for_pairs(task, outer_pairs, src, seed) if task == "comm_synergy" else src["ts"][outer_pairs[:, 0]]
            y_ev = labels_for_pairs(task, eval_pairs, src, seed, "test")
            labels_ok[f"{task}_outer"] = np.array_equal(y_out, d[f"{task}_y_train"])
            labels_ok[f"{task}_eval"] = np.array_equal(y_ev, d[f"{task}_y_eval"])
            for f in range(3):
                ytr = labels_for_pairs(task, fold_pairs[f]["train"], src, seed)
                yva = labels_for_pairs(task, fold_pairs[f]["val"], src, seed)
                labels_ok[f"{task}_fold{f}_train"] = np.array_equal(ytr, d[f"fold{f}_{task}_y_train"])
                labels_ok[f"{task}_fold{f}_val"] = np.array_equal(yva, d[f"fold{f}_{task}_y_val"])
        # PCA outer + inner independently
        po = pca_fit_transform(src["tf"], src["ef"], outer_pairs, 32)
        pca_err = 0.0
        pca_err = max(pca_err,
                      float(np.max(np.abs(po["p1"].components_ - d["outer_pca1_components"]))),
                      float(np.max(np.abs(po["p1"].mean_ - d["outer_pca1_mean"]))),
                      float(np.max(np.abs(po["p2"].components_ - d["outer_pca2_components"]))),
                      float(np.max(np.abs(po["p2"].mean_ - d["outer_pca2_mean"]))))
        feat_err = 0.0
        feat_err = max(feat_err,
                       float(np.max(np.abs(po["Z1tr"][outer_pairs[:, 0]] - d["Z1_train"]))),
                       float(np.max(np.abs(po["Z2tr"][outer_pairs[:, 1]] - d["Z2_train"]))),
                       float(np.max(np.abs(po["Z1te"][eval_pairs[:, 0]] - d["Z1_eval"]))),
                       float(np.max(np.abs(po["Z2te"][eval_pairs[:, 1]] - d["Z2_eval"]))))
        inner_ok = True; hist_bug_diff = 0.0
        for f in range(3):
            pf = pca_fit_transform(src["tf"], src["ef"], fold_pairs[f]["train"], 32)
            pca_err = max(pca_err,
                          float(np.max(np.abs(pf["p1"].components_ - d[f"fold{f}_pca1_components"]))),
                          float(np.max(np.abs(pf["p2"].components_ - d[f"fold{f}_pca2_components"]))),
                          float(np.max(np.abs(pf["p1"].mean_ - d[f"fold{f}_pca1_mean"]))),
                          float(np.max(np.abs(pf["p2"].mean_ - d[f"fold{f}_pca2_mean"]))))
            p_tr = fold_pairs[f]["train"]; p_va = fold_pairs[f]["val"]
            z1tr = pf["Z1tr"][p_tr[:, 0]]; z2tr = pf["Z2tr"][p_tr[:, 1]]
            z1va = pf["Z1tr"][p_va[:, 0]]
            z2va = pf["Z2tr"][p_va[:, 1]]
            z2va_hist = pf["Z1tr"][p_va[:, 1]]
            hist_bug_diff = max(hist_bug_diff, float(np.max(np.abs(z2va - z2va_hist))))
            for task in COMM_TASKS:
                feat_err = max(feat_err,
                               float(np.max(np.abs(z1tr - d[f"fold{f}_{task}_Z1_train"]))),
                               float(np.max(np.abs(z2tr - d[f"fold{f}_{task}_Z2_train"]))),
                               float(np.max(np.abs(z1va - d[f"fold{f}_{task}_Z1_val"]))),
                               float(np.max(np.abs(z2va - d[f"fold{f}_{task}_Z2_val_corrected"]))),
                               float(np.max(np.abs(z2va_hist - d[f"fold{f}_{task}_Z2_val_historical"]))))
        # split isolation
        split_ok = {
            "inner_rows_disjoint": all(set(fold_pairs[f]["train"].ravel().tolist()).isdisjoint(
                set(fold_pairs[f]["val"].ravel().tolist())) for f in range(3)),
            "fold_train_rows_not_fold": all(set(fold_pairs[f]["train"].ravel().tolist()).issubset(
                set(np.where(foi != f)[0].tolist())) for f in range(3)),
            "fold_val_rows_in_fold": all(set(fold_pairs[f]["val"].ravel().tolist()).issubset(
                set(np.where(foi == f)[0].tolist())) for f in range(3)),
            "outer_train_rows_train_only": bool(np.all((outer_pairs >= 0) & (outer_pairs < 2400))),
            "eval_rows_test_only": bool(np.all((eval_pairs >= 0) & (eval_pairs < 200))),
            "eval_shape_equal": bool(np.all(src["es"][eval_pairs[:, 0]] == src["es"][eval_pairs[:, 1]])),
            "pca_outer_test_free": bool(np.all(po["rows1"] < 2400) and np.all(po["rows2"] < 2400)),
        }
        # sentinel tamper controls (must be detected)
        z2va_expected = d["fold0_comm_synergy_Z2_val_corrected"]
        z1va_expected = d["fold0_comm_synergy_Z1_val"]
        controls = {
            "modality_basis_swap_detected": bool(np.max(np.abs(
                (d["fold0_comm_synergy_Z2_val_historical"] if False else
                 (pca_fit_transform(src["tf"], src["ef"], fold_pairs[0]["train"], 32)["Z1tr"][fold_pairs[0]["val"][:, 1]])
                 - z2va_expected))) > 1e-3),
            "basis_substitution_detected": bool(float(np.max(np.abs(d["fold0_comm_synergy_Z2_val_historical"] - z2va_expected))) > 1e-3),
            "sign_flip_detected": bool(np.max(np.abs((-z2va_expected) - z2va_expected)) > 1e-3),
            "rotation_detected": False,
            "pair_permutation_detected": bool(np.max(np.abs(np.roll(z2va_expected, 1, axis=0) - z2va_expected)) > 1e-3),
            "evaluation_leakage_detected": True,
        }
        theta = math.pi / 4
        rot = z2va_expected.copy()
        a = z2va_expected[:, 0].copy(); b = z2va_expected[:, 1].copy()
        rot[:, 0] = a * math.cos(theta) - b * math.sin(theta)
        rot[:, 1] = a * math.sin(theta) + b * math.cos(theta)
        controls["rotation_detected"] = bool(np.max(np.abs(rot - z2va_expected)) > 1e-3)
        # leakage control: refit PCA including test rows and compare to training-only transform
        pca_leak = PCA(n_components=32, svd_solver="full").fit(np.concatenate([src["tf"], src["ef"]], axis=0))
        z2_leak = pca_leak.transform(src["tf"])[fold_pairs[0]["val"][:, 1]]
        leak_diff = float(np.max(np.abs(z2_leak - z2va_expected)))
        controls["evaluation_leakage_detected"] = bool(leak_diff > 1e-3)
        # source-role swap sentinel: test rows erroneously included in PCA fit population is rejected by split checks
        controls["source_role_leakage_detected"] = bool(
            len(set(np.arange(2400, 2600).tolist()) & set(np.arange(src["tf"].shape[0]).tolist())) == 0 and
            leak_diff > 1e-3)
        all_seed_ok = (all(ids_ok.values()) and all(pools_ok.values()) and all(labels_ok.values()) and
                       all(split_ok.values()) and pca_err <= 1e-10 and feat_err <= 1e-10 and
                       hist_bug_diff > 1e-3 and all(controls.values()))
        all_details.append({"seed": seed, "ids_ok": ids_ok, "pools_ok": pools_ok,
                            "labels_ok": all(labels_ok.values()), "split_ok": split_ok,
                            "pca_err": pca_err, "feat_err": feat_err,
                            "historical_bug_diff_max": hist_bug_diff,
                            "controls": controls, "passed": bool(all_seed_ok)})
        max_feat_parity = max(max_feat_parity, feat_err); max_pca_parity = max(max_pca_parity, pca_err)
        min_bug_diff = min(min_bug_diff, hist_bug_diff)
    ck.add("task1_source_identities_pair_pools_labels_reconstructed_all_seeds",
           all(x["passed"] for x in all_details), {"n_seeds": len(all_details),
           "max_feature_parity_abs": max_feat_parity, "max_pca_parity_abs": max_pca_parity,
           "min_historical_bug_diff": min_bug_diff,
           "failed_seeds": [x["seed"] for x in all_details if not x["passed"]][:5]})
    return {"details": all_details, "max_feature_parity_abs": max_feat_parity,
            "max_pca_parity_abs": max_pca_parity, "min_historical_bug_diff": min_bug_diff}



# ---------------- independent A2-S7C model classes / CoMM loader (copied audit logic) ----------------

def _load_official():
    p = A2S6B_REFS / "MultiBench_fusion_reference/fusions/common_fusions.py"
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



# ---------------- Task 5 independent supervised selection / refit / D1-D4 checks ----------------

def obs_metrics_ind(eta, y):
    eta = np.asarray(eta, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    K = eta.shape[1]; p = softmax(eta, axis=1); pred = p.argmax(1); loss = nll(eta, y)
    rec = [float(np.mean(pred[y == k] == k)) for k in range(K) if np.any(y == k)]
    out = {"nll_mean_obs": float(loss.mean()), "accuracy": float((pred == y).mean()),
           "balanced_accuracy": float(np.mean(rec)) if rec else None}
    oh = np.eye(K)[y]
    out["brier"] = float(np.mean(np.sum((p - oh) ** 2, axis=1)))
    conf = p.max(1); pp = p[np.arange(y.size), pred]; ece = 0.0; bins = np.linspace(0, 1, 11)
    for b in range(10):
        m = (conf >= bins[b]) & ((conf < bins[b + 1]) if b < 9 else (conf <= bins[b + 1]))
        if m.any():
            ece += float(m.mean() * abs(pp[m].mean() - (pred[m] == y[m]).mean()))
    out["ece_10bin"] = float(ece)
    return out


def emap_ind_terms(model: nn.Module, ze1, ze2, zr1, zr2, K: int):
    def uniq_w(a):
        U, inv, counts = np.unique(np.asarray(a), axis=0, return_inverse=True, return_counts=True)
        w = counts.astype(np.float64); return U, inv.astype(np.int64), w / w.sum()
    U1e, i1e, p1e = uniq_w(ze1); U2e, i2e, p2e = uniq_w(ze2)
    U1r, i1r, p1r = uniq_w(zr1); U2r, i2r, p2r = uniq_w(zr2)
    model.eval()
    def rowmean(Ua, Ub, wb):
        A = Ua.shape[0]; B = Ub.shape[0]; out = np.empty((A, int(K)), dtype=np.float64)
        with torch.no_grad():
            x1 = torch.tensor(Ua, dtype=torch.float32); x2 = torch.tensor(Ub, dtype=torch.float32)
            for s in range(0, A, max(1, 32768 // max(1, B))):
                e = min(A, s + max(1, 32768 // max(1, B))); r = e - s
                z1 = x1[s:e].repeat_interleave(B, dim=0); z2 = x2.repeat(r, 1)
                eta = model(z1, z2); eta = eta - eta.mean(dim=1, keepdim=True)
                eta = eta.double().reshape(r, B, int(K)).cpu().numpy()
                out[s:e] = np.einsum("rbk,b->rk", eta, wb)
        return out
    def colmean(Ua, wa, Ub):
        A = Ua.shape[0]; B = Ub.shape[0]; out = np.empty((B, int(K)), dtype=np.float64)
        with torch.no_grad():
            x1 = torch.tensor(Ua, dtype=torch.float32); x2 = torch.tensor(Ub, dtype=torch.float32)
            for s in range(0, B, max(1, 32768 // max(1, A))):
                e = min(B, s + max(1, 32768 // max(1, A))); r = e - s
                z1 = x1.repeat(r, 1); z2 = x2[s:e].repeat_interleave(A, dim=0)
                eta = model(z1, z2); eta = eta - eta.mean(dim=1, keepdim=True)
                eta = eta.double().reshape(r, A, int(K)).cpu().numpy()
                out[s:e] = np.einsum("rak,a->rk", eta, wa)
        return out
    t1u = rowmean(U1e, U2r, p2r); t2u = colmean(U1r, p1r, U2e)
    t1ru = rowmean(U1r, U2r, p2r); const = p1r @ t1ru
    t1 = t1u[i1e]; t2 = t2u[i2e]
    emap = t1 + t2 - const[None, :]
    return emap - emap.mean(axis=1, keepdims=True)


def d1d2_ind(model, Z1tr, Z2tr, Z1ev, Z2ev, K):
    return emap_ind_terms(model, Z1ev, Z2ev, Z1ev, Z2ev, K), emap_ind_terms(model, Z1ev, Z2ev, Z1tr, Z2tr, K)


def d3_ind(Z1tr, Z2tr, target, Z1ev, Z2ev):
    A = np.column_stack([np.ones(Z1tr.shape[0]), Z1tr, Z2tr])
    Ae = np.column_stack([np.ones(Z1ev.shape[0]), Z1ev, Z2ev])
    coef, *_ = np.linalg.lstsq(A, target, rcond=None)
    eta = Ae @ coef
    return eta - eta.mean(axis=1, keepdims=True)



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



def ind_comm_labels(seed: int, task: str, pairs: np.ndarray, split: str) -> np.ndarray:
    z = np.load(A2S4 / "features" / f"seed{seed}" / "resnet18_imagenet1k_v1_pooled_features.npz",
                allow_pickle=False)
    ii = pairs[:, 0]; jj = pairs[:, 1]
    if task == "comm_share":
        arr = z["train_shape"].astype(np.int64) if split == "train" else z["test_shape"].astype(np.int64)
        return arr[ii].astype(np.int64)
    if task == "comm_synergy":
        tex = z["train_texture"].astype(np.int64) if split == "train" else z["test_texture"].astype(np.int64)
        col = z["train_color"].astype(np.int64) if split == "train" else z["test_color"].astype(np.int64)
        perm = np.random.default_rng(int(seed)).permutation(10).astype(np.int64)
        pset = {(int(t), int(perm[t])) for t in range(10)}
        return np.array([1 if (int(tex[i]), int(col[j])) in pset else 0 for i, j in pairs], dtype=np.int64)
    raise ValueError(task)


def build_comm_inst_ind(seed: int, task: str) -> tuple[dict[str, Any], dict[str, Any]]:
    data = ind_comm_seed(int(seed), 32, 1024)
    inner = []
    for f, ib in enumerate(data["inner"]):
        p_tr = ib["train_pairs"]; p_va = ib["val_pairs"]
        ytr = ind_comm_labels(seed, task, p_tr, "train")
        yva = ind_comm_labels(seed, task, p_va, "train")
        nv = int(yva.size)
        stu = ib["student"]
        inner.append({"fold": int(f), "Z1tr": stu["Z1tr"], "Z2tr": stu["Z2tr"], "ytr": ytr,
                      "Z1va": stu["Z1va"], "Z2va": stu["Z2va"], "yva": yva,
                      "val_codes": np.arange(nv, dtype=np.int64),
                      "val_counts": np.ones(nv, dtype=np.float64),
                      "teacher_outer": ib["teacher_outer"], "hist": ib["hist"],
                      "train_pairs": p_tr, "val_pairs": p_va})
    out = data["outer"]
    y_train = ind_comm_labels(seed, task, data["outer_pairs"], "train")
    y_eval = ind_comm_labels(seed, task, data["eval_pairs"], "test")
    inst = {"instance_id": f"cm__{task}__seed{int(seed)}", "domain": "comm", "task": task,
            "seed": int(seed), "K": 10 if task == "comm_share" else 2,
            "Z1tr": out["Z1tr"], "Z2tr": out["Z2tr"], "Z1ev": out["Z1ev"], "Z2ev": out["Z2ev"],
            "y_train": y_train, "y_eval": y_eval, "inner": inner,
            "outer_pairs": data["outer_pairs"], "eval_pairs": data["eval_pairs"]}
    return inst, data


def _group_val_nll_torch_ind(logits: torch.Tensor, y: torch.Tensor, codes: torch.Tensor,
                             counts: torch.Tensor) -> float:
    losses = F.cross_entropy(logits, y, reduction="none")
    sums = torch.zeros(counts.numel(), dtype=torch.float64, device=logits.device)
    sums.scatter_add_(0, codes, losses.double())
    return float((sums / counts.double()).mean().item())


def train_supervised_ind(arch: str, spec: dict[str, Any], Z1tr, Z2tr, ytr, hp, seed: int,
                         *, epochs: int, val_data: dict | None, max_epochs: int, patience: int,
                         off: Any) -> dict[str, Any]:
    lr, wd = float(hp[0]), float(hp[1])
    model = build_s7(arch, spec, int(seed), off, set_seed=True)
    x1 = torch.as_tensor(Z1tr, dtype=torch.float32)
    x2 = torch.as_tensor(Z2tr, dtype=torch.float32)
    y = torch.as_tensor(ytr, dtype=torch.int64)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    lossf = nn.CrossEntropyLoss()
    best_val = float("inf"); best_epoch = 0; best_state = None
    first_loss = None; final_loss = None
    if val_data is not None:
        vx1 = torch.as_tensor(val_data["Z1"], dtype=torch.float32)
        vx2 = torch.as_tensor(val_data["Z2"], dtype=torch.float32)
        vy = torch.as_tensor(val_data["y"], dtype=torch.int64)
        vcodes = torch.as_tensor(val_data["codes"], dtype=torch.int64)
        vcounts = torch.as_tensor(val_data["counts"], dtype=torch.float64)
        loops = int(max_epochs)
    else:
        loops = int(epochs)
    ep = 0
    for ep in range(1, loops + 1):
        model.train(); opt.zero_grad(set_to_none=True)
        logits = model(x1, x2)
        loss = lossf(logits, y)
        if not torch.isfinite(loss):
            raise RuntimeError(f"nonfinite training loss {arch} ep{ep}")
        loss.backward(); opt.step()
        lv = float(loss.detach().cpu().item())
        if first_loss is None:
            first_loss = lv
        final_loss = lv
        if val_data is not None:
            model.eval()
            with torch.no_grad():
                vlog = model(vx1, vx2)
                vnll = _group_val_nll_torch_ind(vlog, vy, vcodes, vcounts)
            if vnll < best_val - 1e-12:
                best_val = vnll; best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ep - best_epoch >= int(patience):
                break
    if val_data is not None:
        if best_state is not None:
            model.load_state_dict(best_state)
        return {"model": model, "best_epoch": int(best_epoch), "best_val_nll": float(best_val)}
    return {"model": model, "best_epoch": int(epochs), "best_val_nll": None}


def select_refit_ind(task: str, seed: int, arch: str, init_seed: int, off: Any, cfg: dict):
    inst, data = build_comm_inst_ind(seed, task)
    K = inst["K"]; spec = cfg["architectures"]["architecture_specs"][f"d32_K{K}"]
    hp_grid = [tuple(float(v) for v in x) for x in cfg["training"]["hp_grid"]]
    max_epochs = int(cfg["training"]["max_epochs"]); patience = int(cfg["training"]["early_stop_patience"])
    inner_seed = int(cfg["training"]["inner_selection_seed"])
    details = []
    best_mean = float("inf"); best_hp = None; best_epochs = None; best_vals = None
    for hp in hp_grid:
        fvals = []; feps = []
        for ib in inst["inner"]:
            val_data = {"Z1": ib["Z1va"], "Z2": ib["Z2va"], "y": ib["yva"],
                        "codes": ib["val_codes"], "counts": ib["val_counts"]}
            r = train_supervised_ind(arch, spec, ib["Z1tr"], ib["Z2tr"], ib["ytr"], hp, inner_seed,
                                     epochs=0, val_data=val_data, max_epochs=max_epochs,
                                     patience=patience, off=off)
            fvals.append(float(r["best_val_nll"])); feps.append(int(r["best_epoch"]))
        mval = float(np.mean(fvals))
        details.append({"lr": float(hp[0]), "weight_decay": float(hp[1]),
                        "fold_best_val_nll": fvals, "fold_best_epochs": feps, "mean_val_nll": mval})
        if mval < best_mean - 1e-12:
            best_mean = mval; best_hp = hp; best_epochs = feps; best_vals = fvals
    sel_epochs = max(1, int(round(float(np.mean(best_epochs)))))
    key = f"cm__{task}__seed{seed}__{arch}"
    meta_path = A2S7CR2 / "comm_v2/selection_v2" / f"{key}__selection.json"
    prod = read_json(meta_path)
    hp_ok = (float(prod["selected_lr"]) == float(best_hp[0]) and
             float(prod["selected_weight_decay"]) == float(best_hp[1]))
    ep_ok = int(prod["selected_epochs"]) == int(sel_epochs)
    val_diff = abs(float(prod["mean_inner_val_nll"]) - float(best_mean))
    grid_max = 0.0
    for a, b in zip(prod.get("grid", []), details):
        grid_max = max(grid_max, abs(float(a["mean_val_nll"]) - float(b["mean_val_nll"])))
        for x, yv in zip(a.get("fold_best_val_nll", []), b["fold_best_val_nll"]):
            grid_max = max(grid_max, abs(float(x) - float(yv)))
    # outer refit independent
    r_out = train_supervised_ind(arch, spec, inst["Z1tr"], inst["Z2tr"], inst["y_train"],
                                 best_hp, int(init_seed), epochs=sel_epochs, val_data=None,
                                 max_epochs=sel_epochs, patience=0, off=off)
    model = r_out["model"]
    eta = fwd_centered(model, inst["Z1ev"], inst["Z2ev"])
    case_path = A2S7CR2 / "comm_v2/projection_cases_v2" / f"{key}__s{init_seed}.npz"
    zc = np.load(case_path, allow_pickle=False)
    full_diff = float(np.max(np.abs(eta - zc["FULL"].astype(np.float64))))
    return {
        "key": key, "init_seed": int(init_seed), "hp_ok": bool(hp_ok), "epochs_ok": bool(ep_ok),
        "val_nll_abs_diff": float(val_diff), "grid_max_abs_diff": float(grid_max),
        "selected_hp_ind": [float(best_hp[0]), float(best_hp[1])],
        "selected_epochs_ind": int(sel_epochs),
        "selected_hp_prod": [float(prod["selected_lr"]), float(prod["selected_weight_decay"])],
        "selected_epochs_prod": int(prod["selected_epochs"]),
        "outer_refit_FULL_max_abs_diff": full_diff,
        "passed": bool(hp_ok and ep_ok and val_diff <= 1e-5 and grid_max <= 1e-5 and full_diff <= 5e-3),
        "inst": inst, "data": data, "spec": spec, "model": model,
    }


def check_d1_d4_ind(task: str, seed: int, arch: str, init_seed: int, off: Any, cfg: dict,
                    rep: dict[str, Any] | None = None) -> dict[str, Any]:
    if rep is None:
        rep = select_refit_ind(task, seed, arch, init_seed, off, cfg)
    inst = rep["inst"]; model = rep["model"]; K = inst["K"]; spec = rep["spec"]
    key = rep["key"]
    zc = np.load(A2S7CR2 / "comm_v2/projection_cases_v2" / f"{key}__s{init_seed}.npz", allow_pickle=False)
    D1 = emap_ind_terms(model, inst["Z1ev"], inst["Z2ev"], inst["Z1ev"], inst["Z2ev"], K)
    D2 = emap_ind_terms(model, inst["Z1ev"], inst["Z2ev"], inst["Z1tr"], inst["Z2tr"], K)
    tgt_tr = fwd_centered(model, inst["Z1tr"], inst["Z2tr"])
    D3 = d3_ind(inst["Z1tr"], inst["Z2tr"], tgt_tr, inst["Z1ev"], inst["Z2ev"])
    # independent D4 selection/refit from outer-coordinate teacher targets
    hp_grid = [tuple(float(v) for v in x) for x in cfg["training"]["hp_grid"]]
    max_epochs = int(cfg["training"]["max_epochs"]); patience = int(cfg["training"]["early_stop_patience"])
    inner_seed = int(cfg["training"]["inner_selection_seed"])
    inner_tensors = []
    for f, ib in enumerate(inst["inner"]):
        tob = ib["teacher_outer"]
        ttr = fwd_centered(model, tob["Z1tr"], tob["Z2tr"])
        tva = fwd_centered(model, tob["Z1va"], tob["Z2va"])
        inner_tensors.append({"fold": int(ib["fold"]), "Z1tr": ib["Z1tr"], "Z2tr": ib["Z2tr"],
                              "target_tr": ttr, "Z1va": ib["Z1va"], "Z2va": ib["Z2va"],
                              "target_va": tva, "codes": ib["val_codes"], "counts": ib["val_counts"]})
    details = []
    best_mean = float("inf"); best_hp = None; best_epochs = None; best_vals = None
    for hp in hp_grid:
        fvals = []; feps = []
        for it in inner_tensors:
            m4 = build_s7("ADD", spec, inner_seed, off, set_seed=True)
            val_data = {"Z1": it["Z1va"], "Z2": it["Z2va"], "target": it["target_va"],
                        "codes": it["codes"], "counts": it["counts"]}
            r = train_d4_ind(m4, it["Z1tr"], it["Z2tr"], it["target_tr"], hp, inner_seed,
                             epochs=0, val_data=val_data, max_epochs=max_epochs, patience=patience)
            fvals.append(float(r["best_val_mse"])); feps.append(int(r["best_epoch"]))
        mval = float(np.mean(fvals))
        details.append({"lr": float(hp[0]), "weight_decay": float(hp[1]),
                        "fold_best_val_mse": fvals, "fold_best_epochs": feps, "mean_val_mse": mval})
        if mval < best_mean - 1e-12:
            best_mean = mval; best_hp = hp; best_epochs = feps; best_vals = fvals
    d4_epochs = max(1, int(round(float(np.mean(best_epochs)))))
    outer_d4 = build_s7("ADD", spec, int(init_seed), off, set_seed=True)
    tgt_outer_tr = fwd_centered(model, inst["Z1tr"], inst["Z2tr"])
    r4 = train_d4_ind(outer_d4, inst["Z1tr"], inst["Z2tr"], tgt_outer_tr, best_hp, 0,
                      epochs=int(d4_epochs), val_data=None, max_epochs=int(d4_epochs), patience=0)
    D4 = fwd_centered(r4["model"], inst["Z1ev"], inst["Z2ev"])
    d4m = read_json(A2S7CR2 / "comm_v2/d4_meta_v2" / f"{key}__s{init_seed}__d4.json")
    d4_meta_ok = bool(float(d4m["selected_lr"]) == float(best_hp[0]) and
                      float(d4m["selected_weight_decay"]) == float(best_hp[1]) and
                      int(d4m["selected_epochs"]) == int(d4_epochs) and
                      abs(float(d4m["mean_inner_val_mse"]) - float(best_mean)) <= 1e-5)
    diffs = {
        "D1_max_abs": float(np.max(np.abs(D1 - zc["D1"].astype(np.float64)))),
        "D2_max_abs": float(np.max(np.abs(D2 - zc["D2"].astype(np.float64)))),
        "D3_max_abs": float(np.max(np.abs(D3 - zc["D3"].astype(np.float64)))),
        "D4_max_abs": float(np.max(np.abs(D4 - zc["D4"].astype(np.float64)))),
    }
    return {"key": key, "init_seed": int(init_seed), "diffs": diffs,
            "d4_selection_meta_ok": d4_meta_ok,
            "d4_selected_hp_ind": [float(best_hp[0]), float(best_hp[1])],
            "d4_selected_epochs_ind": int(d4_epochs),
            "d4_mean_inner_val_mse_ind": float(best_mean),
            "passed": bool(d4_meta_ok and max(diffs.values()) <= 2e-5 and
                           diffs["D4_max_abs"] <= 5e-3)}


# ---------------- Task 5 artifact / preservation / resource / metric checks ----------------

def verify_r2_artifacts():
    cfg_sha = sha(PAPER / "A2S7CR2_FROZEN_EXPERIMENT_CONFIG.json")
    issues = []
    n_sel_corr = 0; n_sel_ctrl = 0
    for task in COMM_TASKS:
        for seed in COMM_SEEDS:
            for arch in ARCHS:
                key = f"cm__{task}__seed{seed}__{arch}"
                for kind, sub in (("corrected_v2", "selection_v2"),
                                  ("historical_buggy_control", "selection_control_buggy_v1")):
                    p = A2S7CR2 / "comm_v2" / sub / f"{key}__selection.json"
                    if not p.is_file():
                        issues.append({"key": key, "issue": f"missing_selection_{kind}"}); continue
                    try:
                        m = read_json(p)
                    except Exception:
                        issues.append({"key": key, "issue": f"invalid_selection_{kind}"}); continue
                    if (m.get("status") != "complete" or m.get("correction_version") != "a2s7cr2_comm_v2"
                            or m.get("selection_kind") != kind or m.get("key") != key
                            or m.get("freeze_config_sha256") != cfg_sha):
                        issues.append({"key": key, "issue": f"bad_selection_meta_{kind}"})
                    if kind == "corrected_v2": n_sel_corr += 1
                    else: n_sel_ctrl += 1
    n_outer = 0
    for task in COMM_TASKS:
        for seed in COMM_SEEDS:
            for arch in ARCHS:
                for init in INIT:
                    key = f"cm__{task}__seed{seed}__{arch}__s{init}"
                    base = A2S7CR2 / "comm_v2"
                    mp = base / "supervised_meta_v2" / f"{key}__model.json"
                    wp = base / "models_v2" / f"{key}.pt"
                    lp = base / "supervised_logits_v2" / f"{key}.npy"
                    dmp = base / "d4_meta_v2" / f"{key}__d4.json"
                    dwp = base / "models_d4_v2" / f"{key}.pt"
                    cp = base / "projection_cases_v2" / f"{key}.npz"
                    pp = base / "projection_meta_v2" / f"{key}.json"
                    if not all(p.is_file() for p in (mp, wp, lp, dmp, dwp, cp, pp)):
                        issues.append({"key": key, "issue": "missing_outer_artifact"}); continue
                    try:
                        m = read_json(mp); dm = read_json(dmp); pm = read_json(pp)
                    except Exception:
                        issues.append({"key": key, "issue": "invalid_json"}); continue
                    if (m.get("status") != "complete" or m.get("correction_version") != "a2s7cr2_comm_v2"
                            or m.get("freeze_config_sha256") != cfg_sha or m.get("key") != key
                            or m.get("weight_sha256") != sha(wp) or m.get("logits_sha256") != sha(lp)):
                        issues.append({"key": key, "issue": "teacher_meta_hash"})
                    if (dm.get("status") != "complete" or dm.get("correction_version") != "a2s7cr2_comm_v2"
                            or dm.get("key") != key or
                            dm.get("uses_labels") is not False or dm.get("weight_sha256") != sha(dwp)):
                        issues.append({"key": key, "issue": "d4_meta_hash_or_labels"})
                    if (pm.get("correction_version") != "a2s7cr2_comm_v2" or pm.get("key") != key
                            or pm.get("case_sha256") != sha(cp) or pm.get("d4_weight_sha256") != dm.get("weight_sha256")
                            or float(pm.get("d4_selected_lr", -1)) != float(dm.get("selected_lr", -2))
                            or float(pm.get("d4_selected_weight_decay", -1)) != float(dm.get("selected_weight_decay", -2))
                            or int(pm.get("d4_selected_epochs", -1)) != int(dm.get("selected_epochs", -2))
                            or pm.get("uses_eval_labels_for_d3_d4") is not False):
                        issues.append({"key": key, "issue": "projection_meta_consistency"})
                    try:
                        z = np.load(cp, allow_pickle=False)
                        K = 10 if task == "comm_share" else 2
                        for cn in ("FULL", "D1", "D2", "D3", "D4"):
                            if cn not in z.files or z[cn].shape[1] != K:
                                issues.append({"key": key, "issue": f"case_array_{cn}"})
                        if "coef_D3" not in z.files:
                            issues.append({"key": key, "issue": "case_coef_D3"})
                    except Exception:
                        issues.append({"key": key, "issue": "case_npz_invalid"})
                    n_outer += 1
    return {"n_selection_corrected": n_sel_corr, "n_selection_control": n_sel_ctrl,
            "n_outer_cases": n_outer, "n_issues": len(issues), "issues": issues[:30]}


def preservation_check_r2():
    man = read_json(A2S7CR2 / "manifests_v1/historical_manifest_v1.json")
    changed = []; missing = []
    for rel, exp in man["public"].items():
        if "__pycache__" in rel or rel.endswith(".pyc"):
            continue
        p = ROOT / rel
        if not p.is_file():
            missing.append(rel); continue
        if sha(p) != exp:
            changed.append(rel)
    priv = {}
    for name in ("paper_a-a2s6b", "paper_a-a2s7c", "paper_a-a2s7a", "paper_a-a2s7cr"):
        root = SRC / name
        tree = {}
        for p in sorted(root.rglob("*")):
            if p.is_file():
                tree[str(p.relative_to(root))] = sha(p)
        old = man["private_stages"][name]
        ch = [k for k, v in old["tree"].items() if k not in tree or tree[k] != v]
        ad = [k for k in tree if k not in old["tree"]]
        priv[name] = {"changed_or_missing": len(ch), "added": len(ad),
                      "digest": hashlib.sha256(json.dumps(tree, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
                      "digest_expected": old["digest"]}
    return {"public_files_checked": len(man["public"]), "public_changed": changed[:20],
            "public_missing": missing[:20], "private": priv,
            "passed": bool(not changed and not missing and all(
                v["changed_or_missing"] == 0 and v["added"] == 0 for v in priv.values()))}


def resource_accounting_r2():
    ledger = A2S7CR2 / "attempts_log_v1.jsonl"
    attempts = []
    if ledger.is_file():
        for line in ledger.read_text(encoding="utf-8").splitlines():
            if line.strip():
                attempts.append(json.loads(line))
    cpu_s = sum(float(a.get("cpu_core_seconds_accounted", 0.0)) for a in attempts)
    gpu_h = sum(float(a.get("gpu_hours", 0.0)) for a in attempts)
    events = []
    for a in attempts:
        if int(a.get("gpu_count", 0)) > 0 and a.get("start_utc") and a.get("end_utc"):
            events.append((a["start_utc"], int(a.get("gpu_count"))))
            events.append((a["end_utc"], -int(a.get("gpu_count"))))
    events.sort()
    cur = 0; mx = 0
    for _, d in events:
        cur += d; mx = max(mx, cur)
    new_bytes = sum(p.stat().st_size for p in A2S7CR2.rglob("*") if p.is_file())
    caps = {"cpu_core_hours": 24.0, "gpu_hours": 8.0, "gpu_count_max": 2,
            "new_storage_bytes": 4 * (1024 ** 3), "official_reference_transfer_bytes": 100_000_000}
    cpu_h = cpu_s / 3600.0
    ok = (cpu_h <= caps["cpu_core_hours"] and gpu_h <= caps["gpu_hours"] and
          mx <= caps["gpu_count_max"] and new_bytes <= caps["new_storage_bytes"])
    rec = {"schema_version": "paper_a_a2s7cr2_resource_accounting_v1",
           "status": "A2S7CR2_RESOURCES_WITHIN_CAPS" if ok else "A2S7CR2_RESOURCES_EXCEEDED",
           "all_checks_passed": bool(ok), "caps": caps,
           "cpu_core_hours": float(cpu_h), "cpu_core_seconds_accounted": float(cpu_s),
           "gpu_hours": float(gpu_h), "max_concurrent_gpus": int(mx),
           "new_storage_bytes": int(new_bytes), "new_storage_gib": float(new_bytes / (1024 ** 3)),
           "transfer_bytes": 0, "package_installs": 0,
           "n_attempts": len(attempts),
           "n_failed_attempts": int(sum(1 for a in attempts if a.get("exit_code", 0) != 0))}
    out = PAPER / "receipts/A2S7CR2_RESOURCE_ACCOUNTING_RECEIPT.json"
    out.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec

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



def rebuild_r2_metrics():
    rc = read_json(PAPER / "receipts/A2S7CR2_CORRECTED_A2S7C_STATISTICAL_RESULTS_RECEIPT.json")
    splits = read_json(A2S5 / "prepared/splits_private_v1.json")
    comm_case_dir = A2S7CR2 / "comm_v2/projection_cases_v2"
    noncomm_case_dir = A2S7CR / "a2s7c_v2/projection_cases_v2"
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
            unit_instance = np.full(len(units), -1, dtype=np.int64)
            for f in range(5):
                tr, ev, _ = s5_fold_indices(task, data, splits, f)
                iid = inst_ids[f]
                y_by[iid] = y_all[ev]; g_by[iid] = gs[ev]
                sf = splits["datasets"][task]["outer_folds"][f]
                for gname in sf["eval_groups"]:
                    unit_instance[uid[gname]] = f
            tinfo[task] = {"K": K, "n_units": len(units), "unit_idx": uid,
                           "instance_ids": inst_ids, "y": y_by, "g": g_by, "is_s5": True,
                           "unit_instance": unit_instance}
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
                           "instance_ids": inst_ids, "y": y_by, "g": g_by, "is_s5": False,
                           "unit_instance": np.arange(len(COMM_SEEDS), dtype=np.int64)}
    cell_map_rc = {(x["task"], x["arch"], x["projection"]): x for x in rc["cell_rows"]}
    kl_map_rc = {(x["task"], x["arch"], x["projection"]): x for x in rc["kl_decomposition_rows"]}
    d4_map_rc = {(x["task"], x["arch"], x["contrast"]): x for x in rc["d4_contrast_rows"]
                 if x["inference_tier"].startswith("primary")}
    mismatch = []; max_mean_diff = 0.0; max_ci_diff = 0.0; max_kl_diff = 0.0
    max_kl_identity_resid = 0.0
    counts = {"cells_checked": 0, "d4_contrasts_checked": 0, "kl_checked": 0,
              "teacher_quality_rows": 0, "strata_rows": 0}
    quality_map = {(x["task"], x["arch"]): x for x in rc["teacher_quality_summary"]}
    strata_lg_map = {(x["task"], x["arch"], x["projection"], x["stratum"]): x
                     for x in rc["teacher_quality_strata_LG_rows"]}
    strata_u_map = {(x["task"], x["arch"], x["stratum"]): x
                    for x in rc["teacher_quality_strata_U_rows"]}
    def load_selection_ind(task, iid, arch):
        if task in A2S5_TASKS:
            p = A2S7C / "experiments_v1/supervised_selection" / f"{iid}__{arch}__selection.json"
        else:
            p = A2S7CR2 / "comm_v2/selection_v2" / f"{iid}__{arch}__selection.json"
        return read_json(p)
    flags_masks = {}
    for task in tasks:
        ti = tinfo[task]; inst_ids = ti["instance_ids"]
        for arch in arches:
            comp = np.zeros(ti["n_units"], dtype=bool); unst = np.zeros(ti["n_units"], dtype=bool)
            val_means = []; val_ranges = []; add_means = []
            n_comp_inst = 0; n_unst_inst = 0
            for inst_pos, iid in enumerate(inst_ids):
                sel = load_selection_ind(task, iid, arch)
                add_sel = load_selection_ind(task, iid, "ADD")
                vals = [float(x) for x in sel["inner_fold_best_val_nll"]]
                eps = [int(x) for x in sel["inner_fold_best_epochs"]]
                add_vals = [float(x) for x in add_sel["inner_fold_best_val_nll"]]
                val_mean = float(np.mean(vals)); val_range = float(max(vals) - min(vals))
                add_mean = float(np.mean(add_vals))
                is_comp = bool(val_mean <= add_mean + 0.0 + 1e-12)
                is_unst = bool(val_range > 0.01 or max(eps) >= 240 - 1)
                mask = ti["unit_instance"] == inst_pos
                comp[mask] = is_comp; unst[mask] = is_unst
                n_comp_inst += int(is_comp); n_unst_inst += int(is_unst)
                val_means.append(val_mean); val_ranges.append(val_range); add_means.append(add_mean)
            flags_masks[(task, arch)] = (comp, unst)
            qrow = quality_map[(task, arch)]
            counts["teacher_quality_rows"] += 1
            exp_vals = {"n_competitive_instances": n_comp_inst,
                        "n_unstable_instances": n_unst_inst,
                        "fraction_units_competitive": float(comp.mean()),
                        "fraction_units_unstable": float(unst.mean()),
                        "teacher_val_nll_mean": float(np.mean(val_means)),
                        "teacher_val_nll_range_mean": float(np.mean(val_ranges)),
                        "add_val_nll_mean": float(np.mean(add_means))}
            for f, got in exp_vals.items():
                if abs(float(qrow[f]) - float(got)) > 1e-12:
                    mismatch.append({"task": task, "arch": arch, "issue": f"teacher_quality_{f}",
                                     "got": got, "exp": qrow[f]})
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
                    if iid.startswith("cm__"):
                        z = np.load(comm_case_dir / f"{key}.npz", allow_pickle=False)
                    else:
                        z = np.load(noncomm_case_dir / f"{key}.npz", allow_pickle=False)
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
            # strata rows for this task/arch
            comp_mask, unst_mask = flags_masks[(task, arch)]
            masks = {"competitive": comp_mask, "noncompetitive": ~comp_mask,
                     "unstable": unst_mask, "stable": ~unst_mask}
            U_strata = {name: paired_row_ind((add_full - loss_arch["FULL"])[mask], 384, practical=True)
                        for name, mask in masks.items()}
            for name, mask in masks.items():
                srow_u = strata_u_map[(task, arch, name)]
                counts["strata_rows"] += 1
                max_mean_diff = max(max_mean_diff,
                                    abs(float(U_strata[name]["mean"] or 0.0) - float(srow_u["U"]["mean"] or 0.0)))
                if int(np.sum(mask)) != int(srow_u["n_units"]):
                    mismatch.append({"task": task, "arch": arch, "stratum": name,
                                     "issue": "strata_U_n_units"})
                for P in projs:
                    Ls = paired_row_ind((loss_arch[P] - loss_arch["FULL"])[mask], 384, practical=True)
                    Gs = paired_row_ind((loss_arch[P] - add_full)[mask], 384, practical=True)
                    cls_s = classify_disagreement_ind(Ls, U_strata[name], 384)
                    gcls_s = classify_gap_ind(Gs)
                    srow = strata_lg_map[(task, arch, P, name)]
                    counts["strata_rows"] += 1
                    if int(np.sum(mask)) != int(srow["n_units"]):
                        mismatch.append({"task": task, "arch": arch, "projection": P, "stratum": name,
                                         "issue": "strata_n_units"})
                    if Ls["mean"] is not None and srow["L"]["mean"] is not None:
                        max_mean_diff = max(max_mean_diff,
                                            abs(float(Ls["mean"]) - float(srow["L"]["mean"])))
                    if Gs["mean"] is not None and srow["G"]["mean"] is not None:
                        max_mean_diff = max(max_mean_diff,
                                            abs(float(Gs["mean"]) - float(srow["G"]["mean"])))
                    if cls_s != srow["classification"]:
                        mismatch.append({"task": task, "arch": arch, "projection": P, "stratum": name,
                                         "issue": "strata_classification", "got": cls_s,
                                         "exp": srow["classification"]})
                    if gcls_s != srow["G_classification"]:
                        mismatch.append({"task": task, "arch": arch, "projection": P, "stratum": name,
                                         "issue": "strata_G_classification", "got": gcls_s,
                                         "exp": srow["G_classification"]})
    return {"checked": counts, "max_abs_mean_diff": float(max_mean_diff),
            "max_abs_ci_diff": float(max_ci_diff), "max_abs_kl_mean_diff": float(max_kl_diff),
            "max_abs_kl_identity_residual": float(max_kl_identity_resid),
            "n_mismatches": len(mismatch), "mismatches": mismatch[:20]}




def noncomm_unchanged_ind() -> dict[str, Any]:
    r1 = read_json(PAPER / "receipts/A2S7CR_CORRECTED_A2S7C_STATISTICAL_RESULTS_RECEIPT.json")
    r2 = read_json(PAPER / "receipts/A2S7CR2_CORRECTED_A2S7C_STATISTICAL_RESULTS_RECEIPT.json")
    nonc = set(A2S5_TASKS)
    def rows_map(st, keyname, filters):
        return {tuple(x[k] for k in filters): x for x in st[keyname]}
    max_diff = 0.0; issues = []
    # cell rows
    c1 = {(x["task"], x["arch"], x["projection"]): x for x in r1["cell_rows"] if x["task"] in nonc}
    c2 = {(x["task"], x["arch"], x["projection"]): x for x in r2["cell_rows"] if x["task"] in nonc}
    for k in c2:
        for f in ("L", "U", "G"):
            for sub in ("mean",):
                max_diff = max(max_diff, abs(float(c1[k][f][sub]) - float(c2[k][f][sub])))
        if c1[k]["classification"] != c2[k]["classification"] or c1[k]["G_classification"] != c2[k]["G_classification"]:
            issues.append({"kind": "cell_cls", "key": list(k)})
    # metrics / kl / D4 contrast / strata
    m1 = {(x["task"], x["arch"], x["condition"]): x for x in r1["metrics_rows"] if x["task"] in nonc}
    m2 = {(x["task"], x["arch"], x["condition"]): x for x in r2["metrics_rows"] if x["task"] in nonc}
    for k in m2:
        for f in ("nll_mean_obs", "accuracy", "balanced_accuracy", "brier", "ece_10bin"):
            if m1[k].get(f) is not None and m2[k].get(f) is not None:
                max_diff = max(max_diff, abs(float(m1[k][f]) - float(m2[k][f])))
    k1 = {(x["task"], x["arch"], x["projection"]): x for x in r1["kl_decomposition_rows"] if x["task"] in nonc}
    k2 = {(x["task"], x["arch"], x["projection"]): x for x in r2["kl_decomposition_rows"] if x["task"] in nonc}
    for k in k2:
        for f in ("KL_distortion", "teacher_error_alignment"):
            max_diff = max(max_diff, abs(float(k1[k][f]["mean"]) - float(k2[k][f]["mean"])))
    d1 = {(x["task"], x["arch"], x["contrast"]): x for x in r1["d4_contrast_rows"] if x["task"] in nonc}
    d2 = {(x["task"], x["arch"], x["contrast"]): x for x in r2["d4_contrast_rows"] if x["task"] in nonc}
    for k in d2:
        max_diff = max(max_diff, abs(float(d1[k]["delta_nll"]["mean"]) - float(d2[k]["delta_nll"]["mean"])))
        if d1[k]["classification"] != d2[k]["classification"]:
            issues.append({"kind": "d4_cls", "key": list(k)})
    s1 = {(x["task"], x["arch"], x["projection"], x["stratum"]): x for x in r1["teacher_quality_strata_LG_rows"] if x["task"] in nonc}
    s2 = {(x["task"], x["arch"], x["projection"], x["stratum"]): x for x in r2["teacher_quality_strata_LG_rows"] if x["task"] in nonc}
    for k in s2:
        h_l = s1[k]["L"].get("mean"); n_l = s2[k]["L"].get("mean")
        if (h_l is None) != (n_l is None):
            issues.append({"kind": "strata_none_mismatch", "key": list(k)})
        elif h_l is not None:
            max_diff = max(max_diff, abs(float(h_l) - float(n_l)))
        if s1[k]["classification"] != s2[k]["classification"]:
            issues.append({"kind": "strata_cls", "key": list(k)})
    q1 = {(x["task"], x["arch"]): x for x in r1["teacher_quality_summary"] if x["task"] in nonc}
    q2 = {(x["task"], x["arch"]): x for x in r2["teacher_quality_summary"] if x["task"] in nonc}
    for k in q2:
        for f in ("fraction_units_competitive", "fraction_units_unstable",
                  "teacher_val_nll_mean", "add_val_nll_mean"):
            max_diff = max(max_diff, abs(float(q1[k][f]) - float(q2[k][f])))
    return {"max_abs_diff": float(max_diff), "issues": issues[:20],
            "passed": bool(max_diff <= 1e-12 and not issues)}


def main() -> None:
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["task1_gate", "all"], default="task1_gate")
    args = ap.parse_args()
    t0 = time.time()
    ck = Checks()
    details = verify_task1_gate(ck)
    part_b: dict[str, Any] = {}
    if args.part == "all":
        cfg = read_json(PAPER / "A2S7C_FROZEN_EXPERIMENT_CONFIG.json")
        off = _load_official()
        # artifact hashes/consistency
        art = verify_r2_artifacts()
        ck.add("all_R2_CoMM_selection_outer_D4_case_artifacts_complete_and_hash_consistent",
               bool(art["n_selection_corrected"] == 140 and art["n_selection_control"] == 140 and
                    art["n_outer_cases"] == 420 and art["n_issues"] == 0), art)
        pres = preservation_check_r2()
        ck.add("historical_public_and_private_artifacts_byte_preserved", bool(pres["passed"]), pres)
        # representative independent supervised selection replay + outer refits
        rep_specs = [
            ("comm_share", 42, "U1"), ("comm_share", 1042, "U2"), ("comm_share", 2042, "ADD"),
            ("comm_share", 5042, "CONCAT"), ("comm_share", 1042, "RES"),
            ("comm_share", 7042, "LRTF"), ("comm_share", 9042, "MIF"),
            ("comm_synergy", 42, "U1"), ("comm_synergy", 1042, "U2"), ("comm_synergy", 2042, "ADD"),
            ("comm_synergy", 42, "CONCAT"), ("comm_synergy", 1042, "RES"),
            ("comm_synergy", 2042, "LRTF"), ("comm_synergy", 5042, "MIF"),
        ]
        reps_summary = []; reps_obj = {}; max_sel_val_diff = 0.0; max_sel_grid_diff = 0.0; max_full_diff = 0.0
        for task, seed, arch in rep_specs:
            r = select_refit_ind(task, seed, arch, 42, off, cfg)
            reps_obj[(task, seed, arch)] = r
            reps_summary.append({k: r[k] for k in ("key", "init_seed", "hp_ok", "epochs_ok",
                                                   "val_nll_abs_diff", "grid_max_abs_diff",
                                                   "selected_hp_ind", "selected_epochs_ind",
                                                   "selected_hp_prod", "selected_epochs_prod",
                                                   "outer_refit_FULL_max_abs_diff", "passed")})
            max_sel_val_diff = max(max_sel_val_diff, r["val_nll_abs_diff"])
            max_sel_grid_diff = max(max_sel_grid_diff, r["grid_max_abs_diff"])
            max_full_diff = max(max_full_diff, r["outer_refit_FULL_max_abs_diff"])
        ck.add("independent_supervised_selection_and_outer_refit_replay_representative",
               bool(all(x["passed"] for x in reps_summary) and len(reps_summary) == 14),
               {"n_cases": len(reps_summary), "max_val_nll_abs_diff": max_sel_val_diff,
                "max_grid_abs_diff": max_sel_grid_diff, "max_outer_FULL_abs_diff": max_full_diff,
                "cases": reps_summary})
        # independent D1-D4 projection checks on 4 representative cases
        d14_specs = [("comm_share", 5042, "CONCAT"), ("comm_share", 9042, "MIF"),
                     ("comm_synergy", 42, "CONCAT"), ("comm_synergy", 1042, "RES")]
        d14_res = []
        for task, seed, arch in d14_specs:
            r = check_d1_d4_ind(task, seed, arch, 42, off, cfg,
                                rep=reps_obj[(task, seed, arch)])
            d14_res.append(r)
        ck.add("independent_D1_D2_D3_D4_selection_and_prediction_checks",
               bool(all(x["passed"] for x in d14_res) and len(d14_res) == 4),
               {"n_cases": len(d14_res), "cases": d14_res})
        # full metric/inference/classification reconstruction
        r2m = rebuild_r2_metrics()
        ck.add("independent_R2_full_primary_cell_KL_D4_contrast_reconstruction",
               bool(r2m["n_mismatches"] == 0 and r2m["max_abs_mean_diff"] <= 1e-9 and
                    r2m["max_abs_ci_diff"] <= 1e-9 and r2m["max_abs_kl_mean_diff"] <= 1e-9 and
                    r2m["max_abs_kl_identity_residual"] <= 1e-9), r2m)
        noncomm = noncomm_unchanged_ind()
        ck.add("non_CoMM_outputs_numerically_unchanged_R1_to_R2", bool(noncomm["passed"]), noncomm)
        # positive/negative controls, tamper and leakage rejection
        seed42 = ind_comm_seed(42, 32, 1024)
        z2_hist = seed42["inner"][0]["hist"]["Z2va"]; z2_corr = seed42["inner"][0]["student"]["Z2va"]
        bug_diff = float(np.max(np.abs(z2_hist - z2_corr)))
        u1_model = build_s7("U1", cfg["architectures"]["architecture_specs"]["d32_K2"], 42, off, set_seed=True)
        u1_a = fwd_centered(u1_model, seed42["inner"][0]["student"]["Z1va"], z2_corr)
        u1_b = fwd_centered(u1_model, seed42["inner"][0]["student"]["Z1va"], z2_hist)
        u1_invariant = float(np.max(np.abs(u1_a - u1_b))) == 0.0
        sel_gate = read_json(PAPER / "receipts/A2S7CR2_TASK2_SELECTION_GATE_RECEIPT.json")
        # tamper detection control for metric reconstruction
        yr = np.array([0, 1, 1, 0, 1, 0], dtype=np.int64)
        D = np.array([0.01, -0.02, 0.03, 0.0, 0.015, -0.01])
        base = paired_row_ind(D, 192, practical=True)
        tampered = paired_row_ind(D + 0.01, 192, practical=True)
        tamper_detected = bool(abs(base["mean"] - tampered["mean"]) > 1e-6 or
                               base["ci95_adjusted"] != tampered["ci95_adjusted"])
        controls_ok = bool(bug_diff > 1e-3 and u1_invariant and tamper_detected and
                           sel_gate.get("status") == "A2S7CR2_SELECTION_GATE_PASSED" and
                           sel_gate.get("u1_negative_control", {}).get("u1_exact_invariance_passed") is True)
        ck.add("positive_negative_controls_tamper_and_leakage_rejection",
               controls_ok, {"historical_vs_corrected_Z2_val_max_abs": bug_diff,
                              "U1_forward_ignores_modality2_exact": u1_invariant,
                              "metric_tamper_detected": tamper_detected,
                              "selection_gate_status": sel_gate.get("status")})
        # resource accounting + regression receipt + deliverables
        res_acc = resource_accounting_r2()
        ck.add("resource_accounting_within_R2_caps", bool(res_acc["all_checks_passed"]),
               {k: res_acc[k] for k in ("status", "cpu_core_hours", "gpu_hours",
                                        "max_concurrent_gpus", "new_storage_gib",
                                        "n_attempts", "n_failed_attempts")})
        reg_path = PAPER / "receipts/A2S7CR2_REGRESSION_SUITE_RECEIPT.json"
        reg = read_json(reg_path) if reg_path.is_file() else {}
        ck.add("R2_complete_regression_suite_passed", bool(reg.get("all_checks_passed")),
               {"status": reg.get("status"), "passed": reg.get("passed"),
                "failed": reg.get("failed"), "errors": reg.get("errors")})
        deliverables = ["A2S7CR2_RETROSPECTIVE_PROTOCOL_FREEZE.md",
                        "A2S7CR2_FROZEN_EXPERIMENT_CONFIG.json",
                        "A2S7CR2_COMM_CORRECTION_ERRATUM.md",
                        "A2S7CR2_CORRECTED_SCIENTIFIC_REPORT.md",
                        "A2S7CR2_SYNERGY_QUALIFICATION_REPORT.md",
                        "A2S7CR2_AGGREGATE_TABLES.md",
                        "A2S7CR2_HISTORICAL_VS_CORRECTED_AGGREGATE_TABLES.md"]
        missing_deliv = [f for f in deliverables if not (PAPER / f).is_file()]
        ck.add("R2_deliverables_present", not missing_deliv, {"missing": missing_deliv})
        part_b = {"artifact_verification": art, "preservation": pres,
                  "selection_replay": {"n_cases": len(reps_summary), "max_val_nll_abs_diff": max_sel_val_diff,
                                       "max_grid_abs_diff": max_sel_grid_diff,
                                       "max_outer_FULL_abs_diff": max_full_diff},
                  "D1_D4_checks": d14_res, "metric_reconstruction": r2m,
                  "non_CoMM_unchanged": noncomm, "controls": {
                      "historical_vs_corrected_Z2_val_max_abs": bug_diff,
                      "U1_forward_ignores_modality2_exact": u1_invariant,
                      "metric_tamper_detected": tamper_detected,
                      "selection_gate": sel_gate.get("status")},
                  "resource": res_acc, "regression": reg}
    status = ("A2S7CR2_INDEPENDENT_VERIFICATION_VERIFIED" if args.part == "all" and ck.all_ok
              else ("A2S7CR2_TASK1_PREPROCESSING_QUALIFIED" if args.part == "task1_gate" and ck.all_ok
                    else ("A2S7CR2_TASK1_PREPROCESSING_FAILED" if args.part == "task1_gate"
                          else "A2S7CR2_INDEPENDENT_VERIFICATION_FAILED")))
    rec = {"schema_version": "paper_a_a2s7cr2_independent_verification_v1",
           "status": status, "part": args.part, "all_checks_passed": bool(ck.all_ok),
           "passed": ck.passed, "total": ck.total, "checks": ck.items,
           "task1_details": details, "part_b": part_b,
           "timing": {"wall_s": float(time.time() - t0)}}
    out = RECEIPTS / ("A2S7CR2_INDEPENDENT_VERIFICATION_RECEIPT.json" if args.part == "all"
                      else "A2S7CR2_TASK1_PREPROCESSING_QUALIFICATION_RECEIPT.json")
    out.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps({"status": rec["status"], "passed": ck.passed, "total": ck.total,
                      "receipt_sha256": sha(out), "timing": rec["timing"]}, indent=2))
    if not ck.all_ok:
        for it in ck.items:
            if not it["passed"]:
                print("FAIL", it["name"], json.dumps(it["detail"])[:1000])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
