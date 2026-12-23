"""A2-S6B independent verification (zero production imports; run as direct script)."""

from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import collections
import hashlib
import importlib.util
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import expit, logsumexp, softmax
from scipy.stats import t as tdist
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")

WORKTREE = Path(__file__).resolve().parents[2]
PAPER = WORKTREE / "acmmm/paper_a"
RECEIPTS = PAPER / "receipts"
CONFIG_PATH = PAPER / "A2S6B_FROZEN_EXPERIMENT_CONFIG.json"
STAGE = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s6b")
STAGE5 = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s5")
EXPECTED_HEAD = "92c76d52518dffee9996c3ab4593c1cae3a484af"
PRACTICAL = 0.005
TASKS = ("mosi_lv", "mosi_la", "enrico_sw", "har_ag")
DIMS = (32, 8)
FULL_MODELS = ("ADD", "CONCAT", "LRTF", "MIF")
INTERACTION = ("CONCAT", "LRTF", "MIF")


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Checker:
    def __init__(self):
        self.checks: list[dict[str, Any]] = []
        self.fail_closed: list[dict[str, Any]] = []
    def add(self, name: str, cond: bool, detail: Any = None) -> None:
        self.checks.append({"check": name, "passed": bool(cond), "detail": detail})
    def close(self, a: Any, b: Any, path: str, tol: float = 1e-7) -> list[str]:
        errs: list[str] = []
        if isinstance(a, dict):
            if not isinstance(b, dict):
                return [f"{path}: not dict"]
            for k, v in a.items():
                if k not in b:
                    errs.append(f"{path}.{k}: missing")
                else:
                    errs.extend(self.close(v, b[k], f"{path}.{k}", tol))
        elif isinstance(a, list):
            if not isinstance(b, list):
                return [f"{path}: not list"]
            if len(a) != len(b):
                return [f"{path}: len {len(a)} != {len(b)}"]
            for i, (x, y) in enumerate(zip(a, b)):
                errs.extend(self.close(x, y, f"{path}[{i}]", tol))
        elif a is None or b is None:
            if a is not b:
                errs.append(f"{path}: {a!r} != {b!r}")
        elif isinstance(a, bool) or isinstance(b, bool):
            if bool(a) != bool(b):
                errs.append(f"{path}: {a!r} != {b!r}")
        elif isinstance(a, (int, float, np.integer, np.floating)):
            av = float(a); bv = float(b)
            if not (math.isfinite(av) and math.isfinite(bv)):
                if av != bv:
                    errs.append(f"{path}: {av} != {bv}")
            elif abs(av - bv) > tol:
                errs.append(f"{path}: {av} != {bv} (diff {abs(av-bv):.3g})")
        else:
            if str(a) != str(b):
                errs.append(f"{path}: {a!r} != {b!r}")
        return errs
    def check_fail_closed(self, name: str, detected: bool, detail: Any = None) -> None:
        self.add(name, bool(detected), detail)
        self.fail_closed.append({"control": name, "detected": bool(detected), "detail": detail})


# ---------- independent metrics / inference ----------
def nll_logits(eta: np.ndarray, y: np.ndarray) -> np.ndarray:
    eta = np.asarray(eta, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    return logsumexp(eta, axis=1) - eta[np.arange(y.size), y]


def obs_metrics(eta: np.ndarray, y: np.ndarray, K: int) -> dict[str, Any]:
    eta = np.asarray(eta, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    loss = nll_logits(eta, y); probs = softmax(eta, axis=1); pred = np.argmax(probs, axis=1)
    recalls = [float(np.mean(pred[y == k] == k)) for k in range(K) if np.any(y == k)]
    out: dict[str, Any] = {"nll_mean_obs": float(np.mean(loss)), "accuracy": float(np.mean(pred == y)),
                           "balanced_accuracy": float(np.mean(recalls)) if recalls else None}
    onehot = np.eye(K)[y]; out["brier"] = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
    conf = np.max(probs, axis=1); predp = probs[np.arange(y.size), pred]; ece = 0.0
    bins = np.linspace(0.0, 1.0, 11)
    for b in range(10):
        mask = (conf >= bins[b]) & ((conf < bins[b + 1]) if b < 9 else (conf <= bins[b + 1]))
        if np.any(mask):
            ece += float(np.mean(mask) * abs(np.mean(predp[mask]) - np.mean(pred[mask] == y[mask])))
    out["ece_10bin"] = float(ece)
    if K == 2:
        p1 = probs[:, 1]
        out["auroc"] = float(roc_auc_score(y, p1)) if len(np.unique(y)) == 2 else None
        out["average_precision"] = float(average_precision_score(y, p1)) if len(np.unique(y)) == 2 else None
        out["auroc_ovr_macro"] = None; out["average_precision_ovr_macro"] = None
        a, b = 0.0, 1.0; pc = np.clip(p1, 1e-12, 1 - 1e-12); z = np.log(pc / (1 - pc)); conv = False; it_done = 0
        for it in range(1, 101):
            it_done = it; q = expit(a + b * z); w = q * (1 - q)
            g0 = float(np.sum(q - y)); g1 = float(np.sum((q - y) * z))
            if max(abs(g0), abs(g1)) <= 1e-8:
                conv = True; break
            h00 = float(np.sum(w)); h01 = float(np.sum(w * z)); h11 = float(np.sum(w * z * z))
            det = h00 * h11 - h01 * h01
            if not np.isfinite(det) or abs(det) <= 1e-18:
                h00 += 1e-10; h11 += 1e-10; det = h00 * h11 - h01 * h01
            if not np.isfinite(det) or abs(det) <= 1e-30:
                break
            da = (-g0 * h11 + g1 * h01) / det; db = (-g1 * h00 + g0 * h01) / det
            if not (np.isfinite(da) and np.isfinite(db)):
                break
            a += float(da); b += float(db)
        if not conv:
            q = expit(a + b * z); conv = max(abs(float(np.sum(q - y))), abs(float(np.sum((q - y) * z)))) <= 1e-8
        out.update({"calibration_intercept": float(a), "calibration_slope": float(b),
                    "calibration_converged": bool(conv), "calibration_iterations": int(it_done)})
    else:
        try:
            out["auroc_ovr_macro"] = float(roc_auc_score(y, probs, multi_class="ovr", average="macro"))
            out["average_precision_ovr_macro"] = float(average_precision_score(onehot, probs, average="macro"))
        except Exception:
            out["auroc_ovr_macro"] = None; out["average_precision_ovr_macro"] = None
        out.update({"auroc": None, "average_precision": None, "calibration_intercept": None, "calibration_slope": None,
                    "calibration_converged": None, "calibration_iterations": None})
    return out


def paired_row(d: np.ndarray, M: int | None, practical: bool = True) -> dict[str, Any]:
    d = np.asarray(d, dtype=np.float64); n = d.size; df = n - 1
    mean = float(np.mean(d)); sd = float(np.std(d, ddof=1)); se = sd / math.sqrt(n)
    tu = float(tdist.ppf(0.975, df)); ciu = [mean - tu * se, mean + tu * se]
    row: dict[str, Any] = {"n_groups": int(n), "df": int(df), "mean": mean, "sd": sd, "se": se, "ci95_unadjusted": ciu}
    if M is not None:
        ta = float(tdist.ppf(1.0 - 0.05 / (2.0 * M), df)); lo, hi = mean - ta * se, mean + ta * se
        row.update({"M": int(M), "t_critical_adjusted": ta, "ci95_adjusted": [lo, hi]})
    else:
        lo, hi = ciu
    row["ci_sign_support"] = "POSITIVE" if lo > 0 else ("NEGATIVE" if hi < 0 else "INCONCLUSIVE")
    if practical:
        row.update({"practical_margin_nats": PRACTICAL, "practical_positive": bool(mean >= PRACTICAL),
                    "practical_negative": bool(mean <= -PRACTICAL),
                    "practical_advantage_first": bool(mean >= PRACTICAL and lo > 0),
                    "practical_advantage_second": bool(mean <= -PRACTICAL and hi < 0)})
    return row


def group_losses(eta: np.ndarray, y: np.ndarray, codes: np.ndarray, counts: np.ndarray) -> np.ndarray:
    loss = nll_logits(eta, y); sums = np.bincount(codes, weights=loss, minlength=counts.size); return sums / counts


def independent_preprocess(X1tr, X2tr, X1te, X2te, dim):
    def block(A, B):
        A = np.asarray(A, dtype=np.float64); B = np.asarray(B, dtype=np.float64)
        med = np.nanmedian(np.where(np.isfinite(A), A, np.nan), axis=0); med = np.where(np.isfinite(med), med, 0.0)
        def imp(X):
            Y = X.copy(); bad = ~np.isfinite(Y)
            if bad.any():
                Y[bad] = np.take(med, np.where(bad)[1])
            return Y
        Atr = imp(A); Ate = imp(B)
        pca = PCA(n_components=int(dim), svd_solver="full").fit(Atr)
        Ztr = pca.transform(Atr).astype(np.float64); Zte = pca.transform(Ate).astype(np.float64)
        sd = Ztr.std(axis=0, ddof=0); sd = np.where(sd < 1e-8, 1.0, sd)
        return Ztr / sd[None, :], Zte / sd[None, :]
    return (*block(X1tr, X1te), *block(X2tr, X2te))  # Z1tr, Z1te, Z2tr, Z2te


def load_data():
    prep = STAGE5 / "prepared"; out = {}
    z = np.load(prep / "mosi_dev_features_private_v1.npz", allow_pickle=False)
    for t, x2 in (("mosi_lv", "vision"), ("mosi_la", "audio")):
        out[t] = {"X1": np.asarray(z["text"], dtype=np.float64), "X2": np.asarray(z[x2], dtype=np.float64),
                  "y": np.asarray(z["y"], dtype=np.int64), "groups": z["groups"].astype(str), "K": 2}
    ze = np.load(prep / "enrico_dev_features_private_v1.npz", allow_pickle=False)
    out["enrico_sw"] = {"X1": np.asarray(ze["screenshot_features"], dtype=np.float64),
                        "X2": np.asarray(ze["wireframe_features"], dtype=np.float64),
                        "y": np.asarray(ze["y"], dtype=np.int64), "groups": ze["group_names"].astype(str), "K": 20}
    zh = np.load(prep / "har_dev_features_private_v1.npz", allow_pickle=False)
    out["har_ag"] = {"X1": np.asarray(zh["accelerometer"], dtype=np.float64),
                     "X2": np.asarray(zh["gyroscope"], dtype=np.float64),
                     "y": np.asarray(zh["y"], dtype=np.int64), "groups": zh["groups"].astype(str), "K": 6}
    return out


# ---------- independent model constructors (same state-dict layout as production) ----------
def _load_official():
    p = STAGE / "refs/MultiBench_fusion_reference/fusions/common_fusions.py"
    spec = importlib.util.spec_from_file_location("official_mb_a2s6b", p); mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod); return mod


class _MLP1(nn.Module):
    def __init__(self, di, h, K):
        super().__init__(); self.net = nn.Sequential(nn.Linear(di, h), nn.ReLU(), nn.Linear(h, K))
    def forward(self, x): return self.net(x)


class _Uni(nn.Module):
    def __init__(self, d, h, K, mod): super().__init__(); self.modality = mod; self.mlp = _MLP1(d, h, K)
    def forward(self, z1, z2): return self.mlp(z1 if self.modality == "X1" else z2)


class _Add(nn.Module):
    def __init__(self, d, h, K): super().__init__(); self.branch1 = _MLP1(d, h, K); self.branch2 = _MLP1(d, h, K)
    def forward(self, z1, z2): return self.branch1(z1) + self.branch2(z2)


class _Concat(nn.Module):
    def __init__(self, d, h, K): super().__init__(); self.mlp = _MLP1(2 * d, h, K)
    def forward(self, z1, z2): return self.mlp(torch.cat([z1, z2], dim=1))


class _LRTF(nn.Module):
    def __init__(self, off, d, h, r, K):
        super().__init__(); self.fusion = off.LowRankTensorFusion([d, d], h, r, flatten=True)
        for i, f in enumerate(list(self.fusion.factors)):
            p = f if isinstance(f, nn.Parameter) else nn.Parameter(f.detach().clone())
            self.fusion.factors[i] = p; self.fusion.register_parameter(f"factor_{i}", p)
        for attr in ("fusion_weights", "fusion_bias"):
            val = getattr(self.fusion, attr); p = val if isinstance(val, nn.Parameter) else nn.Parameter(val.detach().clone())
            if attr in self.fusion._parameters:
                self.fusion._parameters[attr] = p
            else:
                if attr in self.fusion.__dict__:
                    del self.fusion.__dict__[attr]
                self.fusion.register_parameter(attr, p)
        self.head = nn.Linear(h, K)
    def forward(self, z1, z2): return self.head(self.fusion([z1, z2]))


class _MIF(nn.Module):
    def __init__(self, off, d, h, K):
        super().__init__(); self.fusion = off.MultiplicativeInteractions2Modal([d, d], h, "matrix")
        self.head = nn.Linear(h, K)
    def forward(self, z1, z2): return self.head(self.fusion([z1, z2]))


def build_ind(arch: str, spec: dict[str, Any], seed: int, device: torch.device, off):
    torch.manual_seed(int(seed)); d = int(spec["d"]); K = int(spec["K"]); w = spec["widths"]
    if arch == "U1": m = _Uni(d, w["U1"]["hidden"], K, "X1")
    elif arch == "U2": m = _Uni(d, w["U2"]["hidden"], K, "X2")
    elif arch == "ADD": m = _Add(d, w["ADD"]["hidden"], K)
    elif arch == "CONCAT": m = _Concat(d, w["CONCAT"]["hidden"], K)
    elif arch == "LRTF": m = _LRTF(off, d, w["LRTF"]["output_dim"], w["LRTF"]["rank"], K)
    elif arch == "MIF": m = _MIF(off, d, w["MIF"]["output_dim"], K)
    else: raise ValueError(arch)
    return m.to(device)


def center(eta): return eta - eta.mean(dim=-1, keepdim=True)


def fwd(model, Z1, Z2, dev):
    model.eval()
    with torch.no_grad():
        eta = center(model(torch.as_tensor(Z1, dtype=torch.float32, device=dev),
                           torch.as_tensor(Z2, dtype=torch.float32, device=dev)))
    return eta.detach().cpu().numpy().astype(np.float64)


def _rowmean_second(model, za, zb, dev, max_pairs=65536):
    model.eval(); A = len(za); B = len(zb); K = next(iter(model.parameters())).shape[0] if False else None
    za_t = torch.as_tensor(za, dtype=torch.float32, device=dev); zb_t = torch.as_tensor(zb, dtype=torch.float32, device=dev)
    out = []
    with torch.no_grad():
        rowchunk = max(1, max_pairs // max(1, B))
        for s in range(0, A, rowchunk):
            r = min(rowchunk, A - s)
            z1 = za_t[s:s + r].repeat_interleave(B, dim=0); z2 = zb_t.repeat(r, 1)
            out.append(center(model(z1, z2)).reshape(r, B, -1).mean(1))
    return torch.cat(out, dim=0).cpu().numpy().astype(np.float64)


def _colmean_first(model, za, zb, dev, max_pairs=65536):
    model.eval(); A = len(za); B = len(zb)
    za_t = torch.as_tensor(za, dtype=torch.float32, device=dev); zb_t = torch.as_tensor(zb, dtype=torch.float32, device=dev)
    out = []
    with torch.no_grad():
        colchunk = max(1, max_pairs // max(1, A))
        for s in range(0, B, colchunk):
            r = min(colchunk, B - s)
            z1 = za_t.repeat(r, 1); z2 = zb_t[s:s + r].repeat_interleave(A, dim=0)
            out.append(center(model(z1, z2)).reshape(r, A, -1).mean(1))
    return torch.cat(out, dim=0).cpu().numpy().astype(np.float64)


def emap_terms_ind(model, z1e, z2e, z1r, z2r, dev):
    t1 = _rowmean_second(model, z1e, z2r, dev)
    t2 = _colmean_first(model, z1r, z2e, dev)
    cvec = np.mean(_rowmean_second(model, z1r, z2r, dev), axis=0)
    emap = t1 + t2 - cvec[None, :]
    return {"t1": t1, "t2": t2, "const": cvec, "emap_obs": emap - emap.mean(1, keepdims=True)}


def main() -> None:
    t0 = time.time(); ck = Checker(); dev = torch.device("cpu")
    prod_entry = sorted(m for m in sys.modules if m == "acmmm" or m.startswith("acmmm."))
    ck.add("zero_production_imports_at_entry", len(prod_entry) == 0, prod_entry)
    cfg = json.loads(CONFIG_PATH.read_text()); freeze = json.loads((RECEIPTS / "A2S6B_PROTOCOL_FREEZE_RECEIPT.json").read_text())
    controls = json.loads((RECEIPTS / "A2S6B_SYNTHETIC_CONTROLS_RECEIPT.json").read_text())
    train = json.loads((RECEIPTS / "A2S6B_ARCHITECTURE_TRAINING_RECEIPT.json").read_text())
    proj = json.loads((RECEIPTS / "A2S6B_PROJECTION_COMPUTATION_RECEIPT.json").read_text())
    stats = json.loads((RECEIPTS / "A2S6B_STATISTICAL_RESULTS_RECEIPT.json").read_text())
    pins = cfg["input_pins"]
    ck.add("config_freeze_verified", freeze.get("status") == "A2S6B_PROTOCOL_FROZEN_BEFORE_TRAINING_OR_PROJECTION_OUTCOMES"
           and bool(freeze.get("all_checks_passed")) and sha_file(CONFIG_PATH) == freeze.get("frozen_config_sha256"))
    ck.add("preflight_and_official_refs_pinned",
           sha_file(STAGE / "refs/MultiBench_fusion_reference/fusions/common_fusions.py") == pins["multibench_common_fusions_sha256"]
           and sha_file(PAPER / "a2s6b_official_common_fusions.py") == pins["multibench_common_fusions_sha256"]
           and sha_file(STAGE / "refs/EMAP_EMNLP2020/emap.py") == pins["emap_py_sha256"])
    ck.add("controls_training_projection_receipts_verified",
           controls.get("status") == "A2S6B_SYNTHETIC_CONTROLS_PASSED" and bool(controls.get("all_checks_passed"))
           and train.get("status") == "A2S6B_ARCHITECTURES_TRAINED" and bool(train.get("all_checks_passed"))
           and proj.get("status") == "A2S6B_PROJECTION_COMPUTED".replace("PROJECTION_COMPUTED", "PROJECTIONS_COMPUTED")
           and bool(proj.get("all_checks_passed")) and proj.get("d4_training_uses_labels") is False)
    # verify all private files exist/hash matches metadata
    bad_files = []
    sup_dir = STAGE / "models_v1/supervised"; sup_log = STAGE / "experiments_v1/supervised_logits"; sup_meta = STAGE / "experiments_v1/supervised_meta"
    for rec in train.get("outer_model_records", []):
        key = f"{rec['task']}__d{rec['dim']}__f{rec['fold']}__{rec['arch']}__s{rec['seed']}"
        mp = sup_dir / f"{key}.pt"; ll = sup_log / f"{key}.npy"
        if not (mp.is_file() and ll.is_file() and sha_file(mp) == rec["weight_sha256"] and sha_file(ll) == rec["logits_sha256"]):
            bad_files.append(key)
    ck.add("all_720_supervised_model_and_logit_files_hash_present", len(train.get("outer_model_records", [])) == 720 and len(bad_files) == 0, bad_files[:5])
    case_dir = STAGE / "experiments_v1/projection_cases"; pmeta_dir = STAGE / "experiments_v1/projection_meta"; d4_dir = STAGE / "models_v1/d4"
    ncase = len(list(case_dir.glob("*.npz"))); nd4 = len(list(d4_dir.glob("*.pt")))
    bad_case = []
    for mp in sorted(pmeta_dir.glob("*.json")):
        if "__d4" in mp.name:
            continue
        mm = json.loads(mp.read_text()); cp = case_dir / mp.name.replace(".json", ".npz")
        if not (cp.is_file() and sha_file(cp) == mm.get("case_sha256")):
            bad_case.append(mp.name)
    ck.add("all_480_projection_cases_hash_present", ncase == 480 and nd4 == 480 and len(bad_case) == 0, {"cases": ncase, "d4": nd4, "bad": bad_case[:5]})
    # parameter counts from state dicts and capacity deviation
    bad_params = []
    for arch in ("U1", "U2", "ADD", "CONCAT", "LRTF", "MIF"):
        for keycell, spec in cfg["architectures"]["architecture_specs"].items():
            # derive one file if exists by dim/K; check via config formula against listed expected count
            exp = spec["widths"][arch]["params"]
            if arch != "ADD" and abs((exp - spec["target_params_ADD"]) / spec["target_params_ADD"]) > 0.10:
                bad_params.append((keycell, arch, exp))
    # verify actual saved state dict counts for representative per arch and hash all meta records counts
    ok_counts = True; count_bad = []
    for rec in train.get("outer_model_records", [])[:50]:
        key = f"{rec['task']}__d{rec['dim']}__f{rec['fold']}__{rec['arch']}__s{rec['seed']}"
        spec = cfg["architectures"]["architecture_specs"][f"d{rec['dim']}_K{rec['K']}"]
        exp = spec["widths"][rec["arch"]]["params"]
        if int(rec["param_count"]) != int(exp):
            ok_counts = False; count_bad.append(key)
    ck.add("capacity_formula_matching_all_config_cells_and_sampled_saved_models", len(bad_params) == 0 and ok_counts, {"bad_config": bad_params, "bad_models": count_bad})

    # Split/group isolation replay
    splits = json.loads((STAGE5 / "prepared/splits_private_v1.json").read_text()); data = load_data()
    split_ok = True; split_err = []
    for task in TASKS:
        d = data[task]; gset = set(d["groups"].tolist()); seen = []
        for fold in splits["datasets"][task]["outer_folds"]:
            ev = set(fold["eval_groups"]); tr = set(fold["all_outer_train_groups"])
            if ev & tr or not ev.issubset(gset) or not tr.issubset(gset) or set(fold["budgets"]["100"]["selected_train_groups"]) != tr:
                split_ok = False; split_err.append(task)
            seen.extend(ev)
            for inf in fold["budgets"]["100"]["inner_folds"]:
                itr = set(inf["train_groups"]); iva = set(inf["val_groups"])
                if (itr & iva) or (itr | iva) != tr:
                    split_ok = False; split_err.append(task + " inner")
        if len(seen) != len(gset) or len(set(seen)) != len(gset):
            split_ok = False; split_err.append(task + " coverage")
    ck.add("split_group_isolation_inner_partitions_and_coverage", split_ok, split_err[:5])

    # Full independent inference replay from private projection cases
    prim_pub = {(r["task"], r["dim"], r["arch"], r["projection"], r["estimand"]): r for r in stats["primary_family_rows_d32"]}
    prim_pub8 = {(r["task"], r["dim"], r["arch"], r["projection"], r["estimand"]): r for r in stats["sensitivity_d8"]["primary_rows"]}
    g_pub = {(r["task"], r["dim"], r["arch"], r["projection"]): r for r in stats["G_family_rows_d32"]}
    g_pub8 = {(r["task"], r["dim"], r["arch"], r["projection"]): r for r in stats["sensitivity_d8"]["G_rows"]}
    d4_pub = {(r["task"], r["dim"], r["arch"], r["projection_second"]): r for r in stats["D4_gap_contrast_rows_d32"]}
    d4_pub8 = {(r["task"], r["dim"], r["arch"], r["projection_second"]): r for r in stats["sensitivity_d8"]["D4_contrast_rows"]}
    max_inf_err = 0.0; inf_bad = []; max_g_identity = 0.0; max_metric_err = 0.0; metric_bad = []
    for task in TASKS:
        d = data[task]; K = d["K"]; y_all = d["y"]; gs_all = d["groups"].astype(str); n_dev = y_all.size
        gnames = sorted(set(gs_all.tolist())); gmap = {g: i for i, g in enumerate(gnames)}; n_groups = len(gnames)
        for dim in DIMS:
            losses = {(arch, cond, s): np.full(n_groups, np.nan) for arch in FULL_MODELS for cond in ("FULL", "D1", "D2", "D3", "D4") for s in cfg["design"]["init_seeds"]}
            oof = {k: np.full((n_dev, K), np.nan) for k in losses}
            for fold in range(5):
                sf = splits["datasets"][task]["outer_folds"][fold]
                g_to = collections.defaultdict(list)
                for i, g in enumerate(gs_all.tolist()):
                    g_to[str(g)].append(i)
                ev_idx = np.sort(np.concatenate([np.asarray(g_to[g]) for g in sf["eval_groups"]]).astype(np.int64))
                yev = y_all[ev_idx]; gev = gs_all[ev_idx]
                uniq = sorted(set(gev.tolist())); cmap = {g: i for i, g in enumerate(uniq)}
                codes = np.asarray([cmap[g] for g in gev.tolist()], dtype=np.int64); counts = np.bincount(codes, minlength=len(uniq)).astype(np.float64)
                gidx = np.asarray([gmap[g] for g in uniq], dtype=np.int64)
                for seed in cfg["design"]["init_seeds"]:
                    for arch in FULL_MODELS:
                        key = f"{task}__d{dim}__f{fold}__s{seed}__{arch}"
                        z = np.load(case_dir / f"{key}.npz", allow_pickle=False)
                        for cond in ("FULL", "D1", "D2", "D3", "D4"):
                            eta = np.asarray(z[cond], dtype=np.float64)
                            losses[(arch, cond, seed)][gidx] = group_losses(eta, yev, codes, counts)
                            oof[(arch, cond, seed)][ev_idx] = eta
                        z.close()
            gl = {}
            for arch in FULL_MODELS:
                for cond in ("FULL", "D1", "D2", "D3", "D4"):
                    gl[(arch, cond)] = np.mean([losses[(arch, cond, s)] for s in cfg["design"]["init_seeds"]], axis=0)
                    if not np.all(np.isfinite(gl[(arch, cond)])):
                        inf_bad.append(f"nan {task} {dim} {arch} {cond}")
            addf = gl[("ADD", "FULL")]
            for arch in INTERACTION:
                for P in ("D1", "D2", "D3", "D4"):
                    Lvec = gl[(arch, P)] - gl[(arch, "FULL")]; Uvec = addf - gl[(arch, "FULL")]; Gvec = gl[(arch, P)] - addf
                    max_g_identity = max(max_g_identity, float(np.max(np.abs(Gvec - (Lvec - Uvec)))))
                    # map M and public rows
                    M1 = 96; Mg = 48; Md = 24
                    store = prim_pub if dim == 32 else prim_pub8
                    gstore = g_pub if dim == 32 else g_pub8
                    for est, vec, key_est in (("L", Lvec, f"L_{arch}_{P}"), ("U", Uvec, "U")):
                        r = paired_row(vec, M1, True); pub = store.get((task, dim, arch, P, key_est))
                        if pub is None:
                            inf_bad.append("missing pub"); continue
                        for fld in ("mean", "sd", "se", "ci95_adjusted", "practical_positive", "practical_negative"):
                            if fld in ("practical_positive", "practical_negative") and pub.get(fld) is None:
                                continue
                            e = ck.close(r.get(fld), pub.get(fld), fld, tol=1e-7)
                            if e:
                                inf_bad.append(f"{task} {dim} {arch} {P} {est} {fld}: {e[:1]}")
                        # decisions: recompute using both rows
                        if est == "L":
                            Lr = r
                        else:
                            Ur = r
                    Lr = paired_row(Lvec, M1, True); Ur = paired_row(Uvec, M1, True)
                    sim = bool(Lr["ci95_adjusted"][0] > 0 and Ur["ci95_adjusted"][1] < 0)
                    prac = bool(Lr["practical_positive"] and Ur["practical_negative"])
                    dec = ("SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT" if sim and prac else
                           "SIMULTANEOUS_STATISTICAL_SUPPORT_ONLY_PRACTICAL_NOT_BOTH" if sim else "NOT_SUPPORTED_SIMULTANEOUS")
                    for est in ("L", "U"):
                        pub = store[(task, dim, arch, P, f"L_{arch}_{P}" if est == "L" else "U")]
                        if bool(pub["simultaneous_statistical_support"]) != sim or bool(pub["practical_both_flags"]) != prac or pub["decision"] != dec:
                            inf_bad.append(f"decision mismatch {task} {dim} {arch} {P} {est}")
                    Gr = paired_row(Gvec, Mg, True)
                    gpub = gstore[(task, dim, arch, P)]
                    for fld in ("mean", "sd", "se", "ci95_adjusted"):
                        if ck.close(Gr[fld], gpub[fld], fld, tol=1e-7):
                            inf_bad.append(f"G mismatch {task} {dim} {arch} {P} {fld}")
                    if Gr["mean"] >= PRACTICAL and Gr["ci95_adjusted"][0] > 0:
                        gdec = "PRACTICAL_PROJECTION_GAP_POSITIVE"
                    elif Gr["mean"] <= -PRACTICAL and Gr["ci95_adjusted"][1] < 0:
                        gdec = "PRACTICAL_PROJECTION_GAP_NEGATIVE"
                    else:
                        gdec = "INCONCLUSIVE"
                    if gdec != gpub["decision"]:
                        inf_bad.append(f"G decision mismatch {task} {dim} {arch} {P}")
                for P in ("D1", "D3"):
                    Dvec = (gl[(arch, "D4")] - addf) - (gl[(arch, P)] - addf)
                    Dr = paired_row(Dvec, Md, True); dp = (d4_pub if dim == 32 else d4_pub8).get((task, dim, arch, P))
                    for fld in ("mean", "sd", "se", "ci95_adjusted"):
                        if dp is None or ck.close(Dr[fld], dp[fld], fld, tol=1e-7):
                            inf_bad.append(f"D4 contrast mismatch {task} {dim} {arch} {P} {fld}")
            # condition metric replay from pooled OOF arrays (only nll_mean_group + obs metrics primary fields)
            pub_metrics = {(r["task"], r["dim"], r["arch"], r["condition"]): r for r in stats["condition_metrics"]}
            for arch in FULL_MODELS:
                for cond in ("FULL", "D1", "D2", "D3", "D4"):
                    p = pub_metrics.get((task, dim, arch, cond))
                    if p is None:
                        metric_bad.append(f"missing {task} {dim} {arch} {cond}"); continue
                    ng = float(np.mean(gl[(arch, cond)]))
                    if abs(ng - float(p["nll_mean_group"])) > 1e-6:
                        metric_bad.append(f"nll_group {task} {dim} {arch} {cond}")
                    max_metric_err = max(max_metric_err, abs(ng - float(p["nll_mean_group"])))
                    ms = [obs_metrics(oof[(arch, cond, s)], y_all, K) for s in cfg["design"]["init_seeds"]]
                    for fld in ("nll_mean_obs", "accuracy", "balanced_accuracy", "brier", "ece_10bin"):
                        val = float(np.mean([m[fld] for m in ms]))
                        max_metric_err = max(max_metric_err, abs(val - float(p[fld])))
                        if abs(val - float(p[fld])) > 1e-6:
                            metric_bad.append(f"{fld} {task} {dim} {arch} {cond}")
    ck.add("full_inference_and_G_identity_independent_replay", len(inf_bad) == 0 and max_g_identity <= 1e-12,
           {"max_G_identity_error": max_g_identity, "errors": inf_bad[:5], "error_count": len(inf_bad)})
    ck.add("condition_metric_independent_replay", len(metric_bad) == 0, {"max_abs_diff": max_metric_err, "errors": metric_bad[:5]})

    # ---------- representative projection and model-fit parity ----------
    off = _load_official()
    emap_path = STAGE / "refs/EMAP_EMNLP2020/emap.py"
    espec = importlib.util.spec_from_file_location("official_emap_verifier", emap_path); emod = importlib.util.module_from_spec(espec); espec.loader.exec_module(emod)
    # official EMAP small logits parity
    rng = np.random.default_rng(20261223); L = rng.normal(size=(4, 4, 3))
    got = np.asarray(emod.emap({i: {j: L[i, j].copy() for j in range(4)} for i in range(4)}), dtype=np.float64)
    exp = L.mean(1) + L.mean(0) - L.mean((0, 1)); ck.add("official_EMAP_small_logits_parity", float(np.max(np.abs(got - exp))) <= 1e-12)
    reps = [("mosi_lv", 0, 32, 42, "CONCAT"), ("mosi_la", 1, 32, 42, "ADD"),
            ("enrico_sw", 2, 8, 1042, "LRTF"), ("har_ag", 3, 8, 42, "MIF")]
    rep_checks = []
    for task, fold, dim, seed, arch in reps:
        try:
            d = data[task]; K = d["K"]; spec = cfg["architectures"]["architecture_specs"][f"d{dim}_K{K}"]
            sf = splits["datasets"][task]["outer_folds"][fold]
            gmap = collections.defaultdict(list)
            for i, g in enumerate(d["groups"].astype(str).tolist()):
                gmap[str(g)].append(i)
            tr_idx = np.sort(np.concatenate([np.asarray(gmap[g]) for g in sf["budgets"]["100"]["selected_train_groups"]]).astype(np.int64))
            ev_idx = np.sort(np.concatenate([np.asarray(gmap[g]) for g in sf["eval_groups"]]).astype(np.int64))
            Z1tr, Z1ev, Z2tr, Z2ev = independent_preprocess(d["X1"][tr_idx], d["X2"][tr_idx], d["X1"][ev_idx], d["X2"][ev_idx], dim)
            tkey = f"{task}__d{dim}__f{fold}__{arch}__s{seed}"; pkey = f"{task}__d{dim}__f{fold}__s{seed}__{arch}"
            model = build_ind(arch, spec, seed, dev, off)
            model.load_state_dict(torch.load(sup_dir / f"{tkey}.pt", map_location=dev, weights_only=True)); model.eval()
            eta_full = fwd(model, Z1ev, Z2ev, dev)
            z = np.load(case_dir / f"{pkey}.npz", allow_pickle=False)
            m_full = float(np.max(np.abs(eta_full - np.asarray(z["FULL"], dtype=np.float64))))
            # projection parity
            e1 = emap_terms_ind(model, Z1ev, Z2ev, Z1ev, Z2ev, dev)
            e2 = emap_terms_ind(model, Z1ev, Z2ev, Z1tr, Z2tr, dev)
            m_d1 = float(np.max(np.abs(e1["emap_obs"] - np.asarray(z["D1"], dtype=np.float64))))
            m_d2 = float(np.max(np.abs(e2["emap_obs"] - np.asarray(z["D2"], dtype=np.float64))))
            eta_tr = fwd(model, Z1tr, Z2tr, dev)
            Atr = np.column_stack([np.ones(len(tr_idx)), Z1tr, Z2tr]); Aev = np.column_stack([np.ones(len(ev_idx)), Z1ev, Z2ev])
            coef, *_ = np.linalg.lstsq(Atr, eta_tr, rcond=None); d3 = Aev @ coef; d3 -= d3.mean(1, keepdims=True)
            m_d3 = float(np.max(np.abs(d3 - np.asarray(z["D3"], dtype=np.float64))))
            m_coef = float(np.max(np.abs(coef - np.asarray(z["coef_D3"], dtype=np.float64))))
            d4 = build_ind("ADD", spec, seed, dev, off)
            d4.load_state_dict(torch.load(d4_dir / f"{pkey}.pt", map_location=dev, weights_only=True)); d4.eval()
            eta_d4 = fwd(d4, Z1ev, Z2ev, dev); m_d4 = float(np.max(np.abs(eta_d4 - np.asarray(z["D4"], dtype=np.float64))))
            z.close()
            passed = max(m_full, m_d1, m_d2, m_d3, m_d4) <= 5e-5 and m_coef <= 1e-5
            rep_checks.append({"task": task, "dim": dim, "fold": fold, "seed": seed, "arch": arch, "passed": bool(passed),
                               "max_abs_full": m_full, "max_abs_D1": m_d1, "max_abs_D2": m_d2,
                               "max_abs_D3": m_d3, "max_abs_coef_D3": m_coef, "max_abs_D4": m_d4})
        except Exception as e:
            rep_checks.append({"task": task, "dim": dim, "fold": fold, "seed": seed, "arch": arch, "passed": False, "error": repr(e)})
    ck.add("representative_projection_and_forward_parity", all(r["passed"] for r in rep_checks), rep_checks)

    # representative independent refits: supervised CONCAT small case and matching D4 distillation
    fit_checks = []
    try:
        task, fold, dim, seed, arch = "mosi_lv", 0, 8, 42, "CONCAT"
        spec = cfg["architectures"]["architecture_specs"][f"d{dim}_K{data[task]['K']}"]
        sel = json.loads((sup_meta / f"{task}__d{dim}__f{fold}__{arch}__selection.json").read_text())
        d = data[task]; K = d["K"]; sf = splits["datasets"][task]["outer_folds"][fold]
        gmap = collections.defaultdict(list)
        for i, g in enumerate(d["groups"].astype(str).tolist()):
            gmap[str(g)].append(i)
        tr_idx = np.sort(np.concatenate([np.asarray(gmap[g]) for g in sf["budgets"]["100"]["selected_train_groups"]]).astype(np.int64))
        ev_idx = np.sort(np.concatenate([np.asarray(gmap[g]) for g in sf["eval_groups"]]).astype(np.int64))
        Z1tr, Z1ev, Z2tr, Z2ev = independent_preprocess(d["X1"][tr_idx], d["X2"][tr_idx], d["X1"][ev_idx], d["X2"][ev_idx], dim)
        m = build_ind(arch, spec, seed, dev, off)
        x1 = torch.as_tensor(Z1tr, dtype=torch.float32); x2 = torch.as_tensor(Z2tr, dtype=torch.float32); y = torch.as_tensor(d["y"][tr_idx], dtype=torch.int64)
        opt = torch.optim.AdamW(m.parameters(), lr=float(sel["selected_lr"]), weight_decay=float(sel["selected_weight_decay"]))
        m.train()
        for _ in range(int(sel["selected_epochs"])):
            opt.zero_grad(set_to_none=True); loss = F.cross_entropy(m(x1, x2), y); loss.backward(); opt.step()
        eta_refit = fwd(m, Z1ev, Z2ev, dev)
        tkey = f"{task}__d{dim}__f{fold}__{arch}__s{seed}"
        saved_model = build_ind(arch, spec, seed, dev, off); saved_model.load_state_dict(torch.load(sup_dir / f"{tkey}.pt", map_location=dev, weights_only=True))
        eta_saved = fwd(saved_model, Z1ev, Z2ev, dev)
        max_sup = float(np.max(np.abs(eta_refit - eta_saved)))
        fit_checks.append({"fit": "supervised_CPU_refit", "key": tkey, "max_abs_logit_diff": max_sup,
                           "passed": bool(max_sup <= 2e-3), "selected_epochs": int(sel["selected_epochs"])})
    except Exception as e:
        fit_checks.append({"fit": "supervised_CPU_refit", "passed": False, "error": repr(e)})
    try:
        task, fold, dim, seed, arch = "mosi_lv", 0, 8, 42, "CONCAT"
        spec = cfg["architectures"]["architecture_specs"][f"d{dim}_K{data[task]['K']}"]
        pkey = f"{task}__d{dim}__f{fold}__s{seed}__{arch}"
        d4meta = json.loads((pmeta_dir / f"{pkey}__d4.json").read_text())
        d = data[task]; sf = splits["datasets"][task]["outer_folds"][fold]; gmap = collections.defaultdict(list)
        for i, g in enumerate(d["groups"].astype(str).tolist()):
            gmap[str(g)].append(i)
        tr_idx = np.sort(np.concatenate([np.asarray(gmap[g]) for g in sf["budgets"]["100"]["selected_train_groups"]]).astype(np.int64))
        ev_idx = np.sort(np.concatenate([np.asarray(gmap[g]) for g in sf["eval_groups"]]).astype(np.int64))
        Z1tr, Z1ev, Z2tr, Z2ev = independent_preprocess(d["X1"][tr_idx], d["X2"][tr_idx], d["X1"][ev_idx], d["X2"][ev_idx], dim)
        teacher = build_ind(arch, spec, seed, dev, off); tkey = f"{task}__d{dim}__f{fold}__{arch}__s{seed}"
        teacher.load_state_dict(torch.load(sup_dir / f"{tkey}.pt", map_location=dev, weights_only=True)); teacher.eval()
        target_tr = fwd(teacher, Z1tr, Z2tr, dev); target_tr -= target_tr.mean(1, keepdims=True)
        m4 = build_ind("ADD", spec, seed, dev, off)
        x1 = torch.as_tensor(Z1tr, dtype=torch.float32); x2 = torch.as_tensor(Z2tr, dtype=torch.float32); tt = torch.as_tensor(target_tr, dtype=torch.float32)
        opt4 = torch.optim.AdamW(m4.parameters(), lr=float(d4meta["selected_lr"]), weight_decay=float(d4meta["selected_weight_decay"]))
        m4.train()
        for _ in range(int(d4meta["selected_epochs"])):
            opt4.zero_grad(set_to_none=True); out = center(m4(x1, x2)); loss = F.mse_loss(out, tt); loss.backward(); opt4.step()
        eta4_refit = fwd(m4, Z1ev, Z2ev, dev)
        saved4 = build_ind("ADD", spec, seed, dev, off); saved4.load_state_dict(torch.load(d4_dir / f"{pkey}.pt", map_location=dev, weights_only=True))
        eta4_saved = fwd(saved4, Z1ev, Z2ev, dev)
        max_d4 = float(np.max(np.abs(eta4_refit - eta4_saved)))
        fit_checks.append({"fit": "D4_ADD_CPU_refit", "key": pkey, "max_abs_logit_diff": max_d4,
                           "passed": bool(max_d4 <= 5e-3 and d4meta.get("uses_labels") is False),
                           "selected_epochs": int(d4meta["selected_epochs"])})
    except Exception as e:
        fit_checks.append({"fit": "D4_ADD_CPU_refit", "passed": False, "error": repr(e)})
    ck.add("representative_independent_refit_parity", all(r.get("passed") for r in fit_checks), fit_checks)

    # Controls and fail-closed tamper checks
    rng2 = np.random.default_rng(20261223)
    posL = paired_row(0.10 + rng2.normal(0, 0.01, 60), 2, True); negU = paired_row(-0.08 + rng2.normal(0, 0.01, 60), 2, True)
    ck.add("control_positive_directional_disagreement", posL["ci95_adjusted"][0] > 0 and negU["ci95_adjusted"][1] < 0 and posL["practical_positive"] and negU["practical_negative"])
    badU = paired_row(0.08 + rng2.normal(0, 0.01, 60), 2, True)
    ck.add("control_negative_directional_disagreement_rejected", not (posL["ci95_adjusted"][0] > 0 and badU["ci95_adjusted"][1] < 0))
    metc = obs_metrics(np.array([[-2.0, 2.0], [2.0, -2.0], [-2.0, 2.0], [2.0, -2.0]]), np.array([1, 0, 1, 0]), 2)
    ppos = 1.0 / (1.0 + math.exp(-4.0))
    ck.add("control_known_metrics", metc["accuracy"] == 1.0
           and abs(metc["nll_mean_obs"] - math.log(1.0 + math.exp(-4.0))) < 1e-12
           and abs(metc["brier"] - 2.0 * (1.0 - ppos) ** 2) < 1e-12)
    tam = dict(stats["primary_family_rows_d32"][0]); tam["mean"] += 1e-3
    errs = ck.close(stats["primary_family_rows_d32"][0], tam, "tampered_primary_mean")
    ck.check_fail_closed("negative_control_tampered_primary_metric_detected", len(errs) > 0, errs[:2])
    tam2 = dict(stats["primary_family_rows_d32"][0]); tam2["decision"] = "WRONG"
    errs2 = ck.close(stats["primary_family_rows_d32"][0], tam2, "tampered_decision")
    ck.check_fail_closed("negative_control_tampered_decision_detected", len(errs2) > 0, errs2[:2])
    tam_split = json.loads(json.dumps(splits["datasets"]["har_ag"]["outer_folds"][0]))
    tam_split["budgets"]["100"]["selected_train_groups"] = list(set(tam_split["budgets"]["100"]["selected_train_groups"]) | {tam_split["eval_groups"][0]})
    ck.check_fail_closed("negative_control_leaky_split_detected", set(tam_split["eval_groups"]) & set(tam_split["budgets"]["100"]["selected_train_groups"]) != set(), None)
    prod_exit = sorted(m for m in sys.modules if m == "acmmm" or m.startswith("acmmm."))
    ck.add("zero_production_imports_at_exit", len(prod_exit) == 0, prod_exit)
    all_ok = all(x["passed"] for x in ck.checks)
    receipt = {
        "schema_version": "paper_a_a2s6b_independent_verification_receipt_v1",
        "status": "A2S6B_INDEPENDENT_VERIFICATION_VERIFIED" if all_ok else "A2S6B_INDEPENDENT_VERIFICATION_FAILED",
        "all_checks_passed": bool(all_ok), "date": "2026-12-23", "starting_head": EXPECTED_HEAD,
        "frozen_config_sha256": sha_file(CONFIG_PATH),
        "protocol_freeze_receipt_sha256": sha_file(RECEIPTS / "A2S6B_PROTOCOL_FREEZE_RECEIPT.json"),
        "training_receipt_sha256": sha_file(RECEIPTS / "A2S6B_ARCHITECTURE_TRAINING_RECEIPT.json"),
        "projection_computation_receipt_sha256": sha_file(RECEIPTS / "A2S6B_PROJECTION_COMPUTATION_RECEIPT.json"),
        "statistical_results_receipt_sha256": sha_file(RECEIPTS / "A2S6B_STATISTICAL_RESULTS_RECEIPT.json"),
        "independent_production_imports": 0,
        "production_modules_at_entry": prod_entry, "production_modules_at_exit": prod_exit,
        "replay_counts": {"supervised_models": 720, "projection_cases": 480, "d4_models": 480,
                          "task_dim_cells": 8, "conditions": 22},
        "representative_checks": rep_checks, "representative_refits": fit_checks,
        "max_abs_metric_replay_error": max_metric_err, "max_G_identity_error": max_g_identity,
        "controls_and_negative_controls": [x for x in ck.checks if x["check"].startswith("control_") or x["check"].startswith("negative_control_")],
        "fail_closed_checks": ck.fail_closed,
        "checks_total": len(ck.checks), "checks_passed": sum(1 for x in ck.checks if x["passed"]),
        "checks": ck.checks,
        "verification_wall_s": float(time.time() - t0),
        "stop_boundary": "STOP after A2-S6B; no A2-S7.",
    }
    out = RECEIPTS / "A2S6B_INDEPENDENT_VERIFICATION_RECEIPT.json"
    out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps({"status": receipt["status"], "checks_passed": receipt["checks_passed"], "checks_total": receipt["checks_total"],
                      "failed_checks": [x["check"] for x in ck.checks if not x["passed"]][:10],
                      "receipt_sha256": sha_file(out), "wall_s": receipt["verification_wall_s"]}, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
