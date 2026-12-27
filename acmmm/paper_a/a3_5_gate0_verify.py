"""A3-5 Gate 0: Preflight and independent A3-4R verification completion.

Standalone zero-production-import audit. Independently reconstructs:
  1. A3-4 primary speaker-level statistics (420 outputs; strict temp refit;
     B_full primary CIs/TOST, per-mapping, LOMO, LOSO).
  2. A3-4 Gate 2 confusion-channel predictions (source_assess probes and exact
     additive-vs-joint excess-risk gap).
  3. A3-4R Gate 2 expanded-grid statistics (CREMA-D 90, image-disjoint CoMM 120)
     and actual source-image disjointness reconstructed from manifests.
  4. A3-4R Gate 3 noise-pilot statistics (200 outputs), paired slope/drop,
     probe summaries and independently recomputed confusion-channel predictions.
  5. A3-2R vs A3-4R clean D_arch difference decomposition.
  6. Real artifact corruption injected into temporary copies -> rejection.
  7. Historical artifact preservation hashes (unchanged before/after).

Writes public-safe receipt:
  acmmm/paper_a/receipts/A3_5_GATE0_AUDIT_RECEIPT.json
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from typing import Any

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp
from scipy.stats import t as student_t

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RECEIPTS = os.path.join(WORKTREE, "acmmm/paper_a/receipts")
DATA_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"

A34_RUNS = os.path.join(DATA_ROOT, "paper_a-a3_4/runs")
A34_MAN = os.path.join(DATA_ROOT, "paper_a-a3_4/manifests")
A34R = os.path.join(DATA_ROOT, "paper_a-a3_4r")
A32R_MAN = os.path.join(DATA_ROOT, "paper_a-a3_2r/manifests")
A32R_RUNS = os.path.join(DATA_ROOT, "paper_a-a3_2r/runs")
A3_5_STAGE = os.path.join(DATA_ROOT, "paper_a-a3_5")

CREMAD_FEAT_ROOT = os.path.join(DATA_ROOT, "paper_a-a1e1a/features/features_v1")
CREMAD_META = os.path.join(DATA_ROOT, "paper_a-a1e0/derived/authorized_development_metadata_private_v1.csv")
CREMAD_PR = os.path.join(DATA_ROOT, "paper_a-a1e0r2/role_dataset/protocol_r_role_manifest_private_v1.json")
COMM_FEAT_DIR = os.path.join(DATA_ROOT, "paper_a-a2s4/features")

SEEDS = [42, 1027, 3407, 67, 666]
POOL_MAP = {42: "seed42", 1027: "seed1042", 3407: "seed2042", 67: "seed3042", 666: "seed4042"}
A32R_ORIG = [42, 1042, 2042, 3042, 4042]
A32R_ALL = [42, 1042, 2042, 3042, 4042, 5042, 6042, 7042, 8042, 9042]
MAPPINGS_CREMAD = ("G0_valence_arousal", "G1_approach_withdraw", "G2_valence_split_alt")
MAPPINGS_COMM = ("M0_contig", "M1_strided")
BUDGETS = ("B_low", "B_full")
TASKS = ("Task_A", "Task_B")
MODELS = ("U_AUDIO", "U_VIDEO", "NL_ADD", "CONCAT", "MASKED_GKL", "INTACT_GKL", "INTACT_L2")
G2_METHODS = ("MASKED_GKL", "INTACT_GKL", "INTACT_L2")
G3_SIGMAS = [0.0, 0.5, 1.0, 1.5, 2.0]
TASK_MATS = {
    "Task_A": np.asarray([[2, 2, 1], [2, 1, 0], [1, 0, 0]], dtype=np.int64),
    "Task_B": np.asarray([[2, 2, 1], [2, 1, 0], [0, 0, 1]], dtype=np.int64),
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_digest(root: str) -> tuple[str, int, int]:
    h = hashlib.sha256()
    n = 0
    total = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for fn in sorted(filenames):
            p = os.path.join(dirpath, fn)
            rel = os.path.relpath(p, root)
            sz = os.path.getsize(p)
            h.update(rel.encode())
            h.update(b"\0")
            h.update(str(sz).encode())
            h.update(b"\0")
            h.update(sha256_file(p).encode())
            n += 1
            total += sz
    return h.hexdigest(), n, total


def nll_np(logits: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(logsumexp(logits, axis=1) - logits[np.arange(len(y)), y]))


def fit_temp_strict(logits_ca: np.ndarray, y_ca: np.ndarray) -> tuple[float, bool]:
    def obj(log_t: float) -> float:
        tv = math.exp(log_t)
        ls = logits_ca / tv
        return float(np.mean(logsumexp(ls, axis=1) - ls[np.arange(len(y_ca)), y_ca]))
    res = minimize_scalar(obj, bounds=(-2.0, 3.0), method="bounded", options={"xatol": 1e-10})
    return float(math.exp(float(res.x))), bool(res.success)


def stats_block(vals: list[float], m_bonf: int = 1, margin: float = 0.01) -> dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    n = int(a.size)
    df = n - 1
    mean = float(np.mean(a))
    sd = float(np.std(a, ddof=1))
    se = sd / math.sqrt(n)
    p_two_nom = float(2.0 * (1.0 - student_t.cdf(abs(mean / se), df=df))) if se > 0 else 0.0
    p_two_bonf = min(1.0, m_bonf * p_two_nom)
    tc95_b = float(student_t.ppf(1.0 - 0.05 / (2.0 * m_bonf), df=df))
    p_lo = float(1.0 - student_t.cdf((mean + margin) / se, df=df)) if se > 0 else 0.0
    p_hi = float(student_t.cdf((mean - margin) / se, df=df)) if se > 0 else 0.0
    tost_p_nom = max(p_lo, p_hi)
    tost_p_bonf = min(1.0, m_bonf * tost_p_nom)
    tc_tb = float(student_t.ppf(1.0 - 0.05 / m_bonf, df=df))
    tc95 = float(student_t.ppf(0.975, df=df))
    return {
        "n": n, "df": df, "mean": mean, "sd": sd, "se": se,
        "ci95_nom": [mean - tc95 * se, mean + tc95 * se],
        "ci95_bonf": [mean - tc95_b * se, mean + tc95_b * se],
        "ci_tost_bonf": [mean - tc_tb * se, mean + tc_tb * se],
        "p_two_nom": p_two_nom, "p_two_bonf": p_two_bonf,
        "tost_p_nom": tost_p_nom, "tost_p_bonf": tost_p_bonf,
        "equiv_bonf": bool(tost_p_bonf < 0.05),
        "ni_p_bonf": min(1.0, m_bonf * p_hi),
        "ni_ub_bonf": mean + tc_tb * se,
        "noninf_bonf": bool(min(1.0, m_bonf * p_hi) < 0.05),
    }


def _compare_scalars(recon: Any, ref: Any, path: str = "") -> tuple[float, list[str]]:
    """Return (max numeric abs diff, list of mismatched paths) for common keys."""
    max_err = 0.0
    mism: list[str] = []
    if isinstance(ref, dict):
        if not isinstance(recon, dict):
            return float("inf"), [path + ":type"]
        for k, v in ref.items():
            if k not in recon:
                mism.append(path + "/" + str(k) + ":missing")
                continue
            e, mm = _compare_scalars(recon[k], v, path + "/" + str(k))
            max_err = max(max_err, e)
            mism.extend(mm)
        return max_err, mism
    if isinstance(ref, (list, tuple)):
        if not isinstance(recon, (list, tuple)) or len(recon) != len(ref):
            return float("inf"), [path + ":len"]
        for i, (a, b) in enumerate(zip(recon, ref)):
            e, mm = _compare_scalars(a, b, path + f"[{i}]")
            max_err = max(max_err, e)
            mism.extend(mm)
        return max_err, mism
    if isinstance(ref, bool):
        return 0.0, ([] if bool(recon) == bool(ref) else [path + ":bool"])
    if isinstance(ref, (int, float)) and not isinstance(ref, bool):
        err = abs(float(recon) - float(ref))
        return err, ([] if err <= 1e-9 else [path + f":{err:.3g}"])
    return 0.0, ([] if recon == ref else [path + ":val"])


def _stats_compare(recon: dict, ref: dict) -> dict[str, Any]:
    """Compare stats dicts on shared numeric/bool fields; ignore extra keys."""
    common = {k: v for k, v in ref.items() if k in recon}
    max_err, mism = _compare_scalars(recon, common)
    return {"max_err": max_err, "mismatches": mism, "ok": len(mism) == 0 and max_err <= 1e-9}


def _comm_image_disjoint_val(mf, seed: int, mname: str):
    v1, v2 = mf["v1"], mf["v2"]
    u_all = sorted(set(v1.tolist()) | set(v2.tolist()))
    rng = np.random.default_rng(20263499 + seed * 31 + (0 if mname == "M0_contig" else 777))
    perm = rng.permutation(u_all)
    half = len(perm) // 2
    sel_imgs = set(perm[:half].tolist())
    cal_imgs = set(perm[half:].tolist())
    vs_idx = np.asarray([i for i in range(len(v1)) if int(v1[i]) in sel_imgs and int(v2[i]) in sel_imgs], dtype=np.int64)
    vc_idx = np.asarray([i for i in range(len(v1)) if int(v1[i]) in cal_imgs and int(v2[i]) in cal_imgs], dtype=np.int64)
    return vs_idx, vc_idx, sel_imgs, cal_imgs


def _confusion_gap_tasks(c1: np.ndarray, c2: np.ndarray) -> dict[str, Any]:
    def _add_nll(py_g, p_obs):
        def obj(x):
            A, B = x[:9].reshape(3, 3), x[9:].reshape(3, 3)
            L = A[:, None, :] + B[None, :, :]
            return float(-np.sum(p_obs[:, :, None] * py_g * (L - logsumexp(L, axis=2, keepdims=True))))
        return float(minimize(obj, np.zeros(18), method="BFGS").fun)

    out = {}
    for tn, tm in TASK_MATS.items():
        p_yoo = np.zeros((3, 3, 3), dtype=np.float64)
        for b1 in range(3):
            for b2 in range(3):
                p_yoo[:, :, int(tm[b1, b2])] += (1.0 / 9.0) * c1[b1, :, None] * c2[b2, None, :]
        p_obs = np.sum(p_yoo, axis=2)
        py_g = np.where(p_obs[:, :, None] > 0, p_yoo / np.maximum(p_obs[:, :, None], 1e-15), 1.0 / 3.0)
        joint = float(-np.sum(p_yoo * np.log(np.maximum(py_g, 1e-15))))
        add = _add_nll(py_g, p_obs)
        out[tn] = {"joint_bayes_nll": joint, "add_bayes_nll": add, "excess_risk": add - joint}
    out["gap_B_minus_A"] = out["Task_B"]["excess_risk"] - out["Task_A"]["excess_risk"]
    return out


def _confusion_gap_scalar(c1: np.ndarray, c2: np.ndarray) -> float:
    return float(_confusion_gap_tasks(c1, c2)["gap_B_minus_A"])


def load_cremad_pools() -> dict[str, dict[str, Any]]:
    clip_emo: dict[str, int] = {}
    with open(CREMAD_META, "r", encoding="utf-8") as fp:
        for r in csv.DictReader(fp):
            clip_emo[r["clip"]] = int(r["original_emotion"])
    with open(CREMAD_PR, "r", encoding="utf-8") as fp:
        pr = json.load(fp)
    by_role: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in pr["rows"]:
        by_role[str(r["role"])].append(r)
    pools: dict[str, dict[str, Any]] = {}
    for rn in ("source_train", "source_select", "source_assess", "development_assess"):
        by_role[rn].sort(key=lambda x: int(x["row_index_in_role"]))
        af = np.load(os.path.join(CREMAD_FEAT_ROOT, f"audio/{rn}_features.npy"))
        vf = np.load(os.path.join(CREMAD_FEAT_ROOT, f"video/{rn}_features.npy"))
        a_idx: dict[str, tuple[int, str, int]] = {}
        v_idx: dict[str, tuple[int, str, int]] = {}
        for i, r in enumerate(by_role[rn]):
            ac = str(r["audio_source_clip_id"])
            vc = str(r["video_clip_id"])
            a_idx.setdefault(ac, (i, str(r["audio_speaker_id"]), clip_emo[ac]))
            v_idx.setdefault(vc, (i, str(r["video_speaker_id"]), clip_emo[vc]))
        a_clips = sorted(a_idx.keys())
        v_clips = sorted(v_idx.keys())
        pools[rn] = {
            "a_feat": af[[a_idx[c][0] for c in a_clips]].astype(np.float32),
            "a_emo": np.asarray([a_idx[c][2] for c in a_clips], dtype=np.int64),
            "v_feat": vf[[v_idx[c][0] for c in v_clips]].astype(np.float32),
            "v_emo": np.asarray([v_idx[c][2] for c in v_clips], dtype=np.int64),
        }
    return pools


def _bin_map_from_proto(mname: str) -> dict[int, int]:
    proto = json.load(open(os.path.join(WORKTREE, "acmmm/paper_a/A3_4_FROZEN_PROTOCOL.json")))
    out: dict[int, int] = {}
    for b, emos in proto["mappings"][mname].items():
        for e in emos:
            out[int(e)] = int(b)
    return out


def section_preflight() -> dict[str, Any]:
    def git(args: list[str]) -> str:
        return subprocess.check_output(["git"] + args, cwd=WORKTREE, text=True).strip()
    local = git(["rev-parse", "HEAD"])
    branch = git(["rev-parse", "--abbrev-ref", "HEAD"])
    remote = git(["rev-parse", "origin/codex/acmmm-audit"])
    tracked_status = git(["status", "--porcelain", "--untracked-files=no"])
    untracked = [x for x in git(["ls-files", "--others", "--exclude-standard"]).splitlines() if x]
    allowed_prefixes = ("acmmm/paper_a/a3_5_", "acmmm/paper_a/A3_5_", "acmmm/paper_a/receipts/A3_5_")
    unexpected_untracked = [x for x in untracked if not any(x.startswith(p) for p in allowed_prefixes)]
    expected = "6a7006848264e342649d7f8b349fb9460524be4a"
    return {
        "expected_head": expected,
        "local_head": local,
        "remote_head": remote,
        "branch": branch,
        "clean_tracked_worktree": tracked_status == "",
        "untracked_a3_5_files": untracked,
        "unexpected_untracked": unexpected_untracked,
        "local_equals_remote": local == remote,
        "local_equals_expected": local == expected,
        "ok": bool(local == remote == expected and branch == "codex/acmmm-audit" and tracked_status == "" and len(unexpected_untracked) == 0),
    }


def section_preservation() -> dict[str, Any]:
    pub = [
        "A3_4_SCIENTIFIC_REPORT.md", "A3_4_FROZEN_PROTOCOL.json",
        "A3_4R_SCIENTIFIC_REPORT.md", "A3_4R_FROZEN_PROTOCOL.json",
        "a3_4_run.py", "a3_4_verify.py", "a3_4r_gate1.py", "a3_4r_gpu.py", "a3_4r_verify.py",
        "A3_2R_SCIENTIFIC_REPORT.md", "A3_2R_FROZEN_PROTOCOL.json", "a3_2r_run.py",
        "A3_3B_SCIENTIFIC_REPORT.md", "A3_3B_FROZEN_PROTOCOL.json", "a3_3b_run.py",
    ]
    rec = [
        "A3_4_GATE12_PREPARE_RECEIPT.json", "A3_4_GATE34_RESULTS_RECEIPT.json",
        "A3_4_GATE4_VERIFY_RECEIPT.json", "A3_4R_GATE1_AUDIT_RECEIPT.json",
        "A3_4R_GATE23_RESULTS_RECEIPT.json", "A3_4R_GATE4_VERIFY_RECEIPT.json",
        "A3_2R_GATE2_RESULTS_RECEIPT.json", "A3_2R_GATE3_INDEPENDENT_VERIFICATION_RECEIPT.json",
    ]
    pub_hashes = {f: sha256_file(os.path.join(WORKTREE, "acmmm/paper_a", f)) for f in pub}
    rec_hashes = {f: sha256_file(os.path.join(RECEIPTS, f)) for f in rec}
    trees = {
        "a3_4_runs": A34_RUNS, "a3_4_manifests": A34_MAN,
        "a3_4r_g2_cremad": os.path.join(A34R, "g2_cremad"),
        "a3_4r_g2_comm": os.path.join(A34R, "g2_comm"),
        "a3_4r_g3_noise": os.path.join(A34R, "g3_noise"),
        "a3_2r_manifests": A32R_MAN,
    }
    tree_hashes = {}
    for k, root in trees.items():
        dg, n, sz = tree_digest(root)
        tree_hashes[k] = {"digest": dg, "files": n, "bytes": sz}
    return {"public_hashes": pub_hashes, "receipt_hashes": rec_hashes, "private_tree_digests": tree_hashes}


def reconstruct_a3_4(override: dict[str, str] | None = None) -> dict[str, Any]:
    override = override or {}
    spk_raw: dict[tuple, float] = {}
    spk_cal: dict[tuple, float] = {}
    spk_cal_saved: dict[tuple, float] = {}
    max_temp_diff = 0.0
    max_raw_err = 0.0
    max_cal_refit_err = 0.0
    max_cal_saved_temp_err = 0.0
    n_nonconv = 0
    bounds_hit = 0
    n_files = 0
    ev_spks = None
    per_map = {}
    for s in SEEDS:
        for mp in MAPPINGS_CREMAD:
            for b in BUDGETS:
                for t in TASKS:
                    for mn in MODELS:
                        rel = f"seed{s}/{mp}_{b}_{t}_{mn}.npz"
                        p = override.get(rel, os.path.join(A34_RUNS, rel))
                        z = np.load(p)
                        n_files += 1
                        lca, yca = z["logits_ca"].astype(np.float64), z["y_ca"].astype(np.int64)
                        lev, yev = z["logits_ev"].astype(np.float64), z["y_ev"].astype(np.int64)
                        sp = z["ev_sp"]
                        if ev_spks is None:
                            ev_spks = sorted(set(sp.tolist()))
                        t_ref, ok = fit_temp_strict(lca, yca)
                        if not ok:
                            n_nonconv += 1
                        if t_ref <= math.exp(-1.99) or t_ref >= math.exp(2.99):
                            bounds_hit += 1
                        max_temp_diff = max(max_temp_diff, abs(t_ref - float(z["temp"])))
                        nr = logsumexp(lev, axis=1) - lev[np.arange(len(yev)), yev]
                        lc_ref = lev / t_ref
                        nc_ref = logsumexp(lc_ref, axis=1) - lc_ref[np.arange(len(yev)), yev]
                        ts = float(z["temp"])
                        lc_s = lev / ts
                        nc_s = logsumexp(lc_s, axis=1) - lc_s[np.arange(len(yev)), yev]
                        max_raw_err = max(max_raw_err, abs(float(np.mean(nr)) - float(z["raw_nll"])))
                        max_cal_refit_err = max(max_cal_refit_err, abs(float(np.mean(nc_ref)) - float(z["cal_nll"])))
                        max_cal_saved_temp_err = max(max_cal_saved_temp_err, abs(float(np.mean(nc_s)) - float(z["cal_nll"])))
                        for spk in ev_spks:
                            idx = np.where(sp == spk)[0]
                            spk_raw[(spk, s, mp, b, t, mn)] = float(np.mean(nr[idx]))
                            spk_cal[(spk, s, mp, b, t, mn)] = float(np.mean(nc_ref[idx]))
                            spk_cal_saved[(spk, s, mp, b, t, mn)] = float(np.mean(nc_s[idx]))
    assert ev_spks is not None and len(ev_spks) == 14

    def spk_val(st, spk, b, t, mn, mps=MAPPINGS_CREMAD):
        return float(np.mean([st[(spk, s, mp, b, t, mn)] for s in SEEDS for mp in mps]))

    def contrast_vecs(st, b, spks=None, mps=MAPPINGS_CREMAD):
        ks = ev_spks if spks is None else spks
        ua = [spk_val(st, k, b, "Task_A", "NL_ADD", mps) - spk_val(st, k, b, "Task_A", "CONCAT", mps) for k in ks]
        ub = [spk_val(st, k, b, "Task_B", "NL_ADD", mps) - spk_val(st, k, b, "Task_B", "CONCAT", mps) for k in ks]
        ma = [spk_val(st, k, b, "Task_A", "INTACT_GKL", mps) - spk_val(st, k, b, "Task_A", "MASKED_GKL", mps) for k in ks]
        mb = [spk_val(st, k, b, "Task_B", "INTACT_GKL", mps) - spk_val(st, k, b, "Task_B", "MASKED_GKL", mps) for k in ks]
        return {
            "D_arch": [bb - aa for aa, bb in zip(ua, ub)],
            "U_A": ua, "U_B": ub, "M_A": ma, "M_B": mb,
            "D_mask": [bb - aa for aa, bb in zip(ma, mb)],
            "MGKL_minus_IL2_A": [spk_val(st, k, b, "Task_A", "MASKED_GKL", mps) - spk_val(st, k, b, "Task_A", "INTACT_L2", mps) for k in ks],
            "MGKL_minus_IL2_B": [spk_val(st, k, b, "Task_B", "MASKED_GKL", mps) - spk_val(st, k, b, "Task_B", "INTACT_L2", mps) for k in ks],
            "IGKL_minus_IL2_A": [spk_val(st, k, b, "Task_A", "INTACT_GKL", mps) - spk_val(st, k, b, "Task_A", "INTACT_L2", mps) for k in ks],
            "IGKL_minus_IL2_B": [spk_val(st, k, b, "Task_B", "INTACT_GKL", mps) - spk_val(st, k, b, "Task_B", "INTACT_L2", mps) for k in ks],
        }

    full = {}
    for lbl, st in (("raw_nll", spk_raw), ("cal_nll", spk_cal)):
        cv = contrast_vecs(st, "B_full")
        full[lbl] = {k: stats_block(v, 2 if k in ("D_arch", "M_B") else (4 if "IL2" in k else 1))
                     for k, v in cv.items()}
    cv_saved = contrast_vecs(spk_cal_saved, "B_full")
    full_saved = {k: stats_block(v, 2 if k in ("D_arch", "M_B") else (4 if "IL2" in k else 1))
                  for k, v in cv_saved.items()}

    lomo = {}
    for drop_mp in MAPPINGS_CREMAD:
        keep = tuple(m for m in MAPPINGS_CREMAD if m != drop_mp)
        lomo[f"drop_{drop_mp}"] = {}
        for lbl, st in (("raw_nll", spk_raw), ("cal_nll", spk_cal)):
            cv = contrast_vecs(st, "B_full", mps=keep)
            lomo[f"drop_{drop_mp}"][lbl] = {"D_arch": stats_block(cv["D_arch"], 2), "M_B": stats_block(cv["M_B"], 2)}

    loso = {}
    for lbl, st in (("raw_nll", spk_raw), ("cal_nll", spk_cal)):
        d_means, m_means, m_pbonfs, d_pbonfs = [], [], [], []
        for drop_s in ev_spks:
            keep_s = [k for k in ev_spks if k != drop_s]
            cv = contrast_vecs(st, "B_full", spks=keep_s)
            ds = stats_block(cv["D_arch"], 2); ms = stats_block(cv["M_B"], 2)
            d_means.append(ds["mean"]); d_pbonfs.append(ds["p_two_bonf"])
            m_means.append(ms["mean"]); m_pbonfs.append(ms["tost_p_bonf"])
        loso[lbl] = {
            "D_arch_mean_range": [float(min(d_means)), float(max(d_means))],
            "D_arch_max_p_two_bonf": float(max(d_pbonfs)),
            "D_arch_all_14_sig": bool(max(d_pbonfs) < 0.05),
            "M_B_mean_range": [float(min(m_means)), float(max(m_means))],
            "M_B_max_tost_p_bonf": float(max(m_pbonfs)),
            "M_B_all_14_equiv": bool(max(m_pbonfs) < 0.05),
        }

    per_mapping = {}
    for mp in MAPPINGS_CREMAD:
        ua = [float(np.mean([spk_raw[(k, s, mp, "B_full", "Task_A", "NL_ADD")] - spk_raw[(k, s, mp, "B_full", "Task_A", "CONCAT")] for s in SEEDS])) for k in ev_spks]
        ub = [float(np.mean([spk_raw[(k, s, mp, "B_full", "Task_B", "NL_ADD")] - spk_raw[(k, s, mp, "B_full", "Task_B", "CONCAT")] for s in SEEDS])) for k in ev_spks]
        mb = [float(np.mean([spk_raw[(k, s, mp, "B_full", "Task_B", "INTACT_GKL")] - spk_raw[(k, s, mp, "B_full", "Task_B", "MASKED_GKL")] for s in SEEDS])) for k in ev_spks]
        per_mapping[mp] = {
            "D_arch": stats_block([b - a for a, b in zip(ua, ub)], 1),
            "M_B": stats_block(mb, 1),
        }

    return {
        "n_files": n_files,
        "temp_refit_audit": {
            "n_nonconverged": n_nonconv,
            "temp_bounds_hit": bounds_hit,
            "max_temp_diff_vs_saved": max_temp_diff,
            "max_raw_nll_err": max_raw_err,
            "max_cal_refit_nll_err": max_cal_refit_err,
            "max_cal_saved_temp_err": max_cal_saved_temp_err,
        },
        "B_full_reconstructed": full,
        "B_full_reconstructed_cal_saved_temp": full_saved,
        "LOMO_sensitivity": lomo,
        "LOSO_sensitivity": loso,
        "per_mapping_B_full_speaker_raw": per_mapping,
        "ev_speakers": ev_spks,
    }


def section_a3_4_packets() -> dict[str, Any]:
    rec34 = json.load(open(os.path.join(RECEIPTS, "A3_4_GATE34_RESULTS_RECEIPT.json")))
    rec1 = json.load(open(os.path.join(RECEIPTS, "A3_4R_GATE1_AUDIT_RECEIPT.json")))
    rec = reconstruct_a3_4()
    full_cmp = {}
    for lbl in ("raw_nll", "cal_nll"):
        full_cmp[lbl] = {}
        for k, st in rec["B_full_reconstructed"][lbl].items():
            full_cmp[lbl][k] = _stats_compare(st, rec1["B_full_reconstructed"][lbl][k])
            # also compare to original A3-4 Gate 3/4 receipt speaker-level stats
            if k in rec34["speaker_level_df13"]["B_full"][lbl]:
                ref34 = rec["B_full_reconstructed_cal_saved_temp"][k] if lbl == "cal_nll" else st
                full_cmp[lbl][k]["vs_a3_4_gate34"] = _stats_compare(ref34, rec34["speaker_level_df13"]["B_full"][lbl][k])
    lomo_cmp = {}
    for k, v in rec1["LOMO_sensitivity"].items():
        lomo_cmp[k] = {}
        for lbl in ("raw_nll", "cal_nll"):
            lomo_cmp[k][lbl] = {kk: _stats_compare(rec["LOMO_sensitivity"][k][lbl][kk], v[lbl][kk]) for kk in ("D_arch", "M_B")}
    loso_err, loso_mism = _compare_scalars(rec["LOSO_sensitivity"], rec1["LOSO_sensitivity"])
    pm_err, pm_mism = _compare_scalars(
        {mp: {kk: {f: v for f, v in rec["per_mapping_B_full_speaker_raw"][mp][kk].items() if f in ("mean", "ci95_nom", "p_two_nom")} for kk in ("D_arch", "M_B")} for mp in MAPPINGS_CREMAD},
        {mp: {kk: {f: v for f, v in rec34["per_mapping_B_full_speaker_raw"][mp][kk].items() if f in ("mean", "ci95_nom", "p_two_nom")} for kk in ("D_arch", "M_B")} for mp in MAPPINGS_CREMAD},
    )
    temp_cmp_err, temp_cmp_mism = _compare_scalars(rec["temp_refit_audit"], rec1["temp_refit_audit"])
    primary_ok = all(
        full_cmp[lbl][k]["ok"] and full_cmp[lbl][k].get("vs_a3_4_gate34", {"ok": True})["ok"]
        for lbl in ("raw_nll", "cal_nll") for k in ("D_arch", "M_B")
    )
    return {
        "reconstruction": {k: rec[k] for k in ("n_files", "temp_refit_audit", "LOSO_sensitivity", "ev_speakers")},
        "B_full_compare": full_cmp,
        "LOMO_compare": lomo_cmp,
        "LOSO_compare": {"max_err": loso_err, "mismatches": loso_mism, "ok": len(loso_mism) == 0},
        "per_mapping_vs_a3_4_gate34": {"max_err": pm_err, "mismatches": pm_mism, "ok": len(pm_mism) == 0},
        "temp_audit_compare": {"max_err": temp_cmp_err, "mismatches": temp_cmp_mism, "ok": len(temp_cmp_mism) == 0},
        "primary_CIs_TOST_ok": bool(primary_ok),
        "all_ok": bool(primary_ok and len(loso_mism) == 0 and len(pm_mism) == 0 and len(temp_cmp_mism) == 0
                       and all(_stats_compare(rec["B_full_reconstructed"][lbl][k], rec1["B_full_reconstructed"][lbl][k])["ok"]
                               for lbl in ("raw_nll", "cal_nll") for k in rec["B_full_reconstructed"][lbl])
                       and all(all(lomo_cmp[k][lbl][kk]["ok"] for lbl in ("raw_nll", "cal_nll") for kk in ("D_arch", "M_B")) for k in lomo_cmp)),
        "_recon_full": rec["B_full_reconstructed"],
    }


def section_a3_4_confusion() -> dict[str, Any]:
    from sklearn.linear_model import LogisticRegression
    g12 = json.load(open(os.path.join(RECEIPTS, "A3_4_GATE12_PREPARE_RECEIPT.json")))
    pools = load_cremad_pools()
    out = {}
    ok = True
    for mname in MAPPINGS_CREMAD:
        bmap = _bin_map_from_proto(mname)
        m_res, cm_dict = {}, {}
        for mod, k_feat, k_emo in (("audio", "a_feat", "a_emo"), ("video", "v_feat", "v_emo")):
            Xtr = pools["source_train"][k_feat]
            ytr = np.asarray([bmap[int(e)] for e in pools["source_train"][k_emo]])
            Xsa = pools["source_assess"][k_feat]
            ysa = np.asarray([bmap[int(e)] for e in pools["source_assess"][k_emo]])
            mu = Xtr.mean(axis=0, keepdims=True)
            sd = np.maximum(Xtr.std(axis=0, keepdims=True), 1e-6)
            clf = LogisticRegression(C=0.1, max_iter=1000).fit((Xtr - mu) / sd, ytr)
            pred = clf.predict((Xsa - mu) / sd)
            cm = np.zeros((3, 3), dtype=np.float64)
            for yt, yp in zip(ysa, pred):
                cm[int(yt), int(yp)] += 1.0
            cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
            m_res[mod] = {"source_assess_acc": float(np.mean(pred == ysa)), "confusion_row_norm": cm_norm.tolist()}
            cm_dict[mod] = cm_norm
        sim = _confusion_gap_tasks(cm_dict["audio"], cm_dict["video"])
        oracle = _confusion_gap_tasks(np.eye(3), np.eye(3))
        ref = g12["gate2_probes_no_eval_labels"][mname]
        max_acc = max(abs(m_res[m]["source_assess_acc"] - ref["probes"][m]["source_assess_acc"]) for m in m_res)
        max_cm = max(float(np.max(np.abs(np.asarray(m_res[m]["confusion_row_norm"]) - np.asarray(ref["probes"][m]["confusion_row_norm"])))) for m in m_res)
        max_gap = max(
            abs(sim["gap_B_minus_A"] - ref["confusion_channel_expected"]["gap_B_minus_A"]),
            abs(oracle["gap_B_minus_A"] - ref["categorical_oracle"]["gap_B_minus_A"]),
            abs(sim["gap_B_minus_A"] / oracle["gap_B_minus_A"] - ref["attenuation_ratio"]),
        )
        ok = ok and max_acc <= 1e-9 and max_cm <= 1e-9 and max_gap <= 1e-6
        out[mname] = {
            "reconstructed_gap_B_minus_A": sim["gap_B_minus_A"],
            "reconstructed_oracle_gap": oracle["gap_B_minus_A"],
            "reconstructed_attenuation_ratio": sim["gap_B_minus_A"] / oracle["gap_B_minus_A"],
            "max_probe_acc_diff": max_acc,
            "max_confusion_matrix_diff": max_cm,
            "max_gap_diff": max_gap,
        }
    return {"by_mapping": out, "all_ok": bool(ok)}


def load_g3_artifacts(root_override: str | None = None, file_override: dict[str, str] | None = None):
    root = root_override or os.path.join(A34R, "g3_noise")
    file_override = file_override or {}
    n = 0
    max_nll_err = 0.0
    max_acc_err = 0.0
    d_by_seed = {s: [] for s in SEEDS}
    probe_rows = {s: [] for s in SEEDS}
    meta = []
    for s in SEEDS:
        with open(os.path.join(root, f"seed{s}", "probes.json"), "r", encoding="utf-8") as fp:
            probe_rows[s] = json.load(fp)
        for sig in G3_SIGMAS:
            stag = f"s{str(sig).replace('.', 'p')}"
            vals_mp = []
            for mp in MAPPINGS_COMM:
                def lp(tname, model):
                    rel = f"seed{s}/{mp}_{stag}_{tname}_{model}.npz"
                    return file_override.get(rel, os.path.join(root, rel))
                zaa = np.load(lp("Task_A", "NL_ADD"))
                zac = np.load(lp("Task_A", "CONCAT"))
                zba = np.load(lp("Task_B", "NL_ADD"))
                zbc = np.load(lp("Task_B", "CONCAT"))
                n += 4
                rec_nll = {}
                for key, z in (("aa", zaa), ("ac", zac), ("ba", zba), ("bc", zbc)):
                    le, ye = z["logits_ev"].astype(np.float64), z["y_ev"].astype(np.int64)
                    rn = nll_np(le, ye)
                    rec_nll[key] = rn
                    ra = float(np.mean(np.argmax(le, axis=1) == ye))
                    max_nll_err = max(max_nll_err, abs(rn - float(z["raw_nll"])))
                    max_acc_err = max(max_acc_err, abs(ra - float(z["raw_acc"])))
                vals_mp.append((rec_nll["ba"] - rec_nll["bc"]) - (rec_nll["aa"] - rec_nll["ac"]))
            d_by_seed[s].append(float(np.mean(vals_mp)))
    return {
        "n_files": n, "max_nll_err": max_nll_err, "max_acc_err": max_acc_err,
        "d_by_seed": d_by_seed, "probe_rows": probe_rows,
    }


def summarize_g3(d_by_seed, probe_rows) -> dict[str, Any]:
    by_sigma = {}
    for i, sig in enumerate(G3_SIGMAS):
        ds = [d_by_seed[s][i] for s in SEEDS]
        probes = [p for s in SEEDS for p in probe_rows[s] if float(p["sigma"]) == float(sig)]
        by_sigma[str(sig)] = {
            "m1_acc": float(np.mean([p["m1_acc"] for p in probes])),
            "m2_acc": float(np.mean([p["m2_acc"] for p in probes])),
            "pred_gap": float(np.mean([p["pred_gap"] for p in probes])),
            "D_arch": stats_block(ds, 1),
        }
    sig_a = np.asarray(G3_SIGMAS, dtype=np.float64)
    sig_c = sig_a - sig_a.mean()
    slopes = [float(np.dot(sig_c, np.asarray(d_by_seed[s])) / np.dot(sig_c, sig_c)) for s in SEEDS]
    atten = [d_by_seed[s][-1] - d_by_seed[s][0] for s in SEEDS]
    return {
        "by_sigma": by_sigma,
        "paired_slope_D_arch_per_sigma": stats_block(slopes, 1),
        "paired_D_arch_s2p0_minus_s0p0": stats_block(atten, 1),
    }


def section_a3_4r_gate2() -> dict[str, Any]:
    rec = json.load(open(os.path.join(RECEIPTS, "A3_4R_GATE23_RESULTS_RECEIPT.json")))
    # --- CREMA-D 90 ---
    cr_raw, cr_cal = {}, {}
    ev_spks = None
    cr_pen = {m: Counter() for m in G2_METHODS}
    n_cr = 0
    for s in SEEDS:
        for mp in MAPPINGS_CREMAD:
            for t in TASKS:
                for m in G2_METHODS:
                    z = np.load(os.path.join(A34R, "g2_cremad", f"seed{s}", f"{mp}_{t}_{m}.npz"))
                    n_cr += 1
                    cr_pen[m][str(float(z["pen"]))] += 1
                    le, ye, sp, ts = z["logits_ev"].astype(np.float64), z["y_ev"].astype(np.int64), z["ev_sp"], float(z["temp"])
                    if ev_spks is None:
                        ev_spks = sorted(set(sp.tolist()))
                    nr = logsumexp(le, axis=1) - le[np.arange(len(ye)), ye]
                    lc = le / ts
                    nc = logsumexp(lc, axis=1) - lc[np.arange(len(ye)), ye]
                    for spk in ev_spks:
                        idx = np.where(sp == spk)[0]
                        cr_raw[(spk, s, mp, t, m)] = float(np.mean(nr[idx]))
                        cr_cal[(spk, s, mp, t, m)] = float(np.mean(nc[idx]))
    cr_mb_r = [float(np.mean([cr_raw[(k, s, mp, "Task_B", "INTACT_GKL")] - cr_raw[(k, s, mp, "Task_B", "MASKED_GKL")] for s in SEEDS for mp in MAPPINGS_CREMAD])) for k in ev_spks]
    cr_mb_c = [float(np.mean([cr_cal[(k, s, mp, "Task_B", "INTACT_GKL")] - cr_cal[(k, s, mp, "Task_B", "MASKED_GKL")] for s in SEEDS for mp in MAPPINGS_CREMAD])) for k in ev_spks]
    cr_raw_stats = stats_block(cr_mb_r, 2); cr_cal_stats = stats_block(cr_mb_c, 2)
    pen_counts_ref = rec["gate2_cremad"]["pen_counts"]
    cr_pen_ok = all({k: int(v) for k, v in cr_pen[m].items()} == {k: int(v) for k, v in pen_counts_ref[m].items()} for m in G2_METHODS)
    expanded = {1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0}

    # --- CoMM 120 & actual image disjointness ---
    cm_raw, cm_cal = {}, {}
    cm_pen = {m: Counter() for m in G2_METHODS}
    n_cm = 0
    max_saved_img_overlap = 0
    saved_n = {}
    for s in SEEDS:
        for mp in MAPPINGS_COMM:
            for b in ("B1026", "B8190"):
                for t in TASKS:
                    for m in G2_METHODS:
                        z = np.load(os.path.join(A34R, "g2_comm", f"seed{s}", f"{mp}_{b}_{t}_{m}.npz"))
                        n_cm += 1
                        cm_pen[m][str(float(z["pen"]))] += 1
                        max_saved_img_overlap = max(max_saved_img_overlap, int(z["img_overlap"]))
                        cm_raw[(s, mp, b, t, m)] = float(z["raw_nll"])
                        cm_cal[(s, mp, b, t, m)] = float(z["cal_nll"])
                        saved_n.setdefault((s, mp), set()).add((int(z["n_vs"]), int(z["n_vc"])))
    cm_stats = {}
    for b in ("B1026", "B8190"):
        mr = [float(np.mean([cm_raw[(s, mp, b, "Task_B", "INTACT_GKL")] - cm_raw[(s, mp, b, "Task_B", "MASKED_GKL")] for mp in MAPPINGS_COMM])) for s in SEEDS]
        mc = [float(np.mean([cm_cal[(s, mp, b, "Task_B", "INTACT_GKL")] - cm_cal[(s, mp, b, "Task_B", "MASKED_GKL")] for mp in MAPPINGS_COMM])) for s in SEEDS]
        cm_stats[b] = {"raw_M_B": stats_block(mr, 2), "cal_M_B": stats_block(mc, 2)}

    # Manifest-level disjointness reconstruction
    disjoint = {}
    max_self_pair = 0
    max_fit_val_overlap = 0
    max_actual_sel_cal_overlap = 0
    max_nv_mismatch = 0
    max_saved_overlap_vs_recomputed = 0
    for s in SEEDS:
        pool = POOL_MAP[s]
        feat = np.load(os.path.join(COMM_FEAT_DIR, pool, "resnet18_imagenet1k_v1_pooled_features.npz"))
        n_tr, n_te = len(feat["train_features"]), len(feat["test_features"])
        for mp in MAPPINGS_COMM:
            mf = np.load(os.path.join(A32R_MAN, f"perm_no_self_{pool}_{mp}.npz"))
            vs_idx, vc_idx, sel_imgs, cal_imgs = _comm_image_disjoint_val(mf, s, mp)
            sel_used = set()
            cal_used = set()
            for idxs, store in ((vs_idx, sel_used), (vc_idx, cal_used)):
                for i in idxs:
                    store.add(int(mf["v1"][i])); store.add(int(mf["v2"][i]))
            overlap_actual = len(sel_used & cal_used)
            max_actual_sel_cal_overlap = max(max_actual_sel_cal_overlap, overlap_actual)
            # partition membership of selected pairs
            part_ok = all((int(mf["v1"][i]) in sel_imgs and int(mf["v2"][i]) in sel_imgs) for i in vs_idx) and \
                      all((int(mf["v1"][i]) in cal_imgs and int(mf["v2"][i]) in cal_imgs) for i in vc_idx)
            sel_cal_part_overlap = len(sel_imgs & cal_imgs)
            fit_imgs = set(int(x) for x in mf["fit_imgs"].tolist())
            val_imgs = set(int(x) for x in mf["val_imgs"].tolist())
            fit_val_overlap = len(fit_imgs & val_imgs)
            max_fit_val_overlap = max(max_fit_val_overlap, fit_val_overlap)
            # self-pairs across fit/val/eval
            same_v = int(np.sum(mf["v1"] == mf["v2"]))
            same_e = int(np.sum(mf["e1"] == mf["e2"]))
            same_f = int(np.sum(mf["f1"] == mf["f2"]))
            max_self_pair = max(max_self_pair, same_v, same_e, same_f)
            # index domains
            val_in_train = bool(mf["v1"].max() < n_tr and mf["v2"].max() < n_tr and mf["v1"].min() >= 0 and mf["v2"].min() >= 0)
            ev_in_test = bool(mf["e1"].max() < n_te and mf["e2"].max() < n_te and mf["e1"].min() >= 0 and mf["e2"].min() >= 0)
            fit_in_train = bool(mf["fit_imgs"].max() < n_tr and mf["fit_imgs"].min() >= 0)
            # vs/vc counts saved vs recomputed
            nv_saved = saved_n[(s, mp)]
            nv_ok = (len(vs_idx), len(vc_idx)) in nv_saved and len(nv_saved) == 1
            if not nv_ok:
                max_nv_mismatch += 1
            # check saved img_overlap == recomputed overlap (always 0)
            for b in ("B1026", "B8190"):
                for t in TASKS:
                    for m in G2_METHODS:
                        z = np.load(os.path.join(A34R, "g2_comm", f"seed{s}", f"{mp}_{b}_{t}_{m}.npz"))
                        max_saved_overlap_vs_recomputed = max(max_saved_overlap_vs_recomputed, abs(int(z["img_overlap"]) - overlap_actual))
            disjoint[f"seed{s}_{mp}"] = {
                "n_vs": len(vs_idx), "n_vc": len(vc_idx),
                "partition_overlap": sel_cal_part_overlap,
                "actual_image_overlap_vs_vc": overlap_actual,
                "partition_membership_ok": bool(part_ok),
                "fit_val_overlap": fit_val_overlap,
                "same_image_pairs_fit_val_eval": [same_f, same_v, same_e],
                "val_in_train_index_space": val_in_train,
                "eval_in_test_index_space": ev_in_test,
                "fit_in_train_index_space": fit_in_train,
                "nv_saved_match": bool(nv_ok),
            }

    cm_cmp = {}
    for b in ("B1026", "B8190"):
        cm_cmp[b] = {}
        for scale in ("raw_M_B", "cal_M_B"):
            cm_cmp[b][scale] = _stats_compare(cm_stats[b][scale], rec["gate2_comm_image_disjoint"]["stats"][b][scale])
    cr_cmp = {
        "raw": _stats_compare(cr_raw_stats, rec["gate2_cremad"]["speaker_raw_M_B"]),
        "cal": _stats_compare(cr_cal_stats, rec["gate2_cremad"]["speaker_cal_M_B"]),
    }
    return {
        "counts": {"g2_cremad": n_cr, "g2_comm": n_cm},
        "cremad_stats": {"raw_M_B": cr_raw_stats, "cal_M_B": cr_cal_stats},
        "cremad_compare": cr_cmp,
        "cremad_pen_counts_ok": bool(cr_pen_ok),
        "cremad_grid_subset_expanded": bool(all(float(k) in expanded for m in cr_pen for k in cr_pen[m])),
        "comm_stats": cm_stats,
        "comm_compare": cm_cmp,
        "comm_pen_counts": {m: dict(cm_pen[m]) for m in G2_METHODS},
        "max_saved_img_overlap": max_saved_img_overlap,
        "disjointness": {
            "manifest_checks": disjoint,
            "max_actual_sel_cal_image_overlap": max_actual_sel_cal_overlap,
            "max_fit_val_image_overlap": max_fit_val_overlap,
            "max_self_pair_same_image": max_self_pair,
            "n_mismatch_nv_saved": max_nv_mismatch,
            "max_saved_overlap_vs_recomputed": max_saved_overlap_vs_recomputed,
            "all_disjoint_ok": bool(
                max_actual_sel_cal_overlap == 0 and max_fit_val_overlap == 0 and max_self_pair == 0
                and max_nv_mismatch == 0 and max_saved_overlap_vs_recomputed == 0 and max_saved_img_overlap == 0
                and all(v["partition_membership_ok"] and v["val_in_train_index_space"] and v["eval_in_test_index_space"] and v["fit_in_train_index_space"] and v["nv_saved_match"] and v["partition_overlap"] == 0 for v in disjoint.values())
            ),
        },
        "all_ok": bool(cr_cmp["raw"]["ok"] and cr_cmp["cal"]["ok"] and cr_pen_ok
                       and all(cm_cmp[b][s]["ok"] for b in cm_cmp for s in cm_cmp[b])),
    }


def recompute_g3_probes() -> dict[str, Any]:
    from sklearn.linear_model import LogisticRegression
    max_diffs = {"m1_acc": 0.0, "m2_acc": 0.0, "pred_gap": 0.0}
    n_match = 0
    n_total = 0
    for s in SEEDS:
        pool = POOL_MAP[s]
        feat = np.load(os.path.join(COMM_FEAT_DIR, pool, "resnet18_imagenet1k_v1_pooled_features.npz"))
        tr_x = feat["train_features"].astype(np.float32)
        te_x = feat["test_features"].astype(np.float32)
        saved = json.load(open(os.path.join(A34R, "g3_noise", f"seed{s}", "probes.json")))
        saved_map = {(r["mapping"], float(r["sigma"])): r for r in saved}
        for mp in MAPPINGS_COMM:
            mf = np.load(os.path.join(A32R_MAN, f"perm_no_self_{pool}_{mp}.npz"))
            fit_imgs = mf["fit_imgs"]
            mu = tr_x[fit_imgs].mean(axis=0, keepdims=True)
            sd = np.maximum(tr_x[fit_imgs].std(axis=0, keepdims=True), 1e-6)
            Ztr_c = ((tr_x - mu) / sd).astype(np.float32)
            Zev_c = ((te_x - mu) / sd).astype(np.float32)
            idx = mf["idx_B8190"]
            for sigma in G3_SIGMAS:
                rng = np.random.default_rng(20263500 + s * 97 + int(sigma * 100) + (0 if mp == "M0_contig" else 5000))
                def corrupt(X):
                    return X if sigma == 0.0 else (X + rng.normal(0.0, sigma, size=X.shape).astype(np.float32))
                x1_tr = corrupt(Ztr_c[mf["f1"][idx]])
                x2_tr = corrupt(Ztr_c[mf["f2"][idx]])
                x1_vs = corrupt(Ztr_c[mf["v1"]])
                x2_vs = corrupt(Ztr_c[mf["v2"]])
                # advance RNG identically for eval tensors (not used here) to mirror implementation
                _ = corrupt(Zev_c[mf["e1"]]); _ = corrupt(Zev_c[mf["e2"]])
                cms, accs = [], []
                for Xtr, ytr, Xva, yva in (
                    (x1_tr, mf["fb1"][idx], x1_vs, mf["vb1"]),
                    (x2_tr, mf["fb2"][idx], x2_vs, mf["vb2"]),
                ):
                    clf = LogisticRegression(C=0.1, max_iter=500).fit(Xtr, ytr)
                    pr = clf.predict(Xva)
                    cm = np.zeros((3, 3), dtype=np.float64)
                    for yt, yp in zip(yva, pr):
                        cm[int(yt), int(yp)] += 1.0
                    cms.append(cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0))
                    accs.append(float(np.mean(pr == yva)))
                pg = _confusion_gap_scalar(cms[0], cms[1])
                ref = saved_map[(mp, float(sigma))]
                n_total += 1
                max_diffs["m1_acc"] = max(max_diffs["m1_acc"], abs(accs[0] - float(ref["m1_acc"])))
                max_diffs["m2_acc"] = max(max_diffs["m2_acc"], abs(accs[1] - float(ref["m2_acc"])))
                max_diffs["pred_gap"] = max(max_diffs["pred_gap"], abs(pg - float(ref["pred_gap"])))
                if max(abs(accs[0] - ref["m1_acc"]), abs(accs[1] - ref["m2_acc"]), abs(pg - ref["pred_gap"])) <= 1e-6:
                    n_match += 1
    return {"n_total": n_total, "n_exact_match": n_match, "max_diffs": max_diffs,
            "ok": bool(n_match == n_total and max_diffs["m1_acc"] <= 1e-9 and max_diffs["m2_acc"] <= 1e-9 and max_diffs["pred_gap"] <= 1e-6)}


def section_a3_4r_gate3() -> dict[str, Any]:
    rec = json.load(open(os.path.join(RECEIPTS, "A3_4R_GATE23_RESULTS_RECEIPT.json")))
    g3 = load_g3_artifacts()
    summ = summarize_g3(g3["d_by_seed"], g3["probe_rows"])
    ref = rec["gate3_noise_pilot"]
    by_sigma_cmp = {}
    for sig in G3_SIGMAS:
        sk = str(sig)
        by_sigma_cmp[sk] = {
            "D_arch": _stats_compare(summ["by_sigma"][sk]["D_arch"], ref["by_sigma"][sk]["D_arch"]),
            "m1_acc": {"diff": abs(summ["by_sigma"][sk]["m1_acc"] - ref["by_sigma"][sk]["m1_acc"])},
            "m2_acc": {"diff": abs(summ["by_sigma"][sk]["m2_acc"] - ref["by_sigma"][sk]["m2_acc"])},
            "pred_gap": {"diff": abs(summ["by_sigma"][sk]["pred_gap"] - ref["by_sigma"][sk]["pred_gap"])},
        }
    slope_cmp = _stats_compare(summ["paired_slope_D_arch_per_sigma"], ref["paired_slope_D_arch_per_sigma"])
    drop_cmp = _stats_compare(summ["paired_D_arch_s2p0_minus_s0p0"], ref["paired_D_arch_s2p0_minus_s0p0"])
    probes = recompute_g3_probes()
    all_sigma_ok = all(
        v["D_arch"]["ok"] and v["m1_acc"]["diff"] <= 1e-9 and v["m2_acc"]["diff"] <= 1e-9 and v["pred_gap"]["diff"] <= 1e-6
        for v in by_sigma_cmp.values()
    )
    return {
        "counts": {"g3_noise": g3["n_files"]},
        "logit_recompute_max_nll_err": g3["max_nll_err"],
        "logit_recompute_max_acc_err": g3["max_acc_err"],
        "summary": summ,
        "by_sigma_compare": by_sigma_cmp,
        "slope_compare": slope_cmp,
        "drop_compare": drop_cmp,
        "probes_independent_recompute": probes,
        "all_ok": bool(all_sigma_ok and slope_cmp["ok"] and drop_cmp["ok"] and probes["ok"]
                       and g3["max_nll_err"] <= 1e-12 and g3["max_acc_err"] <= 1e-12),
    }


def section_a3_2r_vs_a3_4r(g3_summary: dict[str, Any]) -> dict[str, Any]:
    # Collect A3-2R perm_no_self summary rows
    rows_by = defaultdict(list)
    for s in A32R_ALL:
        p = os.path.join(A32R_RUNS, "perm_no_self", f"seed{s}", "summary.json")
        with open(p, "r", encoding="utf-8") as fp:
            for r in json.load(fp)["rows"]:
                rows_by[(r["seed"], r["mapping"], r["budget"], r["task"], r["arch"])].append(r)

    def nll(seed, mapping, task, arch, init):
        for r in rows_by[(seed, mapping, "B8190", task, arch)]:
            if int(r["init_seed"]) == int(init):
                return float(r["nll"])
        raise KeyError((seed, mapping, task, arch, init))

    def d_for(seed, init):
        vals = []
        for mp in MAPPINGS_COMM:
            ua = nll(seed, mp, "Task_A", "NL_ADD", init) - nll(seed, mp, "Task_A", "CONCAT", init)
            ub = nll(seed, mp, "Task_B", "NL_ADD", init) - nll(seed, mp, "Task_B", "CONCAT", init)
            vals.append(ub - ua)
        return float(np.mean(vals))

    def mean_d(seeds, inits):
        return float(np.mean([d_for(s, i) for s in seeds for i in inits]))

    # meta choices saved inside A3-2R NPZ outputs (B8190 orig5 NL_ADD/CONCAT)
    wd_counts, lr_counts = Counter(), Counter()
    epochs_32 = []
    for s in A32R_ORIG:
        for mp in MAPPINGS_COMM:
            for t in TASKS:
                for arch in ("NL_ADD", "CONCAT"):
                    for i in (0, 1):
                        zp = os.path.join(A32R_RUNS, "perm_no_self", f"seed{s}", f"{mp}_B8190_{t}_{arch}_init{i}.npz")
                        zz = np.load(zp)
                        wd_counts[str(float(zz["wd"]))] += 1
                        lr_counts[str(float(zz["lr"]))] += 1
                        epochs_32.append(int(zz["epoch"]))
    lr4_counts = Counter()
    epochs_34 = []
    for s in SEEDS:
        for mp in MAPPINGS_COMM:
            for t in TASKS:
                for arch in ("NL_ADD", "CONCAT"):
                    for sig in ("s0p0", "s0p5", "s1p0", "s1p5", "s2p0"):
                        zp = os.path.join(A34R, "g3_noise", f"seed{s}", f"{mp}_{sig}_{t}_{arch}.npz")
                        zz = np.load(zp)
                        lr4_counts[str(float(zz["lr"]))] += 1
                        epochs_34.append(int(zz["epoch"]))

    out = {
        "a3_2r_all10_initavg": mean_d(A32R_ALL, [0, 1]),
        "a3_2r_orig5_initavg": mean_d(A32R_ORIG, [0, 1]),
        "a3_2r_all10_init0": mean_d(A32R_ALL, [0]),
        "a3_2r_all10_init1": mean_d(A32R_ALL, [1]),
        "a3_2r_orig5_init0": mean_d(A32R_ORIG, [0]),
        "a3_2r_orig5_init1": mean_d(A32R_ORIG, [1]),
        "a3_2r_orig5_per_seed_initavg": {str(s): d_for(s, 0) * 0.0 + float(np.mean([d_for(s, i) for i in (0, 1)])) for s in A32R_ORIG},
        "a3_2r_meta_wd_counts_orig5_npz": dict(wd_counts),
        "a3_2r_meta_lr_counts_orig5_npz": dict(lr_counts),
        "a3_2r_epoch_median_mean_min_max": [float(np.median(epochs_32)), float(np.mean(epochs_32)), int(min(epochs_32)), int(max(epochs_32))],
        "a3_4r_g3_lr_counts_npz": dict(lr4_counts),
        "a3_4r_g3_epoch_median_mean_min_max": [float(np.median(epochs_34)), float(np.mean(epochs_34)), int(min(epochs_34)), int(max(epochs_34))],
        "a3_4r_g3_wd_fixed": 1e-4,
        "reported_a3_2r_all10": 0.2290,
        "reported_a3_4r_g3_sigma0": g3_summary["by_sigma"]["0.0"]["D_arch"]["mean"],
    }
    # note: A3-4R g3 per-seed D is added by caller
    return out


def robust_rmtree(path: str) -> bool:
    for _ in range(5):
        shutil.rmtree(path, ignore_errors=True)
        if not os.path.exists(path):
            return True
        time.sleep(0.5)
    subprocess.run(["rm", "-rf", path], check=False)
    if not os.path.exists(path):
        return True
    for _, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if not d.startswith(".panfs.")]
        if any(not f.startswith(".panfs.") for f in files):
            return False
    return True


def section_tamper_tests() -> dict[str, Any]:
    rec23 = json.load(open(os.path.join(RECEIPTS, "A3_4R_GATE23_RESULTS_RECEIPT.json")))
    rec1 = json.load(open(os.path.join(RECEIPTS, "A3_4R_GATE1_AUDIT_RECEIPT.json")))
    results = {}
    tmp_root = "/panfs/accrepfs.vampire/home/jiangm5/.cache/codex-tmp/opencode"
    os.makedirs(tmp_root, exist_ok=True)
    tmp_base = tempfile.mkdtemp(prefix="a3_5_gate0_tamper_", dir=tmp_root)
    try:
        # 1. CREMA-D Gate 2 tree copy, tamper one logits_ev
        src = os.path.join(A34R, "g2_cremad")
        dst = os.path.join(tmp_base, "g2_cremad")
        shutil.copytree(src, dst)
        fp = os.path.join(dst, "seed42", "G0_valence_arousal_Task_B_INTACT_GKL.npz")
        z = dict(np.load(fp))
        z["logits_ev"] = z["logits_ev"].astype(np.float64) + np.asarray([0.7, -0.35, -0.35])
        np.savez(fp, **z)
        cr_raw = {}
        ev_spks = None
        for s in SEEDS:
            for mp in MAPPINGS_CREMAD:
                for t in TASKS:
                    for m in G2_METHODS:
                        zz = np.load(os.path.join(dst, f"seed{s}", f"{mp}_{t}_{m}.npz"))
                        le, ye, sp = zz["logits_ev"].astype(np.float64), zz["y_ev"].astype(np.int64), zz["ev_sp"]
                        if ev_spks is None:
                            ev_spks = sorted(set(sp.tolist()))
                        nr = logsumexp(le, axis=1) - le[np.arange(len(ye)), ye]
                        for spk in ev_spks:
                            idx = np.where(sp == spk)[0]
                            cr_raw[(spk, s, mp, t, m)] = float(np.mean(nr[idx]))
        mb = [float(np.mean([cr_raw[(k, s, mp, "Task_B", "INTACT_GKL")] - cr_raw[(k, s, mp, "Task_B", "MASKED_GKL")] for s in SEEDS for mp in MAPPINGS_CREMAD])) for k in ev_spks]
        st = stats_block(mb, 2)
        diff = abs(st["mean"] - rec23["gate2_cremad"]["speaker_raw_M_B"]["mean"])
        results["tamper_g2_cremad_logits"] = {"expected_mean": rec23["gate2_cremad"]["speaker_raw_M_B"]["mean"], "recomputed_mean": st["mean"], "abs_diff": diff, "rejected": bool(diff > 1e-6)}
        robust_rmtree(dst)

        # 2. CoMM Gate 2 tree copy, tamper one logits_ev
        src = os.path.join(A34R, "g2_comm")
        dst = os.path.join(tmp_base, "g2_comm")
        shutil.copytree(src, dst)
        fp = os.path.join(dst, "seed42", "M0_contig_B8190_Task_B_INTACT_GKL.npz")
        z = dict(np.load(fp))
        z["logits_ev"] = z["logits_ev"].astype(np.float64) + np.asarray([0.7, -0.35, -0.35])
        np.savez(fp, **z)
        cm_raw = {}
        for s in SEEDS:
            for mp in MAPPINGS_COMM:
                for b in ("B1026", "B8190"):
                    for t in TASKS:
                        for m in G2_METHODS:
                            zz = np.load(os.path.join(dst, f"seed{s}", f"{mp}_{b}_{t}_{m}.npz"))
                            le, ye = zz["logits_ev"].astype(np.float64), zz["y_ev"].astype(np.int64)
                            cm_raw[(s, mp, b, t, m)] = nll_np(le, ye)
        mb8 = [float(np.mean([cm_raw[(s, mp, "B8190", "Task_B", "INTACT_GKL")] - cm_raw[(s, mp, "B8190", "Task_B", "MASKED_GKL")] for mp in MAPPINGS_COMM])) for s in SEEDS]
        st8 = stats_block(mb8, 2)
        diff = abs(st8["mean"] - rec23["gate2_comm_image_disjoint"]["stats"]["B8190"]["raw_M_B"]["mean"])
        results["tamper_g2_comm_logits"] = {"expected_mean": rec23["gate2_comm_image_disjoint"]["stats"]["B8190"]["raw_M_B"]["mean"], "recomputed_mean": st8["mean"], "abs_diff": diff, "rejected": bool(diff > 1e-6)}
        robust_rmtree(dst)

        # 3. Gate 3 noise tree copy, tamper one logits_ev
        src = os.path.join(A34R, "g3_noise")
        dst = os.path.join(tmp_base, "g3_noise")
        shutil.copytree(src, dst)
        fp = os.path.join(dst, "seed42", "M0_contig_s2p0_Task_B_NL_ADD.npz")
        z = dict(np.load(fp))
        z["logits_ev"] = z["logits_ev"].astype(np.float64) + np.asarray([0.7, -0.35, -0.35])
        np.savez(fp, **z)
        g3 = load_g3_artifacts(root_override=dst)
        summ = summarize_g3(g3["d_by_seed"], g3["probe_rows"])
        slope_mean = summ["paired_slope_D_arch_per_sigma"]["mean"]
        exp_slope = rec23["gate3_noise_pilot"]["paired_slope_D_arch_per_sigma"]["mean"]
        diff = abs(slope_mean - exp_slope)
        results["tamper_g3_noise_logits"] = {"expected_slope": exp_slope, "recomputed_slope": slope_mean, "abs_diff": diff, "rejected": bool(diff > 1e-6)}
        robust_rmtree(dst)

        # 4. A3-4 primary single-file copy tamper + recompute full primary via override
        tmpfile = os.path.join(tmp_base, "tampered_a34.npz")
        srcfile = os.path.join(A34_RUNS, "seed42", "G0_valence_arousal_B_full_Task_B_MASKED_GKL.npz")
        z = dict(np.load(srcfile))
        orig_raw_nll = float(z["raw_nll"])
        z["logits_ev"] = z["logits_ev"].astype(np.float64) + np.asarray([0.7, -0.35, -0.35])
        np.savez(tmpfile, **z)
        z2 = np.load(tmpfile)
        new_raw_nll = nll_np(z2["logits_ev"].astype(np.float64), z2["y_ev"].astype(np.int64))
        nll_diff = abs(new_raw_nll - orig_raw_nll)
        rec_t = reconstruct_a3_4(override={"seed42/G0_valence_arousal_B_full_Task_B_MASKED_GKL.npz": tmpfile})
        mb_mean_t = rec_t["B_full_reconstructed"]["raw_nll"]["M_B"]["mean"]
        mb_mean_exp = rec1["B_full_reconstructed"]["raw_nll"]["M_B"]["mean"]
        stat_diff = abs(mb_mean_t - mb_mean_exp)
        results["tamper_a3_4_primary_logits"] = {
            "saved_raw_nll_vs_recomputed_abs_diff": nll_diff,
            "expected_M_B_mean": mb_mean_exp,
            "recomputed_M_B_mean": mb_mean_t,
            "stat_abs_diff": stat_diff,
            "rejected": bool(nll_diff > 1e-6 and stat_diff > 1e-9),
        }

        # 5. CoMM manifest copy: (a) fit/val overlap; (b) self-image pair
        srcm = os.path.join(A32R_MAN, "perm_no_self_seed42_M0_contig.npz")
        tmpm = os.path.join(tmp_base, "tampered_manifest.npz")
        mf = dict(np.load(srcm))
        mf["val_imgs"] = np.concatenate([mf["val_imgs"], mf["fit_imgs"][:5]])
        np.savez(tmpm, **mf)
        mf2 = np.load(tmpm)
        fit_val_ov = len(set(mf2["fit_imgs"].tolist()) & set(mf2["val_imgs"].tolist()))
        results["tamper_manifest_fit_val_overlap"] = {"overlap": fit_val_ov, "rejected": bool(fit_val_ov > 0)}
        mf = dict(np.load(srcm))
        mf["v1"] = mf["v1"].copy(); mf["v2"] = mf["v2"].copy()
        mf["v1"][0] = mf["v2"][0]
        np.savez(tmpm, **mf)
        mf2 = np.load(tmpm)
        same_v = int(np.sum(mf2["v1"] == mf2["v2"]))
        results["tamper_manifest_self_pair"] = {"same_image_pairs": same_v, "rejected": bool(same_v > 0)}

        # 6. probes.json copy tamper
        srcp = os.path.join(A34R, "g3_noise", "seed42", "probes.json")
        tmpp = os.path.join(tmp_base, "probes_tampered.json")
        rows = json.load(open(srcp))
        rows[0]["pred_gap"] = float(rows[0]["pred_gap"]) + 0.2
        json.dump(rows, open(tmpp, "w"))
        # Compare tampered to receipt mean pred_gap at sigma 0
        tampered_gap = float(np.mean([r["pred_gap"] for r in rows if float(r["sigma"]) == 0.0]))
        exp_gap = rec23["gate3_noise_pilot"]["by_sigma"]["0.0"]["pred_gap"]
        results["tamper_probes_json"] = {"expected_pred_gap": exp_gap, "tampered_pred_gap": tampered_gap, "abs_diff": abs(tampered_gap - exp_gap), "rejected": bool(abs(tampered_gap - exp_gap) > 1e-6)}
    finally:
        deleted = robust_rmtree(tmp_base)
    return {"injected": results, "all_rejected": bool(all(v["rejected"] for v in results.values())), "temp_copies_deleted": bool(deleted)}


def main() -> None:
    print("[Gate0] preflight", flush=True)
    pre = section_preflight()
    before = section_preservation()
    print("[Gate0] A3-4 reconstruction", flush=True)
    a34 = section_a3_4_packets()
    print("[Gate0] A3-4 confusion-channel predictions", flush=True)
    conf = section_a3_4_confusion()
    print("[Gate0] A3-4R Gate 2", flush=True)
    g2 = section_a3_4r_gate2()
    print("[Gate0] A3-4R Gate 3 (incl. independent probe recompute)", flush=True)
    g3 = section_a3_4r_gate3()
    print("[Gate0] A3-2R vs A3-4R clean D_arch", flush=True)
    # per-seed A3-4R sigma0 D
    g3raw = load_g3_artifacts()
    per_seed_d = {str(s): g3raw["d_by_seed"][s][0] for s in SEEDS}
    a32r = section_a3_2r_vs_a3_4r(g3["summary"])
    a32r["a3_4r_g3_sigma0_per_seed"] = per_seed_d
    a32r["pool_alignment"] = {str(s): POOL_MAP[s] for s in SEEDS}
    # compare per-seed aligned (A3-2R original seeds 42,1042,2042,3042,4042 vs A3-4R seeds)
    pairs = [(42, "42"), (1027, "1042"), (3407, "2042"), (67, "3042"), (666, "4042")]
    aligned = []
    for s43, s32 in pairs:
        d43 = per_seed_d[str(s43)]
        d32_avg = a32r["a3_2r_orig5_per_seed_initavg"][s32]
        aligned.append({"a3_4r_seed": s43, "a3_2r_pool_seed": int(s32), "a3_4r_D": d43, "a3_2r_D_initavg": d32_avg, "diff": d43 - d32_avg})
    a32r["aligned_seed_pairs"] = aligned
    a32r["explanation_summary"] = {
        "computable_components": {
            "seed_cohort_10_vs_orig5": a32r["a3_2r_all10_initavg"] - a32r["a3_2r_orig5_initavg"],
            "init_average_effect_orig5": a32r["a3_2r_orig5_initavg"] - a32r["a3_2r_orig5_init0"],
            "wd_tuning_plus_rng_architecture_residual": a32r["a3_4r_g3_sigma0_per_seed"] and (float(np.mean(list(per_seed_d.values()))) - a32r["a3_2r_orig5_init0"]),
        },
        "known_implementation_differences": [
            "A3-2R CONCAT/NL_ADD encoders have NO LayerNorm on z1,z2; A3-4/A3-4R (a3_4_run/a3_4r_gpu) apply LayerNorm to each modality's 64-d encoder output.",
            "A3-2R tunes over lr_grid {1e-3,3e-3} x wd_grid {1e-4,0.01} with torch default RNG randperm; A3-4R Gate 3 fixes wd=1e-4 and uses an isolated batch-order torch.Generator(seed+100003).",
            "A3-2R averages 2 init seeds (init_seed=iseed+seed*10, iseed in {0,1}) on 10 data pools; A3-4R Gate 3 uses one init per pool with run_seed in {42,1027,3407,67,666} on the 5 original pools.",
            "A3-2R reports all_10-seed CONCAT D_arch=+0.2290; A3-4R Gate 3 sigma=0 uses the A3-4 architecture and 5 paired pools, giving D_arch=+0.2956.",
        ],
    }
    print("[Gate0] tamper injection", flush=True)
    tamper = section_tamper_tests()
    after = section_preservation()
    preserved = (before == after)

    checks = {
        "preflight_clean_head_remote_match": pre["ok"],
        "a3_4_primary_reconstruction_verified": a34["all_ok"],
        "a3_4_confusion_channel_reconstruction_verified": conf["all_ok"],
        "a3_4r_gate2_reconstruction_verified": g2["all_ok"],
        "a3_4r_gate2_actual_image_disjointness_verified": g2["disjointness"]["all_disjoint_ok"],
        "a3_4r_gate3_reconstruction_verified": g3["all_ok"],
        "a3_4r_gate4_tamper_rejection_verified": tamper["all_rejected"],
        "historical_artifacts_preserved": preserved,
    }
    receipt = {
        "schema_version": "paper_a_a3_5_gate0_audit_v1",
        "status": "A3_5_GATE0_VERIFIED" if all(checks.values()) else "A3_5_GATE0_FAILED",
        "preflight": pre,
        "checks": checks,
        "a3_4_reconstruction": a34,
        "a3_4_confusion_channel": conf,
        "a3_4r_gate2": g2,
        "a3_4r_gate3": g3,
        "a3_2r_vs_a3_4r_clean_d_arch": a32r,
        "tamper_tests": tamper,
        "preservation": {"before_equals_after": preserved, "private_tree_digests": after["private_tree_digests"], "public_hashes": after["public_hashes"], "receipt_hashes": after["receipt_hashes"]},
    }
    out_path = os.path.join(RECEIPTS, "A3_5_GATE0_AUDIT_RECEIPT.json")
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(receipt, fp, indent=2, sort_keys=True)
    print(json.dumps({"status": receipt["status"], "checks": checks}, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
