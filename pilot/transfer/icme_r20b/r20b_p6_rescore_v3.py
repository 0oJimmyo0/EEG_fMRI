#!/usr/bin/env python3
"""ICME-R20B Task B: re-score existing P6-B1/C/D predictions under gate.

Strictly read-only use of existing authorized P6-B1/C/D prediction artifacts and
training-role targets. No fitting, refitting, extraction, downloads or GPU.
Retrospective discovery only: 12 participants / 15 training-role scans, 4 folds.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import pathlib
import sys
import time
from typing import Any

import numpy as np
from scipy import stats as scipy_stats

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
for _p in (str(WT / "pilot/transfer/p6/p6b1"), str(WT / "pilot/transfer/p6/p6c"), str(WT / "pilot/transfer/p6/p6d"), str(WT / "pilot/transfer/p6/p6a1")):
    if _p not in sys.path: sys.path.insert(0, _p)

import p6b1_full_common as b1c  # noqa: E402
import p6b1_targets as b1t  # noqa: E402

R15B = WT / "pilot/transfer/icme_r20b"
PRIV_OUT = pathlib.Path(os.environ.get("ICME_R20B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r20b-internal")))
P6B1_ROOT = pathlib.Path(os.environ.get("P6B1_PRIVATE_ROOT", str(WT.parent / "runs/p6b1-full")))
P6C_ROOT = pathlib.Path(os.environ.get("P6C_PRIVATE_ROOT", str(WT.parent / "runs/p6c-discovery")))
P6D_ROOT = pathlib.Path(os.environ.get("P6DA_PRIVATE_ROOT", os.environ.get("P6D_PRIVATE_ROOT", str(WT.parent / "runs/p6d-discovery"))))
DATA_ROOT = pathlib.Path(os.environ["NEUROBOLT_DATA"]) if os.environ.get("NEUROBOLT_DATA") else None
SUPPORT = 501; N_ROI = 64; N_PART = 12; N_DRAW = 12
BUDGETS = (360, 720, 1440); NS = (3, 6, 9)
METRICS = ("common_reference_nmse", "pearson_r", "r2_eval")
SIGNS12 = np.array(list(itertools.product([-1.0, 1.0], repeat=N_PART)), dtype=np.float64)


def load_json(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))



def write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8"); return
    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader(); w.writerows(rows)

def view_array(mm: np.memmap, entry: dict, label: str) -> np.ndarray:
    dt = np.dtype(entry["dtype"]); shape = tuple(int(x) for x in entry["shape"])
    off = int(entry["offset"]); nb = int(entry["nbytes"])
    if off < 0 or nb <= 0 or off + nb > mm.shape[0] or int(np.prod(shape)) * dt.itemsize != nb:
        raise RuntimeError(f"invalid array view {label}")
    return np.frombuffer(mm[off:off + nb], dtype=dt, count=int(np.prod(shape))).reshape(shape)


def scan_metrics(P: np.ndarray, Y: np.ndarray, ref: np.ndarray) -> tuple[float, float, float]:
    P = np.asarray(P, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
    if P.shape != (SUPPORT, N_ROI) or Y.shape != (SUPPORT, N_ROI) or not np.isfinite(P).all() or not np.isfinite(Y).all():
        raise RuntimeError("invalid prediction/target shape or nonfinite value")
    err = Y - P
    nmse = float(np.mean(np.mean(err * err, axis=0) / ref))
    mu_p = P.mean(axis=0); mu_y = Y.mean(axis=0)
    dp = P - mu_p[None, :]; dy = Y - mu_y[None, :]
    var_p = np.mean(dp * dp, axis=0); var_y = np.mean(dy * dy, axis=0)
    if np.any(var_y <= 1e-12): raise RuntimeError("near-constant target ROI")
    cov = np.mean(dp * dy, axis=0)
    sp = np.sqrt(var_p); sy = np.sqrt(var_y)
    mask = (sp > 0.0) & (sy > 0.0)
    cov_safe = np.where(mask, sp * sy, 1.0)
    pear = np.where(var_p <= 1e-24, 0.0, np.where(mask, cov / cov_safe, 0.0))
    pear = np.clip(pear, -1.0, 1.0)
    r = float(np.mean(pear))
    r2 = float(np.mean(1.0 - np.sum(err * err, axis=0) / np.sum(dy * dy, axis=0)))
    return nmse, r, r2


def paired_stats(x: np.ndarray) -> dict:
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size; mean = float(arr.mean()); sd = float(arr.std(ddof=1)); se = sd / math.sqrt(n)
    if se <= 0.0:
        lo = hi = mean; p = 1.0 if mean == 0.0 else 0.0
    else:
        tc = float(scipy_stats.t.ppf(0.975, df=n - 1)); lo = mean - tc * se; hi = mean + tc * se
        p = float(2.0 * scipy_stats.t.sf(abs(mean / se), df=n - 1))
    return {"mean": mean, "sd_sample": sd, "se": se, "ci95_low": lo, "ci95_high": hi, "p_t": p, "n": int(n)}


def signflip_p(x: np.ndarray, signs: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64); obs = abs(float(x.mean()))
    if obs == 0.0: return 1.0
    return float(np.mean(np.abs(signs @ x) / float(len(x)) >= obs - 1e-15))


def condition_key_str(k: tuple) -> str:
    group, variant, arm, pca, budget, n = k
    return f"{group}|{variant}|{arm}|{pca if pca is not None else 'None'}|B{int(budget)}|N{int(n)}"


def key_tuple_from_group_key(d: dict) -> tuple:
    return (str(d["group"]), str(d["variant"]), str(d["arm"]), d.get("pca_rank"), int(d["budget"]), int(d["n_participants"]))


def _pair_mean_by_participant(vals: list[tuple[int, float]]) -> dict[int, float]:
    buckets: dict[int, list[float]] = {}
    for pidx, v in vals:
        buckets.setdefault(pidx, []).append(float(v))
    return {pidx: float(np.mean(v)) for pidx, v in buckets.items()}


def verify_frozen_manifest() -> dict:
    path = HERE / "R20B_PROTOCOL_FREEZE_MANIFEST.json"
    if not path.is_file():
        raise RuntimeError("R20B protocol freeze manifest missing")
    manifest = load_json(path)
    for rel, info in manifest["frozen_files"].items():
        fp = WT / rel
        actual = hashlib.sha256(fp.read_bytes()).hexdigest()
        if actual != info["sha256"] or fp.stat().st_size != int(info["bytes"]):
            raise RuntimeError(f"frozen file changed after protocol freeze: {rel}")
    return manifest


def main() -> int:
    verify_frozen_manifest()
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true", help="validate metadata/folds/paths only; do not load targets or score")
    args = ap.parse_args()
    t0 = time.time(); cpu0 = time.process_time()
    if DATA_ROOT is None and not args.preflight:
        raise RuntimeError("NEUROBOLT_DATA environment variable required")
    PRIV_OUT.mkdir(parents=True, exist_ok=True, mode=0o700)

    # --- frozen P6-B1 validation and role/fold binding ---
    b1c.verify_full_config(); b1c.verify_full_preaccess_freeze()
    pre = b1c.load_full_predeclaration(P6B1_ROOT)
    rb = b1c.verify_full_role_binding(pre)
    manifest = load_json(b1c.MANIFEST_PATH)
    if hashlib.sha256(b1c.MANIFEST_PATH.read_bytes()).hexdigest() != b1c.MANIFEST_SHA256:
        raise RuntimeError("allocation manifest hash mismatch")
    allocs = manifest["allocations"]
    if len(allocs) != 432 or len(manifest["inner_partitions"]) != 100:
        raise RuntimeError("manifest structure invalid")
    alloc_by_id = {str(a["allocation_id"]): a for a in allocs}
    if len(alloc_by_id) != 432: raise RuntimeError("duplicate allocation ids")
    # Validate P6-C/P6-D training-role bindings are the same 12 participants/15 scans/4 folds.
    pc_pre = load_json(P6C_ROOT / "p6c_predeclaration.json")
    pd_pre = load_json(P6D_ROOT / "p6da_predeclaration.json")
    for nm, pp in (("P6C", pc_pre), ("P6D", pd_pre)):
        flags = pp.get("access_flags", {})
        if pp.get("role") != "training-only" or flags.get("development") is not False or flags.get("locked_test") is not False:
            raise RuntimeError(f"{nm} role/access flags invalid")
        if set(pp.get("target_scan_ids", [])) != set(pre["target_scan_ids"]):
            raise RuntimeError(f"{nm} training target scan scope differs from P6-B1")
        if pp.get("training_manifest", {}).get("sha256") != pre.get("training_manifest", {}).get("sha256"):
            raise RuntimeError(f"{nm} training manifest differs from P6-B1")
        if pp.get("immutable_split", {}).get("sha256") != pre.get("immutable_split", {}).get("sha256"):
            raise RuntimeError(f"{nm} immutable split differs from P6-B1")
        if pp.get("allocation_manifest_sha256") != b1c.MANIFEST_SHA256:
            raise RuntimeError(f"{nm} allocation manifest binding differs")

    b1_res = load_json(P6B1_ROOT / "full/results/scoring_results_private.json")
    c_res = load_json(P6C_ROOT / "results/scoring_results_private.json")
    d_res = load_json(P6D_ROOT / "results/task2_interventions_private.json")
    b1_keys = [key_tuple_from_group_key(k) for k in b1_res["group_keys"]]
    c_keys = [key_tuple_from_group_key(k) for k in c_res["group_keys"]]
    d_keys = [key_tuple_from_group_key(k) for k in d_res["group_keys"]]
    if (len(b1_keys), len(c_keys), len(d_keys)) != (432, 96, 28):
        raise RuntimeError("stored condition group counts invalid")
    for nm, keys in (("P6B1", b1_keys), ("P6C", c_keys), ("P6D", d_keys)):
        if len(set(keys)) != len(keys): raise RuntimeError(f"{nm} duplicate condition keys")
    if not all(k[0] == "transductive" for k in d_keys[:24]) or not all(k[0] == "ubm_alternative" for k in d_keys[24:]):
        raise RuntimeError("P6D group key order unexpected")
    p_alias_sorted = sorted(rb["participant_alias_to_id"].keys())
    p_index = {pa: i for i, pa in enumerate(p_alias_sorted)}
    if len(p_alias_sorted) != 12: raise RuntimeError("participant count != 12")
    participant_universe: dict[int, int] = {}
    for u in range(4):
        for pa in rb["folds_by_universe"][str(u)]["held_participants"]:
            pidx = p_index[pa]
            if pidx in participant_universe: raise RuntimeError("participant duplicated across folds")
            participant_universe[pidx] = u
    if len(participant_universe) != 12: raise RuntimeError("participant universe mapping incomplete")
    if args.preflight:
        # structural preflight only (no targets/predictions scoring)
        n_idx = (len(list((P6B1_ROOT / "full/artifacts").glob("*/u*.index.json"))),
                 len(list((P6C_ROOT / "artifacts").glob("*/u*.index.json"))),
                 len(list((P6D_ROOT / "artifacts/transductive").glob("*/u*.index.json"))),
                 len(list((P6D_ROOT / "artifacts/ubm_alternative").glob("*/*.index.json"))))
        print(json.dumps({"preflight": "PASS", "index_files": n_idx,
                          "folds": 4, "fit_participants_per_fold": 9, "held_participants_per_fold": 3,
                          "training_scans": 15, "participants": 12,
                          "conditions": {"P6B1": len(b1_keys), "P6C": len(c_keys), "P6D": len(d_keys)}}))
        return 0

    # --- load authorized training-role targets (15 scans, checksum verified before decode) ---
    target_role = {"target_scan_ids": rb["allowlist_scans"], "split": rb["split"], "release_metadata": rb["release_metadata"]}
    targets: dict[str, np.ndarray] = {}
    for alias in rb["all_scan_aliases"]:
        sid = rb["scan_alias_to_id"][alias]
        rec = b1t.load_training_target_support(pre, role_binding=target_role, scan_id=sid, timing=None, data_root=DATA_ROOT)
        qa = rec["qa"]
        if not (qa["source_checksum_verified_before_decode"] and qa["roi_order_digest_verified"] and qa["support_rows_verified"]
                and qa["target_values_finite"] and qa["target_array_persisted"] is False and qa["support_frame_labels_first_last"] == [41, 541]):
            raise RuntimeError("target QA failed")
        arr = np.asarray(rec["support_target"], dtype=np.float64)
        if arr.shape != (SUPPORT, N_ROI) or not np.isfinite(arr).all(): raise RuntimeError("target shape/finite invalid")
        targets[alias] = arr
    if len(targets) != 15: raise RuntimeError("expected 15 training target scans")
    ref_var: dict[int, np.ndarray] = {}
    ref_hash_match = {}
    for u in range(4):
        fit_aliases = rb["folds_by_universe"][str(u)]["fit_scans"]
        fit_ps = {rb["scan_alias_to_participant_alias"][a] for a in fit_aliases}
        if len(fit_ps) != 9 or fit_ps != set(rb["folds_by_universe"][str(u)]["fit_participants"]):
            raise RuntimeError("fold common-reference participant set invalid")
        var = np.concatenate([targets[a] for a in fit_aliases], axis=0).var(axis=0, ddof=0)
        if not np.isfinite(var).all() or np.any(var <= 1e-12): raise RuntimeError("invalid common-reference variance")
        ref_var[u] = var
        hsh = hashlib.sha256(var.tobytes()).hexdigest()
        ref_hash_match[u] = bool(hsh == b1_res.get("common_reference_summary", {}).get(str(u), {}).get("variance_sha256_private"))
    if not all(ref_hash_match.values()): raise RuntimeError("common-reference denominator differs from P6-B1")

    # --- baselines: zero (P=0) and allocation-specific training mean (ybar_tr) ---
    base_zero = {(b, n): np.full((N_DRAW, N_PART), np.nan) for b in BUDGETS for n in NS}
    base_tm = {(b, n): np.full((N_DRAW, N_PART), np.nan) for b in BUDGETS for n in NS}
    held_by_u = {}
    for u in range(4):
        f = rb["folds_by_universe"][str(u)]
        held_scans = list(f["held_scans"]); held_ps = list(f["held_participants"])
        hp = {}
        for pa in held_ps:
            hp[pa] = [sa for sa in held_scans if rb["scan_alias_to_participant_alias"][sa] == pa]
        if len(hp) != 3 or any(len(v) < 1 for v in hp.values()): raise RuntimeError("held participant scan map invalid")
        held_by_u[u] = hp
    n_alloc_seen = 0
    for alloc in allocs:
        u = int(alloc["universe"]); b = int(alloc["budget"]); n = int(alloc["n_participants"]); d = int(alloc["draw"])
        if b not in BUDGETS or n not in NS: raise RuntimeError("allocation budget/N invalid")
        slot_info = {int(x["slot"]): x for x in rb["slot_by_universe"][str(u)]}
        segs = []
        for seg in alloc["slot_segments"]:
            alias = str(slot_info[int(seg["slot"])]["fit_scan_alias"])
            st, en, L = int(seg["start"]), int(seg["end_exclusive"]), int(seg["length"])
            if en - st != L or not (0 <= st < en <= SUPPORT): raise RuntimeError("allocation segment bounds invalid")
            segs.append(targets[alias][st:en])
        Ytr = np.concatenate(segs, axis=0)
        if Ytr.shape[0] != b or Ytr.shape[0] != int(alloc["total_frames"]): raise RuntimeError("training rows != budget")
        ybar = Ytr.mean(axis=0)
        V = ref_var[u]
        for pa, scans in held_by_u[u].items():
            pidx = p_index[pa]
            zvals = []
            tvals = []
            for sa in scans:
                Y = targets[sa]
                zvals.append(float(np.mean(np.mean(Y * Y, axis=0) / V)))
                tv = Y - ybar[None, :]
                tvals.append(float(np.mean(np.mean(tv * tv, axis=0) / V)))
            if np.isfinite(base_zero[(b, n)][d, pidx]) or np.isfinite(base_tm[(b, n)][d, pidx]):
                raise RuntimeError("duplicate baseline cell")
            base_zero[(b, n)][d, pidx] = float(np.mean(zvals))
            base_tm[(b, n)][d, pidx] = float(np.mean(tvals))
        n_alloc_seen += 1
    if n_alloc_seen != 432: raise RuntimeError("baseline allocation count != 432")
    for k in base_zero:
        if not (np.isfinite(base_zero[k]).all() and np.isfinite(base_tm[k]).all()): raise RuntimeError("baseline array incomplete")

    # --- model prediction re-scoring (only existing predictions; no fitting) ---
    b1_idx = {k: i for i, k in enumerate(b1_keys)}
    c_idx = {k: i for i, k in enumerate(c_keys)}
    d_idx = {k: i for i, k in enumerate(d_keys)}
    arrays = {
        "P6B1": {m: np.full((len(b1_keys), N_DRAW, N_PART), np.nan, dtype=np.float64) for m in METRICS},
        "P6C": {m: np.full((len(c_keys), N_DRAW, N_PART), np.nan, dtype=np.float64) for m in METRICS},
        "P6D": {m: np.full((len(d_keys), N_DRAW, N_PART), np.nan, dtype=np.float64) for m in METRICS},
    }
    trans_sum = {m: np.zeros((len(d_keys), N_DRAW, N_PART), dtype=np.float64) for m in METRICS}
    trans_cnt = np.zeros((len(d_keys), N_DRAW, N_PART), dtype=np.int64)

    def score_record(pred: np.ndarray, held_aliases: list[str], u: int, draw: int, gidx: int, arr_src: dict, check_duplicate: bool = True) -> None:
        if pred.shape[0] != len(held_aliases) or pred.shape[1:] != (SUPPORT, N_ROI):
            raise RuntimeError("prediction shape mismatch")
        per_p: dict[int, list[tuple[float, float, float]]] = {}
        for hi, sa in enumerate(held_aliases):
            pa = rb["scan_alias_to_participant_alias"][sa]
            pidx = p_index[pa]
            if pidx not in participant_universe or participant_universe[pidx] != u:
                raise RuntimeError("held scan participant not in outer fold")
            md = scan_metrics(pred[hi], targets[sa], ref_var[u])
            per_p.setdefault(pidx, []).append(md)
        if len(per_p) != 3: raise RuntimeError("record does not cover 3 held participants")
        for pidx, vals in per_p.items():
            for mi, m in enumerate(METRICS):
                val = float(np.mean([v[mi] for v in vals]))
                if check_duplicate and np.isfinite(arr_src[m][gidx, draw, pidx]):
                    raise RuntimeError("duplicate metric contribution")
                arr_src[m][gidx, draw, pidx] = val

    # P6-B1: 84 shards, all 432 conditions
    b1_shards = sorted((P6B1_ROOT / "full/artifacts").glob("*/u*.index.json"))
    if len(b1_shards) != 84: raise RuntimeError("P6B1 shard count != 84")
    for sh in b1_shards:
        idx = load_json(sh); task_dir = sh.parent.name; u = int(idx["universe"])
        if idx.get("schema") != "p6b1-full-artifact-shard-index-v1" or idx.get("task_id") != task_dir or int(idx.get("record_count", -1)) != len(idx.get("records", [])):
            raise RuntimeError("P6B1 shard index invalid")
        pdir = P6B1_ROOT / "full/predictions" / task_dir
        pindex = load_json(pdir / f"u{u}.index.json")
        pbin_path = pdir / str(idx["prediction_binary_name"])
        if pbin_path.stat().st_size != int(pindex.get("prediction_bytes", -1)) or int(pindex.get("record_count", -1)) != int(idx["record_count"]):
            raise RuntimeError("P6B1 prediction binary/index mismatch")
        mm = np.memmap(pbin_path, dtype=np.uint8, mode="r")
        try:
            for rec in idx["records"]:
                aid = str(rec["allocation_id"]); alloc = alloc_by_id[aid]
                uu = int(alloc["universe"]); draw = int(alloc["draw"]); b = int(alloc["budget"]); n = int(alloc["n_participants"])
                if uu != u or int(rec["universe"]) != u: raise RuntimeError("P6B1 universe mismatch")
                held_expected = list(rb["folds_by_universe"][str(u)]["held_scans"])
                if set(rec["held_scan_aliases"]) != set(held_expected) or len(rec["held_scan_aliases"]) != len(held_expected):
                    raise RuntimeError("P6B1 held scan aliases mismatch")
                if not set(rec["fit_scan_aliases"]).issubset(set(rb["folds_by_universe"][str(u)]["fit_scans"])):
                    raise RuntimeError("P6B1 fit scan not in outer-fit fold")
                k = (str(rec["group"]), str(rec["variant"]), str(rec["arm"]), rec.get("pca_rank"), b, n)
                if k not in b1_idx: raise RuntimeError(f"unknown P6B1 condition key {k}")
                pred = view_array(mm, rec["prediction"], "p6b1_pred")
                if pred.dtype != np.float32 or not np.isfinite(pred).all(): raise RuntimeError("P6B1 prediction invalid")
                score_record(pred, held_expected, u, draw, b1_idx[k], arrays["P6B1"])
        finally:
            del mm

    print("[R20B-B] P6B1 rescored", flush=True)
    # P6-C random: 40 shards, 80 random conditions; copy verified reused pretrained duplicate 16.
    c_shards = sorted(p for p in (P6C_ROOT / "artifacts").glob("*/u*.index.json"))
    if len(c_shards) != 40: raise RuntimeError("P6C shard count != 40")
    for sh in c_shards:
        idx = load_json(sh); enc = sh.parent.name; u = int(idx["universe"])
        if idx.get("schema") != "p6c-random-artifact-shard-index-v1" or idx.get("encoder_id") != enc or int(idx.get("record_count", -1)) != len(idx.get("records", [])):
            raise RuntimeError("P6C shard index invalid")
        pdir = P6C_ROOT / "predictions" / enc
        pindex = load_json(pdir / f"u{u}.index.json")
        pbin_path = pdir / str(idx["prediction_binary_name"])
        if pbin_path.stat().st_size != int(pindex.get("prediction_bytes", -1)) or int(pindex.get("record_count", -1)) != int(idx["record_count"]):
            raise RuntimeError("P6C prediction binary/index mismatch")
        mm = np.memmap(pbin_path, dtype=np.uint8, mode="r")
        try:
            for rec in idx["records"]:
                aid = str(rec["allocation_id"]); alloc = alloc_by_id[aid]
                uu = int(alloc["universe"]); draw = int(alloc["draw"]); b = int(alloc["budget"]); n = int(alloc["n_participants"])
                if uu != u or str(rec.get("encoder_id")) != enc: raise RuntimeError("P6C universe/encoder mismatch")
                held_expected = list(rb["folds_by_universe"][str(u)]["held_scans"])
                if set(rec["held_scan_aliases"]) != set(held_expected) or len(rec["held_scan_aliases"]) != len(held_expected):
                    raise RuntimeError("P6C held scan aliases mismatch")
                k = ("random", enc, str(rec["arm"]), None, b, n)
                if k not in c_idx: raise RuntimeError(f"unknown P6C random key {k}")
                pred = view_array(mm, rec["prediction"], "p6c_pred")
                if pred.dtype != np.float32 or not np.isfinite(pred).all(): raise RuntimeError("P6C prediction invalid")
                score_record(pred, held_expected, u, draw, c_idx[k], arrays["P6C"])
        finally:
            del mm
    # P6C reused pretrained duplicate groups copied from P6B1 primary (exact same prediction artifacts)
    for variant in ("F1_ordered", "F2_ordered"):
        for arm in ("A", "C"):
            for b in (720, 1440):
                for n in (3, 9):
                    kc = ("pretrained_reused", variant, arm, None, b, n)
                    kb = ("primary", variant, arm, None, b, n)
                    if kc not in c_idx or kb not in b1_idx: raise RuntimeError("reused duplicate mapping missing")
                    for m in METRICS:
                        arrays["P6C"][m][c_idx[kc]] = arrays["P6B1"][m][b1_idx[kb]]

    print("[R20B-B] P6C rescored", flush=True)
    # P6-D transductive: 24 shards (6 variants x 4 universes), scan-level predictions
    d_trans_shards = sorted((P6D_ROOT / "artifacts/transductive").glob("*/u*.index.json"))
    if len(d_trans_shards) != 24: raise RuntimeError("P6D transductive shard count != 24")
    for sh in d_trans_shards:
        idx = load_json(sh); variant = sh.parent.name; u = int(idx["universe"])
        if idx.get("schema") != "p6da-fit-artifact-shard-index-v1" or idx.get("subkind") != "transductive" or idx.get("variant") != variant or int(idx.get("record_count", -1)) != len(idx.get("records", [])):
            raise RuntimeError("P6D transductive shard index invalid")
        pdir = P6D_ROOT / "predictions/transductive" / variant
        pindex = load_json(pdir / f"u{u}.index.json")
        pbin_path = pdir / str(idx["prediction_binary_name"])
        if pbin_path.stat().st_size != int(pindex.get("prediction_bytes", -1)) or int(pindex.get("record_count", -1)) != int(idx["record_count"]):
            raise RuntimeError("P6D transductive prediction mismatch")
        mm = np.memmap(pbin_path, dtype=np.uint8, mode="r")
        try:
            for rec in idx["records"]:
                aid = str(rec["allocation_id"]); alloc = alloc_by_id[aid]
                uu = int(alloc["universe"]); draw = int(alloc["draw"]); b = int(alloc["budget"]); n = int(alloc["n_participants"])
                if uu != u: raise RuntimeError("P6D transductive universe mismatch")
                h_alias = str(rec["held_scan_alias"]); pa = str(rec["held_participant_alias"])
                if h_alias not in rb["folds_by_universe"][str(u)]["held_scans"] or rb["scan_alias_to_participant_alias"][h_alias] != pa:
                    raise RuntimeError("P6D transductive held scan/participant mismatch")
                pidx = p_index[pa]
                if participant_universe.get(pidx) != u: raise RuntimeError("P6D transductive participant fold mismatch")
                k = ("transductive", variant, "A", None, b, n)
                if k not in d_idx: raise RuntimeError(f"unknown P6D transductive key {k}")
                gidx = d_idx[k]
                pred = view_array(mm, rec["prediction"], "p6d_trans_pred")
                if pred.shape != (SUPPORT, N_ROI) or pred.dtype != np.float32 or not np.isfinite(pred).all():
                    raise RuntimeError("P6D transductive prediction invalid")
                vals = scan_metrics(pred, targets[h_alias], ref_var[u])
                for mi, m in enumerate(METRICS):
                    trans_sum[m][gidx, draw, pidx] += vals[mi]
                trans_cnt[gidx, draw, pidx] += 1
        finally:
            del mm
    for mi, m in enumerate(METRICS):
        if np.any(trans_cnt[:24] <= 0): raise RuntimeError("P6D transductive missing participant/draw cell")
        arrays["P6D"][m][:24] = trans_sum[m][:24] / trans_cnt[:24]

    print("[R20B-B] P6D transductive rescored", flush=True)
    # P6-D UBM alternative: 192 allocation shards
    d_ubm_shards = sorted((P6D_ROOT / "artifacts/ubm_alternative").glob("*/*.index.json"))
    if len(d_ubm_shards) != 192: raise RuntimeError("P6D ubm shard count != 192")
    for sh in d_ubm_shards:
        idx = load_json(sh); u = int(idx["universe"])
        if idx.get("schema") != "p6da-fit-artifact-shard-index-v1" or idx.get("subkind") != "ubm_alternative" or int(idx.get("record_count", -1)) != 1:
            raise RuntimeError("P6D ubm shard index invalid")
        rec = idx["records"][0]; aid = str(rec["allocation_id"]); alloc = alloc_by_id[aid]
        if int(alloc["universe"]) != u or int(rec["universe"]) != u: raise RuntimeError("P6D ubm universe mismatch")
        draw = int(alloc["draw"]); b = int(alloc["budget"]); n = int(alloc["n_participants"])
        # artifact directory name is allocation_id; prediction dir similarly
        if sh.parent.name != aid: raise RuntimeError("P6D ubm allocation folder mismatch")
        pdir = P6D_ROOT / "predictions/ubm_alternative" / aid
        pbin = pdir / str(idx["prediction_binary_name"]); pindex = load_json(pdir / f"u{u}.index.json")
        if pbin.stat().st_size != int(pindex.get("prediction_bytes", -1)) or int(pindex.get("record_count", -1)) != 1:
            raise RuntimeError("P6D ubm prediction mismatch")
        held_expected = list(rb["folds_by_universe"][str(u)]["held_scans"])
        if set(rec["held_scan_aliases"]) != set(held_expected) or len(rec["held_scan_aliases"]) != len(held_expected):
            raise RuntimeError("P6D ubm held aliases mismatch")
        k = ("ubm_alternative", "M1_ordered", "A", None, b, n)
        if k not in d_idx: raise RuntimeError("unknown P6D ubm key")
        mm = np.memmap(pbin, dtype=np.uint8, mode="r")
        try:
            pred = view_array(mm, rec["prediction"], "p6d_ubm_pred")
            if pred.shape != (len(held_expected), SUPPORT, N_ROI) or pred.dtype != np.float32 or not np.isfinite(pred).all():
                raise RuntimeError("P6D ubm prediction invalid")
            score_record(pred, held_expected, u, draw, d_idx[k], arrays["P6D"])
        finally:
            del mm

    print("[R20B-B] P6D ubm rescored", flush=True)
    # --- finite/parity checks against stored P6 scoring arrays ---
    for src, arr in arrays.items():
        for m in METRICS:
            if not np.isfinite(arr[m]).all(): raise RuntimeError(f"{src}/{m} incomplete/nonfinite")
    parity = {}
    for src, root, npz_rel in (("P6B1", P6B1_ROOT, "full/results/scoring_arrays_private.npz"),
                               ("P6C", P6C_ROOT, "results/scoring_arrays_private.npz"),
                               ("P6D", P6D_ROOT, "results/task2_scoring_arrays_private.npz")):
        with np.load(root / npz_rel, allow_pickle=False) as z:
            maxabs = 0.0
            ok = True
            for m in METRICS:
                a = arrays[src][m]; b = z[m]
                if a.shape != b.shape: raise RuntimeError(f"{src} array shape mismatch {m}")
                d = np.abs(a - b)
                maxabs = max(maxabs, float(np.max(d)))
                if not np.allclose(a, b, atol=1e-8, rtol=1e-8): ok = False
            parity[src] = {"max_abs_diff": maxabs, "pass_atol1e-8_rtol1e-8": ok}
            if not ok: raise RuntimeError(f"parity failed for {src}: {maxabs}")

    # --- build condition rows and gate ---
    condition_rows = []
    for src, keys, arr in (("P6B1", b1_keys, arrays["P6B1"]), ("P6C", c_keys, arrays["P6C"]), ("P6D", d_keys, arrays["P6D"])):
        for i, k in enumerate(keys):
            group, variant, arm, pca, budget, n = k
            if src == "P6B1":
                stratum = f"P6B1_{group}"
                deployable = "retrospective_discovery_held_fold"
                duplicate = False
            elif src == "P6C":
                stratum = "P6C_random" if group == "random" else "P6C_pretrained_reused_duplicate"
                deployable = "retrospective_discovery_held_fold" if group == "random" else "duplicate_of_P6B1"
                duplicate = group == "pretrained_reused"
            else:
                stratum = "P6D_transductive_non_deployable" if group == "transductive" else "P6D_ubm_alternative_non_deployable_sensitivity"
                deployable = "non_deployable_sensitivity_only"
                duplicate = False
            nmse_p = arr["common_reference_nmse"][i].mean(axis=0)  # participant avg over 12 draws
            r_p = arr["pearson_r"][i].mean(axis=0)
            r2_p = arr["r2_eval"][i].mean(axis=0)
            bz = base_zero[(budget, n)].mean(axis=0); bt = base_tm[(budget, n)].mean(axis=0)
            gz = bz - nmse_p; gt = bt - nmse_p
            sz = paired_stats(gz); st = paired_stats(gt)
            sz["p_signflip"] = signflip_p(gz, SIGNS12)
            st["p_signflip"] = signflip_p(gt, SIGNS12)
            r_mean = float(r_p.mean()); r2_mean = float(r2_p.mean())
            useful = bool(sz["ci95_low"] > 0.0 and st["ci95_low"] > 0.0 and r_mean > 0.0 and r2_mean > 0.0)
            row = {
                "source": src, "stratum": stratum, "deployable_status": deployable, "duplicate_of_p6b1": bool(duplicate),
                "group": group, "variant": variant, "arm": arm, "pca_rank": pca, "budget": budget, "n_participants": n,
                "condition_key": condition_key_str(k),
                "nmse_mean": float(arr["common_reference_nmse"][i].mean()),
                "pearson_r_mean": r_mean, "r2_eval_mean": r2_mean,
                "gain_zero_mean": sz["mean"], "gain_zero_ci95_low": sz["ci95_low"], "gain_zero_ci95_high": sz["ci95_high"],
                "gain_zero_p_t": sz["p_t"], "gain_zero_p_signflip": sz["p_signflip"],
                "gain_tm_mean": st["mean"], "gain_tm_ci95_low": st["ci95_low"], "gain_tm_ci95_high": st["ci95_high"],
                "gain_tm_p_t": st["p_t"], "gain_tm_p_signflip": st["p_signflip"],
                "beats_zero_ci": bool(sz["ci95_low"] > 0.0), "beats_tm_ci": bool(st["ci95_low"] > 0.0),
                "r_pos": bool(r_mean > 0.0), "r2_pos": bool(r2_mean > 0.0),
                "beats_zero_point": bool(sz["mean"] > 0.0), "beats_tm_point": bool(st["mean"] > 0.0),
                "useful": useful,
            }
            condition_rows.append(row)

    # --- allocation preferences by trajectory (source, group, variant, arm, pca_rank, budget) ---
    traj_groups: dict[tuple, list[dict]] = {}
    for row in condition_rows:
        tk = (row["source"], row["group"], row["variant"], row["arm"], row["pca_rank"], row["budget"])
        traj_groups.setdefault(tk, []).append(row)
    preference_rows = []
    for tk, rows in sorted(traj_groups.items(), key=lambda kv: str(kv[0])):
        if len(rows) < 2: continue
        by_n = {r["n_participants"]: r for r in rows}
        ns = sorted(by_n)
        pref = min(ns, key=lambda n: (by_n[n]["nmse_mean"], n))
        ordered = sorted((by_n[n]["nmse_mean"], n) for n in ns)
        margin = float(ordered[1][0] - ordered[0][0])
        preference_rows.append({
            "source": tk[0], "group": tk[1], "variant": tk[2], "arm": tk[3], "pca_rank": tk[4], "budget": tk[5],
            "available_N": "|".join(map(str, ns)), "preferred_N": pref,
            "preference_margin": margin,
            "nmse_by_N": {str(n): float(by_n[n]["nmse_mean"]) for n in ns},
            "all_alloc_useful": bool(all(by_n[n]["useful"] for n in ns)),
            "condition_keys": [by_n[n]["condition_key"] for n in ns],
        })

    # --- strict reversals and directional relative regret between arms ---
    arm_traj: dict[tuple, dict[str, dict]] = {}
    for pr in preference_rows:
        k = (pr["source"], pr["group"], pr["variant"], pr["pca_rank"], pr["budget"])
        arm_traj.setdefault(k, {})[pr["arm"]] = pr
    reversal_rows = []
    for basek, arms in sorted(arm_traj.items(), key=lambda kv: str(kv[0])):
        arm_names = sorted(arms)
        if len(arm_names) < 2: continue
        for a_i in range(len(arm_names)):
            for b_i in range(a_i + 1, len(arm_names)):
                arma = arm_names[a_i]; armb = arm_names[b_i]
                A = arms[arma]; B = arms[armb]
                if A["available_N"] != B["available_N"]: continue
                ns = [int(x) for x in A["available_N"].split("|")]
                if 3 not in ns or 9 not in ns: continue
                A_nmse = {int(k): v for k, v in A["nmse_by_N"].items()}
                B_nmse = {int(k): v for k, v in B["nmse_by_N"].items()}
                G_a = A_nmse[3] - A_nmse[9]; G_b = B_nmse[3] - B_nmse[9]
                pref_a = int(A["preferred_N"]); pref_b = int(B["preferred_N"])
                strict = bool(G_a * G_b < 0 and pref_a != pref_b)
                useful_strict = bool(strict and A["all_alloc_useful"] and B["all_alloc_useful"])
                reg_ab = (B_nmse[pref_a] - B_nmse[pref_b]) / B_nmse[pref_b]
                reg_ba = (A_nmse[pref_b] - A_nmse[pref_a]) / A_nmse[pref_a]
                reversal_rows.append({
                    "source": basek[0], "group": basek[1], "variant": basek[2], "pca_rank": basek[3], "budget": basek[4],
                    "arm_a": arma, "arm_b": armb, "available_N": A["available_N"],
                    "G_a": float(G_a), "G_b": float(G_b), "pref_a": pref_a, "pref_b": pref_b,
                    "strict_reversal": strict, "useful_strict_reversal": useful_strict,
                    "useful_a_all_alloc": bool(A["all_alloc_useful"]), "useful_b_all_alloc": bool(B["all_alloc_useful"]),
                    "regret_a_to_b_rel": float(reg_ab), "regret_b_to_a_rel": float(reg_ba),
                    "max_rel_regret": float(max(reg_ab, reg_ba)),
                })

    # --- summaries ---
    def summarize_rows(rows: list[dict]) -> dict:
        n = len(rows)
        useful = [r for r in rows if r["useful"]]
        return {
            "n_conditions": int(n),
            "n_useful": int(len(useful)),
            "n_beats_zero_ci": int(sum(r["beats_zero_ci"] for r in rows)),
            "n_beats_tm_ci": int(sum(r["beats_tm_ci"] for r in rows)),
            "n_r_pos": int(sum(r["r_pos"] for r in rows)),
            "n_r2_pos": int(sum(r["r2_pos"] for r in rows)),
            "n_beats_zero_point": int(sum(r["beats_zero_point"] for r in rows)),
            "n_beats_tm_point": int(sum(r["beats_tm_point"] for r in rows)),
            "n_beats_both_ci": int(sum(r["beats_zero_ci"] and r["beats_tm_ci"] for r in rows)),
            "useful_condition_keys": [r["condition_key"] for r in useful],
        }
    strata = sorted(set(r["stratum"] for r in condition_rows))
    budget_summary = {str(b): summarize_rows([r for r in condition_rows if r["budget"] == b]) for b in BUDGETS}
    n_summary = {str(n): summarize_rows([r for r in condition_rows if r["n_participants"] == n]) for n in NS}
    rev_summary = {
        "n_arm_pairs": int(len(reversal_rows)),
        "n_strict_reversals": int(sum(r["strict_reversal"] for r in reversal_rows)),
        "n_useful_strict_reversals": int(sum(r["useful_strict_reversal"] for r in reversal_rows)),
        "max_rel_regret_all_pairs": float(max((r["max_rel_regret"] for r in reversal_rows), default=0.0)),
        "mean_rel_regret_all_pairs": float(np.mean([r["max_rel_regret"] for r in reversal_rows])) if reversal_rows else 0.0,
        "max_rel_regret_strict_pairs": float(max((r["max_rel_regret"] for r in reversal_rows if r["strict_reversal"]), default=0.0)),
        "mean_rel_regret_strict_pairs": float(np.mean([r["max_rel_regret"] for r in reversal_rows if r["strict_reversal"]])) if any(r["strict_reversal"] for r in reversal_rows) else 0.0,
    }
    pref_counts_by_stratum = {}
    for stratum in strata:
        sub = [r for r in preference_rows if r["source"] + "_" + r["group"] == stratum or
               (stratum in ("P6B1_primary", "P6B1_global", "P6B1_bridge26", "P6B1_pca") and r["source"] == "P6B1" and r["group"] == stratum.split("_", 1)[1]) or
               (stratum == "P6C_random" and r["source"] == "P6C" and r["group"] == "random") or
               (stratum == "P6C_pretrained_reused_duplicate" and r["source"] == "P6C" and r["group"] == "pretrained_reused") or
               (stratum == "P6D_transductive_non_deployable" and r["source"] == "P6D" and r["group"] == "transductive") or
               (stratum == "P6D_ubm_alternative_non_deployable_sensitivity" and r["source"] == "P6D" and r["group"] == "ubm_alternative")]
        # de-duplicate sub rows
        sub = list({id(x): x for x in sub}.values())
        cnt = {"N3": 0, "N6": 0, "N9": 0}
        for r in sub: cnt[f"N{int(r['preferred_N'])}"] = cnt.get(f"N{int(r['preferred_N'])}", 0) + 1
        pref_counts_by_stratum[stratum] = {"n_preferences": len(sub), "counts": cnt}

    # public output rows and CSVs
    cond_public = [{k: v for k, v in r.items()} for r in condition_rows]
    write_csv(HERE / "R20B_P6_USEFULNESS_CONDITIONS.csv", cond_public)
    pref_public = []
    for r in preference_rows:
        row = {k: v for k, v in r.items() if k not in ("nmse_by_N", "condition_keys")}
        row["nmse_by_N"] = json.dumps(r["nmse_by_N"], sort_keys=True)
        pref_public.append(row)
    write_csv(HERE / "R20B_P6_PREFERENCES.csv", pref_public)
    write_csv(HERE / "R20B_P6_REVERSALS_REGRET.csv", reversal_rows)

    results = {
        "schema": "icme-r20b-p6-rescore-v1", "stage": "ICME-R20B-B",
        "scope": "retrospective discovery only; existing P6-B1/C/D predictions; no fitting/refit",
        "fold_structure_verified": {
            "participants": 12, "training_scans": 15, "outer_folds": 4,
            "fit_participants_per_fold": 9, "held_participants_per_fold": 3,
            "each_participant_held_once": True,
            "held_scan_aliases_verified_against_folds": True,
            "common_reference_variance_matched_p6b1": all(ref_hash_match.values()),
            "role_scope_training_only": True, "development_access": False, "locked_test_access": False,
        },
        "baseline_definitions": {
            "zero": "P=0 all time/ROI; common-reference NMSE averaged over scans within participant, then 12 draws; paired gains baseline-model averaged over draws; 95% paired-t CI across 12 participants.",
            "training_mean": "allocation-specific mean of allocated training target rows per ROI, constant over held scans/time; same participant/draw/CI aggregation.",
            "gate": "useful iff lower 95% paired-t CI of gain over zero >0 AND lower 95% paired-t CI of gain over allocation-specific training-mean >0 AND mean Pearson r >0 AND mean evaluation R2 >0. Exact sign-flip p descriptive only; not gate.",
        },
        "comparability": {
            "cohort": "12-participant/15-training-role-scan NeuroBOLT discovery cohort only; no development/locked-test/external data access",
            "retrospective_discovery_only": True, "external_validation": False, "confirmatory_or_fwer_claim": False,
            "p6b1_budgets": [360, 720, 1440], "p6c_budgets": [720, 1440], "p6d_budgets": [720, 1440],
            "p6c_pretrained_reused_duplicate": "16 groups duplicate P6B1 primary; reported separately and excluded from unique aggregate counts",
            "p6d_transductive_and_ubm": "non-deployable retrospective sensitivity regimes only; not deployable",
        },
        "prediction_artifact_parity": parity,
        "condition_counts": {
            "total_rows": len(condition_rows),
            "unique_nonduplicate_conditions": len([r for r in condition_rows if not r["duplicate_of_p6b1"]]),
            "by_source": {s: int(sum(r["source"] == s for r in condition_rows)) for s in ("P6B1", "P6C", "P6D")},
            "by_stratum": {s: int(sum(r["stratum"] == s for r in condition_rows)) for s in strata},
        },
        "gate_overall": summarize_rows(condition_rows),
        "gate_by_stratum": {s: summarize_rows([r for r in condition_rows if r["stratum"] == s]) for s in strata},
        "gate_by_budget": budget_summary,
        "gate_by_N": n_summary,
        "allocation_preferences": {
            "n_trajectories_with_multiple_N": int(len(preference_rows)),
            "counts_by_stratum": pref_counts_by_stratum,
            "trajectories": preference_rows,
        },
        "reversals_regret": {"summary": rev_summary, "pairs": reversal_rows},
        "resource": {
            "wall_s": float(time.time() - t0), "cpu_s_main": float(time.process_time() - cpu0),
            "cpu_core_hours_approx": float((time.process_time() - cpu0) / 3600.0),
            "workers": 1, "gpu_hours": 0.0, "downloads_bytes": 0,
            "existing_prediction_bytes_p6b1": 9973186560, "existing_prediction_bytes_p6c": 1846886400,
            "existing_prediction_bytes_p6d": 646410240,
        },
    }
    tmp = HERE / "R20B_P6_RESCORE_RESULTS.json.tmp"
    tmp.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, HERE / "R20B_P6_RESCORE_RESULTS.json")
    # private arrays for independent verification (not committed)
    np.savez_compressed(PRIV_OUT / "p6_rescore_arrays_private.npz",
                        b1_nmse=arrays["P6B1"]["common_reference_nmse"], b1_r=arrays["P6B1"]["pearson_r"], b1_r2=arrays["P6B1"]["r2_eval"],
                        c_nmse=arrays["P6C"]["common_reference_nmse"], c_r=arrays["P6C"]["pearson_r"], c_r2=arrays["P6C"]["r2_eval"],
                        d_nmse=arrays["P6D"]["common_reference_nmse"], d_r=arrays["P6D"]["pearson_r"], d_r2=arrays["P6D"]["r2_eval"])
    print(f"[R20B-B] DONE rows={len(condition_rows)} useful={results['gate_overall']['n_useful']} "
          f"strict={rev_summary['n_strict_reversals']} strict_useful={rev_summary['n_useful_strict_reversals']} "
          f"wall={results['resource']['wall_s']:.1f}s cpu_h={results['resource']['cpu_core_hours_approx']:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
