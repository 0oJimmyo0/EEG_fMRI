"""A2-S5 Task 1: acquire/qualify MOSI, Enrico, UCI HAR and build private features.

No scientific outcome is scored here. All splits undershoot only development
partitions; official/sealed test or newly reserved Enrico groups are excluded
from feature/experiment caches.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import pickle
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from PIL import Image
from scipy.stats import skew, kurtosis

from acmmm.paper_a import a2s5_common as c

EXPECTED_DOWNLOADS = {
    "screenshots.zip": {"size": 115135063, "sha256": "303c3fced6012f54606c32bcc3404a68e7aa2f9b046a298a749b4ba3f68e802d",
                        "url": "https://userinterfaces.aalto.fi/enrico/resources/screenshots.zip"},
    "wireframes.zip": {"size": 5543140, "sha256": "8528f66dddfc56a8f7fdc0c8dd25a2b0e3e90136895300ddfc577ab242c88aec",
                       "url": "https://userinterfaces.aalto.fi/enrico/resources/wireframes.zip"},
    "metadata.zip": {"size": 2961783, "sha256": "7b9b93352bd09b1a272403ec237aa74d39df4f5cd3f4de824dbcbfc25eae4919",
                     "url": "https://userinterfaces.aalto.fi/enrico/resources/metadata.zip"},
    "har_uci.zip": {"size": 61005872, "sha256": "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031",
                    "url": "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"},
    "mosi.hdf5": {"size": 166906710, "sha256": "ddd4aba88e830de1b12546dc804a324c17950ceb2952920de0f296448d999da6",
                  "url": "https://drive.google.com/drive/folders/1uEK737LXB9jAlf9kyqRs6B9N6cDncodq"},
    "mosi_data.pkl": {"size": 154041300, "sha256": "1a113ad5edc8b9b625a7e29e6b94a97ecade70494c4e022d9f7ba5affca3bbdc",
                      "url": "https://drive.google.com/drive/folders/1uEK737LXB9jAlf9kyqRs6B9N6cDncodq"},
}
EXPECTED_REPOS = {
    "enrico": "2292f72ef2604139a2a205e291e688270f132943",
    "multibench": "49f9be224f342de005b7f001281f33df4301eb22",
    "cmu_sdk": "4f2eadcd7e7b9e20e83b868cdad385b41830285c",
}
ENRICO_EXCLUSION = "exclude screens flagged in official issues.csv for screenshot or wireframe sources (any severity), including 2 unavailable/corrupt wireframes"


class RestrictedUnpickler(pickle.Unpickler):
    ALLOWED = {
        ("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"),
        ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"),
        ("builtins", "slice"), ("builtins", "range"), ("_codecs", "encode"),
    }

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Forbidden pickle global {module}.{name}")


def _safe_extract(zip_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        bad = [n for n in z.namelist() if n.startswith("/") or ".." in Path(n).parts]
        if bad:
            raise RuntimeError(f"Unsafe zip paths: {bad[:3]}")
        for n in z.namelist():
            if n.endswith("/"):
                continue
            p = Path(n)
            out = dest / p
            out.parent.mkdir(parents=True, exist_ok=True)
            if not out.exists():
                with z.open(n) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)


def _masked_pool(arr: np.ndarray) -> np.ndarray:
    """Pool aligned modality rows over non-zero/non-missing rows; preserve NaN for training-only imputation."""
    a = np.asarray(arr, dtype=np.float64).copy()
    a[~np.isfinite(a)] = np.nan
    safe = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    row_nonzero = np.linalg.norm(safe, axis=1) > 0
    a = a[row_nonzero]
    if a.shape[0] == 0:
        return np.full(a.shape[1], np.nan, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        out = np.nanmean(a, axis=0)
    return np.asarray(out, dtype=np.float64)


def _dhash(path: Path) -> int:
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
        bits = (a[:, 1:] > a[:, :-1]).ravel()
        v = 0
        for b in bits:
            v = (v << 1) | int(b)
        return v


def _greedy_assign_folds(
    groups: list[str],
    class_counts: dict[str, np.ndarray],
    n_folds: int,
    *,
    order_key: str = "deterministic",
) -> dict[str, int]:
    """Assign groups to equal-target folds balancing class sample counts and group counts."""
    total = np.sum([class_counts[g] for g in groups], axis=0)
    K = len(total)
    target_frac = 1.0 / float(n_folds)
    fold_counts = np.zeros((n_folds, K), dtype=np.float64)
    fold_groups = np.zeros(n_folds, dtype=np.int64)
    out: dict[str, int] = {}
    # Rare-class groups first; deterministic hash tie-break.
    def key(g: str) -> tuple[Any, ...]:
        cc = class_counts[g]
        rare = min((total[k] / max(1.0, cc[k])) for k in range(K) if cc[k] > 0) if np.any(cc > 0) else 1e9
        h = hashlib.sha256(f"foldassign|{g}".encode()).hexdigest()
        return (float(rare), -float(np.sum(cc)), h)
    ordered = sorted(groups, key=key)
    total_groups = float(len(groups))
    for g in ordered:
        cc = class_counts[g]
        best_f = 0; best_score = None
        for f in range(n_folds):
            new_c = fold_counts.copy(); new_c[f] += cc
            new_g = fold_groups.copy(); new_g[f] += 1
            score = 0.0
            for k in range(K):
                if total[k] > 0:
                    score += float(np.sum(((new_c[:, k] / total[k]) - target_frac) ** 2))
            score += 0.05 * float(np.sum(((new_g / total_groups) - target_frac) ** 2))
            if best_score is None or score < best_score - 1e-15:
                best_score = score; best_f = f
        out[g] = best_f
        fold_counts[best_f] += cc; fold_groups[best_f] += 1
    return out


def qualify_mosi(stage: Path, prep_dir: Path) -> dict[str, Any]:
    with open(stage / "downloads/mosi_data.pkl", "rb") as f:
        data = RestrictedUnpickler(f, encoding="latin1").load()
    h5 = h5py.File(stage / "downloads/mosi.hdf5", "r")
    assert set(h5.keys()) >= {"COVAREP", "FACET_4.2", "Opinion Segment Labels", "words"}
    text_rows, vision_rows, audio_rows, labels, ids, groups, src_split, ybin = [], [], [], [], [], [], [], []
    label_checks = 0; label_mismatch = 0; missing = {"train": 0, "valid": 0, "test": 0}
    zero_masks = Counter(); total_rows = Counter(); matched_per_split = Counter()
    def matched_key(s: str) -> str:
        m = re.match(r"^(.*)_(\d+)$", s)
        if not m:
            raise ValueError(f"Unexpected MOSI id {s}")
        return f"{m.group(1)}[{int(m.group(2)) - 1}]"
    for split in ("train", "valid", "test"):
        N = len(data[split]["id"])
        total_rows[split] = N
        for i in range(N):
            sid = data[split]["id"][i][0].decode()
            key = matched_key(sid)
            if key not in h5["words"]:
                missing[split] += 1
                continue
            matched_per_split[split] += 1
            if split == "test":
                continue  # sealed test: audit only, don't cache features
            t = np.asarray(data[split]["text"][i], dtype=np.float64)
            tv = _masked_pool(t)
            v = np.asarray(h5["FACET_4.2"][key]["features"], dtype=np.float64)
            vv = _masked_pool(v)
            a = np.asarray(h5["COVAREP"][key]["features"], dtype=np.float64)
            av = _masked_pool(a)
            lab = float(data[split]["labels"][i].ravel()[0])
            hlab = float(h5["Opinion Segment Labels"][key]["features"][0, 0])
            label_checks += 1
            if abs(lab - hlab) > 1e-5:
                label_mismatch += 1
            text_rows.append(tv); vision_rows.append(vv); audio_rows.append(av)
            labels.append(lab); ids.append(sid); groups.append(sid.rsplit("_", 1)[0])
            src_split.append(split); ybin.append(int(lab > 0.0))
            zero_masks["text_rows_zero_slot_seen"] += int(np.sum(np.linalg.norm(t, axis=1) == 0))
            zero_masks["vision_rows_zero_slot_seen"] += int(np.sum(np.linalg.norm(np.nan_to_num(v, nan=0.0), axis=1) == 0))
            zero_masks["audio_rows_zero_slot_seen"] += int(np.sum(np.linalg.norm(np.nan_to_num(a, nan=0.0), axis=1) == 0))
    h5.close()
    # Verify test partition IDs/labels hash without exposing features.
    test_ids = [x[0].decode() for x in data["test"]["id"]]
    test_labels = np.asarray(data["test"]["labels"], dtype=np.float64).reshape(-1)
    test_groups = [s.rsplit("_", 1)[0] for s in test_ids]
    dev_groups = groups
    overlap = set(dev_groups) & set(test_groups)
    if overlap:
        raise RuntimeError(f"MOSI source-video overlap dev/test: {sorted(overlap)[:3]}")
    X_text = np.asarray(text_rows, dtype=np.float32); X_vision = np.asarray(vision_rows, dtype=np.float32)
    X_audio = np.asarray(audio_rows, dtype=np.float32); y = np.asarray(ybin, dtype=np.int8)
    labels_arr = np.asarray(labels, dtype=np.float32)
    groups_arr = np.asarray(groups, dtype="U"); ids_arr = np.asarray(ids, dtype="U")
    split_arr = np.asarray(src_split, dtype="U")
    nonfinite_audit = {
        "language_text_nan_cells": int(np.sum(~np.isfinite(X_text))),
        "vision_FACET_4_2_nan_cells": int(np.sum(~np.isfinite(X_vision))),
        "audio_COVAREP_nan_cells": int(np.sum(~np.isfinite(X_audio))),
        "note": "Non-finite pooled entries retained as NaN for fold-training-only imputation; no evaluation labels used.",
    }
    npz_path = prep_dir / "mosi_dev_features_private_v1.npz"
    np.savez(npz_path, text=X_text, vision=X_vision, audio=X_audio, y=y,
             label_continuous=labels_arr, groups=groups_arr, segment_ids=ids_arr, source_split=split_arr)
    # Split evidence: official train/valid/test have disjoint source-video prefixes.
    train_vids = set(x.rsplit("_", 1)[0] for x in data["train"]["id"][:, 0].astype(str).tolist())
    valid_vids = set(x.rsplit("_", 1)[0] for x in data["valid"]["id"][:, 0].astype(str).tolist())
    return {
        "dataset": "CMU-MOSI", "source": "MultiBench/CMU Multimodal SDK official processed hdf5 and MultiBench Google Drive processed pkl",
        "official_splits": {"train": total_rows["train"], "valid": total_rows["valid"], "test": total_rows["test"]},
        "matched_hdf5_counts": dict(matched_per_split), "missing_hdf5_counts": missing,
        "label_checks_matched": label_checks, "label_mismatches": label_mismatch,
        "development_rows": int(y.size), "development_videos": int(len(set(groups))),
        "sealed_test_rows": int(len(test_ids)), "sealed_test_videos": int(len(set(test_groups))),
        "dev_test_video_overlap": 0,
        "train_valid_video_overlap": int(len(train_vids & valid_vids)),
        "positive_prevalence": float(y.mean()), "binary_definition": "y=1 iff continuous sentiment label > 0",
        "label_range": [float(labels_arr.min()), float(labels_arr.max())],
        "zero_rows_skipped_by_masked_mean": dict(zero_masks),
        "feature_shapes": {"language_text": list(X_text.shape), "vision_FACET_4_2": list(X_vision.shape),
                           "audio_COVAREP": list(X_audio.shape)},
        "feature_hashes": {"language_text": c.arr_sha(X_text), "vision_FACET_4_2": c.arr_sha(X_vision),
                           "audio_COVAREP": c.arr_sha(X_audio)},
        "nonfinite_feature_audit": nonfinite_audit,
        "sealed_test_id_hash": hashlib.sha256("\n".join(test_ids).encode()).hexdigest(),
        "sealed_test_label_hash": c.arr_sha(test_labels),
        "speaker_grouping_note": "Official processed data contain source-video/segment IDs, not speaker IDs; source video is the identifiable independent grouping unit and is disjoint across official train/valid/test. Speaker overlap is not identifiable from these files.",
        "private_feature_file_hash": c.sha_file(npz_path), "private_feature_file_bytes": npz_path.stat().st_size,
        "missingness_note": "Drop segments whose hdf5 raw high-level features are absent; train 1/1284, valid 15/229 (whole video c5xsKMxpXnc), test 0/686; labels match exactly on all matched segments.",
    }


def _sensor_channel_features(x: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Fixed time/frequency features for a window array shape (N,128); no labels."""
    x = np.asarray(x, dtype=np.float64)
    N, L = x.shape
    mean = x.mean(axis=1); std = x.std(axis=1, ddof=0)
    mn = x.min(axis=1); mx = x.max(axis=1)
    med = np.median(x, axis=1); q25 = np.quantile(x, 0.25, axis=1); q75 = np.quantile(x, 0.75, axis=1)
    iqr = q75 - q25; rms = np.sqrt(np.mean(x * x, axis=1)); energy = np.mean(x * x, axis=1)
    mad = np.mean(np.abs(x - mean[:, None]), axis=1)
    zcr = np.mean((x[:, :-1] * x[:, 1:]) < 0, axis=1)
    # Scale-invariant bounded autocorrelation; avoids division by tiny variance
    # on near-constant gravity axes and is clipped to the mathematical range [-1,1].
    a1 = x[:, :-1]; b1 = x[:, 1:]
    den1 = np.sqrt(np.sum(a1 * a1, axis=1) * np.sum(b1 * b1, axis=1)) + 1e-12
    ac1 = np.clip(np.sum(a1 * b1, axis=1) / den1, -1.0, 1.0)
    a2 = x[:, :-2]; b2 = x[:, 2:]
    den2 = np.sqrt(np.sum(a2 * a2, axis=1) * np.sum(b2 * b2, axis=1)) + 1e-12
    ac2 = np.clip(np.sum(a2 * b2, axis=1) / den2, -1.0, 1.0)
    sk = skew(x, axis=1); ku = kurtosis(x, axis=1)
    F = np.fft.rfft(x, axis=1); power = (np.abs(F) ** 2) / float(L)
    freqs = np.fft.rfftfreq(L, d=1.0 / 50.0)
    tot = power.sum(axis=1) + 1e-12
    centroid = (power * freqs[None, :]).sum(axis=1) / tot
    bandwidth = np.sqrt((power * (freqs[None, :] - centroid[:, None]) ** 2).sum(axis=1) / tot)
    pnorm = power / tot[:, None]
    entropy = -np.sum(np.where(pnorm > 0, pnorm * np.log(pnorm + 1e-15), 0.0), axis=1) / math.log(power.shape[1])
    bands = [(0.0, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 15.0), (15.0, 25.0)]
    bp = []
    for lo, hi in bands:
        m = (freqs >= lo) & (freqs < hi) if hi < 25.0 else (freqs >= lo) & (freqs <= hi)
        bp.append(power[:, m].sum(axis=1) / tot)
    cols = [mean, std, mn, mx, med, q25, q75, iqr, rms, energy, mad, zcr, ac1, ac2, sk, ku,
            centroid, bandwidth, entropy] + bp
    names = ["mean", "std", "min", "max", "median", "q25", "q75", "iqr", "rms", "energy", "mad",
             "zcr", "ac1", "ac2", "skew", "kurtosis", "spec_centroid", "spec_bandwidth", "spec_entropy",
             "band_0_2", "band_2_5", "band_5_10", "band_10_15", "band_15_25"]
    return np.column_stack(cols), names


def qualify_har(stage: Path, prep_dir: Path) -> dict[str, Any]:
    root = stage / "data/har/UCI HAR Dataset"
    raw_dir = stage / "data/har/UCI HAR Dataset"
    if not (raw_dir / "train/X_train.txt").is_file():
        outer = stage / "data/har_outer"
        _safe_extract(stage / "downloads/har_uci.zip", outer)
        inner = outer / "UCI HAR Dataset.zip"
        dest = stage / "data/har"
        with zipfile.ZipFile(inner) as z:
            for n in z.namelist():
                if n.endswith("/") or n.startswith("__MACOSX/") or Path(n).name.startswith("._") or Path(n).name == ".DS_Store":
                    continue
                pp = Path(n)
                if pp.is_absolute() or ".." in pp.parts:
                    raise RuntimeError(f"Unsafe HAR zip path {n}")
                out = dest / pp
                out.parent.mkdir(parents=True, exist_ok=True)
                if not out.exists():
                    with z.open(n) as src, open(out, "wb") as dst:
                        shutil.copyfileobj(src, dst)
    # Use validated extracted tree.
    tr_dir = raw_dir / "train"; te_dir = raw_dir / "test"
    y_tr = np.loadtxt(tr_dir / "y_train.txt", dtype=np.int64) - 1
    y_te = np.loadtxt(te_dir / "y_test.txt", dtype=np.int64) - 1
    subj_tr = np.loadtxt(tr_dir / "subject_train.txt", dtype=np.int64)
    subj_te = np.loadtxt(te_dir / "subject_test.txt", dtype=np.int64)
    if set(subj_tr.tolist()) & set(subj_te.tolist()):
        raise RuntimeError("HAR official train/test subject overlap")
    signal_names = [
        "total_acc_x", "total_acc_y", "total_acc_z",
        "body_acc_x", "body_acc_y", "body_acc_z",
        "body_gyro_x", "body_gyro_y", "body_gyro_z",
    ]
    sig = {}
    for name in signal_names:
        sig[name] = np.loadtxt(tr_dir / "Inertial Signals" / f"{name}_train.txt", dtype=np.float64)
        if sig[name].shape != (len(y_tr), 128):
            raise RuntimeError(f"Unexpected HAR signal shape {name}: {sig[name].shape}")
    # Separate blocks: accelerometer = total+body acc (6 channels); gyroscope = 3 body_gyro channels.
    acc_names = [n for n in signal_names if "acc" in n]
    gyr_names = [n for n in signal_names if "gyro" in n]
    acc_cols = []; gyr_cols = []; acc_feature_names = []; gyr_feature_names = []
    for n in acc_names:
        cols, names = _sensor_channel_features(sig[n])
        acc_cols.append(cols); acc_feature_names.extend([f"{n}:{x}" for x in names])
    for n in gyr_names:
        cols, names = _sensor_channel_features(sig[n])
        gyr_cols.append(cols); gyr_feature_names.extend([f"{n}:{x}" for x in names])
    X_acc = np.concatenate(acc_cols, axis=1).astype(np.float32)
    X_gyr = np.concatenate(gyr_cols, axis=1).astype(np.float32)
    if not (np.isfinite(X_acc).all() and np.isfinite(X_gyr).all()):
        raise RuntimeError("Non-finite HAR features")
    groups = np.asarray([f"subject_{int(s):02d}" for s in subj_tr], dtype="U")
    npz_path = prep_dir / "har_dev_features_private_v1.npz"
    np.savez(npz_path, accelerometer=X_acc, gyroscope=X_gyr, y=y_tr.astype(np.int8), groups=groups)
    # Sealed official test audit only (no features cached here).
    test_subjects = sorted(set(int(x) for x in subj_te.tolist()))
    train_subjects = sorted(set(int(x) for x in subj_tr.tolist()))
    return {
        "dataset": "UCI HAR", "source": "UCI Machine Learning Repository dataset 240 v1.0 official zip",
        "official_splits": {"train_windows": int(y_tr.size), "test_windows": int(y_te.size)},
        "train_subjects": [int(x) for x in train_subjects], "test_subjects": [int(x) for x in test_subjects],
        "train_test_subject_overlap": int(len(set(train_subjects) & set(test_subjects))),
        "activities_train_counts": {str(int(k)): int(v) for k, v in Counter(y_tr.tolist()).items()},
        "activities_test_counts_sealed_audit_only": {str(int(k)): int(v) for k, v in Counter(y_te.tolist()).items()},
        "signal_files_train_examined": signal_names,
        "excluded_mixed_descriptor_policy": "Did not use the 561-feature mixed descriptor vector; constructed separate accelerometer (total+body acceleration) and gyroscope (body angular velocity) block features from raw inertial signals only.",
        "feature_shapes": {"accelerometer": list(X_acc.shape), "gyroscope": list(X_gyr.shape)},
        "feature_names": {"accelerometer": acc_feature_names, "gyroscope": gyr_feature_names},
        "feature_hashes": {"accelerometer": c.arr_sha(X_acc), "gyroscope": c.arr_sha(X_gyr)},
        "sealed_test_subject_hash": hashlib.sha256(",".join(map(str, test_subjects)).encode()).hexdigest(),
        "sealed_test_label_hash": c.arr_sha(y_te),
        "labels": "activity id minus 1 (0..5)",
        "private_feature_file_hash": c.sha_file(npz_path), "private_feature_file_bytes": npz_path.stat().st_size,
        "leakage_control": "All windows grouped by participant; official test participants excluded from development arrays; overlapping-window leakage prevented by participant-disjoint split requirement.",
    }


def qualify_enrico(stage: Path, prep_dir: Path) -> dict[str, Any]:
    root = stage / "data/enrico"
    ref = stage / "refs/enrico"
    labels_rows = list(csv.DictReader(open(ref / "design_topics.csv")))
    labels = {r["screen_id"]: r["topic"] for r in labels_rows}
    issues = list(csv.DictReader(open(ref / "issues.csv")))
    flagged = {r["screen_id"] for r in issues if r["source"] in ("screenshot", "wireframe")}
    if not (root / "screenshots/60061.jpg").exists():
        for fn in ("screenshots.zip", "wireframes.zip", "metadata.zip"):
            _safe_extract(stage / "downloads" / fn, root)
    # Validate images and hashes.
    valid = []; invalid = []; sha_ss = defaultdict(list); sha_wf = defaultdict(list)
    dims = Counter()
    for sid in sorted(labels):
        if sid in flagged:
            continue
        ok = True
        for kind, ext, store in (("screenshots", "jpg", sha_ss), ("wireframes", "png", sha_wf)):
            p = root / kind / f"{sid}.{ext}"
            try:
                with Image.open(p) as im:
                    im.load(); dims[(kind, tuple(im.size), im.mode)] += 1
            except Exception:
                ok = False; invalid.append([sid, kind]); break
            store[hashlib.sha256(p.read_bytes()).hexdigest()].append(sid)
        if ok:
            valid.append(sid)
    # App grouping + near-duplicate merges (app or exact/near duplicate <=2 dHash).
    appmap = {}
    empty_meta = 0
    for s in valid:
        mp = root / "metadata" / f"{s}.json"
        md = json.loads(mp.read_text()) if mp.exists() else {}
        app = md.get("app_id")
        if app is None:
            empty_meta += 1; app = f"SCREEN_ONLY:{s}"
        appmap.setdefault(app, []).append(s)
    parent = {s: s for s in valid}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    for grp in appmap.values():
        for s in grp[1:]:
            union(grp[0], s)
    hs = np.asarray([_dhash(root / "screenshots" / f"{s}.jpg") for s in valid], dtype=np.uint64)
    near_pairs = []; exact_wf_pairs = []
    # exact wireframe duplicates
    for dig, lst in sha_wf.items():
        if len(lst) > 1:
            exact_wf_pairs.append(sorted(lst))
            for s in lst[1:]:
                union(lst[0], s)
    # near screenshot dHash hamming <=2 (checked vectorized per row)
    for i in range(len(valid)):
        xor = np.bitwise_xor(hs[i], hs[i + 1:])
        if xor.size == 0:
            continue
        dist = np.unpackbits(xor.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)
        for off in np.where(dist <= 2)[0]:
            j = i + 1 + int(off)
            near_pairs.append((valid[i], valid[j], int(dist[off])))
            union(valid[i], valid[j])
    comp = defaultdict(list)
    for s in valid:
        comp[find(s)].append(s)
    group_names = []
    group_of_screen = {}
    for members in comp.values():
        gname = "group_" + min(members)
        group_names.append(gname)
        for s in members:
            group_of_screen[s] = gname
    # Group class-count matrix: number of screens per class in each group.
    classes = sorted(set(labels[s] for s in valid))
    K = len(classes); class_idx = {k: i for i, k in enumerate(classes)}
    groups = sorted(group_names)
    class_counts = {g: np.zeros(K, dtype=np.float64) for g in groups}
    for s in valid:
        class_counts[group_of_screen[s]][class_idx[labels[s]]] += 1.0
    # Assign groups to 6 buckets: one app/duplicate-disjoint reserve (~1/6) + 5 outer dev folds.
    fold_map = _greedy_assign_folds(groups, class_counts, 6)
    reserve_groups = sorted(g for g in groups if fold_map[g] == 0)
    dev_groups = sorted(g for g in groups if fold_map[g] != 0)
    reserve_screens = sorted(s for s in valid if group_of_screen[s] in set(reserve_groups))
    dev_screens = sorted(s for s in valid if group_of_screen[s] not in set(reserve_groups))
    # Check class coverage reserve and dev.
    reserve_classes = sorted(set(labels[s] for s in reserve_screens))
    dev_classes = sorted(set(labels[s] for s in dev_screens))
    if len(reserve_classes) != K or len(dev_classes) != K:
        raise RuntimeError(f"Enrico reserve/dev class coverage incomplete: {len(reserve_classes)}/{len(dev_classes)}/{K}")
    meta = {
        "schema_version": "paper_a_a2s5_enrico_manifest_private_v1",
        "excluded_issue_source": ENRICO_EXCLUSION,
        "flagged_screenshot_wireframe_screens": len(flagged),
        "corrupt_or_missing_images": invalid,
        "valid_after_exclusion": len(valid),
        "empty_metadata_app_id_after_exclusion": int(empty_meta),
        "classes": classes,
        "screens": [{"screen_id": s, "topic": labels[s], "group": group_of_screen[s], "role": "development"}
                    for s in dev_screens],
        "reserve": {"groups": reserve_groups, "screen_ids": reserve_screens,
                    "class_counts": {k: int(sum(1 for s in reserve_screens if labels[s] == k)) for k in classes}},
        "dev_group_count": len(dev_groups),
        "dev_screens": dev_screens,
    }
    mp = prep_dir / "enrico_dev_manifest_private_v1.json"
    c.write_json(mp, meta)
    return {
        "dataset": "Enrico", "source": "Official Enrico GitHub repo license MIT + official screenshots/wireframes/metadata zips (Aalto)",
        "license_note": "Enrico repository LICENSE MIT; dataset files from official Aalto Enrico resources.",
        "annotation_issue_audit": {
            "issues_csv_rows": len(issues),
            "by_source_severity": {f"{k[0]}:{k[1]}": int(v) for k, v in Counter((r["source"], r["severity"]) for r in issues).items()},
            "exclusion_rule": ENRICO_EXCLUSION,
            "excluded_screens": len(flagged),
            "excluded_high_severity": int(sum(1 for r in issues if r["source"] in ("screenshot", "wireframe") and r["severity"] == "high")),
        },
        "image_validation": {
            "valid_images_after_exclusion": len(valid),
            "invalid_or_corrupt_after_exclusion": invalid,
            "all_screens_with_images": len(labels) - len(invalid),
            "screenshot_wireframe_dims": {str(k): int(v) for k, v in dims.items()},
        },
        "duplicates_near_duplicates": {
            "exact_screenshot_duplicate_groups": int(sum(1 for v in sha_ss.values() if len(v) > 1)),
            "exact_wireframe_duplicate_groups": len(exact_wf_pairs),
            "exact_wireframe_duplicate_pairs": exact_wf_pairs,
            "screenshot_dhash_hamming_le_2_pairs": len(near_pairs),
            "screenshot_dhash_hamming_le_2_pair_details": [list(x) for x in near_pairs],
            "grouping_rule": "Connected components of metadata app_id (or unique screen group if app_id missing) plus exact wireframe duplicates and screenshot dHash hamming distance <=2; app/visual leakage groups kept intact across splits.",
            "merged_app_groups_before_visual_union": len(appmap),
            "final_groups": len(groups),
            "group_size_counts": {str(k): int(v) for k, v in Counter(len(v) for v in comp.values()).items()},
        },
        "splits": {
            "reserve_fraction_of_groups": float(len(reserve_groups) / len(groups)),
            "reserve_groups": len(reserve_groups), "reserve_screens": len(reserve_screens),
            "reserve_classes_covered": len(reserve_classes),
            "development_groups": len(dev_groups), "development_screens": len(dev_screens),
            "development_classes_covered": len(dev_classes),
            "pilot_reserve_status": "PaperA_real_data_pilot.zip absent in searched authorized locations; new deterministic app/visual-disjoint reserve constructed without outcome access; pilot exposure uncertainty documented and confirmation claims avoided.",
        },
        "class_counts_after_exclusion_all_valid": {k: int(sum(1 for s in valid if labels[s] == k)) for k in classes},
        "class_counts_development": {k: int(sum(1 for s in dev_screens if labels[s] == k)) for k in classes},
        "class_counts_reserve": {k: int(sum(1 for s in reserve_screens if labels[s] == k)) for k in classes},
        "private_manifest_hash": c.sha_file(mp), "private_manifest_bytes": mp.stat().st_size,
        "features_pending": "Frozen torchvision ResNet-18 ImageNet1K_V1 512-d pooled features for screenshot and wireframe extracted separately for development screens only.",
    }


def main() -> None:
    stage = c.stage(); prep = stage / "prepared"; prep.mkdir(parents=True, exist_ok=True)
    # Verify full transfer manifest and repo revisions.
    transfer = 0; source_files = {}
    for fn, expected in EXPECTED_DOWNLOADS.items():
        p = stage / "downloads" / fn
        if not p.is_file():
            raise FileNotFoundError(p)
        got_sha = c.sha_file(p); got_size = p.stat().st_size
        if got_sha != expected["sha256"] or got_size != expected["size"]:
            raise RuntimeError(f"Source file verification failed for {fn}: {got_size}/{got_sha}")
        transfer += got_size
        source_files[fn] = {"bytes": got_size, "sha256": got_sha, "url": expected["url"]}
    import subprocess
    repo_heads = {}
    for name, expected in EXPECTED_REPOS.items():
        rp = stage / "refs" / name
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rp, text=True).strip()
        if head != expected:
            raise RuntimeError(f"Repo revision mismatch {name}: {head}")
        repo_heads[name] = head
    refs_bytes = sum(p.stat().st_size for p in (stage / "refs").rglob("*") if p.is_file())
    mosi = qualify_mosi(stage, prep)
    har = qualify_har(stage, prep)
    enrico = qualify_enrico(stage, prep)
    receipt = {
        "schema_version": "paper_a_a2s5_task1_data_audit_receipt_v1",
        "status": "A2S5_TASK1_DATA_AUDIT_COMPLETED_PENDING_ENRICO_FEATURES",
        "date": "2026-12-22", "starting_head": c.EXPECTED_HEAD,
        "transfer": {"verified_download_bytes": int(transfer), "repo_checkout_disk_bytes_conservative": int(refs_bytes),
                     "total_conservative_transfer_bytes": int(transfer + refs_bytes),
                     "cap_bytes": c.RESOURCE_CAPS["transfer_bytes"]},
        "source_files": source_files, "repo_commits": repo_heads,
        "no_legal_agreement_accepted": True, "no_package_installs": True,
        "mosi": mosi, "har": har, "enrico": enrico,
        "pilot_zip_available": False,
        "private_preparation_namespace": "external paper_a-a2s5/prepared only; never committed",
        "stop_boundary_after_campaign": "STOP after A2-S5; no A2-S6 or sealed-test scoring.",
    }
    out = c.PUBLIC_RECEIPT_DIR / "A2S5_TASK1_DATA_AUDIT_RECEIPT.json"
    c.write_json(out, receipt)
    import json
    print(json.dumps({"status": receipt["status"], "receipt_sha256": c.sha_file(out),
                      "mosi_dev": mosi["development_rows"], "har_train": har["official_splits"]["train_windows"],
                      "enrico_dev_screens": enrico["splits"]["development_screens"],
                      "enrico_reserve_screens": enrico["splits"]["reserve_screens"],
                      "transfer_bytes": receipt["transfer"]["total_conservative_transfer_bytes"]}, indent=2))


if __name__ == "__main__":
    main()
