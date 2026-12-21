#!/usr/bin/env python3
"""CMJ-0C3-H-E independent CPU replay (no production modules imported).

Independently verifies provenance/hashes, action semantics and historical parity from raw frozen
embeddings/checkpoints, endpoint identities, label isolation/freeze order, oracle optimization,
cross-fitted selection, metrics, bootstrap, gates and resource accounting. Writes its receipt even
on failure (preserves failed receipts).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

MODALITIES = ["EEG", "EOG", "EMG", "ECG"]
CONDITIONS = ["EEG_dropout", "EOG_dropout", "EMG_dropout", "ECG_dropout",
              "EEG_noise", "EOG_noise", "EMG_noise", "ECG_noise"]
STREAMS = ["clean"] + CONDITIONS
CONDITION_TARGET = {"clean": None, "EEG_dropout": "EEG", "EOG_dropout": "EOG", "EMG_dropout": "EMG", "ECG_dropout": "ECG",
                    "EEG_noise": "EEG", "EOG_noise": "EOG", "EMG_noise": "EMG", "ECG_noise": "ECG"}
SEEDS = [2027, 2028, 2029]
ALPHA_INTERIOR = [0.25, 0.5, 0.75]
PRIMARY_ACTIONS = ["source_only"]
for _m in MODALITIES:
    PRIMARY_ACTIONS += [f"mask__{_m}", f"full_replace__{_m}", f"partial__{_m}__a025", f"partial__{_m}__a050", f"partial__{_m}__a075"]
MEAN_ACTIONS = [f"mean_impute__{m}" for m in MODALITIES]
ALL_ACTIONS = PRIMARY_ACTIONS + MEAN_ACTIONS
ACTION_INDEX = {a: i for i, a in enumerate(ALL_ACTIONS)}
INTERIOR_ACTIONS = [a for a in PRIMARY_ACTIONS if a.startswith("partial__")]
BOOT_SEED = 2030
BOOT_REP = 10000
N = 18242
NPART = 20
ACTION_TOL = 1e-5
HIST_PARITY_ATOL = 1e-5
HIST_PARITY_RTOL = 1e-6
HIST_PARITY_MAX_ABS = 3e-5
HIST_PARITY_PERCENTILES = [50.0, 90.0, 95.0, 99.0, 99.9]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_receipt(receipt, paths):
    for p in paths:
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        Path(p).write_text(json.dumps(receipt, indent=2) + "\n")


def softmax_np(x):
    x = np.asarray(x, dtype=np.float64)
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=-1, keepdims=True)


def ce_nats(logits, y):
    lg = np.asarray(logits, dtype=np.float64)
    m = lg.max(axis=-1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(lg - m).sum(axis=-1))
    return lse - lg[np.arange(len(y)), y]


def f1_bin(tp, fp, fn):
    den = 2 * tp + fp + fn
    return float(2 * tp / den) if den > 0 else 0.0


def participant_primary(y, pred):
    y = np.asarray(y, dtype=np.int64).reshape(-1); pred = np.asarray(pred, dtype=np.int64).reshape(-1)
    present = sorted(int(c) for c in np.unique(y))
    counts = np.bincount(y * 5 + pred, minlength=25).reshape(5, 5)
    per = []
    for c in range(5):
        tp = int(counts[c, c]); fp = int(counts[:, c].sum()) - tp; fn = int(counts[c, :].sum()) - tp
        per.append(f1_bin(tp, fp, fn))
    return float(np.mean([per[c] for c in present])) if present else 0.0


def boot_ci(vals, counts):
    vals = np.asarray(vals, dtype=np.float64)
    boot = (counts @ vals) / vals.shape[0]
    lo, hi = np.quantile(boot, [0.025, 0.975], method="linear")
    return {"point_estimate": float(vals.mean()), "ci_95": [float(lo), float(hi)]}


def close(a, b, tol=1e-6):
    return abs(float(a) - float(b)) <= tol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--action-freeze-receipt", required=True)
    ap.add_argument("--public-results", required=True)
    ap.add_argument("--cmj0c2-private-root", required=True)
    ap.add_argument("--cmj0c3h-private-root", required=True)
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--out-receipt", required=True)
    ap.add_argument("--private-log-dir", default=None)
    args = ap.parse_args()
    cpu_start = time.process_time(); wall_start = time.perf_counter()
    checks = []

    def check(cid, desc, ok, detail=None):
        checks.append({"id": cid, "description": desc, "passed": bool(ok), "detail": detail})

    start_ok = True
    try:
        proto_path = Path(args.protocol); proto = json.loads(proto_path.read_text())
        freeze_path = Path(args.action_freeze_receipt); freeze = json.loads(freeze_path.read_text())
        pub_path = Path(args.public_results); public = json.loads(pub_path.read_text())
        cmj_root = Path(args.cmj0c2_private_root).resolve()
        out_root = Path(args.cmj0c3h_private_root).resolve()
        eval_dir = cmj_root / "evaluation"; feats_dir = cmj_root / "features"; models_dir = cmj_root / "models"
        repo_root = Path(__file__).resolve().parent.parents[2]
        pub_cmj = repo_root / "acmmm" / "paper_b" / "cmj0c2"
        check("R01", "amended/re-frozen protocol V2.1 schema/status and code hashes match",
              proto.get("schema") == "cmj0c3h-protocol-frozen-v2-1" and proto.get("status") == "FROZEN_BEFORE_ACTION_LOGIT_SCORING"
              and all((repo_root / rel).is_file() and sha256_file(repo_root / rel) == h for rel, h in proto.get("code_hashes", {}).items())
              and proto.get("parity_amendment", {}).get("allclose_atol") == HIST_PARITY_ATOL
              and proto.get("parity_amendment", {}).get("allclose_rtol") == HIST_PARITY_RTOL
              and proto.get("parity_amendment", {}).get("global_max_abs_limit") == HIST_PARITY_MAX_ABS
              and proto["resources"]["caps"].get("private_storage_bytes") == 1000000000
              and proto.get("action_logits_frozen_under_protocol_sha256")
              == sha256_file(repo_root / proto.get("supersedes_protocol_file", "acmmm/paper_b/cmj0c3h/CMJ_0C3H_PROTOCOL_FROZEN_V2.json")),
              {"code_files": len(proto.get("code_hashes", {}))})
        check("R02", "action freeze receipt status/protocol-v2 binding/receipt hash/label-isolation flags valid",
              freeze.get("status") == "ACTION_LOGITS_FROZEN_BEFORE_LABELS"
              and freeze.get("protocol_sha256") == proto.get("action_logits_frozen_under_protocol_sha256")
              and sha256_file(freeze_path) == proto.get("action_logits_freeze_receipt_sha256")
              and freeze.get("labels_loaded_during_action_scoring") is False
              and freeze.get("validation_labels_file_opened") is False
              and freeze.get("dev_test_or_sealed_accessed") is False,
              {"status": freeze.get("status"), "freeze_protocol_sha256": freeze.get("protocol_sha256"),
               "freeze_receipt_sha256": sha256_file(freeze_path)})
        action_path = out_root / freeze["action_logits_file"]
        check("R03", "frozen action logits file exists/hash/shape/action order match receipt and protocol",
              action_path.is_file() and action_path.stat().st_size == int(freeze["action_logits_bytes"])
              and sha256_file(action_path) == freeze["action_logits_sha256"]
              and list(freeze["action_names"]) == ALL_ACTIONS
              and tuple(freeze["action_logits_shape"]) == (25, 9, 3, N, 5)
              and proto["action_space"]["primary_unique_actions"] == PRIMARY_ACTIONS,
              {"sha256": freeze.get("action_logits_sha256")})
        check("R04", "public results linked to protocol/action freeze and status/aggregate contract present",
              public.get("schema") == "cmj0c3h-validation-results-public-v1"
              and public.get("protocol_sha256") == sha256_file(proto_path)
              and public.get("action_logits_freeze_receipt_sha256") == sha256_file(freeze_path)
              and public.get("action_logits_sha256") == freeze["action_logits_sha256"]
              and public.get("labels_loaded_only_in_separate_analyzer_after_freeze") is True
              and all(k in public.get("scientific_gates", {}) for k in ["H1", "H2", "H3", "H4"]),
              {"status": public.get("status")})
        # Historical public hashes.
        bad_hist = {}
        for rel, exp in proto.get("historical_artifact_hashes", {}).items():
            p = repo_root / rel
            if not p.is_file() or sha256_file(p) != exp:
                bad_hist[rel] = True
        check("R05", "historical artifact hashes verified unchanged", not bad_hist, bad_hist)
        # Private provenance/historical hashes.
        mf = json.loads((pub_cmj / "CMJ_0C2_MODEL_FREEZE_RECEIPT.json").read_text())
        sf = json.loads((pub_cmj / "CMJ_0C2_SCORE_FREEZE_RECEIPT.json").read_text())
        rm = json.loads((pub_cmj / "CMJ_0C2_ROLE_MANIFEST.json").read_text())
        ck_bad = [s for s, h in proto["checkpoint_hashes"].items()
                  if not (Path(args.checkpoint_dir).resolve() / f"source_seed{s}.pt").is_file()
                  or sha256_file(Path(args.checkpoint_dir).resolve() / f"source_seed{s}.pt") != h]
        model_bad = [n for n, rec in mf["fitted_models_and_calibration_hashes"].items()
                     if not (models_dir / n).is_file() or sha256_file(models_dir / n) != rec["sha256"]]
        feat_bad = [rel for rel, rec in mf["private_feature_hashes"].items()
                    if not (cmj_root / rel).is_file() or sha256_file(cmj_root / rel) != rec["sha256"]]
        score_bad = [n for n, rec in sf["outputs"].items()
                     if not (eval_dir / n).is_file() or sha256_file(eval_dir / n) != rec["sha256"]]
        check("R06", "private checkpoints/models/features/score outputs present and hash-verified",
              not ck_bad and not model_bad and not feat_bad and not score_bad,
              {"checkpoints_bad": ck_bad, "models_bad": model_bad, "features_bad": feat_bad, "scores_bad": score_bad})
        score_meta = json.loads((eval_dir / "validation_score_metadata_v1.json").read_text())
        ext_meta = json.loads((feats_dir / "extraction_metadata_v1.json").read_text())
        val_ids = sorted(rm["validation"])
        check("R07", "metadata statuses/order/shapes/label isolation flags and validation offsets valid",
              score_meta.get("status") == "SCORES_FROZEN_BEFORE_LABELS"
              and score_meta.get("labels_loaded_during_scoring") is False
              and score_meta.get("validation_labels_file_opened") is False
              and ext_meta.get("labels_loaded_during_extraction") is False
              and ext_meta.get("validation_subject_ids") == val_ids and score_meta.get("validation_subject_ids") == val_ids
              and np.asarray(score_meta["validation_offsets"], dtype=np.int64)[-1] == N
              and list(score_meta["streams"]) == STREAMS and list(score_meta["seeds"]) == SEEDS,
              {"validation_participants": len(val_ids)})
        # Read validation labels only after freeze verification.
        y_parts = []
        offsets = np.asarray(score_meta["validation_offsets"], dtype=np.int64)
        for i, sid in enumerate(val_ids):
            p = Path(args.cache_root) / "validation" / "labels" / f"{sid}.npy"
            lab = np.load(p, allow_pickle=False).astype(np.int64)
            if len(lab) != int(offsets[i + 1] - offsets[i]):
                raise RuntimeError("label length mismatch")
            y_parts.append(lab)
        y_all = np.concatenate(y_parts)
        check("R08", "validation labels read only in separate replay after freeze checks; validation files only, no dev_test/sealed access",
              len(y_parts) == 20 and len(y_all) == N and "read_labels" not in (repo_root / "acmmm/paper_b/cmj0c3h/compute_action_logits.py").read_text(),
              {"labels_loaded_after_freeze": True, "validation_labels_count": len(y_parts)})

        # Independent action-logit recomputation from raw frozen artifacts (no production imports).
        torch.set_num_threads(1)
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass
        ridge_npz = dict(np.load(models_dir / "ridge_predictors.npz", allow_pickle=False))
        mean_npz = dict(np.load(models_dir / "source_means.npz", allow_pickle=False))
        act = np.load(action_path, mmap_mode="r")
        max_action_diff = 0.0; action_argmax_mismatch = 0
        endpoint_max = 0.0; endpoint_mismatch = 0
        batch_size = 4096
        with torch.no_grad():
            for sdi, seed in enumerate(SEEDS):
                st = torch.load(Path(args.checkpoint_dir).resolve() / f"source_seed{seed}.pt", map_location="cpu", weights_only=False)["state_dict"]
                gate_layers = []
                for mi in range(4):
                    w0 = st[f"fusion.gates.{mi}.net.0.weight"].float(); b0 = st[f"fusion.gates.{mi}.net.0.bias"].float()
                    w2 = st[f"fusion.gates.{mi}.net.2.weight"].float()
                    gate_layers.append((w0, b0, w2))
                cw = st["classifier.weight"].float(); cb = st["classifier.bias"].float()

                def gate_scores(obs):
                    cols = []
                    for mi, (w0, b0, w2) in enumerate(gate_layers):
                        h = torch.tanh(obs[:, mi, :] @ w0.T + b0)
                        cols.append((h @ w2.T)[:, 0])
                    return torch.stack(cols, dim=1)

                def full_logits(obs, gs):
                    w = torch.softmax(gs, dim=1)
                    fused = sum(w[:, i:i + 1] * obs[:, i, :] for i in range(4))
                    return fused @ cw.T + cb

                def masked_logits(obs, gs, mi):
                    keep = [i for i in range(4) if i != mi]
                    w = torch.softmax(gs[:, keep], dim=1)
                    fused = sum(w[:, k:k + 1] * obs[:, keep[k], :] for k in range(3))
                    return fused @ cw.T + cb

                p = {}
                for mi, mod in enumerate(MODALITIES):
                    key = f"s{seed}_{mod}"
                    p[mod] = {
                        "xmean": torch.from_numpy(np.asarray(ridge_npz[f"{key}_xmean"], dtype=np.float32)),
                        "xstd": torch.from_numpy(np.asarray(ridge_npz[f"{key}_xstd"], dtype=np.float32)),
                        "ymean": torch.from_numpy(np.asarray(ridge_npz[f"{key}_ymean"], dtype=np.float32)),
                        "ystd": torch.from_numpy(np.asarray(ridge_npz[f"{key}_ystd"], dtype=np.float32)),
                        "W": torch.from_numpy(np.asarray(ridge_npz[f"{key}_W"], dtype=np.float32)),
                        "b": torch.from_numpy(np.asarray(ridge_npz[f"{key}_b"], dtype=np.float32)),
                        "mu": torch.from_numpy(np.asarray(mean_npz[key], dtype=np.float32)),
                    }
                emb = np.load(feats_dir / f"validation_embeddings_s{seed}.npz", allow_pickle=False)
                clean_np = emb["clean"]; corr_np = emb["corrupted_target"]
                probe_idx = sorted(set([0, 1, 2, 3] + [int(o) for o in offsets[:-1]]))
                for sti, stream in enumerate(STREAMS):
                    if stream == "clean":
                        obs_np = clean_np
                    else:
                        ci = CONDITIONS.index(stream); mi_true = MODALITIES.index(CONDITION_TARGET[stream])
                        obs_np = clean_np.copy(); obs_np[:, mi_true, :] = corr_np[ci]
                    probe_obs_np = obs_np[probe_idx]
                    for a in range(0, N, batch_size):
                        b = min(N, a + batch_size)
                        obs = torch.from_numpy(np.ascontiguousarray(obs_np[a:b], dtype=np.float32))
                        gs = gate_scores(obs)
                        out = {}
                        out["source_only"] = full_logits(obs, gs).numpy()
                        for mi, mod in enumerate(MODALITIES):
                            out[f"mask__{mod}"] = masked_logits(obs, gs, mi).numpy()
                            other = [j for j in range(4) if j != mi]
                            ctx = obs[:, other, :].reshape(obs.shape[0], 384)
                            xs = (ctx - p[mod]["xmean"][None, :]) / (p[mod]["xstd"][None, :] + 1e-8)
                            pred = (xs @ p[mod]["W"] + p[mod]["b"]) * p[mod]["ystd"][None, :] + p[mod]["ymean"][None, :]
                            gm = gate_layers[mi]
                            for alpha in ALPHA_INTERIOR:
                                z = (1.0 - alpha) * obs[:, mi, :] + alpha * pred
                                gs2 = gs.clone(); gs2[:, mi] = (torch.tanh(z @ gm[0].T + gm[1]) @ gm[2].T)[:, 0]
                                o2 = obs.clone(); o2[:, mi, :] = z
                                out[f"partial__{mod}__a{int(round(alpha * 100)):03d}"] = full_logits(o2, gs2).numpy()
                            gs2 = gs.clone(); gs2[:, mi] = (torch.tanh(pred @ gm[0].T + gm[1]) @ gm[2].T)[:, 0]
                            o2 = obs.clone(); o2[:, mi, :] = pred
                            out[f"full_replace__{mod}"] = full_logits(o2, gs2).numpy()
                            zmean = p[mod]["mu"][None, :].expand(obs.shape[0], 128)
                            gs2 = gs.clone(); gs2[:, mi] = (torch.tanh(zmean @ gm[0].T + gm[1]) @ gm[2].T)[:, 0]
                            o2 = obs.clone(); o2[:, mi, :] = zmean
                            out[f"mean_impute__{mod}"] = full_logits(o2, gs2).numpy()
                        for aname, arr in out.items():
                            ref = np.asarray(act[ACTION_INDEX[aname], sti, sdi, a:b, :], dtype=np.float32)
                            if arr.shape != ref.shape:
                                raise RuntimeError("shape mismatch recompute")
                            md = float(np.max(np.abs(arr.astype(np.float64) - ref.astype(np.float64))))
                            mm = int(np.sum(np.argmax(arr, axis=-1) != np.argmax(ref, axis=-1)))
                            max_action_diff = max(max_action_diff, md); action_argmax_mismatch += mm
                    # Endpoint identity check on deterministic probe indices of the current stream's observed latent.
                    pobs = torch.from_numpy(np.ascontiguousarray(probe_obs_np, dtype=np.float32))
                    pgs = gate_scores(pobs)
                    for mi, mod in enumerate(MODALITIES):
                        other = [j for j in range(4) if j != mi]
                        ctx = pobs[:, other, :].reshape(pobs.shape[0], 384)
                        xs = (ctx - p[mod]["xmean"][None, :]) / (p[mod]["xstd"][None, :] + 1e-8)
                        pred = (xs @ p[mod]["W"] + p[mod]["b"]) * p[mod]["ystd"][None, :] + p[mod]["ymean"][None, :]
                        gm = gate_layers[mi]
                        for alpha, rname in ((0.0, "source_only"), (1.0, f"full_replace__{mod}")):
                            z = (1.0 - alpha) * pobs[:, mi, :] + alpha * pred
                            gs2 = pgs.clone(); gs2[:, mi] = (torch.tanh(z @ gm[0].T + gm[1]) @ gm[2].T)[:, 0]
                            o2 = pobs.clone(); o2[:, mi, :] = z
                            arr = full_logits(o2, gs2).numpy()
                            # Compare to frozen action logits on probe indices.
                            ref = np.asarray(act[ACTION_INDEX[rname], sti, sdi, probe_idx, :], dtype=np.float32)
                            endpoint_max = max(endpoint_max, float(np.max(np.abs(arr.astype(np.float64) - ref.astype(np.float64)))))
                            endpoint_mismatch += int(np.sum(np.argmax(arr, axis=-1) != np.argmax(ref, axis=-1)))
        check("R09", "independent action-semantics recomputation matches frozen action logits (all 25 actions, 9 streams, 3 seeds) within tolerance with exact argmax",
              max_action_diff <= ACTION_TOL and action_argmax_mismatch == 0,
              {"max_abs": max_action_diff, "argmax_mismatch": action_argmax_mismatch, "tolerance": ACTION_TOL})
        check("R10", "interpolation endpoint identities alpha=0 Source-Only and alpha=1 full replacement verified",
              endpoint_max <= ACTION_TOL and endpoint_mismatch == 0,
              {"max_abs": endpoint_max, "argmax_mismatch": endpoint_mismatch})

        # Independent historical parity checks using frozen/recomputed action logits and saved arms/ratios.
        arms = list(score_meta["arms"]); arm_idx = {a: i for i, a in enumerate(arms)}
        policies = list(score_meta["detector_policies"])
        saved = np.load(eval_dir / "validation_arm_logits_v1.npz", allow_pickle=False)["logits"]
        ratios = np.load(eval_dir / "validation_detection_ratios_v1.npz", allow_pickle=False)["ratios"]
        hist_groups = {}

        def add_hist(name, a, b):
            a = np.asarray(a); b = np.asarray(b)
            if a.shape != b.shape:
                raise RuntimeError(f"historical parity shape mismatch {name}: {a.shape} vs {b.shape}")
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                raise RuntimeError(f"non-finite historical logits {name}")
            af = a.astype(np.float64); bf = b.astype(np.float64)
            diff = np.abs(af - bf)
            tol = HIST_PARITY_ATOL + HIST_PARITY_RTOL * np.abs(bf)
            allclose_ok = bool(np.allclose(a, b, atol=HIST_PARITY_ATOL, rtol=HIST_PARITY_RTOL, equal_nan=False))
            d = float(diff.max()) if diff.size else 0.0
            m = int(np.sum(np.argmax(a, axis=-1) != np.argmax(b, axis=-1)))
            g = hist_groups.setdefault(name, {
                "checks": 0, "n_elements": 0, "all_finite": True, "shapes_identical": True,
                "allclose_all": True, "max_abs": 0.0, "max_rel": 0.0,
                "max_normalized_error": 0.0, "normalized_tolerance_violation_count": 0,
                "abs_tolerance_exceed_count": 0, "argmax_mismatch": 0, "shapes": [], "_diffs": [],
            })
            g["checks"] += 1; g["n_elements"] += int(a.size)
            g["allclose_all"] = bool(g["allclose_all"] and allclose_ok)
            g["max_abs"] = max(g["max_abs"], d)
            g["max_rel"] = max(g["max_rel"], float(np.max(diff / np.maximum(np.abs(bf), 1e-12))) if diff.size else 0.0)
            g["max_normalized_error"] = max(g["max_normalized_error"], float(np.max(diff / tol)) if diff.size else 0.0)
            g["normalized_tolerance_violation_count"] += int(np.sum(diff > tol))
            g["abs_tolerance_exceed_count"] += int(np.sum(diff > HIST_PARITY_ATOL))
            g["argmax_mismatch"] += m
            shape = list(a.shape)
            if shape not in g["shapes"]:
                g["shapes"].append(shape)
            g["_diffs"].append(diff.ravel().astype(np.float32))

        for sti in range(9):
            for sdi in range(3):
                add_hist("source_only", act[0, sti, sdi], saved[arm_idx["source_only"], sti, sdi])
        for ci, cond in enumerate(CONDITIONS):
            sti = 1 + ci; target = CONDITION_TARGET[cond]
            for sdi in range(3):
                for arm_name, fam in [("masked_fusion_oracle", "mask"), ("mean_imputation_oracle", "mean_impute"), ("predicted_latent_ridge_oracle", "full_replace")]:
                    an = "source_only" if False else (f"{fam}__{target}" if fam != "mean_impute" else f"mean_impute__{target}")
                    add_hist(arm_name, act[ACTION_INDEX[an], sti, sdi], saved[arm_idx[arm_name], sti, sdi])
                add_hist("clean_latent_replacement_oracle", act[0, 0, sdi], saved[arm_idx["clean_latent_replacement_oracle"], sti, sdi])
        for pi, policy in enumerate(policies):
            for base, fam in [("masked_fusion", "mask"), ("mean_imputation", "mean_impute"), ("predicted_latent_ridge", "full_replace")]:
                arm_name = f"{base}_{policy}_guided"
                if arm_name not in arm_idx:
                    continue
                for sti in range(9):
                    for sdi in range(3):
                        rat = ratios[pi, sdi, sti]; maxr = rat.max(axis=1); pm = rat.argmax(axis=1); trig = maxr > 1.0
                        sel = np.asarray(act[0, sti, sdi]).copy()
                        for mi, mod in enumerate(MODALITIES):
                            msk = trig & (pm == mi)
                            if np.any(msk):
                                an = f"{fam}__{mod}" if fam != "mean_impute" else f"mean_impute__{mod}"
                                sel[msk] = np.asarray(act[ACTION_INDEX[an], sti, sdi])[msk]
                        add_hist(arm_name, sel, saved[arm_idx[arm_name], sti, sdi])
        for k, v in list(hist_groups.items()):
            arrs = v.pop("_diffs")
            diffs = np.concatenate(arrs) if arrs else np.array([], dtype=np.float32)
            v["mean_abs"] = float(diffs.astype(np.float64).mean()) if diffs.size else 0.0
            v["percentiles"] = {f"p{p:g}": float(np.percentile(diffs.astype(np.float64), p)) if diffs.size else 0.0
                                for p in HIST_PARITY_PERCENTILES}
            v["passed"] = bool(v["all_finite"] and v["shapes_identical"] and v["allclose_all"]
                               and v["max_abs"] <= HIST_PARITY_MAX_ABS and v["argmax_mismatch"] == 0
                               and v["normalized_tolerance_violation_count"] == 0 and len(v["shapes"]) == 1)
        bad_hist_groups = {k: v for k, v in hist_groups.items() if not v["passed"]}
        hist_global_max_abs = max(v["max_abs"] for v in hist_groups.values())
        hist_total_argmax = int(sum(v["argmax_mismatch"] for v in hist_groups.values()))
        hist_total_viol = int(sum(v["normalized_tolerance_violation_count"] for v in hist_groups.values()))
        check("R11", "independent historical CMJ-0C2 arm parity verified under amended combined criterion (allclose atol=1e-5 rtol=1e-6, global max_abs<=3e-5, exact argmax, shapes/order/finite, per-group max/mean/percentiles/violations)",
              not bad_hist_groups and hist_global_max_abs <= HIST_PARITY_MAX_ABS and hist_total_argmax == 0
              and hist_total_viol == 0 and all(v["all_logits_finite"] if "all_logits_finite" in v else v["all_finite"] for v in hist_groups.values())
              and all(v["shapes_identical"] and len(v["shapes"]) == 1 for v in hist_groups.values()),
              {"groups": len(hist_groups), "global_max_abs": hist_global_max_abs,
               "total_argmax_mismatch": hist_total_argmax,
               "total_normalized_tolerance_violations": hist_total_viol,
               "group_summary": {k: {"checks": v["checks"], "max_abs": v["max_abs"], "mean_abs": v["mean_abs"],
                                     "percentiles": v["percentiles"], "argmax_mismatch": v["argmax_mismatch"],
                                     "normalized_tolerance_violation_count": v["normalized_tolerance_violation_count"]}
                                 for k, v in hist_groups.items()},
               "bad": bad_hist_groups})

        # Independent metrics/oracles/gates from frozen action logits and labels.
        idx = np.random.Generator(np.random.PCG64(BOOT_SEED)).integers(0, NPART, size=(BOOT_REP, NPART))
        counts = np.zeros((BOOT_REP, NPART), dtype=np.float64)
        np.add.at(counts, (np.repeat(np.arange(BOOT_REP), NPART), idx.reshape(-1)), 1.0)
        pred_act = np.empty((25, 9, 3, N), dtype=np.uint8)
        F = np.zeros((21, 9, 3, NPART), dtype=np.float64)
        CE = np.zeros((21, 9, 3, NPART), dtype=np.float64)
        F_all = np.zeros((25, 9, 3, NPART), dtype=np.float64)
        ce_epoch = np.empty((21, 9, 3, N), dtype=np.float32)
        for ai in range(25):
            for sti in range(9):
                for sdi in range(3):
                    lg = np.asarray(act[ai, sti, sdi], dtype=np.float32)
                    pred = np.argmax(lg, axis=-1).astype(np.uint8)
                    pred_act[ai, sti, sdi] = pred
                    ce_ep = ce_nats(lg, y_all).astype(np.float32)
                    if ai < 21:
                        ce_epoch[ai, sti, sdi] = ce_ep
                    for pi in range(20):
                        a, b = int(offsets[pi]), int(offsets[pi + 1])
                        v = participant_primary(y_parts[pi], pred[a:b])
                        F_all[ai, sti, sdi, pi] = v
                        if ai < 21:
                            F[ai, sti, sdi, pi] = v
                            CE[ai, sti, sdi, pi] = float(ce_ep[a:b].mean())
        # Existing quality-guided ridge F1 independently from saved logits.
        q_arm = "predicted_latent_ridge_quality_guided"
        quality = np.zeros((9, 3, NPART), dtype=np.float64)
        for sti in range(9):
            for sdi in range(3):
                lg = saved[arm_idx[q_arm], sti, sdi]
                pred = np.argmax(lg, axis=-1)
                for pi in range(20):
                    a, b = int(offsets[pi]), int(offsets[pi + 1])
                    quality[sti, sdi, pi] = participant_primary(y_parts[pi], pred[a:b])
        seedavg_all = F_all.mean(axis=2)
        seedavg = F.mean(axis=2)
        quality_seed = quality.mean(axis=1)
        source_seed = seedavg[0]
        # Compare fixed action table points/CIs (all 25 actions x 9 streams).
        fixed_bad = []
        fixed_pub = public["fixed_action_table"]
        for ai, aname in enumerate(ALL_ACTIONS):
            for sti, sname in enumerate(STREAMS):
                row = fixed_pub[aname][sname]["primary_f1"]
                ci = boot_ci(seedavg_all[ai, sti], counts)
                if not close(row["point_estimate"], ci["point_estimate"], 1e-6) or not close(row["ci_95"][0], ci["ci_95"][0], 1e-6) or not close(row["ci_95"][1], ci["ci_95"][1], 1e-6):
                    fixed_bad.append((aname, sname))
        check("R12", "independent fixed-action primary F1 point estimates and bootstrap CIs verified for all 25 actions x 9 streams",
              not fixed_bad, {"mismatches": len(fixed_bad), "example": fixed_bad[:3]})
        # CFFA independent selection.
        cffa_act = np.zeros((9, 3, NPART), dtype=np.int16); cffa_score = np.zeros((9, 3, NPART))
        for sti in range(9):
            for sdi in range(3):
                for p in range(20):
                    msk = np.ones(20, bool); msk[p] = False
                    a = int(np.argmax(F[:, sti, sdi, msk].mean(axis=1)))
                    cffa_act[sti, sdi, p] = a; cffa_score[sti, sdi, p] = F[a, sti, sdi, p]
        cffa_seed = cffa_score.mean(axis=1)
        corrupt = list(range(1, 9))
        agg_h1 = np.mean(np.stack([cffa_seed[sti] - quality_seed[sti] for sti in corrupt], axis=0), axis=0)
        h1_ci = boot_ci(agg_h1, counts)
        h1_pub = public["scientific_gates"]["H1"]["aggregate_equal_weight_eight_corruptions"]
        h1_calc_pass = bool(h1_ci["point_estimate"] >= 0.03 and h1_ci["ci_95"][0] > 0)
        check("R13", "independent CFFA selection/recomputation and H1 aggregate contrast/CI/pass verified",
              close(h1_ci["point_estimate"], h1_pub["point_estimate"], 1e-6) and close(h1_ci["ci_95"][0], h1_pub["ci_95"][0], 1e-6)
              and close(h1_ci["ci_95"][1], h1_pub["ci_95"][1], 1e-6) and h1_calc_pass == public["scientific_gates"]["H1"]["pass"],
              {"independent": h1_ci, "public": h1_pub, "pass": h1_calc_pass})
        # Interior CFFA.
        int_idx = [ACTION_INDEX[a] for a in INTERIOR_ACTIONS]
        int_gain = np.zeros((9, 3, NPART))
        for sti in range(9):
            for sdi in range(3):
                for p in range(20):
                    msk = np.ones(20, bool); msk[p] = False
                    a = int_idx[int(np.argmax(F[int_idx, sti, sdi][:, msk].mean(axis=1)))]
                    target = PRIMARY_ACTIONS[a].split("__")[1]
                    full_a = ACTION_INDEX[f"full_replace__{target}"]
                    int_gain[sti, sdi, p] = F[a, sti, sdi, p] - max(F[0, sti, sdi, p], F[full_a, sti, sdi, p])
        int_seed = int_gain.mean(axis=1)
        agg_h2 = np.mean(np.stack([int_seed[sti] for sti in corrupt], axis=0), axis=0)
        h2_ci = boot_ci(agg_h2, counts)
        h2_pub = public["scientific_gates"]["H2"]["aggregate_equal_weight_eight_corruptions"]
        h2_pass = bool(h2_ci["point_estimate"] >= 0.03 and h2_ci["ci_95"][0] > 0)
        check("R14", "independent cross-fitted interior interpolation endpoint comparison and H2 aggregate/CI/pass verified",
              close(h2_ci["point_estimate"], h2_pub["point_estimate"], 1e-6) and close(h2_ci["ci_95"][0], h2_pub["ci_95"][0], 1e-6)
              and close(h2_ci["ci_95"][1], h2_pub["ci_95"][1], 1e-6) and h2_pass == public["scientific_gates"]["H2"]["pass"],
              {"independent": h2_ci, "public": h2_pub, "pass": h2_pass})
        # Stream-global MacroF1/CE oracles and H3.
        macro_act = np.zeros((9, 3), dtype=np.int16); macro_score = np.zeros((9, 3, NPART))
        ce_act = np.zeros((9, 3), dtype=np.int16); ce_f1 = np.zeros((9, 3, NPART))
        for sti in range(9):
            for sdi in range(3):
                am = int(np.argmax(F[:, sti, sdi, :].mean(axis=1))); macro_act[sti, sdi] = am; macro_score[sti, sdi] = F[am, sti, sdi]
                ac = int(np.argmin(CE[:, sti, sdi, :].mean(axis=1))); ce_act[sti, sdi] = ac; ce_f1[sti, sdi] = F[ac, sti, sdi]
        macro_seed = macro_score.mean(axis=1); ce_seed = ce_f1.mean(axis=1)
        agg_h3 = np.mean(np.stack([macro_seed[sti] - cffa_seed[sti] for sti in corrupt], axis=0), axis=0)
        h3_ci = boot_ci(agg_h3, counts)
        h3_pub = public["scientific_gates"]["H3"]["aggregate_equal_weight_eight_corruptions"]
        h3_pass = bool(h3_ci["point_estimate"] >= 0.03 and h3_ci["ci_95"][0] > 0)
        # Selection-recomputed bootstrap independent check for MacroF1 oracle gain vs CFFA.
        macro_recomp_gain = np.zeros((BOOT_REP, 9))
        ce_recomp_gain = np.zeros((BOOT_REP, 9))
        for sti in range(9):
            Fs = F[:, sti, :, :]; CEs = CE[:, sti, :, :]
            MF = (counts @ Fs.reshape(63, 20).T / 20.0).reshape(BOOT_REP, 21, 3)
            MC = (counts @ CEs.reshape(63, 20).T / 20.0).reshape(BOOT_REP, 21, 3)
            am_b = np.argmax(MF, axis=1); mac_sc = np.max(MF, axis=1)
            ac_b = np.argmin(MC, axis=1); ce_sc = np.take_along_axis(MF, ac_b[:, None, :], axis=1)[:, 0, :]
            cb = counts @ cffa_score[sti].T / 20.0
            macro_recomp_gain[:, sti] = (mac_sc - cb).mean(axis=1)
            ce_recomp_gain[:, sti] = (ce_sc - cb).mean(axis=1)
        sel_recomp_agg = macro_recomp_gain[:, corrupt].mean(axis=1)
        sel_lo, sel_hi = np.quantile(sel_recomp_agg, [0.025, 0.975], method="linear")
        pub_sel = public["stream_global_oracles_diagnostic_only"]["same_cohort_bootstrap_distinction"]["macro_f1_oracle"]["aggregate_corruptions_selection_recomputed_gain_vs_cffa"]
        check("R15", "independent stream-global label oracle selection and H3 diagnostic aggregate/CI/pass verified",
              all(int(macro_act[sti, sdi]) == PRIMARY_ACTIONS.index(public["stream_global_oracles_diagnostic_only"]["macro_f1_oracle_selected_actions_by_stream_seed"][STREAMS[sti]][sdi]) for sti in range(9) for sdi in range(3))
              and close(h3_ci["point_estimate"], h3_pub["point_estimate"], 1e-6) and close(h3_ci["ci_95"][0], h3_pub["ci_95"][0], 1e-6)
              and h3_pass == public["scientific_gates"]["H3"]["pass"],
              {"independent": h3_ci, "public": h3_pub, "pass": h3_pass})
        fixed_pub_gain = public["stream_global_oracles_diagnostic_only"]["same_cohort_bootstrap_distinction"]["macro_f1_oracle"]["aggregate_corruptions_fixed_selected_action_gain_vs_cffa"]
        check("R16", "fixed-selected-action vs selection-recomputed bootstrap distinction independently verified for MacroF1 stream oracle gain vs CFFA",
              close(float(sel_recomp_agg.mean()), pub_sel["bootstrap_mean"], 1e-5)
              and close(float(sel_lo), pub_sel["ci_95"][0], 1e-5) and close(float(sel_hi), pub_sel["ci_95"][1], 1e-5)
              and close(float(fixed_pub_gain["point_estimate"]), h3_ci["point_estimate"], 1e-6)
              and pub_sel.get("selection_recomputed") is True
              and "fixed_selected_action" in public["stream_global_oracles_diagnostic_only"]["same_cohort_bootstrap_distinction"]["definitions"],
              {"independent_selection_recomputed": {"bootstrap_mean": float(sel_recomp_agg.mean()), "ci_95": [float(sel_lo), float(sel_hi)]},
               "public_selection_recomputed": pub_sel, "fixed_selected_action_point": h3_ci["point_estimate"]})
        # Pointwise CE oracle independent recomputation.
        pw_primary = np.zeros((9, 3, NPART))
        for sti in range(9):
            for sdi in range(3):
                ce_mat = np.asarray(ce_epoch[:, sti, sdi, :], dtype=np.float64)
                a_sel = np.argmin(ce_mat, axis=0)
                pred_sel = np.empty(N, dtype=np.uint8)
                idx_e = np.arange(N)
                for a in range(21):
                    msk = a_sel == a
                    if np.any(msk):
                        pred_sel[msk] = pred_act[a, sti, sdi, msk]
                for pi in range(20):
                    a, b = int(offsets[pi]), int(offsets[pi + 1])
                    pw_primary[sti, sdi, pi] = participant_primary(y_parts[pi], pred_sel[a:b])
        pw_seed = pw_primary.mean(axis=1)
        pw_vs_q = np.mean(np.stack([pw_seed[sti] - quality_seed[sti] for sti in corrupt], axis=0), axis=0)
        pw_ci = boot_ci(pw_vs_q, counts)
        pw_qual = bool(pw_ci["point_estimate"] >= 0.03 and pw_ci["ci_95"][0] > 0)
        pw_pub = public["scientific_gates"]["pointwise_ce_oracle_qualifies_diagnostic"]
        check("R17", "pointwise CE oracle optimization/loss/recomputation verified (diagnostic only)",
              close(pw_ci["point_estimate"], public["pointwise_ce_oracle_diagnostic_only"]["gain_vs_quality_guided_ridge"]["aggregate_equal_weight_eight_corruptions"]["point_estimate"], 1e-6)
              and pw_qual == bool(pw_pub) == bool(public["pointwise_ce_oracle_diagnostic_only"]["pointwise_qualifies"]),
              {"independent_gain": pw_ci, "qualifies": pw_qual})
        # H4 clean preservation independent.
        q_clean = quality[:, :, 0].mean(axis=1) if False else quality_seed[0]
        cffa_clean = cffa_seed[0]
        deficit_q_vals = source_seed[0] - q_clean
        deficit_cffa_vals = source_seed[0] - cffa_clean
        dq = boot_ci(deficit_q_vals, counts); dc = boot_ci(deficit_cffa_vals, counts)
        h4_vals = public["scientific_gates"]["H4"]
        h4_pass = bool(dq["point_estimate"] <= 0.01 and dc["point_estimate"] <= 0.01)
        check("R18", "H4 clean preservation deficits/CIs/pass independently verified",
              close(dq["point_estimate"], h4_vals["clean_deficit_quality_guided_ridge"]["point_estimate"], 1e-6)
              and close(dc["point_estimate"], h4_vals["clean_deficit_cffa_selected_action"]["point_estimate"], 1e-6)
              and h4_pass == h4_vals["pass"],
              {"quality_deficit": dq, "cffa_deficit": dc, "pass": h4_pass})
        # Gate decisions and classification.
        expected_class = "ORACLE_ONLY_HEADROOM — PRACTICAL OPPORTUNITY_NOT_QUALIFIED" if (not public["scientific_gates"]["H1"]["pass"] and not public["scientific_gates"]["H2"]["pass"] and not public["scientific_gates"]["H3"]["pass"] and pw_qual) else (
            "NO_QUALIFIED_HEADROOM" if (not public["scientific_gates"]["H1"]["pass"] and not public["scientific_gates"]["H2"]["pass"] and not public["scientific_gates"]["H3"]["pass"] and not pw_qual) else "HEADROOM_SIGNAL_DETECTED — PRACTICAL_OPPORTUNITY_NOT_QUALIFIED")
        check("R19", "gate outcomes/H1-H4 pass booleans and headroom classification match independent recomputation",
              public["scientific_gates"]["headroom_classification"] == expected_class
              and public["scientific_gates"]["H1"]["pass"] == h1_calc_pass
              and public["scientific_gates"]["H2"]["pass"] == h2_pass
              and public["scientific_gates"]["H3"]["pass"] == h3_pass
              and public["scientific_gates"]["H4"]["pass"] == h4_pass,
              {"classification": expected_class, "pass": {"H1": h1_calc_pass, "H2": h2_pass, "H3": h3_pass, "H4": h4_pass, "pointwise": pw_qual}})
        # Resource accounting check (production receipts + replay CPU; final receipt later).
        af_cpu = float(freeze.get("resource_use", {}).get("cpu_core_hours", 0.0))
        priv_meta_path = out_root / "headroom_analysis_metadata_private_v1.json"
        ana_cpu = float(json.loads(priv_meta_path.read_text()).get("cpu_core_hours", 0.0)) if priv_meta_path.is_file() else 0.0
        replay_cpu = (time.process_time() - cpu_start) / 3600.0
        prod_cpu = af_cpu + ana_cpu + replay_cpu
        action_bytes = action_path.stat().st_size
        private_root_bytes = sum(p.stat().st_size for p in out_root.rglob("*") if p.is_file())
        public_root_bytes = sum(p.stat().st_size for p in (repo_root / "acmmm" / "paper_b" / "cmj0c3h").rglob("*") if p.is_file())
        check("R20", "resource accounting: GPU 0, production CPU (freeze+analysis+replay) within 0.25 core-h cap, cumulative private storage within amended 1 GB cap/800 MB 80% threshold, public within 2 MB cap",
              freeze.get("resource_use", {}).get("gpu_hours") == 0.0 and prod_cpu <= 0.25
              and action_bytes <= 1000000000
              and private_root_bytes <= 1000000000 and private_root_bytes <= 800000000
              and public_root_bytes <= 2000000,
              {"gpu_hours": 0.0, "action_freeze_cpu_hours": af_cpu, "analysis_cpu_hours": ana_cpu,
               "replay_cpu_hours": replay_cpu, "sum_cpu_hours_including_replay": prod_cpu,
               "action_logits_bytes": action_bytes,
               "private_root_cumulative_bytes": private_root_bytes,
               "private_cap_bytes": 1000000000, "private_80pct_threshold_bytes": 800000000,
               "private_within_80pct": bool(private_root_bytes <= 800000000),
               "public_cmj0c3h_bytes": public_root_bytes, "public_soft_cap_bytes": 2000000,
               "public_within_80pct": bool(public_root_bytes <= 1600000)})
        # Public-safety scan: no private paths or raw label/prediction/logit structures in public artifacts.
        raw_key_names = {"y_true", "y_pred", "labels", "predictions", "logits", "probabilities", "raw_logits"}
        raw_keys_found = []

        def scan_keys(obj, prefix=""):
            if isinstance(obj, dict):
                for kk, vv in obj.items():
                    if kk in raw_key_names:
                        raw_keys_found.append(prefix + "/" + str(kk))
                    scan_keys(vv, prefix + "/" + str(kk))
            elif isinstance(obj, list):
                for ii, vv in enumerate(obj):
                    scan_keys(vv, prefix + "/" + str(ii))

        scan_keys(public)
        scan_keys(freeze)
        pub_text = pub_path.read_text()
        freeze_text = freeze_path.read_text()
        forbidden_markers = ["/pan" + "fs/", "acmmm" + "-data", "validation/" + "labels", "source_" + "seed", ".pt\""]
        bad_markers = [mk for mk in forbidden_markers if mk in pub_text or mk in freeze_text]
        check("R21", "public-safety scan: public results/freeze receipt contain no private paths or raw labels/predictions/logits and label-isolation flags are valid",
              not raw_keys_found and not bad_markers
              and public.get("labels_loaded_only_in_separate_analyzer_after_freeze") is True
              and public.get("action_logits_computed_without_labels") is True
              and freeze.get("labels_loaded_during_action_scoring") is False
              and freeze.get("validation_labels_file_opened") is False
              and freeze.get("dev_test_or_sealed_accessed") is False,
              {"raw_keys_found": raw_keys_found, "private_path_markers_found": bad_markers})
        # Independent numerical root-cause verification receipt bound into the amended protocol.
        rc_rel = proto.get("parity_root_cause_verification_file", "")
        rc_path = repo_root / rc_rel if rc_rel else None
        rc = json.loads(rc_path.read_text()) if (rc_path is not None and rc_path.is_file()) else {}
        rc_hash_ok = bool(rc_path is not None and rc_path.is_file()
                          and sha256_file(rc_path) == proto.get("parity_root_cause_verification_sha256"))
        rc_tf = rc.get("cpu_torch_fp32_vs_saved_gpu_fp32", {})
        rc_64 = rc.get("cpu_numpy_fp64_exact_vs_saved_gpu_fp32", {})
        rc_ok = bool(rc_hash_ok and rc.get("schema") == "cmj0c3h-parity-root-cause-verification-v1"
                     and rc.get("status") == "VERIFIED_CPU_FP32_ROUNDING_EXPLANATION"
                     and rc.get("all_checks_passed") is True and rc.get("failure_count") == 0
                     and rc_tf.get("allclose_atol_1e-5_rtol_1e-6_equal_nan_false") is True
                     and rc_tf.get("max_abs", 1e9) <= HIST_PARITY_MAX_ABS
                     and rc_tf.get("argmax_mismatch") == 0 and rc_tf.get("all_finite") is True
                     and rc_tf.get("shapes_identical") is True
                     and rc_64.get("allclose_atol_1e-5_rtol_1e-6_equal_nan_false") is True
                     and rc_64.get("max_abs", 1e9) <= HIST_PARITY_MAX_ABS
                     and rc_64.get("argmax_mismatch") == 0)
        check("R22", "independent numerical root-cause verification receipt hash bound to amended protocol and CPU-FP32-rounding explanation verified",
              rc_ok,
              {"receipt_file": rc_rel, "receipt_hash_matches_protocol": rc_hash_ok,
               "status": rc.get("status"), "max_abs_fp32_vs_saved": rc_tf.get("max_abs"),
               "max_abs_fp64_vs_saved": rc_64.get("max_abs"), "argmax_mismatch": rc_tf.get("argmax_mismatch")})
        status_ok = True
    except Exception as exc:
        start_ok = False
        check("R99", "replay completed without exception", False, repr(exc))
        status_ok = False
    failure_count = sum(1 for c in checks if not c["passed"])
    receipt = {
        "schema": "cmj0c3h-independent-replay-receipt-v1",
        "stage": "CMJ-0C3-H-E — Independent Verification Replay",
        "status": "VERIFIED" if (failure_count == 0 and start_ok) else "FAILED",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "check_count": len(checks),
        "failure_count": failure_count,
        "all_checks_passed": failure_count == 0 and start_ok,
        "no_production_modules_imported": True,
        "labels_loaded_only_after_freeze_verification": True,
        "dev_test_or_sealed_accessed": False,
        "checks": checks,
        "resource_use": {
            "gpu_hours": 0.0,
            "cpu_seconds_process_time": time.process_time() - cpu_start,
            "cpu_core_hours": (time.process_time() - cpu_start) / 3600.0,
            "wall_seconds": time.perf_counter() - wall_start,
        },
    }
    paths = [Path(args.out_receipt)]
    if args.private_log_dir:
        paths.append(Path(args.private_log_dir) / ("independent_replay_receipt_v1.json" if receipt["status"] == "VERIFIED" else "independent_replay_failed_receipt_v1.json"))
    save_receipt(receipt, paths)
    print(json.dumps({"status": receipt["status"], "check_count": receipt["check_count"], "failure_count": failure_count,
                      "cpu_core_hours": receipt["resource_use"]["cpu_core_hours"]}, indent=2))
    if receipt["status"] != "VERIFIED":
        sys.exit(1)


if __name__ == "__main__":
    main()
