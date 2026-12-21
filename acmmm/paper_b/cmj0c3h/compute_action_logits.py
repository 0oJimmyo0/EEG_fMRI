#!/usr/bin/env python3
"""CMJ-0C3-H-E Task 1-2: CPU-only label-free action logits and historical parity checks.

Computes all 21 primary action logits plus 4 external mean_imputation reference action logits for
clean + 8 corruption streams x 3 seeds x 18,242 validation epochs using existing frozen artifacts.
Never imports or calls validation label readers; writes a label-free freeze receipt before Task 3.
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_CMJ0B = _HERE.parent / "cmj0b"
for _p in (str(_CMJ0B), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cmj0c3h_common as C  # noqa: E402
from model import CMJ0BModel  # noqa: E402


def tensor_from_np(x, dtype=torch.float32):
    return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(dtype=dtype)


def gate_scores(model, obs):
    return torch.stack([g(obs[:, i, :]) for i, g in enumerate(model.fusion.gates)], dim=1)


def full_logits_from_scores(model, obs, scores):
    w = torch.softmax(scores, dim=1)
    fused = sum(w[:, i:i + 1] * obs[:, i, :] for i in range(4))
    return model.classifier(fused)


def masked_logits_from_scores(model, obs, scores, exclude_mi: int):
    keep = [i for i in range(4) if i != exclude_mi]
    w = torch.softmax(scores[:, keep], dim=1)
    fused = sum(w[:, k:k + 1] * obs[:, keep[k], :] for k in range(len(keep)))
    return model.classifier(fused)


def ridge_predict(obs, p, mi: int):
    other = [j for j in range(4) if j != mi]
    ctx = obs[:, other, :].reshape(obs.shape[0], 384)
    xs = (ctx - p["xmean"][None, :]) / (p["xstd"][None, :] + C.MEAN_STD_EPS)
    ps = xs @ p["W"] + p["b"]
    return ps * p["ystd"][None, :] + p["ymean"][None, :]


def blend_latent(obs_m, pred_m, alpha):
    return (1.0 - float(alpha)) * obs_m + float(alpha) * pred_m


def verify_protocol(proto: dict, proto_path: Path):
    if proto.get("schema") != "cmj0c3h-protocol-frozen-v2":
        raise RuntimeError("unexpected protocol schema")
    if proto.get("status") != "FROZEN_BEFORE_ACTION_LOGIT_SCORING":
        raise RuntimeError("protocol not frozen before action logit scoring")
    repo_root = _HERE.parents[2]
    bad = []
    for rel, exp in proto.get("code_hashes", {}).items():
        p = repo_root / rel
        if not p.is_file() or C.sha256_file(p) != exp:
            bad.append(rel)
    if bad:
        raise RuntimeError(f"frozen code hash mismatch: {bad}")
    return repo_root


def verify_artifacts(proto: dict, cmj0c2_root: Path, checkpoint_dir: Path):
    eval_dir = cmj0c2_root / "evaluation"
    models_dir = cmj0c2_root / "models"
    repo_root = _HERE.parents[2]
    pub_cmj0c2 = repo_root / "acmmm" / "paper_b" / "cmj0c2"
    mf_path = pub_cmj0c2 / "CMJ_0C2_MODEL_FREEZE_RECEIPT.json"
    sf_path = pub_cmj0c2 / "CMJ_0C2_SCORE_FREEZE_RECEIPT.json"
    for rel, exp in proto.get("historical_artifact_hashes", {}).items():
        p = repo_root / rel
        if not p.is_file() or C.sha256_file(p) != exp:
            raise RuntimeError(f"historical artifact hash mismatch: {rel}")
    mf = json.loads(mf_path.read_text())
    sf = json.loads(sf_path.read_text())
    if mf.get("status") != "FROZEN_BEFORE_VALIDATION_SCORING":
        raise RuntimeError("model freeze status invalid")
    if sf.get("status") != "SCORES_FROZEN_BEFORE_LABELS":
        raise RuntimeError("score freeze status invalid")
    for seed, exp in proto["checkpoint_hashes"].items():
        p = checkpoint_dir / f"source_seed{seed}.pt"
        if not p.is_file() or C.sha256_file(p) != exp:
            raise RuntimeError(f"checkpoint hash mismatch seed {seed}")
    for name, rec in mf["fitted_models_and_calibration_hashes"].items():
        p = models_dir / name
        if not p.is_file() or C.sha256_file(p) != rec["sha256"]:
            raise RuntimeError(f"frozen model/calibration hash mismatch {name}")
    for rel, rec in mf["private_feature_hashes"].items():
        p = cmj0c2_root / rel
        if not p.is_file() or C.sha256_file(p) != rec["sha256"]:
            raise RuntimeError(f"private feature hash mismatch {rel}")
    for rel, exp in mf["fit_metadata_hashes"].items():
        p = cmj0c2_root / rel
        if not p.is_file() or C.sha256_file(p) != exp:
            raise RuntimeError(f"fit metadata hash mismatch {rel}")
    for name, rec in sf["outputs"].items():
        p = eval_dir / name
        if not p.is_file() or C.sha256_file(p) != rec["sha256"]:
            raise RuntimeError(f"frozen score output hash mismatch {name}")
    em = json.loads((cmj0c2_root / "features" / "extraction_metadata_v1.json").read_text())
    sm = json.loads((eval_dir / "validation_score_metadata_v1.json").read_text())
    if em.get("labels_loaded_during_extraction") is not False:
        raise RuntimeError("extraction labels flag invalid")
    if sm.get("labels_loaded_during_scoring") is not False or sm.get("validation_labels_file_opened") is not False:
        raise RuntimeError("score label-isolation flags invalid")
    rm_path = pub_cmj0c2 / "CMJ_0C2_ROLE_MANIFEST.json"
    rm = json.loads(rm_path.read_text())
    val_ids = sorted(rm["validation"])
    if em.get("validation_subject_ids") != val_ids or sm.get("validation_subject_ids") != val_ids:
        raise RuntimeError("validation subject order mismatch across manifests")
    offsets = np.asarray(em["validation_offsets"], dtype=np.int64)
    lengths = [int(x) for x in em["validation_lengths"]]
    if len(offsets) != 21 or len(lengths) != 20 or int(offsets[-1]) != C.N_EPOCHS:
        raise RuntimeError("validation offsets/lengths invalid")
    if any(int(offsets[i + 1] - offsets[i]) != lengths[i] for i in range(20)):
        raise RuntimeError("validation offset/length mismatch")
    if list(sm["streams"]) != C.STREAMS or list(sm["seeds"]) != C.SEEDS:
        raise RuntimeError("score metadata stream/seed order mismatch")
    if list(em.get("modalities", [])) != C.MODALITIES or list(em.get("conditions", [])) != C.CONDITIONS:
        raise RuntimeError("extraction metadata modality/condition order mismatch")
    return {
        "cmj0c2_model_freeze_receipt_sha256": C.sha256_file(mf_path),
        "cmj0c2_score_freeze_receipt_sha256": C.sha256_file(sf_path),
        "role_manifest_sha256": C.sha256_file(rm_path),
        "checkpoints_verified": 3,
        "models_verified": len(mf["fitted_models_and_calibration_hashes"]),
        "private_features_verified": len(mf["private_feature_hashes"]),
        "score_outputs_verified": len(sf["outputs"]),
        "fit_metadata_verified": len(mf["fit_metadata_hashes"]),
        "validation_subject_order_match": True,
        "validation_offsets_lengths_valid": True,
        "labels_loaded_during_action_scoring": False,
        "validation_labels_file_opened": False,
    }


def parity_check_entry(a, b):
    a = np.asarray(a); b = np.asarray(b)
    if a.shape != b.shape:
        raise RuntimeError(f"parity shape mismatch {a.shape} vs {b.shape}")
    info = C.historical_parity_metrics(a, b, return_abs_diff=True)
    info["n_epochs"] = int(a.shape[0])
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "CMJ_0C3H_PROTOCOL_FROZEN_V2.json"))
    ap.add_argument("--cmj0c2-private-root", required=True)
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--public-receipt", default=str(_HERE / "CMJ_0C3H_ACTION_LOGITS_FREEZE_RECEIPT.json"))
    ap.add_argument("--private-receipt", default=None)
    ap.add_argument("--batch-size", type=int, default=4096)
    args = ap.parse_args()
    cpu_start = time.process_time()
    wall_start = time.perf_counter()
    proto_path = Path(args.protocol)
    proto = json.loads(proto_path.read_text())
    verify_protocol(proto, proto_path)
    cmj0c2_root = Path(args.cmj0c2_private_root).resolve()
    feats_dir = cmj0c2_root / "features"
    eval_dir = cmj0c2_root / "evaluation"
    models_dir = cmj0c2_root / "models"
    out_dir = Path(args.out_dir).resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    artifact_summary = verify_artifacts(proto, cmj0c2_root, Path(args.checkpoint_dir).resolve())
    score_meta_pre = json.loads((eval_dir / "validation_score_metadata_v1.json").read_text())
    validation_offsets = list(score_meta_pre["validation_offsets"])

    torch.set_num_threads(1)
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass
    device = torch.device("cpu")
    # Load official CMJ-0B models and freeze gate/classifier weights on CPU.
    models = {}
    for seed in C.SEEDS:
        p = Path(args.checkpoint_dir).resolve() / f"source_seed{seed}.pt"
        state = torch.load(p, map_location="cpu", weights_only=False)["state_dict"]
        model = CMJ0BModel()
        model.load_state_dict(state, strict=True)
        model = model.to(device).eval()
        model.requires_grad_(False)
        models[seed] = model
    # Load frozen ridge predictor parameters and source target means.
    ridge_npz = dict(np.load(models_dir / "ridge_predictors.npz", allow_pickle=False))
    source_mean_npz = dict(np.load(models_dir / "source_means.npz", allow_pickle=False))
    ridge_params = {}
    source_means = {}
    for seed in C.SEEDS:
        ridge_params[seed] = {}
        source_means[seed] = {}
        for mi, mod in enumerate(C.MODALITIES):
            key = f"s{seed}_{mod}"
            ridge_params[seed][mod] = {
                "mi": mi,
                "xmean": tensor_from_np(ridge_npz[f"{key}_xmean"]),
                "xstd": tensor_from_np(ridge_npz[f"{key}_xstd"]),
                "ymean": tensor_from_np(ridge_npz[f"{key}_ymean"]),
                "ystd": tensor_from_np(ridge_npz[f"{key}_ystd"]),
                "W": tensor_from_np(ridge_npz[f"{key}_W"]),
                "b": tensor_from_np(ridge_npz[f"{key}_b"]),
            }
            source_means[seed][mod] = tensor_from_np(source_mean_npz[key])

    action_path = out_dir / "action_logits_v1.npy"
    shape = (len(C.ALL_ACTION_NAMES), len(C.STREAMS), len(C.SEEDS), C.N_EPOCHS, 5)
    out = np.lib.format.open_memmap(action_path, mode="w+", dtype="float32", shape=shape)
    action_idx = C.ACTION_INDEX
    batch_size = int(args.batch_size)
    endpoint_max_abs = 0.0
    endpoint_argmax_mismatch = 0
    endpoint_checks = 0
    endpoint_probe_indices = None

    with torch.no_grad():
        for sdi, seed in enumerate(C.SEEDS):
            model = models[seed]
            emb = np.load(feats_dir / f"validation_embeddings_s{seed}.npz", allow_pickle=False)
            clean_np = emb["clean"].astype(np.float32, copy=False)
            corr_np = emb["corrupted_target"].astype(np.float32, copy=False)
            if clean_np.shape != (C.N_EPOCHS, 4, 128) or corr_np.shape != (8, C.N_EPOCHS, 128):
                raise RuntimeError("validation embedding shape mismatch")
            if not (np.isfinite(clean_np).all() and np.isfinite(corr_np).all()):
                raise RuntimeError("non-finite validation embeddings")
            offsets = validation_offsets
            endpoint_probe_indices = sorted(set([0, 1, 2, 3] + [int(o) for o in offsets[:-1]]))
            for sti, stream in enumerate(C.STREAMS):
                if stream == "clean":
                    obs_np = clean_np
                else:
                    ci = C.CONDITIONS.index(stream)
                    target = C.CONDITION_TARGET[stream]
                    mi_true = C.MODALITIES.index(target)
                    obs_np = clean_np.copy()
                    obs_np[:, mi_true, :] = corr_np[ci]
                probe_np = obs_np[endpoint_probe_indices]
                for a in range(0, C.N_EPOCHS, batch_size):
                    b = min(C.N_EPOCHS, a + batch_size)
                    obs = tensor_from_np(obs_np[a:b])
                    gs = gate_scores(model, obs)
                    logits_src = full_logits_from_scores(model, obs, gs).detach().cpu().numpy().astype(np.float32)
                    out[action_idx["source_only"], sti, sdi, a:b, :] = logits_src
                    for mi, mod in enumerate(C.MODALITIES):
                        # Mask semantics: exclude modality mi from gate softmax/fusion.
                        logits_mask = masked_logits_from_scores(model, obs, gs, mi).detach().cpu().numpy().astype(np.float32)
                        out[action_idx[f"mask__{mod}"], sti, sdi, a:b, :] = logits_mask
                        pred_r = ridge_predict(obs, ridge_params[seed][mod], mi)
                        gate_m = model.fusion.gates[mi]
                        # Interior partial replacements.
                        for alpha in C.ALPHA_INTERIOR:
                            znew = blend_latent(obs[:, mi, :], pred_r, alpha)
                            gs2 = gs.clone(); gs2[:, mi] = gate_m(znew)
                            obs2 = obs.clone(); obs2[:, mi, :] = znew
                            logits = full_logits_from_scores(model, obs2, gs2).detach().cpu().numpy().astype(np.float32)
                            out[action_idx[f"partial__{mod}__a{int(round(alpha * 100)):03d}"], sti, sdi, a:b, :] = logits
                        # Full replacement (alpha=1 endpoint).
                        zfull = pred_r
                        gs2 = gs.clone(); gs2[:, mi] = gate_m(zfull)
                        obs2 = obs.clone(); obs2[:, mi, :] = zfull
                        logits_full = full_logits_from_scores(model, obs2, gs2).detach().cpu().numpy().astype(np.float32)
                        out[action_idx[f"full_replace__{mod}"], sti, sdi, a:b, :] = logits_full
                        # External mean-imputation reference action.
                        zmean = source_means[seed][mod][None, :].expand(obs.shape[0], 128)
                        gs2 = gs.clone(); gs2[:, mi] = gate_m(zmean)
                        obs2 = obs.clone(); obs2[:, mi, :] = zmean
                        logits_mean = full_logits_from_scores(model, obs2, gs2).detach().cpu().numpy().astype(np.float32)
                        out[action_idx[f"mean_impute__{mod}"], sti, sdi, a:b, :] = logits_mean
                # Explicit endpoint identity checks on a deterministic probe subset covering all participants.
                probe_obs = tensor_from_np(probe_np)
                probe_gs = gate_scores(model, probe_obs)
                for mi, mod in enumerate(C.MODALITIES):
                    pred_probe = ridge_predict(probe_obs, ridge_params[seed][mod], mi)
                    gate_m = model.fusion.gates[mi]
                    for alpha, ref_name in ((0.0, "source_only"), (1.0, f"full_replace__{mod}")):
                        znew = blend_latent(probe_obs[:, mi, :], pred_probe, alpha)
                        gs2 = probe_gs.clone(); gs2[:, mi] = gate_m(znew)
                        obs2 = probe_obs.clone(); obs2[:, mi, :] = znew
                        lg = full_logits_from_scores(model, obs2, gs2).detach().cpu().numpy().astype(np.float32)
                        ref = out[action_idx[ref_name], sti, sdi, endpoint_probe_indices, :]
                        diff = float(np.max(np.abs(lg.astype(np.float64) - ref.astype(np.float64))))
                        mismatch = int(np.sum(np.argmax(lg, axis=-1) != np.argmax(ref, axis=-1)))
                        endpoint_max_abs = max(endpoint_max_abs, diff)
                        endpoint_argmax_mismatch += mismatch
                        endpoint_checks += 1
                print(f"[compute_action_logits] seed={seed} stream={stream} elapsed={time.perf_counter()-wall_start:.1f}s", flush=True)
    out.flush()
    del out
    if endpoint_max_abs > C.ACTION_TOL or endpoint_argmax_mismatch != 0:
        raise RuntimeError(f"interpolation endpoint identity failed max_abs={endpoint_max_abs} mismatch={endpoint_argmax_mismatch}")

    # Historical parity checks (label-free) against saved CMJ-0C2 arm logits/ratios.
    score_meta = json.loads((eval_dir / "validation_score_metadata_v1.json").read_text())
    arms = list(score_meta["arms"])
    arm_idx = {a: i for i, a in enumerate(arms)}
    policies = list(score_meta["detector_policies"])
    saved = np.load(eval_dir / "validation_arm_logits_v1.npz", allow_pickle=False)["logits"]
    ratios = np.load(eval_dir / "validation_detection_ratios_v1.npz", allow_pickle=False)["ratios"]
    if saved.shape != (len(arms), 9, 3, C.N_EPOCHS, 5):
        raise RuntimeError("saved arm logits shape mismatch")
    if ratios.shape != (len(policies), 3, 9, C.N_EPOCHS, 4):
        raise RuntimeError("saved detection ratios shape mismatch")
    act = np.load(action_path, mmap_mode="r")
    parity_groups = {}

    def acc_group(name, info):
        g = parity_groups.setdefault(name, C.new_historical_parity_group())
        C.accumulate_historical_parity_group(g, info)

    # Source-Only all streams/seeds.
    for sti, stream in enumerate(C.STREAMS):
        for sdi in range(3):
            info = parity_check_entry(act[action_idx["source_only"], sti, sdi], saved[arm_idx["source_only"], sti, sdi])
            acc_group("source_only", info)
    # Oracle arms on corrupted streams: true target modality k.
    oracle_map = [
        ("masked_fusion_oracle", "mask"),
        ("mean_imputation_oracle", "mean_impute"),
        ("predicted_latent_ridge_oracle", "full_replace"),
    ]
    clean_src_saved = saved[arm_idx["source_only"], 0]
    for ci, cond in enumerate(C.CONDITIONS):
        sti = C.STREAM_INDEX[cond]
        target = C.CONDITION_TARGET[cond]
        for sdi in range(3):
            for arm_name, fam in oracle_map:
                aname = C.action_for(fam, target)
                info = parity_check_entry(act[action_idx[aname], sti, sdi], saved[arm_idx[arm_name], sti, sdi])
                acc_group(arm_name, info)
            # Clean-latent replacement oracle equals clean-stream Source-Only logits.
            info = parity_check_entry(clean_src_saved[sdi], saved[arm_idx["clean_latent_replacement_oracle"], sti, sdi])
            acc_group("clean_latent_replacement_oracle", info)
    # Policy-guided historical arms using frozen detection ratios + frozen action logits (label-free composition).
    guided_templates = [
        ("masked_fusion", "mask"),
        ("mean_imputation", "mean_impute"),
        ("predicted_latent_ridge", "full_replace"),
    ]
    for pi, policy in enumerate(policies):
        for base, fam in guided_templates:
            arm_name = f"{base}_{policy}_guided"
            if arm_name not in arm_idx:
                continue
            for sti in range(9):
                for sdi in range(3):
                    rat = ratios[pi, sdi, sti]
                    maxr = rat.max(axis=1); pred_m = rat.argmax(axis=1)
                    trigger = maxr > 1.0
                    sel = act[action_idx["source_only"], sti, sdi].copy()
                    for mi, mod in enumerate(C.MODALITIES):
                        mask_m = trigger & (pred_m == mi)
                        if np.any(mask_m):
                            sel[mask_m] = act[action_idx[C.action_for(fam, mod)], sti, sdi][mask_m]
                    info = parity_check_entry(sel, saved[arm_idx[arm_name], sti, sdi])
                    acc_group(arm_name, info)
    parity_groups = {k: C.finalize_historical_parity_group(v) for k, v in parity_groups.items()}
    failed_parity = {k: v for k, v in parity_groups.items() if not v["passed"]}
    if failed_parity:
        raise RuntimeError(f"historical parity failed: {failed_parity}")
    not_applicable = [a for a in arms if not any(a == k for k in parity_groups) and a not in ("predicted_latent_ridge_quality_guided", "predicted_latent_ridge_residual_ridge_guided", "predicted_latent_ridge_residual_mlp_guided") and "mlp" not in a and "remaining_modality" not in a]
    skip_arms = [a for a in arms if a not in parity_groups and (("mlp" in a) or ("remaining_modality" in a))]

    action_sha = C.sha256_file(action_path)
    action_bytes = action_path.stat().st_size
    cpu_seconds = time.process_time() - cpu_start
    wall_seconds = time.perf_counter() - wall_start
    receipt = {
        "schema": "cmj0c3h-action-logits-freeze-receipt-v1",
        "status": "ACTION_LOGITS_FROZEN_BEFORE_LABELS",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol_sha256": C.sha256_file(proto_path),
        "code_hashes": proto.get("code_hashes", {}),
        "action_names": C.ALL_ACTION_NAMES,
        "primary_action_count": len(C.PRIMARY_ACTIONS),
        "external_reference_action_count": len(C.MEAN_ACTIONS),
        "action_logits_file": action_path.name,
        "action_logits_sha256": action_sha,
        "action_logits_bytes": action_bytes,
        "action_logits_shape": list(shape),
        "labels_loaded_during_action_scoring": False,
        "validation_labels_file_opened": False,
        "dev_test_or_sealed_accessed": False,
        "artifact_provenance": artifact_summary,
        "interpolation_endpoint_checks": {
            "probe_indices_covered_per_stream_seed": len(endpoint_probe_indices),
            "checks": endpoint_checks,
            "max_abs": endpoint_max_abs,
            "argmax_mismatch": endpoint_argmax_mismatch,
            "tolerance": C.ACTION_TOL,
            "passed": bool(endpoint_max_abs <= C.ACTION_TOL and endpoint_argmax_mismatch == 0),
        },
        "historical_parity": {
            "criterion": "np.allclose(cpu_logits, historical_gpu_logits, atol=1e-5, rtol=1e-6, equal_nan=False) AND global max_abs<=3e-5 AND exact argmax parity AND identical shapes/ordering AND all logits finite; per-group max/mean/percentile errors and normalized tolerance violation counts recorded",
            "atol": C.HIST_PARITY_ATOL,
            "rtol": C.HIST_PARITY_RTOL,
            "equal_nan": C.HIST_PARITY_EQUAL_NAN,
            "max_abs_limit": C.HIST_PARITY_MAX_ABS,
            "require_exact_argmax": True,
            "identical_shapes_and_ordering_required": True,
            "all_logits_finite_required": True,
            "groups": parity_groups,
            "group_count": len(parity_groups),
            "all_groups_passed": True,
            "shapes_and_ordering_identical_all": bool(all(v["shapes_identical"] and len(v["shapes"]) == 1 for v in parity_groups.values())),
            "all_logits_finite": bool(all(v["all_finite"] for v in parity_groups.values())),
            "global_max_abs": float(max(v["max_abs"] for v in parity_groups.values())),
            "global_max_rel": float(max(v["max_rel"] for v in parity_groups.values())),
            "global_max_normalized_error": float(max(v["max_normalized_error"] for v in parity_groups.values())),
            "total_normalized_tolerance_violations": int(sum(v["normalized_tolerance_violation_count"] for v in parity_groups.values())),
            "total_argmax_mismatch": int(sum(v["argmax_mismatch"] for v in parity_groups.values())),
            "not_applicable_arms": skip_arms,
            "note": "MLP/remaining-modality arms were not recomputed because this stage is ridge/action-set only; no new predictor or classifier training performed. Amended V2 criterion applies exclusively to historical CPU-vs-GPU logit comparisons; all other tolerances unchanged.",
        },
        "resource_use": {
            "device": "cpu",
            "gpu_hours": 0.0,
            "cpu_seconds_process_time": cpu_seconds,
            "cpu_core_hours": cpu_seconds / 3600.0,
            "wall_seconds": wall_seconds,
            "batch_size": batch_size,
            "torch_threads": 1,
        },
    }
    write_paths = [Path(args.public_receipt)]
    if args.private_receipt:
        write_paths.append(Path(args.private_receipt))
    for p in write_paths:
        C.write_json(p, receipt)
    meta_private = {
        "schema": "cmj0c3h-action-logits-metadata-private-v1",
        "status": "ACTION_LOGITS_FROZEN_BEFORE_LABELS",
        "action_logits_sha256": action_sha,
        "action_names": C.ALL_ACTION_NAMES,
        "shape": list(shape),
        "artifact_provenance": artifact_summary,
        "labels_loaded_during_action_scoring": False,
        "validation_labels_file_opened": False,
        "generated_utc": receipt["generated_utc"],
    }
    C.write_json(out_dir / "action_logits_metadata_private_v1.json", meta_private)
    print(json.dumps({"status": receipt["status"], "action_logits_sha256": action_sha,
                      "parity_groups": len(parity_groups), "max_parity_abs": max(v["max_abs"] for v in parity_groups.values()),
                      "cpu_core_hours": cpu_seconds / 3600.0, "wall_seconds": wall_seconds}, indent=2))


if __name__ == "__main__":
    main()
