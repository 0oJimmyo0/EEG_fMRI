#!/usr/bin/env python3
"""PB-NEURO-2B Parts 3-5: Train matched correction arms, val-select, and evaluate."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import pbneuro2b_common as C  # noqa: E402
import pbneuro1b_common as B  # noqa: E402
import pbneuro1a_common as A  # noqa: E402


def clean_json(obj):
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (np.isnan(v) or np.isinf(v)) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def write_csv(path: Path, rows: list[dict], fields=None):
    if not rows:
        return
    if fields is None:
        fields = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _train_single_gate(
    device,
    x_tr_t, pC_tr_t, pH_tr_t, y_tr_t, u_tr_t, b_tr_t, bm_tr_t,
    x_va_t, pC_va_np, pH_va_np, labels_va, offsets_va,
    seed: int,
    lambda_u: float,
    lambda_b: float,
):
    cfg = C.CORR_TRAIN_CFG
    bs = int(cfg["batch_size"])
    epochs = int(cfg["max_epochs"])
    clip = float(cfg["prob_clip"])
    Ns = int(x_tr_t.shape[0])

    torch.manual_seed(int(seed))
    model = C.CorrectionGate().to(device)
    assert B.param_count_module(model) == C.GATE_PARAM_COUNT
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["lr"]),
        betas=tuple(cfg["betas"]),
        eps=float(cfg["eps"]),
        weight_decay=float(cfg["weight_decay"]),
    )

    pC_tr_y = pC_tr_t.gather(1, y_tr_t.unsqueeze(1)).squeeze(1)
    pH_tr_y = pH_tr_t.gather(1, y_tr_t.unsqueeze(1)).squeeze(1)

    best_score = -1.0
    best_epoch = -1
    best_state = None
    epoch_scores = []

    for ep in range(1, epochs + 1):
        rng = np.random.Generator(np.random.PCG64(int(seed) * 1000 + ep))
        perm = rng.permutation(Ns).astype(np.int64)
        model.train()
        for start in range(0, Ns, bs):
            idx = torch.from_numpy(perm[start:start + bs]).to(device)
            alpha, logit_b = model(x_tr_t[idx])
            p_mix_y = ((1.0 - alpha) * pH_tr_y[idx] + alpha * pC_tr_y[idx]).clamp(min=clip, max=1.0)
            loss = -torch.log(p_mix_y).mean()
            if lambda_u > 0.0:
                loss_u = F.mse_loss(2.0 * alpha - 1.0, u_tr_t[idx])
                loss = loss + float(lambda_u) * loss_u
            if lambda_b > 0.0:
                bce_raw = F.binary_cross_entropy_with_logits(logit_b, b_tr_t[idx], reduction="none")
                bm = bm_tr_t[idx]
                loss_b = (bce_raw * bm).sum() / bm.sum().clamp(min=1.0)
                loss = loss + float(lambda_b) * loss_b
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            alpha_va, _ = model(x_va_t)
            alpha_va_np = alpha_va.detach().cpu().numpy().astype(np.float32)
        p_va = C.mixture_probs_np(pC_va_np, pH_va_np, alpha_va_np)
        score = B.primary_val_score(p_va, labels_va, offsets_va)
        epoch_scores.append(float(score))
        if score > best_score:
            best_score = float(score)
            best_epoch = int(ep)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state, strict=True)
    model.eval()
    return model, best_state, best_epoch, best_score, epoch_scores


def run_family(family: str, device, ids, offsets, labels, onsets, disc_mod, sigq):
    t0 = time.time()
    run_keys = [(ck, ps) for ck in C.CHECKPOINT_SEEDS for ps in C.PROBE_SEEDS]
    boot_idx = A.make_bootstrap_indices(n=len(ids["dev_test"]), reps=C.BOOTSTRAP_REPS, seed=C.BOOTSTRAP_SEED)
    disc_any_val = np.any(disc_mod["validation"] > 0, axis=1)
    disc_any_dev = np.any(disc_mod["dev_test"] > 0, axis=1)
    trans_dev, stable_dev, _ = C.epoch_stability_masks(labels["dev_test"], onsets["dev_test"], offsets["dev_test"])

    b_src_np, bm_src_np = C.transition_target_and_mask(labels["source_train"], onsets["source_train"], offsets["source_train"])
    b_src_t = torch.from_numpy(b_src_np).to(device)
    bm_src_t = torch.from_numpy(bm_src_np).to(device)
    y_src_t = torch.from_numpy(labels["source_train"]).to(device)

    out_fam = C.PRIVATE_OUT / "correction" / family
    out_fam.mkdir(parents=True, exist_ok=True)

    # Cache features & targets for all 15 bundles on CPU (compact: ~32 MB per bundle)
    bundles = {}
    for ck, ps in run_keys:
        epz = np.load(C.PRIVATE_OUT / "crossfit" / f"ckpt_{ck}" / f"probe_seed_{ps}" / "expert_preds.npz")
        pC_oof = epz["oof_C"].astype(np.float32)
        pH_oof = epz[f"oof_{family}"].astype(np.float32)
        pM_oof = epz["oof_mod"].astype(np.float32)
        pC_val = epz["val_C"].astype(np.float32)
        pH_val = epz[f"val_{family}"].astype(np.float32)
        pM_val = epz["val_mod"].astype(np.float32)
        pC_dev = epz["dev_C"].astype(np.float32)
        pH_dev = epz[f"dev_{family}"].astype(np.float32)
        pM_dev = epz["dev_mod"].astype(np.float32)
        x_src = C.build_correction_features(pC_oof, pH_oof, pM_oof, sigq["source_train"], offsets["source_train"], disc_mod["source_train"])
        x_val = C.build_correction_features(pC_val, pH_val, pM_val, sigq["validation"], offsets["validation"], disc_mod["validation"])
        x_dev = C.build_correction_features(pC_dev, pH_dev, pM_dev, sigq["dev_test"], offsets["dev_test"], disc_mod["dev_test"])
        u_src = C.utility_target(pC_oof, pH_oof, labels["source_train"])
        bundles[(ck, ps)] = {
            "pC_oof": pC_oof, "pH_oof": pH_oof,
            "pC_val": pC_val, "pH_val": pH_val,
            "pC_dev": pC_dev, "pH_dev": pH_dev,
            "x_src": x_src, "x_val": x_val, "x_dev": x_dev,
            "u_src": u_src,
        }

    # --- Train grid & select one global (lambda_u, lambda_b) per arm using validation mean primary F1 ---
    grid_records = {}
    selected_cfg = {}
    selected_preds = {arm: {} for arm in C.CORRECTION_ARMS}
    selected_alphas = {arm: {} for arm in C.LEARNED_CORR_ARMS}

    # Analytic baselines (H, C, AVG, CONF)
    for (ck, ps), bd in bundles.items():
        pC_v, pH_v = bd["pC_val"], bd["pH_val"]
        pC_d, pH_d = bd["pC_dev"], bd["pH_dev"]
        selected_preds["H"][(ck, ps)] = (pH_v, pH_d)
        selected_preds["C"][(ck, ps)] = (pC_v, pC_d)
        selected_preds["AVG"][(ck, ps)] = (0.5 * (pH_v + pC_v), 0.5 * (pH_d + pC_d))
        sw_v = (np.max(pC_v, axis=1) > np.max(pH_v, axis=1))[:, None]
        sw_d = (np.max(pC_d, axis=1) > np.max(pH_d, axis=1))[:, None]
        selected_preds["CONF"][(ck, ps)] = (
            np.where(sw_v, pC_v, pH_v).astype(np.float32),
            np.where(sw_d, pC_d, pH_d).astype(np.float32),
        )

    for arm in C.LEARNED_CORR_ARMS:
        use_mm = arm in C.MULTIMODAL_ARMS
        cand_list = C.LOSS_GRID[arm]
        grid_records[arm] = []
        best_lu_lb = None
        best_mean_val = -1.0
        best_run_artifacts = None

        for lu, lb in cand_list:
            run_scores = []
            run_artifacts = {}
            for ck, ps in run_keys:
                bd = bundles[(ck, ps)]
                x_tr_np = C.apply_feature_mask_np(bd["x_src"], use_mm)
                x_va_np = C.apply_feature_mask_np(bd["x_val"], use_mm)
                x_de_np = C.apply_feature_mask_np(bd["x_dev"], use_mm)
                x_tr_t = torch.from_numpy(x_tr_np).to(device)
                x_va_t = torch.from_numpy(x_va_np).to(device)
                x_de_t = torch.from_numpy(x_de_np).to(device)
                pC_tr_t = torch.from_numpy(bd["pC_oof"]).to(device)
                pH_tr_t = torch.from_numpy(bd["pH_oof"]).to(device)
                u_tr_t = torch.from_numpy(bd["u_src"]).to(device)

                model, state, best_ep, best_val, ep_scores = _train_single_gate(
                    device, x_tr_t, pC_tr_t, pH_tr_t, y_src_t, u_tr_t, b_src_t, bm_src_t,
                    x_va_t, bd["pC_val"], bd["pH_val"], labels["validation"], offsets["validation"],
                    seed=int(ps), lambda_u=float(lu), lambda_b=float(lb),
                )
                with torch.no_grad():
                    a_va, _ = model(x_va_t)
                    a_de, _ = model(x_de_t)
                    a_va_np = a_va.detach().cpu().numpy().astype(np.float32)
                    a_de_np = a_de.detach().cpu().numpy().astype(np.float32)
                p_va = C.mixture_probs_np(bd["pC_val"], bd["pH_val"], a_va_np)
                p_de = C.mixture_probs_np(bd["pC_dev"], bd["pH_dev"], a_de_np)
                run_scores.append(float(best_val))
                run_artifacts[(ck, ps)] = {
                    "state": state, "best_epoch": int(best_ep), "best_val_f1": float(best_val),
                    "epoch_val_f1": ep_scores, "a_va": a_va_np, "a_de": a_de_np,
                    "p_va": p_va, "p_de": p_de,
                }
                del model, x_tr_t, x_va_t, x_de_t, pC_tr_t, pH_tr_t, u_tr_t

            mean_val = float(np.mean(run_scores))
            grid_records[arm].append({
                "lambda_u": float(lu), "lambda_b": float(lb),
                "mean_val_primary_f1": mean_val,
                "min_val_primary_f1": float(np.min(run_scores)),
                "max_val_primary_f1": float(np.max(run_scores)),
                "per_run_val_f1": {f"{ck}_{ps}": float(s) for (ck, ps), s in zip(run_keys, run_scores)},
            })
            print(f"[{family} {arm}] lu={lu} lb={lb} mean_val_f1={mean_val:.5f}", flush=True)
            if mean_val > best_mean_val:
                best_mean_val = mean_val
                best_lu_lb = (float(lu), float(lb))
                best_run_artifacts = run_artifacts

        selected_cfg[arm] = {"lambda_u": best_lu_lb[0], "lambda_b": best_lu_lb[1],
                             "use_multimodal": use_mm, "mean_val_primary_f1": best_mean_val}
        arm_dir = out_fam / arm
        for (ck, ps), art in best_run_artifacts.items():
            rdir = arm_dir / f"ckpt_{ck}_seed_{ps}"
            rdir.mkdir(parents=True, exist_ok=True)
            torch.save({
                "family": family, "arm": arm, "checkpoint_seed": int(ck), "probe_seed": int(ps),
                "lambda_u": best_lu_lb[0], "lambda_b": best_lu_lb[1], "use_multimodal": use_mm,
                "selected_epoch": int(art["best_epoch"]), "best_val_primary_f1": float(art["best_val_f1"]),
                "param_count": C.GATE_PARAM_COUNT, "state_dict": art["state"],
            }, rdir / "gate.pt")
            np.savez(
                rdir / "predictions.npz",
                val_probs=art["p_va"], dev_probs=art["p_de"],
                val_alpha=art["a_va"], dev_alpha=art["a_de"],
            )
            (rdir / "meta.json").write_text(json.dumps({
                "family": family, "arm": arm, "checkpoint_seed": int(ck), "probe_seed": int(ps),
                "lambda_u": best_lu_lb[0], "lambda_b": best_lu_lb[1], "use_multimodal": use_mm,
                "selected_epoch": int(art["best_epoch"]), "best_val_primary_f1": float(art["best_val_f1"]),
                "epoch_val_primary_f1": art["epoch_val_f1"],
                "param_count": C.GATE_PARAM_COUNT,
            }, indent=2))
            selected_preds[arm][(ck, ps)] = (art["p_va"], art["p_de"])
            selected_alphas[arm][(ck, ps)] = (art["a_va"], art["a_de"])

    # Save analytic baseline predictions privately for independent verifier
    for arm in ("H", "C", "AVG", "CONF"):
        arm_dir = out_fam / arm
        for (ck, ps) in run_keys:
            rdir = arm_dir / f"ckpt_{ck}_seed_{ps}"
            rdir.mkdir(parents=True, exist_ok=True)
            pv, pd = selected_preds[arm][(ck, ps)]
            np.savez(rdir / "predictions.npz", val_probs=pv, dev_probs=pd)

    # --- Evaluation on dev_test ---
    metric_by_arm = {arm: {mk: {} for mk in C.MAIN_METRICS} for arm in C.CORRECTION_ARMS}
    counts_by_arm = {arm: {ckm: {} for ckm in C.COUNT_KEYS} for arm in C.CORRECTION_ARMS}
    corr_counts_by_arm = {arm: [] for arm in C.CORRECTION_ARMS}
    alpha_stats = {}

    for arm in C.CORRECTION_ARMS:
        if arm in C.LEARNED_CORR_ARMS:
            a_st_all, a_tr_all, f_st_all, f_tr_all = [], [], [], []
        for ck, ps in run_keys:
            _, p_de = selected_preds[arm][(ck, ps)]
            pH_d = selected_preds["H"][(ck, ps)][1]
            pC_d = selected_preds["C"][(ck, ps)][1]
            m, cnt = B.per_participant_metrics(p_de, labels["dev_test"], offsets["dev_test"], onsets["dev_test"])
            for mk in C.MAIN_METRICS:
                metric_by_arm[arm][mk][(ck, ps)] = m[mk]
            for ckm in C.COUNT_KEYS:
                counts_by_arm[arm][ckm][(ck, ps)] = cnt[ckm]
            cc = C.error_correction_counts(
                p_de.argmax(1), pH_d.argmax(1), pC_d.argmax(1),
                labels["dev_test"], onsets["dev_test"], offsets["dev_test"],
            )
            corr_counts_by_arm[arm].append(cc)
            if arm in C.LEARNED_CORR_ARMS:
                ad = selected_alphas[arm][(ck, ps)][1]
                a_st_all.append(float(np.mean(ad[stable_dev])))
                a_tr_all.append(float(np.mean(ad[trans_dev])))
                f_st_all.append(float(np.mean(ad[stable_dev] > 0.5)))
                f_tr_all.append(float(np.mean(ad[trans_dev] > 0.5)))
        if arm in C.LEARNED_CORR_ARMS:
            alpha_stats[arm] = {
                "mean_alpha_stable": float(np.mean(a_st_all)),
                "mean_alpha_transition": float(np.mean(a_tr_all)),
                "frac_gt_05_stable": float(np.mean(f_st_all)),
                "frac_gt_05_transition": float(np.mean(f_tr_all)),
            }

    arms_summary = {}
    for arm in C.CORRECTION_ARMS:
        ms = {mk: B.summarize_values(run_keys, metric_by_arm[arm][mk], boot_idx) for mk in C.MAIN_METRICS}
        cs = {}
        for ckm in C.COUNT_KEYS:
            tots = [float(np.sum(counts_by_arm[arm][ckm][r])) for r in run_keys]
            cs[ckm] = {"mean_per_run_total": float(np.mean(tots)),
                       "min_per_run_total": float(np.min(tots)),
                       "max_per_run_total": float(np.max(tots))}
        arms_summary[arm] = {
            "metrics": ms,
            "counts": cs,
            "error_correction": C.summarize_correction_counts(corr_counts_by_arm[arm]),
            "alpha_stats": alpha_stats.get(arm),
            "selected_config": selected_cfg.get(arm),
        }

    # Contrasts + Holm-4 adjustment on key mechanism contrasts (primary_subject_macro_f1)
    contrasts_summary = {}
    mech_pvals = {}
    for a_arm, b_arm in C.ALL_CONTRASTS:
        key = f"{a_arm}-{b_arm}"
        contrasts_summary[key] = {
            mk: B.summarize_contrast(run_keys, metric_by_arm[a_arm][mk], metric_by_arm[b_arm][mk], boot_idx)
            for mk in C.MAIN_METRICS
        }
        if (a_arm, b_arm) in C.MECHANISM_CONTRASTS:
            mech_pvals[key] = contrasts_summary[key]["primary_subject_macro_f1"]["p_two_sided_bootstrap"]
    mech_holm = B.holm_adjust(mech_pvals)
    for key, hp in mech_holm.items():
        contrasts_summary[key]["primary_subject_macro_f1"]["p_holm_4_mechanism"] = float(hp)

    # --- 1B Operating curves (validation-only delta selection, report dev realized mismatch) ---
    targets = list(C.ONEB_OPERATING_TARGETS)
    op_summary = {arm: {} for arm in C.CORRECTION_ARMS}
    sel_delta_store = np.zeros((len(C.CORRECTION_ARMS), len(run_keys), len(targets)), dtype=np.int64)
    val_res_store = np.zeros((len(C.CORRECTION_ARMS), len(run_keys), len(targets)), dtype=np.float64)

    for ai, arm in enumerate(C.CORRECTION_ARMS):
        op_m_arr = {ti: {mk: {} for mk in C.MAIN_METRICS} for ti in range(len(targets))}
        for ri, (ck, ps) in enumerate(run_keys):
            p_va, p_de = selected_preds[arm][(ck, ps)]
            # Validation FCR across hysteresis grid
            val_grid = B.hysteresis_grid_predictions(p_va, offsets["validation"], disc_any_val, C.HYSTERESIS_GRID)
            val_fcr_grid = np.zeros(len(C.HYSTERESIS_GRID), dtype=np.float64)
            for di in range(len(C.HYSTERESIS_GRID)):
                pf = []
                for si in range(len(offsets["validation"]) - 1):
                    a, b = int(offsets["validation"][si]), int(offsets["validation"][si + 1])
                    pf.append(B.fcr_fast_from_pred(labels["validation"][a:b], val_grid[di, a:b], onsets["validation"][a:b]))
                val_fcr_grid[di] = float(np.mean(pf))

            dev_grid = B.hysteresis_grid_predictions(p_de, offsets["dev_test"], disc_any_dev, C.HYSTERESIS_GRID)
            for ti, tgt in enumerate(targets):
                di, dv, vr = C.select_validation_delta(val_fcr_grid, tgt, C.HYSTERESIS_GRID)
                sel_delta_store[ai, ri, ti] = di
                val_res_store[ai, ri, ti] = vr
                m, _ = B.per_participant_hard_metrics(dev_grid[di], p_de, labels["dev_test"], offsets["dev_test"], onsets["dev_test"])
                for mk in C.MAIN_METRICS:
                    op_m_arr[ti][mk][(ck, ps)] = m[mk]

        for ti, tgt in enumerate(targets):
            ms = {mk: B.summarize_values(run_keys, op_m_arr[ti][mk], boot_idx) for mk in C.MAIN_METRICS}
            vr = val_res_store[ai, :, ti]
            ds = [C.HYSTERESIS_GRID[int(x)] for x in sel_delta_store[ai, :, ti]]
            rf = ms["false_changes_per_hour"]["point"]
            op_summary[arm][str(float(tgt))] = {
                "target": float(tgt),
                "selected_delta_mean": float(np.mean(ds)),
                "selected_delta_min": float(np.min(ds)),
                "selected_delta_max": float(np.max(ds)),
                "validation_mean_abs_residual": float(np.mean(np.abs(vr))),
                "validation_coverage_within_tol": float(np.mean(np.abs(vr) <= C.OPERATING_TARGET_TOL)),
                "dev_realized_fcr": rf,
                "dev_minus_target": float(rf - tgt) if rf is not None else None,
                "dev_abs_residual": float(abs(rf - tgt)) if rf is not None else None,
                "dev_coverage_within_tol": bool(rf is not None and abs(rf - tgt) <= C.OPERATING_TARGET_TOL),
                "metrics": ms,
            }

    np.savez(
        out_fam / "selection_operating.npz",
        arm_names=np.array(C.CORRECTION_ARMS),
        targets=np.array(targets, dtype=np.float64),
        deltas_grid=np.array(C.HYSTERESIS_GRID, dtype=np.float64),
        selected_delta_idx=sel_delta_store,
        val_residual=val_res_store,
    )

    p_muh = contrasts_summary["MU-H"]["primary_subject_macro_f1"]
    print(
        f"[{family} SUMMARY] MU-H F1={p_muh['delta']:+.4f} "
        f"[{p_muh['ci_low']:+.4f},{p_muh['ci_high']:+.4f}] "
        f"({p_muh['positive_participants']}/{p_muh['negative_participants']}) "
        f"elapsed={time.time()-t0:.1f}s",
        flush=True,
    )

    return {
        "family": family,
        "elapsed_s": float(time.time() - t0),
        "gate_param_count": C.GATE_PARAM_COUNT,
        "grid_search": grid_records,
        "selected_configs": selected_cfg,
        "arms": arms_summary,
        "contrasts": contrasts_summary,
        "mechanism_holm_p": mech_holm,
        "operating_curves": op_summary,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "PB_NEURO2B_PROTOCOL_FROZEN.json"))
    ap.add_argument("--families", nargs="+", default=["GRU", "TCN"])
    args = ap.parse_args()
    t0 = time.time()
    C.verify_protocol_2b(Path(args.protocol))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("PB-NEURO-2B correction training requires CUDA GPU job")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()

    ids = A.split_subject_ids()
    splits = ("source_train", "validation", "dev_test")
    offsets = {sp: A.load_offsets_and_counts(sp, ids[sp])[2] for sp in splits}
    labels = {sp: A.load_concat_labels(sp, ids[sp]).astype(np.int64) for sp in splits}
    onsets = {sp: A.load_onsets_concat(sp, ids[sp]) for sp in splits}
    disc_mod = {sp: A.load_discontinuity_concat(sp, ids[sp]) for sp in splits}
    sigq = {sp: C.load_signal_quality_concat(sp, ids[sp]) for sp in splits}

    results = {
        "schema": "pbneuro2b-results-v1",
        "generated_utc": C.utcnow(),
        "protocol_sha256": C.sha256_file(Path(args.protocol)),
        "head_level_crossfit_only_disclosure": (
            "Frozen upstream CMJ-0B encoders saw source_train participants during historical training; "
            "validation informed historical checkpoint selection. Cross-fitting is head-level only."
        ),
        "families": {},
    }

    comp_rows = []
    mech_rows = []
    corr_rows = []
    op_rows = []

    for fam in args.families:
        fres = run_family(fam, device, ids, offsets, labels, onsets, disc_mod, sigq)
        results["families"][fam] = fres
        for arm in C.CORRECTION_ARMS:
            ms = fres["arms"][arm]["metrics"]
            for mk in C.MAIN_METRICS:
                s = ms[mk]
                comp_rows.append({
                    "family": fam, "arm": arm, "metric": mk, "point": s["point"],
                    "ci_low": s["ci_low"], "ci_high": s["ci_high"],
                    "pos": s["positive_participants"], "neg": s["negative_participants"], "tie": s["tie_participants"],
                    "seed_min": s["seed_min"], "seed_max": s["seed_max"],
                    "ckpt_min": s["checkpoint_min"], "ckpt_max": s["checkpoint_max"],
                })
            ec = fres["arms"][arm]["error_correction"]
            for scope in ("overall", "stable", "transition"):
                row = {"family": fam, "arm": arm, "scope": scope,
                       "recoverable_error_capture": ec[scope]["recoverable_error_capture"],
                       "override_precision": ec[scope]["override_precision"],
                       "override_rate": ec[scope]["override_rate"]}
                for k, v in ec[scope]["mean_per_run"].items():
                    row[k] = v
                if scope == "transition":
                    row["remaining_incorrect_persistence_rate"] = ec[scope]["remaining_incorrect_persistence_rate"]
                    row["h_incorrect_persistence_rate"] = ec[scope]["h_incorrect_persistence_rate"]
                    row["recoverable_persistence_capture_rate"] = ec[scope]["recoverable_persistence_capture_rate"]
                corr_rows.append(row)
        for ckey, cdict in fres["contrasts"].items():
            for mk in ("primary_subject_macro_f1", "fixed5_subject_macro_f1", "nll",
                       "transition_epoch_accuracy", "stable_interior_accuracy",
                       "exact_transition_recall", "one_to_one_recall", "false_changes_per_hour",
                       "exact_transition_precision", "pm1_transition_precision"):
                s = cdict[mk]
                mech_rows.append({
                    "family": fam, "contrast": ckey, "metric": mk,
                    "delta": s["delta"], "ci_low": s["ci_low"], "ci_high": s["ci_high"],
                    "p_two_sided": s["p_two_sided_bootstrap"],
                    "p_holm_4_mechanism": s.get("p_holm_4_mechanism"),
                    "pos": s["positive_participants"], "neg": s["negative_participants"], "tie": s["tie_participants"],
                })
        for arm in C.CORRECTION_ARMS:
            for tstr, od in fres["operating_curves"][arm].items():
                op_rows.append({
                    "family": fam, "arm": arm, "target": od["target"],
                    "val_coverage": od["validation_coverage_within_tol"],
                    "val_mean_abs_res": od["validation_mean_abs_residual"],
                    "selected_delta_mean": od["selected_delta_mean"],
                    "dev_realized_fcr": od["dev_realized_fcr"],
                    "dev_minus_target": od["dev_minus_target"],
                    "dev_abs_res": od["dev_abs_residual"],
                    "dev_within_tol": od["dev_coverage_within_tol"],
                    "primary_f1": od["metrics"]["primary_subject_macro_f1"]["point"],
                    "exact_recall": od["metrics"]["exact_transition_recall"]["point"],
                    "pm1_recall": od["metrics"]["one_to_one_recall"]["point"],
                    "stable_acc": od["metrics"]["stable_interior_accuracy"]["point"],
                })

    (C.PUBLIC_OUT / "PB_NEURO2B_RESULTS.json").write_text(json.dumps(clean_json(results), indent=2))
    write_csv(C.PUBLIC_OUT / "PB_NEURO2B_COMPARISON_TABLE.csv", comp_rows)
    write_csv(C.PUBLIC_OUT / "PB_NEURO2B_MECHANISM_TABLE.csv", mech_rows)
    write_csv(C.PUBLIC_OUT / "PB_NEURO2B_ERROR_CORRECTION_TABLE.csv", corr_rows)
    write_csv(C.PUBLIC_OUT / "PB_NEURO2B_OPERATING_TABLE.csv", op_rows)

    (C.PRIVATE_OUT / "receipts").mkdir(parents=True, exist_ok=True)
    (C.PRIVATE_OUT / "receipts" / "train_eval_receipt.json").write_text(json.dumps(clean_json({
        "schema": "pbneuro2b-train-eval-receipt-v1",
        "protocol_sha256": C.sha256_file(Path(args.protocol)),
        "families": list(args.families),
        "device": torch.cuda.get_device_name(0),
        "gpu_max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "elapsed_s": float(time.time() - t0),
    }), indent=2))
    print(json.dumps({"status": "TRAIN_EVAL_COMPLETE", "families": list(args.families),
                      "elapsed_s": float(time.time() - t0)}, indent=2))


if __name__ == "__main__":
    main()
