"""Distinct NC-0R runner: 12-model complementarity evaluation, primary-only gate, and replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from acmmm.qa.nc0_complementarity import (
    ALL_SUBS,
    PRIMARY_SUBS,
    evaluate_loso_models,
    evaluate_within_subject_run_disjoint,
    standardize_train_test,
)
from acmmm.qa.nc0r_preprocessing import (
    BEH_CACHE_VERSION,
    ROI_CACHE_VERSION,
    build_nc0r_beh_cache,
    build_nc0r_roi_cache,
    sha256_file,
)


NC0R_MODELS: dict[str, list[str]] = {
    "B0": [],
    "B1_beh": ["beh"],
    "B2_nuis": ["beh", "nuis"],
    "N1_eeg": ["eeg"],
    "N2_fmri": ["fmri"],
    "N3_fusion": ["eeg", "fmri"],
    "C1_beh_eeg": ["beh", "eeg"],
    "C2_beh_fmri": ["beh", "fmri"],
    "C3_beh_fusion": ["beh", "eeg", "fmri"],
    "F1_nuis_eeg": ["beh", "nuis", "eeg"],
    "F2_nuis_fmri": ["beh", "nuis", "fmri"],
    "F3_nuis_fusion": ["beh", "nuis", "eeg", "fmri"],
}


def assemble_nc0r_data(
    cpu_npz: dict[str, np.ndarray],
    beh_npz: dict[str, np.ndarray],
    roi_npz: dict[str, np.ndarray],
    target_key: str,
) -> dict[str, dict[str, np.ndarray]]:
    """Assemble provenance-verified feature blocks for NC-0R."""
    assert str(beh_npz["cache_version"].item()) == BEH_CACHE_VERSION
    assert str(roi_npz["cache_version"].item()) == ROI_CACHE_VERSION

    data_by_sub: dict[str, dict[str, np.ndarray]] = {}
    for sub in ALL_SUBS:
        sk = sub.replace("-", "_")
        gmask = np.asarray(beh_npz[f"{sk}_grad_mask"], dtype=bool)
        rid = np.asarray(beh_npz[f"{sk}_run_id"], dtype=np.int64)
        beh_hist = np.asarray(beh_npz[f"{sk}_causal_beh_hist"], dtype=np.float64)
        nuis = np.hstack([
            np.asarray(cpu_npz[f"{sk}_motion_nuisance"], dtype=np.float64)[gmask],
            np.asarray(cpu_npz[f"{sk}_ecg_nuisance"], dtype=np.float64)[gmask],
        ])
        eeg = np.asarray(cpu_npz[f"{sk}_log_band_power_plus_covariance"], dtype=np.float64)[gmask]
        fmri = np.asarray(roi_npz[f"{sk}_roi_psc_detrended"], dtype=np.float64)
        y = np.asarray(beh_npz[f"{sk}_{target_key}"], dtype=np.float64)
        assert beh_hist.shape[1] == 8 and nuis.shape[1] == 25 and eeg.shape[1] == 285 and fmri.shape[1] == 445
        assert len(y) == len(rid) == len(beh_hist) == len(nuis) == len(eeg) == len(fmri)
        data_by_sub[sub] = {
            target_key: y,
            "run_id": rid,
            "beh": beh_hist,
            "nuis": nuis,
            "eeg": eeg,
            "fmri": fmri,
        }
    return data_by_sub


def evaluate_nc0r_decision_gate(loso_res: dict[str, dict], subs: tuple[str, ...]) -> dict:
    """Evaluate strict NC-0R progression gate on primary LOSO results only.

    Requires BOTH:
      1. N3_fusion < min(B0, N1_eeg, N2_fmri) with R2 gain >= 0.01 OR wins >= 5/7 vs best unimodal.
      2. F3_nuis_fusion < min(B2_nuis, F1_nuis_eeg, F2_nuis_fmri) with R2 gain >= 0.01 OR wins >= 5/7 vs best unimodal.
    """
    b0_mse = loso_res["B0"]["macro_mse"]

    # Criterion 1: neural-only
    n_comps = ("B0", "N1_eeg", "N2_fmri")
    best_n_key = min(n_comps, key=lambda k: loso_res[k]["macro_mse"])
    best_n_mse = loso_res[best_n_key]["macro_mse"]
    n3_mse = loso_res["N3_fusion"]["macro_mse"]
    n_r2_gain = (best_n_mse - n3_mse) / b0_mse
    best_n_unimodal = "N1_eeg" if loso_res["N1_eeg"]["macro_mse"] <= loso_res["N2_fmri"]["macro_mse"] else "N2_fmri"
    n_wins = sum(1 for s in subs if loso_res["N3_fusion"]["per_sub"][s]["mse"] < loso_res[best_n_unimodal]["per_sub"][s]["mse"])
    c1_pass = (n3_mse < best_n_mse) and ((n_r2_gain >= 0.01) or (n_wins >= 5))

    # Criterion 2: nuisance-conditioned
    f_comps = ("B2_nuis", "F1_nuis_eeg", "F2_nuis_fmri")
    best_f_key = min(f_comps, key=lambda k: loso_res[k]["macro_mse"])
    best_f_mse = loso_res[best_f_key]["macro_mse"]
    f3_mse = loso_res["F3_nuis_fusion"]["macro_mse"]
    f_r2_gain = (best_f_mse - f3_mse) / b0_mse
    best_f_unimodal = "F1_nuis_eeg" if loso_res["F1_nuis_eeg"]["macro_mse"] <= loso_res["F2_nuis_fmri"]["macro_mse"] else "F2_nuis_fmri"
    f_wins = sum(1 for s in subs if loso_res["F3_nuis_fusion"]["per_sub"][s]["mse"] < loso_res[best_f_unimodal]["per_sub"][s]["mse"])
    c2_pass = (f3_mse < best_f_mse) and ((f_r2_gain >= 0.01) or (f_wins >= 5))

    return {
        "criterion_1_neural": {
            "best_comparator": best_n_key,
            "best_comparator_mse": best_n_mse,
            "n3_fusion_mse": n3_mse,
            "r2_gain": n_r2_gain,
            "wins_vs_best_unimodal": n_wins,
            "passed": c1_pass,
        },
        "criterion_2_nuis_conditioned": {
            "best_comparator": best_f_key,
            "best_comparator_mse": best_f_mse,
            "f3_nuis_fusion_mse": f3_mse,
            "r2_gain": f_r2_gain,
            "wins_vs_best_unimodal": f_wins,
            "passed": c2_pass,
        },
        "outcome": "PASS" if (c1_pass and c2_pass) else "NEGATIVE",
    }


def independent_primal_replay(
    data_by_sub: dict[str, dict[str, np.ndarray]],
    subs: tuple[str, ...],
    target_key: str,
    loso_res: dict[str, dict],
) -> float:
    """Independently replay all 12 LOSO models using primal linear solves."""
    max_diff = 0.0
    for m, bnames in NC0R_MODELS.items():
        fold_mses = []
        for te_sub in subs:
            tr_subs = [s for s in subs if s != te_sub]
            y_tr = np.concatenate([data_by_sub[s][target_key] for s in tr_subs], axis=0)
            y_te = data_by_sub[te_sub][target_key]
            if not bnames:
                pred = np.full(len(y_te), float(np.mean(y_tr)), dtype=np.float64)
            else:
                lams = loso_res[m]["per_sub"][te_sub]["lambdas"]
                x_trs, x_tes, pens = [], [], []
                for b, lam in zip(bnames, lams):
                    z_tr, z_te = standardize_train_test(
                        np.concatenate([data_by_sub[s][b] for s in tr_subs], axis=0),
                        data_by_sub[te_sub][b],
                    )
                    x_trs.append(z_tr)
                    x_tes.append(z_te)
                    pens.append(np.full(z_tr.shape[1], lam, dtype=np.float64))
                x_tr = np.hstack(x_trs)
                x_te = np.hstack(x_tes)
                pen = np.diag(np.concatenate(pens))
                w = np.linalg.solve(x_tr.T @ x_tr + pen, x_tr.T @ (y_tr - np.mean(y_tr)))
                pred = np.mean(y_tr) + x_te @ w
            mse = float(np.mean((y_te - pred) ** 2))
            max_diff = max(max_diff, abs(mse - loso_res[m]["per_sub"][te_sub]["mse"]))
            fold_mses.append(mse)
        max_diff = max(max_diff, abs(float(np.mean(fold_mses)) - loso_res[m]["macro_mse"]))
    assert max_diff < 1e-10, max_diff
    return max_diff


def _strip_preds(res: dict[str, dict]) -> dict[str, dict]:
    return {k: {kk: vv for kk, vv in v.items() if kk != "preds_by_sub"} for k, v in res.items()}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/ds006040-mm5bo"),
    )
    parser.add_argument(
        "--assets-root",
        type=Path,
        default=Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/natview-mm2a2/mm2f-spatial-assets"),
    )
    parser.add_argument(
        "--schaefer-a4",
        type=Path,
        default=Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/natview-mm2a2/mm2f-work/mm2f_schaefer_to_A4_private.nii.gz"),
    )
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()

    raw_root = args.data_root / "raw"
    derived = args.data_root / "derived"
    cpu_path = derived / "mm5c_cpu_features_private.npz"
    beh_cache_path = derived / "nc0r_beh_targets_v2_private.npz"
    roi_cache_path = derived / "nc0r_roi_psc_detrended_v1_private.npz"

    cpu_sha = sha256_file(cpu_path)

    if beh_cache_path.exists():
        beh_npz = dict(np.load(beh_cache_path, allow_pickle=False))
        if str(beh_npz.get("cache_version", "")) != BEH_CACHE_VERSION or str(beh_npz.get("cpu_npz_sha256", "")) != cpu_sha:
            beh_npz = build_nc0r_beh_cache(raw_root, cpu_path, beh_cache_path)
    else:
        beh_npz = build_nc0r_beh_cache(raw_root, cpu_path, beh_cache_path)

    if roi_cache_path.exists():
        roi_npz = dict(np.load(roi_cache_path, allow_pickle=False))
        if str(roi_npz.get("cache_version", "")) != ROI_CACHE_VERSION or str(roi_npz.get("cpu_npz_sha256", "")) != cpu_sha:
            roi_npz = build_nc0r_roi_cache(raw_root, args.assets_root, args.schaefer_a4, cpu_path, beh_npz, roi_cache_path)
    else:
        roi_npz = build_nc0r_roi_cache(raw_root, args.assets_root, args.schaefer_a4, cpu_path, beh_npz, roi_cache_path)

    if args.prepare_only:
        print("NC-0R-P caches built and verified. Exiting (--prepare-only).")
        return 0

    cpu_npz = dict(np.load(cpu_path, allow_pickle=False))
    out: dict[str, dict] = {
        "provenance": {
            "cpu_npz_sha256": cpu_sha,
            "beh_cache_sha256": sha256_file(beh_cache_path),
            "roi_cache_sha256": sha256_file(roi_cache_path),
            "raw_parity_max_diff": float(roi_npz["raw_parity_max_diff"]),
        },
        "analyses": {},
    }

    for target, cohort_name, subs, run_within in (
        ("vtc_c320", "primary_7", PRIMARY_SUBS, True),
        ("vtc_c320", "sensitivity_8", ALL_SUBS, True),
        ("vtc_c320_fwhm9", "primary_7", PRIMARY_SUBS, False),
        ("vtc_c1120", "primary_7", PRIMARY_SUBS, False),
    ):
        key = f"{target}__{cohort_name}"
        data_by_sub = assemble_nc0r_data(cpu_npz, beh_npz, roi_npz, target)
        loso = evaluate_loso_models(data_by_sub, subs, target, NC0R_MODELS)
        entry: dict[str, dict] = {"loso": _strip_preds(loso)}
        if key == "vtc_c320__primary_7":
            out["primary_gate"] = evaluate_nc0r_decision_gate(loso, subs)
            out["primary_replay_max_diff"] = independent_primal_replay(data_by_sub, subs, target, loso)
        if run_within:
            within = evaluate_within_subject_run_disjoint(data_by_sub, subs, target, NC0R_MODELS, min_train_obs=4, n_inner_folds=3)
            entry["within"] = _strip_preds(within)
        out["analyses"][key] = entry
        print(
            f"[NC-0R] {key} LOSO: "
            + " | ".join(f"{m}={loso[m]['macro_mse']:.5f}({loso[m]['macro_r2']:+.3f})" for m in NC0R_MODELS),
            flush=True,
        )

    print("[NC-0R] Primary gate:", out["primary_gate"])
    print(f"[NC-0R] Primary replay max_diff = {out['primary_replay_max_diff']:.3e}")

    out_json = derived / "nc0r_results_private.json"
    out_json.write_text(json.dumps(out, indent=2))
    print(f"Saved NC-0R results to {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
