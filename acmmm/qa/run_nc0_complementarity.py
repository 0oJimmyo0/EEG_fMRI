"""Execute NC-0 functional complementarity feasibility on ds006040 GRADON runs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import mne
import numpy as np

from acmmm.qa.mm4a_diagnostics import extract_motion_40s_features
from acmmm.qa.mm5a_token_contract import cbramod_temporal_readout, swift_temporal_readout
from acmmm.qa.nc0_complementarity import (
    ALL_SUBS,
    PRIMARY_SUBS,
    compute_run_trial_vtc,
    evaluate_loso_models,
    evaluate_within_subject_run_disjoint,
    parse_gradcpt_beh_tsv,
    summarize_window_behavior,
)


STARTS: tuple[int, ...] = (5, 25, 45, 65, 85, 105, 125, 145, 165)
M_COLS: tuple[str, ...] = ("trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z")


def build_behavioral_cache(
    raw_root: Path,
    cpu_npz_path: Path,
    out_cache_path: Path,
) -> dict[str, np.ndarray]:
    """Extract and align GRADON window-level behavioral endpoints to mm5c_cpu_features_private.npz."""
    cpu_npz = np.load(cpu_npz_path, allow_pickle=False)
    arrays: dict[str, np.ndarray] = {}

    for sub in ALL_SUBS:
        sk = sub.replace("-", "_")
        rid = np.asarray(cpu_npz[f"{sk}_run_id"], dtype=np.int64)
        grad_mask = (rid == 0) | (rid == 1)
        mot = np.asarray(cpu_npz[f"{sk}_motion_nuisance"], dtype=np.float64)[grad_mask]
        rid_grad = rid[grad_mask]

        kept_start_idx: list[int] = []
        vtc_list: list[float] = []
        hit_list: list[float] = []
        lsd_list: list[float] = []
        ntrials_list: list[float] = []
        ngovalid_list: list[float] = []

        for r_idx, rn in ((0, "run-1"), (1, "run-2")):
            conf_p = raw_root / f"derivatives/{sub}/func/{sub}_task-GRAD_{rn}_desc-confounds_timeseries.tsv"
            with conf_p.open() as fh:
                rows = list(csv.DictReader(fh, delimiter="\t"))
            par = np.array([[float(r[c]) for c in M_COLS] for r in rows], dtype=np.float64)
            cand_mot = np.stack([extract_motion_40s_features(par[k : k + 20]) for k in STARTS], axis=0)
            sub_mot = mot[rid_grad == r_idx]
            run_kept = []
            for row in sub_mot:
                dists = np.linalg.norm(cand_mot - row, axis=1)
                idx = int(np.argmin(dists))
                assert dists[idx] < 1e-5, (sub, rn, dists[idx])
                run_kept.append(idx)

            eeg_p = raw_root / f"derivatives/{sub}/eeg/{sub}_task-GRADON_{rn}_desc-anc0qrsrm_eeg.set"
            raw = mne.io.read_raw_eeglab(str(eeg_p), preload=False, verbose=False)
            trs = np.array([float(a["onset"]) for a in raw.annotations if str(a["description"]).strip() == "TR"])
            s245 = np.array([float(a["onset"]) for a in raw.annotations if str(a["description"]).strip() == "S245"])
            if len(s245) == 449:
                gap_idx = int(np.where(np.diff(s245) > 1.0)[0][0])
                s245 = np.insert(s245, gap_idx + 1, s245[gap_idx] + float(np.median(np.diff(s245))))
            assert len(s245) == 450, (sub, rn, len(s245))

            tsv_p = raw_root / f"derivatives/{sub}/beh/{sub}_task-GRADON_{rn}_beh.tsv"
            trial_img, assigned_rt = parse_gradcpt_beh_tsv(tsv_p)
            vtc_trials = compute_run_trial_vtc(trial_img, assigned_rt)

            for wi in run_kept:
                k = STARTS[wi]
                stats = summarize_window_behavior(s245, trs[k], trs[k + 20], trial_img, assigned_rt, vtc_trials)
                kept_start_idx.append(wi)
                vtc_list.append(stats["vtc_mean"])
                hit_list.append(stats["go_hit_rate"])
                lsd_list.append(stats["log_sd_rt"])
                ntrials_list.append(stats["n_trials"])
                ngovalid_list.append(stats["n_go_valid"])

        arrays[f"{sk}_grad_mask"] = grad_mask
        arrays[f"{sk}_run_id"] = rid_grad
        arrays[f"{sk}_kept_start_idx"] = np.array(kept_start_idx, dtype=np.int64)
        arrays[f"{sk}_vtc_mean"] = np.array(vtc_list, dtype=np.float64)
        arrays[f"{sk}_go_hit_rate"] = np.array(hit_list, dtype=np.float64)
        arrays[f"{sk}_log_sd_rt"] = np.array(lsd_list, dtype=np.float64)
        arrays[f"{sk}_n_trials"] = np.array(ntrials_list, dtype=np.float64)
        arrays[f"{sk}_n_go_valid"] = np.array(ngovalid_list, dtype=np.float64)

    np.savez(out_cache_path, **arrays)
    return arrays


def assemble_subject_data(
    cpu_npz: dict[str, np.ndarray],
    beh_npz: dict[str, np.ndarray],
    target_name: str,
    gpu_npz: dict[str, np.ndarray] | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Assemble nested feature blocks for all 8 subjects on GRADON windows."""
    common_roi = np.asarray(cpu_npz["common_roi_mask"], dtype=bool)
    data_by_sub: dict[str, dict[str, np.ndarray]] = {}

    for sub in ALL_SUBS:
        sk = sub.replace("-", "_")
        gmask = np.asarray(beh_npz[f"{sk}_grad_mask"], dtype=bool)
        rid = np.asarray(beh_npz[f"{sk}_run_id"], dtype=np.int64)
        sidx = np.asarray(beh_npz[f"{sk}_kept_start_idx"], dtype=np.int64)
        y = np.asarray(beh_npz[f"{sk}_{target_name}"], dtype=np.float64)
        ntrials = np.asarray(beh_npz[f"{sk}_n_trials"], dtype=np.float64)

        # Build M1 behavioral history + run/timing block (no future leakage)
        has_prev = np.zeros(len(y), dtype=np.float64)
        prev_y = np.zeros(len(y), dtype=np.float64)
        pos_map = {(int(rid[i]), int(sidx[i])): i for i in range(len(y))}
        for i in range(len(y)):
            prev_key = (int(rid[i]), int(sidx[i]) - 1)
            if prev_key in pos_map:
                has_prev[i] = 1.0
                prev_y[i] = y[pos_map[prev_key]]

        m1_hist = np.column_stack([
            has_prev,
            prev_y,
            sidx.astype(np.float64) / 8.0,
            rid.astype(np.float64),
            ntrials / 50.0,
        ])
        m2_nuis = np.hstack([
            np.asarray(cpu_npz[f"{sk}_motion_nuisance"], dtype=np.float64)[gmask],
            np.asarray(cpu_npz[f"{sk}_ecg_nuisance"], dtype=np.float64)[gmask],
        ])
        eeg_conv = np.asarray(cpu_npz[f"{sk}_log_band_power_plus_covariance"], dtype=np.float64)[gmask]
        fmri_roi = np.asarray(cpu_npz[f"{sk}_roi450_lag0"], dtype=np.float64)[gmask][:, common_roi]

        sub_dict: dict[str, np.ndarray] = {
            target_name: y,
            "run_id": rid,
            "M1_hist": m1_hist,
            "M2_nuis": m2_nuis,
            "EEG_conv": eeg_conv,
            "fMRI_roi": fmri_roi,
        }
        if gpu_npz is not None:
            sub_dict["CB_enc"] = cbramod_temporal_readout(gpu_npz[f"{sk}_cb_pre_enc"][gmask], "global_avg").astype(np.float64)
            sub_dict["CB_proj"] = cbramod_temporal_readout(gpu_npz[f"{sk}_cb_pre_proj"][gmask], "global_avg").astype(np.float64)
            sub_dict["CB_rand"] = cbramod_temporal_readout(gpu_npz[f"{sk}_cb_rand_enc"][gmask], "global_avg").astype(np.float64)
            sub_dict["SW_pre"] = swift_temporal_readout(gpu_npz[f"{sk}_sw_pre"][gmask], "global_avg").astype(np.float64)
            sub_dict["SW_rand"] = swift_temporal_readout(gpu_npz[f"{sk}_sw_rand"][gmask], "global_avg").astype(np.float64)
        data_by_sub[sub] = sub_dict
    return data_by_sub


def check_progression_gate(loso_res: dict[str, dict], subs: tuple[str, ...]) -> tuple[bool, dict]:
    """Check frozen progression gate: M5 beats M2, M3, M4 on LOSO macro MSE."""
    m2 = loso_res["M2"]["macro_mse"]
    m3 = loso_res["M3"]["macro_mse"]
    m4 = loso_res["M4"]["macro_mse"]
    m5 = loso_res["M5"]["macro_mse"]
    m0 = loso_res["M0"]["macro_mse"]
    best_prev = min(m2, m3, m4)
    r2_gain = (best_prev - m5) / m0
    best_single_mod = "M3" if m3 <= m4 else "M4"
    wins_vs_best_mod = sum(
        1 for s in subs if loso_res["M5"]["per_sub"][s]["mse"] < loso_res[best_single_mod]["per_sub"][s]["mse"]
    )
    passed = (m5 < best_prev) and ((r2_gain >= 0.01) or (wins_vs_best_mod >= 5))
    return passed, {
        "best_prev_mse": best_prev,
        "m5_mse": m5,
        "r2_gain_over_best_prev": r2_gain,
        "wins_vs_best_single_mod": wins_vs_best_mod,
        "n_subs": len(subs),
        "passed": passed,
    }


def _strip_preds(res: dict[str, dict]) -> dict[str, dict]:
    out = {}
    for k, v in res.items():
        out[k] = {kk: vv for kk, vv in v.items() if kk != "preds_by_sub"}
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/ds006040-mm5bo"),
    )
    args = parser.parse_args()

    raw_root = args.data_root / "raw"
    derived = args.data_root / "derived"
    cpu_path = derived / "mm5c_cpu_features_private.npz"
    beh_cache_path = derived / "nc0_beh_targets_private.npz"

    if beh_cache_path.exists():
        beh_npz = dict(np.load(beh_cache_path, allow_pickle=False))
    else:
        beh_npz = build_behavioral_cache(raw_root, cpu_path, beh_cache_path)

    cpu_npz = dict(np.load(cpu_path, allow_pickle=False))
    task_c_models = {
        "M0": [],
        "M1": ["M1_hist"],
        "M2": ["M1_hist", "M2_nuis"],
        "M3": ["M1_hist", "M2_nuis", "EEG_conv"],
        "M4": ["M1_hist", "M2_nuis", "fMRI_roi"],
        "M5": ["M1_hist", "M2_nuis", "EEG_conv", "fMRI_roi"],
    }

    report: dict[str, dict] = {"task_c": {}, "gates": {}}
    any_gate_passed = False

    for target in ("vtc_mean", "go_hit_rate", "log_sd_rt"):
        data_by_sub = assemble_subject_data(cpu_npz, beh_npz, target_name=target)
        for cohort_name, subs in (("primary_7", PRIMARY_SUBS), ("sensitivity_8", ALL_SUBS)):
            key = f"{target}__{cohort_name}"
            loso = evaluate_loso_models(data_by_sub, subs, target, task_c_models)
            within = evaluate_within_subject_run_disjoint(data_by_sub, subs, target, task_c_models)
            gate_ok, gate_info = check_progression_gate(loso, subs)
            if target == "vtc_mean" and cohort_name == "primary_7":
                primary_gate_ok = gate_ok
            if gate_ok:
                any_gate_passed = True
            report["task_c"][key] = {
                "loso": _strip_preds(loso),
                "within": _strip_preds(within),
            }
            report["gates"][key] = gate_info
            print(
                f"[Task C] {key}: "
                + " | ".join(
                    f"{m}: MSE={loso[m]['macro_mse']:.5f} R2={loso[m]['macro_r2']:+.3f}"
                    for m in task_c_models
                )
                + f" | gate={gate_ok}"
            )

    if any_gate_passed:
        gpu_npz = dict(np.load(derived / "mm5c_gpu_native_tokens_private.npz", allow_pickle=False))
        data_d = assemble_subject_data(cpu_npz, beh_npz, target_name="vtc_mean", gpu_npz=gpu_npz)
        task_d_models = {
            "M0": [],
            "M1": ["M1_hist"],
            "M2": ["M1_hist", "M2_nuis"],
            "D_CB_enc": ["M1_hist", "M2_nuis", "CB_enc"],
            "D_CB_proj": ["M1_hist", "M2_nuis", "CB_proj"],
            "D_CB_rand": ["M1_hist", "M2_nuis", "CB_rand"],
            "D_SW_pre": ["M1_hist", "M2_nuis", "SW_pre"],
            "D_SW_rand": ["M1_hist", "M2_nuis", "SW_rand"],
            "D_CBenc_SWpre": ["M1_hist", "M2_nuis", "CB_enc", "SW_pre"],
        }
        loso_d = evaluate_loso_models(data_d, PRIMARY_SUBS, "vtc_mean", task_d_models)
        within_d = evaluate_within_subject_run_disjoint(data_d, PRIMARY_SUBS, "vtc_mean", task_d_models)
        report["task_d"] = {
            "vtc_mean__primary_7": {
                "loso": _strip_preds(loso_d),
                "within": _strip_preds(within_d),
            }
        }
        print("[Task D] Triggered! Summary:", {m: loso_d[m]["macro_mse"] for m in task_d_models})
    else:
        report["task_d"] = {"status": "SKIPPED_BY_PROGRESSION_GATE"}
        print("[Task D] Skipped: Task C did not pass the frozen progression gate.")

    out_json = derived / "nc0_results_private.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"Saved NC-0 results to {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
