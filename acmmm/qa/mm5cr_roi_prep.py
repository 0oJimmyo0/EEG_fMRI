"""MM-5C-R offline %SC + DCT + 6-DOF motion ROI preprocessing for all 32 runs (269 windows)."""

from __future__ import annotations

import argparse
import csv
import gc
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform

from acmmm.qa.nc0_complementarity import ALL_SUBS
from acmmm.qa.nc0r_preprocessing import M_COLS, STARTS, clean_roi_timeseries_psc_detrend, sha256_file


MM5CR_ROI_CACHE_VERSION = "mm5cr_roi_psc_cos_mot_v1"


def build_mm5cr_roi_cache(
    raw_root: Path,
    assets_root: Path,
    schaefer_a4_path: Path,
    cpu_npz_path: Path,
    out_cache_path: Path,
) -> dict[str, np.ndarray]:
    """Build corrected 445-ROI cache for all 32 runs (GRAD + IMGRAD, 269 windows) with raw parity check."""
    cpu_sha = sha256_file(cpu_npz_path)
    cpu_npz = np.load(cpu_npz_path, allow_pickle=False)
    common_roi_mask = np.asarray(cpu_npz["common_roi_mask"], dtype=bool)
    assert int(np.sum(common_roi_mask)) == 445

    ref_t1 = nib.load(str(assets_root / "A4_tpl-MNI152NLin2009cAsym_res-02_desc-brain_T1w.nii.gz"))
    mask_2mm = nib.load(str(assets_root / "A5_tpl-MNI152NLin2009cAsym_res-02_desc-brain_mask.nii.gz")).get_fdata() > 0
    ref_shape = ref_t1.shape[:3]
    ref_aff = ref_t1.affine
    tian = np.rint(nib.load(str(assets_root / "A8_Tian_Subcortex_S3_3T_2009cAsym.nii.gz")).get_fdata()).astype(np.int32)
    schaefer = np.rint(nib.load(str(schaefer_a4_path)).get_fdata()).astype(np.int32)
    assert schaefer.shape == ref_shape

    def resample_to_ref(vol_3d: np.ndarray, src_aff: np.ndarray, order: int = 1) -> np.ndarray:
        mat = np.linalg.inv(src_aff) @ ref_aff
        return affine_transform(
            vol_3d, mat[:3, :3], offset=mat[:3, 3], output_shape=ref_shape, order=order, mode="constant", cval=0.0
        )

    from acmmm.qa.mm4a_diagnostics import extract_motion_40s_features

    arrays: dict[str, np.ndarray] = {
        "cache_version": np.array(MM5CR_ROI_CACHE_VERSION),
        "cpu_npz_sha256": np.array(cpu_sha),
    }
    max_raw_parity_diff = 0.0

    for sub in ALL_SUBS:
        sk = sub.replace("-", "_")
        rid = np.asarray(cpu_npz[f"{sk}_run_id"], dtype=np.int64)
        mot = np.asarray(cpu_npz[f"{sk}_motion_nuisance"], dtype=np.float64)
        cached_raw_roi = np.asarray(cpu_npz[f"{sk}_roi_common_lag0"], dtype=np.float64)

        roi_clean_runs: list[np.ndarray] = []
        roi_raw_runs: list[np.ndarray] = []
        kept_starts_all: list[int] = []

        run_specs = ((0, "GRAD", "run-1"), (1, "GRAD", "run-2"), (2, "IMGRAD", "run-1"), (3, "IMGRAD", "run-2"))
        for r_idx, f_task, rn in run_specs:
            conf_p = raw_root / f"derivatives/{sub}/func/{sub}_task-{f_task}_{rn}_desc-confounds_timeseries.tsv"
            with conf_p.open() as fh:
                rows = list(csv.DictReader(fh, delimiter="\t"))
            par = np.array([[float(r[c]) for c in M_COLS] for r in rows], dtype=np.float64)
            cand_mot = np.stack([extract_motion_40s_features(par[k : k + 20]) for k in STARTS], axis=0)
            sub_mot = mot[rid == r_idx]
            run_kept: list[int] = []
            for row in sub_mot:
                dists = np.linalg.norm(cand_mot - row, axis=1)
                idx = int(np.argmin(dists))
                assert dists[idx] < 1e-5, (sub, f_task, rn, dists[idx])
                run_kept.append(idx)
            assert len(run_kept) == len(set(run_kept)) and run_kept == sorted(run_kept)
            kept_starts_all.extend(run_kept)

            bold_img = nib.load(
                str(raw_root / f"derivatives/{sub}/func/{sub}_task-{f_task}_{rn}_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz")
            )
            bmask_img = nib.load(
                str(raw_root / f"derivatives/{sub}/func/{sub}_task-{f_task}_{rn}_space-MNI152NLin2009cAsym_desc-brain_mask.nii.gz")
            )
            bmask_2mm = resample_to_ref(bmask_img.get_fdata(), bmask_img.affine, order=0) > 0.5
            obs_mask = mask_2mm & bmask_2mm
            src_4d = np.asarray(bold_img.get_fdata(), dtype=np.float32)
            n_tp = src_4d.shape[3]
            assert n_tp == 190, (sub, f_task, rn, n_tp)
            bdata = np.empty((*ref_shape, n_tp), dtype=np.float32)
            for t in range(n_tp):
                bdata[..., t] = resample_to_ref(src_4d[..., t], bold_img.affine, order=1)
            del src_4d

            roi_ts_450 = np.full((450, n_tp), np.nan, dtype=np.float64)
            for idx_p in range(1, 51):
                obs_m = (tian == idx_p) & obs_mask
                if np.any(obs_m):
                    roi_ts_450[idx_p - 1] = bdata[obs_m].mean(axis=0)
            for idx_p in range(1, 401):
                obs_m = (schaefer == idx_p) & obs_mask
                if np.any(obs_m):
                    roi_ts_450[49 + idx_p] = bdata[obs_m].mean(axis=0)
            del bdata
            gc.collect()

            roi_ts = roi_ts_450[common_roi_mask]
            assert np.isfinite(roi_ts).all(), (sub, f_task, rn)
            roi_clean_ts = clean_roi_timeseries_psc_detrend(roi_ts, par, tr_sec=2.0, cutoff_hz=0.008)

            raw_win = np.stack([roi_ts[:, STARTS[wi] : STARTS[wi] + 20].mean(axis=1) for wi in run_kept], axis=0)
            clean_win = np.stack([roi_clean_ts[:, STARTS[wi] : STARTS[wi] + 20].mean(axis=1) for wi in run_kept], axis=0)
            roi_raw_runs.append(raw_win)
            roi_clean_runs.append(clean_win)

        raw_cat = np.concatenate(roi_raw_runs, axis=0)
        parity_diff = float(np.max(np.abs(raw_cat - cached_raw_roi)))
        max_raw_parity_diff = max(max_raw_parity_diff, parity_diff)
        assert parity_diff < 1e-3, (sub, parity_diff)
        arrays[f"{sk}_roi_psc_detrended"] = np.concatenate(roi_clean_runs, axis=0).astype(np.float64)
        arrays[f"{sk}_kept_start_idx"] = np.array(kept_starts_all, dtype=np.int64)
        print(f"[MM-5C-R ROI] {sub}: windows={len(raw_cat)}, raw_parity_max_diff={parity_diff:.3e}", flush=True)

    arrays["raw_parity_max_diff"] = np.array(max_raw_parity_diff, dtype=np.float64)
    np.savez(out_cache_path, **arrays)
    return arrays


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
    args = parser.parse_args()
    build_mm5cr_roi_cache(
        raw_root=args.data_root / "raw",
        assets_root=args.assets_root,
        schaefer_a4_path=args.schaefer_a4,
        cpu_npz_path=args.data_root / "derived/mm5c_cpu_features_private.npz",
        out_cache_path=args.data_root / "derived/mm5cr_roi_psc_detrended_v1_private.npz",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
