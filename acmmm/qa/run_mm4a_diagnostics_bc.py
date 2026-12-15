"""Execute MM-4A Diagnostics B (factorial attribution) and C (CBraMod encoder vs proj_out)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.qa.mm3a_readouts import pool_roi_windows
from acmmm.qa.mm4a_diagnostics import loso_bidirectional_retrieval, loso_cka_summary


ROLES = ("sub-01", "sub-02", "sub-04")


def run_diagnostics_bc(
    *,
    eeg_cache_path: Path,
    gpu_cache_path: Path,
    derived_root: Path,
    output_path: Path,
) -> dict[str, Any]:
    eeg_npz = np.load(eeg_cache_path, allow_pickle=False)
    gpu_npz = np.load(gpu_cache_path, allow_pickle=False)
    starts = tuple(int(x) for x in eeg_npz["candidate_starts"].tolist())
    assert tuple(int(x) for x in gpu_npz["candidate_starts"].tolist()) == starts

    # Load fMRI representations (ROI-450, SwiFT pretrained, SwiFT random) for lag0 and lag4s
    fmri_reps: dict[str, dict[str, dict[str, np.ndarray]]] = {"lag0": {}, "lag4s": {}}
    for lag_name, offset in (("lag0", 0), ("lag4s", 2)):
        for f_name in ("ROI-450", "SwiFT_pretrained", "SwiFT_random"):
            fmri_reps[lag_name][f_name] = {}
        for role in ROLES:
            prefix = role.replace("-", "_")
            roi_ts = np.asarray(np.load(derived_root / role / f"{role}_roi450_private.npz", allow_pickle=False)["roi"], dtype=np.float64)
            fmri_reps[lag_name]["ROI-450"][role] = pool_roi_windows(roi_ts, [k + offset for k in starts], frame_count=20).astype(np.float64)
            fmri_reps[lag_name]["SwiFT_pretrained"][role] = np.asarray(gpu_npz[f"{prefix}_swift_pretrained_{lag_name}"], dtype=np.float64)
            fmri_reps[lag_name]["SwiFT_random"][role] = np.asarray(gpu_npz[f"{prefix}_swift_random_{lag_name}"], dtype=np.float64)

    # Load EEG representations (Conventional, CBraMod enc/proj pretrained/random, centered & two_context)
    eeg_reps: dict[str, dict[str, np.ndarray]] = {}
    eeg_names = (
        "Conv_bp_cov",
        "CB_pretrained_enc_centered",
        "CB_pretrained_proj_centered",
        "CB_random_enc_centered",
        "CB_random_proj_centered",
        "CB_pretrained_enc_two_context",
        "CB_pretrained_proj_two_context",
        "CB_random_enc_two_context",
        "CB_random_proj_two_context",
    )
    key_map = {
        "Conv_bp_cov": "log_band_power_plus_covariance",
        "CB_pretrained_enc_centered": "cb_pretrained_enc_centered",
        "CB_pretrained_proj_centered": "cb_pretrained_proj_centered",
        "CB_random_enc_centered": "cb_random_enc_centered",
        "CB_random_proj_centered": "cb_random_proj_centered",
        "CB_pretrained_enc_two_context": "cb_pretrained_enc_two_context",
        "CB_pretrained_proj_two_context": "cb_pretrained_proj_two_context",
        "CB_random_enc_two_context": "cb_random_enc_two_context",
        "CB_random_proj_two_context": "cb_random_proj_two_context",
    }
    for ename in eeg_names:
        eeg_reps[ename] = {}
        for role in ROLES:
            prefix = role.replace("-", "_")
            src = eeg_npz if ename == "Conv_bp_cov" else gpu_npz
            eeg_reps[ename][role] = np.asarray(src[f"{prefix}_{key_map[ename]}"], dtype=np.float64)

    factorial_rows = []
    geometry_rows = []
    for lag_name in ("lag0", "lag4s"):
        for f_name, f_dict in fmri_reps[lag_name].items():
            for e_name, e_dict in eeg_reps.items():
                cka = loso_cka_summary(e_dict, f_dict)
                geometry_rows.append({"lag": lag_name, "eeg_feature": e_name, "fmri_feature": f_name, **cka})
                for method in ("ridge", "rrr4", "cca4"):
                    ret = loso_bidirectional_retrieval(e_dict, f_dict, method=method)
                    factorial_rows.append({"lag": lag_name, "eeg_feature": e_name, "fmri_feature": f_name, **ret})

    result = {
        "schema": "acmmm-mm4a-diagnostics-bc-v1",
        "roles": list(ROLES),
        "K": len(starts),
        "eeg_cache_sha256": hashlib.sha256(eeg_cache_path.read_bytes()).hexdigest(),
        "gpu_cache_sha256": hashlib.sha256(gpu_cache_path.read_bytes()).hexdigest(),
        "geometry": geometry_rows,
        "retrieval": factorial_rows,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eeg-cache", required=True, type=Path)
    parser.add_argument("--gpu-cache", required=True, type=Path)
    parser.add_argument("--derived-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run_diagnostics_bc(
        eeg_cache_path=args.eeg_cache,
        gpu_cache_path=args.gpu_cache,
        derived_root=args.derived_root,
        output_path=args.output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
