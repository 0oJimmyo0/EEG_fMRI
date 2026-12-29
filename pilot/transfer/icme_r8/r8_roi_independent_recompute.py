"""ICME-R8 independent ROI extraction recomputation from saved aligned private BOLD and DiFuMo maps (direct least squares)."""
from __future__ import annotations
import hashlib, json, os, pathlib, time
import numpy as np
import nibabel as nib

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ["ICME_R8_PRIVATE_ROOT"])
ATLAS = WT.parent / "runs/p4-external-validation/assets/difumo/difumo_atlases/64/2mm/maps.nii.gz"


def main():
    t0 = time.time()
    maps = nib.load(str(ATLAS)); M4 = maps.get_fdata(dtype=np.float64)
    mask_full = np.any(np.abs(M4) > 1e-6, axis=3)
    idx = np.where(mask_full); bbox = [(int(a.min()), int(a.max())) for a in idx]
    x0, x1 = bbox[0]; y0, y1 = bbox[1]; z0, z1 = bbox[2]
    M4_crop = M4[x0:x1+1, y0:y1+1, z0:z1+1, :]; mask = mask_full[x0:x1+1, y0:y1+1, z0:z1+1]
    Mmask = M4_crop[mask].reshape(-1, 64)
    pinv = np.linalg.pinv(Mmask)  # 64 x n_mask, independent direct least-squares decoder
    results = {"ds002739": {}, "ds005795": {}}
    # ds002739 runs
    ds_root = PRIV / "outputs/registration/ds002739"
    for pub in ("ds002739_pilot_A", "ds002739_pilot_B", "ds002739_pilot_C"):
        for run in ("01", "02"):
            key = f"{pub}_run-{run}"
            rdir = ds_root / pub
            tfile = rdir / f"run-{run}_difumo64_targets_private.npy"
            if not tfile.exists():
                results["ds002739"][key] = {"status": "not_generated", "reason": "registration QC did not pass"}
                continue
            aligned = rdir / f"run-{run}_bold_mni_difumo64_crop_private.npy"
            arr = np.load(str(aligned), mmap_mode="r")
            Y = np.asarray(arr[mask], dtype=np.float64)  # n_mask x T
            X = (pinv @ Y).T
            saved = np.load(str(tfile)).astype(np.float64)
            max_abs = float(np.max(np.abs(X - saved)))
            rel = float(np.linalg.norm(X - saved) / max(1e-12, np.linalg.norm(X)))
            abs_tol = 1e-3 * max(1.0, float(np.max(np.abs(saved))))
            results["ds002739"][key] = {"status": "verified" if max_abs <= abs_tol and rel <= 1e-4 else "mismatch",
                                        "saved_shape": list(saved.shape), "recomputed_shape": list(X.shape),
                                        "finite_saved": bool(np.isfinite(saved).all()), "finite_recomputed": bool(np.isfinite(X).all()),
                                        "max_abs_diff": max_abs, "relative_frobenius_diff": rel, "scale_aware_abs_tolerance": abs_tol,
                                        "saved_sha256": hashlib.sha256(np.ascontiguousarray(saved).tobytes()).hexdigest(),
                                        "method": "pinv(Mmask_crop) @ Y_mask direct least squares on exact union-mask bbox crop; NiftiMapsMasker contract allow_overlap=True, standardize=False, detrend=False"}
    # MULTI pilots
    mc_root = PRIV / "outputs/registration/ds005795"
    for pub in ("multiclarid_pilot_A", "multiclarid_pilot_B", "multiclarid_pilot_C"):
        rdir = mc_root / pub
        tfile = rdir / "difumo64_targets_private.npy"
        if not tfile.exists():
            results["ds005795"][pub] = {"status": "not_generated", "reason": "registration QC did not pass"}
            continue
        aligned = rdir / "bold_mni_difumo64_crop_private.npy"
        arr = np.load(str(aligned), mmap_mode="r")
        Y = np.asarray(arr[mask], dtype=np.float64)  # n_mask x T
        X = (pinv @ Y).T
        saved = np.load(str(tfile)).astype(np.float64)
        max_abs = float(np.max(np.abs(X - saved)))
        rel = float(np.linalg.norm(X - saved) / max(1e-12, np.linalg.norm(X)))
        abs_tol = 1e-3 * max(1.0, float(np.max(np.abs(saved))))
        results["ds005795"][pub] = {"status": "verified" if max_abs <= abs_tol and rel <= 1e-4 else "mismatch",
                                    "saved_shape": list(saved.shape), "recomputed_shape": list(X.shape),
                                    "finite_saved": bool(np.isfinite(saved).all()), "finite_recomputed": bool(np.isfinite(X).all()),
                                    "max_abs_diff": max_abs, "relative_frobenius_diff": rel, "scale_aware_abs_tolerance": abs_tol,
                                    "saved_sha256": hashlib.sha256(np.ascontiguousarray(saved).tobytes()).hexdigest(),
                                    "method": "pinv(Mmask_crop) @ Y_mask direct least squares on exact union-mask bbox crop; NiftiMapsMasker contract allow_overlap=True, standardize=False, detrend=False"}
    out = {"schema": "icme-r8-roi-independent-recompute-v1", "atlas_sha256": hashlib.sha256(ATLAS.read_bytes()).hexdigest(),
           "union_mask_voxels": int(mask.sum()), "crop_bbox": bbox, "results": results, "runtime_wall_seconds": time.time() - t0}
    (HERE / "R8_ROI_INDEPENDENT_RECOMPUTE.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    (PRIV / "outputs/R8_ROI_INDEPENDENT_RECOMPUTE.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    allv = [v for ds in results.values() for v in ds.values()]
    print(json.dumps({"decision": "R8_ROI_RECOMPUTE_COMPLETE", "n_verified": sum(1 for v in allv if v["status"] == "verified"),
                      "n_total": len(allv), "statuses": {k: v["status"] for ds in results.values() for k, v in ds.items()}, "wall_seconds": time.time() - t0}))


if __name__ == "__main__":
    main()
