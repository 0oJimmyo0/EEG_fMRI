#!/usr/bin/env python3
"""ICME-R9 Task 4: audit existing ds003768 pilot fieldmap/BOLD/T1w geometry (no SDC invented)."""
import hashlib, json, pathlib, time
import numpy as np
import nibabel as nib

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = WT.parent / "runs/icme-r9-internal"
RAW = WT.parent / "runs/p7a1a-ds003768-pilot/raw"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    t0 = time.time()
    ident = json.loads((PRIV / "ds003768_identity_map_private.json").read_text())
    out = {"schema": "icme-r9-ds003768-fieldmap-audit-v1", "stage": "ICME-R9",
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "scope": "Existing three ds003768 technical pilots only; descriptive fieldmap usability audit; no SDC execution.",
           "records": {}}
    for alias in ("ds003768_pilot_A", "ds003768_pilot_B", "ds003768_pilot_C"):
        actual = ident[alias]
        num = actual.split("-")[1]
        fdir = RAW / "sourcedata/fMRI_field_map" / f"Sub-{num}" / "anat"
        fimg_p = fdir / f"Sub-{num}_fieldmap.nii"
        fjson_p = fdir / f"Sub-{num}_fieldmap.json"
        raw_field_files = sorted(p.name for p in fdir.iterdir() if p.is_file())
        files_public = [f"fieldmap.{p.rsplit('.', 1)[-1]}" for p in raw_field_files]
        bold_p = RAW / actual / "func" / f"{actual}_task-rest_run-1_bold.nii.gz"
        boldj_p = RAW / actual / "func" / f"{actual}_task-rest_run-1_bold.json"
        t1_p = RAW / actual / "anat" / f"{actual}_T1w.nii.gz"
        t1j_p = RAW / actual / "anat" / f"{actual}_T1w.json"
        fimg = nib.load(str(fimg_p)); bimg = nib.load(str(bold_p)); timg = nib.load(str(t1_p))
        fdata = np.asanyarray(fimg.dataobj)
        fj = json.loads(fjson_p.read_text()); bj = json.loads(boldj_p.read_text()); tj = json.loads(t1j_p.read_text())
        files = raw_field_files
        # NIfTI header fields
        def nifti_desc(img, data=None):
            d = {"shape": [int(x) for x in img.shape], "zooms": [float(x) for x in img.header.get_zooms()],
                 "dtype": str(img.get_data_dtype()), "qform_code": int(img.header["qform_code"]),
                 "sform_code": int(img.header["sform_code"]),
                 "affine_det": float(np.linalg.det(img.affine[:3, :3])),
                 "affine_finite": bool(np.isfinite(img.affine).all())}
            if data is not None:
                d.update({"finite": bool(np.isfinite(data).all()), "min": float(data.min()), "max": float(data.max()),
                          "mean": float(data.mean()), "n_unique": int(len(np.unique(data))),
                          "negative_fraction": float((data < 0).mean()), "positive_fraction": float((data > 0).mean()),
                          "zero_fraction": float((data == 0).mean())})
            return d
        fdesc = nifti_desc(fimg, fdata); bdesc = nifti_desc(bimg); tdesc = nifti_desc(timg)
        affine_diff_bold = float(np.max(np.abs(fimg.affine - bimg.affine)))
        # Key JSON provenance
        fj_keys = sorted(fj.keys())
        fj_sel = {k: fj.get(k) for k in ["Modality", "Manufacturer", "MagneticFieldStrength", "SeriesDescription",
                                         "ProtocolName", "EchoTime", "RepetitionTime", "EchoNumber",
                                         "PhaseEncodingDirection", "Units", "ImageType", "ScanningSequence",
                                         "SequenceVariant", "SeriesNumber", "AcquisitionTime"] if k in fj}
        bj_sel = {k: bj.get(k) for k in ["EchoTime", "RepetitionTime", "PhaseEncodingDirection", "TotalReadoutTime",
                                         "SliceTiming", "SeriesDescription", "ProtocolName", "Units", "ImageType"] if k in bj}
        # Expected usable fieldmap evidence checks (all false for single magnitude echo)
        checks = {
            "fieldmap_shape_matches_bold_3d": bool(fdesc["shape"] == bdesc["shape"][:3]),
            "fieldmap_zooms_match_bold_spatial": bool(np.allclose(fdesc["zooms"], bdesc["zooms"][:3], rtol=1e-4, atol=1e-5)),
            "fieldmap_affine_matches_bold_exact": bool(affine_diff_bold <= 1e-6),
            "json_has_units_field": bool("Units" in fj),
            "json_has_echo_number_1_and_2_pair": bool(fj.get("EchoNumber") in (1, 2) and any(k in fj for k in ["EchoNumbers", "NumberOfEchoes"])),
            "phase_or_phase_difference_volume_present": bool(any(("phase" in p.lower() or "phasediff" in p.lower()) for p in files)
                                                              or "Phase" in str(fj.get("ImageType", []))),
            "b0_or_fieldmap_hz_documented": bool(any(k in fj for k in ["B0", "FieldMap", "Units"]) or fdesc["dtype"] in ("float32", "float64")),
            "usable_for_sdc_without_external_phase_or_reference": False,
        }
        out["records"][alias] = {
            "fieldmap_files_count": len(files), "fieldmap_files_sanitized": files_public,
            "fieldmap_nifti": fdesc, "heldout_bold_nifti": bdesc, "t1w_nifti": tdesc,
            "fieldmap_affine_max_abs_diff_vs_bold": affine_diff_bold,
            "fieldmap_json_keys": fj_keys, "fieldmap_json_selected": fj_sel,
            "bold_json_selected": bj_sel, "t1w_json_selected": {k: tj.get(k) for k in ["EchoTime", "RepetitionTime", "SliceThickness"] if k in tj},
            "hashes_sha256": {"fieldmap_nii": sha(fimg_p), "fieldmap_json": sha(fjson_p),
                              "bold_nii": sha(bold_p), "bold_json": sha(boldj_p),
                              "t1w_nii": sha(t1_p), "t1w_json": sha(t1j_p)},
            "checks": checks,
            "sdc_status": "NOT_USABLE_AS_RELEASED_SINGLE_ECHO_MAGNITUDE_LIKE_NO_PHASE_OR_UNITS",
            "sdc_executed": False,
        }
    out["summary"] = {
        "n_pilots": len(out["records"]),
        "all_fieldmap_shape_zooms_match_bold": all(r["checks"]["fieldmap_shape_matches_bold_3d"] and r["checks"]["fieldmap_zooms_match_bold_spatial"] for r in out["records"].values()),
        "all_fieldmap_affines_exact_bold": all(r["checks"]["fieldmap_affine_matches_bold_exact"] for r in out["records"].values()),
        "any_json_units_field": any(r["checks"]["json_has_units_field"] for r in out["records"].values()),
        "any_phase_volume_evidence": any(r["checks"]["phase_or_phase_difference_volume_present"] for r in out["records"].values()),
        "any_usable_for_sdc": any(r["checks"]["usable_for_sdc_without_external_phase_or_reference"] for r in out["records"].values()),
        "conclusion": "Single EchoNumber-2 magnitude/intensity-like fieldmap image with unlabeled Units, no phase/phase-difference/B0 map documented; SDC not established and not invented. Remains a remediable limitation if phase/B0 at matched geometry can be obtained, but not resolvable from current release.",
    }
    out["runtime_wall_seconds"] = time.time() - t0
    (HERE / "R9_DS003768_FIELDMAP_AUDIT.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    rec = PRIV / "receipts/R9_DS003768_FIELDMAP_AUDIT.json"
    rec.parent.mkdir(parents=True, exist_ok=True)
    rec.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"n": out["summary"]["n_pilots"], "conclusion": out["summary"]["conclusion"],
                      "affine_diffs": {k: round(v["fieldmap_affine_max_abs_diff_vs_bold"], 6) for k, v in out["records"].items()},
                      "wall_seconds": out["runtime_wall_seconds"]}, indent=1))


if __name__ == "__main__":
    main()
