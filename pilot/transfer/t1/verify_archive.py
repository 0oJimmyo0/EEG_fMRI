"""Independent NumPy/SciPy replay of T1 fold prediction archives.

No runner summary function is imported here. This verifier recomputes complete
scan metrics, fold-normalization, exact coverage, participant aggregation, and
the prespecified screening contrasts from lossless private archives.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt


def _target_q(y: np.ndarray, cutoff: float) -> np.ndarray:
    if cutoff == 0:
        return np.asarray(y, dtype=np.float64).copy()
    fs = 1 / 2.1
    b, a = butter(5, cutoff / (fs / 2), btype="low", analog=False, output="ba")
    return filtfilt(b, a, np.asarray(y, dtype=np.float64), axis=0,
                    padtype="odd", padlen=None, method="pad")


def _metrics(prediction: np.ndarray, target: np.ndarray, mean: np.ndarray,
             variance: np.ndarray) -> dict[str, float]:
    p = np.asarray(prediction, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    mu = np.asarray(mean, dtype=np.float64)
    var = np.asarray(variance, dtype=np.float64)
    if p.shape != y.shape or p.ndim != 2 or p.shape[1] != 64:
        raise ValueError("independent replay prediction/target dimensions invalid")
    if mu.shape != (64,) or var.shape != (64,) or np.any(~np.isfinite(var)) or np.any(var <= 1e-12):
        raise ValueError("independent replay normalization invalid")
    residual = y - p
    mse_roi = np.mean(residual * residual, axis=0)
    eval_mean = np.mean(y, axis=0)
    eval_ss = np.sum((y - eval_mean) ** 2, axis=0)
    train_ss = np.sum((y - mu) ** 2, axis=0)
    if np.any(eval_ss <= 1e-12) or np.any(train_ss <= 1e-12):
        raise ValueError("independent replay R2 denominator invalid")
    pc = p - p.mean(axis=0)
    yc = y - eval_mean
    den = np.sqrt(np.sum(pc * pc, axis=0) * eval_ss)
    corr = np.divide(np.sum(pc * yc, axis=0), den,
                     out=np.zeros(64, dtype=np.float64), where=den > 1e-12)
    frequencies = np.fft.rfftfreq(len(residual), d=2.1)
    power = np.abs(np.fft.rfft(residual, axis=0)) ** 2 / len(residual)
    spectral = {}
    bands = ((0.0, 0.05, "0_00_0_05"), (0.05, 0.10, "0_05_0_10"),
             (0.10, 0.15, "0_10_0_15"), (0.15, 1 / 4.2 + 1e-12, "0_15_nyquist"))
    for low, high, name in bands:
        mask = (frequencies >= low) & (frequencies < high)
        spectral[f"residual_spectral_energy_{name}"] = float(power[mask].sum(axis=0).mean())
    return {
        "mse": float(mse_roi.mean()),
        "roi_mse": mse_roi,
        "normalized_mse": float(np.mean(mse_roi / var)),
        "rmse": float(np.sqrt(mse_roi.mean())),
        "pearson_r": float(corr.mean()),
        "r2_evaluation_mean": float(np.mean(1 - np.sum(residual * residual, axis=0) / eval_ss)),
        "r2_training_mean": float(np.mean(1 - np.sum(residual * residual, axis=0) / train_ss)),
        "target_variance": float(np.var(y, axis=0).mean()),
        "residual_variance": float(np.var(residual, axis=0).mean()),
        "prediction_variance": float(np.var(p, axis=0).mean()),
        "bias": float(np.mean(p - y)),
        **spectral,
    }


def replay_fold(directory: Path, fold: int, expected_identity: dict,
                expected_fold_scans: set[str], expected_roi_order: list[str],
                support: np.ndarray | None = None,
                allow_unverified: bool = False) -> list[dict]:
    directory = Path(directory)
    meta_path = directory / f"fold-{fold:02d}.json"
    array_path = directory / f"fold-{fold:02d}.npz"
    meta = json.loads(meta_path.read_text())
    allowed_status = {"verified_complete"}
    if allow_unverified:
        allowed_status.add("written_unverified")
    if meta.get("status") not in allowed_status or meta.get("identity") != expected_identity:
        raise ValueError("archive has missing/stale verification identity")
    if meta.get("fold") != fold or meta.get("roi_order") != expected_roi_order:
        raise ValueError("archive fold or ROI order mismatch")
    with array_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != meta.get("array_sha256"):
        raise ValueError("archive checksum mismatch")
    support = np.asarray(support if support is not None else np.arange(33, 534), dtype=np.int64)
    if not np.array_equal(support, np.arange(33, 534)):
        raise ValueError("unexpected T1 common evaluation support")
    output = []
    with np.load(array_path, allow_pickle=False) as z:
        training_targets = {scan: z[key] for scan, key in meta["training_target_keys"].items()}
        if not training_targets:
            raise ValueError("independent replay lacks outer-fit target references")
        selection_scores = meta.get("selection_scores", {})
        curves = meta.get("candidate_score_curves", [])
        curve_index = {(str(c["family"]), float(c["cutoff_hz"])): c for c in curves}
        for record in meta["records"]:
            if record["family"] != "strongest_conventional":
                continue
            q = float(record["cutoff_hz"])
            candidates = [f for f in ("F1_band_power", "F2_covariance", "F3_band_power_covariance")
                          if f"{f}|{q:g}" in selection_scores]
            if not candidates:
                raise ValueError("conventional-family candidate score ledger is incomplete")
            expected_choice = min(candidates, key=lambda f: (float(selection_scores[f"{f}|{q:g}"]), f))
            if record.get("selected_from_family") != expected_choice:
                raise ValueError("saved strongest-conventional selection does not replay")
        for record in meta["records"]:
            family = record["family"]
            if not str(family).startswith("F"):
                continue
            family_for_curve = record.get("selected_from_family") or family
            q = float(record["cutoff_hz"])
            selection_q = 0.0 if record["pathway"] in (
                "native_then_filter", "direct_fixed_native_hyperparameters") else q
            curve = curve_index.get((family_for_curve, selection_q))
            if curve is None:
                raise ValueError("archive lacks candidate scores for a selected readout")
            scores = curve["inner_selection"]
            if "participant_macro_roi_macro_nmse" in scores:
                matrix = np.asarray(scores["participant_macro_roi_macro_nmse"], dtype=np.float64)
                gammas = np.asarray(scores["gamma_candidates"], dtype=np.float64)
                alphas = np.asarray(scores["normalized_alphas"], dtype=np.float64)
                if matrix.shape != (len(gammas), len(alphas)) or not np.isfinite(matrix).all():
                    raise ValueError("saved banded-ridge candidate score tensor is invalid")
                gi, ai = np.unravel_index(np.argmin(matrix), matrix.shape)
                expected_gamma = gammas[gi]
                expected_alpha = float(alphas[ai])
                if (record["gamma"] is None
                        or not np.allclose(np.asarray(record["gamma"]), expected_gamma,
                                           atol=1e-12, rtol=1e-12)):
                    raise ValueError("saved gamma does not replay from candidate score tensor")
            else:
                alpha_scores = {float(k): float(v) for k, v in scores.items()
                                if k not in ("selected_inner_nmse",)}
                if not alpha_scores:
                    raise ValueError("saved single-ridge candidate score curve is empty")
                expected_alpha = min(alpha_scores, key=lambda a: (alpha_scores[a], a))
            if not np.isclose(float(record["alpha"]), expected_alpha, atol=1e-12, rtol=1e-12):
                raise ValueError("saved alpha does not replay from candidate score records")
        for record in meta["records"]:
            if record["outer_fold"] != fold or record["scan_id"] not in expected_fold_scans:
                raise ValueError("archive includes an unexpected fold/scan")
            if record["roi_order"] != expected_roi_order:
                raise ValueError("prediction ROI order differs from target order")
            pred = np.asarray(z[record["prediction_key"]], dtype=np.float64)
            y = np.asarray(z[record["target_key"]], dtype=np.float64)
            indices = np.asarray(z[record["frame_indices_key"]], dtype=np.int64)
            mean = np.asarray(z[record["train_mean_key"]], dtype=np.float64)
            variance = np.asarray(z[record["train_variance_key"]], dtype=np.float64)
            q = float(record["cutoff_hz"])
            yq = _target_q(y, q)
            fit_q = [_target_q(x, q) for x in training_targets.values()]
            fit = np.concatenate([x[support] for x in fit_q], axis=0)
            ref_mean, ref_var = fit.mean(axis=0), fit.var(axis=0)
            if not np.allclose(mean, ref_mean, atol=2e-10, rtol=2e-10):
                raise ValueError("saved training means differ from independent fold reconstruction")
            if not np.allclose(variance, ref_var, atol=2e-10, rtol=2e-10):
                raise ValueError("saved training variances differ from independent fold reconstruction")
            if len(indices) == 567:
                if not np.array_equal(indices, np.arange(567)):
                    raise ValueError("full-scan predictions are not in native frame order")
                pred_eval = pred[support]
                target_eval = yq[support]
            elif len(indices) == 501:
                if not np.array_equal(indices, support):
                    raise ValueError(
                        f"shift-control support differs: path={record['pathway']}, "
                        f"got=({len(indices)},{indices[0]},{indices[-1]}), "
                        f"expected=({len(support)},{support[0]},{support[-1]})")
                pred_eval = pred
                target_eval = yq[indices]
            else:
                raise ValueError("prediction archive has unsupported temporal dimension")
            if np.any(indices < 0) or np.any(indices >= 567):
                raise ValueError("prediction frame indices cross scan boundary")
            output.append({
                "scan_id": record["scan_id"], "participant": record["participant"],
                "family": record["family"], "cutoff_hz": q, "pathway": record["pathway"],
                "metrics": _metrics(pred_eval, target_eval, mean, variance),
            })
    if {row["scan_id"] for row in output} != expected_fold_scans:
        # Each scan can have many endpoint records; this exact set is sufficient
        # here, endpoint-by-endpoint completeness is checked by replay_all.
        raise ValueError("fold archive lacks a held scan")
    return output


def replay_all(archives: list[list[dict]], expected_scan_ids: set[str],
               expected_people: set[str]) -> dict:
    grouped = {}
    endpoints = {}
    for fold_rows in archives:
        for row in fold_rows:
            key = (row["family"], row["cutoff_hz"], row["pathway"])
            if row["scan_id"] in endpoints.setdefault(key, set()):
                raise ValueError("duplicate scan prediction across outer folds")
            endpoints[key].add(row["scan_id"])
            grouped.setdefault(key, []).append(row)
    aggregates = {}
    by_person = {}
    for key, rows in grouped.items():
        if {r["scan_id"] for r in rows} != expected_scan_ids:
            raise ValueError("independent endpoint scan coverage is incomplete")
        people = {r["participant"] for r in rows}
        if people != expected_people or len(people) != 12:
            raise ValueError("independent endpoint participant coverage is incomplete")
        persons = {}
        for person in sorted(people):
            person_rows = [r for r in rows if r["participant"] == person]
            scalar_metrics = [metric for metric in person_rows[0]["metrics"] if metric != "roi_mse"]
            persons[person] = {metric: float(np.mean([r["metrics"][metric] for r in person_rows]))
                               for metric in scalar_metrics}
        by_person[key] = persons
        aggregates["|".join((key[0], f"{key[1]:g}", key[2]))] = {
            metric: float(np.mean([persons[p][metric] for p in sorted(persons)]))
            for metric in next(iter(persons.values()))
        }
    by_person_json = {"|".join((key[0], f"{key[1]:g}", key[2])): value
                      for key, value in by_person.items()}
    def endpoint(family: str, cutoff: float, pathway: str) -> dict:
        key = (family, float(cutoff), pathway)
        if key not in by_person or set(by_person[key]) != expected_people:
            raise ValueError(f"independent screening endpoint is incomplete: {key}")
        return by_person[key]

    def macro_nmse(family: str, cutoff: float, pathway: str) -> float:
        value = aggregates["|".join((family, f"{cutoff:g}", pathway))]["normalized_mse"]
        if not np.isfinite(value) or value <= 0:
            raise ValueError("independent screening denominator is invalid")
        return float(value)

    native_band, low_band = endpoint("F1_band_power", 0.0, "direct"), endpoint("F1_band_power", 0.05, "direct")
    native_cb, low_cb = endpoint("F5_pretrained_cbramod", 0.0, "direct"), endpoint("F5_pretrained_cbramod", 0.05, "direct")
    did = {p: (low_band[p]["normalized_mse"] - low_cb[p]["normalized_mse"])
              - (native_band[p]["normalized_mse"] - native_cb[p]["normalized_mse"])
           for p in expected_people}
    primary_screen = {"contrast": "(BandPower-CBraMod) at 0.05 Hz minus (BandPower-CBraMod) at identity",
                      "difference_in_differences": float(np.mean(list(did.values()))),
                      "absolute_screen_0_02_pass": bool(abs(np.mean(list(did.values()))) >= 0.02),
                      "participant_improvement_count_cbramod_over_band_native": int(sum(
                          native_cb[p]["normalized_mse"] < native_band[p]["normalized_mse"]
                          for p in expected_people)),
                      "participant_values": [float(did[p]) for p in sorted(did)]}
    secondary = {}
    for q in (0.0, 0.05):
        ref_family = endpoint("strongest_conventional", q, "direct")
        candidate = endpoint("F7_conventional_pretrained_cbramod", q, "direct")
        rel = {p: ((ref_family[p]["normalized_mse"] - candidate[p]["normalized_mse"])
                   / ref_family[p]["normalized_mse"]) for p in expected_people}
        gain = (macro_nmse("strongest_conventional", q, "direct")
                - macro_nmse("F7_conventional_pretrained_cbramod", q, "direct")) \
               / macro_nmse("strongest_conventional", q, "direct")
        secondary[f"F7_vs_inner_selected_conventional|{q:g}"] = {
            "macro_relative_nmse_improvement_G": float(gain),
            "mean_participant_relative_nmse_improvement_descriptive": float(np.mean(list(rel.values()))),
            "participants_improved": int(sum(v > 0 for v in rel.values())),
            "screen_2pct_and_9_of_12_pass": bool(gain >= 0.02 and sum(v > 0 for v in rel.values()) >= 9),
        }
    for family in sorted({k[0] for k in by_person if k[2] == "direct" and k[0].startswith("F")}):
        direct = endpoint(family, 0.05, "direct")
        post = endpoint(family, 0.05, "native_then_filter")
        rel = {p: ((post[p]["normalized_mse"] - direct[p]["normalized_mse"])
                   / post[p]["normalized_mse"]) for p in expected_people}
        gain = (macro_nmse(family, 0.05, "native_then_filter")
                - macro_nmse(family, 0.05, "direct")) \
               / macro_nmse(family, 0.05, "native_then_filter")
        secondary[f"direct_vs_native_then_filter|{family}|0.05"] = {
            "macro_relative_nmse_improvement_G": float(gain),
            "mean_participant_relative_nmse_improvement_descriptive": float(np.mean(list(rel.values()))),
            "participants_direct_better": int(sum(v > 0 for v in rel.values())),
            "screen_2pct_pass": bool(gain >= 0.02),
        }
    return {"aggregates": aggregates, "participant_metrics": by_person_json,
            "endpoint_count": len(aggregates), "participant_count": len(expected_people),
            "scan_count": len(expected_scan_ids), "primary_interaction": primary_screen,
            "secondary_screening": secondary}
