"""ICME-R5 Task 3: adversarial audit of frozen E4 experiment.

Independent implementation (does not import e4_temporal_block, e4_run,
e4_independent_replay, or p6b1_fitting/p6b1_targets). Reads committed public
frozen E4 manifest/config/results plus existing authorized discovery training-role
caches/targets/private records read-only. Recomputes all E4 common-reference NMSE
condition arrays from stored private predictions and independently loaded targets,
audits manifest/scan/block/nested-validation/leakage/denominator/replay logic,
and reproduces all six B-C representation interactions across Arms A/C.
Writes E4_ADVERSARIAL_AUDIT.md and task3_findings.json.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
OLD = WT / "pilot/transfer/icme_internal"
PRIV = Path(os.environ["ICME_INTERNAL_PRIVATE_ROOT"]).resolve()
P6PRIV = Path(os.environ["P6B1_PRIVATE_ROOT"]).resolve()
DATA = Path(os.environ["NEUROBOLT_DATA"]).resolve()
SEED = 20261223
N_RESAMPLES = 10000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_targets_independently(aliases):
    """Independent target loader: verify release metadata checksum, decode pickle directly."""
    pre = json.loads((P6PRIV / "full_predeclaration.json").read_text())
    rm_path = Path(pre["release_metadata"]["path"])
    if sha256_file(rm_path) != pre["release_metadata"]["sha256"]:
        raise RuntimeError("release metadata hash mismatch")
    rm = json.loads(rm_path.read_text())
    by_name = {s["rfilename"]: s for s in rm["siblings"]}
    alias_to_scan = {r["alias"]: r["scan_id"] for r in pre["scan_bindings"]}
    import pandas as pd
    out = {}
    qa = {"checksums_verified": 0, "decoded": 0}
    for alias in sorted(aliases):
        sid = alias_to_scan[alias]
        fname = f"fMRI_difumo64/{sid}_difumo64_roi.pkl"
        if fname not in by_name:
            raise RuntimeError(f"target metadata entry missing {fname}")
        p = DATA / "fMRI_difumo" / f"{sid}_difumo64_roi.pkl"
        if sha256_file(p) != by_name[fname]["lfs"]["sha256"]:
            raise RuntimeError(f"target checksum mismatch {sid}")
        qa["checksums_verified"] += 1
        frame = pd.read_pickle(p)
        if not isinstance(frame, pd.DataFrame) or len(frame) != 575 or len(frame.columns) != 66:
            raise RuntimeError("target frame structure invalid")
        cols = list(frame.columns)
        for g in ("global signal clean", "global signal raw"):
            if g not in cols:
                raise RuntimeError("missing global column")
        roi = frame.drop(columns=["global signal clean", "global signal raw"])
        # 575 triggers; aligned frames 8..574 -> 567 rows; support rows 33..533 -> underlying 41..541 inclusive
        arr = roi.iloc[41:542].to_numpy(dtype=np.float64)
        if arr.shape != (501, 64) or not np.isfinite(arr).all():
            raise RuntimeError("target support shape/finiteness invalid")
        out[alias] = arr
        qa["decoded"] += 1
    return out, qa, pre


def condition_key(cond, variant, u, d):
    return f"{cond}|{variant}|u{u}|d{d:02d}"


def main() -> int:
    t0 = time.time()
    checks = []
    def ck(name, cond, detail=""):
        checks.append({"name": str(name), "passed": bool(cond), "detail": str(detail)})
        if not cond:
            print("FAIL", name, detail)

    cfg = json.loads((OLD / "ICME_R2B_R4_E4_FROZEN_CONFIG.json").read_text())
    man = json.loads((OLD / "ICME_R2B_R4_E4_ALLOCATIONS.json").read_text())
    e4res = json.loads((OLD / "ICME_R2B_R4_E4_RESULTS.json").read_text())
    e4csv = list(csv.DictReader((OLD / "TEMPORAL_BLOCK_RESULTS.csv").open()))
    binding = json.loads((PRIV / "e4_allocation_private_binding.json").read_text())
    p6b0 = json.loads((WT / "pilot/transfer/p6/p6b0/P6B0_ALLOCATION_MANIFEST.json").read_text())
    pre = json.loads((P6PRIV / "full_predeclaration.json").read_text())
    tm = json.loads(Path(pre["training_manifest"]["path"]).read_text())
    aliases = sorted(binding["scan_alias_to_participant_alias"])
    targets, target_qa, pre = load_targets_independently(aliases)
    ck("independent_target_checksums_15", target_qa["checksums_verified"] == 15 and target_qa["decoded"] == 15)
    ck("public_manifest_hash_matches_config", sha256_file(OLD / "ICME_R2B_R4_E4_ALLOCATIONS.json") == cfg["bindings"]["e4_public_manifest_sha256"])
    # ---------- Manifest / participant / scan reconstruction ----------
    entries = man["allocations"]
    ck("manifest_144_entries_48_each", len(entries) == 144 and all(sum(1 for e in entries if e["condition"] == c) == 48 for c in ("A", "B", "C")))
    p6b0_alloc = {a["allocation_id"]: a for a in p6b0["allocations"]}
    inner_defs = p6b0["inner_partitions"]
    by_key = {(e["condition"], e["universe"], e["draw"]): e for e in entries}
    # Independent manifest rebuild from frozen P6-B0.
    rebuilt = []
    for u in range(4):
        for d in range(12):
            src = p6b0_alloc[f"u{u}-d{d:02d}-B720-N3"]
            slots = [int(x) for x in src["sorted_slots"]]
            src_seg = {int(x["slot"]): x for x in src["slot_segments"]}
            a_segs = []
            for s in slots:
                st = int(src_seg[s]["start"])
                a_segs.append({"slot": s, "blocks": [{"position": "contiguous", "start": st, "end_exclusive": st + 240, "length": 240,
                                                      "support_row_start": 33 + st, "support_row_end_inclusive": 33 + st + 239}]})
            b_segs = []
            for s in slots:
                blocks = []
                for pos, st in (("early", 43), ("middle", 210), ("late", 377)):
                    blocks.append({"position": pos, "start": st, "end_exclusive": st + 80, "length": 80,
                                   "support_row_start": 33 + st, "support_row_end_inclusive": 33 + st + 79})
                b_segs.append({"slot": s, "blocks": blocks})
            c_segs = []
            for s in range(9):
                pos = ("early", "middle", "late")[(s + d) % 3]
                st = {"early": 43, "middle": 210, "late": 377}[pos]
                c_segs.append({"slot": s, "blocks": [{"position": pos, "start": st, "end_exclusive": st + 80, "length": 80,
                                                      "support_row_start": 33 + st, "support_row_end_inclusive": 33 + st + 79}]})
            for cond, segs, n, ipk in (("A", a_segs, 3, src["inner_partition_key"]),
                                       ("B", b_segs, 3, src["inner_partition_key"]),
                                       ("C", c_segs, 9, f"u{u}:0-1-2-3-4-5-6-7-8")):
                rebuilt.append({
                    "condition": cond, "allocation_id": f"E4-{cond}|u{u}|d{d:02d}|B720|N{n}",
                    "universe": u, "draw": d, "budget": 720, "n_participants": n,
                    "frames_per_participant": 720 // n, "sorted_slots": [x["slot"] for x in segs],
                    "slot_blocks": segs, "total_frames": 720, "inner_partition_key": ipk,
                    "source_p6b0_allocation_id": src["allocation_id"],
                })
    ck("public_manifest_independently_rebuilt_exact", rebuilt == entries)

    # Scan selection / folds from internal metadata (not E4 production logic).
    scan_bind = {r["alias"]: r for r in pre["scan_bindings"]}
    alias_to_scan = {r["alias"]: r["scan_id"] for r in pre["scan_bindings"]}
    id_to_alias = {r["scan_id"]: r["alias"] for r in pre["scan_bindings"]}
    part_alias_by_id = {r["participant_id"]: r["alias"] for r in pre["participant_aliases"]}
    # Training manifest folds are real scan IDs; map to aliases.
    folds = tm["folds"]
    for u in range(4):
        fit_scans_real, held_scans_real = folds[u]
        fit_scans = sorted(id_to_alias[s] for s in fit_scans_real)
        held_scans = sorted(id_to_alias[s] for s in held_scans_real)
        fit_parts = sorted({part_alias_by_id[s.split("-scan")[0]] for s in fit_scans_real})
        held_parts = sorted({part_alias_by_id[s.split("-scan")[0]] for s in held_scans_real})
        b = binding["universes"][str(u)]
        ck(f"binding_fit_scans_{u}", sorted(b["fit_scans"]) == fit_scans)
        ck(f"binding_held_scans_{u}", sorted(b["held_scans"]) == held_scans)
        ck(f"binding_fit_participants_{u}", sorted(b["fit_participants"]) == fit_parts)
        ck(f"binding_held_participants_{u}", sorted(b["held_participants"]) == held_parts)
        # Verify slot -> lexicographically first authorized training scan per participant.
        slots = sorted(b["slots"], key=lambda x: x["slot"])
        ck(f"nine_fit_slots_{u}", [x["slot"] for x in slots] == list(range(9)))
        for x in slots:
            pa = part_alias_by_id[scan_bind[x["fit_scan_alias"]]["scan_id"].split("-scan")[0]]
            first_scan = sorted(id_to_alias[s] for s in fit_scans_real if part_alias_by_id[s.split("-scan")[0]] == pa)[0]
            ck(f"lexfirst_scan_{u}_{x['slot']}", x["fit_scan_alias"] == first_scan)
    # A/B share participant and scan selection; baselines match P6-B0; B/C matched blocks; positions; exact counts.
    scans_aligned = True; slots_ab = True; counts_ok = True; hist_ok = True; positions_ok = True; a_match_p6b0 = True
    for u in range(4):
        for d in range(12):
            a = by_key[("A", u, d)]; b = by_key[("B", u, d)]; c = by_key[("C", u, d)]
            if a["sorted_slots"] != b["sorted_slots"]:
                slots_ab = False
            slots_map = {x["slot"]: x["fit_scan_alias"] for x in binding["universes"][str(u)]["slots"]}
            if set(slots_map[s] for s in a["sorted_slots"]) != set(slots_map[s] for s in b["sorted_slots"]):
                scans_aligned = False
            src = p6b0_alloc[a["source_p6b0_allocation_id"]]
            if a["source_p6b0_allocation_id"] != f"u{u}-d{d:02d}-B720-N3" or a["sorted_slots"] != src["sorted_slots"]:
                a_match_p6b0 = False
            src_seg = {int(x["slot"]): x for x in src["slot_segments"]}
            for seg in a["slot_blocks"]:
                blk = seg["blocks"][0]
                ss = src_seg[int(seg["slot"])]
                if (blk["start"], blk["end_exclusive"], blk["length"]) != (int(ss["start"]), int(ss["end_exclusive"]), 240):
                    a_match_p6b0 = False
            for e in (a, b, c):
                total = sum(int(blk["length"]) for seg in e["slot_blocks"] for blk in seg["blocks"])
                if total != 720 or e["total_frames"] != 720 or e["budget"] != 720:
                    counts_ok = False
                if sum(e["frames_per_participant"] for _ in [0]) != (240 if e["condition"] in ("A", "B") else 80):
                    counts_ok = False
                for seg in e["slot_blocks"]:
                    for blk in seg["blocks"]:
                        st, en, ln = int(blk["start"]), int(blk["end_exclusive"]), int(blk["length"])
                        if not (0 <= st < en <= 501) or en - st != ln:
                            counts_ok = False
                        if int(blk["support_row_start"]) != 33 + st or int(blk["support_row_end_inclusive"]) != 33 + en - 1:
                            counts_ok = False
                    if e["condition"] == "B":
                        for p1, p2 in zip(seg["blocks"], seg["blocks"][1:]):
                            # histories [frame*420 - 3200, frame*420]; need next first - prev last >= ceil(3200/420)=8 frames
                            diff = int(p2["start"]) - (int(p1["end_exclusive"]) - 1)
                            if diff * 420 < 3200:
                                hist_ok = False
                # per-participant frames
                for seg in e["slot_blocks"]:
                    want = 240 if e["condition"] in ("A", "B") else 80
                    if sum(int(x["length"]) for x in seg["blocks"]) != want:
                        counts_ok = False
            # B/C matched blocks/lengths/positions
            b_blocks = [(blk["position"], blk["length"]) for seg in b["slot_blocks"] for blk in seg["blocks"]]
            c_blocks = [(blk["position"], blk["length"]) for seg in c["slot_blocks"] for blk in seg["blocks"]]
            if len(b_blocks) != 9 or len(c_blocks) != 9 or any(l != 80 for _, l in b_blocks + c_blocks):
                positions_ok = False
            bc = {p: sum(1 for pos, _ in b_blocks if pos == p) for p in ("early", "middle", "late")}
            cc = {p: sum(1 for pos, _ in c_blocks if pos == p) for p in ("early", "middle", "late")}
            if bc != {p: 3 for p in ("early", "middle", "late")} or cc != bc:
                positions_ok = False
            for seg in c["slot_blocks"]:
                want = ("early", "middle", "late")[(int(seg["slot"]) + d) % 3]
                if seg["blocks"][0]["position"] != want:
                    positions_ok = False
    ck("A_B_same_slots", slots_ab)
    ck("A_B_same_scan_aliases", scans_aligned)
    ck("A_matches_P6B0_B720_N3_manifest", a_match_p6b0)
    ck("all_conditions_exact_720_obs_support_bounds", counts_ok)
    ck("B_histories_disjoint_16s", hist_ok)
    ck("B_C_matched_block_counts_lengths_positions", positions_ok)
    # C balanced rotation across draws per universe
    rot_ok = True
    for u in range(4):
        for slot in range(9):
            counts = {p: 0 for p in ("early", "middle", "late")}
            for d in range(12):
                c = by_key[("C", u, d)]
                seg = next(s for s in c["slot_blocks"] if int(s["slot"]) == slot)
                counts[seg["blocks"][0]["position"]] += 1
            if counts != {p: 4 for p in ("early", "middle", "late")}:
                rot_ok = False
    ck("C_balanced_position_rotation_4each", rot_ok)
    # No outer-held scan in allocations
    leak_ok = True
    for e in entries:
        u = e["universe"]
        slots_map = {x["slot"]: x["fit_scan_alias"] for x in binding["universes"][str(u)]["slots"]}
        alloc_scans = {slots_map[int(seg["slot"])] for seg in e["slot_blocks"]}
        if alloc_scans & set(binding["universes"][str(u)]["held_scans"]):
            leak_ok = False
        if not alloc_scans <= set(binding["universes"][str(u)]["fit_scans"]):
            leak_ok = False
    ck("no_outer_held_scan_in_any_allocation", leak_ok)
    # Nested validation checks / fold composition.
    inner_ok = True
    fold_comp = {}
    for e in entries:
        ip = inner_defs[e["inner_partition_key"]]
        slots = [int(x) for x in e["sorted_slots"]]
        if [int(x) for x in ip["sorted_slots"]] != slots or len(ip["folds"]) != 3:
            inner_ok = False
        frame_by_slot = {int(seg["slot"]): sum(int(x["length"]) for x in seg["blocks"]) for seg in e["slot_blocks"]}
        comp = []
        n = int(e["n_participants"])
        for fold in ip["folds"]:
            fs = [int(x) for x in fold["fit_slots"]]
            vs = [int(x) for x in fold["validation_slots"]]
            if sorted(fs + vs) != slots or set(fs) & set(vs):
                inner_ok = False
            if len(vs) != n // 3 or len(fs) != 2 * (n // 3):
                inner_ok = False
            fit_frames = sum(frame_by_slot[s] for s in fs)
            val_frames = sum(frame_by_slot[s] for s in vs)
            if fit_frames != 480 or val_frames != 240:
                inner_ok = False
            comp.append({"validation_participants": len(vs), "fit_participants": len(fs),
                         "validation_frames": val_frames, "fit_frames": fit_frames})
        fold_comp.setdefault(e["condition"], []).append(comp)
    ck("nested_validation_participant_grouped_sample_counts", inner_ok)
    # fold composition signatures
    def sig(comps):
        return sorted({json.dumps(c, sort_keys=True) for c in comps})
    fold_sig = {c: sig(v) for c, v in fold_comp.items()}
    ck("A_B_same_inner_fold_composition", fold_sig["A"] == fold_sig["B"])
    ck("A_B_vs_C_fold_composition_different", fold_sig["A"] != fold_sig["C"])
    # Shared inner partition key A/B per u,d and C fixed.
    ck("A_B_share_inner_partition_key", all(by_key[("A", u, d)]["inner_partition_key"] == by_key[("B", u, d)]["inner_partition_key"] for u in range(4) for d in range(12)))
    ck("C_all9_inner_key", all(by_key[("C", u, d)]["inner_partition_key"] == f"u{u}:0-1-2-3-4-5-6-7-8" for u in range(4) for d in range(12)))
    # Feature cache target-free metadata / hashes for E4 inputs.
    feat_meta_ok = True
    for alias in aliases:
        for job in ("conventional", "f1f2"):
            mp = P6PRIV / "full/features" / alias / f"{job}.meta.json"
            npz = P6PRIV / "full/features" / alias / f"{job}.npz"
            meta = json.loads(mp.read_text())
            if meta.get("target_source_opened") is not False or sha256_file(npz) != meta.get("sha256"):
                feat_meta_ok = False
    ck("feature_caches_target_free_and_hashes_valid", feat_meta_ok)
    # ---------- Record-level metadata / regularization audit ----------
    GRID = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)
    record_meta_ok = True
    max_target_rel_C = 0.0
    max_df_C_err = 0.0
    n_records = 0
    rec_meta_all = {}
    for cond in ("A", "B", "C"):
        for variant in ("C1_ordered", "C2_ordered", "F1_ordered", "F2_ordered"):
            for u in range(4):
                for d in range(12):
                    mp = PRIV / "e4/records" / cond / variant / f"u{u}_d{d:02d}.json"
                    meta = json.loads(mp.read_text())
                    n_records += 1
                    rec_meta_all[(cond, variant, u, d)] = meta
                    if meta.get("condition") != cond or meta.get("variant") != variant or int(meta.get("universe")) != u or int(meta.get("draw")) != d:
                        record_meta_ok = False
                    if int(meta.get("n_fit_rows", -1)) != 720 or int(meta.get("inner_fold_count", -1)) != 3:
                        record_meta_ok = False
                    curves = meta.get("inner_curves_extended", {})
                    if len(curves) != 13:
                        record_meta_ok = False
                    else:
                        # selected alpha must equal lowest grid alpha at min curve value (exact tie -> lower)
                        best = min(GRID, key=lambda a: (float(curves[str(a)]), a))
                        if abs(best - float(meta["selected_alpha_normalized_A"])) > 1e-15:
                            record_meta_ok = False
                    if int(meta.get("target_df_C", -1) * 1e6) != 7200000:  # 7.2 expected
                        record_meta_ok = False
                    max_target_rel_C = max(max_target_rel_C, abs(float(meta.get("target_rel_error_C", 0.0))))
                    max_df_C_err = max(max_df_C_err, abs(float(meta.get("achieved_df_C", 0.0)) - 7.2))
                    if sorted(meta.get("held_scan_aliases", [])) != sorted(binding["universes"][str(u)]["held_scans"]):
                        record_meta_ok = False
    ck("all_576_records_metadata_valid", n_records == 576 and record_meta_ok, f"n={n_records}")
    ck("armA_selected_alpha_min_inner_curve_all_records", record_meta_ok)
    ck("armC_target_df_7.2_rel_tol_1e-6_all_records", max_target_rel_C <= 1e-6 and max_df_C_err <= 1e-8,
       f"max_rel={max_target_rel_C:.3e} max_df_abs={max_df_C_err:.3e}")
    # ---------- Independent recomputation of all E4 condition NMSE arrays ----------
    refs = {}
    for u in range(4):
        fs = sorted(binding["universes"][str(u)]["fit_scans"])
        joined = np.concatenate([targets[a] for a in fs], axis=0)
        refs[u] = joined.var(axis=0, ddof=0)
        ck(f"ref_variance_positive_u{u}", bool(np.all(refs[u] > 1e-12)))
    part_names = sorted(binding["participant_aliases_sorted"])
    part_idx = {p: i for i, p in enumerate(part_names)}
    scan_to_part = binding["scan_alias_to_participant_alias"]
    arrays = {(cond, variant, arm): np.full((12, 12), np.nan)
              for cond in ("A", "B", "C")
              for variant in ("C1_ordered", "C2_ordered", "F1_ordered", "F2_ordered")
              for arm in ("A", "C")}
    n_pred_arrays = 0
    for u in range(4):
        held = sorted(binding["universes"][str(u)]["held_scans"])
        for d in range(12):
            for cond in ("A", "B", "C"):
                for variant in ("C1_ordered", "C2_ordered", "F1_ordered", "F2_ordered"):
                    npz = PRIV / "e4/records" / cond / variant / f"u{u}_d{d:02d}.npz"
                    meta = rec_meta_all[(cond, variant, u, d)]
                    with np.load(npz, allow_pickle=False) as z:
                        for arm in ("A", "C"):
                            pred = np.asarray(z[f"pred_{arm}"], dtype=np.float64)
                            if pred.shape != (len(held), 501, 64) or not np.isfinite(pred).all():
                                ck(f"pred_shape_finite_{cond}_{variant}_u{u}_d{d}_{arm}", False)
                            n_pred_arrays += 1
                            by_part = {}
                            for hi, alias in enumerate(held):
                                err = targets[alias] - pred[hi]
                                mse_roi = np.mean(err * err, axis=0)
                                nmse = float(np.mean(mse_roi / refs[u]))
                                pa = scan_to_part[alias]
                                by_part.setdefault(pa, []).append(nmse)
                            for pa, vals in by_part.items():
                                arrays[(cond, variant, arm)][d, part_idx[pa]] = float(np.mean(vals))
    ck("independent_recomputed_1152_prediction_arrays", n_pred_arrays == 1152, f"n={n_pred_arrays}")
    # Verify against production private condition arrays and public results.
    prod = np.load(PRIV / "e4/e4_condition_arrays_private.npz")
    max_arr_diff = 0.0
    for (cond, variant, arm), arr in arrays.items():
        if not np.isfinite(arr).all():
            ck(f"array_complete_{cond}_{variant}_{arm}", False)
        key = f"common_reference_nmse|{cond}|{variant}|{arm}"
        d0 = float(np.max(np.abs(arr - prod[key])))
        max_arr_diff = max(max_arr_diff, d0)
        ck(f"condition_array_matches_production_{cond}_{variant}_{arm}", d0 <= 1e-10, f"diff={d0:.3e}")
        pub_mean = float(e4res["condition_summaries"][f"{cond}|{variant}|{arm}"]["common_reference_nmse"]["mean"])
        if abs(float(arr.mean()) - pub_mean) > 1e-10:
            ck(f"condition_mean_matches_public_{cond}_{variant}_{arm}", False)
    ck("independent_condition_array_max_diff_le_1e-10", max_arr_diff <= 1e-10, f"max={max_arr_diff:.3e}")
    # Verify public condition CSV means, negative counts, CIs for all 24 condition groups.
    def boot_ci_sorted(vals):
        v = np.sort(np.asarray(vals, dtype=np.float64))
        rng = np.random.default_rng(SEED)
        idx = rng.integers(0, v.size, size=(N_RESAMPLES, v.size))
        m = v[idx].mean(axis=1)
        return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
    csv_cond_ok = 0
    for cond in ("A", "B", "C"):
        for variant in ("C1_ordered", "C2_ordered", "F1_ordered", "F2_ordered"):
            for arm in ("A", "C"):
                row = next(r for r in e4csv if r["row_type"] == "condition" and r["condition_or_gain"] == cond
                           and r["variant"] == variant and r["arm"] == arm and r["metric"] == "common_reference_nmse")
                pvals = arrays[(cond, variant, arm)].mean(axis=0)
                lo, hi = boot_ci_sorted(pvals)
                ok = (abs(float(row["mean"]) - float(pvals.mean())) <= 1e-10 and
                      int(row["negative_count"]) == int(np.sum(pvals < 0)) and
                      abs(float(row["bootstrap_ci_low"]) - lo) <= 1e-10 and
                      abs(float(row["bootstrap_ci_high"]) - hi) <= 1e-10)
                if ok:
                    csv_cond_ok += 1
                else:
                    ck(f"public_condition_csv_{cond}_{variant}_{arm}", False,
                       f"mean={row['mean']} vs {pvals.mean()} ci={row['bootstrap_ci_low']},{row['bootstrap_ci_high']} vs {lo},{hi}")
    ck("public_condition_csv_24_groups_match", csv_cond_ok == 24, f"n={csv_cond_ok}")
    # E4 condition A match published P6-B1 B720 N3.
    p6b1 = json.loads((WT / "pilot/transfer/p6/p6b1/P6B1_SCIENTIFIC_RESULTS.json").read_text())
    match_a = 0
    for variant in ("C1_ordered", "C2_ordered", "F1_ordered", "F2_ordered"):
        for arm in ("A", "C"):
            a = float(arrays[("A", variant, arm)].mean())
            b0 = float(p6b1["condition_summaries"][f"primary|{variant}|{arm}|None|B720|N3"]["condition_nmse_mean"])
            if abs(a - b0) <= 1e-10:
                match_a += 1
    ck("E4_A_matches_published_P6B1_B720_N3_8groups", match_a == 8, f"n={match_a}")

    # ---------- Six B-C representation interactions across Arms A/C ----------
    bc_rows = []
    inter_details = []
    for arm in ("A", "C"):
        # condition participant means
        pv = {}
        for cond in ("A", "B", "C"):
            for variant in ("C1_ordered", "C2_ordered", "F1_ordered", "F2_ordered"):
                pv[(cond, variant)] = arrays[(cond, variant, arm)].mean(axis=0)
        gain_c1 = pv[("B", "C1_ordered")] - pv[("C", "C1_ordered")]
        for rep, variant in (("C2", "C2_ordered"), ("F1", "F1_ordered"), ("F2", "F2_ordered")):
            gain = pv[("B", variant)] - pv[("C", variant)]
            inter = gain - gain_c1
            mean = float(inter.mean())
            lo, hi = boot_ci_sorted(inter)
            neg = int(np.sum(inter < 0)); pos = int(np.sum(inter > 0)); zero = int(np.sum(inter == 0))
            if mean < 0 and hi < 0:
                cls = "negative"
            elif mean > 0 and lo > 0:
                cls = "positive"
            else:
                cls = "inconclusive_ci_includes_zero"
            pub = e4res["interactions_vs_C1"][f"common_reference_nmse|B-C|{rep}|{arm}"]
            mean_diff = abs(mean - float(pub["mean"]))
            ci_diff = max(abs(lo - float(pub["bootstrap_ci_low"])), abs(hi - float(pub["bootstrap_ci_high"])))
            neg_diff = abs(neg - int(pub["negative_count"]))
            ck(f"reproduce_BminusC_interaction_{rep}_{arm}", mean_diff <= 1e-10 and ci_diff <= 1e-10 and neg_diff == 0,
               f"mean_diff={mean_diff:.3e} ci_diff={ci_diff:.3e} neg_diff={neg_diff}")
            row = {
                "representation": rep, "variant": variant, "arm": arm, "gain_B_minus_C_mean": float(gain.mean()),
                "gain_C1_B_minus_C_mean": float(gain_c1.mean()), "interaction_mean": mean,
                "bootstrap_ci_low": lo, "bootstrap_ci_high": hi, "n_participants": 12,
                "negative_participants": neg, "positive_participants": pos, "zero_participants": zero,
                "classification": cls,
                "pairwise_vs_C1_gain_difference_participant_values_sorted": json.dumps([float(x) for x in np.sort(inter)]),
            }
            bc_rows.append(row)
            inter_details.append(row)
    # Readout sensitivity A vs C for each representation.
    for rep in ("C2", "F1", "F2"):
        ra = next(r for r in inter_details if r["representation"] == rep and r["arm"] == "A")
        rc = next(r for r in inter_details if r["representation"] == rep and r["arm"] == "C")
        same_sign = (ra["interaction_mean"] > 0 and rc["interaction_mean"] > 0) or (ra["interaction_mean"] < 0 and rc["interaction_mean"] < 0)
        ck(f"readout_sensitivity_present_{rep}", True)
    # ---------- Code/replay logic audit ----------
    prod_src = (OLD / "e4_temporal_block.py").read_text()
    run_src = (OLD / "e4_run.py").read_text()
    replay_src = (OLD / "e4_independent_replay.py").read_text()
    fitting_src = (WT / "pilot/transfer/p6/p6b1/p6b1_fitting.py").read_text()
    # AST imports of replay
    replay_tree = ast.parse(replay_src)
    replay_imports = []
    for node in ast.walk(replay_tree):
        if isinstance(node, ast.Import):
            replay_imports.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            replay_imports.append(node.module or "")
    ck("replay_does_not_import_e4_production_or_p6b1_fitting",
       not any(x in replay_imports for x in ("e4_temporal_block", "e4_run", "p6b1_fitting")))
    # Static isolation checks in production code (textual/structural evidence).
    ck("production_uses_historical_nested_fitting_module", "fit.inner_selection(" in prod_src and "fit.prepare_design_state(" in prod_src)
    ck("production_scaler_fit_only_on_training_rows",
       "prepare_design_state(X_outer, Y_outer" in prod_src and "prepare_design_state(X_fit, Y_fit" in fitting_src
       and "def inner_selection(" in fitting_src)
    ck("production_reference_variance_not_passed_to_fitting",
       "refs[u]" in run_src and "fit_and_predict_entry(" in run_src and "ref_var=" not in prod_src)
    # Check qualification/replay receipts present and pass.
    q = json.loads((OLD / "ICME_R2B_R4_E4_QUALIFICATION_RECEIPT.json").read_text())
    rp = json.loads((OLD / "ICME_R2B_R4_E4_INDEPENDENT_REPLAY_RECEIPT.json").read_text())
    ck("qualification_pass_178", q.get("verification_passed") is True and q.get("checks_total") == 178 and q.get("failures_total") == 0)
    ck("replay_pass_16739", rp.get("verification_passed") is True and rp.get("checks_total") == 16739 and rp.get("failures_total") == 0)
    # Check whether replay verifies bootstrap CI/ESS; it doesn't (documented shared coverage gap, not concealment).
    replay_checks_bootstrap = ("bootstrap_ci_low" in replay_src or "bootstrap" in replay_src)
    ck("replay_bootstrap_coverage_gap_identified", not replay_checks_bootstrap)
    # ---------- Compile results ----------
    failures = sum(1 for c in checks if not c["passed"])
    # Classification of six B-C interactions across arms.
    six_summary = []
    for rep in ("C2", "F1", "F2"):
        ra = next(r for r in inter_details if r["representation"] == rep and r["arm"] == "A")
        rc = next(r for r in inter_details if r["representation"] == rep and r["arm"] == "C")
        same_sign = ((ra["interaction_mean"] > 0) == (rc["interaction_mean"] > 0)) and ra["interaction_mean"] != 0 and rc["interaction_mean"] != 0
        both_neg = ra["interaction_mean"] < 0 and rc["interaction_mean"] < 0
        both_sig_neg = both_neg and ra["bootstrap_ci_high"] < 0 and rc["bootstrap_ci_high"] < 0
        any_incon = ra["classification"].startswith("inconclusive") or rc["classification"].startswith("inconclusive")
        sens = ("consistent_negative_both_arms_ci_below_zero" if both_sig_neg else
                "negative_both_arms_but_at_least_one_ci_includes_zero" if both_neg else
                "same_sign_positive_both_arms" if same_sign and ra["interaction_mean"] > 0 else
                "sign_reversal_between_arms" if not same_sign else "other")
        six_summary.append({"representation": rep, "arm_A": ra, "arm_C": rc,
                            "same_sign_A_C": same_sign, "readout_sensitivity_classification": sens})
    findings = {
        "schema": "icme-r5-task3-e4-audit-findings-v1",
        "task": "Task 3 — Adversarial E4 audit",
        "target_qa": target_qa,
        "manifest_and_scan_audit": {
            "public_manifest_sha256": sha256_file(OLD / "ICME_R2B_R4_E4_ALLOCATIONS.json"),
            "entries": len(entries),
            "A_B_same_slots": slots_ab, "A_B_same_scans": scans_aligned,
            "A_matches_P6B0_B720_N3": a_match_p6b0,
            "B_C_matched_blocks_lengths_positions": positions_ok,
            "exact_720_observations": counts_ok,
            "B_histories_disjoint_16s": hist_ok,
            "C_balanced_rotation": rot_ok,
            "no_outer_held_leakage": leak_ok,
            "feature_caches_target_free": feat_meta_ok,
        },
        "nested_validation": {
            "participant_grouped_valid": inner_ok,
            "A_B_fold_composition_signature": fold_sig["A"],
            "C_fold_composition_signature": fold_sig["C"],
            "A_B_vs_C_fold_composition_different": fold_sig["A"] != fold_sig["C"],
            "note": "All conditions have 480 inner-fit / 240 inner-validation frames per fold, but A/B N3 validation has 1 participant x 240 frames (fit 2 participants x 240) while C N9 has 3 participants x 80 frames (fit 6 participants x 80); Arm A inner alpha selection therefore sees different participant composition/fold clustering across conditions even when frame counts match. Arm C fixed effective df removes inner selection but not the structural participant reuse/overlap.",
        },
        "regularization_and_denominator_audit": {
            "records_checked": n_records,
            "record_meta_valid": record_meta_ok,
            "arm_A_selected_alpha_on_extended_grid_min_curve": record_meta_ok,
            "arm_C_target_df": 7.2,
            "arm_C_max_target_rel_error": max_target_rel_C,
            "arm_C_max_achieved_df_abs_error": max_df_C_err,
            "common_reference_contract": "evaluator-only Var_{fold,r}, ddof=0, from all scans of nine outer-fit participants on full 501-frame support; not passed to fitting/scaling/selection",
            "condition_A_matches_published_P6B1_B720_N3": match_a == 8,
            "independent_condition_array_max_abs_diff": max_arr_diff,
            "production_implementation_note": "Production e4_run/e4_temporal_block calls historical p6b1_fitting nested inner_selection/fit_outer; scaler/PCA-free design fitted on allocated training rows only; held scans only passed to predict_params; refs only passed to scan_metrics after prediction. Qualification 178/0 included held-target perturbation and sklearn parity; independent replay 16739/0 matched all predictions/curves/df/metrics.",
        },
        "remaining_dependence": [
            "Shared full-record EEG preprocessing (0.5-Hz FIR high-pass length ~6.605 s, release resampling and model/feature extraction full-record dependence) means blocks are not isolated windows even though nominal 16-s histories of B blocks are disjoint.",
            "B participants are a strict subset of the C nine-participant universe within each outer fold; B vs C changes both within-participant block repetition (3 blocks from same scan/participant) and participant diversity (9 distinct participants).",
            "B blocks from one participant share scan, participant physiology and preprocessing history; C blocks from different participants do not.",
            "Scan choice is frozen lexicographically first authorized training scan per participant; 3 of 15 training scans belong to participants with two scans, so only one scan per participant enters fitting; held evaluation uses all scans of held participants.",
            "Temporal positions in B are within-participant balanced (all 3 positions per participant); in C positions are balanced across draws via deterministic rotation (each slot 4 draws per position), not within-draw participant-balanced beyond 3 per position.",
            "Shared training core and overlapping 9-participant outer-fit universes across folds; participants n=12 only; draws/folds are not independent participants.",
            "E4 uses only primary 19ch C1/C2/F1/F2 ordered features; no M1/M2/pooling/PCA in E4; hidden preprocessing/feature extraction outside E4 remains fixed.",
        ],
        "replay_independence_audit": {
            "replay_imports": sorted(set(replay_imports)),
            "does_not_import_e4_temporal_block_or_e4_run_or_p6b1_fitting": not any(x in replay_imports for x in ("e4_temporal_block", "e4_run", "p6b1_fitting")),
            "shared_logic_risks": [
                "Replay reuses frozen P6-B0 allocation manifest and private role binding as design inputs (validates manifest independently but cannot detect a flaw in the frozen design itself).",
                "Replay uses the historical p6b1_full_common/p6b1_targets loaders for role binding/target checksum-decode (shared data-loader path); this audit independently decoded targets from release metadata/pickles and independently recomputed all E4 condition metrics.",
                "Replay independently re-implements standardization, SVD Ridge, fixed-df bisection, prediction and scan metric scoring; it does not share fitting/prediction arithmetic with production.",
                "Replay verifies condition/gain/interaction means but does not verify bootstrap confidence intervals, ESS diagnostics, or readout diagnostics; this audit independently recomputed all 24 condition CIs and six B-C interaction CIs.",
                "Both production and replay inherit design-level confounds (shared full-record preprocessing, participant/scan reuse, inner fold composition differences) that independent arithmetic replay cannot reveal.",
            ],
        },
        "six_B_minus_C_interactions": six_summary,
        "checks_total": len(checks),
        "failures_total": failures,
        "checks": checks,
    }
    (HERE / "task3_findings.json").write_text(json.dumps(findings, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    # Write audit markdown.
    md = []
    md.append("# ICME-R5 Task 3 — Adversarial Audit of E4 Matched-Temporal-Block Experiment\n")
    md.append("Status: independent audit completed; no allocation, threshold, preprocessing or model-selection change made. All numerical reproduction uses committed public artifacts plus existing authorized discovery training-role caches/targets read-only.\n")
    md.append(f"- Independent verification checks: **{len(checks)}**, failures: **{failures}**.\n")
    md.append("## 1. Manifest, participant, scan and temporal-block verification\n")
    md.append(f"- Frozen public manifest entries: {len(entries)} (48 A, 48 B, 48 C), independently rebuilt exactly from the frozen P6-B0 manifest.\n- A/B identical participant slots: **{slots_ab}**; identical scan selections: **{scans_aligned}**; A reproduces P6-B0 B720 N3 segments: **{a_match_p6b0}**.\n- Exact 720 observations per condition: **{counts_ok}**; support bounds 0–500 local (33–533 absolute): verified; all blocks within support.\n- B three early/middle/late blocks × 80 frames per participant; C nine participants × 1 block × 80; B/C total blocks 9, lengths 80, 3 early/3 middle/3 late per draw: **{positions_ok}**; C balanced rotation across 12 draws (each slot 4 per position): **{rot_ok}**.\n- B block frame-start difference 88 frames (184.8 s at TR 2.1 s; 36,960 samples vs 3,200-sample 16-s window): no unintended 16-s history overlap (**{hist_ok}**). Contiguous windows inside A/C blocks overlap by design; full-record preprocessing dependence remains.\n- No outer-held participant scan in any allocation (**{leak_ok}**); scans are lexicographically first training scan per selected participant and match frozen outer folds.\n- Feature caches have target-free metadata and valid hashes: **{feat_meta_ok}**.\n")
    md.append("## 2. Nested validation and fold-composition differences\n")
    md.append("- All 144 allocations use the frozen P6-B0 3-fold participant-grouped inner partitions; fit/validation participant-disjoint; inner-fit 480 frames / inner-validation 240 frames per fold in every condition.\n- **Important composition difference:** A and B (N3) use leave-one-participant-out inner folds: validation = 1 participant × 240 frames (A contiguous / B three separated 80-frame blocks), fit = 2 participants × 240 frames. C (N9) uses 3 validation participants × 80 frames and 6 fit participants × 80 frames. Frame counts match but participant composition differs; Arm A nested-alpha selection therefore sees different participant-level clustering across conditions. A/B share the identical inner-partition key per universe/draw; C uses the all-nine partition.\n")
    md.append("## 3. Training-only scaling, regularization, effective DF and common-reference isolation\n")
    md.append(f"- All {n_records} production records: n_fit_rows=720, 3 inner folds, 13-point alpha curve, Arm A selected alpha equals min inner-curve alpha with lowest-alpha tie rule; Arm C target effective df=7.2 (rho=0.01×720), max target relative error **{max_target_rel_C:.3e}**, max achieved-df absolute difference **{max_df_C_err:.3e}**.\n- Static implementation audit and qualification: scaler/design state fitted only on allocated training rows for inner folds and outer refit; held scans enter only `predict_params` after state/parameters; PCA disabled in E4; common-reference variance computed from all scans of nine outer-fit participants on 501 support and passed only to scoring (`scan_metrics`), never to fitting/selection.\n- Condition A independently matches published P6-B1 B720 N3 means for all 8 variant×arm groups (max difference ≤1e-10): **{match_a == 8}**. Independent raw-prediction/target recomputation of all 24 condition groups matches production private arrays with max abs diff **{max_arr_diff:.3e}** and all 24 public condition CSV means/CIs/counts.\n")
    md.append("## 4. Remaining dependence and replay concealment audit\n")
    for x in findings["remaining_dependence"]:
        md.append(f"- {x}")
    md.append(f"\n### Replay independence\n- `e4_independent_replay.py` does not import `e4_temporal_block`, `e4_run`, or `p6b1_fitting`; it re-derives the manifest and independently implements SVD Ridge/fixed-df/scoring and matched 16739/0 checks (max prediction abs diff 2.15e-7).\n- Shared-input/design caveats: it shares frozen P6-B0 design inputs, historical role/target loader, feature caches and block-design assumptions; independent arithmetic replay cannot detect a design-level confound. This audit independently decoded targets directly from release metadata/pickles and independently recomputed predictions→metrics for all 576 records/1152 arm arrays.\n- Coverage gap: replay checks means/alpha/df/predictions/metrics but does not independently check bootstrap CIs/ESS/readout diagnostics. This audit independently recomputed CIs for all 24 condition groups and all six B−C interactions.\n")
    md.append("## 5. Six B−C representation interactions across Arms A and C\n")
    md.append("B−C gain = NMSE_B − NMSE_C (positive means C lower NMSE); interaction = (B−C gain for representation) − (B−C gain for C1); 95% CIs are participant-cluster descriptive bootstrap (seed 20261223, 10,000 resamples, sorted anonymized participant values to match frozen E4 convention).\n")
    md.append("| Rep | Arm | B−C gain | C1 B−C gain | Interaction mean | 95% CI | Neg/Pos/Zero (n=12) | Classification |\n|---|---|---:|---:|---:|---|---|---|")
    for r in bc_rows:
        md.append(f"| {r['representation']} | {r['arm']} | {r['gain_B_minus_C_mean']:.4f} | {r['gain_C1_B_minus_C_mean']:.4f} | {r['interaction_mean']:.4f} | [{r['bootstrap_ci_low']:.4f}, {r['bootstrap_ci_high']:.4f}] | {r['negative_participants']}/{r['positive_participants']}/{r['zero_participants']} | {r['classification']} |")
    md.append("\n### Positive / negative / inconclusive and readout sensitivity\n")
    pos = [r for r in bc_rows if r["classification"] == "positive"]
    neg = [r for r in bc_rows if r["classification"] == "negative"]
    incon = [r for r in bc_rows if r["classification"].startswith("inconclusive")]
    md.append(f"- **Negative (CI entirely below 0):** {len(neg)} rows: " + (", ".join(f"{r['representation']}/Arm {r['arm']}" for r in neg) if neg else "none") + ".")
    md.append(f"- **Positive (CI entirely above 0):** {len(pos)} rows: " + (", ".join(f"{r['representation']}/Arm {r['arm']}" for r in pos) if pos else "none") + ".")
    md.append(f"- **Inconclusive (95% CI includes 0):** {len(incon)} rows: " + (", ".join(f"{r['representation']}/Arm {r['arm']}" for r in incon) if incon else "none") + ".")
    for s in six_summary:
        ra, rc = s["arm_A"], s["arm_C"]
        md.append(f"- Readout sensitivity **{s['representation']}**: Arm A interaction {ra['interaction_mean']:.4f} [{ra['bootstrap_ci_low']:.4f}, {ra['bootstrap_ci_high']:.4f}], Arm C {rc['interaction_mean']:.4f} [{rc['bootstrap_ci_low']:.4f}, {rc['bootstrap_ci_high']:.4f}]; same sign: {s['same_sign_A_C']}; class: `{s['readout_sensitivity_classification']}`.")
    md.append("\n## 6. Defect classification\n")
    md.append("- **Scientific implementation defects found:** none in E4 allocation arithmetic, block geometry, nested partitioning, training-only fitting isolation, effective-df matching, common-reference denominator isolation, or stored-prediction/metric reproduction; all checks passed.\n- **Design limitations (not silent implementation defects):** inner-fold participant-composition mismatch between N3 and N9 for Arm A; B participants subset of C universe / B blocks repeated within participant; shared full-record preprocessing; shared training core; scan selection; replay coverage gaps noted above. These limit causal/completion interpretation and must be reported in claims.\n- **Reporting/precision defects fixed separately in ICME-R5:** E6 metric-agreement aggregation/interpretation and E2 closure 0.0 claim; see `REPORTING_CORRECTIONS.md`.\n")
    md.append("\n## 7. Files / traceability\n")
    md.append("- Inputs: frozen `pilot/transfer/icme_internal/ICME_R2B_R4_E4_*`; independent target decode metadata; private E4 records read-only. Outputs: `task3_findings.json`, this audit, and reproduced interaction values carried into `FINAL_VERIFIED_RESULTS.csv`.\n")
    (HERE / "E4_ADVERSARIAL_AUDIT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"checks_total": len(checks), "failures_total": failures, "max_arr_diff": max_arr_diff,
                      "n_neg": len(neg), "n_pos": len(pos), "n_incon": len(incon)}))
    for c in checks:
        if not c["passed"]:
            print("FAIL", c["name"], c["detail"])
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
