"""P3 critical self-audit of P2-C sampling, selected alpha and effective complexity.

Runs before any P3 fitting.  Reconstructs every P2-C allocation, verifies the
structural sampling properties (unique triples, appearances, pair co-occurrence
and temporal coverage), and audits selected-alpha boundary behavior together
with the actual effective Ridge degrees of freedom implied by the normalized
alpha convention.  It does not modify or rescore P2 predictions.
"""
from __future__ import annotations

import json
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
from collections import Counter, defaultdict
import itertools
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

P3_DIR = Path(__file__).resolve().parent
if str(P3_DIR) not in sys.path:
    sys.path.insert(0, str(P3_DIR))

from p3_common import (
    P2_DIR,
    P2_PRIVATE,
    P3_DIR as P3_COMMON_DIR,
    PRIVATE,
    ROOT,
    json_read,
    load_training_scans,
    ordered_folds,
    p2_modules,
    scans_by_id,
    sha256_file,
    write_json,
)
from p3_config import (
    ALPHAS_NORMALIZED,
    BUDGETS,
    FAMILIES,
    N_PARTICIPANTS,
    P2_SEED,
    SUPPORT,
    SUPPORT_FRAMES,
)
from p3_sampling import bibd_blocks, random_triples, verify_bibd

P2C_DRAWS = 9
P2C_FAMILIES = (
    "band_power",
    "pretrained_cbramod",
    "random_cbramod",
    "pretrained_labram",
)
P2C_RESULTS = P2_PRIVATE / "results_private"
P2C_PREDICTIONS = P2_PRIVATE / "predictions"


def _p2c_expected_ids() -> list[tuple[int, int, int, int, str]]:
    return [
        (fi, di, budget, n, family)
        for fi in range(4)
        for di in range(P2C_DRAWS)
        for budget in BUDGETS
        for n in (3, 6, 9)
        for family in P2C_FAMILIES
    ]


def _p2c_config_id(fi: int, di: int, budget: int, n: int, family: str) -> str:
    return f"p2c-f{fi}-d{di}-b{budget}-n{n}-{family}"


def _load_p2c_results() -> tuple[dict[str, dict[str, Any]], list[str]]:
    expected = {
        _p2c_config_id(*row): row for row in _p2c_expected_ids()
    }
    results: dict[str, dict[str, Any]] = {}
    problems: list[str] = []
    for path in sorted(P2C_RESULTS.glob("p2c-*.json")):
        result = json_read(path)
        cid = str(result.get("config_id"))
        if cid not in expected:
            problems.append(f"unexpected P2-C result {cid}")
            continue
        if cid in results:
            problems.append(f"duplicate P2-C result {cid}")
            continue
        results[cid] = result
    missing = sorted(set(expected) - set(results))
    if missing:
        problems.append(f"missing P2-C results: {len(missing)}")
    return results, problems


def _verify_allocations(results: Mapping[str, dict[str, Any]],
                        scans: Sequence[Any], folds: Sequence[Any]) -> dict[str, Any]:
    p2_config, p2_sampling = p2_modules()
    checked = 0
    mismatches = []
    hashes_ok = 0
    for cid, result in results.items():
        fi = int(result["fold"])
        di = int(result["draw"])
        budget = int(result["budget"])
        n = int(result["n_participants"])
        expected_alloc = p2_sampling.build_p2c_allocation(
            fi, di, budget, n, folds, scans
        )
        if expected_alloc != result["allocation"]:
            mismatches.append(cid)
        archive = P2C_PREDICTIONS / f"{cid}.npz"
        if not archive.is_file():
            mismatches.append(f"{cid}:archive-missing")
        elif sha256_file(archive) != result.get("predictions_sha256"):
            mismatches.append(f"{cid}:archive-hash")
        else:
            hashes_ok += 1
        checked += 1
    return {
        "checked": checked,
        "allocation_mismatches": mismatches[:10],
        "mismatch_count": len(mismatches),
        "archives_hash_verified": hashes_ok,
        "passed": len(mismatches) == 0 and checked == len(results),
    }


def _set_structure(fold_index: int, fit_people: Sequence[str],
                   n_participants: int) -> dict[str, Any]:
    """Structural audit of the P2-C deterministic participant draw design."""
    _, p2_sampling = p2_modules()
    draws = P2C_DRAWS
    subsets = []
    appearances = Counter()
    pair_counts = Counter()
    needed_per_participant = draws * n_participants // 9
    for di in range(draws):
        subset = p2_sampling.p2c_participants(fold_index, di, n_participants, fit_people)
        if len(subset) != n_participants or len(set(subset)) != n_participants:
            raise ValueError("P2-C subset is not distinct")
        subsets.append(frozenset(subset))
        for p in subset:
            appearances[p] += 1
        for pair in itertools.combinations(sorted(subset), 2):
            pair_counts[pair] += 1
    unique = Counter(subsets)
    multiplicity_hist = Counter(unique.values())
    all_pairs = set(itertools.combinations(sorted(fit_people), 2))
    observed_pairs = set(pair_counts)
    pair_hist = Counter(
        pair_counts.get(pair, 0) for pair in all_pairs
    )
    positions_check = True
    order = p2_sampling._participant_order(fold_index, fit_people)
    expected_sets = {}
    for di in range(draws):
        base = [order[di % 9], order[(di + 3) % 9], order[(di + 6) % 9]]
        if n_participants == 6:
            base = base + [order[(di + 1) % 9], order[(di + 4) % 9], order[(di + 7) % 9]]
        elif n_participants == 9:
            base = list(order)
        expected_sets[di] = frozenset(base)
        if expected_sets[di] != subsets[di]:
            positions_check = False
    # Verify the d -> d+3 -> d+6 triple repetition explicitly for N=3.
    repeat3 = None
    if n_participants == 3:
        repeat3 = all(
            subsets[d] == subsets[(d + 3) % 9] == subsets[(d + 6) % 9]
            for d in (0, 1, 2)
        )
    return {
        "n_participants": n_participants,
        "draws": draws,
        "unique_unordered_subsets": len(unique),
        "multiplicity_histogram": {str(k): int(v) for k, v in sorted(multiplicity_hist.items())},
        "appearance_per_participant_min": min(appearances.values()),
        "appearance_per_participant_max": max(appearances.values()),
        "appearance_expected_each": int(needed_per_participant),
        "appearance_balance_pass": all(v == needed_per_participant for v in appearances.values()),
        "observed_unordered_pairs": len(observed_pairs),
        "total_unordered_pairs": len(all_pairs),
        "pair_cooccurrence_histogram": {
            str(k): int(v) for k, v in sorted(pair_hist.items())
        },
        "pair_coverage_fraction": float(len(observed_pairs) / len(all_pairs)),
        "positions_formula_check": bool(positions_check),
        "d_d3_d6_triple_repetition_verified": repeat3,
        "all_nine_participants_present": bool(
            n_participants == 9 and set().union(*subsets) == set(fit_people)
        ),
    }


def _temporal_coverage(results: Mapping[str, dict[str, Any]],
                       folds: Sequence[Any], scans: Sequence[Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    by_id = scans_by_id(scans)
    for budget in BUDGETS:
        for n in (3, 6, 9):
            starts: dict[int, list[int]] = defaultdict(list)
            quantiles: dict[int, set[float]] = defaultdict(set)
            draws_by_participant: dict[int, set[int]] = defaultdict(set)
            covered: dict[int, set[int]] = defaultdict(set)
            length = None
            observed_starts = Counter()
            for cid, result in results.items():
                if int(result["budget"]) != budget or int(result["n_participants"]) != n:
                    continue
                if result["family"] != "band_power":
                    continue
                fi = int(result["fold"])
                di = int(result["draw"])
                length = int(result["allocation"]["frames_per_participant"])
                for entry in result["allocation"]["entries"]:
                    person = entry["participant"]
                    start = int(entry["segment_start"])
                    end = int(entry["segment_end"])
                    starts[fi].append(start)
                    observed_starts[start] += 1
                    quantiles[fi].add(round(float(entry["start_quantile"]), 15))
                    draws_by_participant[fi].add(di)
                    covered[fi].update(range(start, end))
            # Per-participant temporal variation (anonymized aggregate).
            distinct_q_counts = []
            appearances = []
            for fi in range(len(folds)):
                _, p2_sampling = p2_modules()
                fit_ids, _ = folds[fi]
                fit_people = sorted({by_id[sid].participant for sid in fit_ids})
                for person in fit_people:
                    qs = set()
                    apps = 0
                    for di in range(P2C_DRAWS):
                        subset = p2_sampling.p2c_participants(fi, di, n, fit_people)
                        if person in subset:
                            apps += 1
                            qs.add(round(p2_sampling.p2c_start_quantile(fi, di, person), 15))
                    distinct_q_counts.append(len(qs))
                    appearances.append(apps)
            assert length is not None
            valid_slots = SUPPORT_FRAMES - length + 1
            out[f"B{budget}_N{n}"] = {
                "frames_per_participant": int(length),
                "target_frames_per_draw": int(length * n),
                "appearance_per_participant_min": int(min(appearances)),
                "appearance_per_participant_max": int(max(appearances)),
                "distinct_quantiles_per_participant_min": int(min(distinct_q_counts)),
                "distinct_quantiles_per_participant_max": int(max(distinct_q_counts)),
                "observed_start_min": int(min(observed_starts)),
                "observed_start_max": int(max(observed_starts)),
                "valid_start_max_inclusive": int(SUPPORT_FRAMES - length),
                "observed_distinct_start_count": len(observed_starts),
                "valid_start_slot_count": int(valid_slots),
                "observed_start_slot_fraction": float(len(observed_starts) / valid_slots),
                "final_boundary_start_reachable": bool(
                    SUPPORT_FRAMES - length in observed_starts
                ),
                "mean_union_frame_coverage_fraction_per_fold": float(np.mean([
                    len(covered[fi]) / SUPPORT_FRAMES for fi in range(len(folds))
                ])),
                "union_frame_coverage_fraction_all_folds": float(
                    len(set().union(*covered.values())) / SUPPORT_FRAMES
                ),
            }
    return out


def _alpha_audit(results: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    counts = Counter()
    boundary = Counter()
    by_group = defaultdict(Counter)
    gaps = []
    ranges = []
    agreement = []
    for cid, record in sorted(results.items()):
        alpha = float(record["selected_alpha_normalized"])
        counts[str(alpha)] += 1
        if alpha == float(ALPHAS_NORMALIZED[0]):
            boundary["lower"] += 1
        if alpha == float(ALPHAS_NORMALIZED[-1]):
            boundary["upper"] += 1
        group = (
            f"B{int(record['budget'])}_N{int(record['n_participants'])}_"
            f"{record['family']}"
        )
        by_group[group][str(alpha)] += 1
        curve = {
            float(k): float(v)
            for k, v in record["selection"]["alpha_curve_by_string"].items()
        }
        ordered = sorted(curve.items(), key=lambda kv: (kv[1], kv[0]))
        gaps.append(float(ordered[1][1] - ordered[0][1]))
        ranges.append(float(max(curve.values()) - min(curve.values())))
        fold_best = []
        for fold in record["selection"]["inner_folds"]:
            scores = {
                float(k): float(v)
                for k, v in fold["inner_val_normalized_mse"].items()
            }
            fold_best.append(min(scores.items(), key=lambda kv: (kv[1], kv[0]))[0])
        agreement.append(
            float(sum(1 for a in fold_best if a == alpha) / max(1, len(fold_best)))
        )
    return {
        "config_count": int(len(results)),
        "selected_alpha_counts": {
            k: int(v) for k, v in sorted(counts.items(), key=lambda kv: float(kv[0]))
        },
        "boundary_counts": {k: int(v) for k, v in sorted(boundary.items())},
        "by_group": {k: dict(sorted(v.items(), key=lambda kv: float(kv[0])))
                     for k, v in sorted(by_group.items())},
        "best_second_best_gap": {
            "mean": float(np.mean(gaps)),
            "median": float(np.median(gaps)),
            "min": float(np.min(gaps)),
            "max": float(np.max(gaps)),
        },
        "curve_range": {
            "mean": float(np.mean(ranges)),
            "median": float(np.median(ranges)),
            "min": float(np.min(ranges)),
            "max": float(np.max(ranges)),
        },
        "inner_fold_best_agrees_with_selected_mean_fraction": float(np.mean(agreement)),
        "upper_boundary_alpha": float(ALPHAS_NORMALIZED[-1]),
        "lower_boundary_alpha": float(ALPHAS_NORMALIZED[0]),
    }


_AUDIT_SCANS_BY_ID: dict[str, Any] = {}


def _df_worker(cid: str) -> dict[str, Any]:
    result = json_read(P2C_RESULTS / f"{cid}.json")
    entries = result["allocation"]["entries"]
    fam = result["family"]
    xs = []
    for entry in entries:
        scan = _AUDIT_SCANS_BY_ID[entry["scan_id"]]
        idx = SUPPORT[int(entry["segment_start"]):int(entry["segment_end"])]
        xs.append(np.asarray(scan.features[fam][idx], dtype=np.float64))
    x = np.concatenate(xs, axis=0)
    n_fit, dim = x.shape
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.where(scale == 0, 1.0, scale)
    xs_std = (x - mean) / scale
    singular = np.linalg.svd(xs_std, compute_uv=False)
    s2 = singular * singular
    alpha_norm = float(result["selected_alpha_normalized"])
    alpha_actual = alpha_norm * n_fit

    def df_at(t: float) -> float:
        return float(np.sum(s2 / (s2 + t)))

    achieved = df_at(alpha_actual)
    fixed = {str(a): float(df_at(float(a) * n_fit) / n_fit) for a in (1.0, 10.0, 100.0)}
    rank = int(np.sum(singular > max(1e-12, 1e-12 * float(singular[0]))))
    return {
        "config_id": cid,
        "fold": int(result["fold"]),
        "draw": int(result["draw"]),
        "budget": int(result["budget"]),
        "n_participants": int(result["n_participants"]),
        "family": fam,
        "selected_alpha_normalized": alpha_norm,
        "n_fit": int(n_fit),
        "n_features": int(dim),
        "rank": rank,
        "alpha_actual": float(alpha_actual),
        "effective_df": float(achieved),
        "effective_df_fraction": float(achieved / n_fit),
        "effective_df_at_fixed_alpha_fraction": fixed,
    }


def _summarize(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(len(array)),
        "mean": float(array.mean()),
        "std": float(array.std()),
        "median": float(np.median(array)),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def _effective_complexity_audit(results: Mapping[str, dict[str, Any]],
                                scans: Sequence[Any], workers: int = 12) -> dict[str, Any]:
    global _AUDIT_SCANS_BY_ID
    _AUDIT_SCANS_BY_ID = scans_by_id(scans)
    ids = sorted(results)
    if workers <= 1:
        rows = [_df_worker(cid) for cid in ids]
    else:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(processes=min(workers, len(ids))) as pool:
            rows = list(pool.imap(_df_worker, ids, chunksize=4))
    by_group = defaultdict(list)
    by_alpha_family = defaultdict(list)
    boundary_upper = []
    for row in rows:
        key = (
            f"B{row['budget']}_N{row['n_participants']}_{row['family']}"
        )
        by_group[key].append(row)
        by_alpha_family[
            f"{row['family']}_alpha{row['selected_alpha_normalized']:g}"
        ].append(row)
        if row["selected_alpha_normalized"] == float(ALPHAS_NORMALIZED[-1]):
            boundary_upper.append(row)
    return {
        "config_count": len(rows),
        "formula": "df(alpha_norm) = sum_i s_i^2 / (s_i^2 + alpha_norm * n_fit)",
        "alpha_convention": (
            "sklearn Ridge alpha_actual = alpha_normalized * n_fit; the same "
            "normalized alpha imposes twice the actual penalty at B=1440 than at "
            "B=720 and different effective complexity across feature families."
        ),
        "overall": {
            "effective_df": _summarize([r["effective_df"] for r in rows]),
            "effective_df_fraction": _summarize([r["effective_df_fraction"] for r in rows]),
            "n_fit": _summarize([r["n_fit"] for r in rows]),
            "rank": _summarize([r["rank"] for r in rows]),
        },
        "by_group": {
            key: {
                "effective_df": _summarize([r["effective_df"] for r in group]),
                "effective_df_fraction": _summarize([r["effective_df_fraction"] for r in group]),
                "alpha_actual_mean": float(np.mean([r["alpha_actual"] for r in group])),
            }
            for key, group in sorted(by_group.items())
        },
        "by_family_selected_alpha": {
            key: {
                "count": len(group),
                "effective_df_mean": float(np.mean([r["effective_df"] for r in group])),
                "effective_df_fraction_mean": float(
                    np.mean([r["effective_df_fraction"] for r in group])
                ),
                "alpha_actual_mean": float(np.mean([r["alpha_actual"] for r in group])),
                "effective_df_at_fixed_alpha_fraction_mean": {
                    a: float(np.mean([
                        r["effective_df_at_fixed_alpha_fraction"][a] for r in group
                    ]))
                    for a in ("1.0", "10.0", "100.0")
                },
            }
            for key, group in sorted(by_alpha_family.items())
        },
        "upper_boundary_selections": {
            "count": len(boundary_upper),
            "effective_df": _summarize([r["effective_df"] for r in boundary_upper]) if boundary_upper else None,
            "effective_df_fraction": _summarize([r["effective_df_fraction"] for r in boundary_upper]) if boundary_upper else None,
            "by_family_counts": dict(Counter(r["family"] for r in boundary_upper)),
            "note": (
                "Upper-boundary alpha=1000 selections sit at tiny effective df: "
                "they are near-mean readouts, not evidence that the largest grid "
                "point is an interior optimal complexity."
            ),
        },
        "private_per_config_rows": rows,
    }


def run_audit(workers: int = 12) -> dict[str, Any]:
    start = time.monotonic()
    scans, manifest = load_training_scans()
    folds = ordered_folds(scans)
    by_id = scans_by_id(scans)
    results, problems = _load_p2c_results()
    expected_count = 4 * P2C_DRAWS * len(BUDGETS) * 3 * len(P2C_FAMILIES)
    if problems or len(results) != expected_count:
        raise RuntimeError(
            f"P2-C result set invalid: {problems[:5]} count={len(results)}"
        )
    allocation_check = _verify_allocations(results, scans, folds)
    if not allocation_check["passed"]:
        raise RuntimeError(f"P2-C allocation replay failed: {allocation_check}")
    structure = {}
    for fi in range(len(folds)):
        fit_ids, _ = folds[fi]
        fit_people = sorted({by_id[sid].participant for sid in fit_ids})
        structure[str(fi)] = {
            f"n{n}": _set_structure(fi, fit_people, n) for n in (3, 6, 9)
        }
    # Aggregate fold structures without participant identifiers.
    structural_summary: dict[str, Any] = {}
    for n in (3, 6, 9):
        rows = [structure[str(fi)][f"n{n}"] for fi in range(len(folds))]
        structural_summary[f"n{n}"] = {
            "unique_unordered_subsets_per_fold": [
                r["unique_unordered_subsets"] for r in rows
            ],
            "multiplicity_histograms_per_fold": [
                r["multiplicity_histogram"] for r in rows
            ],
            "appearance_per_participant_min": min(
                r["appearance_per_participant_min"] for r in rows
            ),
            "appearance_per_participant_max": max(
                r["appearance_per_participant_max"] for r in rows
            ),
            "appearance_expected_each": rows[0]["appearance_expected_each"],
            "appearance_balance_pass_all_folds": all(
                r["appearance_balance_pass"] for r in rows
            ),
            "observed_unordered_pairs_per_fold": [
                r["observed_unordered_pairs"] for r in rows
            ],
            "total_unordered_pairs": rows[0]["total_unordered_pairs"],
            "pair_cooccurrence_histograms_per_fold": [
                r["pair_cooccurrence_histogram"] for r in rows
            ],
            "pair_coverage_fraction_per_fold": [
                r["pair_coverage_fraction"] for r in rows
            ],
            "positions_formula_check_all_folds": all(
                r["positions_formula_check"] for r in rows
            ),
            "d_d3_d6_triple_repetition_verified_all_folds": (
                all(r["d_d3_d6_triple_repetition_verified"] for r in rows)
                if n == 3 else None
            ),
            "all_nine_participants_present_all_folds": (
                all(r["all_nine_participants_present"] for r in rows)
                if n == 9 else None
            ),
        }
    # P3 contrast design properties (for the protocol narrative).
    p3_contrast = {}
    for fi in range(len(folds)):
        fit_ids, _ = folds[fi]
        fit_people = sorted({by_id[sid].participant for sid in fit_ids})
        blocks = bibd_blocks(fi, fit_people)
        triples = random_triples(fi, fit_people)
        p3_contrast[str(fi)] = {
            "bibd": verify_bibd(blocks, fit_people),
            "random_distinct_triples": len({tuple(t) for t in triples}),
        }
    temporal = _temporal_coverage(results, folds, scans)
    alpha = _alpha_audit(results)
    effective = _effective_complexity_audit(results, scans, workers=workers)
    private_rows = effective.pop("private_per_config_rows")
    p2_results = json_read(P2_DIR / "P2_RESULTS.json")
    p2c_anchor = {
        "B1440": p2_results["p2c"]["interactions"]["B1440"]["interaction"],
        "B720": p2_results["p2c"]["interactions"]["B720"]["interaction"],
        "participant_negative_counts": {
            "B1440": p2_results["p2c"]["interactions"]["B1440"]["participant_level"]["negative_count"],
            "B720": p2_results["p2c"]["interactions"]["B720"]["participant_level"]["negative_count"],
        },
    }
    public = {
        "schema": "p3-audit-v1",
        "created_utc_epoch": time.time(),
        "scope": (
            "Critical self-audit of verified P2-C artifacts before P3 fitting; "
            "does not alter P1/P2 results."
        ),
        "training_scan_count": len(scans),
        "training_participant_count": len({s.participant for s in scans}),
        "p2c_config_count": len(results),
        "p2c_allocation_replay": allocation_check,
        "p2c_sampling_design": structural_summary,
        "p2c_temporal_coverage": temporal,
        "p3_policy_contrast": {
            "fold_rows": p3_contrast,
            "note": (
                "P3 replaces repeated triples with 12 distinct seeded random "
                "triples and the 12-block affine-plane BIBD (each participant "
                "4 times, every unordered pair exactly once)."
            ),
        },
        "selected_alpha_audit": alpha,
        "effective_complexity_audit": effective,
        "p2c_historical_interaction_anchor": p2c_anchor,
        "findings": {
            "participant_balance_vs_combination_diversity": (
                "P2-C was marginally balanced at N=3 (every participant 3 times) "
                "but had only 3 distinct unordered triples repeated 3 times per "
                "fold and only 9 of 36 unordered participant pairs ever "
                "co-occurred (each participant met only 2 of the other 8)."
            ),
            "n6_pair_structure": (
                "P2-C N=6 had 3 distinct 6-subsets repeated 3 times; every pair "
                "co-occurred but with unequal counts."
            ),
            "temporal_coverage": (
                "P2-C segments varied by draw for selected participants but its "
                "floor(q*(501-L)) rule never reaches the final valid start slot; "
                "observed support coverage is reported above."
            ),
            "normalized_vs_actual_alpha": (
                "Normalized alpha is multiplied by n_fit in the Ridge penalty; "
                "effective df at a fixed normalized alpha differs by budget and "
                "feature family, so alpha=1000 boundary selections are near-mean "
                "readouts rather than comparable readout complexities."
            ),
            "p1_p2_status": "Preserved; P2-C is a sampling-design limitation, not a rescored result.",
        },
        "wall_seconds": float(time.monotonic() - start),
    }
    PRIVATE.mkdir(parents=True, exist_ok=True)
    write_json(P3_DIR / "P3_AUDIT.json", public, mode=0o644)
    write_json(PRIVATE / "analysis/p2c_sampling_audit_private.json", {
        "schema": "p3-audit-private-v1",
        "public_audit_sha256_inputs": {
            "P2_RESULTS_sha256": sha256_file(P2_DIR / "P2_RESULTS.json"),
        },
        "fold_structure": structure,
        "per_config_effective_df": private_rows,
    }, mode=0o600)
    return public


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    audit = run_audit(workers=args.workers)
    summary = {
        k: audit[k]
        for k in (
            "p2c_config_count", "p2c_allocation_replay",
            "p2c_sampling_design", "selected_alpha_audit",
        )
    }
    print(json.dumps(summary, indent=2)[:6000])
    print("P3_AUDIT.json written")


if __name__ == "__main__":
    main()
