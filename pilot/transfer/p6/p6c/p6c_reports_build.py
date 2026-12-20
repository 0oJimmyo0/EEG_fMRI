#!/usr/bin/env python3
"""Build public-safe P6-C reports/receipts/results/decision/bounded P6-D proposal.

Runs only after independent replay PASS. No private paths, private artifact
hashes, participant/scan identifiers, raw signals, targets or predictions are
written to Git; all scientific values are aggregate/descriptive public-safe.
"""
from __future__ import annotations

import datetime
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[3]
P6B1_DIR = WORKTREE / "pilot/transfer/p6/p6b1"
for _d in (str(HERE), str(P6B1_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from p6c_common import (
    ARCHITECTURES,
    ENCODER_IDS,
    ENCODER_SPECS,
    P6C_CONFIG_PATH,
    P6C_PREACCESS_FREEZE_PATH,
    P6CError,
    RANDOM_SEEDS,
    append_p6c_resource_event,
    assert_public_safe_text,
    load_json,
    measure_p6c_storage,
    sha256_file,
    verify_p6c_config,
    verify_p6c_preaccess_freeze,
    write_json,
)
from p6c_analysis import METRIC_NAMES, DIAG_NAMES, group_key_string


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fmt(x: Any, nd: int = 6) -> str:
    if x is None:
        return "None"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, (int, float)):
        return f"{float(x):.{nd}g}"
    return str(x)


def _write_text(path: Path, text: str) -> None:
    assert_public_safe_text(text)
    path.write_text(text, encoding="utf-8")
    os.chmod(path, 0o644)


def _refuse_existing(paths: list[Path]) -> None:
    for p in paths:
        if p.exists() or p.is_symlink():
            raise P6CError(f"refusing to overwrite existing public P6-C artifact {p.name}")


def main() -> int:
    started = time.monotonic()
    root = Path(os.environ["P6C_PRIVATE_ROOT"]).resolve()
    verify_p6c_config()
    verify_p6c_preaccess_freeze()
    cfg_sha = sha256_file(P6C_CONFIG_PATH)
    freeze_sha = sha256_file(P6C_PREACCESS_FREEZE_PATH)
    # Preconditions: cache, pilot, replay public receipts PASS.
    for nm, schema, decision in (
        ("P6C_CACHE_VERIFICATION_RECEIPT.json", "p6c-cache-verification-receipt-v1", "CACHE_VERIFICATION_PASS"),
        ("P6C_PILOT_VERIFICATION_RECEIPT.json", "p6c-pilot-verification-receipt-v1", "PILOT_VERIFICATION_PASS"),
        ("P6C_INDEPENDENT_REPLAY_RECEIPT.json", "p6c-independent-replay-receipt-v1", "INDEPENDENT_REPLAY_PASS"),
    ):
        p = HERE / nm
        if not p.is_file() or p.is_symlink():
            raise P6CError(f"required P6-C public receipt missing: {nm}")
        r = load_json(p)
        if r.get("schema") != schema or r.get("verification_passed") is not True or r.get("decision") != decision:
            raise P6CError(f"required P6-C receipt not PASS: {nm}")
        if nm != "P6C_INDEPENDENT_REPLAY_RECEIPT.json" and (r.get("config_sha256") != cfg_sha or r.get("preaccess_freeze_sha256") != freeze_sha):
            raise P6CError(f"required P6-C receipt binding mismatch: {nm}")
    replay_pub = load_json(HERE / "P6C_INDEPENDENT_REPLAY_RECEIPT.json")
    if replay_pub.get("config_sha256") != cfg_sha or replay_pub.get("preaccess_freeze_sha256") != freeze_sha:
        raise P6CError("independent replay receipt binding mismatch")
    # Private evidence.
    run_path = root / "results" / "production_run_private.json"
    score_path = root / "results" / "scoring_results_private.json"
    arrays_path = root / "results" / "scoring_arrays_private.npz"
    replay_priv_path = root / "replay" / "independent_replay_private.json"
    for p in (run_path, score_path, arrays_path, replay_priv_path):
        if not p.is_file() or p.is_symlink():
            raise P6CError("required private P6-C evidence missing")
    run = load_json(run_path); score = load_json(score_path); replay_priv = load_json(replay_priv_path)
    if (score.get("schema") != "p6c-scoring-private-v1" or score.get("production_run_receipt_sha256") != sha256_file(run_path)
            or score.get("scoring_arrays_private_sha256") != sha256_file(arrays_path)
            or replay_priv.get("verification_passed") is not True or replay_priv.get("decision") != "INDEPENDENT_REPLAY_PASS"
            or replay_priv.get("production_scoring_results_sha256") != sha256_file(score_path)
            or replay_priv.get("production_scoring_arrays_sha256") != sha256_file(arrays_path)):
        raise P6CError("private P6-C scoring/replay evidence binding invalid")
    extraction_records = {}
    for eid in ENCODER_IDS:
        p = root / "extraction" / f"{eid}.json"
        if not p.is_file() or p.is_symlink():
            raise P6CError("private extraction receipt missing")
        er = load_json(p)
        if er.get("schema") != "p6c-random-extraction-private-v1" or er.get("encoder_id") != eid or er.get("scan_count") != 15:
            raise P6CError("private extraction receipt invalid")
        extraction_records[eid] = er
    ledger_path = root / "receipts" / "resource_events_p6c.json"
    if not ledger_path.is_file():
        raise P6CError("resource ledger missing")
    ledger = load_json(ledger_path)
    storage = measure_p6c_storage(root)

    out_paths = [HERE / n for n in (
        "P6C_EXTRACTION_RECEIPT.json", "P6C_EXTRACTION_REPORT.md",
        "P6C_MATRIX_EXECUTION_RECEIPT.json", "P6C_MATRIX_EXECUTION_REPORT.md",
        "P6C_SCIENTIFIC_RESULTS.json", "P6C_SCIENTIFIC_DECISION.md",
        "P6C_FULL_RESOURCE_LEDGER.md", "P6C_P6D_SCOPE_PROPOSAL.md",
    )]
    _refuse_existing(out_paths)

    # ---------------- Extraction receipt/report ----------------
    total_files = 0; total_bytes = 0; worst_abs = 0.0; worst_rel = 0.0
    enc_ext_public = {}
    for eid in ENCODER_IDS:
        er = extraction_records[eid]
        sr = er["scan_receipts"]
        if len(sr) != 15 or not er.get("all_repeat_within_tolerance") or not er.get("all_support_checks_pass") or not er.get("model_state_unchanged"):
            raise P6CError("extraction receipt completeness failed")
        nfiles = 0; nbytes = 0
        for alias, r in sr.items():
            if r.get("target_source_opened") is not False or r.get("model_state_unchanged") is not True:
                raise P6CError("extraction scan receipt flags invalid")
            rep = r["repeat"]
            if rep.get("within_tolerance") is not True or rep.get("raw_waveforms_identical") is not True:
                raise P6CError("extraction repeat record invalid")
            worst_abs = max(worst_abs, float(rep["ordered4_max_abs_diff"]))
            worst_rel = max(worst_rel, float(rep["ordered4_max_rel_diff"]))
            nfiles += 1; nbytes += int(r["bytes"])
        total_files += nfiles; total_bytes += nbytes
        enc_ext_public[eid] = {
            "architecture": er["architecture"], "seed": er["seed"], "variant": er["variant"],
            "state_fingerprint_sha256": er["state_fingerprint_sha256"],
            "checkpoint_loaded": False, "tokenizer_quantizer_instantiated": False,
            "scans_extracted": 15, "repeat_all_scans_within_tolerance": True,
            "max_repeat_abs_diff": max(float(r["repeat"]["ordered4_max_abs_diff"]) for r in sr.values()),
            "max_repeat_rel_diff": max(float(r["repeat"]["ordered4_max_rel_diff"]) for r in sr.values()),
            "feature_shape": [501, 800], "feature_dtype": "float32", "finite": True,
            "support_frames_first_last": [33, 533], "support_frame_count": 501,
            "target_source_opened": False,
        }
    if total_files != 150:
        raise P6CError("extraction total cache files != 150")
    extraction_receipt = {
        "schema": "p6c-extraction-receipt-v1", "stage": "P6-C", "phase": "target_free_random_feature_extraction",
        "created_utc": _now(), "config_sha256": cfg_sha, "preaccess_freeze_sha256": freeze_sha,
        "encoders_extracted": 10, "training_scans_per_encoder": 15, "total_cache_files": 150,
        "total_cache_bytes": int(total_bytes), "all_target_free": True,
        "all_repeat_within_tolerance": True, "worst_repeat_max_abs_diff": float(worst_abs),
        "worst_repeat_max_rel_diff": float(worst_rel),
        "repeat_tolerances": {"F1": {"atol": 1e-4, "rtol": 1e-3}, "F2": {"atol": 1e-4, "rtol": 1e-3}},
        "support_geometry": {"support_frames_first_last": [33, 533], "support_frame_count": 501,
                             "channels_ordered_19": True, "pooling_ordered19ch_800d_float32": True},
        "model_state_fingerprints_match_task1": True, "no_checkpoint_or_tokenizer_loaded_random": True,
        "encoders": enc_ext_public, "development_access": False, "locked_test_access": False,
        "public_safe_receipt": True,
    }
    write_json(HERE / "P6C_EXTRACTION_RECEIPT.json", extraction_receipt, private=False)
    os.chmod(HERE / "P6C_EXTRACTION_RECEIPT.json", 0o644)
    ext_report = [
        "# P6-C — Target-Free Random Feature Extraction Report\n",
        f"Status: **PASS — extraction complete; target-free.** Created `{_now()}`. Config SHA-256 `{cfg_sha}`; pre-access freeze SHA-256 `{freeze_sha}`.\n",
        f"- Extracted 10 architecture-matched fully random downstream encoders (F1 CBraMod × seeds [11,23,47,89,137]; F2 LaBraM Base × same five seeds) on all 15 authorized training-role scan aliases: **150 feature cache files / {total_bytes:,} B**, each ordered19ch 800-d float32 support frames 33–533 inclusive (501 frames), finite, prefix-free, bound to Task-1/predeclared state fingerprints. No checkpoint, tokenizer/quantizer, pretrained tensor, or target value was loaded/opened in the random extraction path.\n",
        f"- Fresh-decode repeat extraction was performed on every scan/encoder; worst ordered4 repeat max abs `{worst_abs:.3e}` / max rel `{worst_rel:.3e}` within frozen tolerances; all repeated raw/support waveforms identical; every extraction support-geometry check (ordered 19 channels, 250 Hz→200 Hz timing, frames 8–574, support labels 41–541, finite source) passed; model states unchanged after inference; full independent cache verification follows before any readout.\n",
        "- Random cache dispatch uses explicit `encoder_id = <architecture>_random_seed<seed>` in every directory, file name, metadata and fit record, with predeclared model-state fingerprints; pretrained/random and cross-seed overlap is rejected (addresses historical P0 mixed-cache dispatch defect). All seeds were extracted and retained without selection.\n",
    ]
    _write_text(HERE / "P6C_EXTRACTION_REPORT.md", "\n".join(ext_report))

    # ---------------- Matrix execution receipt/report ----------------
    shard_receipts = run["shard_receipts"]
    if len(shard_receipts) != 40 or int(run["record_count"]) != 3840:
        raise P6CError("production matrix receipt counts invalid")
    matrix_receipt = {
        "schema": "p6c-matrix-execution-receipt-v1", "stage": "P6-C", "phase": "random_matrix_production",
        "created_utc": _now(), "config_sha256": cfg_sha, "preaccess_freeze_sha256": freeze_sha,
        "cache_verification_receipt_sha256": sha256_file(HERE / "P6C_CACHE_VERIFICATION_RECEIPT.json"),
        "pilot_verification_receipt_sha256": sha256_file(HERE / "P6C_PILOT_VERIFICATION_RECEIPT.json"),
        "encoders": 10, "allocations_per_encoder": 192, "task_universe_shards": 40,
        "records_per_shard": 96, "record_count": 3840,
        "matrix_counts_verified": run["matrix_counts_verified"],
        "artifact_bytes": int(run["artifact_bytes"]), "prediction_bytes": int(run["prediction_bytes"]),
        "workers": int(run["workers"]),
        "runtime": {k: v for k, v in run["runtime"].items() if k not in ("private_storage_current_p6c_root",)},
        "private_storage_current_p6c_root_bytes": int(storage["apparent_bytes"]),
        "fit_target_scope": run["fit_target_scope"],
        "held_scan_predictions_use_targets": False, "pretrained_p6b1_not_refit": True,
        "development_access": False, "locked_test_access": False,
        "private_evidence_hash_bindings_recorded_in_private_receipt": True,
        "public_safe_receipt": True,
    }
    write_json(HERE / "P6C_MATRIX_EXECUTION_RECEIPT.json", matrix_receipt, private=False)
    os.chmod(HERE / "P6C_MATRIX_EXECUTION_RECEIPT.json", 0o644)
    mat_report = [
        "# P6-C — Random Matrix Execution Report\n",
        f"Status: **PASS — exact frozen random matrix executed.** Created `{_now()}`. Config SHA-256 `{cfg_sha}`; pre-access freeze SHA-256 `{freeze_sha}`; cache verification SHA-256 `{matrix_receipt['cache_verification_receipt_sha256']}`; pilot verification SHA-256 `{matrix_receipt['pilot_verification_receipt_sha256']}`.\n",
        f"- Executed all **3,840 outer fit configurations / 5,760 inner fold partitions / 78,720 Ridge solves-or-equivalent** across 10 random encoders ×192 P6-C allocations (4 outer folds ×12 draws × budgets B1440/B720 × N3/N9) × Arms A/C through 40 encoder-universe private shards (96 records/shard): artifact bytes `{int(run['artifact_bytes']):,}`; prediction bytes `{int(run['prediction_bytes']):,}`. Held predictions are target-free; fitting used only the 12 lex-first training-role fit scans restricted per universe to its 9 outer-fit participants; no development/exposed-test access, no pretrained refit, no neural training.\n",
        f"- Runtime wall `{float(run['runtime']['wall_seconds']):.3f}` s with {int(run['workers'])} workers; allocated CPU `{float(run['runtime']['allocated_cpu_core_hours_wall_times_workers']):.6f}` core-h; GPU 0. All artifacts/predictions persisted only in the private P6-C namespace and verified before scoring.\n",
    ]
    _write_text(HERE / "P6C_MATRIX_EXECUTION_REPORT.md", "\n".join(mat_report))

    # ---------------- Scientific results (public-safe) ----------------
    # Strip any private hashes/paths from scoring results before publishing.
    common_ref_public = {}
    for u in ("0", "1", "2", "3"):
        s = score["common_reference_summary"][u]
        common_ref_public[u] = {k: v for k, v in s.items() if k != "variance_sha256_private"}
    groups_public = []
    for k in score["group_keys"]:
        groups_public.append({
            "group": k["group"], "variant": k["variant"], "architecture": k["architecture"],
            "seed": k["seed"], "arm": k["arm"], "pca_rank": k["pca_rank"],
            "budget": k["budget"], "n_participants": k["n_participants"],
        })
    cond_public = {}
    for ck, cond in score["condition_summaries"].items():
        cond_public[ck] = {k: v for k, v in cond.items() if k not in ("group_keys",)}
    reuse_public = {k: v for k, v in score["pretrained_reuse_verification"].items()
                    if k in ("p6b1_identity_hashes_verified", "p6b1_feature_caches_verified_aliases",
                             "p6b1_common_reference_denominator_match_all_universes",
                             "p6b1_pretrained_prediction_shards_verified", "records_rescored",
                             "scan_predictions_scored", "condition_groups_verified",
                             "metric_compare_elements", "rescoring_max_differences",
                             "reused_condition_groups", "pretrained_refit_performed")}
    scientific_results = {
        "schema": "p6c-scientific-results-v1", "stage": "P6-C",
        "title": "Architecture-matched fully random downstream controls for F1 CBraMod and F2 LaBraM Base on the existing NeuroBOLT discovery cohort",
        "created_utc": _now(),
        "config_sha256": cfg_sha, "preaccess_freeze_sha256": freeze_sha,
        "cache_verification_receipt_sha256": sha256_file(HERE / "P6C_CACHE_VERIFICATION_RECEIPT.json"),
        "pilot_verification_receipt_sha256": sha256_file(HERE / "P6C_PILOT_VERIFICATION_RECEIPT.json"),
        "independent_replay_receipt_sha256": sha256_file(HERE / "P6C_INDEPENDENT_REPLAY_RECEIPT.json"),
        "matrix_counts_verified": score["matrix_counts_verified"],
        "pre_score_validation": score["pre_score_validation"],
        "target_qa": score["target_qa"],
        "common_reference_summary_public": common_ref_public,
        "common_reference_denominator_match_p6b1": score["common_reference_denominator_match_p6b1"],
        "common_reference_fit_isolation": score["common_reference_fit_isolation"],
        "pretrained_reuse_verification_public": reuse_public,
        "metric_names": METRIC_NAMES, "diagnostic_names": DIAG_NAMES,
        "group_keys": groups_public,
        "condition_summaries": cond_public,
        "alpha_boundary_and_df_diagnostics": score["alpha_boundary_and_df_diagnostics"],
        "constant_weak_prediction_diagnostics": score["constant_weak_prediction_diagnostics"],
        "analysis_results": score["analysis_results"],
        "independent_replay": {
            "decision": replay_priv["decision"], "verification_passed": True,
            "counts": replay_priv["counts"], "max_differences": replay_priv["max_differences"],
            "pretrained_reuse_verification": {k: v for k, v in replay_priv["pretrained_reuse_verification"].items()
                                               if k in ("failures", "counts", "max_differences",
                                                        "common_reference_denominator_match_all_universes",
                                                        "reused_condition_groups_verified")},
        },
        "limitations": [
            "Only F1 CBraMod and F2 LaBraM Base on the existing 12-participant/15-training-scan discovery cohort; no confirmatory/FWER/causal/external/generalization claim.",
            "Fully random downstream encoding only: LaBraM pretraining used a separate VQ-NSP tokenizer only to generate pretraining targets; released downstream modeling_finetune forward uses TemporalConv patch embedding and does not instantiate/load vqnsp.pth; tokenizer-only/partially pretrained control is deferred/not primary.",
            "Seeds [11,23,47,89,137] are repeated initialization controls; no seed selection, no n=60 seed-level inflation; participant-level aggregation precedes seed averaging.",
            "Development partition CLOSED; former locked-test partition EXPOSED/unavailable (unavailable for independent confirmation); ACM MM sealed/reserved data isolated; F3 EEGPT/F4 REVE remain blocked; UBM/Brain-OF limitations preserved; P7-A1a TECHNICAL_NO_GO preserved.",
            "All results are descriptive; all seeds/null/contradictory findings are retained without post-hoc rescue. P6-D/P7 are not authorized; this report stops after P6-C.",
        ],
        "development_access": False, "locked_test_access": False,
        "public_safe_results": True,
    }
    sci_text = json.dumps(scientific_results, indent=2, sort_keys=True) + "\n"
    assert_public_safe_text(sci_text)
    (HERE / "P6C_SCIENTIFIC_RESULTS.json").write_text(sci_text, encoding="utf-8")
    os.chmod(HERE / "P6C_SCIENTIFIC_RESULTS.json", 0o644)

    # ---------------- Data-driven bounded scientific decision report ----------------
    ana = score["analysis_results"]
    lines = [
        "# P6-C — Scientific Decision Report (Bounded Descriptive Pretraining Controls)\n",
        f"Created `{_now()}`. Config SHA-256 `{cfg_sha}`; pre-access freeze SHA-256 `{freeze_sha}`; independent replay `INDEPENDENT_REPLAY_PASS` (receipt SHA-256 `{sha256_file(HERE / 'P6C_INDEPENDENT_REPLAY_RECEIPT.json')}`).\n",
        "## Scope and decision frame\n",
        "- Bounded P6-C scope: architecture-matched **fully random downstream** encoders for **F1 CBraMod** and **F2 LaBraM Base**, seeds `[11,23,47,89,137]`, on the existing 12-participant/15-training-scan NeuroBOLT discovery cohort; 192 P6-C allocations (4 outer folds ×12 draws × budgets B1440/B720 × N3/N9), Arms A (13-alpha nested selection) and C (fixed effective df ρ=0.01); 3,840 random outer fits / 5,760 inner partitions / 78,720 Ridge solves-or-equivalent; pretrained P6-B1 F1_ordered/F2_ordered reused read-only after identity/denominator/rescoring checks (16 condition groups, no refit).\n",
        "- Definitions: participant condition value averages held scans then 12 draws; `G_a(b) = NMSE(B,N3) - NMSE(B,N9)`; `J = G_pretrained - mean_seed(G_random)` with the five seeds averaged within participant first; per-seed `G_random` and `J_seed = G_pretrained - G_random_seed` are reported descriptively. Seeds are repeated initialization controls, not participants; no seed selection, no n=60 inflation, no confirmatory p-value/FWER gate, no causal/external/generalization claim. All seeds and negative/contradictory findings are reported without post-hoc rescue.\n",
        "## Primary pretraining-control contrasts (G, per-seed G_random, J)\n",
        "| Arch | Budget | Arm | G_pretrained mean (SD) | G_pretrained range | seed G_random means | seed J_seed means | J mean (SD) | J sorted participant values | participant negative/12 | J fold means u0..u3 | J per-draw range | J leave-one-seed-out range |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    decision_summary_rows = []
    for arch in ("F1", "F2"):
        for budget in (1440, 720):
            for arm in ("A", "C"):
                a = ana["architectures"][arch]["budgets"][f"B{budget}"]["arms"][arm]
                gp = a["G_pretrained"]; J = a["J"]
                seeds = [str(s) for s in RANDOM_SEEDS]
                gr_means = [a["G_random_by_seed"][s]["G_random"]["mean"] for s in seeds]
                j_means = [a["G_random_by_seed"][s]["J_seed"]["mean"] for s in seeds]
                decision_summary_rows.append((arch, budget, arm, a))
                lines.append(
                    f"| {arch} | B{budget} | {arm} | {_fmt(gp['mean'], 6)} ({_fmt(gp['sd_sample'], 4)}) | [{_fmt(gp['min'], 6)}, {_fmt(gp['max'], 6)}] | "
                    f"{', '.join(_fmt(x, 5) for x in gr_means)} | {', '.join(_fmt(x, 5) for x in j_means)} | "
                    f"{_fmt(J['mean'], 6)} ({_fmt(J['sd_sample'], 4)}) | [{', '.join(_fmt(x, 5) for x in J['sorted_anonymized_values'])}] | "
                    f"{J['negative_count']}/12 | {', '.join(_fmt(x, 5) for x in a['J_fold_means_universe0_to3'])} | "
                    f"[{_fmt(a['J_per_draw_range'][0], 5)}, {_fmt(a['J_per_draw_range'][1], 5)}] | "
                    f"[{_fmt(a['leave_one_seed_out']['J_loo_mean_range'][0], 5)}, {_fmt(a['leave_one_seed_out']['J_loo_mean_range'][1], 5)}] |"
                )
    lines += [
        "\n- Seed sensitivity (descriptive): seed J_seed mean SD/range across the five seeds: "
        + "; ".join(f"{arch}/B{budget}/{arm}: SD `{_fmt(a['seed_J_seed_mean_sd_sample'],4)}`, range `[{_fmt(a['seed_J_seed_mean_range'][0],5)}, {_fmt(a['seed_J_seed_mean_range'][1],5)}]`"
                    for arch, budget, arm, a in decision_summary_rows) + ". No seed was excluded or selected.\n",
        "## Absolute performance at N3/N9 (NMSE / Pearson r / evaluation-mean R²) and pretrained-minus-random differences\n",
        "| Arch | Budget | Arm | N | Pretrained NMSE | Pretrained r | Pretrained R² | mean-seed random NMSE | mean-seed random r | mean-seed random R² | pre-minus-mean-random NMSE | pre-minus-mean-random r | pre-minus-mean-random R² |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for arch in ("F1", "F2"):
        for budget in (1440, 720):
            for arm in ("A", "C"):
                a = ana["architectures"][arch]["budgets"][f"B{budget}"]["arms"][arm]
                for nl in ("N3", "N9"):
                    am = a["absolute_metrics"][nl]
                    def get_pre(name): return am["pretrained"][name]["mean"]
                    def get_rand(name): return am["random_seed_aggregated_participant"][name]["mean"]
                    def get_diff(name): return am["pretrained_minus_random"]["aggregated"][name]["mean"]
                    lines.append(
                        f"| {arch} | B{budget} | {arm} | {nl} | {_fmt(get_pre('common_reference_nmse'))} | {_fmt(get_pre('pearson_r'))} | {_fmt(get_pre('r2_eval'))} | "
                        f"{_fmt(get_rand('common_reference_nmse'))} | {_fmt(get_rand('pearson_r'))} | {_fmt(get_rand('r2_eval'))} | "
                        f"{_fmt(get_diff('common_reference_nmse'))} | {_fmt(get_diff('pearson_r'))} | {_fmt(get_diff('r2_eval'))} |"
                    )
    lines += [
        "\n- Full per-seed absolute metric means, seed ranges/SDs, all 13 metric summaries (including raw MSE, bias, prediction/target variance, budget-local NMSE, MSE decomposition terms B2/A2/U/S2/R) and sorted participant values are in `P6C_SCIENTIFIC_RESULTS.json` (`analysis_results.architectures.*.budgets.*.arms.*.absolute_metrics`); per-seed pretrained-minus-random differences and ranges/SDs are recorded there as well.\n",
        "## Diagnostics: alpha boundaries, achieved df, prediction variance, constant/weak predictions\n",
        "| Arch | Budget | Arm | N | Encoder | alpha boundary lower/1e3/1e4/1e5/interior | achieved df min..max (median) | df/n_fit range | constant/near-constant/weak roi fraction |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for arch in ("F1", "F2"):
        for budget in (1440, 720):
            for arm in ("A", "C"):
                a = ana["architectures"][arch]["budgets"][f"B{budget}"]["arms"][arm]
                for nl in ("N3", "N9"):
                    alpha_block = a["alpha_boundary_and_df_diagnostics"][nl]
                    diag_block = a["constant_weak_prediction_diagnostics"][nl]
                    entries = [("pretrained", alpha_block.get("pretrained"), diag_block.get("pretrained"))]
                    for seed in RANDOM_SEEDS:
                        entries.append((f"random_seed{seed}", alpha_block.get("random_by_seed", {}).get(str(seed)),
                                        diag_block.get("random_by_seed", {}).get(str(seed))))
                    for label, al, dg in entries:
                        if al is None:
                            lines.append(f"| {arch} | B{budget} | {arm} | {nl} | {label} | diagnostic unavailable | - | - | - |")
                            continue
                        fracs = "constant/near/weak=" + "/".join(_fmt(dg[dn]["fraction_of_scan_rois"], 3) for dn in DIAG_NAMES) if dg else "NA"
                        lines.append(
                            f"| {arch} | B{budget} | {arm} | {nl} | {label} | {al['boundary_lower_1e-7_count']}/{al['boundary_historical_upper_1e3_count']}/{al['boundary_intermediate_1e4_count']}/{al['boundary_extended_upper_1e5_count']}/{al['interior_count']} | "
                            f"{_fmt(al['achieved_df_min'], 4)}..{_fmt(al['achieved_df_max'], 4)} ({_fmt(al['achieved_df_median'], 4)}) | "
                            f"[{_fmt(al['achieved_df_fraction_min'], 4)}, {_fmt(al['achieved_df_fraction_max'], 4)}] | {fracs} |"
                        )
    # Summarize null/contradictory findings automatically.
    n_cells = 0; n_j_pos = 0; n_j_neg = 0; n_mixed_participant = 0; n_seed_inconsistent = 0
    n_nullish = 0; n_alpha_boundary = 0
    for arch in ("F1", "F2"):
        for budget in (1440, 720):
            for arm in ("A", "C"):
                a = ana["architectures"][arch]["budgets"][f"B{budget}"]["arms"][arm]
                J = a["J"]; n_cells += 1
                if J["mean"] > 0: n_j_pos += 1
                elif J["mean"] < 0: n_j_neg += 1
                if J["negative_count"] > 0 and J["positive_count"] > 0: n_mixed_participant += 1
                j_means = [a["G_random_by_seed"][str(s)]["J_seed"]["mean"] for s in RANDOM_SEEDS]
                if not (all(x > 0 for x in j_means) or all(x < 0 for x in j_means)): n_seed_inconsistent += 1
                if abs(J["mean"]) < 0.01: n_nullish += 1
    for arch in ("F1", "F2"):
        for seed in RANDOM_SEEDS:
            for arm in ("A", "C"):
                for budget in (1440, 720):
                    for n in (3, 9):
                        k = group_key_string({"group": "random", "variant": f"{arch}_random_seed{seed}", "arm": arm,
                                              "pca_rank": None, "budget": budget, "n_participants": n})
                        al = score["alpha_boundary_and_df_diagnostics"].get(k, {})
                        if (al.get("boundary_lower_1e-7_count", 0) + al.get("boundary_historical_upper_1e3_count", 0)
                                + al.get("boundary_intermediate_1e4_count", 0) + al.get("boundary_extended_upper_1e5_count", 0)) > 0:
                            n_alpha_boundary += 1
    lines += [
        "\n## All-seed / null / contradictory summary (automatic, descriptive)\n",
        f"- Across the 8 architecture × budget × arm cells, J mean was positive in {n_j_pos} and negative in {n_j_neg}; participant values were mixed-sign in {n_mixed_participant}/8 cells; per-seed J_seed means were not uniformly same-sign across all five seeds in {n_seed_inconsistent}/8 cells; |J mean| < 0.01 in {n_nullish}/8 cells. No seed or condition was dropped, and no cell is rescued or suppressed.\n",
        f"- Random-encoder alpha boundary hits (any lower/1e3/1e4/1e5 grid endpoint) occurred in {n_alpha_boundary}/80 random condition groups; exact boundary/df/prediction-variance/constant-weak diagnostics are in `P6C_SCIENTIFIC_RESULTS.json` and summarized above (including per-hit counts, achieved df and df/n_fit ranges).\n",
        "- Bounded decision: P6-C is technically complete and independently replayed; the descriptive contrasts above characterize whether and how fully random initialization of F1 CBraMod and F2 LaBraM Base reproduces the pretrained P6-B1 representation-allocation interaction on this discovery cohort, with all seeds and contradictory/null patterns retained. No confirmatory, causal, external-validity, four-architecture (F3/F4 blocked), M1/M2 pretraining-specific, or tokenizer-only claim is made. P6-D is **not authorized or executed** here; a bounded proposal is provided separately.\n",
        "## Mandatory limitations and stop boundary\n",
        "- F1/F2 only; discovery cohort only; fully random downstream encoding only (LaBraM released forward does not instantiate/load VQ-NSP tokenizer; tokenizer-only control deferred/not primary). Development CLOSED; former locked-test EXPOSED/unavailable; ACM MM isolated; F3/F4 blocked; UBM/Brain-OF limitations and P7-A1a `TECHNICAL_NO_GO` preserved. Seeds are repeated initialization controls; no seed selection/no n=60 inflation; no confirmatory/FWER/causal/external claim. **STOP after P6-C; P6-D/P7 NOT AUTHORIZED.**\n",
    ]
    _write_text(HERE / "P6C_SCIENTIFIC_DECISION.md", "\n".join(lines))

    # ---------------- Full resource ledger ----------------
    events = ledger.get("events", [])
    cap_cpu = 12.0; cap_gpu = 4.0; cap_storage = 10_000_000_000
    cum_cpu = float(ledger.get("cumulative_allocated_cpu_core_hours", 0.0))
    cum_gpu = float(ledger.get("cumulative_allocated_gpu_hours", 0.0))
    led_lines = [
        "# P6-C — Full Resource Ledger\n",
        f"Created `{_now()}`. Cumulative caps include every P6-C Task-0/1 synthetic, failed verification attempt, independent verification, extraction, cache verification, pilot verification, production matrix, scoring, independent replay, report-build and closeout event. Caps: CPU ≤12 allocated core-hours; A6000 GPU ≤4 GPU-hours (max one concurrent, each GPU job ≤30 min); peak new P6-C private storage ≤10,000,000,000 B; zero new payload/checkpoint/source/dependency downloads; zero new checkpoints; zero neural training/fine-tuning; zero shared-environment edits; ACM MM isolated.\n",
        "## Recorded P6-C private resource events (all counted)\n",
        "| Phase | Job | Slurm job id | Wall seconds | Allocated CPU core-hours | Allocated GPU hours | Success |",
        "|---|---|---|---|---|---|---|",
    ]
    for e in events:
        led_lines.append(f"| {e.get('phase')} | {e.get('job')} | {e.get('slurm_job_id')} | {float(e.get('wall_seconds', 0.0)):.3f} | {float(e.get('allocated_cpu_core_hours', 0.0)):.6f} | {float(e.get('allocated_gpu_hours', 0.0)):.6f} | {e.get('success')} |")
    led_lines += [
        f"\n- Recorded events: {len(events)}; cumulative allocated CPU `{cum_cpu:.6f}` / 12 core-h (headroom `{12.0 - cum_cpu:.6f}`); cumulative A6000 GPU `{cum_gpu:.6f}` / 4 GPU-h (headroom `{4.0 - cum_gpu:.6f}`); current private P6-C root storage `{int(storage['apparent_bytes']):,}` B / 10,000,000,000 B (headroom `{10_000_000_000 - int(storage['apparent_bytes']):,}` B); files {int(storage['file_count'])}.\n",
        "- Failed/superseded attempts explicitly counted: Task-1 independent verification attempt 1 (test-assertion string mismatch only; no real data; preserved under attempt1-failed receipt/report and private attempt record) and its rerun PASS; all other jobs succeeded. Max concurrent A6000 GPU was 1 (P6-C GPU jobs submitted sequentially; CPU jobs used no GPU). Zero downloads/new checkpoints/neural training/fine-tuning/shared-env edits/ACM MM modifications. Report-build and closeout verification (fresh tests and public-safety/consistency checks) append their own small single-core events after this table is generated; final authoritative cumulative totals including those events are recorded in `P6C_FINAL_EXECUTION_RECEIPT.json`.\n",
    ]
    _write_text(HERE / "P6C_FULL_RESOURCE_LEDGER.md", "\n".join(led_lines))

    # ---------------- Bounded P6-D scope proposal (not executed) ----------------
    proposal = [
        "# P6-C — Bounded P6-D Scope Proposal (NOT AUTHORIZED; NOT EXECUTED)\n",
        f"Created `{_now()}`. **Status: proposal only; P6-D/P7 remain NOT AUTHORIZED; stop after P6-C.** No commands/data/experiments from this proposal were executed.\n",
        "## Basis from P6-C\n",
        "- P6-C completed architecture-matched fully random downstream controls for F1 CBraMod and F2 LaBraM Base (five seeds each) on the existing 12-participant/15-training-scan discovery cohort, reusing verified P6-B1 pretrained F1_ordered/F2_ordered results only after identity/denominator/rescoring checks, with independent complete-matrix replay PASS. All seeds/null/contradictory findings are reported in `P6C_SCIENTIFIC_RESULTS.json` and `P6C_SCIENTIFIC_DECISION.md`.\n",
        "## Proposed bounded P6-D options (requiring separate explicit researcher authorization and fresh pre-access freeze)\n",
        "- **Option D1 (analysis-only extension, no new data/GPU):** post-P6-C sensitivity synthesis restricted to the discovery cohort, e.g. reporting the descriptive F1/F2 J/G consistency patterns alongside P6-B1 representation-allocation findings, with no new inferential gate, no seed selection, no change to P6-C results. Estimated CPU ≤2 core-h; GPU 0; storage ≤2 GB.\n",
        "- **Option D2 (authored method note / public-safe technical report):** consolidate P6-A1/P6-B0/P6-B1/P6-C methodological contracts, initialization/tokenizer audit, independent verification and limitations into a technical report without new experiments or claims; CPU ≤2 core-h; GPU 0; storage ≤1 GB.\n",
        "- **Explicitly deferred/not proposed now:** tokenizer-only/partially pretrained LaBraM control (P6-C primary control is fully random downstream encoding; LaBraM released forward does not instantiate/load VQ-NSP tokenizer; any tokenizer-only control would be a separate hypothesis with fresh freeze), F3 EEGPT / F4 REVE (technical/license blockers unchanged), new external/confirmatory cohorts (development CLOSED; former locked-test EXPOSED/unavailable; ACM MM isolated), P7 (P7-A1a `TECHNICAL_NO_GO` preserved).\n",
        "## Mandatory guards for any future stage\n",
        "- No P6-D/P7 execution without explicit researcher authorization recorded in `CURRENT_STAGE.md` before real-data access; preserve all P6-B1/P6-C artifacts byte-identically; keep private arrays/predictions/targets/logs outside Git; zero downloads/new checkpoints/neural training/shared-env edits/ACM MM modifications unless separately authorized; report all seeds/negative/contradictory findings without rescue. **STOP at P6-C.**\n",
    ]
    _write_text(HERE / "P6C_P6D_SCOPE_PROPOSAL.md", "\n".join(proposal))

    append_p6c_resource_event(root, {
        "phase": "p6c_reports_build", "job": "p6c_reports_build",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(time.monotonic() - started),
        "allocated_cpu_core_hours": float((time.monotonic() - started) / 3600.0), "allocated_gpu_hours": 0.0,
        "success": True, "error": None,
    })
    print(json.dumps({"status": "PASS", "phase": "p6c_public_reports_build",
                      "outputs": sorted(p.name for p in out_paths),
                      "scientific_results_bytes": int((HERE / "P6C_SCIENTIFIC_RESULTS.json").stat().st_size)},
                     sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
