"""TIL-1H H2.3.4: Aggregate official ERM baseline execution/evaluation receipts and Gate H2 status."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

HAC_ROOT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1h-hac")
EVAL_DIR = HAC_ROOT / "results/official_erm"
OUT_PUBLIC = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1h-results/hac_official_erm_baseline_completion_v1.json")
OUT_PRIVATE = EVAL_DIR / "baseline_completion_v1.json"

CONFIGS = {
    "HAC_LODO_AC_TO_HUMAN": {"run_name": "til1h_erm_AC_TO_HUMAN_seed0", "sources": ["animal", "cartoon"], "target": "human"},
    "HAC_LODO_HC_TO_ANIMAL": {"run_name": "til1h_erm_HC_TO_ANIMAL_seed0", "sources": ["human", "cartoon"], "target": "animal"},
    "HAC_LODO_HA_TO_CARTOON": {"run_name": "til1h_erm_HA_TO_CARTOON_seed0", "sources": ["human", "animal"], "target": "cartoon"},
}
PUBLISHED_REFERENCE = {
    "source": "https://arxiv.org/html/2605.06643 Table 1 ERM Video+Audio HAC row",
    "config_order": ["HAC_LODO_AC_TO_HUMAN", "HAC_LODO_HC_TO_ANIMAL", "HAC_LODO_HA_TO_CARTOON"],
    "values_by_config": {
        "HAC_LODO_AC_TO_HUMAN": 75.91,
        "HAC_LODO_HC_TO_ANIMAL": 77.48,
        "HAC_LODO_HA_TO_CARTOON": 53.40,
    },
    "mean": 68.93,
    "metric": "published benchmark accuracy (%) under paper hyperparameter-selection/3-seed protocol; not a reproduction target and not used to set a post-hoc tolerance",
}


def main() -> None:
    eval_receipts: dict[str, Any] = {}
    per_config: dict[str, Any] = {}
    all_ok = True
    official_accs, til_accs = [], []
    for cid, meta in CONFIGS.items():
        p = EVAL_DIR / f"{cid}_eval_v1.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing evaluation receipt {p}")
        ej = json.loads(p.read_text(encoding="utf-8"))
        if ej.get("config_id") != cid or ej.get("run_name") != meta["run_name"] or ej.get("sources") != meta["sources"] or ej.get("target") != meta["target"]:
            raise ValueError(f"Evaluation config mismatch for {cid}")
        log = ej["official_training_log"]
        checks = {
            "eval_all_checks_passed": bool(ej.get("all_checks_passed", False)),
            "checkpoint_states_loaded_exact": bool(all(ej["checkpoint_loaded_states_exact"].values())),
            "official_log_20_epochs": bool(int(log["n_epochs_observed"]) == 20),
            "final_epoch_19": bool(int(log["final_epoch"]) == 19),
            "combined_accuracy_matches_final_log": bool(ej["checkpoint_log_consistency"]["final_epoch_combined_accuracy_matches_log"]),
            "combined_loss_matches_final_log": bool(ej["checkpoint_log_consistency"]["final_epoch_combined_official_weighted_loss_matches_log"]),
            "metric_definition_top1": bool("top-1" in log["metric_definition"] and "not balanced" in log["metric_definition"]),
            "official_selection_source_val_not_target": bool("target accuracy does not select checkpoint" in log["selection_semantics"]),
        }
        config_ok = bool(all(checks.values()))
        all_ok = all_ok and config_ok
        official_accs.append(float(log["best_test_accuracy_official_combined_protocol"]))
        til_accs.append(float(ej["til_compatible_target_test_only_final_epoch_eval"]["accuracy_top1"]))
        eval_receipts[cid] = {
            "eval_receipt_path": str(p),
            "run_name": meta["run_name"],
            "sources": meta["sources"],
            "target": meta["target"],
            "checkpoint_sha256": ej["checkpoint_sha256"],
            "log_sha256": log["log_sha256"],
            "checks": checks,
            "official_protocol_reference_result": {
                "metric": "top-1 classification accuracy on official target combined (test+train) split at source-val-selected best epoch",
                "best_epoch_from_log": log["best_epoch_from_log"],
                "best_val_accuracy": log["best_val_accuracy"],
                "best_val_loss": log["best_val_loss"],
                "best_test_accuracy_combined": log["best_test_accuracy_official_combined_protocol"],
                "final_epoch": log["final_epoch"],
                "selection_semantics": log["selection_semantics"],
            },
            "til_compatible_fixed_final_epoch_target_test_only_result": {
                "metric": "top-1 classification accuracy (and exact sample-weighted mean CE loss) on official target test split only using predeclared final-epoch checkpoint (no target selection)",
                **ej["til_compatible_target_test_only_final_epoch_eval"],
            },
            "final_epoch_checkpoint_on_target_combined": ej["official_combined_final_epoch_eval"],
            "checkpoint_log_consistency": ej["checkpoint_log_consistency"],
            "published_reference_accuracy_percent": PUBLISHED_REFERENCE["values_by_config"][cid],
        }

    completion = {
        "schema_version": "til1h_hac_official_erm_baseline_completion_v1",
        "status": "PASS" if all_ok else "FAIL",
        "gate_h2_passed": bool(all_ok),
        "experiment_label": "Single-seed official-recipe ERM reference execution (default 20 epochs, seed 0; not a multi-trial published reproduction claim)",
        "official_dataset_revision": "799cccce4d335a6ff44654ee7d18220802edefb4",
        "official_reference_revision": "82180e88b18004c8a21de79c02d7044424b0cbb9",
        "official_script_sha256": "dd0fdb99a8f8aa5cc587460f4f51554804a121636fd31059f9a089b9841a0e5d",
        "official_dataloader_sha256": "dd844436e03a01bd970a33a6dd350b24f8b29a479ae0a009bbcafd8f86286281",
        "configs": eval_receipts,
        "summary": {
            "official_protocol_best_target_combined_accuracy_mean_over_3_configs": float(sum(official_accs) / len(official_accs)),
            "official_protocol_best_target_combined_accuracy_by_config": {cid: eval_receipts[cid]["official_protocol_reference_result"]["best_test_accuracy_combined"] for cid in CONFIGS},
            "til_compatible_final_epoch_target_test_only_accuracy_mean_over_3_configs": float(sum(til_accs) / len(til_accs)),
            "til_compatible_final_epoch_target_test_only_accuracy_by_config": {cid: eval_receipts[cid]["til_compatible_fixed_final_epoch_target_test_only_result"]["accuracy_top1"] for cid in CONFIGS},
            "published_reference_accuracy_mean_percent": PUBLISHED_REFERENCE["mean"],
        },
        "published_reference": PUBLISHED_REFERENCE,
        "protocol_differences_and_notes": [
            "Official protocol is distinct from frozen-feature TIL: it trains SlowFast layer4/head + AudioAttGenModule 512-D branch end-to-end with a newly initialized 7-class MLP; AVENet is frozen.",
            "Official target evaluation combines official target test + target train (source=False); primary TIL protocol evaluates target official test only.",
            "Official log selection chooses the epoch by source-domain official-test validation accuracy; target accuracy does not select checkpoints. The TIL-compatible diagnostic uses a predeclared final-epoch checkpoint on target test only.",
            "Official metric is overall top-1 accuracy, not balanced accuracy.",
            "DataLoader num_workers was set to 16 (official CLI default 4) to fit Slurm/GPU wall-time resource ceilings; no optimization/training/evaluation hyperparameter was changed.",
            "Runtime compatibility patches (official train_ERM.py/dataloader_HAC.py unmodified on disk) resolve installed mmaction==0.13.0 / NumPy>=1.24 mismatches; see H2.3 report and preflight receipt.",
            "Published 75.91/77.48/53.40 mean 68.93% refers to the paper's multi-trial/3-seed protocol; this execution is single-seed default recipe and is not a reproduction claim.",
        ],
    }
    OUT_PUBLIC.parent.mkdir(parents=True, exist_ok=True)
    OUT_PUBLIC.write_text(json.dumps(completion, indent=2), encoding="utf-8")
    OUT_PRIVATE.parent.mkdir(parents=True, exist_ok=True)
    OUT_PRIVATE.write_text(json.dumps(completion, indent=2), encoding="utf-8")
    print(json.dumps({"status": completion["status"], "gate_h2_passed": completion["gate_h2_passed"], "summary": completion["summary"]}, indent=2))
    if not completion["gate_h2_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
