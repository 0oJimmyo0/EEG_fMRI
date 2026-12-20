"""A2-M M2 official baseline/model-selection fidelity audit (static source/artifact only).

Identifies the NeurIPS 2023 MUStARD modality grouping, PID BATCH estimator
configuration, fusion architectures and model-selection procedure from pinned
official sources. No fitting, scoring, GPU execution, or real-data notebook
execution is performed.
"""

from __future__ import annotations

import argparse
import csv
import json
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2m_common as common  # noqa: E402


def _notebook_cells(path: Path) -> list[dict[str, Any]]:
    nb = json.loads(path.read_text(encoding="utf-8"))
    return nb.get("cells", [])


def _notebook_source_text(path: Path) -> str:
    return "\n".join("".join(c.get("source", [])) for c in _notebook_cells(path))


def _notebook_outputs_text(path: Path) -> str:
    out = []
    for c in _notebook_cells(path):
        for o in c.get("outputs", []):
            txt = o.get("text") or o.get("data", {}).get("text/plain", "")
            if isinstance(txt, list):
                txt = "".join(txt)
            out.append(str(txt))
    return "\n".join(out)


def run(stage: Path, public_receipt: Path) -> dict[str, Any]:
    t0 = time.time()
    common.require_scope_and_plan(stage)
    prov_path = common.PUBLIC_RECEIPT_DIR / "A2M_PROVENANCE_RECEIPT.json"
    partition_path = common.PUBLIC_RECEIPT_DIR / "A2M_BENCHMARK_PARTITION_AUDIT_RECEIPT.json"
    if not prov_path.is_file() or not partition_path.is_file():
        raise FileNotFoundError("A2-M provenance or partition receipt missing")
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    partition = json.loads(partition_path.read_text(encoding="utf-8"))
    if prov.get("status") != "A2M_PROVENANCE_AUDIT_COMPLETED_WITH_DOCUMENTED_LIMITATIONS":
        raise ValueError("A2-M provenance receipt status mismatch")

    # --- MultiBench official processed MUStARD modality order / label convention ---
    mb_loader = (common.MULTIBENCH_REF_DEFAULT / "datasets/affect/get_data.py").read_text(encoding="utf-8")
    mb_checks = {
        "affectdataset_uses_vision_audio_text_arrays": all(
            s in mb_loader for s in (
                "vision = torch.tensor(self.dataset['vision'][ind])",
                "audio = torch.tensor(self.dataset['audio'][ind])",
                "text = torch.tensor(self.dataset['text'][ind])",
            )
        ),
        "affectdataset_returns_vision_audio_text_ind_label": "tmp = [vision, audio, text, ind, label]" in mb_loader and "return tmp" in mb_loader,
        "drop_entry_text_sum_zero_rule": 'if k.sum() == 0:' in mb_loader and 'dataset[modality] = np.delete(dataset[modality], drop, 0)' in mb_loader,
        "sarcasm_label_convention_positive_gt_zero": "if data_type in ['mosi', 'mosei', 'sarcasm']:" in mb_loader and "if flag > 0:" in mb_loader and "return [[1]]" in mb_loader and "return [[0]]" in mb_loader,
        "sarcasm_default_task_none_sets_plusminus_1": "if self.data_type == 'humor' or self.data_type == 'sarcasm':" in mb_loader and "if (self.task == None) or (self.task == 'regression'):" in mb_loader,
        "znorm_optional_default_false": "z_norm=False" in mb_loader and "if self.z_norm:" in mb_loader,
        "get_dataloader_default_batch32": "batch_size: int = 32" in mb_loader and "max_seq_len=50" in mb_loader,
        "aligned_first_nonzero_text_trim_rule": "start = text.nonzero(as_tuple=False)[0][0]" in mb_loader and "vision = vision[start:].float()" in mb_loader and "audio = audio[start:].float()" in mb_loader and "text = text[start:].float()" in mb_loader,
        "sarcasm_is_data_type_alias": "sarcasm" in mb_loader and "data_type='mosi'" in mb_loader,
    }
    if not all(mb_checks.values()):
        raise ValueError(f"MultiBench source checks failed: {mb_checks}")
    mb_loading = {
        "official_reference": "MultiBench/datasets/affect/get_data.py",
        "official_commit": common.EXPECTED_MULTIBENCH_COMMIT,
        "modality_index_order_in_loader": {"0": "vision", "1": "audio", "2": "text"},
        "feature_dimensions_in_acquired_sarcasm_pkl": common.MODALITY_DIMENSIONS,
        "modality_pair_grouping_inferred": {
            k: list(v) for k, v in common.MODALITY_PAIR_NAMES.items()
        },
        "modality_pair_mapping_explicit_named_table_in_pid_repo": False,
        "modality_pair_mapping_basis": "MultiBench Affectdataset returns [vision, audio, text, ind, label] in order indices 0/1/2; PID bounds_real notebook names modality pairs vision_text/vision_audio/audio_text; PID results.csv abbreviates pairs 01/02/12; frozen A2-M convention is 01=vision+audio, 02=vision+text, 12=audio+text with explicit code-derived provenance caveat.",
        "official_multibench_mustard_split_sizes": {"train": 414, "valid": 138, "test": 138},
        "official_loader_drops_text_empty_3_rows": True,
        "official_multibench_loader_has_no_extreme_vision_filter": True,
        "underlying_371_81_300_feature_extractor_lineage_documented": False,
        "official_mustard_repo_feature_spaces": {
            "audio_features_p": "librosa MFCC 13 + delta 13 + mel 128 + delta 128 + spectral centroid 1 = 283-D per frame, variable time length; official extract_audio_features.py",
            "bert_text_features": "BERT-base uncased 4-layer average CLS token embedding 768-D; external BERT_text_features.zip 565,821,676 B not acquired",
            "visual_resnet_pool5": "ResNet-152 pool5 2048-D per frame; external HDF5 releases total 2,658,314,480 B not acquired",
            "glove_dictionary": "glove_full_dict.p 300-D word vectors for official SVM text path",
        },
        "official_multibench_cache_is_not_interchangeable_with_mustard_repo_raw_features": True,
    }

    # --- Official MUStARD SVM baseline/config/split audit ---
    mustard_cfg = (common.MUSTARD_REF_DEFAULT / "config.py").read_text(encoding="utf-8")
    mustard_loader = (common.MUSTARD_REF_DEFAULT / "data_loader.py").read_text(encoding="utf-8")
    mustard_train = (common.MUSTARD_REF_DEFAULT / "train_svm.py").read_text(encoding="utf-8")
    mustard_checks = {
        "svm_rbf_classifier": "svm.SVC(C=config.svm_c, gamma=\"scale\", kernel=\"rbf\")" in mustard_train,
        "weighted_f1_metric_in_classification_report": "classification_report(y_true, y_pred" in mustard_train and "f1-score" in mustard_train,
        "stratified_kfold_5": "StratifiedKFold(n_splits=splits, shuffle=True)" in mustard_loader and "splits: int = 5" in mustard_loader,
        "official_split_indices_file_loaded": "INDICES_FILE = \"data/split_indices.p\"" in mustard_loader and "self.split_indices = pickle_loader(self.INDICES_FILE)" in mustard_loader,
        "speaker_independent_code_tests_friends": 'if data[self.SHOW_ID] == "FRIENDS":' in mustard_loader and "self.test_ind_si.append(i)" in mustard_loader,
        "speaker_independent_docstring_conflict": "Train: Friends, TGG, Sa" in mustard_loader and "Test: TBBT" in mustard_loader,
        "speaker_dependent_and_independent_config_classes": "class SpeakerDependentTConfig" in mustard_cfg and "class SpeakerIndependentTConfig" in mustard_cfg,
    }
    if not all(mustard_checks.values()):
        raise ValueError(f"Official MUStARD source checks failed: {mustard_checks}")
    official_mustard_baseline = {
        "official_reference": "MUStARD train_svm.py/config.py/data_loader.py",
        "official_commit": common.EXPECTED_OFFICIAL_MUSTARD_COMMIT,
        "exact_reproduction_status": "NOT_EXECUTED_AUDIT_ONLY_BLOCKED_BY_MISSING_OR_OVERSIZED_OFFICIAL_PREEXTRACTED_FEATURES_AND_UNVERIFIED_EXECUTION",
        "classifier": "sklearn SVM SVC(C=config.svm_c, gamma=scale, kernel=rbf) with optional StandardScaler pipeline",
        "evaluation": "official 5-fold stratified CV via saved data/split_indices.p with weighted F1 / classification report; speaker-independent mode calls show-based FRIENDS-vs-rest split",
        "feature_files_present_in_clone": ["data/sarcasm_data.json", "data/split_indices.p", "data/audio_features.p", "data/glove_full_dict.p", "data/bert-input.txt"],
        "external_feature_files_not_acquired": ["BERT_text_features.zip (565,821,676 B)", "visual context_final/resnet_pool5.hdf5 (1,928,098,936 B)", "visual utterances_final/resnet_pool5.hdf5 (730,215,544 B)", "mmsd_raw_data.zip (1,403,183,019 B, prohibited raw footage)"],
        "script_checks": mustard_checks,
        "speaker_independent_split_conflict": "Implementation tests show==FRIENDS (356 rows) vs rest (334); docstring states Train Friends/TGG/Sa, Test TBBT. Do not call this exact speaker-independent split without resolving with authors.",
    }

    # --- Official PID NeurIPS-2023 results.csv + model-selection notebook audit ---
    csv_path = common.PID_REF_DEFAULT / "synthetic/model_selection/results.csv"
    rows_csv = list(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    if not rows_csv:
        raise ValueError("PID results.csv empty")
    headers = list(rows_csv[0].keys())
    by_dataset: dict[str, list[dict[str, Any]]] = {}
    for r in rows_csv:
        ds = str(r.get("dataset", "")).strip()
        model = str(r.get(" model", r.get("model", ""))).strip()
        by_dataset.setdefault(ds, []).append({
            "model": model,
            "R": float(r.get(" R", r.get("R", ""))),
            "U1": float(r.get(" U1", r.get("U1", ""))),
            "U2": float(r.get(" U2", r.get("U2", ""))),
            "S": float(r.get(" S", r.get("S", ""))),
            "acc": float(r.get(" acc", r.get("acc", ""))),
        })
    sarcasm_rows = {}
    for ds in ("sarcasm01", "sarcasm02", "sarcasm12"):
        if ds not in by_dataset:
            raise ValueError(f"Missing {ds} in PID results.csv")
        entries = by_dataset[ds]
        dataset_entries = [x for x in entries if x["model"] == "dataset"]
        method_entries = [x for x in entries if x["model"] != "dataset"]
        if len(dataset_entries) != 1 or not method_entries:
            raise ValueError(f"Unexpected PID results structure for {ds}")
        sarcasm_rows[ds] = {
            "modality_pair_inferred": list(common.MODALITY_PAIR_NAMES[ds]),
            "dataset_pid_estimate_row": dataset_entries[0],
            "method_rows": {x["model"].lower(): x for x in method_entries},
            "method_names_present": sorted(x["model"] for x in method_entries),
            "best_accuracy_method_and_value": sorted(
                [(x["acc"], x["model"].lower()) for x in method_entries]
            )[-1],
            "n_method_rows": len(method_entries),
        }
    for ds, rec in sarcasm_rows.items():
        if "dataset_pid_estimate_row" not in rec or "method_rows" not in rec:
            raise ValueError(f"Missing PID extraction for {ds}")
    model_sel_nb_path = common.PID_REF_DEFAULT / "synthetic/model_selection/model_selection.ipynb"
    analysis_nb_path = common.PID_REF_DEFAULT / "synthetic/model_selection/analysis.ipynb"
    ms_txt = _notebook_source_text(model_sel_nb_path)
    an_txt = _notebook_source_text(analysis_nb_path)
    ms_out = _notebook_outputs_text(model_sel_nb_path)
    an_out = _notebook_outputs_text(analysis_nb_path)
    ms_checks = {
        "reads_results_csv": "results.csv" in ms_txt,
        "extracts_dataset_rows_into_datasets_dict": "entry[' model'] == ' dataset'" in ms_txt,
        "extracts_method_rows": "results[entry['dataset'].strip()][entry[' model'].strip().lower()]" in ms_txt,
        "normalizes_pid_profiles_by_measure_sum": "results_total = sum([results[setting][method][measure] for measure in results[setting][method]])" in ms_txt and "datasets_total = sum([datasets[setting][measure] for measure in datasets[setting]])" in ms_txt,
        "old_synthetic_experiments2_assets_required": "synthetic/experiments2/datasets.pickle" in ms_txt and "synthetic/experiments2/results.pickle" in ms_txt,
        "old_assets_absent_in_pinned_repo": not (common.PID_REF_DEFAULT / "synthetic/experiments2/datasets.pickle").exists() and not (common.PID_REF_DEFAULT / "synthetic/experiments2/results.pickle").exists(),
        "model_selection_matches_closest_old_dataset_by_l1": "np.sum(np.absolute([normalized_datasets[setting][measure]-normalized_old_datasets[old_setting][measure] for measure in MEASURES]))" in ms_txt,
        "selects_top_three_models_from_matched_synthetic_dataset": "model_selection[setting] = measures[-3:]" in ms_txt,
        "evaluates_selected_vs_oracle_best_accuracy_ratio": "model_scores[-1][0] / model_selection_best[setting] * 100" in ms_txt,
        "analysis_notebook_same_old_assets_dependency": "synthetic/experiments2/datasets.pickle" in an_txt and "synthetic/experiments2/results.pickle" in an_txt,
        "selected_sarcasm_outputs_present_in_recorded_cell_output": "sarcasm01 selected models" in ms_out and "sarcasm02 selected models" in ms_out and "sarcasm12 selected models" in ms_out,
    }
    if not all(ms_checks.values()):
        raise ValueError(f"PID model-selection notebook checks failed: {ms_checks}")
    # Extract printed selected models / relative best lines for sarcasm.
    selected_output = {}
    for line in ms_out.splitlines():
        for ds in ("sarcasm01", "sarcasm02", "sarcasm12"):
            if line.startswith(f"{ds} selected models"):
                selected_output[ds] = line
    if set(selected_output) != {"sarcasm01", "sarcasm02", "sarcasm12"}:
        raise ValueError("Could not extract listed selected models output")
    # Relative score follows each line in the notebook output; parse robustly.
    out_lines = ms_out.splitlines()
    rel_scores = {}
    for i, line in enumerate(out_lines):
        for ds in ("sarcasm01", "sarcasm02", "sarcasm12"):
            if line.startswith(f"{ds} selected models") and i + 1 < len(out_lines):
                try:
                    rel_scores[ds] = float(out_lines[i + 1].strip())
                except ValueError:
                    pass
    if set(rel_scores) != {"sarcasm01", "sarcasm02", "sarcasm12"}:
        raise ValueError("Could not parse relative best scores for sarcasm pairs")
    pid_model_selection = {
        "official_results_csv_sha256": common.EXPECTED_REFERENCE_HASHES["PID/synthetic/model_selection/results.csv"],
        "official_notebook_sha256": common.EXPECTED_REFERENCE_HASHES["PID/synthetic/model_selection/model_selection.ipynb"],
        "official_analysis_notebook_sha256": common.EXPECTED_REFERENCE_HASHES["PID/synthetic/model_selection/analysis.ipynb"],
        "official_commit": common.EXPECTED_PID_COMMIT,
        "csv_columns": headers,
        "sarcasm_pair_results": sarcasm_rows,
        "all_dataset_names_in_results_csv": sorted(by_dataset),
        "modality_pair_convention": {k: list(v) for k, v in common.MODALITY_PAIR_NAMES.items()},
        "modality_pair_mapping_caveat": "PID results.csv uses abbreviations 01/02/12 without an explicit named table; mapping follows MultiBench Affectdataset modality order [vision, audio, text] and must be labeled code-derived convention.",
        "model_selection_procedure": {
            "input": "results.csv precomputed PID estimates and method test accuracies; dataset PID row and per-method rows; no model training performed by notebook",
            "normalization": "for each dataset/method, divide each PID component [R,U1,U2,S] by sum of its four components => simplex normalized PID profile",
            "old_reference_source": "synthetic/experiments2/datasets.pickle and results.pickle [missing from pinned repo -> notebook cannot execute end-to-end from repo alone]",
            "closest_match_metric": "L1 distance sum |normalized_dataset_profile - normalized_old_dataset_profile| over [redundancy, unique1, unique2, synergy]",
            "selection_rule": "top-3 methods by synthetic old-dataset accuracy (measures[-3:]) are matched to each real dataset; mapping recon->mfm in evaluation loop",
            "performance_metric_in_paper_workflow": "best selected method's test accuracy divided by oracle-best method accuracy for each real dataset * 100",
            "sarcasm_recorded_notebook_output": {
                ds: {"selected_models_line": selected_output[ds], "relative_best_percent": rel_scores[ds]}
                for ds in ("sarcasm01", "sarcasm02", "sarcasm12")
            },
            "oracle_best_from_recorded_output_cell7": {
                "sarcasm01": 0.615942028985507,
                "sarcasm02": 0.695652173913043,
                "sarcasm12": 0.702898550724637,
            },
            "sarcasm_oracle_best_methods": {"sarcasm01": "align", "sarcasm02": "align", "sarcasm12": "align/additive tie reported"},
        },
        "notebook_checks": ms_checks,
        "notebook_end_to_end_runnable_from_repo_alone": False,
        "missing_old_assets": ["synthetic/experiments2/datasets.pickle", "synthetic/experiments2/results.pickle"],
        "not_executed_in_a2m": True,
    }

    # --- Official PID BATCH estimator notebook/script audit ---
    batch_path = common.PID_REF_DEFAULT / "estimators/batch_estimates.ipynb"
    batch_txt = _notebook_source_text(batch_path)
    batch_outputs = _notebook_outputs_text(batch_path)
    ce_path = common.PID_REF_DEFAULT / "estimators/ce_alignment_information.py"
    ce_txt = ce_path.read_text(encoding="utf-8")
    batch_checks = {
        "batch_size_256": "batch_size = 256" in batch_txt,
        "discriminator_mlp_hidden32_layers3_relu": "hidden_dim=32, num_labels=num_labels, layers=3, activation='relu'" in batch_txt,
        "discriminator_adam_lr_1e_3": "optim.Adam(model.parameters(), lr=1e-3)" in batch_txt,
        "ce_alignment_information_cfg": "hidden_dim=32, embed_dim=10, num_labels=num_labels, layers=3, activation=\"relu\"" in batch_txt or "hidden_dim=32, embed_dim=10, num_labels=num_labels, layers=3, activation='relu'" in batch_txt,
        "align_optimizer_adam_lr_1e_3": "opt_align = optim.Adam(model.align_parameters(), lr=1e-3)" in batch_txt,
        "discrim_epochs_default_40": "discrim_epochs=40" in batch_txt,
        "ce_epochs_default_10": "ce_epochs=10" in batch_txt,
        "notebook_call_uses_discrim_epochs_40_ce_epochs_8": "discrim_epochs=40, ce_epochs=8" in batch_txt,
        "sinkhorn_500_iter_atol_0p01": "for j in range(500)" in batch_txt and "atol=0.01" in batch_txt,
        "cuda_required_in_notebook_code": ".cuda()" in batch_txt,
        "test_loader_drop_last_true": "test_loader1 = DataLoader(test_ds, shuffle=False, drop_last=True," in batch_txt,
        "mosei_example_not_mustard": "mosei_raw.pkl" in batch_txt and "mosei_test_ce_dataset.pkl" in batch_txt and "mustard" not in batch_txt.lower(),
        "no_mustard_data_path_or_results_in_notebook": "mustard" not in batch_txt.lower(),
        "external_mosei_pickles_not_in_repo": not (common.PID_REF_DEFAULT / "mosei_train_ce_dataset.pkl").exists() and not (common.PID_REF_DEFAULT / "mosei_test_ce_dataset.pkl").exists(),
        "ce_alignment_information_py_has_classes_and_defaults": "class CEAlignmentInformation" in ce_txt and "def critic_ce_alignment" in ce_txt and "discrim_epochs=40, ce_epochs=10" in ce_txt,
        "batch_estimates_not_mustard_specific": True,
    }
    if not all(batch_checks.values()):
        raise ValueError(f"PID BATCH notebook checks failed: {batch_checks}")
    batch_estimator = {
        "official_reference": "PID/estimators/batch_estimates.ipynb + estimators/ce_alignment_information.py",
        "official_commit": common.EXPECTED_PID_COMMIT,
        "notebook_sha256": common.EXPECTED_REFERENCE_HASHES["PID/estimators/batch_estimates.ipynb"],
        "script_sha256": common.EXPECTED_REFERENCE_HASHES["PID/estimators/ce_alignment_information.py"],
        "estimator_family": "CEAlignmentInformation / CEAlignment / critic_ce_alignment (BATCH CE-alignment learned-discriminator PID estimator)",
        "configuration_literal_from_notebook": {
            "batch_size": 256,
            "discriminator_hidden_dim": 32,
            "discriminator_layers_argument": 3,
            "discriminator_activation": "relu",
            "discriminator_optimizer": "Adam(lr=1e-3)",
            "alignment_hidden_dim": 32,
            "alignment_embed_dim": 10,
            "alignment_layers_argument": 3,
            "alignment_activation": "relu",
            "alignment_optimizer": "Adam(align_parameters, lr=1e-3)",
            "discriminator_epochs_default": 40,
            "ce_alignment_epochs_default": 10,
            "notebook_example_call": {"discrim_epochs": 40, "ce_epochs": 8},
            "sinkhorn_max_iterations": 500,
            "sinkhorn_tolerance_rtol": 0,
            "sinkhorn_tolerance_atol": 0.01,
            "num_labels_in_example": 2,
            "example_modalities": [0, 2],
            "example_dataset": "mosei",
        },
        "notebook_checks": batch_checks,
        "exact_reproduction_gaps_and_risks": [
            "BATCH notebook uses external MOSEI dataset artifacts (mosei_raw.pkl, mosei_*_ce_dataset.pkl) absent from pinned PID repo; it contains no MUStARD-specific data path or run result.",
            "Notebook code hard-codes .cuda(); A2-M is CPU-only zero-GPU and did not execute it.",
            "eval test loader uses drop_last=True in critic_ce_alignment; on MUStARD official valid/test splits of 138 rows (<256 batch) this would yield zero batches and break torch.stack, so direct unmodified BATCH execution requires an explicit adaptation/fix and re-audit before use.",
            "Notebook does not serialize random seeds/initialization state for discriminators/alignment; exact numeric reproduction requires preserving state/seed protocol.",
            "The notebook prints redundancy/unique1/unique2/synergy from one CE-alignment loss formulation in natural-log-style quantities; official results.csv contains precomputed rows from an external multi-method pipeline not reproduced by the notebook itself.",
        ],
        "not_executed_in_a2m": True,
    }

    # --- SynIB MUStARD adapted loader/config audit (distinct from NeurIPS 2023 PID baseline) ---
    synib_default = json.loads((common.SYNIB_REF_DEFAULT / "run/configs/multibench/mustard/default.json").read_text(encoding="utf-8"))
    synib_synib = json.loads((common.SYNIB_REF_DEFAULT / "run/configs/multibench/mustard/synib.json").read_text(encoding="utf-8"))
    synib_uni_text = json.loads((common.SYNIB_REF_DEFAULT / "run/configs/multibench/mustard/uni_text.json").read_text(encoding="utf-8"))
    synib_uni_video = json.loads((common.SYNIB_REF_DEFAULT / "run/configs/multibench/mustard/uni_video.json").read_text(encoding="utf-8"))
    synib_repro = (common.SYNIB_REF_DEFAULT / "docs/REPRODUCE.md").read_text(encoding="utf-8")
    synib_filter_txt = (common.SYNIB_REF_DEFAULT / "src/synib/mydatasets/Factor_CL_Datasets/FactorCL_Datasets_MustardFiltered.py").read_text(encoding="utf-8")
    synib_checks = {
        "default_dataset_sarcasm_znorm_true": synib_default["dataset"]["data_type"] == "sarcasm" and synib_default["dataset"]["z_norm"] is True,
        "default_filter_config_matches": synib_default["dataset"]["mustard_video_filter"] == {"enabled": True, "vision_absmax_threshold": 1_000_000.0, "check_aligned_segment": True, "min_aligned_len": 1},
        "default_encoders_only_video371_and_text300": [(e["args"]["n_features"], e["args"]["modality"]) for e in synib_default["model"]["encoders"]] == [(371, "c"), (300, "g")],
        "synib_config_only_video371_and_text300": [(e["args"]["n_features"], e["args"]["modality"]) for e in synib_synib["model"]["encoders"][:2]] == [(371, "c"), (300, "g")],
        "uni_text_300_uni_video_371": synib_uni_text["model"]["args"]["n_features"] == 300 and synib_uni_video["model"]["args"]["n_features"] == 371,
        "v_plus_t_not_audio": "V+T" in synib_repro or "V+T" in (common.SYNIB_REF_DEFAULT / "README.md").read_text(encoding="utf-8"),
        "mustard_default_hyperparams": synib_default["training_params"]["seed"] == 109 and synib_default["training_params"]["batch_size"] == 32 and synib_default["optimizer"]["learning_rate"] == 0.0001 and synib_default["optimizer"]["weight_decay"] == 0.0001,
        "mustard_model_d_model40_fc_inner64_dropout0p1_cls_linear": synib_default["model"]["args"]["d_model"] == 40 and synib_default["model"]["args"]["fc_inner"] == 64 and synib_default["model"]["args"]["dropout"] == 0.1 and synib_default["model"]["args"]["cls_type"] == "linear",
        "kfold_asset_missing_from_ref_repo": not (common.SYNIB_REF_DEFAULT / "src/synib/mydatasets/Factor_CL_Datasets/prepared/mustard/mustard_synergy3.pkl").exists(),
        "synib_loader_adds_corrupt_vision_filter": "_filter_corrupt_mustard_samples" in synib_filter_txt and "vision_absmax_threshold" in synib_filter_txt,
        "synib_folds_0_1_2_documented": "--fold 0" in synib_repro and "--fold 1" in synib_repro and "--fold 2" in synib_repro,
        "synib_not_neurips2023_pid_reference": True,
    }
    if not all(synib_checks.values()):
        raise ValueError(f"SynIB checks failed: {synib_checks}")
    synib_audit = {
        "official_reference": "SynIB commit " + common.EXPECTED_SYNIB_COMMIT + " (2026 local reference, distinct from NeurIPS-2023 PID baseline)",
        "modality_grouping": "frozen MultiBench V+T features only: vision 371-D (modality c) + text 300-D (modality g); audio 81-D is not used by default configs",
        "configs": {
            "default": synib_default,
            "synib_u": synib_synib,
            "uni_text": synib_uni_text,
            "uni_video": synib_uni_video,
        },
        "default_dataset_requirements": {
            "data_roots": synib_default["dataset"]["data_roots"],
            "kfold_data_roots": synib_default["dataset"]["kfold_data_roots"],
            "dataloader_class": synib_default["dataset"]["dataloader_class"],
            "missing_expected_prepared_kfold_asset": True,
        },
        "checks": synib_checks,
        "adapted_differences_vs_official_multibench": [
            "SynIB uses V+T only (ignores audio) while official MultiBench/PID MUStARD uses 3 modalities and pairwise groupings 01/02/12.",
            "SynIB config enables corrupt-video filter threshold 1e6 and z_norm=True; official MultiBench loader does not apply the 1e6 vision filter (38 additional rows dropped).",
            "SynIB expects prepared kfold file mustard_synergy3.pkl and CEU artifacts not present in pinned SynIB repo; A2-M acquired only official MultiBench sarcasm.pkl and did not build/run SynIB caches.",
        ],
        "not_executed_in_a2m": True,
    }

    # --- Reuse inventory of Paper A infrastructure (static hashes only) ---
    reuse_paths = [
        "acmmm/paper_a/adapter.py",
        "acmmm/paper_a/q0_safeguards.py",
        "acmmm/paper_a/benchmark_adapters.py",
        "acmmm/paper_a/a2m_adapter.py",
        "acmmm/paper_a/a1e1c_pid_information.py",
        "acmmm/paper_a/a1e1c_lsmi_information.py",
        "acmmm/paper_a/a1e1c_gate_d.py",
        "acmmm/paper_a/a2p_prospective_protocol.py",
        "acmmm/paper_a/a2p_second_benchmark_audit.py",
        "acmmm/paper_a/a2l_common.py",
        "acmmm/paper_a/a2l_evaluate_selected.py",
    ]
    reuse = {}
    for rel in reuse_paths:
        p = WORKTREE / rel
        if not p.is_file():
            raise FileNotFoundError(f"Paper A reuse infrastructure missing: {rel}")
        reuse[rel] = {"sha256": common.sha256_file(p)}
    historical = common.preserved_historical_hashes()

    exact_vs_adapted = {
        "official_mustard_svm_5fold_and_show_split": {
            "status": "SOURCE_AUDITED_NOT_EXECUTED",
            "note": "exact reproduction blocked by missing external pre-extracted features and ambiguous speaker-independent code comment",
        },
        "official_multibench_pid_results_csv_and_model_selection_notebook": {
            "status": "PUBLISHED_ARTIFACTS_AUDITED_AND_OUTPUTS_PARSED",
            "note": "exact end-to-end notebook blocked by missing experiments2 pickles",
        },
        "official_pid_batch_estimator": {
            "status": "SOURCE_CONFIG_AUDITED_NOT_EXECUTED",
            "note": "exact MUStARD reproduction blocked by MOSEI-only example external artifacts, CUDA requirement and drop_last batch mismatch",
        },
        "synib_mustard_vt_adapted_reference": {
            "status": "SOURCE_AUDITED_NOT_EXECUTED",
            "adaptation_vs_pid_baseline": "V+T-only grouping, z_norm, corrupt-vision threshold filter; 2026 reference not NeurIPS 2023 baseline",
        },
        "paper_a_role_isolated_evaluation": {
            "status": "BLOCKED_PENDING_PROVIDER_EPISODE_GROUP_METADATA_AND_APPROVAL",
            "no_fitting_scoring_or_confirmation_access": True,
        },
    }
    checks = {
        "official_multibench_loader_grouping_checked": True,
        "official_mustard_svm_baseline_source_checked": True,
        "official_pid_results_csv_parsed_for_three_sarcasm_pairs": True,
        "official_pid_model_selection_procedure_checked_with_missing_asset_blocker": True,
        "official_pid_batch_estimator_configuration_checked_with_gaps": True,
        "synib_mustard_vt_adaptation_checked_distinct_from_baseline": True,
        "paper_a_reuse_infrastructure_hashed": True,
        "historical_a2l_not_qualified_gate_i_gate_d_preserved": True,
        "no_fitting_scoring_or_execution_performed": True,
    }
    if not all(checks.values()):
        raise RuntimeError("Baseline fidelity checks failed")
    status = "A2M_BASELINE_FIDELITY_AUDIT_COMPLETED_PROTOCOL_AUDIT_ONLY_WITH_BLOCKERS"
    cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
    wall = float(time.time() - t0)
    private = {
        "schema_version": "paper_a_a2m_baseline_fidelity_private_v1",
        "status": status,
        "date": "2026-12-20",
        "base_head": common.EXPECTED_BASE_HEAD,
        "provenance_public_receipt_sha256": common.sha256_file(prov_path),
        "partition_public_receipt_sha256": common.sha256_file(partition_path),
        "multibench_loader_audit": mb_loading,
        "official_mustard_baseline_audit": official_mustard_baseline,
        "pid_model_selection_audit": pid_model_selection,
        "pid_batch_estimator_audit": batch_estimator,
        "synib_mustard_adapted_audit": synib_audit,
        "exact_vs_adapted_classification": exact_vs_adapted,
        "paper_a_reuse_infrastructure_hashes": reuse,
        "historical_preserved_hashes": historical,
        "checks": checks,
        "all_checks_passed": True,
        "classification": common.CLASSIFICATION_PARTIALLY_READY,
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
        "gpu_hours": 0.0,
    }
    priv_path = stage / "baseline_v1/baseline_fidelity_private_v1.json"
    if priv_path.exists():
        raise FileExistsError("Refusing to overwrite baseline fidelity private result")
    common.write_json(priv_path, private)

    public = {
        "schema_version": "paper_a_a2m_baseline_fidelity_receipt_v1",
        "status": status,
        "date": "2026-12-20",
        "base_head": common.EXPECTED_BASE_HEAD,
        "provenance_public_receipt_sha256": common.sha256_file(prov_path),
        "partition_public_receipt_sha256": common.sha256_file(partition_path),
        "classification": common.CLASSIFICATION_PARTIALLY_READY,
        "official_mustard_reference": {
            "repo": "https://github.com/soujanyaporia/MUStARD",
            "pinned_commit": common.EXPECTED_OFFICIAL_MUSTARD_COMMIT,
            "license": "MIT",
        },
        "official_multibench_loader_audit": mb_loading,
        "official_mustard_svm_baseline_audit": official_mustard_baseline,
        "neurips_2023_pid_model_selection_audit": pid_model_selection,
        "pid_batch_estimator_audit": batch_estimator,
        "synib_mustard_vt_adapted_audit": synib_audit,
        "exact_vs_adapted_classification": exact_vs_adapted,
        "paper_a_reuse_infrastructure_hashes": reuse,
        "historical_preserved_hashes": historical,
        "checks": checks,
        "all_checks_passed": True,
        "blockers": [
            "No episode/source-video group identities in official MUStARD metadata; strict Paper A development/confirmation role freeze blocked (see partition receipt).",
            "Official MUStARD raw pre-extracted BERT/visual features exceed A2-M 500 MB feature transfer cap and raw video footage is prohibited; only MIT MultiBench processed sarcasm.pkl + official metadata/audio/Glove repo snapshot acquired.",
            "Official PID model-selection notebook depends on synthetic/experiments2/datasets.pickle and results.pickle absent from pinned repo; published results.csv outputs preserved/parsed but end-to-end notebook rerun not possible from repo alone.",
            "Official BATCH estimator notebook is a MOSEI example requiring CUDA and external pickles; test loader drop_last=True is incompatible with MUStARD split size 138<256 without an explicit adapted fix and re-audit.",
            "MultiBench processed 371/81/300 feature extractor lineage is undocumented in pinned MultiBench repo and is not interchangeable with official MUStARD repo raw feature spaces.",
        ],
        "no_fitting_scoring_or_execution_performed": True,
        "no_gpu_hours": True,
        "gpu_hours": 0.0,
        "private_results_sha256": common.sha256_file(priv_path),
        "private_artifact_namespace": "acmmm-data/paper_a-a2m/baseline_v1",
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
    }
    if public_receipt.exists():
        raise FileExistsError("Refusing to overwrite existing A2-M baseline public receipt")
    public_receipt.parent.mkdir(parents=True, exist_ok=True)
    public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
    log = common.write_versioned_log(stage / "logs_v1", "a2m_baseline_fidelity_formal_run", json.dumps({
        "status": status,
        "classification": common.CLASSIFICATION_PARTIALLY_READY,
        "all_checks_passed": True,
        "public_receipt_sha256": common.sha256_file(public_receipt),
        "private_results_sha256": public["private_results_sha256"],
        "cpu_seconds_self": cpu_self,
        "wall_seconds": wall,
    }, indent=2))
    print(json.dumps({
        "status": status,
        "classification": common.CLASSIFICATION_PARTIALLY_READY,
        "all_checks_passed": True,
        "public_receipt_sha256": common.sha256_file(public_receipt),
        "private_results_sha256": public["private_results_sha256"],
        "cpu_seconds_self": cpu_self,
        "wall_seconds": wall,
        "log": str(log),
    }, indent=2))
    return public


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=common.STAGE_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=common.PUBLIC_RECEIPT_DIR / "A2M_BASELINE_FIDELITY_RECEIPT.json")
    args = parser.parse_args()
    stage = Path(args.stage_root)
    try:
        run(stage, args.public_receipt)
    except Exception:
        p = common.write_versioned_log(stage / "logs_v1", "a2m_baseline_fidelity_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
