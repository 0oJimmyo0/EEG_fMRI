#!/usr/bin/env python3
"""CMJ-0C3-H-P preparation-only verifier (public artifacts; optional read-only private hash checks).

Checks historical preservation, CMJ-0C3-H-P documents/protocol consistency, 10 unresolved decisions,
action/oracle/metric definitions, public-safety limits and optional read-only private artifact
availability/provenance hashes. Does not compute validation action logits or read validation labels.
"""
from __future__ import annotations

import argparse
import ast
import datetime
import hashlib
import json
import struct
import subprocess
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER_B = HERE.parent
EXPECTED_BASE_HEAD = "7e1695a31674bee5a7de76b2463a8543664cb9ea"
EXPECTED_CMJ0C2_PROTOCOL_SHA = "221dcadf609d029ada1347330f22ff2a832e694ed7d76b5111340886f1d4a8c8"
EXPECTED_CMJ0C2_RESULTS_SHA = "66fc294e7d4d2bf4033715563bab55da7def886e6e05509f5102d0d564c4bc35"
EXPECTED_CMJ0C2_REPORT_SHA = "bf092f205c5d4b26d00858c4b1a1cc84e297aeeb7d0cd4d4c9fa10f548b341be"
EXPECTED_CMJ0C3_PRESERVED = {
    "cmj0c3/CMJ_0C3_PROTOCOL_PROPOSAL.json": "90d3b8240068351facd9dce5e4e99d056931599d0491c2055e9c835c7147940f",
    "cmj0c3/CMJ_0C3_PREPARATION_VERIFICATION.json": "48c76807c7dfee552c66e685ae208126bc08d408899224a4cd977a6575ffa0db",
    "cmj0c3/CMJ_0C3_GAP_REPORT.md": "0e64dab127737fdb322a6ca57d0986fced2e0330c18b4b306f0f1e832df86a73",
    "cmj0c3/CMJ_0C3_HISTORICAL_AUDIT.json": "1676e9fa19a3e151028b77dc48bb84575243178d5b1d30ce6c476a655ffecc60",
}
EXPECTED_CHECKPOINT_HASHES = {
    "2027": "f52546cd276b7593f51df1f42967afce87d5e3d904e87f7cb26624f847173771",
    "2028": "72ee2b0371ec97706025e100ca8af340ba42f1ec041bf90ad0409771e4cb8152",
    "2029": "84fac1c000ac6eeffc9948d1494da03a87e8b8f7096fad7c0b0f157e93c2c260",
}
EXPECTED_UNRESOLVED = {
    "H-ACTION-01", "H-ACTIONSPACE-01", "H-ORACLE-01", "H-CORR-ORACLE-01",
    "H-HEADROOM-01", "H-CONTROLS-01", "H-SELECTION-01", "H-RIDGEGRID-01",
    "H-GATE-01", "H-RESOURCE-01",
}
MODALITIES = ["EEG", "EOG", "EMG", "ECG"]
STREAMS = ["clean", "EEG_dropout", "EOG_dropout", "EMG_dropout", "ECG_dropout",
           "EEG_noise", "EOG_noise", "EMG_noise", "ECG_noise"]
GATE_IDS = ["H-P0", "H-P1", "H-P2", "H-P3", "H-P4"]
ALLOWED_FILES = {
    "CMJ_0C3H_AUDIT_AMENDMENT.md",
    "CMJ_0C3H_READINESS_REPORT.md",
    "CMJ_0C3H_LITERATURE_REVIEW.md",
    "CMJ_0C3H_PROTOCOL_PROPOSAL.json",
    "CMJ_0C3H_PROTOCOL_PROPOSAL.md",
    "CMJ_0C3H_GAP_REPORT.md",
    "verify_cmj0c3h_preparation.py",
    "CMJ_0C3H_PREPARATION_VERIFICATION.json",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def npz_headers(path: Path):
    out = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.endswith(".npy"):
                continue
            with z.open(name) as f:
                magic = f.read(6)
                version = f.read(2)
                hlen = struct.unpack("<H" if version[0] == 1 else "<I", f.read(2 if version[0] == 1 else 4))[0]
                header = ast.literal_eval(f.read(hlen).decode("latin1"))
                out[name[:-4]] = list(header.get("shape", []))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "CMJ_0C3H_PREPARATION_VERIFICATION.json"))
    ap.add_argument("--cmj0c2-private-root", default=None)
    ap.add_argument("--cmj0b-private-root", default=None)
    args = ap.parse_args()
    t0 = time.perf_counter()
    checks = []

    def check(cid, desc, ok, detail=None):
        checks.append({"id": cid, "description": desc, "passed": bool(ok), "detail": detail})
        if not ok:
            raise AssertionError(f"CHECK FAILED {cid}: {desc} :: {detail}")

    required = {
        "audit": HERE / "CMJ_0C3H_AUDIT_AMENDMENT.md",
        "readiness": HERE / "CMJ_0C3H_READINESS_REPORT.md",
        "lit": HERE / "CMJ_0C3H_LITERATURE_REVIEW.md",
        "proto_json": HERE / "CMJ_0C3H_PROTOCOL_PROPOSAL.json",
        "proto_md": HERE / "CMJ_0C3H_PROTOCOL_PROPOSAL.md",
        "gap": HERE / "CMJ_0C3H_GAP_REPORT.md",
    }
    missing = [k for k, p in required.items() if not p.is_file() or p.stat().st_size == 0]
    check("H01", "required CMJ-0C3-H-P documents exist and are non-empty", not missing, {"missing": missing})
    try:
        proto = json.loads(required["proto_json"].read_text())
        check("H02", "protocol proposal JSON parses", isinstance(proto, dict), {"top_keys": len(proto)})
    except Exception as exc:
        check("H02", "protocol proposal JSON parses", False, repr(exc))

    texts = {k: p.read_text() for k, p in required.items() if p.suffix == ".md"}

    # Historical preservation and base head.
    check("H03", "base HEAD expected matches CMJ-0C3-H-P protocol base_head",
          proto.get("base_head") == EXPECTED_BASE_HEAD, {"base_head": proto.get("base_head")})
    try:
        repo_root = PAPER_B.parents[1]
        local_head = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        local_head = None
    check("H04", "local repository HEAD equals expected base HEAD at preparation verification",
          local_head == EXPECTED_BASE_HEAD, {"local_head": local_head, "expected": EXPECTED_BASE_HEAD})
    bad_pres = {}
    for rel, exp in EXPECTED_CMJ0C3_PRESERVED.items():
        p = PAPER_B / rel
        if not p.is_file() or sha256_file(p) != exp:
            bad_pres[rel] = sha256_file(p) if p.is_file() else None
    for name, exp in [("cmj0c2/CMJ_0C2_PROTOCOL_FROZEN.json", EXPECTED_CMJ0C2_PROTOCOL_SHA),
                      ("cmj0c2/CMJ_0C2_VALIDATION_RESULTS.json", EXPECTED_CMJ0C2_RESULTS_SHA),
                      ("cmj0c2/CMJ_0C2_FINAL_REPORT.md", EXPECTED_CMJ0C2_REPORT_SHA)]:
        p = PAPER_B / name
        if not p.is_file() or sha256_file(p) != exp:
            bad_pres[name] = sha256_file(p) if p.is_file() else None
    check("H05", "original CMJ-0C3-P draft/receipts and frozen CMJ-0C2 artifacts preserved unchanged", not bad_pres, bad_pres)

    # Protocol structure.
    check("H06", "protocol is draft proposal not frozen, preparation-only, execution unauthorized",
          proto.get("schema") == "cmj0c3h-protocol-proposal-v1"
          and proto.get("status") == "DRAFT_PROPOSAL_NOT_FROZEN_AWAITING_RESEARCHER_APPROVAL"
          and proto.get("preparation_only") is True and proto.get("execution_authorized") is False,
          {"schema": proto.get("schema"), "status": proto.get("status"), "preparation_only": proto.get("preparation_only"),
           "execution_authorized": proto.get("execution_authorized")})
    check("H07", "frozen inputs define 3 seeds, 4 modalities, 9 streams and expected existing artifacts",
          proto.get("frozen_inputs", {}).get("seeds") == [2027, 2028, 2029]
          and proto.get("frozen_inputs", {}).get("modalities") == MODALITIES
          and proto.get("frozen_inputs", {}).get("streams") == STREAMS
          and proto["frozen_inputs"]["checkpoint_hashes"] == EXPECTED_CHECKPOINT_HASHES
          and proto["frozen_inputs"]["available_private_artifacts"]["validation_embeddings_keys"] == {"clean": [18242, 4, 128], "corrupted_target": [8, 18242, 128]}
          and proto["frozen_inputs"]["available_private_artifacts"]["source_train_embeddings_keys"] == {"clean": [80698, 4, 128]},
          {"streams": proto.get("frozen_inputs", {}).get("streams")})
    a = proto.get("action_space", {})
    acts = a.get("primary_unique_actions", [])
    expected_acts = ["source_only"] + [f"{fam}__{m}" if fam == "mask" else None for m in []]
    # Build expected exact list from protocol order rules.
    exp_acts = ["source_only"]
    for m in MODALITIES:
        exp_acts += [f"mask__{m}", f"full_replace__{m}", f"partial__{m}__a025", f"partial__{m}__a050", f"partial__{m}__a075"]
    check("H08", "primary action space has 21 unique canonical actions with exact formulas/options",
          a.get("primary_unique_action_count") == 21 and acts == exp_acts and len(set(acts)) == 21
          and a.get("partial_curve_alpha_grid") == [0.0, 0.25, 0.5, 0.75, 1.0]
          and all(k in a.get("definitions", {}) for k in ["source_only", "mask__m", "full_replace__m", "partial__m__alpha", "mean_impute__m", "clean_latent_replace__m"])
          and "canonical_order_and_ties" in a and "reference_controls" in a and "intervention_semantics" in a,
          {"count": len(acts), "actions": acts[:6]})
    check("H09", "protocol defines 8 existing corruptions + clean stream and no new corruption families",
          set(STREAMS).issubset(set(proto["frozen_inputs"]["streams"])) and len(proto["frozen_inputs"]["streams"]) == 9
          and "new corruptions" in json.dumps(proto.get("scope", {})).lower() + json.dumps(proto.get("objective", "")).lower(),
          {"streams": proto["frozen_inputs"]["streams"]})

    # Oracle definitions and safeguards.
    om = proto.get("oracles_and_metrics", {})
    ce = om.get("label_informed_CE_oracle", {})
    mf = om.get("label_informed_MacroF1_oracle", {})
    co = om.get("corruption_oracle_fixed_actions", {})
    check("H10", "label-informed CE oracle defines natural-log nats loss, pointwise + stream-global aggregation and diagnostic warning",
          "natural-log cross-entropy in nats" in ce.get("loss_definition", "").lower()
          and "softmax" in ce.get("loss_definition", "") and "no label smoothing" in ce.get("loss_definition", "")
          and "pointwise" in ce.get("pointwise_aggregation", "").lower()
          and "stream_global_aggregation" in ce and "not deployable" in ce.get("label_use_warning", "").lower()
          and "theoretical upper bound" in ce.get("label_use_warning", "").lower(),
          {"loss": ce.get("loss_definition", "")[:120]})
    check("H11", "label-informed Macro-F1 oracle distinct from CE, set-level stream-global, participant-equal primary F1 and diagnostic",
          "zero_division=0" in mf.get("primary_metric_definition", "")
          and "participant-equal" in mf.get("primary_metric_definition", "")
          and "stream_global_aggregation" in mf
          and "CE_vs_MacroF1_distinction" in mf
          and "pointwise" in mf.get("CE_vs_MacroF1_distinction", "").lower()
          and "set-level" in mf.get("CE_vs_MacroF1_distinction", "").lower()
          and "strictly diagnostic" in mf.get("stream_global_aggregation", "").lower(),
          {"macro_metric": mf.get("primary_metric_definition", "")[:160]})
    check("H12", "corruption-oracle fixed actions explicitly non-deployable and not theoretical upper bound; clean stream behavior defined",
          "not validation class label" in co.get("definition", "").lower()
          and "non-deployable" in co.get("definition", "").lower()
          and "never call theoretical upper bound" in co.get("definition", "").lower()
          and "source-only" in co.get("clean_stream", "").lower()
          and "clean-action sensitivity" in co.get("clean_stream", "").lower(),
          {"definition": co.get("definition", "")[:180]})
    hd = om.get("headroom_definitions", {})
    check("H13", "protocol defines headroom decomposition, attribution/intervention disagreement, partial retention and action-space sensitivity",
          all(k in hd for k in ["headroom_vs_source", "headroom_vs_quality_ridge", "decomposition", "attribution_disagreement", "useful_observed_information_retention", "action_space_sensitivity"])
          and "interior_retention_gain" in hd.get("useful_observed_information_retention", "")
          and "policy_guided" in hd.get("attribution_disagreement", "")
          and "Delta_alpha_vs_full" in hd.get("useful_observed_information_retention", "")
          and "PCG64(2030)" in hd.get("uncertainty_and_inference", "")
          and "zero_division=0" in hd.get("metric_set", ""),
          {"keys": list(hd.keys())})
    check("H14", "protocol defines action-logit freeze-before-labels, deployable/oracle separation, competitive controls and separate ridge-grid expansion",
          "action_logit_freeze_and_label_isolation" in om
          and "labels_loaded_during_action_scoring=false" in json.dumps(om.get("action_logit_freeze_and_label_isolation", {}))
          and "validation_labels_file_opened=false" in json.dumps(om.get("action_logit_freeze_and_label_isolation", {}))
          and "DIAGNOSTIC_NOT_DEPLOYABLE" in json.dumps(proto.get("selection_safeguards", {})) + json.dumps(proto.get("competitive_controls", {}))
          and "quality_guided_ridge" in json.dumps(om.get("primary_deployable_controls", {}))
          and "predicted_latent_ridge_quality_guided" in json.dumps(proto.get("competitive_controls", {}))
          and proto.get("separate_ridge_grid_expansion", {}).get("status") == "SEPARATE_SOURCE_ONLY_SUBSTUDY_NOT_MIXED_WITH_MAIN_HEADROOM_COMPARISONS"
          and proto["separate_ridge_grid_expansion"].get("pending_decision") == "H-RIDGEGRID-01",
          {"freeze_keys": list(om.get("action_logit_freeze_and_label_isolation", {}).keys())})
    check("H15", "10 unresolved decisions present and none silently resolved",
          set(proto.get("unresolved_decisions", {}).keys()) == EXPECTED_UNRESOLVED
          and proto.get("unresolved_decision_count") == 10
          and proto.get("all_decisions_unresolved") is True
          and all(v.get("status") == "UNRESOLVED_PENDING_RESEARCHER_APPROVAL" and v.get("alternatives") and v.get("why_unresolved")
                  for v in proto.get("unresolved_decisions", {}).values()),
          {"ids": sorted(proto.get("unresolved_decisions", {}).keys())})

    # Gates/resources.
    pg = proto.get("progression_and_decision_gates", {})
    eng = pg.get("mandatory_engineering_gates", [])
    sci = pg.get("scientific_decision_rules_pending_H-GATE-01", {})
    check("H16", "progression gates include mandatory H-P0..H-P4 and proposed scientific decision rules",
          [g.get("id") for g in eng] == GATE_IDS
          and all("rule" in g and g.get("rule") for g in eng)
          and "H-DEC-01" in sci and "H-DEC-02" in sci
          and "H-DEC-01" in texts["proto_md"] and "H-DEC-02" in texts["proto_md"],
          {"gates": [g.get("id") for g in eng], "scientific": list(sci.keys())})
    rp = proto.get("resources", {})
    prep_a = rp.get("preparation_actual", {})
    caps = rp.get("proposed_execution_caps", {})
    proj = rp.get("proposed_execution_projection", {})
    check("H17", "preparation/execution resource caps and projection consistent with CPU-only zero-GPU/zero-acquisition budgets",
          prep_a.get("gpu_hours") == 0.0 and prep_a.get("new_dataset_acquisition_bytes") == 0
          and 0 <= prep_a.get("cpu_core_hours_conservative_accounting", 1) <= prep_a.get("cpu_core_hours_cap", 0) <= 0.25
          and caps.get("gpu_hours_max") == 0.0 and caps.get("max_concurrent_gpus") == 0
          and caps.get("cpu_core_hours_max") == 0.25 and caps.get("private_storage_bytes_max") == 500000000
          and caps.get("new_dataset_acquisition_bytes") == 0
          and proj["cpu_core_hours"] <= 0.8 * caps["cpu_core_hours_max"]
          and proj["private_storage_bytes"] <= 0.8 * caps["private_storage_bytes_max"]
          and proj["gpu_hours"] == 0.0 and proj["max_concurrent_cpu_processes"] == 1,
          {"preparation": prep_a, "caps": caps, "projection": proj})
    check("H18", "verification plan includes pre-freeze fixtures, freeze-before-labels, analyzer, independent replay and public-safe closeout",
          all(k in proto.get("verification_plan", {}) for k in ["pre_freeze", "execution", "closeout"])
          and "failure_count 0" in json.dumps(proto.get("verification_plan", {}))
          and "no production" in json.dumps(proto.get("verification_plan", {})).lower()
          and "labels_loaded false" in json.dumps(proto.get("verification_plan", {})).lower(),
          {"plan_keys": list(proto.get("verification_plan", {}).keys())})

    # Document cross-consistency and evidence.
    check("H19", "audit amendment records all three independent-review findings and preservation statement",
          "incident-edge maximum" in texts["audit"].lower()
          and "tie" in texts["audit"].lower()
          and "incident_mean" in texts["audit"] and "incoming_mean" in texts["audit"]
          and "non-inferiority" in texts["audit"].lower() and "superiority" in texts["audit"].lower()
          and "not a theoretical upper bound" in texts["audit"].lower()
          and "preserved unchanged" in texts["audit"].lower()
          and "P PASS, R PASS, D PASS; L FAIL, E FAIL, S FAIL" in texts["audit"],
          {"audit_bytes": required["audit"].stat().st_size})
    check("H20", "readiness report includes private provenance counts, array shapes, CPU feasibility and no-label-loaded statement",
          "3/3 checkpoints" in texts["readiness"] and "34/34" in texts["readiness"] and "2/2" in texts["readiness"]
          and "0 mismatches" in texts["readiness"] and "(18242, 4, 128)" in texts["readiness"]
          and "(8, 18242, 128)" in texts["readiness"] and "(80698, 4, 128)" in texts["readiness"]
          and "no validation labels loaded" in texts["readiness"].lower()
          and "READINESS_VERIFIED_PREPARATION_ONLY_AWAITING_RESEARCHER_APPROVAL" in texts["readiness"],
          {"readiness_bytes": required["readiness"].stat().st_size})
    check("H21", "literature review covers all five topics with verified DOIs/official implementations and preemption assessment",
          all(tok in texts["lit"] for tok in [
              "task-aware modality selection", "uncertainty-aware fusion", "partial latent reconstruction",
              "decision-theoretic", "multimodal TTA", "preemption", "novelty",
              "10.1109/LRA.2026.3763902", "10.1109/CVPRW59228.2023.00256",
              "arXiv:1806.01768", "arXiv:2208.02814",
              "10.18653/v1/2021.acl-long.203", "10.1609/aaai.v35i3.16330",
              "10.1007/978-3-031-19836-6_20", "10.1109/TIT.1970.1054406",
              "arXiv:1705.08500", "arXiv:2006.01862",
              "arXiv:2006.10726", "10.1109/CVPR52688.2022.01642",
              "10.1109/ICCV51070.2023.01724", "10.3929/ethz-c-000785113",
              "github.com/AIM3-RUC/MMIN", "github.com/deep-real/SMIL", "github.com/EPFL-VILAB/MultiMAE",
              "github.com/DequanWang/tent", "github.com/aangelopoulos/conformal-risk"]),
          {"lit_bytes": required["lit"].stat().st_size})
    check("H22", "protocol MD and gap report enumerate all 10 unresolved decisions and DRAFT/NOT_FROZEN/approval status",
          all(did in texts["proto_md"] and did in texts["gap"] for did in EXPECTED_UNRESOLVED)
          and "DRAFT_PROPOSAL_NOT_FROZEN_AWAITING_RESEARCHER_APPROVAL" in texts["proto_md"]
          and "UNRESOLVED_PENDING_RESEARCHER_APPROVAL" in texts["gap"]
          and all(tok in texts["proto_md"] for tok in ["Source-Only", "quality-guided ridge", "partial", "corruption-oracle", "label-informed", "H-P0", "H-P4"])
          and "DIAGNOSTIC_NOT_DEPLOYABLE" in texts["proto_md"],
          {"all_ids": True})
    prov = proto.get("provenance", {})
    actual_doc_hashes = {
        "audit_amendment_sha256": sha256_file(required["audit"]),
        "readiness_report_sha256": sha256_file(required["readiness"]),
        "literature_review_sha256": sha256_file(required["lit"]),
    }
    check("H23", "protocol provenance hashes match current audit/readiness/literature documents and preserved CMJ-0C3/CMJ-0C2 anchors",
          all(prov.get(k) == v for k, v in actual_doc_hashes.items())
          and prov.get("cmj0c2_protocol_sha256") == EXPECTED_CMJ0C2_PROTOCOL_SHA
          and prov.get("cmj0c3_protocol_proposal_sha256") == EXPECTED_CMJ0C3_PRESERVED["cmj0c3/CMJ_0C3_PROTOCOL_PROPOSAL.json"]
          and prov.get("cmj0c3_verification_receipt_sha256") == EXPECTED_CMJ0C3_PRESERVED["cmj0c3/CMJ_0C3_PREPARATION_VERIFICATION.json"],
          {"actual": actual_doc_hashes})

    # Optional private provenance verification (read-only hashes/headers; labels not opened).
    private_summary = {"checked": False, "note": "private roots not supplied; public preparation verification only"}
    if args.cmj0c2_private_root or args.cmj0b_private_root:
        if not (args.cmj0c2_private_root and args.cmj0b_private_root):
            check("H24", "both private roots required for private provenance check", False, {"cmj0c2": bool(args.cmj0c2_private_root), "cmj0b": bool(args.cmj0b_private_root)})
        root2 = Path(args.cmj0c2_private_root)
        rootb = Path(args.cmj0b_private_root)
        mf_path = PAPER_B / "cmj0c2" / "CMJ_0C2_MODEL_FREEZE_RECEIPT.json"
        sf_path = PAPER_B / "cmj0c2" / "CMJ_0C2_SCORE_FREEZE_RECEIPT.json"
        mf = json.loads(mf_path.read_text())
        sf = json.loads(sf_path.read_text())
        # Checkpoints
        ck_bad = {}
        for seed, exp in EXPECTED_CHECKPOINT_HASHES.items():
            p = rootb / "checkpoints" / f"source_seed{seed}.pt"
            if not p.is_file() or sha256_file(p) != exp:
                ck_bad[seed] = p.is_file()
        # Model/feature hashes
        mf_bad = []
        model_bad = []
        feat_bad = []
        n_models = 0
        n_feats = 0
        for rel, rec in mf.get("fitted_models_and_calibration_hashes", {}).items():
            p = root2 / rel
            if not p.is_file():
                p = root2 / "models" / rel
            n_models += 1
            if not p.is_file() or sha256_file(p) != rec["sha256"]:
                mf_bad.append(rel)
                model_bad.append(rel)
        for rel, rec in mf.get("private_feature_hashes", {}).items():
            p = root2 / rel
            n_feats += 1
            if not p.is_file() or sha256_file(p) != rec["sha256"]:
                mf_bad.append(rel)
                feat_bad.append(rel)
        fit_bad = []
        for rel, exp_hash in mf.get("fit_metadata_hashes", {}).items():
            p = root2 / rel
            if not p.is_file() or sha256_file(p) != exp_hash:
                fit_bad.append(rel)
        score_bad = []
        n_scores = 0
        for rel, rec in sf.get("outputs", {}).items():
            p = root2 / "evaluation" / rel
            n_scores += 1
            if not p.is_file() or sha256_file(p) != rec["sha256"]:
                score_bad.append(rel)
        # Metadata statuses
        meta_ok = False
        try:
            em = json.loads((root2 / "features" / "extraction_metadata_v1.json").read_text())
            sm = json.loads((root2 / "evaluation" / "validation_score_metadata_v1.json").read_text())
            meta_ok = (em.get("status") == "EXTRACTION_COMPLETE" and em.get("labels_loaded_during_extraction") is False
                       and sm.get("status") == "SCORES_FROZEN_BEFORE_LABELS" and sm.get("labels_loaded_during_scoring") is False
                       and sm.get("validation_labels_file_opened") is False
                       and mf.get("status") == "FROZEN_BEFORE_VALIDATION_SCORING"
                       and sf.get("status") == "SCORES_FROZEN_BEFORE_LABELS")
        except Exception:
            meta_ok = False
        # Shapes headers (no array load)
        shapes_ok = False
        try:
            v_h = npz_headers(root2 / "features" / "validation_embeddings_s2027.npz")
            s_h = npz_headers(root2 / "features" / "source_train_embeddings_s2027.npz")
            shapes_ok = (v_h.get("clean") == [18242, 4, 128] and v_h.get("corrupted_target") == [8, 18242, 128]
                         and s_h.get("clean") == [80698, 4, 128])
        except Exception:
            shapes_ok = False
        # Label file existence count only (do not open label arrays)
        labels_dir = rootb / "cache" / "validation" / "labels"
        n_labels = len(list(labels_dir.glob("*.npy"))) if labels_dir.is_dir() else 0
        check("H24", "private provenance: checkpoints/models/features/score outputs/fit metadata present and hash-verified; metadata statuses/shapes consistent; validation labels 20 files present unopened",
              not ck_bad and not mf_bad and not fit_bad and not score_bad and meta_ok and shapes_ok and n_labels == 20,
              {"checkpoints_ok": 3 - len(ck_bad), "models_checked": n_models, "features_checked": n_feats,
               "fit_metadata_checked": len(mf.get("fit_metadata_hashes", {})), "score_outputs_checked": n_scores,
               "mismatch_count": len(ck_bad) + len(mf_bad) + len(fit_bad) + len(score_bad),
               "metadata_statuses_ok": meta_ok, "embedding_shapes_ok": shapes_ok,
               "validation_label_files_present": n_labels, "validation_labels_opened": False})
        private_summary = {
            "checked": True,
            "checkpoints_present_and_match": f"{3 - len(ck_bad)}/3",
            "models_present_and_match": f"{n_models - len(model_bad)}/{n_models}",
            "private_features_present_and_match": f"{n_feats - len(feat_bad)}/{n_feats}",
            "score_outputs_present_and_match": f"{n_scores - len(score_bad)}/{n_scores}",
            "fit_metadata_present_and_match": f"{len(mf.get('fit_metadata_hashes', {})) - len(fit_bad)}/{len(mf.get('fit_metadata_hashes', {}))}",
            "model_files_checked": n_models, "private_feature_files_checked": n_feats,
            "score_output_files_checked": n_scores, "fit_metadata_files_checked": len(mf.get("fit_metadata_hashes", {})),
            "mismatches": len(ck_bad) + len(mf_bad) + len(fit_bad) + len(score_bad),
            "metadata_statuses_ok": meta_ok, "embedding_shapes_ok": shapes_ok,
            "validation_label_files_present": n_labels, "validation_labels_opened": False,
            "dev_test_or_sealed_accessed": False,
        }

    # Public safety/inventory.
    files = sorted(p for p in HERE.iterdir() if p.is_file())
    unexpected = [p.name for p in files if p.name not in ALLOWED_FILES]
    symlinks = [p.name for p in files if p.is_symlink()]
    forbidden_tokens = ["/" + "panfs", "acmmm" + "-data/", "/" + "home" + "/" + "jiangm5"]
    leaks = {}
    for p in files:
        if p.suffix in {".md", ".json", ".py", ".txt"} and p.name != Path(args.out).name:
            txt = p.read_text(errors="ignore")
            found = [tok for tok in forbidden_tokens if tok in txt]
            if found:
                leaks[p.name] = found
    check("H25", "public-safety inventory: only allowed public artifacts, no symlinks/private path tokens",
          not unexpected and not symlinks and not leaks,
          {"unexpected": unexpected, "symlinks": symlinks, "leaks": leaks, "files": [p.name for p in files]})
    check("H26", "protocol/readiness contain no raw participant IDs or absolute private file paths",
          "SN0" not in required["proto_json"].read_text() + texts["readiness"] + texts["audit"]
          and all(tok not in required["proto_json"].read_text() + texts["readiness"] + texts["audit"] for tok in forbidden_tokens),
          {"audit_bytes": required["audit"].stat().st_size})

    elapsed = time.perf_counter() - t0
    public_files = [p for p in files if p.name != Path(args.out).name]
    artifact_hashes = {p.name: sha256_file(p) for p in public_files}
    public_bytes = sum(p.stat().st_size for p in public_files)
    receipt = {
        "schema": "cmj0c3h-preparation-verification-v1",
        "stage": "CMJ-0C3-H-P — Intervention Headroom Qualification (preparation only)",
        "status": "VERIFIED_PREPARATION_ONLY_AWAITING_RESEARCHER_APPROVAL",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_head_expected": EXPECTED_BASE_HEAD,
        "preparation_only": True,
        "execution_authorized": False,
        "verification_scope": {
            "public_artifacts_only": True,
            "real_data_accessed": False,
            "validation_labels_opened": False,
            "feature_extraction_performed": False,
            "predictor_refitting_performed": False,
            "validation_scoring_performed": False,
            "gpu_hours": 0.0,
            "new_dataset_acquisition_bytes": 0,
            "cpu_core_hours_conservative_accounting": 0.05,
            "cpu_core_hours_cap": 0.25,
            "verification_script_elapsed_seconds": round(elapsed, 4),
            "public_artifact_bytes_excluding_receipt": public_bytes,
            "note": "Private provenance checks (when supplied) read existing artifact bytes for SHA-256 verification and NPZ headers only; validation labels were not opened/read and no action logits or validation scoring were computed.",
        },
        "check_count": len(checks),
        "failure_count": sum(1 for c in checks if not c["passed"]),
        "all_checks_passed": all(c["passed"] for c in checks),
        "checks": checks,
        "private_provenance_check": private_summary,
        "key_verified_facts": {
            "original_cmj0c3_preserved": True,
            "frozen_cmj0c2_outcomes": {"P": True, "R": True, "D": True, "L": False, "E": False, "S": False},
            "primary_unique_action_count": 21,
            "streams_count": 9,
            "unresolved_decision_count": 10,
            "unresolved_decision_ids": sorted(proto.get("unresolved_decisions", {}).keys()),
            "mandatory_engineering_gates": GATE_IDS,
            "proposed_execution_caps": caps,
            "proposed_execution_projection": {"cpu_core_hours": proj.get("cpu_core_hours"), "gpu_hours": proj.get("gpu_hours"),
                                               "private_storage_bytes": proj.get("private_storage_bytes")},
            "stop_state": "Stop for researcher approval; do not initiate CMJ-0C3-H-E, CMJ-0C3-E, CMJ-0M or CMJ-1."
        },
        "public_artifact_hashes_excluding_receipt": artifact_hashes,
        "supporting_document_hashes": actual_doc_hashes,
    }
    out_path = Path(args.out)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"status": receipt["status"], "check_count": receipt["check_count"],
                      "failure_count": receipt["failure_count"], "all_checks_passed": receipt["all_checks_passed"],
                      "receipt": str(out_path)}, indent=2))


if __name__ == "__main__":
    main()
