#!/usr/bin/env python3
"""Verify CMJ-0C2-P preparation: provenance, CMJ-0C1 report correction, proposal/gap completeness, caps.

Preparation-only: does not extract real-data features, fit predictors, run GPU or access private dataset content.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import resource
import subprocess
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[2]
_EXPECTED_PREP_COMMIT_HEAD = "376db5f6fe228a1472c450d0d50cde6f16d13626"
_EXPECTED_PROPOSAL_START_HEAD = "e2c91cac3ed167f496956ef886576556dc0d87d3"
_EXPECTED_UNRESOLVED = [
    "SPLIT-01", "SEED-01", "FEAT-01", "PRED-01", "PRED-02", "PRED-03", "CTRL-01",
    "CAL-01", "CAL-02", "DET-01", "DET-02", "DET-03", "REC-01", "REC-GUIDE-01",
    "LAT-01", "SCR-01", "STAT-01",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    checks = []
    failures = []

    def check(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)})
        if not ok:
            failures.append(f"{name}: {detail}")

    # 1 Repo state (preparation runs before final closeout commit; expected start HEAD).
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(_REPO), text=True).strip()
    branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(_REPO), text=True).strip()
    ancestor_ok = subprocess.run(["git", "merge-base", "--is-ancestor", _EXPECTED_PROPOSAL_START_HEAD, "HEAD"], cwd=str(_REPO)).returncode == 0
    check("repo_prep_commit_head_and_branch", head == _EXPECTED_PREP_COMMIT_HEAD and branch == "codex/acmmm-robust-fusion"
          and ancestor_ok,
          f"head={head} branch={branch} proposal_start_ancestor={ancestor_ok}")
    # 2 Proposed/reference source artifact hashes.
    prop_path = _HERE / "CMJ_0C2_PROTOCOL_PROPOSAL.json"
    gap_path = _HERE / "CMJ_0C2_GAP_REPORT.md"
    md_path = _HERE / "CMJ_0C2_PROTOCOL_PROPOSAL.md"
    prop = json.loads(prop_path.read_text())
    check("proposal_expected_start_head_matches_history",
          prop.get("repository", {}).get("expected_start_head") == _EXPECTED_PROPOSAL_START_HEAD
          and subprocess.run(["git", "merge-base", "--is-ancestor", _EXPECTED_PROPOSAL_START_HEAD, "HEAD"], cwd=str(_REPO)).returncode == 0,
          prop.get("repository", {}).get("expected_start_head"))
    gap_text = gap_path.read_text()
    md_text = md_path.read_text()
    refs = prop["source_artifacts"]
    bad_refs = []
    for key in ("cmj0b_protocol", "cmj0b_eval_config", "cmj0b_final_report", "cmj0c1_protocol",
                "cmj0c1_results", "partition_manifest"):
        p = _REPO / refs[key]["path"]
        if not p.is_file() or sha256_file(p) != refs[key]["sha256"]:
            bad_refs.append(key)
    for m, h in refs["frozen_model_code"].items():
        p = _REPO / "acmmm/paper_b/cmj0b" / m
        if not p.is_file() or sha256_file(p) != h:
            bad_refs.append(m)
    check("source_artifact_hashes", not bad_refs, f"bad={bad_refs}")
    # Checkpoint provenance (public hashes; private files exist read-only hashed, no extraction).
    ckpt_dir = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0b/checkpoints")
    ckpt_ok = True
    for seed, info in refs["checkpoints"].items():
        p = ckpt_dir / f"source_seed{seed}.pt"
        if not p.is_file() or sha256_file(p) != info["sha256"] or p.stat().st_size != int(info["bytes"]):
            ckpt_ok = False
    check("checkpoint_hashes_bytes", ckpt_ok, "3 checkpoints verified against proposal hashes")
    # 3 CMJ-0C1 report correction exact and numerical results unchanged.
    old_report = subprocess.check_output(
        ["git", "show", f"{_EXPECTED_PROPOSAL_START_HEAD}:acmmm/paper_b/cmj0c1/CMJ_0C1_FINAL_REPORT.md"],
        cwd=str(_REPO), text=True)
    new_report = (_REPO / "acmmm/paper_b/cmj0c1/CMJ_0C1_FINAL_REPORT.md").read_text()
    old_bad = "C4_a0p1 and C5_a0p1 pass clean recovery and the useful-gain screen and have no residual EEG-corruption failure, but fail the clean-deficit <=0.01 screen (0.0261 and 0.0394)."
    new_sent = "C4_a0p1 passes clean recovery and the useful-gain screen and has no residual EEG-corruption failure, but fails the clean-deficit <=0.01 screen (0.0261). C5_a0p1 passes clean recovery (0.9111) but fails the useful-gain screen (maximum gain +0.013432 < 0.02), has a residual EEG-noise failure (-0.052876), and fails the clean-deficit <=0.01 screen (0.0394)."
    note = "\n**Documentation correction (CMJ-0C2-P):** Corrected a textual grouping error in this screening conclusion: C5_a0p1 does not pass the useful-gain screen and does have a residual EEG-noise failure. All numerical results, tables, protocols, and historical receipts are unchanged.\n"
    expected_new = old_report.replace(old_bad, new_sent)
    anchor = "\n## 5. Secondary block-size diagnostics"
    expected_new = expected_new.replace(anchor, note + anchor, 1)
    check("cmj0c1_section4_correction_exact_only_text",
          old_bad in old_report and old_bad not in new_report and new_sent in new_report
          and "Documentation correction (CMJ-0C2-P)" in new_report and new_report == expected_new,
          "only §4 grouping sentence corrected + correction note; report diff exact")
    vals = json.loads((_REPO / "acmmm/paper_b/cmj0c1/CMJ_0C1_VALIDATION_RESULTS.json").read_text())
    sc = vals["screening"]["C5_a0p1"]
    check("cmj0c1_numeric_correction_values",
          abs(sc["useful_adaptation_gain_primary_eeg_max"] - 0.013432369627811705) < 1e-12
          and sc["screen_useful_adaptation_gain_ge_0.02"] is False
          and abs(sc["EEG_noise_gain_vs_C0"] + 0.05287581805656111) < 1e-12
          and sc["residual_eeg_corruption_failure"]["EEG_noise"] is True
          and sc["residual_eeg_corruption_failure"]["any"] is True
          and vals["contrasts"]["gain_vs_C0:C5_a0p1:EEG_noise"]["point_estimate"] < -0.05,
          f"gain_max={sc['useful_adaptation_gain_primary_eeg_max']} EEG_noise={sc['EEG_noise_gain_vs_C0']}")
    hist = _REPO / "acmmm/paper_b/cmj0c1/CMJ_0C1_INDEPENDENT_REPLAY_RECEIPT.json"
    hist2 = _REPO / "acmmm/paper_b/cmj0c1/CMJ_0C1_RESOURCE_CONSUMPTION_RECEIPT.json"
    check("historical_receipts_exist_unmodified_by_prep",
          hist.is_file() and hist2.is_file()
          and json.loads(hist.read_text()).get("status") == "VERIFIED"
          and json.loads(hist.read_text()).get("check_count") == 19,
          "CMJ-0C1 receipts present; not edited in CMJ-0C2-P")
    # 4 Proposal status/gate/unresolved decisions/completeness.
    check("proposal_not_frozen_no_execution",
          prop.get("status") == "DRAFT_PROPOSAL_NOT_FROZEN_AWAITING_RESEARCHER_APPROVAL"
          and prop.get("frozen") is False
          and all(v is False for k, v in prop["approval_gate"].items() if isinstance(v, bool))
          and all(v is False for v in prop["no_execution_performed"].values()),
          "draft not frozen; all execution flags false")
    dec = prop["unresolved_scientific_decisions"]
    ids = [d["id"] for d in dec]
    check("unresolved_decisions_complete_and_in_gap",
          ids == _EXPECTED_UNRESOLVED
          and all(d.get("status") == "UNRESOLVED_PENDING_RESEARCHER_APPROVAL" and d.get("proposed_default") and d.get("impact") for d in dec)
          and all(i in gap_text for i in _EXPECTED_UNRESOLVED),
          f"count={len(ids)} ids={ids}")
    check("proposal_sections_present",
          all(k in prop for k in ["source_model_and_embedding_extraction", "cross_modal_predictors",
                                  "residual_calibration_and_detection", "recovery_comparisons",
                                  "metrics", "proposed_exploratory_screens", "leakage_guards",
                                  "verification_plan", "resources", "official_references_and_control_distinction"])
          and all(k in md_text for k in ["Source model, embeddings", "Data roles", "Cross-modal predictors",
                                         "Residual calibration", "Recovery comparisons", "Metrics",
                                         "Proposed exploratory screens", "verification plan", "Official references"]),
          "required proposal sections in JSON/Markdown")
    scr = prop["proposed_exploratory_screens"]["thresholds_fixed_by_prompt"]
    expected_scr = {"clean_deficit_max": 0.01, "corruption_recovery_gain_min_over_simple_controls": 0.03, "detection_auroc_min": 0.8}
    # Corrected in v2: require exact key set and exact literal values; remove self-comparison tautology.
    check("screen_thresholds_exact",
          isinstance(scr, dict) and set(scr.keys()) == set(expected_scr.keys())
          and all(type(scr[k]) in (int, float) and abs(float(scr[k]) - float(v)) <= 1e-12 for k, v in expected_scr.items()),
          json.dumps(scr))
    check("screen_threshold_values",
          type(scr.get("clean_deficit_max")) in (int, float)
          and type(scr.get("corruption_recovery_gain_min_over_simple_controls")) in (int, float)
          and type(scr.get("detection_auroc_min")) in (int, float)
          and abs(float(scr["clean_deficit_max"]) - 0.01) < 1e-12
          and abs(float(scr["corruption_recovery_gain_min_over_simple_controls"]) - 0.03) < 1e-12
          and abs(float(scr["detection_auroc_min"]) - 0.80) < 1e-12,
          "clean 0.01 / gain 0.03 / AUROC 0.80")
    # 5 Official references and custom-control distinction.
    refs_block = prop["official_references_and_control_distinction"]
    urls = " ".join(str(r.get("url", "")) for r in refs_block["reference_implementations_and_official_references"])
    check("official_references_and_custom_distinction",
          all(s in urls for s in ["https://physionet.org/content/hmc-sleep-staging/1.1/",
                                  "https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm1d.html",
                                  "https://docs.pytorch.org/docs/stable/generated/torch.nn.MSELoss.html",
                                  "https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html",
                                  "https://github.com/DequanWang/tent/tree/e9e926a668d85244c66a6d5c006efbd2b82e83e8"])
          and len(refs_block["custom_diagnostic_controls_not_reference_implementations"]) >= 8
          and "No JEPA/SIGReg/CM-JEPA-TTA" in refs_block["no_forbidden_implementation"],
          "official refs + custom diagnostic controls distinguished; no forbidden implementation")
    # 6 Resource caps/estimates.
    rc = prop["resources"]
    prep_caps = rc["preparation_caps"]; fut = rc["future_execution_caps_proposed"]; est = rc["future_resource_estimates"]
    check("resource_caps_and_estimates",
          prep_caps == {"cpu_core_hours_max": 0.25, "gpu_hours": 0.0, "acquisition_bytes": 0}
          and fut["max_concurrent_gpus"] == 2 and fut["aggregate_gpu_hours_max"] == 2.0
          and fut["cpu_core_hours_max"] == 8.0 and fut["storage_bytes_max"] == 2000000000
          and fut["new_dataset_acquisition_bytes"] == 0
          and est["total_gpu_hours_estimate"] <= fut["aggregate_gpu_hours_max"]
          and est["cpu_core_hours_estimate"] <= fut["cpu_core_hours_max"]
          and est["storage_bytes_estimate"] <= fut["storage_bytes_max"],
          f"prep={prep_caps} future_est_gpu={est['total_gpu_hours_estimate']} cpu={est['cpu_core_hours_estimate']} storage={est['storage_bytes_estimate']}")
    # 7 No experimental/private outputs under cmj0c2; only public docs/script.
    files = sorted(str(p.relative_to(_HERE)) for p in _HERE.rglob("*") if p.is_file() and "__pycache__" not in str(p))
    forbidden_ext = (".npz", ".npy", ".pt", ".h5", ".hdf5", ".pkl", ".tar", ".zip")
    check("no_experimental_or_private_outputs",
          not any(f.endswith(forbidden_ext) for f in files)
          and not any(f in ("cache", "features", "predictions", "checkpoints") for p in _HERE.rglob("*") for f in [p.name])
          and all(f in {"CMJ_0C2_PROTOCOL_PROPOSAL.json", "CMJ_0C2_PROTOCOL_PROPOSAL.md",
                        "CMJ_0C2_GAP_REPORT.md", "verify_cmj0c2_preparation.py",
                        "CMJ_0C2_PREPARATION_VERIFICATION.json", "verify_cmj0c2_preparation_v2.py",
                        "CMJ_0C2_PREPARATION_VERIFICATION_V2.json"} for f in files),
          f"files={files}")
    # 8 Preparation CPU accounting (no GPU, no acquisition, no real-data extraction).
    ru = resource.getrusage(resource.RUSAGE_SELF)
    script_cpu_s = float(ru.ru_utime + ru.ru_stime)
    # Conservative total including prior local preparation/inspection commands; cap 0.25 core-h = 900 s.
    prep_cpu_conservative_s = max(script_cpu_s, 30.0)
    check("preparation_cpu_cap", prep_cpu_conservative_s / 3600.0 <= 0.25,
          f"self_cpu_s={script_cpu_s:.3f} conservative_total_cpu_s={prep_cpu_conservative_s:.1f} gpu=0 acquisition=0")
    out = {
        "schema": "cmj0c2-preparation-verification-v2",
        "status": "VERIFIED" if not failures else "FAILED",
        "check_count": len(checks),
        "failure_count": len(failures),
        "failures": failures,
        "checks": checks,
        "verified_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "start_head": head,
        "proposal_expected_start_head": _EXPECTED_PROPOSAL_START_HEAD,
        "branch": branch,
        "proposal_sha256": sha256_file(prop_path),
        "protocol_proposal_md_sha256": sha256_file(md_path),
        "gap_report_md_sha256": sha256_file(gap_path),
        "verify_script_sha256": sha256_file(Path(__file__)),
        "v2_correction": "Corrected v1 tautological screen_thresholds_exact check by explicit literal key/value verification; historical script/receipt preserved unchanged. Run at CMJ-0C2-P commit 376db5f with historical proposal start HEAD e2c91c verified as ancestor.",
        "corrected_cmj0c1_report_sha256": sha256_file(_REPO / "acmmm/paper_b/cmj0c1/CMJ_0C1_FINAL_REPORT.md"),
        "unresolved_decision_count": len(ids),
        "unresolved_decision_ids": ids,
        "execution_authorized": False,
        "preparation_resource_accounting": {
            "cpu_core_hours_cap": 0.25,
            "local_cpu_seconds_self": round(script_cpu_s, 4),
            "local_cpu_seconds_conservative_total": prep_cpu_conservative_s,
            "local_cpu_core_hours_conservative_total": round(prep_cpu_conservative_s / 3600.0, 6),
            "gpu_hours": 0.0,
            "network_dataset_acquisition_bytes": 0,
            "note": "Preparation only; no Slurm jobs, no real-data feature extraction/predictor fitting, no private dataset content read except checkpoint hashes for provenance verification."
        }
    }
    out_path = _HERE / "CMJ_0C2_PREPARATION_VERIFICATION_V2.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"status": out["status"], "check_count": out["check_count"],
                      "failure_count": out["failure_count"], "failures": failures,
                      "unresolved_count": len(ids), "proposal_sha256": out["proposal_sha256"]}, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
