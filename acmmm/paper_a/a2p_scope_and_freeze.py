"""A2-P scope preflight and pre-score freeze for synthetic/certificate protocols.

Creates a fresh private scope receipt before dependent metadata/artifact verification,
verifies live HEAD/clean tracked worktree and frozen historical inputs (E1B/E1C,
Protocol R manifest, A1Q metadata, official PID/LSMI/SynIB/EMAP sources), and freezes
the P1 additive-certificate and P2 synthetic PID-sensitivity protocols before new
execution. Performs no real-data scoring, benchmark acquisition, checkpoint download,
package install, GPU work, confirmation access or TIL-2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

WORKTREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2p_common as common  # noqa: E402

PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = common.STAGE_ROOT_DEFAULT
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"
FROZEN_CODE_FILES = [
    "acmmm/paper_a/a2p_common.py",
    "acmmm/paper_a/a2p_scope_and_freeze.py",
    "acmmm/paper_a/a2p_additive_certificate.py",
    "acmmm/paper_a/a2p_pid_sensitivity.py",
]
FROZEN_COMMANDS = {
    "scope_and_freeze": "NATIVE_PY -m acmmm.paper_a.a2p_scope_and_freeze --stage-root STAGE",
    "P1_additive_certificate": "NATIVE_PY -m acmmm.paper_a.a2p_additive_certificate --stage-root STAGE",
    "P2_pid_sensitivity": "OMP/MKL/OPENBLAS_NUM_THREADS=1 PID_PY -m acmmm.paper_a.a2p_pid_sensitivity --stage-root STAGE",
    "P3_lsmi_audit_and_protocols": "NATIVE_PY -m acmmm.paper_a.a2p_lsmi_audit --stage-root STAGE",
    "P4_prospective_protocol": "NATIVE_PY -m acmmm.paper_a.a2p_prospective_protocol --stage-root STAGE",
    "P5_second_benchmark_audit": "NATIVE_PY -m acmmm.paper_a.a2p_second_benchmark_audit --stage-root STAGE",
    "independent_replay": "NATIVE_PY -m acmmm.paper_a.a2p_independent_replay --stage-root STAGE",
    "resource_accounting": "NATIVE_PY -m acmmm.paper_a.a2p_resource_accounting --stage-root STAGE",
}


def _create_scope(stage: Path) -> Path:
    head = subprocess.check_output(["git", "-C", str(WORKTREE), "rev-parse", "HEAD"], text=True).strip()
    if head != common.EXPECTED_BASE_HEAD:
        raise ValueError(f"Worktree HEAD {head} != expected {common.EXPECTED_BASE_HEAD}")
    branch = subprocess.check_output(["git", "-C", str(WORKTREE), "branch", "--show-current"], text=True).strip()
    if branch != "codex/acmmm-audit":
        raise ValueError(f"Unexpected branch {branch}")
    tracked_diff = subprocess.check_output(["git", "-C", str(WORKTREE), "diff", "--name-only"], text=True).strip().splitlines()
    if tracked_diff:
        raise ValueError(f"Tracked worktree modifications present at A2-P freeze: {tracked_diff}")
    short_status = subprocess.check_output(["git", "-C", str(WORKTREE), "status", "--short"], text=True).strip().splitlines()
    allowed_untracked = ("acmmm/paper_a/a2p_", "acmmm/paper_a/tests/test_a2p_")
    unexpected = [line for line in short_status if line.startswith("?? ") and not any(line[3:].startswith(p) for p in allowed_untracked)]
    if unexpected:
        raise ValueError(f"Unexpected untracked files at A2-P freeze: {unexpected}")
    stage.mkdir(parents=True, exist_ok=True)
    recdir = stage / "receipts"
    recdir.mkdir(parents=True, exist_ok=True)
    n = 1
    while (recdir / f"a2p_scope_preflight_v{n}.json").exists():
        n += 1
    scope_path = recdir / f"a2p_scope_preflight_v{n}.json"
    quota = os.statvfs(str(stage.parent))
    free_bytes = int(quota.f_bavail * quota.f_frsize)
    existing_bytes = 0
    for root, _dirs, files in os.walk(stage):
        for fn in files:
            try:
                existing_bytes += (Path(root) / fn).stat().st_size
            except FileNotFoundError:
                pass
    scope = {
        "schema_version": "paper_a_a2p_scope_preflight_v1",
        "stage": "A2-P Mechanism Verification and Diagnostic Protocol Preparation",
        "authorization": "Researcher A2-P prompt dated 2026-12-20: P1 construction additive certificate; P2 synthetic PID sensitivity qualification; P3 LSMI fidelity/generalization audit and future qualification protocol; P4 prospective decision protocol; P5 second-benchmark preparation; independent verification; closeout; STOP after A2-P.",
        "date": "2026-12-20",
        "base_head": head,
        "branch": branch,
        "worktree": str(WORKTREE),
        "worktree_short_status_at_preflight": short_status,
        "tracked_diff_paths_at_preflight": tracked_diff,
        "budgets": {
            "cpu_core_hours": common.CPU_CAP_HOURS,
            "gpu_a6000_hours": common.GPU_CAP_HOURS,
            "additional_storage_bytes": common.STORAGE_CAP_BYTES,
            "cpu_only": True,
            "planned_gpu_hours": 0.0,
        },
        "prohibitions": [
            "zero A2 real-data execution or scoring",
            "zero new benchmark acquisition/downloads (including Hateful Memes/CREMA-D payloads)",
            "zero new checkpoints/pretrained weights",
            "zero new package installations",
            "zero backbone or new-model training",
            "zero confirmation access/unsealing",
            "zero TIL-2 initiation; stop after A2-P",
            "zero real-data LSMI refitting in this stage",
            "zero tuning of real-data discretizations against predictive interaction results",
            "zero modification of historical A1-E1B/A1-E1C artifacts or Gate I/Gate D outcomes",
        ],
        "persistent_output_namespace": "acmmm-data/paper_a-a2p",
        "free_bytes_at_preflight": free_bytes,
        "existing_stage_apparent_bytes_before_freeze": int(existing_bytes),
        "frozen_inputs_expected_hashes": {
            "protocol_manifest_path": str(common.E0R2_ROOT_DEFAULT / "role_dataset/protocol_r_role_manifest_private_v1.json"),
            "protocol_manifest_sha256": common.EXPECTED_PROTOCOL_SHA,
            "a1q_metadata_public_receipt_sha256": common.EXPECTED_A1Q_METADATA_PUBLIC_SHA,
            "a1q_metadata_private_json_sha256": common.EXPECTED_A1Q_PRIVATE_METADATA_SHA,
            "a1q_oracle_receipt_sha256": common.EXPECTED_A1Q_ORACLE_SHA,
            "e1b_final_receipt_sha256": common.EXPECTED_E1B_FINAL_SHA,
            "e1b_predictive_receipt_sha256": common.EXPECTED_E1B_PRED_SHA,
            "e1b_freeze_receipt_sha256": common.EXPECTED_E1B_FREEZE_SHA,
            "e1c_final_receipt_sha256": common.EXPECTED_E1C_FINAL_SHA,
            "e1c_freeze_receipt_sha256": common.EXPECTED_E1C_FREEZE_SHA,
            "e1c_audit_receipt_sha256": common.EXPECTED_E1C_AUDIT_SHA,
            "e1c_construction_receipt_sha256": common.EXPECTED_E1C_CONSTRUCTION_SHA,
            "e1c_pid_receipt_sha256": common.EXPECTED_E1C_PID_SHA,
            "e1c_lsmi_receipt_sha256": common.EXPECTED_E1C_LSMI_SHA,
            "e1c_gate_d_receipt_sha256": common.EXPECTED_E1C_GATED_SHA,
            "e1c_replay_receipt_sha256": common.EXPECTED_E1C_REPLAY_SHA,
            "e1c_resource_receipt_sha256": common.EXPECTED_E1C_RESOURCE_SHA,
            "e1c_code_hashes": common.EXPECTED_E1C_CODE_HASHES,
            "pid_official_source_hashes": common.EXPECTED_PID_SOURCE_HASHES,
            "lsmi_official_source_hashes": common.EXPECTED_LSMI_SOURCE_HASHES,
            "synib_root": str(common.SYNIB_REF_DEFAULT),
            "emap_root": str(common.EMAP_REF_DEFAULT),
        },
        "environment_at_preflight": {
            "python": sys.executable,
            "python_version": sys.version,
            "native_preproc_python": str(common.NATIVE_PY_DEFAULT),
            "pid_cvxpy_python": str(common.PID_PY_DEFAULT),
            "lsmi_hydra_python": str(common.LSMI_PY_DEFAULT),
        },
        "created_at_epoch": float(time.time()),
    }
    if scope_path.exists():
        raise FileExistsError(scope_path)
    scope_path.write_text(json.dumps(common.json_safe(scope), indent=2), encoding="utf-8")
    return scope_path


def _verify_inputs(scope_path: Path) -> dict[str, Any]:
    historical = common.verify_historical_baseline_preserved()
    man_path = common.E0R2_ROOT_DEFAULT / "role_dataset/protocol_r_role_manifest_private_v1.json"
    if common.sha256_file(man_path) != common.EXPECTED_PROTOCOL_SHA:
        raise ValueError("Protocol R manifest hash mismatch")
    for name, exp in (
        ("A1Q_METADATA_RECEIPT.json", common.EXPECTED_A1Q_METADATA_PUBLIC_SHA),
        ("A1Q_ORACLE_RECEIPT.json", common.EXPECTED_A1Q_ORACLE_SHA),
    ):
        if common.sha256_file(PUBLIC_RECEIPT_DIR / name) != exp:
            raise ValueError(f"A1Q receipt hash mismatch {name}")
    if common.sha256_file(common.A1Q_PRIVATE_METADATA_DEFAULT) != common.EXPECTED_A1Q_PRIVATE_METADATA_SHA:
        raise ValueError("A1Q private metadata JSON hash mismatch")
    for root_name, root, expected in (
        ("PID", common.PID_REF_DEFAULT, common.EXPECTED_PID_SOURCE_HASHES),
        ("LSMI", common.LSMI_REF_DEFAULT, common.EXPECTED_LSMI_SOURCE_HASHES),
    ):
        for rel, exp in expected.items():
            p = root / rel
            if common.sha256_file(p) != exp:
                raise ValueError(f"{root_name} source hash mismatch {rel}")
    # Verify SynIB/EMAP reference sources used by P5/P4 exist and hash them (identities recorded).
    synib_hashes = {}
    for rel in (
        "LICENSE",
        "docs/REPRODUCE.md",
        "src/synib/mydatasets/HatefulMemes/HM_CodeBook.py",
        "src/synib/mydatasets/HatefulMemes/HM_CB.py",
        "src/synib/mydatasets/HatefulMemes/HMDataset.py",
        "src/synib/mydatasets/HatefulMemes/hm_utils.py",
        "run/configs/hateful_memes/default_config_hm.json",
        "run/configs/hateful_memes/tiers/small_tf_deberta.json",
        "run/configs/hateful_memes/methods/synib_u.json",
        "run/configs/hateful_memes/methods/vanilla.json",
        "run/hateful_memes/build_cache.sh",
        "run/hateful_memes/phase_a_small_tf_deberta.sh",
    ):
        p = common.SYNIB_REF_DEFAULT / rel
        if not p.is_file():
            raise FileNotFoundError(f"Pinned SynIB reference file missing: {p}")
        synib_hashes[rel] = common.sha256_file(p)
    emap_hashes = {}
    for rel in ("README.md", "emap.py"):
        p = common.EMAP_REF_DEFAULT / rel
        if not p.is_file():
            raise FileNotFoundError(f"Pinned EMAP reference file missing: {p}")
        emap_hashes[rel] = common.sha256_file(p)
    # Live HEAD/revision verification and code hashes.
    code_hashes = {}
    for rel in FROZEN_CODE_FILES:
        p = WORKTREE / rel
        if not p.is_file():
            raise FileNotFoundError(f"Frozen A2-P code file missing: {rel}")
        code_hashes[rel] = common.sha256_file(p)
    head = subprocess.check_output(["git", "-C", str(WORKTREE), "rev-parse", "HEAD"], text=True).strip()
    if head != common.EXPECTED_BASE_HEAD:
        raise ValueError("HEAD changed during scope preflight")
    return {
        "historical_preserved_hashes": historical,
        "protocol_manifest_sha256": common.EXPECTED_PROTOCOL_SHA,
        "a1q_metadata_public_sha256": common.EXPECTED_A1Q_METADATA_PUBLIC_SHA,
        "a1q_metadata_private_sha256": common.EXPECTED_A1Q_PRIVATE_METADATA_SHA,
        "a1q_oracle_sha256": common.EXPECTED_A1Q_ORACLE_SHA,
        "pid_source_hashes_verified": dict(common.EXPECTED_PID_SOURCE_HASHES),
        "lsmi_source_hashes_verified": dict(common.EXPECTED_LSMI_SOURCE_HASHES),
        "synib_reference_hashes": synib_hashes,
        "emap_reference_hashes": emap_hashes,
        "code_hashes_at_freeze": code_hashes,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A2P_PRE_SCORE_FREEZE_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    stage = Path(args.stage_root)
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        scope_path = _create_scope(stage)
        scope_sha = common.sha256_file(scope_path)
        inputs = _verify_inputs(scope_path)
        frozen_contract = {
            "schema_version": "paper_a_a2p_pre_score_frozen_contract_v1",
            "stage": "A2-P",
            "status": "FROZEN_BEFORE_SYNTHETIC_AND_CERTIFICATE_EXECUTION",
            "date": "2026-12-20",
            "base_head": common.EXPECTED_BASE_HEAD,
            "authorization_scope_receipt_sha256": scope_sha,
            "authorization_scope_receipt_namespace": "acmmm-data/paper_a-a2p/receipts",
            "prohibitions_confirmed": [
                "no A2 real-data execution/scoring",
                "no new benchmark acquisition/downloads/checkpoints/packages/backbone training",
                "no real-data LSMI refit; no tuning of real-data discretizations against predictive interaction results",
                "no confirmation unsealing/access; no TIL-2; stop after A2-P",
                "preserve historical A1-E1B/A1-E1C receipts and Gate I NOT_MET / Gate D not-scientifically-established",
            ],
            "P1_additive_certificate_protocol": {
                "metadata_source": "authorized Protocol R manifest private metadata; cross-check against public A1E1C C2 receipt cell counts",
                "deterministic_map_requirement": "label == original_emotion when original==donor emotion, else SAR(6); is_ironic == (original != donor); zero violations required in all roles; verify map independently on all 4,920 rows",
                "support_separation": "observed support = occupied (x1,x2,y) triples per role/union; unoccupied cells = 36-observed xy cells, reported separately and never assigned empirical probabilities; full nominal 36-cell construction map may be tested only as explicitly labeled nominal extension",
                "additive_multiclass_logit": "f_y(x1,x2)=b_y+U[x1,y]+V[x2,y], y=0..6; variables ordered b[7]+U[6,7]+V[6,7]",
                "unit_margin_feasibility": "for every observed labeled cell (x1,x2,y*) and every k!=y*: f_{y*}(x1,x2)-f_k(x1,x2) >= 1; linear program A z >= 1",
                "certificate_types": "primal: feasible z with all constraints >=1 (tolerance 1e-8); infeasibility: Farkas lambda>=0, A^T lambda=0, sum lambda=1, residual <=1e-9; attempt exact rational verification with denominator <=10^6",
                "synthetic_fixtures": {
                    "OR": "deterministic p1 in {0,1}; expected FEASIBLE_PRIMAL",
                    "AND": "deterministic p1 in {0,1}; expected FEASIBLE_PRIMAL",
                    "XOR": "deterministic p1 in {0,1}; expected INFEASIBLE_FARKAS",
                    "NOISY_XOR_0P1": "all p1 in (0,1); expected NOT_APPLICABLE_STOCHASTIC (no deterministic hard-label support; no label creation from stochastic probabilities)",
                    "ADDITIVE_LOGIT_SYNERGY_BETA4": "stochastic p1 in (0,1); expected ADDITIVE_LOG_ODDS_IDENTITY_CERTIFIED via exact linear identity eta=b+u*x1+v*x2; hard-label unit-margin not applicable",
                    "ADDITIVE_MULTICLASS_SLOPE4": "synthetic 3-class additive fixture cells (0,0)->0,(0,1)->1,(1,0)->1,(1,1)->2 with frozen witness b=[8,5,0], U/V row1=[-4,0,4]; expected FEASIBLE_PRIMAL",
                },
                "no_population_probability_inference": True,
                "output": "independently verified primal/Farkas certificates, residual/margin/map/support summaries; public aggregate receipt plus private certificate arrays",
            },
            "P2_pid_sensitivity_protocol": {
                "official_solver_reuse": "import frozen E1C a1e1c_pid_information.py (SHA verified) and use its official ECOS/CLARABEL measure function; official pliang279/PID source hashes verified; SCS never invoked",
                "solver_acceptance": "ECOS primary max_iters=10000, CLARABEL crosscheck/fallback; at least one optimal and constraints <=1e-5; both optimal agreement objective/components <=1e-4; component identity <=1e-5; negative components preserved; solver error quantified by cross-solver max differences and constraints/identity residuals",
                "synthetic_latent_population": {
                    "A_B": "iid uniform Bernoulli(0.5)",
                    "E1_E2": "iid Bernoulli(epsilon=0.125)",
                    "Aprime_Bprime": "A'=A xor E1; B'=B xor E2",
                    "Y": "Y=A xor B",
                    "fine_states": "z1=2*A+A', z2=2*B+B'",
                    "maps": "coarse_mapA=floor(z/2); coarse_mapAprime=z mod 2; exact fine 4x4x2 and coarse 2x2x2 distributions computed analytically; no population probability inferred from empirical frequencies",
                },
                "exact_population_runs": "official PID on exact fine_4x4, coarse_mapA_2x2, coarse_mapAprime_2x2 distributions; quantify discretization/map-induced component/S changes",
                "finite_sample_study": {
                    "sample_sizes": list(common.P2_SAMPLE_SIZES),
                    "seeds": list(common.P2_SEEDS),
                    "sampling": "one iid fine latent draw per (N,seed) with np.random.default_rng(seed).choice(32,size=N,p=P_fine.flatten()); derive empirical counts at all three resolutions from same draw; official PID on empirical distributions; quantify bias/MAE/RMSE/SD/signs relative to exact population",
                },
                "clustering_variability_study": {
                    "sizes": list(common.P2_CLUSTER_SIZES),
                    "sample_seeds": list(common.P2_CLUSTER_SAMPLE_SEEDS),
                    "init_seeds": list(common.P2_CLUSTER_INIT_SEEDS),
                    "features": "square-corner centers [-1,-1],[-1,1],[1,-1],[1,1] corresponding to fine states; Gaussian noise sigma=0.5; draw latent fine indices then X1 normal then X2 normal with RNG seed 30000+sample_seed",
                    "kmeans": "pure-numpy kmeans++/Lloyd K=2, max_iter=100, tol=1e-8, seed 50000+2*init_seed+modality_index, deterministic empty-cluster repair, centers canonicalized lexicographically; no sklearn dependency",
                    "controls_baselines": "known latent coarse_mapA and coarse_mapAprime empirical PID on same sample; compare cluster PID to exact/known-state PIDs and decompose within-sample-init variability vs between-sample variability; record clustering accuracy vs latent bits",
                },
                "existing_controls": "five A1Q synthetic fixtures via reused official solver compared to stored E0R official components/objective <=1e-5 nats; A1Q product-conditional differences preserved separately",
                "historical_preservation_no_real_data": "historical E1C PID/LSMI/E1B receipts and code hashes unchanged; no real-data reads; no discretization tuning on predictive outcomes; synthetic study bounded to 123 official PID runs including 5 controls, 3 exact, 45 finite-sample, and 70 clustering/known-state runs",
                "quantitative_reporting": "exact population components nats/bits, discretization change matrix, finite-sample error statistics by resolution/N/component, clustering variability/variance decomposition/accuracy, solver error/status/residual/negative-component summary, controls; no significance claims from synthetic replicates",
            },
            "resource_caps": {
                "cpu_core_hours": common.CPU_CAP_HOURS,
                "gpu_a6000_hours": 0.0,
                "additional_storage_bytes": common.STORAGE_CAP_BYTES,
                "zero_downloads": True,
                "zero_packages": True,
                "zero_backbone_training": True,
                "zero_confirmation_access": True,
                "zero_real_data_a2": True,
            },
            "verification_requirements": [
                "independent zero-production-import replay of P1 certificates/map/supports and P2 exact/empirical/clustering/control PID outputs/solver/convergence/provenance",
                "P3 official/E1C LSMI source/objective/decomposition/checkpoint-selection audit and evidence classification; bounded future protocol; no real-data LSMI refit",
                "P4 prospective protocol with predeclared candidate/threshold/regret/cost/control/confirmation requirements and no exposed CREMA-D assessment confirmation reuse",
                "P5 second-benchmark access/provenance/grouping/duplication/encoder/resource audit and exact proposal with no payload/checkpoint download",
                "all historical E1C/E1B receipts and Gate I NOT_MET/Gate D false unchanged",
                "complete Paper A and relevant legacy tests; resource accounting <=8 CPUh, 0 GPUh, <=1 GiB, zero downloads/packages/training/confirmation",
            ],
            "commands": FROZEN_COMMANDS,
            "code_hashes_at_freeze": inputs["code_hashes_at_freeze"],
        }
        contract_sha = hashlib.sha256(json.dumps(common.json_safe(frozen_contract), sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
        cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
        wall = float(time.time() - t0)
        private = {
            "schema_version": "paper_a_a2p_pre_score_freeze_private_v1",
            "status": "A2P_PRE_SCORE_PROTOCOL_FROZEN_VERIFIED",
            "date": "2026-12-20",
            "base_head": common.EXPECTED_BASE_HEAD,
            "scope_preflight_receipt_sha256": scope_sha,
            "frozen_contract_sha256": contract_sha,
            "frozen_contract": frozen_contract,
            "verified_inputs": inputs,
            "all_pre_score_checks_passed": True,
            "no_synthetic_or_certificate_execution_before_freeze": True,
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
            "gpu_hours": 0.0,
        }
        priv_path = stage / "freeze_v1/a2p_pre_score_freeze_private_v1.json"
        if priv_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing A2-P private freeze: {priv_path}")
        common.write_json(priv_path, private)
        public = {
            "schema_version": "paper_a_a2p_pre_score_freeze_receipt_v1",
            "status": "A2P_PRE_SCORE_PROTOCOL_FROZEN_VERIFIED",
            "date": "2026-12-20",
            "base_head": common.EXPECTED_BASE_HEAD,
            "scope_preflight_receipt_sha256": scope_sha,
            "frozen_contract_sha256": contract_sha,
            "frozen_contract": frozen_contract,
            "historical_baseline_hashes_preserved": inputs["historical_preserved_hashes"],
            "input_hashes_summary": {
                "protocol_manifest_sha256": inputs["protocol_manifest_sha256"],
                "a1q_metadata_public_sha256": inputs["a1q_metadata_public_sha256"],
                "a1q_metadata_private_sha256": inputs["a1q_metadata_private_sha256"],
                "a1q_oracle_sha256": inputs["a1q_oracle_sha256"],
                "synib_reference_hashes": inputs["synib_reference_hashes"],
                "emap_reference_hashes": inputs["emap_reference_hashes"],
            },
            "all_pre_score_checks_passed": True,
            "no_synthetic_or_certificate_execution_before_freeze": True,
            "private_results_sha256": common.sha256_file(priv_path),
            "private_artifact_namespace": "acmmm-data/paper_a-a2p/freeze_v1",
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
            "gpu_hours": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        if args.public_receipt.exists():
            raise FileExistsError(f"Refusing to overwrite existing A2-P public freeze receipt: {args.public_receipt}")
        args.public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
        log_path = common.write_versioned_log(
            log_root,
            "a2p_scope_and_freeze_formal_run",
            json.dumps({
                "status": public["status"],
                "scope_preflight_receipt_sha256": scope_sha,
                "frozen_contract_sha256": contract_sha,
                "private_results_sha256": public["private_results_sha256"],
                "public_receipt_sha256": common.sha256_file(args.public_receipt),
                "all_pre_score_checks_passed": True,
            }, indent=2),
        )
        print(json.dumps({
            "status": public["status"],
            "scope_preflight_receipt_sha256": scope_sha,
            "frozen_contract_sha256": contract_sha,
            "public_receipt_sha256": common.sha256_file(args.public_receipt),
            "private_results_sha256": public["private_results_sha256"],
            "log": str(log_path),
        }, indent=2))
    except Exception:
        p = common.write_versioned_log(log_root, "a2p_scope_and_freeze_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
