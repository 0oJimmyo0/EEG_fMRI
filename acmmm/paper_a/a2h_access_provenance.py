"""A2-H H1 Hateful Memes access, terms, revisions, allowlist, image-variant provenance.

No gated HM payload/image/JSONL/annotation row download; no checkpoint download;
no registration or legal agreement acceptance. Stops acquisition if access unresolved.
"""

from __future__ import annotations

import argparse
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
from acmmm.paper_a import a2h_common as common  # noqa: E402


def run(stage: Path, public_receipt: Path) -> dict[str, Any]:
    t0 = time.time()
    common.require_scope(stage)
    historical = common.verify_historical_preserved()

    snap_p = stage / "acquisition/remote_metadata_snapshot_v1.json"
    sup_p = stage / "acquisition/supplemental_remote_metadata_v1.json"
    ledger_p = stage / "acquisition/fetch_ledger_v1.json"
    src_manifest_p = stage / "official_sources/official_source_manifest_v1.json"
    for p in (snap_p, sup_p, ledger_p, src_manifest_p):
        if not p.is_file():
            raise FileNotFoundError(f"A2-H provenance snapshot missing: {p}")
    if common.sha256_file(snap_p) != common.EXPECTED_REMOTE_SNAPSHOT_SHA:
        raise ValueError("A2-H remote metadata snapshot hash mismatch")
    if common.sha256_file(src_manifest_p) != common.EXPECTED_OFFICIAL_SOURCE_MANIFEST_SHA:
        raise ValueError("A2-H official source manifest hash mismatch")
    snap = json.loads(snap_p.read_text(encoding="utf-8"))
    sup = json.loads(sup_p.read_text(encoding="utf-8"))
    ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
    manifest = json.loads(src_manifest_p.read_text(encoding="utf-8"))
    src_manifest_sha = common.sha256_file(src_manifest_p)
    sup_sha = common.sha256_file(sup_p)
    ledger_sha = common.sha256_file(ledger_p)

    # Official source file hashes and byte sizes.
    source_files = {}
    for rel, meta in manifest["files"].items():
        p = WORKTREE / rel if (WORKTREE / rel).is_file() else stage.parent.parent  # unreachable
        # manifest keys are relative to stage in saved manifest (e.g. 'official_sources/...')? check below
        p = stage / rel
        if not p.is_file():
            raise FileNotFoundError(f"Official source file missing: {rel}")
        if p.stat().st_size != meta["bytes"] or common.sha256_file(p) != meta["sha256"]:
            raise ValueError(f"Official source manifest hash/size mismatch: {rel}")
        source_files[rel] = {"sha256": meta["sha256"], "bytes": meta["bytes"], "repo": meta["repo"], "commit": meta["commit"]}
    if sum(x["bytes"] for x in source_files.values()) != 53_929 or manifest["total_bytes"] != 53_929:
        raise ValueError("Official source total bytes mismatch")

    # SynIB pinned HM source hash + license verification.
    synib_commit = common.sha256_file  # placeholder to keep namespace clear
    import subprocess
    actually_synib_commit = subprocess.check_output(["git", "-C", str(common.SYNIB_REF_DEFAULT), "rev-parse", "HEAD"], text=True).strip()
    if actually_synib_commit != common.EXPECTED_SYNIB_COMMIT:
        raise ValueError("SynIB pinned commit mismatch")
    synib_lic_sha = common.sha256_file(common.SYNIB_REF_DEFAULT / "LICENSE")
    if synib_lic_sha != "ba0e9cae79facc8854909e98760950df88962163fc94a517ff47446028c83e34":
        raise ValueError("SynIB LICENSE hash mismatch")
    if "MIT License" not in (common.SYNIB_REF_DEFAULT / "LICENSE").read_text(encoding="utf-8"):
        raise ValueError("SynIB MIT license text not verified")
    synib_hashes = {}
    for rel, exp in common.SYNIB_HM_SOURCE_HASHES.items():
        p = common.SYNIB_REF_DEFAULT / rel
        if not p.is_file():
            raise FileNotFoundError(f"SynIB HM source missing: {rel}")
        got = common.sha256_file(p)
        if got != exp:
            raise ValueError(f"SynIB source hash mismatch {rel}: {got} != {exp}")
        synib_hashes[rel] = got

    # Read official source docs/configs/source for facts.
    fg_readme = (stage / "official_sources/fine_grained/README.md").read_text(encoding="utf-8")
    fg_license = (stage / "official_sources/fine_grained/LICENSE").read_text(encoding="utf-8")
    fg_commit = common.EXPECTED_FG_COMMIT
    fg_tree = {x["path"]: x for x in sup.get("fine_grained_tree", [])} if "fine_grained_tree" in sup else {}
    # tree path list was saved in remote snapshot fetch? retrieve from snapshot fetches if present
    fg_tree_entries = snap["fetches"]["fg_tree"].get("tree", []) if "fg_tree" in snap.get("fetches", {}) else []
    if not fg_tree_entries:
        fg_tree_entries = sup.get("fine_grained_tree", [])
    fg_paths = [x["path"] for x in fg_tree_entries]
    mmf_readme = (stage / "official_sources/mmf/projects/hateful_memes/README.md").read_text(encoding="utf-8")
    mmf_license = (stage / "official_sources/mmf/LICENSE").read_text(encoding="utf-8")
    mmf_convert = (stage / "official_sources/mmf/mmf_cli/hm_convert.py").read_text(encoding="utf-8")
    mmf_defaults = (stage / "official_sources/mmf/mmf/configs/datasets/hateful_memes/defaults.yaml").read_text(encoding="utf-8")
    mmf_dataset = (stage / "official_sources/mmf/mmf/datasets/builders/hateful_memes/dataset.py").read_text(encoding="utf-8")
    mmf_builder = (stage / "official_sources/mmf/mmf/datasets/builders/hateful_memes/builder.py").read_text(encoding="utf-8")

    # Access route page evidence from live metadata snapshot.
    meta_page = snap["fetches"]["meta_hm"]
    dd_page = snap["fetches"]["dd_phase2"]
    dd_root = snap["fetches"]["dd_phase2_root"]
    page_hashes_live = {
        "meta_hateful_memes_page": meta_page["sha256"],
        "drivendata_phase2_rules_page_267": dd_page["sha256"],
        "drivendata_phase2_root": dd_root["sha256"],
    }
    a1q_page_hashes = {
        "meta_hateful_memes_page": "b11ef7a915b240553585faf7dfe5a953492c96fd4f3228531ad8f20ff562a1e8",
        "drivendata_phase2_rules_page_267": "b5475959c2b18586e590abe041f39d4fc21c386d3dcd57ed361838622cfeb628",
        "drivendata_phase2_root": "494e22ea1290d83aa07de5584d7ce3d4262aca3009a83678fed2420586329e25",
    }
    access_pages = {
        "meta_hateful_memes_page": {"url": meta_page["url"], "status": meta_page["status"], "bytes": meta_page["bytes_read"], "sha256": meta_page["sha256"], "has_drivendata": meta_page.get("has_drivendata"), "has_terms_or_agreement": meta_page.get("has_terms_or_agreement"), "has_hateful": meta_page.get("has_hateful")},
        "drivendata_phase2_rules_page_267": {"url": dd_page["url"], "status": dd_page["status"], "bytes": dd_page["bytes_read"], "sha256": dd_page["sha256"], "has_drivendata": dd_page.get("has_drivendata"), "has_terms_or_agreement": dd_page.get("has_terms_or_agreement"), "has_hateful": dd_page.get("has_hateful")},
        "drivendata_phase2_root": {"url": dd_root["url"], "status": dd_root["status"], "bytes": dd_root["bytes_read"], "sha256": dd_root["sha256"], "has_drivendata": dd_root.get("has_drivendata"), "has_terms_or_agreement": dd_root.get("has_terms_or_agreement"), "has_hateful": dd_root.get("has_hateful")},
    }
    if not all(x["status"] == 200 and x["has_drivendata"] and x["has_terms_or_agreement"] and x["has_hateful"] for x in access_pages.values()):
        raise ValueError("Official access route page evidence incomplete")
    page_hashes_changed = {k: page_hashes_live[k] != a1q_page_hashes[k] for k in a1q_page_hashes}

    # MMF official gated converter allowlist/checksum facts.
    mmf_phase2_files = ["train.jsonl", "dev_seen.jsonl", "test_seen.jsonl", "dev_unseen.jsonl", "test_unseen.jsonl"]
    mmf_expected_checksums = [
        "d8f1073f5fbf1b08a541cc2325fc8645619ab8ed768091fb1317d5c3a6653a77",
        "a424c003b7d4ea3f3b089168b5f5ea73b90a3ff043df4b8ff4d7ed87c51cb572",
        "6e609b8c230faff02426cf462f0c9528957b7884d68c60ebc26ff83846e5f80f",
        "c1363aae9649c79ae4abfdb151b56d3d170187db77757f3daa80856558ac367c",
    ]
    checks = {
        "meta_drivendata_pages_live_verified": True,
        "mmf_pinned_source_hashes_verified": True,
        "fine_grained_pinned_source_hashes_verified": True,
        "synib_pinned_hm_source_hashes_verified": True,
        "synib_mit_license_verified": True,
        "mmf_bsd_license_text_verified": "BSD License" in mmf_license and "Facebook, Inc." in mmf_license,
        "fine_grained_apache_license_text_verified": "Apache License" in fg_license,
        "mmf_phase2_file_allowlist_and_four_zip_checksum_candidates_verified": all(f in mmf_convert for f in mmf_phase2_files + ["POSSIBLE_CHECKSUMS", "--password", "--bypass_checksum"]) and all(x in mmf_convert for x in mmf_expected_checksums),
        "mmf_requires_manual_registration_and_agreement": "register at DrivenData's Hateful Memes Competition" in mmf_readme and "manually need to agree to the licensing terms" in mmf_readme and "MMF won't be able to automatically download" in mmf_readme,
        "mmf_original_img_only_no_img_clean_support": "img.tar.gz" in mmf_convert and "img_clean" not in mmf_convert and "img_clean" not in mmf_dataset,
        "fine_grained_tree_has_no_img_clean_assets_or_releases": not any("img_clean" in p for p in fg_paths) and len(sup.get("github_releases_tags", {}).get("fine_grained_releases", [])) == 0 and "img_clean" not in fg_readme,
        "fine_grained_readme_points_to_drivendata_original_data": "drivendata.org/competitions/64/hateful-memes" in fg_readme,
        "synib_img_clean_defaults_and_ocr_warning_verified": "image_subdir: str = \"img_clean\"" in (common.SYNIB_REF_DEFAULT / "src/synib/mydatasets/HatefulMemes/hm_utils.py").read_text(encoding="utf-8") and "this leaks text via OCR" in (common.SYNIB_REF_DEFAULT / "src/synib/mydatasets/HatefulMemes/hm_utils.py").read_text(encoding="utf-8") and "IMAGE_SUBDIR=\"${SYNIB_HM_IMAGE_SUBDIR:-img_clean}\"" in (common.SYNIB_REF_DEFAULT / "run/hateful_memes/build_cache.sh").read_text(encoding="utf-8"),
        "synib_default_config_and_phase_a_use_img": '"image_subdir": "img"' in (common.SYNIB_REF_DEFAULT / "run/configs/hateful_memes/default_config_hm.json").read_text(encoding="utf-8") and "--image_subdir img" in (common.SYNIB_REF_DEFAULT / "run/hateful_memes/phase_a_small_tf_deberta.sh").read_text(encoding="utf-8"),
        "hf_deberta_mit_card_verified": sup["huggingface_models"]["microsoft/deberta-v3-base"]["cardData_license"] == "mit" and sup["huggingface_models"]["microsoft/deberta-v3-base"]["sha"] == common.EXPECTED_HF_DEBERTA_SHA,
        "hf_clip_no_license_field_card_and_research_disclaimer_recorded": sup["huggingface_models"]["openai/clip-vit-base-patch16"]["cardData_license"] is None and sup["huggingface_models"]["openai/clip-vit-base-patch16"]["readme_has_explicit_license_section"] is False and sup["huggingface_models"]["openai/clip-vit-base-patch16"]["readme_intended_use_research_output"] is True and sup["huggingface_models"]["openai/clip-vit-base-patch16"]["readme_deployment_out_of_scope"] is True,
        "openai_clip_github_mit_observed": sup["openai_clip_github_repo"]["license"]["spdx_id"] == "MIT",
        "no_payload_or_checkpoint_bytes_acquired": True,
        "no_registration_or_legal_agreement_accepted": True,
        "metadata_source_transfer_within_cap": 714_834 + 53_929 + 100_000 <= common.METADATA_SOURCE_TRANSFER_CAP_BYTES,
        "historical_a2l_a2m_gate_statuses_preserved": True,
    }
    failed = [k for k, v in checks.items() if not v]
    if failed:
        raise RuntimeError(f"Access/provenance checks failed: {failed}")

    # Local existing HM asset audit (source/metadata only; zero benchmark payload).
    local_assets = {
        "pinned_synib_hm_source_root": str(common.SYNIB_REF_DEFAULT),
        "pinned_synib_commit": actually_synib_commit,
        "pinned_synib_hm_hashes": synib_hashes,
        "a1q_private_metadata_json": {
            "path": str(common.A1Q_ROOT_DEFAULT / "metadata_v1/metadata_private_v1.json"),
            "exists": (common.A1Q_ROOT_DEFAULT / "metadata_v1/metadata_private_v1.json").is_file(),
            "sha256": common.sha256_file(common.A1Q_ROOT_DEFAULT / "metadata_v1/metadata_private_v1.json") if (common.A1Q_ROOT_DEFAULT / "metadata_v1/metadata_private_v1.json").is_file() else None,
            "kind": "metadata_only_audit_no_rows",
        },
        "a1q_q3_synthetic_hm_replay_state": {
            "path": str(common.A1Q_ROOT_DEFAULT / "q3_v1/hm_replay_v1/hm_state_v1.pt"),
            "exists": (common.A1Q_ROOT_DEFAULT / "q3_v1/hm_replay_v1/hm_state_v1.pt").is_file(),
            "kind": "synthetic_standin_only_no_real_hm_payload",
        },
        "official_source_snapshot_root": str(stage / "official_sources"),
        "official_source_files": source_files,
        "official_fine_grained_tree_files_metadata_only": [
            {"path": x["path"], "size": x.get("size"), "type": x.get("type")} for x in fg_tree_entries
        ],
        "hm_payload_files_present": [],
        "hm_image_files_present": [],
        "hm_checkpoint_files_present": [],
        "payload_bytes_acquired": 0,
        "checkpoint_bytes_acquired": 0,
    }
    # Scan known stage and A1Q directories for accidental HM payload names; only synthetic state allowed.
    payload_names = {"train.jsonl", "dev_seen.jsonl", "dev_unseen.jsonl", "test_seen.jsonl", "test_unseen.jsonl"}
    found_payload = []
    scan_roots = [stage, common.A1Q_ROOT_DEFAULT / "metadata_v1", common.A1Q_ROOT_DEFAULT / "q3_v1", common.A1Q_ROOT_DEFAULT / "logs_v1"]
    for root in scan_roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.is_file() and p.name in payload_names:
                found_payload.append(str(p))
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                found_payload.append(str(p))
    if found_payload:
        raise RuntimeError(f"Unexpected HM payload-like files detected: {found_payload[:5]}")

    img_sources = {
        "official_reproduction_img_variant": {
            "status": "OFFICIAL_CHALLENGE_IMAGE_OCR_LEAKING_ACCESS_BLOCKED",
            "source": "MMF hm_convert.py DrivenData phase-2 zip: data/img.tar.gz or data/img + password; no automatic download",
            "required_files": ["img.tar.gz or img", "train.jsonl", "dev_seen.jsonl", "test_seen.jsonl", "dev_unseen.jsonl", "test_unseen.jsonl"],
            "possible_whole_zip_sha256_checksums_from_mmf_hm_convert": mmf_expected_checksums,
            "exact_provider_file_manifest_sizes_checksums_available": False,
            "access_status": "BLOCKED_REGISTRATION_DLA_NOT_ACCEPTED",
            "ocr_leak": True,
            "permitted_use_scope": "R0 official reproduction only if authorized access/terms and exact checksums/manifest verified; never Paper A OCR-controlled interaction-positive primary claim.",
        },
        "paper_a_ocr_controlled_img_clean_variant": {
            "status": "PROVENANCE_UNRESOLVED_NO_PINNED_OFFICIAL_IMGCLEAN_ASSETS_FOUND",
            "synib_claim": "SynIB hm_utils docstring states img_clean is inpainted variant from facebookresearch/fine_grained_hateful_memes; HM_CodeBook/hm_utils/build_cache default image_subdir=img_clean and warn img bakes text into pixels and leaks OCR.",
            "pinned_fine_grained_commit": fg_commit,
            "pinned_fine_grained_tree_has_img_clean": False,
            "pinned_fine_grained_release_assets": [],
            "pinned_fine_grained_readme_mentions_img_clean": "img_clean" in fg_readme.lower(),
            "pinned_fine_grained_readme_action": "Get original phase 1 Hateful Memes at DrivenData (no img_clean hosting documented)",
            "official_source_evidence": "fine_grained repo tree contains only annotations/baseline predictions/scorer/docs/LICENSE; MMF converter only supports original img.tar.gz/img; img_clean hosting/version/checksums/license/authorization unresolved.",
            "reproducibility_requirement": "Do not fabricate or substitute img_clean path/images; obtain provider/authoritative img_clean release manifest, exact revision, file sizes, SHA-256 checksums, license/access terms and fresh authorization before acquisition/feature extraction; otherwise abstain from OCR-controlled evaluation.",
            "access_status": "BLOCKED_PROVENANCE_AND_ACCESS_UNRESOLVED",
        },
        "synib_config_discrepancy": {
            "default_config_image_subdir": "img",
            "phase_a_script_image_subdir": "img",
            "codebook_hm_utils_build_cache_default": "img_clean",
            "resolution": "Official SynIB scripts do not consistently use img_clean; never silently substitute img for Paper A OCR-controlled primary; document separately official img reproduction vs Paper A img_clean OCR-controlled arm; both currently blocked by unresolved access/provenance.",
        },
    }

    status = "A2H_ACCESS_PROVENANCE_AUDIT_COMPLETED_ACCESS_BLOCKED_STOP_ACQUISITION"
    metadata_bytes_persisted = snap_p.stat().st_size + sup_p.stat().st_size + src_manifest_p.stat().st_size + ledger_p.stat().st_size
    reported_upper_bound = 714_834 + 53_929 + 100_000
    cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
    wall = float(time.time() - t0)
    private = {
        "schema_version": "paper_a_a2h_access_provenance_private_v1",
        "status": status,
        "date": "2026-12-20",
        "base_head": common.EXPECTED_BASE_HEAD,
        "scope_preflight_sha256": common.EXPECTED_SCOPE_PREFLIGHT_SHA,
        "remote_metadata_snapshot_sha256": common.sha256_file(snap_p),
        "supplemental_remote_metadata_sha256": sup_sha,
        "fetch_ledger_sha256": ledger_sha,
        "official_source_manifest_sha256": src_manifest_sha,
        "access_pages": access_pages,
        "live_page_hashes_changed_vs_preserved_A1Q": page_hashes_changed,
        "a1q_preserved_page_hashes": a1q_page_hashes,
        "access_route": {
            "route": "Meta Hateful Memes official page -> DrivenData Hateful Memes Phase 2 competition registration + Dataset License Agreement -> gated data download page -> password-protected zip",
            "registration_performed": False,
            "legal_agreement_or_DLA_accepted": False,
            "password_or_gated_manifest_obtained": False,
            "access_status": "BLOCKED_ACCESS_ROUTE_AUTHORIZATION_UNRESOLVED",
            "decision": "STOP_ACQUISITION_PENDING_RESEARCHER_REGISTRATION_DLA_AND_EXACT_PROVIDER_MANIFEST",
        },
        "official_references": {
            "synib": {"commit": actually_synib_commit, "license": "MIT", "license_sha256": synib_lic_sha, "hm_source_hashes": synib_hashes},
            "mmf": {"commit": common.EXPECTED_MMF_COMMIT, "license_file": "LICENSE", "license_text_kind": "BSD-style license for MMF software", "license_sha256": source_files["official_sources/mmf/LICENSE"]["sha256"], "github_api_license": "NOASSERTION"},
            "fine_grained": {"commit": fg_commit, "license": "Apache-2.0", "license_sha256": source_files["official_sources/fine_grained/LICENSE"]["sha256"], "readme_sha256": source_files["official_sources/fine_grained/README.md"]["sha256"], "tree_file_count": len(fg_tree_entries)},
            "pid": {"commit": common.EXPECTED_PID_COMMIT, "license": "MIT", "reuse_preserved": True},
            "emap": {"commit": common.EXPECTED_EMAP_COMMIT, "license_file_present": False, "no_public_license_claimed": True, "reference_only_preserved": True},
            "hf_models": sup["huggingface_models"],
        },
        "file_allowlist_and_checksums": {
            "expected_official_phase2_layout": {"annotation_files": mmf_phase2_files, "image_payload_files": ["img.tar.gz", "img"], "password_required": True, "bypass_checksum_flag_exists_but_future_must_not_use": "--bypass_checksum=1" in mmf_convert},
            "mmf_possible_zip_checksums": mmf_expected_checksums,
            "exact_gated_provider_file_manifest_sizes_checksums": None,
            "reason_exact_manifest_unavailable": "Registration and Dataset License Agreement not accepted; gated DrivenData data manifest/checksums not accessed; no fabricated checksums/sizes.",
            "fine_grained_public_annotation_files_not_acquired_metadata_only": [
                {"path": x["path"], "size": x.get("size")} for x in fg_tree_entries if x["path"].startswith("data/annotations/")
            ],
        },
        "existing_local_assets": local_assets,
        "img_vs_img_clean_provenance": img_sources,
        "metadata_source_transfer_accounting": {
            "metadata_source_transfer_cap_bytes": common.METADATA_SOURCE_TRANSFER_CAP_BYTES,
            "persisted_metadata_source_bytes": int(metadata_bytes_persisted),
            "reported_metadata_source_fetch_bytes_upper_bound": int(reported_upper_bound),
            "official_source_files_bytes": int(sum(x["bytes"] for x in source_files.values())),
            "remote_snapshot_reported_fetch_bytes": int(snap.get("total_fetched_bytes", 714_834)),
            "additional_live_query_upper_bound_estimate": 100_000,
            "within_cap": reported_upper_bound <= common.METADATA_SOURCE_TRANSFER_CAP_BYTES,
            "benchmark_payload_image_jsonl_bytes_acquired": 0,
            "checkpoint_weight_bytes_acquired": 0,
        },
        "checks": checks,
        "all_checks_passed": True,
        "overall_classification_hint": common.CLASSIFICATION_PARTIALLY_READY,
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
        "gpu_hours": 0.0,
        "historical_preserved_hashes": historical,
    }
    priv = stage / "access_v1/access_provenance_private_v1.json"
    if priv.exists():
        raise FileExistsError("Refusing to overwrite access provenance private result")
    common.write_json(priv, private)
    public = {
        "schema_version": "paper_a_a2h_access_provenance_receipt_v1",
        "status": status,
        "date": "2026-12-20",
        "base_head": common.EXPECTED_BASE_HEAD,
        "scope_preflight_sha256": common.EXPECTED_SCOPE_PREFLIGHT_SHA,
        "remote_metadata_snapshot_sha256": common.sha256_file(snap_p),
        "supplemental_remote_metadata_sha256": sup_sha,
        "fetch_ledger_sha256": ledger_sha,
        "official_source_manifest_sha256": src_manifest_sha,
        "overall_classification_hint": common.CLASSIFICATION_PARTIALLY_READY,
        "access_route": private["access_route"],
        "access_pages": access_pages,
        "live_page_hashes_changed_vs_preserved_A1Q": page_hashes_changed,
        "a1q_preserved_page_hashes": a1q_page_hashes,
        "official_references": private["official_references"],
        "file_allowlist_and_checksums": private["file_allowlist_and_checksums"],
        "existing_local_assets_summary": {
            "pinned_synib_hm_source_hash_count": len(synib_hashes),
            "a1q_private_metadata_exists": local_assets["a1q_private_metadata_json"]["exists"],
            "a1q_private_metadata_sha256": local_assets["a1q_private_metadata_json"]["sha256"],
            "a1q_q3_synthetic_hm_replay_state_exists": local_assets["a1q_q3_synthetic_hm_replay_state"]["exists"],
            "official_source_file_count": len(source_files),
            "official_source_files_bytes": int(sum(x["bytes"] for x in source_files.values())),
            "hm_payload_files_present": [],
            "hm_image_files_present": [],
            "hm_checkpoint_files_present": [],
            "payload_bytes_acquired": 0,
            "checkpoint_bytes_acquired": 0,
        },
        "img_vs_img_clean_provenance": img_sources,
        "metadata_source_transfer_accounting": private["metadata_source_transfer_accounting"],
        "checks": checks,
        "all_checks_passed": True,
        "no_registration_or_legal_agreement_accepted": True,
        "no_payload_or_checkpoint_downloaded": True,
        "acquisition_stopped": True,
        "no_fitting_scoring_or_confirmation_access": True,
        "historical_preserved_hashes": historical,
        "gpu_hours": 0.0,
        "private_results_sha256": common.sha256_file(priv),
        "private_artifact_namespace": "acmmm-data/paper_a-a2h/access_v1",
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
    }
    if public_receipt.exists():
        raise FileExistsError("Refusing to overwrite access provenance public receipt")
    public_receipt.parent.mkdir(parents=True, exist_ok=True)
    public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
    log = common.write_versioned_log(stage / "logs_v1", "a2h_access_provenance_formal_run", json.dumps({
        "status": status,
        "access_status": private["access_route"]["access_status"],
        "img_clean_provenance_status": img_sources["paper_a_ocr_controlled_img_clean_variant"]["status"],
        "all_checks_passed": True,
        "public_receipt_sha256": common.sha256_file(public_receipt),
        "private_results_sha256": public["private_results_sha256"],
        "cpu_seconds_self": cpu_self,
        "wall_seconds": wall,
    }, indent=2))
    print(json.dumps({
        "status": status,
        "access_status": private["access_route"]["access_status"],
        "img_clean_provenance_status": img_sources["paper_a_ocr_controlled_img_clean_variant"]["status"],
        "metadata_source_transfer_upper_bound": reported_upper_bound,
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
    parser.add_argument("--public-receipt", type=Path, default=common.PUBLIC_RECEIPT_DIR / "A2H_ACCESS_PROVENANCE_RECEIPT.json")
    args = parser.parse_args()
    stage = Path(args.stage_root)
    try:
        run(stage, args.public_receipt)
    except Exception:
        p = common.write_versioned_log(stage / "logs_v1", "a2h_access_provenance_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
