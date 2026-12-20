"""A2-P P5: Hateful Memes second-benchmark access/provenance audit and proposal.

Metadata/reference-only audit: verifies existing A1Q metadata receipts and
pinned official SynIB/EMAP source hashes, audits access route, img_clean
provenance, confounder/duplicate/template leakage risks, official encoder
requirements and resource estimates, and freezes an exact acquisition/
execution proposal. No payload, image, cache, or checkpoint is downloaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

WORKTREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2p_common as common  # noqa: E402

PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = common.STAGE_ROOT_DEFAULT
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"


def canonical_sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(common.json_safe(obj), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--private-out", type=Path, default=STAGE_ROOT_DEFAULT / "second_benchmark_v1/second_benchmark_audit_private_v1.json")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A2P_SECOND_BENCHMARK_AUDIT_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    stage = Path(args.stage_root)
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        freeze = common.require_a2p_freeze(stage)
        historical = common.verify_historical_baseline_preserved()
        a1q_pub_path = PUBLIC_RECEIPT_DIR / "A1Q_METADATA_RECEIPT.json"
        if common.sha256_file(a1q_pub_path) != common.EXPECTED_A1Q_METADATA_PUBLIC_SHA:
            raise ValueError("A1Q metadata public receipt hash mismatch")
        if common.sha256_file(common.A1Q_PRIVATE_METADATA_DEFAULT) != common.EXPECTED_A1Q_PRIVATE_METADATA_SHA:
            raise ValueError("A1Q metadata private JSON hash mismatch")
        a1q = json.loads(a1q_pub_path.read_text(encoding="utf-8"))
        a1q_priv = json.loads(Path(common.A1Q_PRIVATE_METADATA_DEFAULT).read_text(encoding="utf-8"))
        if a1q["hm_reference_metadata"] != a1q_priv["hm_reference_metadata"]:
            raise ValueError("A1Q public/private HM reference metadata disagreement")
        hm_ref = a1q["hm_reference_metadata"]
        if hm_ref.get("access_status") != "BLOCKED_ACCESS_ROUTE_METADATA_ONLY":
            raise ValueError("Unexpected historical Hateful Memes access status")
        synib_root = Path(common.SYNIB_REF_DEFAULT)
        source_file_hashes = {}
        for rel, exp in hm_ref["source_file_sha256"].items():
            p = synib_root / rel
            if not p.is_file():
                raise FileNotFoundError(f"Pinned SynIB HM reference file missing: {p}")
            got = common.sha256_file(p)
            if got != exp:
                raise ValueError(f"Pinned SynIB HM reference hash mismatch {rel}: {got} != {exp}")
            source_file_hashes[rel] = got
        emap_hashes = {}
        for rel in ("README.md", "emap.py"):
            p = Path(common.EMAP_REF_DEFAULT) / rel
            if not p.is_file():
                raise FileNotFoundError(f"Pinned EMAP reference file missing: {p}")
            emap_hashes[rel] = common.sha256_file(p)
        # Static source audit of official HM code/config.
        cb = (synib_root / "src/synib/mydatasets/HatefulMemes/HM_CodeBook.py").read_text(encoding="utf-8")
        hm_utils = (synib_root / "src/synib/mydatasets/HatefulMemes/hm_utils.py").read_text(encoding="utf-8")
        hm_cb = (synib_root / "src/synib/mydatasets/HatefulMemes/HM_CB.py").read_text(encoding="utf-8")
        def_cfg = json.loads((synib_root / "run/configs/hateful_memes/default_config_hm.json").read_text(encoding="utf-8"))
        tier_cfg = json.loads((synib_root / "run/configs/hateful_memes/tiers/small_tf_deberta.json").read_text(encoding="utf-8"))
        build_sh = (synib_root / "run/hateful_memes/build_cache.sh").read_text(encoding="utf-8")
        phase_sh = (synib_root / "run/hateful_memes/phase_a_small_tf_deberta.sh").read_text(encoding="utf-8")
        static = {
            "official_codebook_default_image_subdir_img_clean": 'image_subdir: str = "img_clean"' in cb,
            "official_codebook_vision_clip_b16": 'CLIPVisionModel.from_pretrained(ckpt)' in cb and 'openai/clip-vit-base-patch16' in cb,
            "official_codebook_text_deberta_auto_encoder_cls": 'AutoModel.from_pretrained(ckpt)' in cb and 'microsoft/deberta-v3-base' in cb and 'pooled = hidden[:, 0, :]' in cb,
            "official_codebook_vision_clip_pooler_or_cls": 'pooler_output' in cb,
            "official_codebook_frozen_encoders_fp16_schema": 'requires_grad_(False)' in cb and 'fp_dtype: str = "float16"' in cb and 'img_tokens' in cb and 'txt_tokens' in cb and 'img_pool' in cb and 'txt_pool' in cb,
            "official_codebook_batch_shard_maxlen_defaults": 'batch_size: int = 16' in cb and 'shard_size: int = 2000' in cb and 'max_text_length: int = 64' in cb and 'image_size: int = 224' in cb,
            "official_hm_utils_splits_five_and_label_splits": 'SPLITS = ("train", "dev_seen", "dev_unseen", "test_seen", "test_unseen")' in hm_utils and 'LABELLED_SPLITS = ("train", "dev_seen", "dev_unseen", "test_seen")' in hm_utils,
            "official_hm_utils_warns_img_ocr_leak": 'this leaks text via OCR' in hm_utils and 'img_clean' in hm_utils,
            "official_hm_utils_manual_mmf_layout_sources": 'manually at `config.dataset.data_roots`' in hm_utils and 'drivendata.org/competitions/70/hateful-memes-phase-2/' in hm_utils and 'facebookresearch/fine_grained_hateful_memes' in hm_utils,
            "official_hm_utils_test_unseen_unlabelled": 'record_label' in hm_utils and 'has_labels' in hm_utils and 'None' in hm_utils and 'test_unseen' in hm_utils,
            "official_hm_cb_default_dev_unseen_early_stop_test_seen": 'dev_unseen drives early stopping' in hm_cb and 'test_seen' in hm_cb and 'valid_split' in hm_cb and 'test_split' in hm_cb,
            "official_default_config_image_subdir_img": def_cfg["dataset"]["image_subdir"] == "img",
            "official_default_config_valid_test_cache": def_cfg["dataset"]["valid_split"] == "dev_unseen" and def_cfg["dataset"]["test_split"] == "test_seen" and def_cfg["dataset"]["dataloader_class"] == "HM_MemmapDataloader",
            "official_build_cache_default_env_img_clean": 'IMAGE_SUBDIR="${SYNIB_HM_IMAGE_SUBDIR:-img_clean}"' in build_sh and 'openai/clip-vit-base-patch16' in build_sh and 'microsoft/deberta-v3-base' in build_sh,
            "official_phase_a_script_passes_img_discrepancy": '--image_subdir img' in phase_sh and 'openai/clip-vit-base-patch16' in phase_sh and 'microsoft/deberta-v3-base' in phase_sh,
            "official_tier_small_tf_deberta_encoders_and_fusion": tier_cfg["model"]["model_class"] == "FusionIBModel_Mask" and tier_cfg["model"]["args"]["d_model"] == 512 and tier_cfg["model"]["args"]["cls_type"] == "tf" and tier_cfg["model"]["args"]["fusion_layers"] == 2 and tier_cfg["model"]["args"]["dropout"] == 0.1 and tier_cfg["model"]["args"]["num_classes"] == 2 and len(tier_cfg["model"]["encoders"]) == 2,
            "official_tier_encoder_ckpts_native_dims_768": tier_cfg["model"]["encoders"][0]["args"]["native_dim"] == 768 and tier_cfg["model"]["encoders"][1]["args"]["native_dim"] == 768 and tier_cfg["model"]["encoders"][0]["args"]["ckpt"] == "microsoft/deberta-v3-base" and tier_cfg["model"]["encoders"][1]["args"]["ckpt"] == "openai/clip-vit-base-patch16" and tier_cfg["model"]["encoders"][0]["args"]["live_encode"] is False and tier_cfg["model"]["encoders"][1]["args"]["live_encode"] is False,
        }
        if not all(static.values()):
            raise RuntimeError(f"HM static source audit failed: {[k for k,v in static.items() if not v]}")
        # A1Q code_facts must agree with pinned source static audit.
        code_facts = hm_ref["code_facts"]
        if not (code_facts["codebook_default_image_subdir"] == "img_clean" and code_facts["default_config_image_subdir"] == "img" and code_facts["default_config_valid_split"] == "dev_unseen" and code_facts["default_config_test_split"] == "test_seen" and code_facts["codebook_vision_ckpt"] == "openai/clip-vit-base-patch16" and code_facts["codebook_text_ckpt"] == "microsoft/deberta-v3-base"):
            raise ValueError("A1Q HM code facts disagree with static audit")
        # Adapter contract inspection (source text only; no imports needed for audit).
        adapter_txt = (WORKTREE / "acmmm/paper_a/benchmark_adapters.py").read_text(encoding="utf-8")
        hm_adapter_start = adapter_txt.index("class HatefulMemesAdapter")
        hm_adapter_txt = adapter_txt[hm_adapter_start:]
        adapter_checks = {
            "hm_adapter_requires_img_clean_fails_on_img": "rec[\"image_subdir\"] != \"img_clean\"" in hm_adapter_txt and "bakes text into pixels and leaks OCR" in hm_adapter_txt,
            "hm_adapter_rejects_test_unseen_role": "if split == \"test_unseen\":" in hm_adapter_txt and "cannot enter a target role" in hm_adapter_txt,
            "hm_adapter_requires_all_group_families": all(s in hm_adapter_txt for s in ("group_id", "template_group_id", "phrase_group_id", "source_group_id", "image_sha256")),
            "hm_adapter_duplicate_checks_ids_text_image": "Duplicate HM id detected" in hm_adapter_txt and "Duplicate normalized HM text detected" in hm_adapter_txt and "Duplicate HM image hash detected" in hm_adapter_txt,
            "hm_adapter_role_family_disjointness_check": "_check_group_disjoint_role_families" in hm_adapter_txt and "normalized_text" in hm_adapter_txt,
            "hm_adapter_requires_provenance_source_version": "provenance.source_version" in hm_adapter_txt,
            "hm_adapter_feature_id_alignment": "_validate_features_alignment(records, features, n_rows=n_rows, id_key=\"id\")" in hm_adapter_txt,
        }
        if not all(adapter_checks.values()):
            raise RuntimeError(f"HM adapter static audit failed: {[k for k,v in adapter_checks.items() if not v]}")
        # Exact acquisition/execution proposal (proposal only; zero transfer/download now).
        proposal = {
            "schema_version": "paper_a_a2p_second_benchmark_hateful_memes_proposal_v1",
            "status": "PROPOSAL_ONLY_BLOCKED_ACCESS_ROUTE_METADATA_ONLY",
            "date": "2026-12-20",
            "base_head": common.EXPECTED_BASE_HEAD,
            "dataset": {
                "name": "Hateful Memes (Meta/DrivenData challenge release; Fine-Grained Hateful Memes img_clean variant)",
                "access_route": "Official Meta Hateful Memes page -> DrivenData phase-2 registration and Dataset License Agreement (no registration/license acceptance performed by agent or in A2-P)",
                "official_pages_verified_in_a1q": hm_ref["official_pages"],
                "github_metadata_verified_in_a1q": hm_ref["github_metadata"],
                "access_status": "BLOCKED_ACCESS_ROUTE_METADATA_ONLY",
                "provider_revision_required_before_acquisition": "exact DrivenData release identifier/checksums and fine_grained_hateful_memes release commit/file manifest must be recorded; current A1Q metadata has unresolved MMF/fine-grained head SHA and no gated file checksums (must not fabricate)",
                "license_terms": "DrivenData Dataset License Agreement governs challenge data; fine_grained_hateful_memes repository declared Apache-2.0 by GitHub metadata; confirm data redistribution/use terms and institutional/IRB requirements before acquisition; no acceptance performed",
                "zero_payload_or_checkpoint_download_in_a2p": True,
            },
            "provenance_and_img_clean": {
                "original_hm_img": "original memes with text baked into pixels; OCR shortcut/leak risk; SynIB hm_utils explicitly warns 'this leaks text via OCR'; default_config_hm.json sets image_subdir='img' and phase_a script passes --image_subdir img",
                "primary_required_image_subdir": "img_clean",
                "img_clean_source": "facebookresearch/fine_grained_hateful_memes inpainted variant (Apache-2.0 per A1Q GitHub metadata; exact release/checksums pending authorized access)",
                "official_discrepancy": hm_ref["code_facts"]["discrepancy_img_vs_img_clean"],
                "resolution": "Primary Hateful Memes benchmark must use img_clean; official config/phase_a script img setting is overridden via documented wrapper/CLI override without modifying upstream source; img may only be evaluated as a separately preregistered OCR-sensitivity arm if explicitly approved, never primary and never silently substituted",
                "split_files_required": ["train.jsonl", "dev_seen.jsonl", "dev_unseen.jsonl", "test_seen.jsonl", "test_unseen.jsonl"],
                "labelled_splits": ["train", "dev_seen", "dev_unseen", "test_seen"],
                "test_unseen_rule": "test_unseen has no public labels and can never enter a Paper A target/confirmation role; adapter fails closed",
            },
            "confounder_grouping_duplicate_template_leakage_audit_plan": {
                "required_manifest_fields_by_adapter": ["id", "text", "label", "role", "split", "group_id", "template_group_id", "phrase_group_id", "source_group_id", "image_sha256", "image_subdir"],
                "pre_scoring_audit_steps": [
                    "verify exact provider metadata/file checksums and row-to-image layout under authorized acquisition receipt",
                    "compute duplicate checks across full candidate pool: exact IDs, normalized whitespace/case text, image SHA-256, text-template/prefix patterns, shared source/image provenance; report counts including cross-split overlaps",
                    "derive deterministic confounder families from official metadata/text/image hashes/fine-grained annotations (no label-informed hand curation); if required fields group_id/template_group_id/phrase_group_id/source_group_id cannot be honestly constructed from available metadata, block and request provider metadata rather than fabricate group IDs",
                    "validate all six families (group_id, template_group_id, phrase_group_id, source_group_id, image_sha256, normalized_text) are role-disjoint across development roles and any prospective confirmation role; adapter already fails closed on duplicates and cross-role family leakage",
                    "if strict group-disjoint role assignment is impossible without outcome-informed replacement, report limitation and block confirmation/proceed only with explicitly approved restricted scope; do not weaken group definitions or reuse exposed roles",
                ],
                "proposed_role_policy": "use labelled splits train for source_train and predeclared disjoint subsets of dev_seen/dev_unseen for source_select/source_assess/development_assess pending group audit; reserve a labelled split (test_seen only if group-disjoint across all families and sealed) or an unexposed group-disjoint subset for prospective confirmation_assess; freeze role-group manifest hash before any scoring; never use test_unseen as target; no confirmation access in A2-P",
                "no_exposed_role_reuse": "any role inspected during development is excluded from prospective confirmation",
            },
            "official_encoder_and_model_requirements": {
                "official_tier": "small_tf_deberta (FusionIBModel_Mask, d_model=512, cls_type='tf', fusion_layers=2, dropout=0.1, num_classes=2, feature-cache live_encode=false, bias_infusion disabled/multi_loss combined=1)",
                "vision_encoder": {"official_model": "CLIPVisionModel", "checkpoint": "openai/clip-vit-base-patch16", "native_dim": 768, "preprocessing": "CLIPImageProcessor + Resize((224,224)); fp16 cached tokens/pool", "frozen": True},
                "text_encoder": {"official_model": "AutoModel", "checkpoint": "microsoft/deberta-v3-base", "native_dim": 768, "tokenizer_max_length": 64, "pooling": "encoder CLS token position 0", "frozen": True},
                "feature_cache": {
                    "official_builder": "src/synib/mydatasets/HatefulMemes/HM_CodeBook.py via run/hateful_memes/build_cache.sh",
                    "record_schema": ["id", "label", "text", "img_tokens (N_img,D_v) fp16", "img_pool (D_v,) fp16", "txt_tokens (N_txt,D_t) fp16", "txt_pool (D_t,) fp16", "txt_mask"],
                    "defaults": {"batch_size": 16, "shard_size": 2000, "max_text_length": 64, "image_size": 224, "fp_dtype": "float16"},
                    "encoder_checkpoint_gate": "exact Hugging Face commit revision, license/use terms, config/tokenizer/weight hashes and size must be frozen before any encoder weight download; no encoder checkpoint download in A2-P; model source/encoder implementation must be recorded in fresh private acquisition receipt",
                },
                "official_reference_scripts": ["run/hateful_memes/build_cache.sh", "run/hateful_memes/phase_a_small_tf_deberta.sh", "run/configs/hateful_memes/default_config_hm.json", "run/configs/hateful_memes/tiers/small_tf_deberta.json", "src/synib/mydatasets/HatefulMemes/HM_CodeBook.py"],
                "documented_deviation_from_phase_a": "official phase_a script builds cache with --image_subdir img; Paper A primary execution wrapper must pass img_clean (matching build_cache.sh default and HM_CodeBook/hm_utils recommendation) and record the deviation; do not modify pinned upstream source",
            },
            "exact_acquisition_proposal_sequence": [
                "1. Researcher confirms access route: complete DrivenData registration/Dataset License Agreement directly if appropriate; record provider revision/terms evidence; agent does not accept licenses or register accounts.",
                "2. Freeze exact private acquisition manifest: every provider file path, size, checksum, release/revision, destination under approved persistent project storage outside Git worktree, quota/free-space check, institutional/IRB determination, and separate fresh scope/resource receipt before any transfer.",
                "3. Verify exact fine_grained_hateful_memes img_clean source revision/files/checksums and license terms; verify all five split JSONLs and img_clean image mapping; if any checksum/manifest unavailable, stop before transfer.",
                "4. Acquire only approved allowlisted files within approved transfer ceiling; recompute local checksums and record count/bytes; zero unapproved payloads; preserve receipt of failures/retries counted.",
                "5. Run metadata-only duplicate/template/phrase/source/image-hash leakage audit and construct frozen role-group manifest; freeze candidate protocol and adapter qualification tests before any model training/scoring.",
                "6. Freeze exact HF encoder checkpoint commits/license terms/checksums and build feature cache with official HM_CodeBook unchanged using img_clean (documented wrapper), recording per-example counts/dims/provenance/alignment; verify frozen features by independent replay.",
                "7. Only after explicit separate approval and frozen protocol: execute bounded Paper A candidate training/evaluation on development roles with source_train/source_select-only fitting/selection; keep prospective confirmation role sealed until protocol candidates/selection rules frozen, then single authorized pass; no A2-P execution now.",
            ],
            "resource_estimates_and_proposed_future_caps": {
                "basis": "Exact dataset row counts and provider file sizes are unresolved under blocked access metadata; estimates below are conditional planning figures, not measured payload sizes. Official HM_CodeBook record schema provides deterministic per-example feature-size formula: img_tokens ~197x768 fp16 + img_pool 768 fp16 + txt_tokens <=64x768 fp16 + txt_pool 768 fp16 + small metadata/overhead ~= 0.40 MB/sample (e.g., ~4 GB per 10k examples) before shard/FS overhead; JSONL/image storage additionally equals provider manifest sizes.",
                "estimated_feature_cache_bytes_per_example_approx": 404000,
                "estimated_feature_cache_bytes_for_10k_examples_approx": 4040000000,
                "estimated_cache_build_compute": "one frozen-encoder forward pass over all approved labelled+unlabelled images/text; sequential official batch_size=16/shard_size=2000 script; CPU/GPU-hours scale linearly with row count and must be measured/frozen in acquisition receipt; no training in cache build",
                "estimated_future_execution": "Paper A fusion-family training/evaluation over predeclared bounded seeds/folds/models, each trained on source_train, checkpointed on source_select; requires separate protocol and resource ceiling; not executed or authorized here",
                "proposed_future_caps_pending_separate_approval": {"cpu_core_hours": 200.0, "a6000_gpu_hours": 30.0, "transfer_bytes": 15000000000, "additional_storage_bytes": 30000000000, "new_paper_a_large_pretrained_backbones": 0, "approved_frozen_HF_encoders_only_after_license_gate": ["openai/clip-vit-base-patch16", "microsoft/deberta-v3-base"], "new_packages": 0, "confirmation_access_before_frozen_protocol": 0},
                "a2p_actual_payload_checkpoint_download_bytes": 0,
                "a2p_actual_gpu_hours": 0.0,
                "over_cap_rule": "stop before acquisition/execution and request separate approval if any manifest/checksum/license/quota/row-count/cost differs or cap would be exceeded",
            },
            "risks_and_blockers": [
                "Access blocked: DrivenData registration + Dataset License Agreement not accepted; no registration/license acceptance performed.",
                "Exact gated HM file manifest/checksums and provider revision unresolved; MMF/fine-grained GitHub head SHA unresolved in A1Q metadata; no checksums fabricated.",
                "Encoder checkpoint commits/licenses/terms unresolved; no weight download; HF terms/identity must be frozen before cache build.",
                "img vs img_clean discrepancy: official default config/phase_a script use img; primary requires img_clean with documented wrapper override.",
                "Confounder/duplicate/template leakage risk: official HM JSONLs may not supply all required group families; if honest deterministic grouping cannot be built, block or explicitly restrict scope rather than weaken groups.",
                "Group-disjoint external confirmation may be impossible if templates/phrases/source images are shared across labelled splits; prospective confirmation requires sealed unexposed group-disjoint role or must report limitation.",
                "test_unseen is unlabelled and cannot be used as target/confirmation evaluated role.",
                "Feature-cache compute/storage estimates depend on unresolved row counts; exact measurement required in fresh acquisition receipt before transfer.",
            ],
            "decision": "SECOND_BENCHMARK_PROPOSAL_PREPARED_BUT_BLOCKED_PENDING_RESEARCHER_LICENSE_REGISTRATION_MANIFEST_AND_APPROVAL",
        }
        checks = {
            "a1q_metadata_public_hash_verified": True,
            "a1q_metadata_private_hash_verified": True,
            "a1q_public_private_hm_section_equal": True,
            "all_pinned_synib_hm_reference_hashes_verified": True,
            "all_pinned_emap_reference_hashes_verified": True,
            "official_hm_static_source_checks_passed": True,
            "paper_a_hm_adapter_fail_closed_checks_passed": True,
            "access_status_blocked_metadata_only_preserved": hm_ref["access_status"] == "BLOCKED_ACCESS_ROUTE_METADATA_ONLY",
            "img_clean_primary_with_documented_override": proposal["provenance_and_img_clean"]["primary_required_image_subdir"] == "img_clean" and "img_clean" in proposal["provenance_and_img_clean"]["resolution"] and "override" in proposal["provenance_and_img_clean"]["resolution"],
            "test_unseen_excluded_from_target_roles": "test_unseen" not in proposal["provenance_and_img_clean"]["labelled_splits"] and "never enter" in proposal["provenance_and_img_clean"]["test_unseen_rule"],
            "zero_payload_checkpoint_download_declared": proposal["resource_estimates_and_proposed_future_caps"]["a2p_actual_payload_checkpoint_download_bytes"] == 0,
            "proposal_requires_license_registration_manifest_freeze": "Dataset License Agreement" in proposal["dataset"]["access_route"] and "freeze exact private acquisition manifest" in proposal["exact_acquisition_proposal_sequence"][1].lower(),
            "proposal_requires_group_disjoint_confirmation_or_block": any("if strict group-disjoint role assignment is impossible" in x and "block" in x.lower() for x in proposal["confounder_grouping_duplicate_template_leakage_audit_plan"]["pre_scoring_audit_steps"]),
        }
        if not all(checks.values()):
            raise RuntimeError(f"P5 checks failed: {[k for k,v in checks.items() if not v]}")
        proposal_sha = canonical_sha(proposal)
        cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
        cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
        wall = float(time.time() - t0)
        private = {
            "schema_version": "paper_a_a2p_second_benchmark_audit_private_v1",
            "status": "A2P_SECOND_BENCHMARK_METADATA_PROPOSAL_COMPLETED_BLOCKED_ACCESS_ROUTE",
            "date": "2026-12-20",
            "base_head": common.EXPECTED_BASE_HEAD,
            "freeze_receipt_sha256": common.sha256_file(PUBLIC_RECEIPT_DIR / "A2P_PRE_SCORE_FREEZE_RECEIPT.json"),
            "freeze_contract_sha256": freeze["frozen_contract_sha256"],
            "a1q_metadata_public_receipt_sha256": common.EXPECTED_A1Q_METADATA_PUBLIC_SHA,
            "a1q_metadata_private_json_sha256": common.EXPECTED_A1Q_PRIVATE_METADATA_SHA,
            "hm_reference_metadata_from_a1q": hm_ref,
            "pinned_synib_source_hashes_verified": source_file_hashes,
            "pinned_emap_reference_hashes": emap_hashes,
            "official_hm_source_static_checks": static,
            "hm_adapter_static_checks": adapter_checks,
            "proposal": proposal,
            "proposal_canonical_sha256": proposal_sha,
            "validation_checks": checks,
            "all_validation_checks_passed": True,
            "historical_e1c_e1b_preserved_hashes": historical,
            "no_payload_or_checkpoint_downloaded": True,
            "no_confirmation_access": True,
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
            "gpu_hours": 0.0,
        }
        if args.private_out.exists():
            raise FileExistsError("Refusing to overwrite existing second benchmark private output")
        common.write_json(args.private_out, private)
        public = dict(private)
        public["schema_version"] = "paper_a_a2p_second_benchmark_audit_receipt_v1"
        public["private_results_sha256"] = common.sha256_file(args.private_out)
        public["private_artifact_namespace"] = "acmmm-data/paper_a-a2p/second_benchmark_v1"
        if args.public_receipt.exists():
            raise FileExistsError("Refusing to overwrite existing second benchmark public receipt")
        args.public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
        log = common.write_versioned_log(log_root, "a2p_second_benchmark_audit_formal_run", json.dumps({
            "status": public["status"],
            "proposal_canonical_sha256": proposal_sha,
            "public_receipt_sha256": common.sha256_file(args.public_receipt),
            "private_results_sha256": public["private_results_sha256"],
            "all_validation_checks_passed": True,
        }, indent=2))
        print(json.dumps({
            "status": public["status"],
            "proposal_canonical_sha256": proposal_sha,
            "public_receipt_sha256": common.sha256_file(args.public_receipt),
            "all_validation_checks_passed": True,
            "log": str(log),
        }, indent=2))
    except Exception:
        p = common.write_versioned_log(log_root, "a2p_second_benchmark_audit_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
