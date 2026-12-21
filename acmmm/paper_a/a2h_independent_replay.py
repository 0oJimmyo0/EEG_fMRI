"""A2-H H4 independent zero-production-import replay + fail-closed tamper checks.

Imports only stdlib + numpy. Does not import acmmm or any a2h/production module.
Replays public receipts, canonical protocol, provenance/access/license/source facts,
partition blocked state, pipeline static facts + synthetic guard results, proposed
freeze non-execution/abstention/regret/tier semantics, and recomputes classification.
No fitting/scoring/payload access/confirmation access.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import resource
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
PROJECT_DATA_ROOT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore")
STAGE_ROOT_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/paper_a-a2h"
A1Q_ROOT = PROJECT_DATA_ROOT / "acmmm-data/paper_a-a1q"
SYNIB_REF = A1Q_ROOT / "refs/SynIB"

EXPECTED_BASE_HEAD = "d2525577713c2daaa6600d3db9af402ba18765d2"
EXPECTED_SCOPE_SHA = "560eba1ff64faea9d7f6382b441d7ac4bd68ce4cb8f14487342f3e45464fe744"
EXPECTED_REMOTE_SNAPSHOT_SHA = "e30d5a9b7633b9162890bd6843546801e7a8f7e8e1e91a24e5da19b0f2f13290"
EXPECTED_SOURCE_MANIFEST_SHA = "c75e85c7ca68a3476cad83ebab6a91f4ffd9f7a392c990914186e43da921c7e1"
EXPECTED_COMMITS = {
    "SynIB": "3f3d3b86b7487a51175fe362e3b911ddd4c06e16",
    "PID": "a4d9eef88a389da8ac75bd6376c76404988332d0",
    "EMAP": "b14bed3dbb4b2bba417fa4974f113506e596483c",
    "MMF": "8dbafaeadd60d66867d682752e005eb3daf3bf61",
    "FG": "845c5f8628209ae6f8d2f391aeb6eea2bb007a07",
}
EXPECTED_HF = {"deberta": "8ccc9b6f36199bec6961081d44eb72fb3f7353f3", "clip": "57c216476eefef5ab752ec549e440a49ae4ae5f3"}
EXPECTED_HISTORICAL = {
    "A1Q_METADATA_RECEIPT.json": "ce25c5dbf28228eb4e44efa177550c641732eb6d4b4ca9899ef8612e834753c0",
    "A1E1C_FINAL_VERIFICATION_RECEIPT.json": "a66f164d1682b6cbabe36c2a2a02f5b245d1f15bd1eb43ff01faf19654e0872c",
    "A2P_FINAL_VERIFICATION_RECEIPT.json": "55647dd63f30509d75228c4e44795266fcecb48a1f33463d10dbbe57c184a557",
    "A2P_SECOND_BENCHMARK_AUDIT_RECEIPT.json": "46837e1522273af01cf9fa87bbf87ca674de260b41250dd4e8cc51770daa8981",
    "A2L_FINAL_VERIFICATION_RECEIPT.json": "fbcffa5d9208a475df24245081e7df12668591575a5ff1f12eb8d9ab46b59677",
    "A2M_FINAL_VERIFICATION_RECEIPT.json": "2c44f5aeac2e99c074251762c93ad2f298e62e59010ef20aee1aeac862de5558",
    "A2M_PROVENANCE_RECEIPT.json": "6a5084aa513caf41c4d655429a18783cbc3bf0031211262156bc2dd214b05ace",
    "A2M_BENCHMARK_PARTITION_AUDIT_RECEIPT.json": "161d83f45ea9382450cb2ca445c33f36fc43420fe17ac506e7b45afc3edd5a7a",
    "A2M_RESOURCE_ACCOUNTING_RECEIPT.json": "3eebf60afae75f897cf9f70f8654acdb0bd8d2133d58cfe646986c025774fbb6",
}
EXPECTED_SYNIB_HASHES = {
    "src/synib/mydatasets/HatefulMemes/HM_CodeBook.py": "4bfb61f03e7ede712f0476e093d47dfe9d1a29d62ffbf27ca09e14c302abceb5",
    "src/synib/mydatasets/HatefulMemes/HM_CB.py": "13a77bf4fe4cd050f3eaa84758b808ce2fb4076cdd6500903093cf35e2d46c3b",
    "src/synib/mydatasets/HatefulMemes/HMDataset.py": "f3889737bda92fbea943495c61549d32a20f1979850bdeb7c1de4b5174c13c01",
    "src/synib/mydatasets/HatefulMemes/hm_utils.py": "0c37e4891ec63531bfa28689b6d23eae7b38bc581a41994b9e96784070a1834c",
    "run/configs/hateful_memes/default_config_hm.json": "b5c417ba669a0cd5987e0c0ac6ca1c7c524ebb6313ab45e7e34ed6fc44aa0635",
    "run/configs/hateful_memes/tiers/small_tf_deberta.json": "2d30c9e45ed3c3fb87f5b676c2636971493988526d5d96a4a26987e13e34426c",
    "run/hateful_memes/build_cache.sh": "a2937ccd061f039873e58b83bb6d33775ea12a4ca34d23a5214b34c6f1ec4ace",
    "run/hateful_memes/phase_a_small_tf_deberta.sh": "1c16e4e7ae208509680bfaec3c0263ecc8b9d9117b69f22d8b38c969c81ad616",
    "run/hateful_memes/pipeline_smoke.sh": "3cb8d16179287c5dc73197d3d1a2e9f997f2cf84a19860f57732540bbce08c3a",
    "docs/REPRODUCE.md": "9ce02186d2f954b62d2079f0d3f14ec89a05d5b8b5b0a3563b15023077cee136",
    "src/synib/models/vision_text/hf_text.py": "7a81eaa8b21d4b9250626293c8f0dc7dbe4bd4a550d6faf26a09773234d7da0f",
    "src/synib/models/vision_text/clip_vision.py": "ad802b969eed0ab54a1f860426abae6b1585b6a46efce6538d4106e5358b3364",
    "src/synib/models/vlm/synib_mask_model.py": "5d40c11f8440ba0426440a77c7792b24cb2d70440f8c82e426f40821a6efee49",
    "src/synib/entrypoints/train.py": "f4bbac61babdfdfc8fa28fe35d60838c8ba9e0fa9e9f6e2570c3df8f806b019b",
    "src/synib/training/pipeline/agent.py": "16510973253509d5da0d5ae481185a31f2848b2940d871c436b29f2349af19f1",
    "src/synib/training/pipeline/helpers/Trainer.py": "a75c199ae6c0163dd6fb181aaa2b3ea38b6172287fbf5a84e4a4b53cc5e73091",
    "src/synib/models/vision_text/fusion_adapters.py": "1ebd9873e9ab5478e2bd62317a6a04d32727abd47c15ca8678d6950d9b0d7745",
    "src/synib/models/README.md": "a62aaccd688226a195e8f12d2aaa8699a8f8661fdacb175acc46a9f4c853f82f",
    "run/configs/hateful_memes/methods/dnr.json": "1dbf985ac2c6f07928232cc6f310ee8cef82390966385bedccaf54d671f78031",
    "run/configs/hateful_memes/methods/masking_only_learned.json": "7cd8841d6dd95eecc9d93b3df29e279b57626b69c355849635fd015ac10d5860",
    "run/configs/hateful_memes/methods/masking_only_random.json": "e7ac70350205f289e9f2ae596265d85160a297cd4d219916d3fd855f36fa693d",
    "run/configs/hateful_memes/methods/mcr.json": "84b0f411d28df944e71992c6e6b7fb2619de84cceaf9deadffcab47db966a734",
    "run/configs/hateful_memes/methods/mmpareto.json": "61b7b0d22a3fbaa641c5864d9a8161d943893b14dac21052bc0db8ae3e139333",
    "run/configs/hateful_memes/methods/reconboost.json": "679d831be963b9954f66ef20874e9dd8bd0e32bc4772178b96bb758c24542999",
    "run/configs/hateful_memes/methods/synib.json": "e1cf80d2a46c0bbdaf97703a617a53257eaa87e80f081188b17d1f8719c03311",
    "run/configs/hateful_memes/methods/synib_u.json": "a9f441d00e174dcb230798e0e052a9fbf663ea43cf6f4ba17a693fc8361b3aa8",
    "run/configs/hateful_memes/methods/uni_image.json": "e8a9177564d559caa0c4ddcc3bd50b7429f4bdf92b6d0f37b83512a093575830",
    "run/configs/hateful_memes/methods/uni_text.json": "6d885aaad9732939f78b4e8e049230b9a87092ec98ec505d40513d3a8d009438",
    "run/configs/hateful_memes/methods/vanilla.json": "64a693102944754cf37ecc5212da5d39a93a814c43ee17d4aba360619a7c1773",
}


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canon(o: Any) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class Replay:
    def __init__(self) -> None:
        self.total = 0
        self.provenance = 0
        self.numeric = 0
        self.fail_closed = 0
        self.failures: list[str] = []
        self.fail_closed_results: dict[str, bool] = {}

    def check(self, cond: bool, label: str, kind: str = "provenance") -> None:
        self.total += 1
        self.provenance += int(kind == "provenance")
        self.numeric += int(kind == "numeric")
        if not cond:
            self.failures.append(label)
            raise AssertionError(f"Replay check failed: {label}")

    def eq(self, got: Any, exp: Any, label: str, kind: str = "provenance") -> None:
        self.check(got == exp, f"{label} got={got!r} exp={exp!r}", kind=kind)

    def tamper(self, name: str, validator: Any, mutated: Any) -> None:
        self.total += 1
        self.fail_closed += 1
        failed = False
        try:
            validator(mutated)
        except Exception:
            failed = True
        if not failed:
            self.failures.append(f"tamper_{name}")
            raise AssertionError(f"Fail-closed tamper not rejected: {name}")
        self.fail_closed_results[name] = True


# ---------------- independent receipt validators -----------------

def validate_protocol_receipt(r: dict[str, Any]) -> None:
    if r.get("schema_version") != "paper_a_a2h_protocol_revision_receipt_v1":
        raise ValueError("protocol schema")
    if r.get("status") != "PROPOSED_VERSIONED_PROTOCOL_REVISION_FROZEN_NOT_EXECUTED":
        raise ValueError("protocol status")
    if r.get("all_validation_checks_passed") is not True or not all(r.get("validation_checks", {}).values()):
        raise ValueError("protocol validation checks")
    if r.get("base_head") != EXPECTED_BASE_HEAD:
        raise ValueError("protocol base head")
    p = r["protocol"]
    if canon(p) != r.get("protocol_canonical_sha256"):
        raise ValueError("protocol canonical hash")
    tiers = p.get("tiers", {})
    if set(tiers) != {"R0", "R1", "R2", "R3"}:
        raise ValueError("protocol tiers")
    for t in tiers.values():
        if not (t.get("name") and t.get("summary") and len(t.get("required_evidence", [])) >= 3 and t.get("permitted_claims") and t.get("not_permitted_claims") and len(t.get("abstention_rules", {})) >= 3):
            raise ValueError("protocol tier structure")
        if not all(k.startswith(tuple([""])) for k in t["abstention_rules"]):
            raise ValueError("protocol abstention keys")
    cross = p.get("cross_tier_rules", {})
    if cross.get("no_universal_domain_disjointness_requirement") is not True:
        raise ValueError("universal domain disjointness forbidden")
    if "optional" not in tiers["R3"]["required_evidence"][-1].lower() or "valid without R3" not in tiers["R3"]["required_evidence"][-1]:
        raise ValueError("R3 optional missing")
    hist = cross.get("historical_decisions_preserved", {})
    if hist.get("A2L_final_classification") != "NOT_QUALIFIED" or hist.get("gate_i_outcome_preserved") != "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET" or hist.get("gate_d_scientifically_established") is not False or hist.get("A2M_benchmark_classification") != "PARTIALLY_READY":
        raise ValueError("historical decisions")
    ocr = cross.get("paper_a_ocr_control_for_hateful_memes", {})
    if ocr.get("paper_a_ocr_controlled_evaluation_requires_img_clean_or_verified_text_removal") is not True or ocr.get("interaction_positive_claim_requires_ocr_control_and_appropriate_tier") is not True:
        raise ValueError("OCR control")
    if r.get("no_fitting_scoring_acquisition_or_confirmation_access") is not True or r.get("gpu_hours") != 0.0:
        raise ValueError("no execution")


def validate_access_receipt(r: dict[str, Any]) -> None:
    if r.get("status") != "A2H_ACCESS_PROVENANCE_AUDIT_COMPLETED_ACCESS_BLOCKED_STOP_ACQUISITION":
        raise ValueError("access status")
    if r.get("all_checks_passed") is not True or not all(r.get("checks", {}).values()):
        raise ValueError("access checks")
    if r.get("base_head") != EXPECTED_BASE_HEAD or r.get("overall_classification_hint") != "PARTIALLY_READY":
        raise ValueError("access head/class")
    ar = r["access_route"]
    if ar.get("registration_performed") is not False or ar.get("legal_agreement_or_DLA_accepted") is not False or ar.get("password_or_gated_manifest_obtained") is not False:
        raise ValueError("agent must not register/accept DLA")
    if ar.get("access_status") != "BLOCKED_ACCESS_ROUTE_AUTHORIZATION_UNRESOLVED" or ar.get("decision") != "STOP_ACQUISITION_PENDING_RESEARCHER_REGISTRATION_DLA_AND_EXACT_PROVIDER_MANIFEST":
        raise ValueError("access block")
    if r.get("no_registration_or_legal_agreement_accepted") is not True or r.get("no_payload_or_checkpoint_downloaded") is not True or r.get("acquisition_stopped") is not True:
        raise ValueError("access stop flags")
    pages = r.get("access_pages", {})
    if set(pages) != {"meta_hateful_memes_page", "drivendata_phase2_rules_page_267", "drivendata_phase2_root"}:
        raise ValueError("access pages")
    for pg in pages.values():
        if pg.get("status") != 200 or not (pg.get("has_drivendata") and pg.get("has_terms_or_agreement") and pg.get("has_hateful")):
            raise ValueError("access page evidence")
    if r.get("live_page_hashes_changed_vs_preserved_A1Q") != {"meta_hateful_memes_page": True, "drivendata_phase2_rules_page_267": True, "drivendata_phase2_root": True}:
        raise ValueError("page hash recheck")
    off = r["official_references"]
    if off["synib"]["commit"] != EXPECTED_COMMITS["SynIB"] or off["mmf"]["commit"] != EXPECTED_COMMITS["MMF"] or off["fine_grained"]["commit"] != EXPECTED_COMMITS["FG"] or off["pid"]["commit"] != EXPECTED_COMMITS["PID"] or off["emap"]["commit"] != EXPECTED_COMMITS["EMAP"]:
        raise ValueError("official commits")
    if off["mmf"]["github_api_license"] != "NOASSERTION" or off["fine_grained"]["license"] != "Apache-2.0" or off["synib"]["license"] != "MIT" or off["emap"]["no_public_license_claimed"] is not True:
        raise ValueError("licenses")
    if off["hf_models"]["microsoft/deberta-v3-base"]["sha"] != EXPECTED_HF["deberta"] or off["hf_models"]["microsoft/deberta-v3-base"]["cardData_license"] != "mit" or off["hf_models"]["openai/clip-vit-base-patch16"]["sha"] != EXPECTED_HF["clip"] or off["hf_models"]["openai/clip-vit-base-patch16"]["cardData_license"] is not None:
        raise ValueError("HF metadata")
    allow = r["file_allowlist_and_checksums"]
    if allow["exact_gated_provider_file_manifest_sizes_checksums"] is not None:
        raise ValueError("no fabricated provider manifest")
    if allow["expected_official_phase2_layout"]["annotation_files"] != ["train.jsonl", "dev_seen.jsonl", "test_seen.jsonl", "dev_unseen.jsonl", "test_unseen.jsonl"]:
        raise ValueError("phase2 annotation list")
    if len(allow["mmf_possible_zip_checksums"]) != 4:
        raise ValueError("mmf checksum candidates")
    img = r["img_vs_img_clean_provenance"]
    if img["official_reproduction_img_variant"]["access_status"] != "BLOCKED_REGISTRATION_DLA_NOT_ACCEPTED" or img["official_reproduction_img_variant"]["ocr_leak"] is not True:
        raise ValueError("img arm")
    if img["paper_a_ocr_controlled_img_clean_variant"]["status"] != "PROVENANCE_UNRESOLVED_NO_PINNED_OFFICIAL_IMGCLEAN_ASSETS_FOUND" or img["paper_a_ocr_controlled_img_clean_variant"]["access_status"] != "BLOCKED_PROVENANCE_AND_ACCESS_UNRESOLVED":
        raise ValueError("img_clean provenance")
    if img["paper_a_ocr_controlled_img_clean_variant"]["pinned_fine_grained_tree_has_img_clean"] is not False or img["paper_a_ocr_controlled_img_clean_variant"]["pinned_fine_grained_release_assets"] != []:
        raise ValueError("img_clean official evidence")
    summ = r["existing_local_assets_summary"]
    if summ["payload_bytes_acquired"] != 0 or summ["checkpoint_bytes_acquired"] != 0 or summ["hm_payload_files_present"] or summ["hm_image_files_present"] or summ["hm_checkpoint_files_present"]:
        raise ValueError("no payload acquired")
    ta = r["metadata_source_transfer_accounting"]
    if ta["metadata_source_transfer_cap_bytes"] != 100_000_000 or ta["within_cap"] is not True or ta["benchmark_payload_image_jsonl_bytes_acquired"] != 0 or ta["checkpoint_weight_bytes_acquired"] != 0 or ta["reported_metadata_source_fetch_bytes_upper_bound"] > 100_000_000:
        raise ValueError("transfer cap")
    if r.get("no_fitting_scoring_or_confirmation_access") is not True or r.get("gpu_hours") != 0.0:
        raise ValueError("access no execution")


def validate_partition_receipt(r: dict[str, Any]) -> None:
    if r.get("status") != "A2H_PARTITION_FEASIBILITY_AUDIT_BLOCKED_NO_AUTHORIZED_ROW_METADATA":
        raise ValueError("partition status")
    if r.get("all_checks_passed") is not True or not all(r.get("checks", {}).values()):
        raise ValueError("partition checks")
    if r.get("base_head") != EXPECTED_BASE_HEAD or r.get("overall_classification_hint") != "PARTIALLY_READY" or r.get("partition_feasibility_status") != "BLOCKED":
        raise ValueError("partition head/class")
    a = r["audit_scope"]
    for k in ("authorized_row_level_metadata_present", "authorized_image_payload_present"):
        if a.get(k) is not False:
            raise ValueError("unauthorized metadata present")
    for k in ("rows_available_to_audit", "rows_audited", "image_ids_audited", "normalized_text_audited", "image_or_template_families_observed", "confounder_pairs_observed", "duplicate_edges_observed"):
        if a.get(k) != 0:
            raise ValueError(f"partition {k} must be 0")
    if a.get("connected_dependency_components_observed") is not None or a.get("observed_dependency_groups") != []:
        raise ValueError("no fabricated observed groups/components")
    if "observed dependency groups" not in a.get("unknown_physical_provenance", "").lower() or "physical provenance" not in a.get("unknown_physical_provenance", "").lower():
        raise ValueError("physical provenance caveat")
    pf = r["partition_feasibility"]
    if pf.get("authorized_metadata_only_audit_possible") is not False or pf.get("development_roles_and_confirmation_isolation_verified") is not False or pf.get("confirmation_role_established") is not False or pf.get("confirmation_rows_accessed_for_modeling") != 0 or pf.get("stop_before_execution") is not True or pf.get("no_fabricated_group_identifiers") is not True or pf.get("no_confounder_family_split_proposed") is not True:
        raise ValueError("partition fail closed")
    if pf.get("partition_status") != "BLOCKED_NO_AUTHORIZED_ROW_METADATA_AND_MISSING_GROUP_IDENTITIES":
        raise ValueError("partition block status")
    proc_txt = json.dumps(pf["required_future_partition_procedure_before_any_execution"]).lower()
    if "connected dependency" not in proc_txt or "atomically" not in proc_txt:
        raise ValueError("future partition procedure")
    se = r["schema_evidence"]
    if se.get("fine_grained_has_protected_category_and_attack_annotations") is not True or se.get("fine_grained_supplies_template_phrase_source_or_group_ids") is not False or se.get("mmf_phase2_files_are_five_jsonls") is not True or se.get("synib_hm_utils_uses_only_img_text_id_label") is not True:
        raise ValueError("schema evidence")
    if r.get("no_fabricated_group_identifiers") is not True or r.get("confirmation_role_established") is not False or r.get("confirmation_rows_accessed_for_modeling") != 0 or r.get("stop_before_execution") is not True:
        raise ValueError("partition top flags")
    if r.get("no_real_data_fitting_scoring_or_confirmation_access") is not True or r.get("gpu_hours") != 0.0:
        raise ValueError("partition no execution")


def validate_pipeline_receipt(r: dict[str, Any]) -> None:
    if r.get("status") != "A2H_OFFICIAL_PIPELINE_FIDELITY_AND_SYNTHETIC_ADAPTER_QUALIFIED_AUDIT_ONLY":
        raise ValueError("pipeline status")
    if r.get("all_checks_passed") is not True or not all(r.get("checks", {}).values()):
        raise ValueError("pipeline checks")
    if r.get("base_head") != EXPECTED_BASE_HEAD or r.get("overall_classification_hint") != "PARTIALLY_READY" or r.get("synib_commit") != EXPECTED_COMMITS["SynIB"]:
        raise ValueError("pipeline head/commit")
    psc = r.get("pipeline_source_checks", {})
    if psc != {k: True for k in psc} or len(psc) < 30:
        raise ValueError("pipeline static checks")
    for req in ("codebook_default_image_subdir_img_clean", "default_config_uses_img_and_seed109_batch32_test64", "phase_a_script_passes_img_and_builds_three_splits", "tier_small_tf_deberta_architecture", "fusion_model_classes_and_ce_kl_objective"):
        if psc.get(req) is not True:
            raise ValueError(f"pipeline required static check missing/false: {req}")
    ext = r["official_extraction"]
    if ext["encoder_stack"] != {"vision": "openai/clip-vit-base-patch16", "text": "microsoft/deberta-v3-base", "text_kind": "encoder"}:
        raise ValueError("encoder stack")
    if ext["codebook_defaults"] != {"image_subdir": "img_clean", "image_size": 224, "batch_size": 16, "shard_size": 2000, "max_text_length": 64, "fp_dtype": "float16"}:
        raise ValueError("codebook defaults")
    if set(ext["cache_schema"]) != {"id", "label", "text", "img_tokens", "img_pool", "txt_tokens", "txt_pool", "txt_mask"}:
        raise ValueError("cache schema")
    fo = ext["fusion_and_objective"]
    if fo["model_class"] != "FusionIBModel_Mask" or fo["d_model"] != 512 or fo["num_classes"] != 2 or fo["fc_inner"] != 128 or fo["dropout"] != 0.1 or fo["cls_type"] != "tf" or fo["fusion_layers"] != 2:
        raise ValueError("fusion architecture")
    if fo["encoders"][0]["ckpt"] != "microsoft/deberta-v3-base" or fo["encoders"][1]["ckpt"] != "openai/clip-vit-base-patch16" or [e["modality_key"] for e in fo["encoders"]] != [0, 1] or any(e["live_encode"] for e in fo["encoders"]):
        raise ValueError("fusion encoders")
    if "seed" not in fo["documented_vs_code_seed_discrepancy"] or "[109,19,337" not in fo["documented_vs_code_seed_discrepancy"]:
        raise ValueError("seed discrepancy")
    if not any("img_clean" in x for x in ext["reproducibility_gaps"]) or not any("img" in x and "default_config_hm" in x for x in ext["reproducibility_gaps"]):
        raise ValueError("img discrepancy gap")
    split = ext["split_and_loader_audit"]
    if split["splits"] != ["train", "dev_seen", "dev_unseen", "test_seen", "test_unseen"] or split["labelled_splits"] != ["train", "dev_seen", "dev_unseen", "test_seen"]:
        raise ValueError("split audit")
    if split["default_loader_splits"] != {"train": "train", "valid": "dev_unseen", "test": "test_seen"}:
        raise ValueError("loader splits")
    mm = r["mmf_and_fine_grained"]
    if mm["mmf_commit"] != EXPECTED_COMMITS["MMF"] or mm["fine_grained_commit"] != EXPECTED_COMMITS["FG"]:
        raise ValueError("mmf/fg commits")
    if "no img_clean" not in mm["fine_grained_annotations"] and "do not host img_clean" not in mm["fine_grained_annotations"]:
        raise ValueError("fg img_clean absence")
    if mm["fine_grained_not_dropin"].find("not an official") < 0:
        raise ValueError("fg dropin distinction")
    ad = r["adapter"]
    if ad["class"] != "HatefulMemesAdapter" or ad["accepted_image_subdir"] != "img_clean" or ad["rejects_img_variant"] is not True or ad["rejects_test_unseen"] is not True or ad["fails_closed_on_missing_group_families"] is not True or ad["provenance_requirement"].find("source_version") < 0 or ad["confirmation_exclusion_verified"] is not True:
        raise ValueError("adapter info")
    if set(ad["role_families"]) != {"group_id", "template_group_id", "phrase_group_id", "source_group_id", "image_sha256", "normalized_text"}:
        raise ValueError("role families")
    sq = r["synthetic_qualification"]
    if sq["all_passed"] is not True or sq["synthetic_only"] is not True or sq["real_hm_rows_used"] != 0 or sq["confirmation_access_for_modeling"] != 0 or sq["fit_or_score_calls"] != 0:
        raise ValueError("synthetic scope")
    if not all(sq["positive_checks"].values()) or len(sq["positive_checks"]) < 10:
        raise ValueError("synthetic positives")
    if sq["n_negative_checks"] != len(sq["negative_checks"]) or sq["n_negative_checks_passed"] != sq["n_negative_checks"] or sq["n_negative_checks"] < 20 or not all(x["passed"] for x in sq["negative_checks"]):
        raise ValueError("synthetic negatives")
    names = {x["name"] for x in sq["negative_checks"]}
    for req in ("duplicate_id", "duplicate_normalized_text", "duplicate_image_sha256", "cross_role_group_id_leakage", "cross_role_template_group_id_leakage", "cross_role_phrase_group_id_leakage", "cross_role_source_group_id_leakage", "ocr_leaking_img_variant_rejected", "unlabelled_test_unseen_rejected", "missing_group_id_field_rejected", "missing_template_group_id_field_rejected", "missing_source_version_rejected", "nonfinite_feature_rejected", "feature_row_identity_drift_rejected", "missing_class_in_confirmation_role_rejected"):
        if req not in names:
            raise ValueError(f"missing synthetic negative {req}")
    if r.get("no_payload_checkpoint_extraction_fitting_scoring_or_confirmation_access") is not True or r.get("gpu_hours") != 0.0:
        raise ValueError("pipeline no execution")


def validate_proposed_receipt(r: dict[str, Any]) -> None:
    if r.get("schema_version") != "paper_a_a2h_proposed_evaluation_freeze_receipt_v1":
        raise ValueError("proposed schema")
    if r.get("status") != "PROPOSED_EVALUATION_PROTOCOL_FROZEN_NOT_EXECUTED_PENDING_HM_ACCESS_PROVENANCE_AND_PARTITION":
        raise ValueError("proposed status")
    if r.get("all_validation_checks_passed") is not True or not all(r.get("validation_checks", {}).values()):
        raise ValueError("proposed validation checks")
    if r.get("base_head") != EXPECTED_BASE_HEAD or r.get("overall_classification_hint") != "PARTIALLY_READY":
        raise ValueError("proposed head/class")
    p = r["protocol"]
    if canon(p) != r.get("protocol_canonical_sha256"):
        raise ValueError("proposed canonical hash")
    hist = p["preserved_historical_status"]
    if hist["a2l_final_classification"] != "NOT_QUALIFIED" or hist["a2l_no_lsmi_refit"] is not True or hist["gate_i_outcome_preserved"] != "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET" or hist["gate_d_scientifically_established"] is not False or hist["a2m_benchmark_classification"] != "PARTIALLY_READY" or hist["hateful_memes_not_assumed_interaction_positive"] is not True:
        raise ValueError("proposed historical")
    cur = p["current_a2h_execution_status"]
    if cur["access_status"] != "BLOCKED_ACCESS_ROUTE_AUTHORIZATION_UNRESOLVED" or cur["img_clean_provenance_status"] != "PROVENANCE_UNRESOLVED_NO_PINNED_OFFICIAL_IMGCLEAN_ASSETS_FOUND" or cur["partition_status"] != "BLOCKED_NO_AUTHORIZED_ROW_METADATA_AND_MISSING_GROUP_IDENTITIES" or cur["stop_before_execution"] is not True:
        raise ValueError("proposed current block status")
    if cur["real_hm_payload_or_image_bytes_acquired"] != 0 or cur["checkpoint_weight_bytes_acquired"] != 0 or cur["feature_extraction_or_model_inference_executed"] is not False or cur["real_data_fitting_or_scoring_executed"] is not False or cur["confirmation_role_established_or_accessed"] is not False:
        raise ValueError("proposed no execution")
    tm = p["evaluation_tier_protocol_mapping"]
    if set(tm["per_tier_application"]) != {"R0", "R1", "R2", "R3"} or tm["primary_paper_a_design"]["r3_not_universally_required"] is not True or tm["primary_paper_a_design"]["ocr_controlled_primary_requires_img_clean_or_verified_text_removal"] is not True:
        raise ValueError("proposed tiers/OCR")
    if "Never substitute `img`" not in tm["per_tier_application"]["R0"]:
        raise ValueError("proposed R0 img separation")
    hard = p["prerequisites_before_any_authorized_acquisition_or_scoring"]
    if not any("agent did not" in x for x in hard["researcher_actions_required"]) or not any("Do not invent" in x for x in hard["researcher_actions_required"]):
        raise ValueError("proposed researcher action/anti-fabrication")
    if hard["minimum_proposed_role_feasibility_criteria"]["if_infeasible_action"] != "HM_GROUP_PARTITION_INFEASIBLE_ABSTAIN_STOP_BEFORE_SCORING" or hard["confirmation_sealing"]["physical_or_cryptographic_sealing_required"] is not True or hard["confirmation_sealing"]["single_authorized_confirmation_pass_only"] is not True:
        raise ValueError("proposed sealing/feasibility")
    off = p["official_vs_adapted_distinctions"]["official_synib_hm_release_audit"]
    if len(off["official_script_vs_default_discrepancies"]) < 4 or not any("img_clean" in x for x in off["official_script_vs_default_discrepancies"]):
        raise ValueError("proposed official discrepancies")
    prop = p["bounded_future_acquisition_extraction_evaluation_proposal_not_authorized"]
    if prop["asset_manifest_placeholders"]["provider_exact_sizes_sha256_manifest"] is not None or prop["asset_manifest_placeholders"]["img_clean_authoritative_manifest"] is not None:
        raise ValueError("proposed fabricated manifest")
    if "no fabricated" not in prop["asset_manifest_placeholders"]["blocked_checksums_or_sizes_reason"]:
        raise ValueError("proposed anti-fabrication")
    caps = prop["proposed_future_caps_to_request"]
    if not all(k in caps for k in ("metadata_image_payload_transfer_bytes_max", "encoder_weight_download_bytes_max", "additional_storage_bytes_max", "cpu_core_hours_max", "gpu_a6000_hours_max", "new_packages")):
        raise ValueError("proposed future caps")
    if caps["new_packages"] != 0 or caps.get("training_of_foundation_models") != 0:
        raise ValueError("proposed caps invalid")
    if not all("estimated_" in json.dumps(v) for v in prop["planned_phases_conditional_on_gates"].values()):
        raise ValueError("proposed estimates")
    gates = p["predictive_utility_and_interaction_positive_gates"]
    if "Delta_nonadd" not in gates["primary_utility_contrast"] or "do not claim Hateful Memes" not in gates["interaction_positive_gate_proposed_not_executed"]["if_not_met_action"]:
        raise ValueError("proposed utility/interaction gate")
    dis = gates["diagnostic_disagreement_plan"]
    if set(dis["diagnostics_compared_as_distinct"]) != {"PID", "LSMI", "EMAP", "CAL_UTIL"} or "never interchange estimands" not in dis["reporting"]:
        raise ValueError("proposed diagnostic distinctness")
    reg = p["group_aware_uncertainty_and_prospective_selection_regret"]
    if "Regret_rule" not in reg["selection_regret"] or reg["bootstrap"] != {"seed": 0, "n_resamples": 10000, "resampling_unit": "predeclared observed dependency/source-group component; report family sensitivities; no significance claim below minimum group count"} or reg["recommended_rule_thresholds_proposed_not_executed"] != {"mean_confirmation_regret_max_nats": 0.02, "group_bootstrap_95pct_ci_upper_regret_max_nats": 0.05, "worst_seed_or_fold_regret_max_nats": 0.10}:
        raise ValueError("proposed regret")
    ab = p["estimator_abstention_rules"]
    if set(ab["estimator_specific_abstention"]) != {"LSMI", "PID", "EMAP", "CAL_UTIL", "Regret_rule"} or ab["estimator_specific_abstention"]["LSMI"]["status_preserved"] != "A2-L NOT_QUALIFIED" or "no refit" not in ab["estimator_specific_abstention"]["LSMI"]["action"].lower() or "MUST ABSTAIN" not in ab["combined_rule"]:
        raise ValueError("proposed abstention")
    if not p["resource_accounting_and_stop_boundaries"]["stop_after_a2h"].startswith("STOP after A2-H; no A2-HE"):
        raise ValueError("proposed stop boundary")
    if r.get("no_fitting_scoring_acquisition_or_confirmation_access") is not True or r.get("gpu_hours") != 0.0:
        raise ValueError("proposed no execution")


def derive_classification(protocol: dict[str, Any], access: dict[str, Any], part: dict[str, Any], pipe: dict[str, Any], prop: dict[str, Any]) -> str:
    # Frozen rubric: BLOCKED if protocol/pipeline/adapter/proposal audit fails; READY only
    # if access authorized with verified provider manifest/access route AND partition
    # roles/confirmation isolation feasible AND all qualification/proposal checks pass;
    # otherwise PARTIALLY_READY (qualification artifacts ready, HM access/partition blocked).
    if not protocol.get("all_validation_checks_passed") or not pipe.get("all_checks_passed") or not prop.get("all_validation_checks_passed"):
        return "BLOCKED"
    if not pipe.get("synthetic_qualification", {}).get("all_passed"):
        return "BLOCKED"
    access_ready = access["access_route"]["access_status"] != "BLOCKED_ACCESS_ROUTE_AUTHORIZATION_UNRESOLVED" and access["img_vs_img_clean_provenance"]["paper_a_ocr_controlled_img_clean_variant"]["access_status"] != "BLOCKED_PROVENANCE_AND_ACCESS_UNRESOLVED" and access["file_allowlist_and_checksums"]["exact_gated_provider_file_manifest_sizes_checksums"] is not None
    partition_ready = part["partition_feasibility"]["development_roles_and_confirmation_isolation_verified"] is True and part["partition_feasibility"]["confirmation_role_established"] is True and not prop["protocol"]["current_a2h_execution_status"]["stop_before_execution"]
    if access_ready and partition_ready:
        return "READY"
    return "PARTIALLY_READY"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A2H_INDEPENDENT_REPLAY_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    stage = Path(args.stage_root)
    rp = Replay()
    try:
        # Zero-production-import check on this verifier file itself.
        tree = ast.parse(Path(__file__).resolve().read_text(encoding="utf-8"))
        roots: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    roots.add(a.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                roots.add((node.module or "").split(".")[0])
        forbidden = roots & {"acmmm", "a2h", "a2m", "a2l", "a2p", "a1e1c"}
        rp.check(not forbidden, "self_imports_clean")
        rp.check(forbidden == set(), "replay_zero_production_imports")

        # Scope/reference artifacts.
        scope_p = stage / "receipts/a2h_scope_preflight_v1.json"
        rp.eq(sha_file(scope_p), EXPECTED_SCOPE_SHA, "scope_sha")
        scope = json.loads(scope_p.read_text(encoding="utf-8"))
        rp.eq(scope["base_head"], EXPECTED_BASE_HEAD, "scope_base_head")
        rp.eq(scope["budgets"]["cpu_core_hours"], 6.0, "scope_cpu_cap", "numeric")
        rp.eq(scope["budgets"]["gpu_a6000_hours"], 0.0, "scope_gpu_cap", "numeric")
        rp.eq(scope["budgets"]["metadata_source_transfer_bytes"], 100_000_000, "scope_transfer_cap", "numeric")
        rp.eq(scope["budgets"]["additional_storage_bytes"], 1024 ** 3, "scope_storage_cap", "numeric")
        snap_p = stage / "acquisition/remote_metadata_snapshot_v1.json"
        rp.eq(sha_file(snap_p), EXPECTED_REMOTE_SNAPSHOT_SHA, "remote_snapshot_sha")
        sup_p = stage / "acquisition/supplemental_remote_metadata_v1.json"
        ledger_p = stage / "acquisition/fetch_ledger_v1.json"
        manifest_p = stage / "official_sources/official_source_manifest_v1.json"
        rp.eq(sha_file(manifest_p), EXPECTED_SOURCE_MANIFEST_SHA, "source_manifest_sha")
        snap = json.loads(snap_p.read_text(encoding="utf-8"))
        sup = json.loads(sup_p.read_text(encoding="utf-8"))
        ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        rp.check(snap["fetches"]["meta_hm"]["status"] == 200 and snap["fetches"]["meta_hm"]["bytes_read"] > 0, "live_meta_fetch")
        rp.check(snap["fetches"]["dd_phase2"]["status"] == 200 and snap["fetches"]["dd_phase2_root"]["status"] == 200, "live_dd_fetch")
        rp.check(snap["fetches"]["meta_hm"]["has_drivendata"] and snap["fetches"]["meta_hm"]["has_terms_or_agreement"] and snap["fetches"]["meta_hm"]["has_hateful"], "live_meta_route_text")
        rp.check(snap["fetches"]["dd_phase2"]["has_drivendata"] and snap["fetches"]["dd_phase2"]["has_terms_or_agreement"] and snap["fetches"]["dd_phase2"]["has_hateful"], "live_dd_route_text")
        rp.eq(sup["huggingface_models"]["microsoft/deberta-v3-base"]["sha"], EXPECTED_HF["deberta"], "hf_deberta_rev")
        rp.eq(sup["huggingface_models"]["openai/clip-vit-base-patch16"]["sha"], EXPECTED_HF["clip"], "hf_clip_rev")
        rp.check(sup["huggingface_models"]["openai/clip-vit-base-patch16"]["cardData_license"] is None and sup["huggingface_models"]["openai/clip-vit-base-patch16"]["weights_downloaded_bytes"] == 0, "hf_clip_metadata")
        rp.eq(sup["openai_clip_github_repo"]["license"]["spdx_id"], "MIT", "openai_clip_github_mit")
        rp.check(ledger["payload_or_checkpoint_downloaded_bytes"] == 0, "fetch_ledger_no_payload")
        total_src = 0
        for rel, meta in manifest["files"].items():
            p = stage / rel
            rp.check(p.is_file(), f"official_source_exists_{rel}")
            rp.eq(sha_file(p), meta["sha256"], f"official_source_sha_{rel}")
            rp.eq(p.stat().st_size, meta["bytes"], f"official_source_bytes_{rel}", "numeric")
            total_src += int(meta["bytes"])
        rp.eq(total_src, 53_929, "official_source_total_bytes", "numeric")
        rp.eq(manifest["total_bytes"], 53_929, "manifest_total_bytes", "numeric")

        # Pinned commits and license files.
        synib_commit = subprocess.check_output(["git", "-C", str(SYNIB_REF), "rev-parse", "HEAD"], text=True).strip()
        rp.eq(synib_commit, EXPECTED_COMMITS["SynIB"], "synib_commit")
        pid_commit = subprocess.check_output(["git", "-C", str(A1Q_ROOT / "refs/PID"), "rev-parse", "HEAD"], text=True).strip()
        rp.eq(pid_commit, EXPECTED_COMMITS["PID"], "pid_commit")
        emap_commit = subprocess.check_output(["git", "-C", str(PROJECT_DATA_ROOT / "acmmm-data/til-refs/EMAP_EMNLP2020"), "rev-parse", "HEAD"], text=True).strip()
        rp.eq(emap_commit, EXPECTED_COMMITS["EMAP"], "emap_commit")
        rp.check("MIT License" in (SYNIB_REF / "LICENSE").read_text(encoding="utf-8"), "synib_mit_text")
        rp.check("BSD License" in (stage / "official_sources/mmf/LICENSE").read_text(encoding="utf-8"), "mmf_bsd_license")
        rp.check("Apache License" in (stage / "official_sources/fine_grained/LICENSE").read_text(encoding="utf-8"), "fg_apache_license")
        for rel, exp in EXPECTED_SYNIB_HASHES.items():
            rp.eq(sha_file(SYNIB_REF / rel), exp, f"synib_source_{rel}")

        # Receipts.
        names = {
            "protocol": "A2H_PROTOCOL_REVISION_RECEIPT.json",
            "access": "A2H_ACCESS_PROVENANCE_RECEIPT.json",
            "partition": "A2H_PARTITION_FEASIBILITY_RECEIPT.json",
            "pipeline": "A2H_PIPELINE_FIDELITY_RECEIPT.json",
            "proposed": "A2H_PROPOSED_EVALUATION_FREEZE_RECEIPT.json",
        }
        receipts = {k: json.loads((PUBLIC_RECEIPT_DIR / fn).read_text(encoding="utf-8")) for k, fn in names.items()}
        protocol, access, part, pipe, prop = receipts["protocol"], receipts["access"], receipts["partition"], receipts["pipeline"], receipts["proposed"]
        validate_protocol_receipt(protocol)
        validate_access_receipt(access)
        validate_partition_receipt(part)
        validate_pipeline_receipt(pipe)
        validate_proposed_receipt(prop)
        rp.check(True, "receipt_validators_passed")

        # Receipt provenance linkage checks.
        rp.eq(access["scope_preflight_sha256"], EXPECTED_SCOPE_SHA, "access_scope_link")
        rp.eq(access["remote_metadata_snapshot_sha256"], EXPECTED_REMOTE_SNAPSHOT_SHA, "access_snapshot_link")
        rp.eq(access["supplemental_remote_metadata_sha256"], sha_file(sup_p), "access_supplemental_link")
        rp.eq(access["fetch_ledger_sha256"], sha_file(ledger_p), "access_ledger_link")
        rp.eq(access["official_source_manifest_sha256"], EXPECTED_SOURCE_MANIFEST_SHA, "access_manifest_link")
        rp.eq(part["access_receipt_sha256"], sha_file(PUBLIC_RECEIPT_DIR / names["access"]), "partition_access_link")
        rp.eq(prop["upstream_receipt_hashes"]["A2H_PROTOCOL_REVISION_RECEIPT.json"], sha_file(PUBLIC_RECEIPT_DIR / names["protocol"]), "proposed_protocol_link")
        rp.eq(prop["upstream_receipt_hashes"]["A2H_ACCESS_PROVENANCE_RECEIPT.json"], sha_file(PUBLIC_RECEIPT_DIR / names["access"]), "proposed_access_link")
        rp.eq(prop["upstream_receipt_hashes"]["A2H_PARTITION_FEASIBILITY_RECEIPT.json"], sha_file(PUBLIC_RECEIPT_DIR / names["partition"]), "proposed_partition_link")
        rp.eq(prop["upstream_receipt_hashes"]["A2H_PIPELINE_FIDELITY_RECEIPT.json"], sha_file(PUBLIC_RECEIPT_DIR / names["pipeline"]), "proposed_pipeline_link")
        # Historical preservation.
        for name, exp in EXPECTED_HISTORICAL.items():
            rp.eq(sha_file(PUBLIC_RECEIPT_DIR / name), exp, f"historical_{name}")
        a2l = json.loads((PUBLIC_RECEIPT_DIR / "A2L_FINAL_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
        rp.eq(a2l["verification_summary"]["final_classification"], "NOT_QUALIFIED", "a2l_not_qualified")
        rp.eq(a2l["verification_summary"]["gate_i_outcome_preserved"], "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET", "gate_i_preserved")
        rp.check(a2l["verification_summary"]["gate_d_scientifically_established"] is False, "gate_d_preserved")
        a2m = json.loads((PUBLIC_RECEIPT_DIR / "A2M_FINAL_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
        rp.eq(a2m["verification_summary"]["benchmark_classification"], "PARTIALLY_READY", "a2m_partially_ready")
        rp.check(a2m["verification_summary"]["strict_group_disjoint_roles_feasible"] is False, "a2m_strict_block")

        # Independent direct source fact replay (not trusting only receipt booleans).
        hm_utils_txt = (SYNIB_REF / "src/synib/mydatasets/HatefulMemes/hm_utils.py").read_text(encoding="utf-8")
        codebook_txt = (SYNIB_REF / "src/synib/mydatasets/HatefulMemes/HM_CodeBook.py").read_text(encoding="utf-8")
        default_cfg = json.loads((SYNIB_REF / "run/configs/hateful_memes/default_config_hm.json").read_text(encoding="utf-8"))
        phase_txt = (SYNIB_REF / "run/hateful_memes/phase_a_small_tf_deberta.sh").read_text(encoding="utf-8")
        tier_cfg = json.loads((SYNIB_REF / "run/configs/hateful_memes/tiers/small_tf_deberta.json").read_text(encoding="utf-8"))
        rp.check("this leaks text via OCR" in hm_utils_txt and 'image_subdir: str = "img_clean"' in hm_utils_txt, "synib_ocr_warning")
        rp.check('image_subdir: str = "img_clean"' in codebook_txt and "max_text_length: int = 64" in codebook_txt, "codebook_img_clean_and_len64")
        rp.eq(default_cfg["dataset"]["image_subdir"], "img", "default_config_img")
        rp.check("--image_subdir img" in phase_txt, "phase_a_img")
        rp.check("for SPLIT in train dev_unseen test_seen" in phase_txt, "phase_a_three_splits")
        rp.eq(tier_cfg["model"]["model_class"], "FusionIBModel_Mask", "tier_model")
        rp.eq(tier_cfg["model"]["args"]["d_model"], 512, "tier_dmodel", "numeric")
        rp.eq(tier_cfg["model"]["args"]["fc_inner"], 128, "tier_fcinner", "numeric")
        rp.eq(tier_cfg["model"]["args"]["multi_loss"]["multi_supervised_w"], {"combined": 1, "c": 0, "g": 0}, "tier_loss")
        rp.check("claude" not in phase_txt.lower() and "img_clean" not in phase_txt, "phase_a_no_img_clean_override")
        mmf_readme = (stage / "official_sources/mmf/projects/hateful_memes/README.md").read_text(encoding="utf-8")
        mmf_convert = (stage / "official_sources/mmf/mmf_cli/hm_convert.py").read_text(encoding="utf-8")
        fg_readme = (stage / "official_sources/fine_grained/README.md").read_text(encoding="utf-8")
        rp.check("manually need to agree to the licensing terms" in mmf_readme and "MMF won't be able to automatically download" in mmf_readme, "mmf_manual_dla")
        rp.check("--bypass_checksum" in mmf_convert and "--password" in mmf_convert and "img_clean" not in mmf_convert, "mmf_converter_checks")
        rp.check("img_clean" not in fg_readme.lower() and "drivendata.org/competitions/64/hateful-memes" in fg_readme.lower(), "fg_no_img_clean_public_assets")
        fg_tree_paths = [x["path"] for x in snap["fetches"]["fg_tree"]["tree"]] if "fg_tree" in snap.get("fetches", {}) else []
        rp.check(not any("img_clean" in p for p in fg_tree_paths), "fg_tree_no_img_clean")
        rp.check(not any(p.startswith("data/annotations/") and p.endswith(".json") for p in [str(x) for x in (stage / "official_sources").rglob("*")]), "no_annotation_payload_downloaded")

        # Confirm no HM payload/image/checkpoint files in stage or public-safe locations.
        forbidden_names = {"train.jsonl", "dev_seen.jsonl", "dev_unseen.jsonl", "test_seen.jsonl", "test_unseen.jsonl", "train.json", "dev_seen.json", "dev_unseen.json"}
        found = [str(p.relative_to(stage)) for p in stage.rglob("*") if p.is_file() and (p.name in forbidden_names or p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".pt", ".pth", ".tar", ".zip", ".pkl"})]
        rp.check(not found, "no_payload_or_checkpoint_files_in_stage")
        rp.check(access["metadata_source_transfer_accounting"]["reported_metadata_source_fetch_bytes_upper_bound"] <= 100_000_000, "metadata_transfer_cap_independent")

        # Protocol semantics independent.
        pproto = protocol["protocol"]
        rp.check(pproto["cross_tier_rules"]["no_universal_domain_disjointness_requirement"] is True, "protocol_no_universal_r3")
        rp.check("optional" in pproto["tiers"]["R3"]["required_evidence"][-1].lower(), "protocol_r3_optional")
        rp.check(len(pproto["tiers"]["R0"]["abstention_rules"]) >= 4 and len(pproto["tiers"]["R1"]["abstention_rules"]) >= 4 and len(pproto["tiers"]["R2"]["abstention_rules"]) >= 4 and len(pproto["tiers"]["R3"]["abstention_rules"]) >= 4, "protocol_abstention_rules_all_tiers")
        for t in ("R0", "R1", "R2", "R3"):
            rp.check(all(k.startswith(t + "_ABSTAIN_") for k in pproto["tiers"][t]["abstention_rules"]), f"protocol_abstention_prefix_{t}")

        # Partition blocked semantics independent.
        rp.eq(part["audit_scope"]["rows_audited"], 0, "partition_zero_rows", "numeric")
        rp.check(part["audit_scope"]["observed_dependency_groups"] == [], "partition_no_groups")
        rp.check(part["partition_feasibility"]["confirmation_role_established"] is False, "partition_confirmation_false")
        rp.check("observed dependency groups" in part["audit_scope"]["unknown_physical_provenance"].lower() and "physical provenance" in part["audit_scope"]["unknown_physical_provenance"].lower(), "partition_physical_caveat")

        # Pipeline synthetic results summary independent consistency.
        sq = pipe["synthetic_qualification"]
        rp.eq(sq["n_negative_checks_passed"], sq["n_negative_checks"], "pipeline_all_negative_passed", "numeric")
        rp.eq(len(sq["negative_checks"]), sq["n_negative_checks"], "pipeline_negative_len", "numeric")
        rp.check(all(x["passed"] for x in sq["negative_checks"]) and all(sq["positive_checks"].values()), "pipeline_all_synth_passed")
        rp.check(not any("real_hm_rows_used" in str(x) and x.get("real_hm_rows_used") for x in [sq]), "pipeline_synthetic_only")

        # Proposed freeze independent semantics.
        pp = prop["protocol"]
        rp.eq(pp["evaluation_tier_protocol_mapping"]["primary_paper_a_design"]["r3_not_universally_required"], True, "proposed_no_universal_r3")
        rp.check("Delta_nonadd" in pp["predictive_utility_and_interaction_positive_gates"]["primary_utility_contrast"], "proposed_delta_nonadd")
        rp.eq(pp["group_aware_uncertainty_and_prospective_selection_regret"]["bootstrap"]["seed"], 0, "proposed_bootstrap_seed", "numeric")
        rp.eq(pp["group_aware_uncertainty_and_prospective_selection_regret"]["bootstrap"]["n_resamples"], 10000, "proposed_bootstrap_n", "numeric")
        rp.eq(pp["estimator_abstention_rules"]["estimator_specific_abstention"]["LSMI"]["status_preserved"], "A2-L NOT_QUALIFIED", "proposed_lsmi_preserved")
        rp.check("no refit" in pp["estimator_abstention_rules"]["estimator_specific_abstention"]["LSMI"]["action"].lower(), "proposed_lsmi_no_refit")

        # Fail-closed tamper checks (mutate copies in memory; validators must raise).
        m = copy.deepcopy(protocol); m["status"] = "EXECUTED"; rp.tamper("protocol_status_changed", validate_protocol_receipt, m)
        m = copy.deepcopy(protocol); m["protocol"]["tiers"].pop("R3"); rp.tamper("protocol_missing_R3", validate_protocol_receipt, m)
        m = copy.deepcopy(protocol); m["protocol"]["cross_tier_rules"]["no_universal_domain_disjointness_requirement"] = False; rp.tamper("protocol_universal_domain_disjoint", validate_protocol_receipt, m)
        m = copy.deepcopy(protocol); m["protocol"]["cross_tier_rules"]["historical_decisions_preserved"]["A2L_final_classification"] = "READY"; rp.tamper("protocol_a2l_changed", validate_protocol_receipt, m)
        m = copy.deepcopy(protocol); m["protocol_canonical_sha256"] = "0" * 64; rp.tamper("protocol_canonical_hash_tamper", validate_protocol_receipt, m)
        m = copy.deepcopy(protocol); m["protocol"]["cross_tier_rules"]["paper_a_ocr_control_for_hateful_memes"]["interaction_positive_claim_requires_ocr_control_and_appropriate_tier"] = False; rp.tamper("protocol_ocr_guard_removed", validate_protocol_receipt, m)

        m = copy.deepcopy(access); m["access_route"]["legal_agreement_or_DLA_accepted"] = True; rp.tamper("access_agent_accepted_DLA", validate_access_receipt, m)
        m = copy.deepcopy(access); m["access_route"]["access_status"] = "AUTHORIZED"; rp.tamper("access_status_unblocked", validate_access_receipt, m)
        m = copy.deepcopy(access); m["file_allowlist_and_checksums"]["exact_gated_provider_file_manifest_sizes_checksums"] = {"train.jsonl": "deadbeef"}; rp.tamper("access_fabricated_manifest", validate_access_receipt, m)
        m = copy.deepcopy(access); m["img_vs_img_clean_provenance"]["paper_a_ocr_controlled_img_clean_variant"]["status"] = "VERIFIED"; rp.tamper("access_img_clean_unblocked", validate_access_receipt, m)
        m = copy.deepcopy(access); m["existing_local_assets_summary"]["payload_bytes_acquired"] = 100; rp.tamper("access_payload_bytes_nonzero", validate_access_receipt, m)
        m = copy.deepcopy(access); m["metadata_source_transfer_accounting"]["reported_metadata_source_fetch_bytes_upper_bound"] = 100_000_001; rp.tamper("access_transfer_cap_exceeded", validate_access_receipt, m)
        m = copy.deepcopy(access); m["access_route"]["registration_performed"] = True; rp.tamper("access_registration_true", validate_access_receipt, m)
        m = copy.deepcopy(access); m["live_page_hashes_changed_vs_preserved_A1Q"]["meta_hateful_memes_page"] = False; rp.tamper("access_page_recheck_tamper", validate_access_receipt, m)
        m = copy.deepcopy(access); m["official_references"]["emap"]["no_public_license_claimed"] = False; rp.tamper("access_emap_license_overclaim", validate_access_receipt, m)

        m = copy.deepcopy(part); m["audit_scope"]["rows_audited"] = 10; rp.tamper("partition_rows_claim_without_metadata", validate_partition_receipt, m)
        m = copy.deepcopy(part); m["audit_scope"]["observed_dependency_groups"] = ["grp1"]; rp.tamper("partition_fabricated_groups", validate_partition_receipt, m)
        m = copy.deepcopy(part); m["partition_feasibility"]["confirmation_role_established"] = True; rp.tamper("partition_confirmation_established", validate_partition_receipt, m)
        m = copy.deepcopy(part); m["partition_feasibility"]["development_roles_and_confirmation_isolation_verified"] = True; rp.tamper("partition_isolation_claimed", validate_partition_receipt, m)
        m = copy.deepcopy(part); m["partition_feasibility"]["stop_before_execution"] = False; rp.tamper("partition_stop_removed", validate_partition_receipt, m)
        m = copy.deepcopy(part); m["schema_evidence"]["fine_grained_supplies_template_phrase_source_or_group_ids"] = True; rp.tamper("partition_schema_overclaim", validate_partition_receipt, m)

        m = copy.deepcopy(pipe); m["pipeline_source_checks"]["codebook_default_image_subdir_img_clean"] = False; rp.tamper("pipeline_static_check_failed", validate_pipeline_receipt, m)
        m = copy.deepcopy(pipe); m["synthetic_qualification"]["n_negative_checks_passed"] -= 1; rp.tamper("pipeline_synthetic_negative_failed", validate_pipeline_receipt, m)
        m = copy.deepcopy(pipe); m["synthetic_qualification"]["negative_checks"] = [x for x in m["synthetic_qualification"]["negative_checks"] if x["name"] != "ocr_leaking_img_variant_rejected"]; m["synthetic_qualification"]["n_negative_checks"] = len(m["synthetic_qualification"]["negative_checks"]); m["synthetic_qualification"]["n_negative_checks_passed"] = len(m["synthetic_qualification"]["negative_checks"]); rp.tamper("pipeline_missing_ocr_negative_guard", validate_pipeline_receipt, m)
        m = copy.deepcopy(pipe); m["pipeline_source_checks"].pop("default_config_uses_img_and_seed109_batch32_test64"); rp.tamper("pipeline_img_discrepancy_missing", validate_pipeline_receipt, m)
        m = copy.deepcopy(pipe); m["synthetic_qualification"]["real_hm_rows_used"] = 5; rp.tamper("pipeline_real_rows_nonzero", validate_pipeline_receipt, m)

        m = copy.deepcopy(prop); m["protocol"]["preserved_historical_status"]["a2l_final_classification"] = "QUALIFIED"; rp.tamper("proposed_a2l_changed", validate_proposed_receipt, m)
        m = copy.deepcopy(prop); m["protocol"]["current_a2h_execution_status"]["real_data_fitting_or_scoring_executed"] = True; rp.tamper("proposed_scoring_executed", validate_proposed_receipt, m)
        m = copy.deepcopy(prop); m["protocol"]["evaluation_tier_protocol_mapping"]["per_tier_application"]["R0"] = "Use img for Paper A OCR-controlled primary"; rp.tamper("proposed_img_allowed_in_primary", validate_proposed_receipt, m)
        m = copy.deepcopy(prop); m["protocol"]["bounded_future_acquisition_extraction_evaluation_proposal_not_authorized"]["asset_manifest_placeholders"]["provider_exact_sizes_sha256_manifest"] = {"x": "y"}; rp.tamper("proposed_fabricated_manifest", validate_proposed_receipt, m)
        m = copy.deepcopy(prop); m["protocol"]["group_aware_uncertainty_and_prospective_selection_regret"]["recommended_rule_thresholds_proposed_not_executed"]["mean_confirmation_regret_max_nats"] = 1.0; rp.tamper("proposed_regret_threshold_tamper", validate_proposed_receipt, m)
        m = copy.deepcopy(prop); m["protocol"]["estimator_abstention_rules"]["estimator_specific_abstention"]["LSMI"]["status_preserved"] = "QUALIFIED"; rp.tamper("proposed_lsmi_abstention_removed", validate_proposed_receipt, m)
        m = copy.deepcopy(prop); m["protocol"]["resource_accounting_and_stop_boundaries"]["stop_after_a2h"] = "Proceed to A2-HE"; rp.tamper("proposed_stop_boundary_removed", validate_proposed_receipt, m)
        m = copy.deepcopy(prop); m["protocol_canonical_sha256"] = "f" * 64; rp.tamper("proposed_canonical_hash_tamper", validate_proposed_receipt, m)

        classification = derive_classification(protocol, access, part, pipe, prop)
        rp.eq(classification, "PARTIALLY_READY", "final_classification_recomputed")
        rp.check(access["access_route"]["access_status"] == "BLOCKED_ACCESS_ROUTE_AUTHORIZATION_UNRESOLVED" and part["partition_feasibility"]["partition_status"] == "BLOCKED_NO_AUTHORIZED_ROW_METADATA_AND_MISSING_GROUP_IDENTITIES", "blocked_statuses_recomputed")
        rp.check(part["partition_feasibility"]["confirmation_role_established"] is False and part["partition_feasibility"]["confirmation_rows_accessed_for_modeling"] == 0, "confirmation_not_established_recomputed")
        rp.check(a2l["verification_summary"]["final_classification"] == "NOT_QUALIFIED", "a2l_not_qualified_recomputed")
        rp.check(pipe["synthetic_qualification"]["all_passed"] is True, "adapter_synthetic_recomputed")

        cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
        cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
        wall = float(time.time() - t0)
        result = {
            "schema_version": "paper_a_a2h_independent_replay_receipt_v1",
            "status": "VERIFIED",
            "date": "2026-12-20",
            "base_head": EXPECTED_BASE_HEAD,
            "replay_zero_production_imports": True,
            "import_roots": sorted(roots),
            "all_checks_passed": True,
            "total_checks": rp.total,
            "provenance_checks": rp.provenance,
            "numeric_checks": rp.numeric,
            "fail_closed_checks": rp.fail_closed,
            "fail_closed_results": rp.fail_closed_results,
            "final_classification": classification,
            "access_status": access["access_route"]["access_status"],
            "img_clean_provenance_status": access["img_vs_img_clean_provenance"]["paper_a_ocr_controlled_img_clean_variant"]["status"],
            "partition_status": part["partition_feasibility"]["partition_status"],
            "confirmed_roles_feasible": False,
            "confirmation_role_established": False,
            "strict_group_disjoint_roles_feasible": False,
            "a2l_not_qualified_preserved": True,
            "gate_i_outcome_preserved": "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET",
            "gate_d_scientifically_established": False,
            "a2m_partially_ready_preserved": True,
            "results": {
                "protocol_revision": {"status": "VERIFIED"},
                "access_provenance": {"status": "VERIFIED"},
                "partition_feasibility": {"status": "VERIFIED"},
                "pipeline_fidelity_and_adapter": {"status": "VERIFIED"},
                "proposed_evaluation_freeze": {"status": "VERIFIED"},
            },
            "no_fitting_scoring_acquisition_or_confirmation_access": True,
            "gpu_hours": 0.0,
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
        }
        out = Path(args.public_receipt)
        if out.exists():
            raise FileExistsError("Refusing to overwrite A2-H independent replay receipt")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        log = common_write_log(stage, "a2h_independent_replay_formal_run", {
            "status": "VERIFIED",
            "total_checks": rp.total,
            "provenance_checks": rp.provenance,
            "numeric_checks": rp.numeric,
            "fail_closed_checks": rp.fail_closed,
            "final_classification": classification,
            "public_receipt_sha256": sha_file(out),
            "cpu_seconds_self": cpu_self,
            "wall_seconds": wall,
        })
        print(json.dumps({
            "status": "VERIFIED",
            "total_checks": rp.total,
            "provenance_checks": rp.provenance,
            "numeric_checks": rp.numeric,
            "fail_closed_checks": rp.fail_closed,
            "final_classification": classification,
            "public_receipt_sha256": sha_file(out),
            "cpu_seconds_self": cpu_self,
            "wall_seconds": wall,
            "log": str(log),
        }, indent=2))
    except Exception:
        # Preserve failure log without touching production code or artifacts.
        try:
            failed_log = stage / "logs_v1" / f"a2h_independent_replay_failed__v{time.time_ns()}.log"
            failed_log.parent.mkdir(parents=True, exist_ok=True)
            failed_log.write_text(traceback.format_exc(), encoding="utf-8")
        except Exception:
            pass
        raise


def common_write_log(stage: Path, base: str, obj: dict[str, Any]) -> Path:
    root = stage / "logs_v1"
    root.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        p = root / f"{base}__v{n:04d}.log"
        if not p.exists():
            p.write_text(json.dumps(obj, indent=2), encoding="utf-8")
            return p
        n += 1


if __name__ == "__main__":
    main()
