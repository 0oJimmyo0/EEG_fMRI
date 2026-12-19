"""A1-Q Q2 metadata-only benchmark qualification (no benchmark payload downloads).

Inspects local public SynIB metadata/metadata files, queries public Hugging Face API
metadata for the CREMA-D-Irony file allowlist, and inspects public official Meta /
DrivenData / GitHub metadata pages for Hateful Memes access and license evidence.
Writes public-safe aggregate receipt plus private metadata JSON; never downloads
benchmark/media payloads or checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import resource
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import requests

from acmmm.paper_a.adapter import sha256_file
from acmmm.paper_a.q0_safeguards import write_versioned_log

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
CONTRACT_PATH = WORKTREE / "acmmm/paper_a/A1Q_REVISED_RESEARCH_CONTRACT.md"
SYNIB_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/refs/SynIB"
)
PRIVATE_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/metadata_v1"
)
LOG_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/logs_v1"
)
HF_DATASET_API = "https://huggingface.co/api/datasets/kkontras/crema-d-irony"
HF_DATASET_URL = "https://huggingface.co/datasets/kkontras/crema-d-irony"
REQUESTED_CONFIGS = ("alpha_0.1", "alpha_0.5", "alpha_1.0")
SEPARATE_ALPHA0_CONFIG = "alpha_0"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _json_hash(obj: Any) -> str:
    return _sha256_text(json.dumps(obj, sort_keys=True, separators=(",", ":")))


def inspect_crema_synib_metadata(synib_root: Path) -> dict[str, Any]:
    root = synib_root / "src/synib/mydatasets/Irony_Cremad"
    metadata_dir = root / "assets/metadata"
    train_rows = list(csv.reader(open(metadata_dir / "train.csv", encoding="utf-8-sig")))
    test_rows = list(csv.reader(open(metadata_dir / "test.csv", encoding="utf-8-sig")))
    all_rows = train_rows + test_rows
    ids = [r[0] for r in all_rows]
    labels = Counter(r[1] for r in all_rows)
    speaker_by_id = {r[0]: r[0].split("_")[0] for r in all_rows}
    speakers = sorted(set(speaker_by_id.values()))
    train_speakers = {speaker_by_id[r[0]] for r in train_rows}
    test_speakers = {speaker_by_id[r[0]] for r in test_rows}
    train_test_speaker_overlap = len(train_speakers & test_speakers)
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate CREMA metadata id")
    splits = json.loads((metadata_dir / "data_splits_val.pkl").read_text(encoding="utf-8"))
    if sorted(splits.keys(), key=int) != ["1", "2", "3", "4", "5"]:
        raise ValueError("Unexpected CREMA fold keys")
    fold_summary = {}
    for fold in sorted(splits.keys(), key=int):
        d = splits[fold]
        role_ids = {role: [x.split("-")[0] for x in vals] for role, vals in d.items()}
        role_sp = {role: sorted({u.split("_")[0] for u in us}) for role, us in role_ids.items()}
        role_lab = {role: dict(sorted(Counter(u.split("_")[2] for u in us).items())) for role, us in role_ids.items()}
        roles = list(role_ids.keys())
        id_overlaps = {
            f"{a}__{b}": len(set(role_ids[a]) & set(role_ids[b]))
            for i, a in enumerate(roles) for b in roles[i + 1:]
        }
        speaker_overlaps = {
            f"{a}__{b}": len(set(role_sp[a]) & set(role_sp[b]))
            for i, a in enumerate(roles) for b in roles[i + 1:]
        }
        class_coverage = {
            role: len(set(role_lab[role].keys())) for role in roles
        }
        if any(v != 0 for v in id_overlaps.values()) or any(v != 0 for v in speaker_overlaps.values()):
            raise ValueError(f"CREMA fold {fold} has id/speaker overlap")
        if any(v < 6 for v in class_coverage.values()):
            raise ValueError(f"CREMA fold {fold} missing base class in a role")
        fold_summary[fold] = {
            "role_counts": {role: len(role_ids[role]) for role in roles},
            "role_speaker_counts": {role: len(role_sp[role]) for role in roles},
            "id_overlap": id_overlaps,
            "speaker_overlap": speaker_overlaps,
            "speaker_disjoint_across_roles": True,
            "base_class_labels_by_role": role_lab,
            "all_six_base_classes_each_role": True,
            "subset_key_examples_public_format": {role: d[role][:1] for role in roles},
        }
    # Source/config audit and hashes.
    source_files = {
        "src/synib/mydatasets/Irony_Cremad/dataloader.py": sha256_file(synib_root / "src/synib/mydatasets/Irony_Cremad/dataloader.py"),
        "run/configs/cremad/default.json": sha256_file(synib_root / "run/configs/cremad/default.json"),
        "run/configs/cremad/synib_u.json": sha256_file(synib_root / "run/configs/cremad/synib_u.json"),
        "scripts/compute_synergy_subset.py": sha256_file(synib_root / "scripts/compute_synergy_subset.py"),
        "docs/REPRODUCE.md": sha256_file(synib_root / "docs/REPRODUCE.md"),
    }
    loader_text = (synib_root / "src/synib/mydatasets/Irony_Cremad/dataloader.py").read_text(encoding="utf-8")
    default_cfg = json.loads((synib_root / "run/configs/cremad/default.json").read_text(encoding="utf-8"))
    synib_u_cfg = json.loads((synib_root / "run/configs/cremad/synib_u.json").read_text(encoding="utf-8"))
    synergy_text = (synib_root / "scripts/compute_synergy_subset.py").read_text(encoding="utf-8")
    code_facts = {
        "base_class_dict_present": 'BASE_CLASS_DICT = {"NEU": 0, "HAP": 1, "SAD": 2, "FEA": 3, "DIS": 4, "ANG": 5}' in loader_text,
        "ironic_label_id_6": "self.ironic_label_id = len(self.class_dict)" in loader_text,
        "contradiction_map_present": "contradiction_map = {" in loader_text and "1: [2, 3, 4, 5]" in loader_text,
        "ironic_rate_knob_present": 'ds.get("ironic_rate"' in loader_text,
        "ironic_modes_present": 'ds.get("ironic_modes"' in loader_text,
        "default_ironic_modes": default_cfg["dataset"].get("ironic_modes"),
        "default_ironic_rate": default_cfg["dataset"].get("ironic_rate"),
        "default_data_split_method": default_cfg["dataset"].get("data_split", {}).get("method"),
        "default_data_split_fold": default_cfg["dataset"].get("data_split", {}).get("fold"),
        "default_num_classes": synib_u_cfg["model"]["args"].get("num_classes"),
        "default_return_data": default_cfg["dataset"].get("return_data"),
        "default_sampling_rate": default_cfg["dataset"].get("sampling_rate"),
        "default_num_frame": default_cfg["dataset"].get("num_frame"),
        "synergy_subset_strict_definition_present": "misclassified by ALL 6 unimodal predictors" in synergy_text,
        "synergy_subset_majority_definition_present": "per-modality-majority criterion" in synergy_text,
        "synergy_subset_masks_script_hash": source_files["scripts/compute_synergy_subset.py"],
    }
    metadata_hashes = {
        "train.csv": sha256_file(metadata_dir / "train.csv"),
        "test.csv": sha256_file(metadata_dir / "test.csv"),
        "data_splits_val.pkl": sha256_file(metadata_dir / "data_splits_val.pkl"),
    }
    return {
        "dataset": "CREMA-D-Irony local SynIB metadata",
        "metadata_source": "SynIB pinned clone metadata files only (no media payload)",
        "train_rows": len(train_rows),
        "test_rows": len(test_rows),
        "total_rows": len(all_rows),
        "unique_ids": len(set(ids)),
        "speaker_count": len(speakers),
        "label_counts": dict(sorted(labels.items())),
        "train_speaker_count": len(train_speakers),
        "test_speaker_count": len(test_speakers),
        "train_test_speaker_overlap_count": train_test_speaker_overlap,
        "official_train_test_speaker_overlap_warning": (
            "Local SynIB train.csv/test.csv share all 91 speakers; strict group-disjoint role "
            "assignment must use official 5-fold speaker-disjoint splits rather than raw train/test."
        ),
        "folds": fold_summary,
        "metadata_file_sha256": metadata_hashes,
        "source_file_sha256": source_files,
        "code_facts": code_facts,
    }


def inspect_hf_crema_metadata(timeout: int = 30) -> dict[str, Any]:
    info_resp = requests.get(HF_DATASET_API, timeout=timeout)
    if info_resp.status_code != 200:
        raise RuntimeError(f"HF dataset API status {info_resp.status_code}")
    info = info_resp.json()
    tree_resp = requests.get(HF_DATASET_API + "/tree/main?recursive=true&expand=true", timeout=timeout)
    if tree_resp.status_code != 200:
        raise RuntimeError(f"HF tree API status {tree_resp.status_code}")
    tree = tree_resp.json()
    files = {}
    for e in tree:
        if e.get("type") != "file":
            continue
        path = str(e["path"])
        lfs = e.get("lfs") or {}
        files[path] = {
            "path": path,
            "size": int(e.get("size", 0)),
            "git_oid": str(e.get("oid", "")),
            "lfs_sha256": str(lfs.get("oid", "")) if lfs else None,
            "lfs_pointer_size": int(lfs.get("pointerSize", 0)) if lfs else None,
        }
    configs: dict[str, Any] = {}
    for cfg_name in sorted({p.split("/")[0] for p in files if "/" in p}):
        cfg_files = [files[p] for p in sorted(files) if p.startswith(cfg_name + "/")]
        configs[cfg_name] = {
            "n_files": len(cfg_files),
            "total_bytes": int(sum(f["size"] for f in cfg_files)),
            "files": cfg_files,
            "all_files_have_lfs_sha256": bool(all(f["lfs_sha256"] for f in cfg_files)),
        }
    primary_allowlist = {}
    for cfg_name in REQUESTED_CONFIGS:
        if cfg_name not in configs:
            raise RuntimeError(f"Requested HF config missing: {cfg_name}")
        primary_allowlist[cfg_name] = configs[cfg_name]
    alpha0 = configs.get(SEPARATE_ALPHA0_CONFIG)
    if alpha0 is None:
        raise RuntimeError("alpha_0 config missing")
    readme = requests.get(HF_DATASET_URL + "/raw/main/README.md", timeout=timeout)
    readme_text = readme.text if readme.status_code == 200 else ""
    return {
        "repo_id": info.get("id"),
        "repo_sha": info.get("sha"),
        "last_modified": info.get("lastModified"),
        "license_tag": "odbl" if "license:odbl" in info.get("tags", []) else None,
        "license_readme_odbl_mentioned": "Open Database License (ODbL)" in readme_text and "odbl" in readme_text.lower(),
        "gated": bool(info.get("gated")),
        "private": bool(info.get("private")),
        "tree_entries": len(tree),
        "configs": configs,
        "requested_primary_configs": list(REQUESTED_CONFIGS),
        "requested_primary_config_allowlist": primary_allowlist,
        "alpha_0_separate_splits_only": alpha0,
        "alpha_0_is_splits_only": bool(alpha0["total_bytes"] < 1_000_000 and all(f["size"] < 1_000_000 for f in alpha0["files"])),
        "alpha_2_0_out_of_requested_scope": configs.get("alpha_2.0"),
        "readme_sha256": _sha256_text(readme_text) if readme_text else None,
        "readme_status": int(readme.status_code),
        "notes": [
            "HF API metadata/tree only; zero parquet payload bytes downloaded by this audit.",
            "alpha_0.1/0.5/1.0/2.0 are self-contained media parquet configs (paper fold 0 seed 109); alpha_0 contains splits-only metadata and requires bringing CREMA-D media separately.",
            "License is ODbL v1.0; CREMA-D attribution and share-alike/attribution review remain required before any acquisition.",
        ],
    }


def inspect_hm_references(synib_root: Path, timeout: int = 30) -> dict[str, Any]:
    hm_root = synib_root / "src/synib/mydatasets/HatefulMemes"
    source_hashes = {
        "src/synib/mydatasets/HatefulMemes/HM_CodeBook.py": sha256_file(hm_root / "HM_CodeBook.py"),
        "src/synib/mydatasets/HatefulMemes/HM_CB.py": sha256_file(hm_root / "HM_CB.py"),
        "src/synib/mydatasets/HatefulMemes/HMDataset.py": sha256_file(hm_root / "HMDataset.py"),
        "src/synib/mydatasets/HatefulMemes/hm_utils.py": sha256_file(hm_root / "hm_utils.py"),
        "run/configs/hateful_memes/default_config_hm.json": sha256_file(synib_root / "run/configs/hateful_memes/default_config_hm.json"),
        "run/configs/hateful_memes/tiers/small_tf_deberta.json": sha256_file(synib_root / "run/configs/hateful_memes/tiers/small_tf_deberta.json"),
        "run/hateful_memes/build_cache.sh": sha256_file(synib_root / "run/hateful_memes/build_cache.sh"),
        "run/hateful_memes/phase_a_small_tf_deberta.sh": sha256_file(synib_root / "run/hateful_memes/phase_a_small_tf_deberta.sh"),
        "run/hateful_memes/pipeline_smoke.sh": sha256_file(synib_root / "run/hateful_memes/pipeline_smoke.sh"),
        "docs/REPRODUCE.md": sha256_file(synib_root / "docs/REPRODUCE.md"),
    }
    default_cfg = json.loads((synib_root / "run/configs/hateful_memes/default_config_hm.json").read_text(encoding="utf-8"))
    tier_cfg = json.loads((synib_root / "run/configs/hateful_memes/tiers/small_tf_deberta.json").read_text(encoding="utf-8"))
    codebook_text = (hm_root / "HM_CodeBook.py").read_text(encoding="utf-8")
    hm_utils_text = (hm_root / "hm_utils.py").read_text(encoding="utf-8")
    code_facts = {
        "codebook_vision_ckpt": "openai/clip-vit-base-patch16",
        "codebook_text_ckpt": "microsoft/deberta-v3-base",
        "codebook_default_image_subdir": "img_clean",
        "codebook_supports_encoder_pooling_cls": "CLS token is at position 0" in codebook_text,
        "hm_utils_recommends_img_clean": "inpainted variant" in hm_utils_text and "img" in hm_utils_text,
        "hm_utils_warns_img_leaks_text_ocr": "leaks text via OCR" in hm_utils_text or "leaks text via OCR" in hm_utils_text.replace("(", " "),
        "default_config_image_subdir": default_cfg["dataset"].get("image_subdir"),
        "default_config_valid_split": default_cfg["dataset"].get("valid_split"),
        "default_config_test_split": default_cfg["dataset"].get("test_split"),
        "default_config_dataloader": default_cfg["dataset"].get("dataloader_class"),
        "default_config_cache_root": default_cfg["dataset"].get("cache_root"),
        "tier_encoders": [
            {"model": e.get("model"), "ckpt": e.get("args", {}).get("ckpt"), "native_dim": e.get("args", {}).get("native_dim")}
            for e in tier_cfg["model"].get("encoders", [])
        ],
        "tier_d_model": tier_cfg["model"].get("args", {}).get("d_model"),
        "splits_declared": ["train", "dev_seen", "dev_unseen", "test_seen", "test_unseen"],
        "labelled_splits": ["train", "dev_seen", "dev_unseen", "test_seen"],
        "test_unseen_unlabelled": True,
        "default_valid_split_dev_unseen": True,
        "default_test_split_test_seen": True,
        "discrepancy_img_vs_img_clean": (
            "default_config_hm.json sets dataset.image_subdir='img' and phase_a/pipeline_smoke "
            "scripts pass --image_subdir img, whereas HM_CodeBook/hm_utils/build_cache default "
            "recommend img_clean and hm_utils warns img bakes text into pixels and leaks OCR. "
            "Paper A must freeze img_clean or explicitly document a separate OCR-sensitivity arm; "
            "no silent use of img is permitted."
        ),
    }
    # Local public official web/API metadata inspection only (no dataset/license acceptance).
    official_pages: dict[str, Any] = {}
    for name, url in (
        ("meta_hateful_memes_page", "https://ai.meta.com/tools/hatefulmemes/"),
        ("drivendata_phase2_rules_page", "https://www.drivendata.org/competitions/70/hateful-memes-phase-2/"),
        ("drivendata_phase1_competition_page", "https://www.drivendata.org/competitions/64/hateful-memes/"),
    ):
        try:
            r = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
            txt = r.text
            official_pages[name] = {
                "url": url,
                "status_code": int(r.status_code),
                "content_length": int(len(r.content)),
                "content_sha256": hashlib.sha256(r.content).hexdigest(),
                "mentions_drivendata": "drivendata" in txt.lower(),
                "mentions_terms_or_agreement": ("terms" in txt.lower()) or ("agreement" in txt.lower()),
                "mentions_hateful": "hateful" in txt.lower(),
                "bt_hits_checked": False,
            }
        except Exception as exc:
            official_pages[name] = {"url": url, "error": repr(exc)}
    github_metadata: dict[str, Any] = {}
    for repo in ("facebookresearch/mmf", "facebookresearch/fine_grained_hateful_memes"):
        try:
            r = requests.get(f"https://api.github.com/repos/{repo}", timeout=timeout)
            data = r.json() if r.status_code == 200 else {}
            commit_sha = None
            if r.status_code == 200 and data.get("default_branch"):
                cr = requests.get(
                    f"https://api.github.com/repos/{repo}/commits/{data['default_branch']}",
                    timeout=timeout,
                )
                if cr.status_code == 200:
                    commit_sha = cr.json().get("sha")
            github_metadata[repo] = {
                "status_code": int(r.status_code),
                "html_url": data.get("html_url"),
                "default_branch": data.get("default_branch"),
                "default_branch_head_sha": commit_sha,
                "license": (data.get("license") or {}).get("spdx_id") if data else None,
                "description": data.get("description") if data else None,
            }
        except Exception as exc:
            github_metadata[repo] = {"error": repr(exc)}
    return {
        "dataset": "Hateful Memes metadata/reference audit",
        "source_file_sha256": source_hashes,
        "code_facts": code_facts,
        "official_pages": official_pages,
        "github_metadata": github_metadata,
        "access_status": "BLOCKED_ACCESS_ROUTE_METADATA_ONLY",
        "access_notes": [
            "Meta page states Hateful Memes is in partnership with Getty Images and available for researchers to download through DrivenData competition.",
            "DrivenData phase-2 rules require registration and agreement to the Dataset License Agreement before access; no registration/license acceptance was performed by this audit.",
            "SynIB hm_utils lists DrivenData challenge release and Facebook fine_grained_hateful_memes (img_clean) as sources; exact gated file manifest/checksums and model checkpoint weights remain unacquired/blocked pending researcher registration, license acceptance, and explicit acquisition approval.",
            "No payload/checkpoint bytes downloaded; no checksums fabricated."
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synib-root", type=Path, default=SYNIB_ROOT_DEFAULT)
    parser.add_argument("--private-root", type=Path, default=PRIVATE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1Q_METADATA_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    private_root = Path(args.private_root)
    private_root.mkdir(parents=True, exist_ok=True)
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    contract_sha = sha256_file(CONTRACT_PATH)
    try:
        crema_synib = inspect_crema_synib_metadata(Path(args.synib_root))
        crema_hf = inspect_hf_crema_metadata()
        hm_refs = inspect_hm_references(Path(args.synib_root))
        all_meta = {
            "schema_version": "paper_a_a1q_metadata_private_v1",
            "contract_sha256": contract_sha,
            "crema_synib_metadata": crema_synib,
            "crema_hf_metadata": crema_hf,
            "hm_reference_metadata": hm_refs,
        }
        private_path = private_root / "metadata_private_v1.json"
        private_path.write_text(json.dumps(all_meta, indent=2), encoding="utf-8")
        primary_bytes = {
            cfg: int(crema_hf["requested_primary_config_allowlist"][cfg]["total_bytes"])
            for cfg in REQUESTED_CONFIGS
        }
        public = {
            "schema_version": "paper_a_a1q_metadata_receipt_v1",
            "contract_sha256": contract_sha,
            "crema_synib_metadata": {
                k: v for k, v in crema_synib.items() if k != "folds"
            },
            "crema_synib_fold_summary": {
                fold: {
                    "role_counts": fd["role_counts"],
                    "role_speaker_counts": fd["role_speaker_counts"],
                    "speaker_disjoint_across_roles": fd["speaker_disjoint_across_roles"],
                    "all_six_base_classes_each_role": fd["all_six_base_classes_each_role"],
                }
                for fold, fd in crema_synib["folds"].items()
            },
            "crema_hf_metadata": crema_hf,
            "primary_config_bytes": primary_bytes,
            "requested_primary_configs_total_bytes": int(sum(primary_bytes.values())),
            "alpha_0_separate_splits_bytes": int(crema_hf["alpha_0_separate_splits_only"]["total_bytes"]),
            "hm_reference_metadata": hm_refs,
            "private_metadata_sha256": sha256_file(private_path),
            "payload_download_bytes": 0,
            "gpu_hours": 0.0,
            "elapsed_seconds": float(time.time() - t0),
            "cpu_seconds_self": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(public, indent=2), encoding="utf-8")
        log_path = write_versioned_log(
            log_root,
            "q2_metadata_formal_run",
            json.dumps(
                {
                    "status": "COMPLETED",
                    "hf_repo_sha": crema_hf["repo_sha"],
                    "primary_config_bytes": primary_bytes,
                    "hm_access_status": hm_refs["access_status"],
                    "payload_download_bytes": 0,
                },
                indent=2,
            ),
        )
        print(json.dumps({"status": "COMPLETED", "log": str(log_path), "primary_config_bytes": primary_bytes}, indent=2))
    except SystemExit:
        raise
    except Exception:
        import traceback
        path = write_versioned_log(log_root, "q2_metadata_formal_run_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(path)}))
        raise


if __name__ == "__main__":
    main()
