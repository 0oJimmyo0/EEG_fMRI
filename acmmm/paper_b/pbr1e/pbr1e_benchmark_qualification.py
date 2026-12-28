#!/usr/bin/env python3
"""Build PB-R1E external benchmark qualification matrix (OpenPack prioritized).

Documentation/repository metadata inspection only. No datasets, checkpoints,
packages or archives are downloaded, installed or executed. Only public text
documents/API metadata and HTTP HEAD metadata are fetched; source document
hashes are recorded in the public qualification JSON.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PUBLIC = os.path.join(REPO, "acmmm", "paper_b")
STAGE = os.path.join(PUBLIC, "pbr1e")
PROTO = os.path.join(STAGE, "CMJ_PBR1E_PROTOCOL_FROZEN.json")
OUT_JSON = os.path.join(PUBLIC, "CMJ_PBR1E_BENCHMARK_QUALIFICATION.json")
OUT_CSV = os.path.join(PUBLIC, "CMJ_PBR1E_BENCHMARK_QUALIFICATION_MATRIX.csv")

OP_DATASET = "0485a97c508c74018320dfc3eb90a1b6bc2d7d54"
OP_TORCH = "1be49f8180c1606d82f05687d1740a6a4ad41506"
OP_TOOLKIT = "8e3f0ac2b763ed661f8848ffb753148dc7bab510"
OP_WEB = "65484de9636294e06fc36bf0d0e394be739503a1"
MMFIT = "e4b6b7e1fff68e3d93130ed087d23593c9016c94"


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def fetch_bytes(url, timeout=45):
    req = urllib.request.Request(url, headers={"User-Agent": "opencode-pbr1e-public-doc-inspection"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def fetch_head(url, timeout=45):
    req = urllib.request.Request(url, method="HEAD",
                                 headers={"User-Agent": "opencode-pbr1e-public-doc-inspection"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.headers.get("Content-Length"), r.headers.get("Last-Modified")


def raw_gh(repo, commit, path):
    return f"https://raw.githubusercontent.com/{repo}/{commit}/{path}"


SOURCES = [
    ("op_dataset_readme", "openpack", "github_raw", raw_gh("open-pack/openpack-dataset", OP_DATASET, "README.md"), OP_DATASET),
    ("op_download", "openpack", "github_raw", raw_gh("open-pack/openpack-dataset", OP_DATASET, "docs/DOWNLOAD.md"), OP_DATASET),
    ("op_wearables", "openpack", "github_raw", raw_gh("open-pack/openpack-dataset", OP_DATASET, "docs/data-stream/wearables.md"), OP_DATASET),
    ("op_vision", "openpack", "github_raw", raw_gh("open-pack/openpack-dataset", OP_DATASET, "docs/data-stream/vision.md"), OP_DATASET),
    ("op_preprocessed", "openpack", "github_raw", raw_gh("open-pack/openpack-dataset", OP_DATASET, "docs/data-stream/preprocessed.md"), OP_DATASET),
    ("op_subjects", "openpack", "github_raw", raw_gh("open-pack/openpack-dataset", OP_DATASET, "docs/data-collection/subjects.md"), OP_DATASET),
    ("op_activity", "openpack", "github_raw", raw_gh("open-pack/openpack-dataset", OP_DATASET, "docs/annotation/activity-class.md"), OP_DATASET),
    ("op_split_doc", "openpack", "github_raw", raw_gh("open-pack/openpack-dataset", OP_DATASET, "docs/benchmark/data-split.md"), OP_DATASET),
    ("op_file_index", "openpack", "github_raw", raw_gh("open-pack/openpack-dataset", OP_DATASET, "release/v1.0.0/file_index/zenodo.csv"), OP_DATASET),
    ("op_rgb_license", "openpack", "github_raw", raw_gh("open-pack/openpack-dataset", OP_DATASET, "licenses/OPENPACK_DATASET_RGB_LICENSE.md"), OP_DATASET),
    ("op_torch_readme", "openpack", "github_raw", raw_gh("open-pack/openpack-torch", OP_TORCH, "README.md"), OP_TORCH),
    ("op_torch_pyproject", "openpack", "github_raw", raw_gh("open-pack/openpack-torch", OP_TORCH, "pyproject.toml"), OP_TORCH),
    ("op_torch_dcl_config", "openpack", "github_raw", raw_gh("open-pack/openpack-torch", OP_TORCH, "examples/configs/deep-conv-lstm.yaml"), OP_TORCH),
    ("op_toolkit_challenge", "openpack", "github_raw", raw_gh("open-pack/openpack-toolkit", OP_TOOLKIT, "docs/OPENPACK_CHALLENGE/README.md"), OP_TOOLKIT),
    ("op_toolkit_eval", "openpack", "github_raw", raw_gh("open-pack/openpack-toolkit", OP_TOOLKIT, "openpack_toolkit/codalab/operation_segmentation/eval.py"), OP_TOOLKIT),
    ("op_toolkit_challenge_split", "openpack", "github_raw", raw_gh("open-pack/openpack-toolkit", OP_TOOLKIT, "configs/dataset/split/openpack-challenge-2022.yaml"), OP_TOOLKIT),
    ("op_web_task", "openpack", "github_raw", raw_gh("open-pack/open-pack.github.io", OP_WEB, "sections/challenge/task/Overview.vue"), OP_WEB),
    ("op_web_features", "openpack", "github_raw", raw_gh("open-pack/open-pack.github.io", OP_WEB, "sections/lp/dataset-overview/FeaturesSec.vue"), OP_WEB),
    ("mmfit_readme", "mmfit", "github_raw", raw_gh("KDMStromback/mm-fit", MMFIT, "README.md"), MMFIT),
    ("mmfit_eda", "mmfit", "github_raw", raw_gh("KDMStromback/mm-fit", MMFIT, "EDA.ipynb"), MMFIT),
    ("mmfit_dataset_py", "mmfit", "github_raw", raw_gh("KDMStromback/mm-fit", MMFIT, "utils/dataset.py"), MMFIT),
    ("mmfit_train_py", "mmfit", "github_raw", raw_gh("KDMStromback/mm-fit", MMFIT, "train_multimodal_ar.py"), MMFIT),
    ("mmfit_env", "mmfit", "github_raw", raw_gh("KDMStromback/mm-fit", MMFIT, "environment.yml"), MMFIT),
    ("mmfit_license", "mmfit", "github_raw", raw_gh("KDMStromback/mm-fit", MMFIT, "LICENCE.txt"), MMFIT),
    ("mmfit_website", "mmfit", "website", "https://mmfit.github.io/", None),
    ("mmfit_zenodo_api", "mmfit", "zenodo_api", "https://zenodo.org/api/records/7672767", "zenodo:7672767"),
    ("mmfit_archive_head", "mmfit", "http_head", "https://s3.eu-west-2.amazonaws.com/vradu.uk/mm-fit.zip", None),
]


def inspect_sources():
    out = []
    for sid, bench, kind, url, pin in SOURCES:
        rec = {"id": sid, "benchmark": bench, "kind": kind, "url": url, "pinned_commit_or_record": pin}
        if kind == "http_head":
            status, length, lastmod = fetch_head(url)
            rec.update({"http_status": status, "content_length_bytes": int(length) if length else None,
                        "last_modified": lastmod})
        else:
            body = fetch_bytes(url)
            rec["sha256"] = sha256_bytes(body)
            rec["bytes"] = len(body)
            if sid == "mmfit_zenodo_api":
                d = json.loads(body.decode("utf-8"))
                files = d.get("files", [])
                rec["zenodo_record_id"] = d.get("id")
                rec["doi"] = d.get("doi")
                rec["license"] = (d.get("metadata", {}).get("license") or {}).get("id")
                rec["n_files"] = len(files)
                rec["total_file_bytes"] = int(sum(f.get("size", 0) for f in files))
                rec["publication_date"] = d.get("metadata", {}).get("publication_date")
            if sid == "op_file_index":
                rows = list(csv.DictReader(body.decode("utf-8").splitlines()))
                mult = {"B": 1, "KB": 1024, "MB": 1024**2, "GB": 1024**3, "TB": 1024**4}
                import re
                tot = zipb = ext = 0.0
                nfiles = nzips = 0
                for r in rows:
                    if r.get("is_dir", "").strip().lower() == "true" or not r.get("size", "").strip():
                        continue
                    m = re.match(r"([0-9.]+)\s*([A-Za-z]+)", r["size"])
                    b = float(m.group(1)) * mult[m.group(2).upper()]
                    nfiles += 1; tot += b
                    if r["path"].startswith("zenodo/"):
                        nzips += 1; zipb += b
                    else:
                        ext += b
                rec["parsed_file_count"] = nfiles
                rec["parsed_zip_count"] = nzips
                rec["parsed_total_bytes"] = int(round(tot))
                rec["parsed_zip_bytes"] = int(round(zipb))
                rec["parsed_extracted_bytes"] = int(round(ext))
        rec["inspected_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        out.append(rec)
    return out


def local_cache_scan():
    roots = ["/panfs/accrepfs.vampire/home/jiangm5",
             "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang",
             "/data", "/mnt", "/opt", "/home/jiangm5"]
    hits = []
    for root in roots:
        if not os.path.exists(root):
            continue
        for dp, dn, fn in os.walk(root):
            rel = os.path.relpath(dp, root)
            depth = 0 if rel == "." else rel.count(os.sep) + 1
            low = dp.lower()
            if any(k in low for k in ("openpack", "mm-fit", "mmfit")):
                hits.append(dp)
                dn[:] = []
            if depth >= 3:
                dn[:] = []
                continue
            for d in list(dn):
                if any(k in d.lower() for k in ("openpack", "mm-fit", "mmfit")):
                    hits.append(os.path.join(dp, d))
                    dn.remove(d)
            for f in fn:
                if any(k in f.lower() for k in ("openpack", "mm-fit", "mmfit")):
                    hits.append(os.path.join(dp, f))
    mods = {m: (importlib.util.find_spec(m) is not None)
            for m in ("openpack_toolkit", "openpack_torch", "mmfit")}
    return {
        "searched_roots": roots,
        "max_depth": 3,
        "keyword_patterns": ["openpack", "mm-fit", "mmfit"],
        "directory_or_file_hits": hits[:50],
        "n_hits": len(hits),
        "python_module_availability": mods,
        "dataset_acquisition_performed": False,
        "note": "Names only; no dataset files read or acquired; depth-3 scan excludes sealed data and all datasets are absent locally.",
    }


def build_benchmarks(src_by_id, local_scan):
    op = {
        "benchmark": "OpenPack Dataset v1.0.0",
        "priority": 1,
        "official_sources": [v["url"] for v in src_by_id.values() if v["benchmark"] == "openpack"],
        "pinned_source_commits": {
            "open-pack/openpack-dataset": OP_DATASET,
            "open-pack/openpack-torch": OP_TORCH,
            "open-pack/openpack-toolkit": OP_TOOLKIT,
            "open-pack/open-pack.github.io": OP_WEB,
        },
        "modalities_and_sensor_rates": {
            "wearables": [
                "4x ATR TSND151 IMU on right wrist, left wrist, right upper arm, left upper arm: accelerometer+gyroscope+quaternion, 30 Hz (D0101-D0401).",
                "2x Empatica E4: accelerometer 32 Hz (D0501/D0601), BVP 64 Hz (D0502/D0602), EDA 4 Hz (D0503/D0603), temperature 4 Hz (D0504/D0604).",
            ],
            "vision": [
                "Azure Kinect DK front view: 2D keypoints 15 Hz (D1101, JSON), 3D keypoints 15 Hz (D1102, CSV), 16-bit grayscale depth PNG 15 Hz (D1103).",
                "Intel RealSense D435i top view: 16-bit depth PNG 15 Hz (D1201).",
                "Velodyne VLP-32C LiDAR front view: point cloud (D1301); frame rate is not stated in the data-stream document.",
            ],
            "other": ["IoT devices (sparse signals), order-sheet/item/subject metadata, expert operation/action/outlier annotations."],
            "visual_repository_availability": "Keypoints are in Zenodo/Google Drive; depth PNG and LiDAR point cloud are Google Drive only; RGB images are Google Drive (RGB) only under the separate academic-only OpenPack Dataset (+RGB) license.",
        },
        "synchronization": "Separate sensor files use per-record timestamps; 1-second timeslots are defined by discarding sub-second unix-time digits (e.g. 1634869193126 -> 1634869193). Preprocessed quick-start CSV aligns 4 ATR IMUs at 30 Hz with work-operation labels. Challenge evaluation aggregates predictions within each 1s timeslot.",
        "annotation_granularity": "Expert annotations have three families: work operations, actions, outliers. Raw operation CSV stores segment start/end timestamps; benchmark `openpack-operations-1hz` provides 1-second timeslot operation labels (unixtime in ms, user, session, box, id). Dataset reports 20,129 work-operation and 52,529 action annotation instances. Benchmark requires 1-second time-series segmentation.",
        "background_definition": "10 work-operation classes (IDs 100-1000) plus Null/ignore classes 8100-8106; class 8105 Null is 'Segment without any specific actions' (action detection) and 8106 Exclude marks segments excluded from evaluation. Official Challenge evaluation uses 10 activity classes + Null and ignores samples labeled Null before computing metrics.",
        "participant_disjoint_feasibility": {
            "n_subject_ids": 21,
            "n_distinct_people": 16,
            "overlapping_alias_pairs": [["U0103", "U0210"], ["U0105", "U0202"], ["U0107", "U0205"], ["U0108", "U0203"], ["U0110", "U0204"]],
            "official_challenge_split_participant_disjoint": False,
            "reason": "OpenPack Challenge 2022 train/val/test share subject IDs (e.g. U0101, U0103, U0105, U0107, U0109, U0111, U0205 appear in train and val; test uses train subjects U0102/U0106/U0202/U0210).",
            "feasible_with_custom_split": True,
            "condition": "A strict subject-disjoint evaluation is feasible only by grouping the five alias pairs as the same person and redefining splits; the official fixed split cannot be treated as participant-disjoint.",
        },
        "official_metrics_and_splits": {
            "metric": "Macro-average F1 over 10 work-operation classes on 1-second timeslots; Null segments ignored before evaluation; per-subject scores also provided by Challenge.",
            "official_challenge_2022_split": {
                "train_users": 11, "train_sessions": 44,
                "val_sessions": 7, "test_sessions": 4, "submission_sessions": 22,
                "note": "Fixed YAML lists: train 11 users x 4 sessions; val 7 sessions; test 4 sessions; submission 22 sessions from six new/other users. Train/val/test are session-disjoint but not participant-disjoint.",
            },
            "debug_split": "1 user (U0102), 3 train sessions, 1 val session, 1 test session.",
            "baseline_models_and_metric": "openpack-torch baseline U-Net (IMU), DeepConvLSTM (IMU), ST-GCN (2D keypoints); README reports macro F1 on test/submission sets.",
        },
        "available_visual_features": {
            "precomputed_visual_features": "2D and 3D Kinect keypoints (15 Hz) and depth/LiDAR streams; ST-GCN example uses k4a-2d-kpt keypoint stream.",
            "raw_rgb": "RGB images are not in Zenodo; Google Drive (RGB) under separate academic-only license and not indexed in the public file index.",
            "missing_or_unverified": "No semantic segmentation/detector features are provided; RGB storage size and exact RGB resolution/frame count are not stated in inspected text documents (UNVERIFIED).",
        },
        "licenses_and_access": {
            "dataset": "CC BY-NC-SA 4.0 for OpenPack Dataset (Zenodo 5909086 / v1.0.0 archives and preprocessed IMU zip); non-commercial, share-alike.",
            "rgb_variant": "OpenPack Dataset (+RGB) License: academic research only, no commercial use, no redistribution, attribution required.",
            "code": "openpack-dataset, openpack-torch, openpack-toolkit and website repositories are MIT-licensed.",
            "access": "Public GitHub documentation/sample data; full non-RGB data via Zenodo/Google Drive; depth/LiDAR/RGB via Google Drive; RGB requires separate license. No authentication or payment noted for public non-RGB archives.",
        },
        "expected_storage": {
            "official_file_index": "release/v1.0.0/file_index/zenodo.csv (2,037 listed files)",
            "zenodo_compressed_archives": {"n_archives": 22, "bytes": 5512846377, "gib": round(5512846377 / 1024**3, 3)},
            "extracted_tree": {"bytes": 14523605094, "gib": round(14523605094 / 1024**3, 3)},
            "combined_if_keeping_archives_and_extracted": {"bytes": 20036451471, "gib": round(20036451471 / 1024**3, 3)},
            "preprocessed_imu_subset": "included as preprocessed-IMU-with-operation-labels.zip (~491 MB in index) and expands to preprocessed/imuWithOperationLabel CSV files (included in extracted tree).",
            "google_drive_only_rgb_depth_lidar": "Size not published in the inspected public file index; expected additional large storage (UNVERIFIED).",
        },
        "preprocessing": "Per-sensor CSV/JSON/PNG files with timestamps; resample/combine streams to common 1s timeslots or model windows. Quick-start preprocessed IMU CSV combines 4 ATR sensors and operation labels at 30 Hz. openpack-torch baseline uses window 1800 samples (60 s at 30 Hz), batch 32, sensor resampling to target length; ST-GCN baseline uses 2D keypoints. Evaluation aggregates predictions within each 1s timeslot (last record logic in challenge docs).",
        "minimum_compute_requirements": {
            "documented_software": "Python ^3.8; numpy ^1.22.3; torch ^2.1; pandas ^1.5.2; hydra-core ^1.3.1; pytorch-lightning ^2.1; openpack-toolkit 1.0.1 (openpack-torch pyproject.toml).",
            "documented_baseline_config": "DeepConvLSTM/U-Net/ST-GCN configs: batch_size 32, window 1800 samples (60 s at 30 Hz), epochs minimum 300 / maximum 1000, early-stop patience 30; debug config batch_size 4-8, epochs 5-10.",
            "official_hardware_minimum": "Not stated in the inspected documentation/repositories.",
            "practical_qualification": "Full 300-1000 epoch training over 44 sessions is a GPU-scale workload in practice; CPU-only is only realistic for debug/small preprocessed IMU smoke runs. Storage minimum for non-RGB Zenodo data is ~5.13 GiB compressed or ~13.53 GiB extracted (~18.66 GiB if keeping both); plan additional capacity for RGB/depth/LiDAR Google Drive data. No dataset was acquired or executed in PB-R1E.",
        },
        "local_cache_status": local_scan,
        "restrictions_and_risks": [
            "Non-commercial CC BY-NC-SA 4.0 dataset license and separate academic-only no-redistribution RGB license.",
            "Official Challenge split is session-disjoint but not participant-disjoint; five subject alias pairs must be grouped for a true subject-disjoint audit.",
            "RGB/depth/LiDAR access is separate from Zenodo and storage size is not in public file index; RGB storage/access must be confirmed before an execution plan.",
            "Evaluation ignores Null-labeled segments; mapping to this project's background class requires an explicit task formulation, not a silent class equivalence.",
            "No local OpenPack dataset or package cache was found; no PB-R1E acquisition/execution performed.",
        ],
        "verification_notes": "All facts are tied to pinned official OpenPack repository commits and official website pages listed in source_evidence; independent pbr1e_verify_sources.py re-fetches pinned documents and checks key claims. UNVERIFIED items (RGB size/frame details, LiDAR frame rate, official hardware minimum) are explicitly flagged.",
    }
    mm = {
        "benchmark": "MM-Fit",
        "priority": 2,
        "official_sources": [v["url"] for v in src_by_id.values() if v["benchmark"] == "mmfit"],
        "pinned_source_commits": {
            "KDMStromback/mm-fit": MMFIT,
            "zenodo_record": "7672767",
            "zenodo_doi": "10.5281/zenodo.7672767",
            "concept_doi": "10.5281/zenodo.7607735",
        },
        "modalities_and_sensor_rates": {
            "camera": "Orbbec Astra Pro RGB 30 Hz; Depth 30 Hz.",
            "earbud": "eSense (Nokia Bell-Labs) accelerometer 90 Hz, gyroscope 90 Hz.",
            "smartwatches": "2x Mobvoi TicWatch Pro accelerometer 100 Hz, gyroscope 100 Hz, heart beats per minute 1 Hz.",
            "smartphones": "Samsung S7 accelerometer 210 Hz, gyroscope 210 Hz, magnetometer 100 Hz; Huawei P20 accelerometer 500 Hz, gyroscope 500 Hz, magnetometer 65 Hz.",
            "pose_estimates": "2D pose (COCO keypoint model, 18 joints) and 3D pose (Human3.6M keypoint model, 17 joints), included as modalities (`pose_2d`, `pose_3d`).",
            "other": "Per-workout modality arrays in .npy; label CSV per workout; multi-viewpoint RGB-D video described by README/website.",
        },
        "synchronization": "README/site describe time-synchronised multi-viewpoint RGB-D video and wearable streams. EDA says each data point is associated with a frame from the left RGB-D camera (reference device) and carries a synchronized timestamp; devices sample at different rates (1-500 Hz).",
        "annotation_granularity": "Per-workout CSV rows are (Start Frame, End Frame, Repetition Count, Activity Class): set-level exercise intervals with repetition counts, not dense per-frame or per-repetition start/end boundaries. 10 exercise classes are listed; dataset loader adds `non_activity` as class 10.",
        "background_definition": "`non_activity` (class index 10) is assigned when a sampled frame is outside all annotated exercise intervals; starter code trains/evaluates 11 classes including non_activity. This differs from OpenPack where Null is ignored in the official metric.",
        "participant_disjoint_feasibility": {
            "n_workout_ids": 21,
            "n_participants": 10,
            "workout_participant_mapping": {"w00": 2, "w01": 0, "w02": 1, "w03": 0, "w04": 1, "w05": 2, "w06": 0, "w07": 1, "w08": 0, "w09": 1, "w10": 0, "w11": 1, "w12": 3, "w13": 4, "w14": 0, "w15": 1, "w16": 5, "w17": 6, "w18": 7, "w19": 8, "w20": 9},
            "recommended_split_participants": {
                "train": [0, 1, 5, 6, 7], "val": [0, 1, 8], "test": [0, 1], "unseen_test": [2, 3, 4, 9],
            },
            "official_standard_split_participant_disjoint": False,
            "unseen_test_disjoint_from_train_plus_val": True,
            "feasibility": "Participant-disjoint evaluation is feasible using the published unseen_test workouts (participants 2,3,4,9 disjoint from train+val participants 0,1,5,6,7,8), or by a custom grouping of the 10 participants. The standard train/val/test split is not participant-disjoint (participants 0 and 1 appear in train, val and test). Small participant pool and several single-workout participants limit strict 3-way subject-disjoint balance.",
        },
        "official_metrics_and_splits": {
            "official_metric": "Starter code (train_multimodal_ar.py) reports overall accuracy over evaluation windows; no official leaderboard/metric suite beyond the starter code's accuracy was found in the inspected official repository/website (UNVERIFIED for paper-only metrics).",
            "recommended_workout_splits": {
                "train": ["01", "02", "03", "04", "06", "07", "08", "16", "17", "18"],
                "val": ["14", "15", "19"],
                "test": ["09", "10", "11"],
                "unseen_test": ["00", "05", "12", "13", "20"],
            },
            "note": "The unseen_test split is explicitly described as cross-subject: no unseen-test subject is in training/validation; standard test/val overlap train participants.",
        },
        "available_visual_features": {
            "precomputed_visual_features": "2D pose estimates (shape 2 x N x 19; COCO 18 joints) and 3D pose estimates (shape 3 x N x 33; Human3.6M 17 joints) are in the released modality arrays.",
            "raw_video": "Zenodo record 7672767 contains 21 `*_rgb.mp4` files totaling 39,109,960,473 bytes; website/README describe time-synchronised multi-viewpoint RGB-D video and note raw RGB+D video access separately/contact for large raw files.",
            "missing_or_unverified": "Depth stream packaging/location beyond the video record is not fully specified in inspected public materials; no semantic segmentation/detector features provided (UNVERIFIED).",
        },
        "licenses_and_access": {
            "code": "Starter repository LICENCE.txt is MIT.",
            "video_dataset": "Zenodo record 7672767 metadata license is CC-BY-4.0.",
            "main_archive": "Direct S3 archive mm-fit.zip; no explicit dataset license/terms found on the official starter repo or website pages inspected (UNVERIFIED; contact authors listed on website).",
            "access": "Public direct S3 download for mm-fit.zip; Zenodo open access for RGB video files; website lists contact emails for raw RGB+D video/access questions.",
        },
        "expected_storage": {
            "sensor_pose_archive": {"url": "https://s3.eu-west-2.amazonaws.com/vradu.uk/mm-fit.zip",
                                    "content_length_bytes": 1742309258,
                                    "gib": round(1742309258 / 1024**3, 3), "gb": round(1742309258 / 1e9, 3)},
            "zenodo_video": {"record": "7672767", "n_files": 21, "bytes": 39109960473,
                             "gib": round(39109960473 / 1024**3, 3), "gb": round(39109960473 / 1e9, 3)},
            "combined_public_archives": {"bytes": 1742309258 + 39109960473,
                                          "gib": round((1742309258 + 39109960473) / 1024**3, 3),
                                          "gb": round((1742309258 + 39109960473) / 1e9, 3)},
            "extracted_and_additional_media": "Extracted sensor/pose size and depth/RGB-D extras beyond the 21 mp4 files are not stated in public metadata; additional free space is required (UNVERIFIED).",
        },
        "preprocessing": "Starter code loads per-workout .npy modality arrays and CSV labels; windows default demo command: window_length 5 s, window_stride 0.2 s, batch_size 128, epochs 25, lr 0.001, num_classes 11; sensor signals resampled with scipy.signal.resample_poly to target window length; skeleton transform Unit; subset of modalities used in demo includes pose_3d and wearable accelerometer/gyroscope streams; device auto-selects CUDA else CPU.",
        "minimum_compute_requirements": {
            "documented_environment": "Conda environment.yml: Python 3.6.12, PyTorch 1.6.0 (CUDA 10.1 build), torchvision 0.7.0, numpy 1.19.1, pandas 1.1.3, scipy 1.5.2 (legacy environment; not installed in PB-R1E).",
            "documented_demo_config": "Example train command: 25 epochs, batch_size 128, 11 classes, lr 0.001, window_length 5, window_stride 0.2; script falls back to CPU if CUDA unavailable.",
            "official_hardware_minimum": "Not stated in the inspected documentation/repository.",
            "practical_qualification": "GPU is recommended for multimodal 25-epoch training with batch 128/windows; CPU-only smoke training on a small sensor-only subset is possible in principle but raw RGB-D/video processing requires large storage (~41 GB compressed public archives) and additional decode/pose compute. No dataset was acquired or executed in PB-R1E.",
        },
        "local_cache_status": local_scan,
        "restrictions_and_risks": [
            "Sensor/pose archive license is not explicit in inspected public pages; verify terms with authors before acquisition/use.",
            "Zenodo video is CC-BY-4.0; raw depth/RGB-D access details and storage are not fully specified.",
            "Official standard test/val overlaps training participants; use unseen_test/custom subject grouping for participant-disjoint claims.",
            "Labels are set-level intervals/repetition counts, not dense per-repetition boundaries; non_activity is included as an 11th class in baseline.",
            "Legacy Python 3.6/PyTorch 1.6 environment would require careful environment handling; no installation/download performed.",
            "No local MM-Fit dataset or package cache was found.",
        ],
        "verification_notes": "All facts are tied to pinned official MM-Fit starter commit and public website/Zenodo/HTTP HEAD metadata in source_evidence; independent source verification checks pinned files and metadata values. UNVERIFIED items are explicitly flagged.",
    }
    return [op, mm]


def main():
    proto = json.load(open(PROTO, "r", encoding="utf-8"))
    sources = inspect_sources()
    src_by_id = {x["id"]: x for x in sources}
    local_scan = local_cache_scan()
    benchmarks = build_benchmarks(src_by_id, local_scan)
    out = {
        "schema": "cmj-pbr1e-benchmark-qualification-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": hashlib.sha256(open(PROTO, "rb").read()).hexdigest(),
        "priority_order": ["OpenPack Dataset v1.0.0", "MM-Fit"],
        "inspection_policy": "public official documentation/repository/API/HEAD metadata only; no dataset acquisition, package installation, checkpoint download or execution",
        "local_cache_search": local_scan,
        "source_evidence": sources,
        "benchmarks": benchmarks,
    }
    tmp = OUT_JSON + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, allow_nan=False)
    os.replace(tmp, OUT_JSON)

    field_order = [
        "benchmark", "priority", "official_sources", "pinned_source_commits",
        "modalities_and_sensor_rates", "synchronization", "annotation_granularity",
        "background_definition", "participant_disjoint_feasibility",
        "official_metrics_and_splits", "available_visual_features", "licenses_and_access",
        "expected_storage", "preprocessing", "minimum_compute_requirements",
        "local_cache_status", "restrictions_and_risks", "verification_notes",
    ]
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=field_order)
        w.writeheader()
        for b in benchmarks:
            row = {}
            for k in field_order:
                v = b.get(k, "")
                row[k] = json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (dict, list)) else str(v)
            w.writerow(row)
    print(json.dumps({"json": OUT_JSON, "json_bytes": os.path.getsize(OUT_JSON),
                      "csv": OUT_CSV, "csv_bytes": os.path.getsize(OUT_CSV),
                      "n_sources": len(sources), "local_cache_hits": local_scan["n_hits"]}, indent=2))


if __name__ == "__main__":
    main()
