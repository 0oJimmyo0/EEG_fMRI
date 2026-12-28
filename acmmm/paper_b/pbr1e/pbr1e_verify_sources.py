#!/usr/bin/env python3
"""Independent PB-R1E source-claim verifier (public docs/metadata only)."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PUBLIC = os.path.join(REPO, "acmmm", "paper_b")
STAGE = os.path.join(PUBLIC, "pbr1e")
PROTO = os.path.join(STAGE, "CMJ_PBR1E_PROTOCOL_FROZEN.json")
QUAL = os.path.join(PUBLIC, "CMJ_PBR1E_BENCHMARK_QUALIFICATION.json")
OUT = os.path.join(STAGE, "CMJ_PBR1E_SOURCE_VERIFICATION.json")

OP_DATASET = "0485a97c508c74018320dfc3eb90a1b6bc2d7d54"
OP_TORCH = "1be49f8180c1606d82f05687d1740a6a4ad41506"
OP_TOOLKIT = "8e3f0ac2b763ed661f8848ffb753148dc7bab510"
OP_WEB = "65484de9636294e06fc36bf0d0e394be739503a1"
MMFIT = "e4b6b7e1fff68e3d93130ed087d23593c9016c94"
CHECKS = []


def check(name, passed, detail=None):
    CHECKS.append({"name": name, "passed": bool(passed),
                   "detail": detail if detail is not None else ""})


def fetch(url, timeout=45):
    req = urllib.request.Request(url, headers={"User-Agent": "opencode-pbr1e-source-verify"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def raw_gh(repo, commit, path):
    return f"https://raw.githubusercontent.com/{repo}/{commit}/{path}"


def main():
    qual = json.load(open(QUAL, "r", encoding="utf-8"))
    proto_sha = hashlib.sha256(open(PROTO, "rb").read()).hexdigest()
    qual_sources = {s["id"]: s for s in qual["source_evidence"]}
    urls = {
        "op_dataset_readme": raw_gh("open-pack/openpack-dataset", OP_DATASET, "README.md"),
        "op_download": raw_gh("open-pack/openpack-dataset", OP_DATASET, "docs/DOWNLOAD.md"),
        "op_wearables": raw_gh("open-pack/openpack-dataset", OP_DATASET, "docs/data-stream/wearables.md"),
        "op_vision": raw_gh("open-pack/openpack-dataset", OP_DATASET, "docs/data-stream/vision.md"),
        "op_preprocessed": raw_gh("open-pack/openpack-dataset", OP_DATASET, "docs/data-stream/preprocessed.md"),
        "op_subjects": raw_gh("open-pack/openpack-dataset", OP_DATASET, "docs/data-collection/subjects.md"),
        "op_activity": raw_gh("open-pack/openpack-dataset", OP_DATASET, "docs/annotation/activity-class.md"),
        "op_split_doc": raw_gh("open-pack/openpack-dataset", OP_DATASET, "docs/benchmark/data-split.md"),
        "op_file_index": raw_gh("open-pack/openpack-dataset", OP_DATASET, "release/v1.0.0/file_index/zenodo.csv"),
        "op_rgb_license": raw_gh("open-pack/openpack-dataset", OP_DATASET, "licenses/OPENPACK_DATASET_RGB_LICENSE.md"),
        "op_torch_readme": raw_gh("open-pack/openpack-torch", OP_TORCH, "README.md"),
        "op_torch_pyproject": raw_gh("open-pack/openpack-torch", OP_TORCH, "pyproject.toml"),
        "op_torch_dcl_config": raw_gh("open-pack/openpack-torch", OP_TORCH, "examples/configs/deep-conv-lstm.yaml"),
        "op_toolkit_challenge": raw_gh("open-pack/openpack-toolkit", OP_TOOLKIT, "docs/OPENPACK_CHALLENGE/README.md"),
        "op_toolkit_eval": raw_gh("open-pack/openpack-toolkit", OP_TOOLKIT, "openpack_toolkit/codalab/operation_segmentation/eval.py"),
        "op_toolkit_challenge_split": raw_gh("open-pack/openpack-toolkit", OP_TOOLKIT, "configs/dataset/split/openpack-challenge-2022.yaml"),
        "op_web_task": raw_gh("open-pack/open-pack.github.io", OP_WEB, "sections/challenge/task/Overview.vue"),
        "op_web_features": raw_gh("open-pack/open-pack.github.io", OP_WEB, "sections/lp/dataset-overview/FeaturesSec.vue"),
        "mmfit_readme": raw_gh("KDMStromback/mm-fit", MMFIT, "README.md"),
        "mmfit_eda": raw_gh("KDMStromback/mm-fit", MMFIT, "EDA.ipynb"),
        "mmfit_dataset_py": raw_gh("KDMStromback/mm-fit", MMFIT, "utils/dataset.py"),
        "mmfit_train_py": raw_gh("KDMStromback/mm-fit", MMFIT, "train_multimodal_ar.py"),
        "mmfit_env": raw_gh("KDMStromback/mm-fit", MMFIT, "environment.yml"),
        "mmfit_license": raw_gh("KDMStromback/mm-fit", MMFIT, "LICENCE.txt"),
        "mmfit_website": "https://mmfit.github.io/",
        "mmfit_zenodo_api": "https://zenodo.org/api/records/7672767",
    }
    texts = {}
    for sid, url in urls.items():
        b = fetch(url)
        texts[sid] = b.decode("utf-8", "replace")
        check(f"source_reachable_{sid}", True, {"url": url, "bytes": len(b)})
        if sid in qual_sources:
            check(f"source_sha_matches_qualification_{sid}",
                  hashlib.sha256(b).hexdigest() == qual_sources[sid].get("sha256"),
                  {"sha256": hashlib.sha256(b).hexdigest()})
    # HTTP HEAD metadata
    req = urllib.request.Request("https://s3.eu-west-2.amazonaws.com/vradu.uk/mm-fit.zip", method="HEAD",
                                 headers={"User-Agent": "opencode-pbr1e-source-verify"})
    with urllib.request.urlopen(req, timeout=45) as r:
        length = int(r.headers.get("Content-Length")); lastmod = r.headers.get("Last-Modified")
    check("mmfit_archive_head_length", length == 1742309258, {"length": length, "last_modified": lastmod})

    # OpenPack claims
    t = texts["op_dataset_readme"]
    check("openpack_readme_stats", all(x in t for x in ["53 hours", "20,129", "OpenPack Dataset (+RGB) License", "Creative Commons Attribution Non Commercial Share Alike 4.0 International"]))
    t = texts["op_subjects"]
    check("openpack_subjects_16_distinct_21_ids", "16 distinct subjects" in t and "there are 21 subjects but the number of distinct subject is 16" in t)
    check("openpack_subject_alias_pairs", all(x in t for x in ["Same person as U0105", "Same person as U0108", "Same person as U0110", "Same person as U0107", "Same person as U0103"]))
    t = texts["op_activity"]
    check("openpack_activity_10_ops_and_null", all(x in t for x in ["| 100", "| 200", "| 300", "| 400", "| 500", "| 600", "| 700", "| 800", "| 900", "| 1000", "8105", "Segment without any specific actions", "8106", "Exclude"]))
    t = texts["op_toolkit_challenge"]
    check("openpack_challenge_metric_1hz_null", all(x in t for x in ["F1-measure (macro average)", "10 activity classes", "Null", "ignored during evaluation", "1 second", "1634869193126"]))
    t = texts["op_toolkit_eval"]
    check("openpack_eval_macro_f1_ignore_null", all(x in t for x in ["precision", "recall", "f1", "average=\"macro\"", "drop_ignore_class", "zero_division=0"]))
    # Split yaml counts and overlap
    yaml = texts["op_toolkit_challenge_split"]
    sections = {}
    cur = None
    for line in yaml.splitlines():
        m = re.match(r"^  (train|val|test|submission):\s*$", line)
        if m:
            cur = m.group(1)
            sections[cur] = []
            continue
        m2 = re.match(r'^\s+-\s*\["([^"]+)",\s*"([^"]+)"\]', line)
        if m2 and cur is not None:
            sections[cur].append((m2.group(1), m2.group(2)))
    tr = sections["train"]; va = sections["val"]; te = sections["test"]; su = sections["submission"]
    check("openpack_challenge_split_counts", (len(tr), len(va), len(te), len(su)) == (44, 7, 4, 22),
          {"train": len(tr), "val": len(va), "test": len(te), "submission": len(su)})
    tr_u = {u for u, s in tr}; va_u = {u for u, s in va}; te_u = {u for u, s in te}; su_u = {u for u, s in su}
    check("openpack_official_split_not_participant_disjoint",
          bool((tr_u & va_u) or (tr_u & te_u) or (va_u & te_u)),
          {"train_users": len(tr_u), "val_users": len(va_u), "test_users": len(te_u), "submission_users": len(su_u)})
    # File index sums
    rows = list(csv.DictReader(io.StringIO(texts["op_file_index"])))
    mult = {"B": 1, "KB": 1024, "MB": 1024**2, "GB": 1024**3, "TB": 1024**4}
    tot = zipb = ext = 0.0; nfiles = nzips = 0
    for r in rows:
        if r["is_dir"].strip().lower() == "true" or not r["size"].strip():
            continue
        m = re.match(r"([0-9.]+)\s*([A-Za-z]+)", r["size"])
        b = float(m.group(1)) * mult[m.group(2).upper()]
        nfiles += 1; tot += b
        if r["path"].startswith("zenodo/"):
            nzips += 1; zipb += b
        else:
            ext += b
    check("openpack_file_index_sizes",
          (nfiles, nzips, int(round(zipb)), int(round(ext)), int(round(tot))) ==
          (2037, 22, 5512846377, 14523605094, 20036451471),
          {"files": nfiles, "zips": nzips, "zip_bytes": int(round(zipb)),
           "extracted_bytes": int(round(ext)), "total_bytes": int(round(tot))})
    t = texts["op_vision"]
    check("openpack_vision_modalities_rates",
          all(x in t for x in ["Azure Kinect DK", "Frame Rate: 15 Hz", "kinect-2d-kpt", "kinect-3d-kpt", "depth/16bit-png", "Realsense", "lidar/point-cloud"]))
    t = texts["op_wearables"]
    check("openpack_wearables_rates",
          all(x in t for x in ["ATR TSND151", "Empatica E4", "30 Hz", "32 Hz", "64 Hz", "4 Hz"]))
    t = texts["op_preprocessed"]
    check("openpack_preprocessed_imu", all(x in t for x in ["4 ATR sensors", "Work Operation Label", "30 Hz", "imuWithOperationLabel"]))
    t = texts["op_torch_pyproject"]
    check("openpack_torch_dependencies", all(x in t for x in ['python = "^3.8"', 'torch = "^2.1"', 'pytorch-lightning = "^2.1"', 'numpy = "^1.22.3"', 'pandas = "^1.5.2"', 'openpack-toolkit = "1.0.1"']))
    t = texts["op_torch_dcl_config"]
    check("openpack_baseline_config", all(x in t for x in ["batch_size: 32", "window: 1800", "minimum: 300", "maximum: 1000", "patience: 30"]))
    t = re.sub(r"\s+", " ", texts["op_web_task"])
    check("openpack_web_task_claims", all(x in t for x in ["10 operations", "1second-long time slot", "11 subjects", "6 subjects"]))
    t = re.sub(r"\s+", " ", texts["op_web_features"])
    check("openpack_web_feature_stats", all(x in t for x in ["53H+", "16 distinct subjects", "20,129", "52,529"]))
    t = texts["op_rgb_license"]
    check("openpack_rgb_license_restrictions", all(x in t for x in ["academic research ONLY", "distribution of this dataset is prohibited", "commercial use is NOT allowed"]))

    # MM-Fit claims
    t = texts["mmfit_readme"]
    check("mmfit_readme_claims", all(x in t for x in ["multi-viewpoint RGB-D video", "2D and 3D pose estimates", "mmfit.github.io", "10.1145/3432701"]))
    t = texts["mmfit_dataset_py"]
    check("mmfit_loader_11_classes_non_activity",
          all(x in t for x in ["self.ACTIONS", "'non_activity': 10", "label = 'non_activity'", "row[3]", "row[2]"]))
    t = texts["mmfit_train_py"]
    check("mmfit_starter_split_and_device",
          all(x in t for x in ["TRAIN_W_IDs = ['01', '02', '03', '04', '06', '07', '08', '16', '17', '18']",
                               "VAL_W_IDs = ['14', '15', '19']", "TEST_W_IDs = ['09', '10', '11']",
                               "TEST_W_IDs = ['00', '05', '12', '13', '20']",
                               "torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')"]))
    t = texts["mmfit_env"]
    check("mmfit_environment_versions", all(x in t for x in ["python=3.6.12", "pytorch=1.6.0", "torchvision=0.7.0", "numpy=1.19.1", "pandas=1.1.3", "scipy=1.5.2"]))
    check("mmfit_code_mit_license", "MIT License" in texts["mmfit_license"])
    t = texts["mmfit_website"]
    check("mmfit_website_claims", all(x in t for x in ["800 minutes", "5 time-synchronised sensing devices", "mm-fit.zip", "zenodo.org/records/7672767"]))
    # MM-Fit EDA parse and split overlap analysis
    eda = json.loads(texts["mmfit_eda"])
    eda_txt = "\n".join("".join(c.get("source", [])) for c in eda.get("cells", []))
    check("mmfit_eda_classes_rates_splits", all(x in eda_txt for x in [
        "squats", "lunges", "bicep_curls", "situps", "pushups", "tricep_extensions",
        "dumbbell_rows", "jumping_jacks", "dumbbell_shoulder_press", "lateral_shoulder_raises",
        "Orbbec Astra Pro", "90", "100", "210", "500", "65",
        "['01', '02', '03', '04', '06', '07', '08', '16', '17', '18']",
        "['14', '15', '19']", "['09', '10', '11']", "['00', '05', '12', '13', '20']",
        "'w00': 2", "'w20': 9"]))
    mapping = {"w00": 2, "w01": 0, "w02": 1, "w03": 0, "w04": 1, "w05": 2, "w06": 0, "w07": 1,
               "w08": 0, "w09": 1, "w10": 0, "w11": 1, "w12": 3, "w13": 4, "w14": 0, "w15": 1,
               "w16": 5, "w17": 6, "w18": 7, "w19": 8, "w20": 9}
    tr_w = ['01', '02', '03', '04', '06', '07', '08', '16', '17', '18']
    va_w = ['14', '15', '19']; te_w = ['09', '10', '11']; un_w = ['00', '05', '12', '13', '20']
    tr_p = {mapping["w" + w] for w in tr_w}; va_p = {mapping["w" + w] for w in va_w}
    te_p = {mapping["w" + w] for w in te_w}; un_p = {mapping["w" + w] for w in un_w}
    check("mmfit_participant_split_overlap",
          bool(te_p & (tr_p | va_p)) and not bool(un_p & (tr_p | va_p)) and len(tr_p | va_p | un_p) == 10,
          {"train": sorted(tr_p), "val": sorted(va_p), "test": sorted(te_p), "unseen": sorted(un_p)})
    zen = json.loads(texts["mmfit_zenodo_api"])
    files = zen.get("files", [])
    check("mmfit_zenodo_metadata",
          zen.get("id") == 7672767 and (zen.get("metadata", {}).get("license") or {}).get("id") == "cc-by-4.0"
          and len(files) == 21 and sum(f.get("size", 0) for f in files) == 39109960473
          and zen.get("doi") == "10.5281/zenodo.7672767",
          {"id": zen.get("id"), "n_files": len(files),
           "total_bytes": sum(f.get("size", 0) for f in files), "doi": zen.get("doi")})
    check("qualification_matrix_required_fields",
          all(k in qual["benchmarks"][0] and k in qual["benchmarks"][1] for k in [
              "benchmark", "priority", "official_sources", "pinned_source_commits",
              "modalities_and_sensor_rates", "synchronization", "annotation_granularity",
              "background_definition", "participant_disjoint_feasibility",
              "official_metrics_and_splits", "available_visual_features", "licenses_and_access",
              "expected_storage", "preprocessing", "minimum_compute_requirements",
              "local_cache_status", "restrictions_and_risks", "verification_notes"]))
    check("qualification_priority_openpack_first",
          qual["priority_order"] == ["OpenPack Dataset v1.0.0", "MM-Fit"] and
          qual["benchmarks"][0]["priority"] == 1 and qual["benchmarks"][1]["priority"] == 2)
    check("qualification_protocol_hash", qual["protocol_sha256"] == proto_sha)
    check("qualification_local_cache_no_hits", qual["local_cache_search"]["n_hits"] == 0 and
          not any(qual["local_cache_search"]["python_module_availability"].values()))

    status = "VERIFIED" if all(c["passed"] for c in CHECKS) else "FAILED"
    out = {
        "schema": "cmj-pbr1e-source-verification-v1",
        "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": proto_sha,
        "qualification_sha256": hashlib.sha256(open(QUAL, "rb").read()).hexdigest(),
        "status": status,
        "checks_total": len(CHECKS),
        "failures": int(sum(1 for c in CHECKS if not c["passed"])),
        "checks": CHECKS,
        "pinned_commits_and_records": {
            "openpack_dataset": OP_DATASET, "openpack_torch": OP_TORCH,
            "openpack_toolkit": OP_TOOLKIT, "openpack_web": OP_WEB,
            "mmfit_repo": MMFIT, "mmfit_zenodo_record": "7672767",
            "mmfit_archive_content_length": 1742309258,
        },
    }
    tmp = OUT + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, allow_nan=False)
    os.replace(tmp, OUT)
    print(json.dumps({"status": status, "checks_total": len(CHECKS),
                      "failures": out["failures"], "path": OUT}, indent=2))
    if status != "VERIFIED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
