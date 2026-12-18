"""TIL-1H H1.2: HAC identity audit and frozen group-disjoint LODO partition manifest.

Reads the verified official HAC splits under the authorized external data root and writes:
- private per-config manifest: acmmm-data/til1h-hac/derived/partition_manifest_v1.json
- public-safe aggregate audit: acmmm-data/til1h-results/hac_partition_audit_v1.json

No raw recordings or private sample manifests are written into Git.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

DEFAULT_ROOT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1h-hac")
PUBLIC_AUDIT_OUT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1h-results/hac_partition_audit_v1.json")
DOMAINS = ("human", "animal", "cartoon")
SPLIT_HASH_SALT = "til1h-hac-partition-v1"
CLASS_NAMES = {
    0: "sleeping",
    1: "watching_tv",
    2: "eating",
    3: "drinking",
    4: "swimming",
    5: "running",
    6: "opening_door",
}
LODO_CONFIGS = {
    "HAC_LODO_AC_TO_HUMAN": {"source_domains": ("animal", "cartoon"), "target_domain": "human"},
    "HAC_LODO_HC_TO_ANIMAL": {"source_domains": ("human", "cartoon"), "target_domain": "animal"},
    "HAC_LODO_HA_TO_CARTOON": {"source_domains": ("human", "animal"), "target_domain": "cartoon"},
}


def raw_source_key(domain: str, sample_id: str) -> str:
    stem = sample_id[:-4] if sample_id.lower().endswith(".mp4") else sample_id
    if domain == "human":
        m = re.match(r"^(.*)_(\d{6})_(\d{6})$", stem)
        return m.group(1) if m else stem
    if domain == "animal":
        m = re.match(r"^(.*)-(\d{3})$", stem)
        return m.group(1) if m else stem
    return stem


def _load_video_hashes(root: Path) -> dict[tuple[str, str], str]:
    p = root / "acquisition/content_hashes_v1.json"
    if not p.exists():
        raise FileNotFoundError(f"Required verified content hash manifest missing: {p}")
    recs = json.loads(p.read_text(encoding="utf-8"))
    out: dict[tuple[str, str], str] = {}
    for rec in recs.values():
        if rec.get("modality") == "videos":
            out[(str(rec["dom"]), str(rec["sample_id"]))] = str(rec["sha256"])
    return out


def _read_rows(root: Path, domain: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for split in ("train", "test"):
        p = root / "HAC_Splits" / f"HAC_{split}_only_{domain}.csv"
        with open(p, newline="", encoding="utf-8") as f:
            for raw_name, raw_label in csv.reader(f):
                rows.append({
                    "raw_filename": raw_name,
                    "label": int(raw_label),
                    "official_split": split,
                    "domain": domain,
                })
    return rows


def _assign_groups(domain: str, rows: list[dict[str, Any]], video_hashes: dict[tuple[str, str], str]) -> tuple[dict[str, str], dict[str, Any]]:
    n = len(rows)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    first_seen: dict[tuple[str, str], int] = {}
    raw_keys = []
    hashes = []
    for i, r in enumerate(rows):
        rk = raw_source_key(domain, r["raw_filename"])
        vh = video_hashes.get((domain, r["raw_filename"]))
        if vh is None:
            raise ValueError(f"Missing video hash for {domain}/{r['raw_filename']}")
        raw_keys.append(rk)
        hashes.append(vh)
        for k in (("rk", rk), ("vh", vh)):
            if k in first_seen:
                union(i, first_seen[k])
            else:
                first_seen[k] = i
    comps: dict[int, list[int]] = collections.defaultdict(list)
    for i in range(n):
        comps[find(i)].append(i)
    assignment: dict[str, str] = {}
    video_dup_clusters = collections.defaultdict(list)
    for root_i, idxs in comps.items():
        keys = sorted(raw_keys[i] for i in idxs)
        gid = f"HAC::{domain}::{keys[0]}"
        for i in idxs:
            sid = rows[i]["raw_filename"]
            if sid in assignment and assignment[sid] != gid:
                raise ValueError(f"Conflicting group assignment for duplicate sample id within {domain}: {sid}")
            assignment[sid] = gid
            video_dup_clusters[hashes[i]].append(sid)
    # Report exact video-content duplicate links only where >1 raw source key merged
    merged_links = []
    for hx, sids in video_dup_clusters.items():
        if len(sids) > 1:
            rks = sorted({raw_source_key(domain, s) for s in sids})
            if len(rks) > 1:
                merged_links.append({
                    "video_sha256": hx,
                    "n_samples": len(sids),
                    "raw_source_keys": rks,
                    "same_group_id": len({assignment[s] for s in sids}) == 1,
                })
    unique_row_keys = [(r["official_split"], r["raw_filename"]) for r in rows]
    group_keys: dict[str, set[tuple[str, str]]] = collections.defaultdict(set)
    for (split, fn), r in zip(unique_row_keys, rows):
        group_keys[assignment[fn]].add((split, fn))
    info = {
        "domain": domain,
        "n_rows": n,
        "n_groups": len({assignment[r["raw_filename"]] for r in rows}),
        "n_multi_clip_groups": sum(1 for vals in group_keys.values() if len(vals) > 1),
        "n_mixed_label_groups": sum(
            1
            for g in {assignment[r["raw_filename"]] for r in rows}
            if len({r["label"] for r in rows if assignment[r["raw_filename"]] == g}) > 1
        ),
        "exact_video_duplicate_merged_links": merged_links,
    }
    return assignment, info


def _split_source_domain_groups(clean_train_groups: list[str]) -> tuple[set[str], set[str]]:
    if len(clean_train_groups) < 2:
        raise ValueError("Need at least 2 source-train groups for a 70/30 split")
    ranked = sorted(
        clean_train_groups,
        key=lambda g: (hashlib.sha256(f"{SPLIT_HASH_SALT}::{g}".encode("utf-8")).hexdigest(), g),
    )
    n_train = int(len(ranked) * 0.70)
    n_train = min(max(n_train, 1), len(ranked) - 1)
    return set(ranked[:n_train]), set(ranked[n_train:])


def build_partition(root: Path = DEFAULT_ROOT) -> tuple[dict[str, Any], dict[str, Any]]:
    splits_dir = root / "HAC_Splits"
    video_hashes = _load_video_hashes(root)

    rows_by_domain: dict[str, list[dict[str, Any]]] = {}
    group_assign_by_domain: dict[str, dict[str, str]] = {}
    group_info: dict[str, Any] = {}
    for domain in DOMAINS:
        rows = _read_rows(root, domain)
        # Note: human sample_ids repeat across official train/test; duplicate check is per split, not across official splits.
        for split in ("train", "test"):
            ids = [r["raw_filename"] for r in rows if r["official_split"] == split]
            if len(ids) != len(set(ids)):
                raise ValueError(f"Duplicate sample_id within official {domain}/{split}")
        assignment, info = _assign_groups(domain, rows, video_hashes)
        rows_by_domain[domain] = rows
        group_assign_by_domain[domain] = assignment
        # Verify class-name mapping on filename-prefixed cartoon/animal examples
        group_info[domain] = info

    class_map_checks = []
    for domain in ("animal", "cartoon"):
        for r in rows_by_domain[domain]:
            stem = r["raw_filename"][:-4]
            m = re.match(r"^(sleeping|watching|eating|drinking|swimming|running|door_opening)_\d+$", stem)
            if m:
                prefix_map = {
                    "sleeping": 0, "watching": 1, "eating": 2, "drinking": 3,
                    "swimming": 4, "running": 5, "door_opening": 6,
                }
                if prefix_map[m.group(1)] != r["label"]:
                    raise ValueError(f"Class mapping mismatch {domain}/{r['raw_filename']} label {r['label']}")
                class_map_checks.append(r["raw_filename"])
    if not class_map_checks:
        raise ValueError("No filename class-prefix mapping checks found")

    # Modality availability
    for domain in DOMAINS:
        for r in rows_by_domain[domain]:
            name = r["raw_filename"]
            v = splits_dir / domain / "videos" / name
            a = splits_dir / domain / "audio" / (name[:-4] + ".wav")
            if not v.exists() or v.stat().st_size <= 0:
                raise FileNotFoundError(f"Missing/empty video {v}")
            if not a.exists() or a.stat().st_size <= 0:
                raise FileNotFoundError(f"Missing/empty audio {a}")

    domain_split_stats = {}
    for domain in DOMAINS:
        rows = rows_by_domain[domain]
        assignment = group_assign_by_domain[domain]
        train_rows = [r for r in rows if r["official_split"] == "train"]
        test_rows = [r for r in rows if r["official_split"] == "test"]
        train_groups = {assignment[r["raw_filename"]] for r in train_rows}
        test_groups = {assignment[r["raw_filename"]] for r in test_rows}
        overlap = train_groups & test_groups
        clean_train = [r for r in train_rows if assignment[r["raw_filename"]] not in overlap]
        clean_train_groups = sorted({assignment[r["raw_filename"]] for r in clean_train})
        src_train_g, src_sel_g = _split_source_domain_groups(clean_train_groups)
        src_train_rows = [r for r in clean_train if assignment[r["raw_filename"]] in src_train_g]
        src_sel_rows = [r for r in clean_train if assignment[r["raw_filename"]] in src_sel_g]
        domain_split_stats[domain] = {
            "n_official_train_rows": len(train_rows),
            "n_official_test_rows": len(test_rows),
            "n_official_train_groups": len(train_groups),
            "n_official_test_groups": len(test_groups),
            "n_group_overlap_between_official_train_and_test": len(overlap),
            "n_official_train_rows_excluded_due_to_test_group_overlap": len(train_rows) - len(clean_train),
            "n_official_test_rows_reserved_for_source_assess": len(test_rows),
            "source_split": {
                "n_source_train_groups": len(src_train_g),
                "n_source_train_rows": len(src_train_rows),
                "n_source_select_groups": len(src_sel_g),
                "n_source_select_rows": len(src_sel_rows),
                "source_train_label_counts": dict(sorted(collections.Counter(r["label"] for r in src_train_rows).items())),
                "source_select_label_counts": dict(sorted(collections.Counter(r["label"] for r in src_sel_rows).items())),
                "source_assess_label_counts": dict(sorted(collections.Counter(r["label"] for r in test_rows).items())),
            },
            "groups_with_mixed_labels": group_info[domain]["n_mixed_label_groups"],
            "multi_clip_groups": group_info[domain]["n_multi_clip_groups"],
            "exact_video_duplicate_merged_links_count": len(group_info[domain]["exact_video_duplicate_merged_links"]),
        }
        for split_rows, label in ((src_train_rows, "train"), (src_sel_rows, "select"), (test_rows, "assess")):
            if len({r["label"] for r in split_rows}) != len(CLASS_NAMES):
                raise ValueError(f"{domain} source {label} missing classes")

    configs_private: dict[str, Any] = {}
    configs_public: dict[str, Any] = {}
    for cid, cfg in LODO_CONFIGS.items():
        records: list[dict[str, Any]] = []
        excluded: list[dict[str, Any]] = []
        role_counts = collections.Counter()
        role_groups = collections.defaultdict(set)
        role_domain_counts = collections.defaultdict(collections.Counter)
        role_label_counts = collections.defaultdict(collections.Counter)
        for domain in cfg["source_domains"]:
            rows = rows_by_domain[domain]
            assignment = group_assign_by_domain[domain]
            test_groups = {assignment[r["raw_filename"]] for r in rows if r["official_split"] == "test"}
            train_rows = [r for r in rows if r["official_split"] == "train"]
            overlap = {assignment[r["raw_filename"]] for r in train_rows} & test_groups
            clean_train = [r for r in train_rows if assignment[r["raw_filename"]] not in overlap]
            clean_groups = sorted({assignment[r["raw_filename"]] for r in clean_train})
            src_train_g, src_sel_g = _split_source_domain_groups(clean_groups)
            for r in train_rows:
                gid = assignment[r["raw_filename"]]
                if gid in overlap:
                    excluded.append({
                        "domain": domain,
                        "raw_filename": r["raw_filename"],
                        "official_split": "train",
                        "group_id": gid,
                        "reason": "source_official_train_group_overlaps_official_test_source_assess",
                    })
            for r in rows:
                gid = assignment[r["raw_filename"]]
                if r["official_split"] == "test":
                    role = "source_assess"
                else:
                    if gid in overlap:
                        continue
                    role = "source_train" if gid in src_train_g else "source_select"
                sid = f"HAC::{domain}::{r['raw_filename']}"
                rec = {
                    "sample_id": sid,
                    "raw_filename": r["raw_filename"],
                    "domain": domain,
                    "official_split": r["official_split"],
                    "label": r["label"],
                    "group_id": gid,
                    "split_role": role,
                    "video_relpath": f"{domain}/videos/{r['raw_filename']}",
                    "audio_relpath": f"{domain}/audio/{r['raw_filename'][:-4]}.wav",
                }
                records.append(rec)
                role_counts[role] += 1
                role_groups[role].add(gid)
                role_domain_counts[role][domain] += 1
                role_label_counts[role][r["label"]] += 1
        target_dom = cfg["target_domain"]
        target_rows = [r for r in rows_by_domain[target_dom] if r["official_split"] == "test"]
        for r in target_rows:
            gid = group_assign_by_domain[target_dom][r["raw_filename"]]
            sid = f"HAC::{target_dom}::{r['raw_filename']}"
            rec = {
                "sample_id": sid,
                "raw_filename": r["raw_filename"],
                "domain": target_dom,
                "official_split": "test",
                "label": r["label"],
                "group_id": gid,
                "split_role": "target_assess",
                "video_relpath": f"{target_dom}/videos/{r['raw_filename']}",
                "audio_relpath": f"{target_dom}/audio/{r['raw_filename'][:-4]}.wav",
            }
            records.append(rec)
            role_counts["target_assess"] += 1
            role_groups["target_assess"].add(gid)
            role_domain_counts["target_assess"][target_dom] += 1
            role_label_counts["target_assess"][r["label"]] += 1
        # Checks
        sids = [r["sample_id"] for r in records]
        if len(sids) != len(set(sids)):
            raise ValueError(f"Duplicate global sample_id in {cid}")
        roles = sorted(role_groups)
        for i in range(len(roles)):
            for j in range(i + 1, len(roles)):
                ov = role_groups[roles[i]] & role_groups[roles[j]]
                if ov:
                    raise ValueError(f"Group leakage in {cid} between {roles[i]} and {roles[j]}: {len(ov)}")
        # Target official train must not be used
        target_train_used = [
            r for r in records
            if r["domain"] == target_dom and r["official_split"] == "train"
        ]
        if target_train_used:
            raise ValueError(f"Target train used in {cid}: {len(target_train_used)}")
        # Verify every record's modality files exist
        for r in records:
            vp = splits_dir / r["video_relpath"]
            ap = splits_dir / r["audio_relpath"]
            if not vp.exists() or not ap.exists() or vp.stat().st_size <= 0 or ap.stat().st_size <= 0:
                raise FileNotFoundError(f"Missing modality file for {cid} {r['sample_id']}")
        for role in ("source_train", "source_select", "source_assess", "target_assess"):
            if len(role_label_counts[role]) != len(CLASS_NAMES):
                raise ValueError(f"{cid} role {role} missing classes: {role_label_counts[role]}")
        configs_private[cid] = {
            "config_id": cid,
            "source_domains": list(cfg["source_domains"]),
            "target_domain": target_dom,
            "split_hash_salt": SPLIT_HASH_SALT,
            "source_train_fraction_groups": 0.70,
            "records": records,
            "excluded_source_train_group_overlap": excluded,
        }
        configs_public[cid] = {
            "source_domains": list(cfg["source_domains"]),
            "target_domain": target_dom,
            "role_sample_counts": {r: int(role_counts[r]) for r in ("source_train", "source_select", "source_assess", "target_assess")},
            "role_group_counts": {r: len(role_groups[r]) for r in ("source_train", "source_select", "source_assess", "target_assess")},
            "role_domain_sample_counts": {r: dict(role_domain_counts[r]) for r in ("source_train", "source_select", "source_assess", "target_assess")},
            "role_label_counts": {r: dict(sorted(role_label_counts[r].items())) for r in ("source_train", "source_select", "source_assess", "target_assess")},
            "n_excluded_source_train_rows_group_overlap": len(excluded),
            "n_unique_groups_all_roles": len(set().union(*role_groups.values())),
            "role_group_disjoint": True,
            "target_train_used": False,
            "modality_files_verified": True,
            "all_7_classes_present_each_role": True,
        }

    manifest = {
        "schema_version": "til1h_hac_partition_manifest_v1",
        "dataset": "hdong51/Human-Animal-Cartoon",
        "revision": "799cccce4d335a6ff44654ee7d18220802edefb4",
        "datapath_relative_to": "acmmm-data/til1h-hac/HAC_Splits",
        "grouping_rule": "Connected components within domain of raw source-video key (human YouTube prefix before _dddddd_dddddd; animal prefix before -NNN; cartoon/other stem) plus exact identical video-content SHA-256 links; group_id = HAC::{domain}::{lexicographically smallest raw source key in component}.",
        "source_group_split_rule": "For each source domain, exclude official-train rows whose group appears in official-test source_assess; rank remaining unique train groups by SHA-256('til1h-hac-partition-v1::{group_id}') hex then group_id; first floor(0.70*n) groups -> source_train, remainder -> source_select. Official test rows (source_assess) kept complete. Target official test only -> target_assess; target train unused.",
        "class_names": {str(k): v for k, v in CLASS_NAMES.items()},
        "configs": configs_private,
    }
    public_audit = {
        "schema_version": "til1h_hac_partition_audit_v1",
        "dataset": "hdong51/Human-Animal-Cartoon",
        "revision": "799cccce4d335a6ff44654ee7d18220802edefb4",
        "domains": {
            dom: {
                **domain_split_stats[dom],
                "n_groups": group_info[dom]["n_groups"],
                "mixed_label_groups": group_info[dom]["n_mixed_label_groups"],
                "multi_clip_groups": group_info[dom]["n_multi_clip_groups"],
            }
            for dom in DOMAINS
        },
        "class_name_prefix_checks_passed": len(class_map_checks),
        "configs": configs_public,
        "limitations": [
            "Human official train/test share 24 sample IDs/source-video groups; animal shares 3 source-video groups; cartoon shares 1 exact duplicate video-content group. These overlapping official-train rows were explicitly excluded from source train/select (recorded privately), while official test rows were kept complete.",
            "HAC domain test splits rotate between source_assess and target_assess across LODO configurations; this is development qualification, not an untouched final confirmatory benchmark.",
            "Group IDs cluster source-video identifiers and exact duplicate video content; physical recording independence is not guaranteed beyond these clusters (e.g., re-uploads/transcodes or shared degenerate audio tracks were not merged). Do not claim independent recording-level inference beyond documented clusters.",
        ],
    }
    return manifest, public_audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    args = parser.parse_args()
    root = Path(args.root)
    manifest, public_audit = build_partition(root)
    derived = root / "derived"
    derived.mkdir(parents=True, exist_ok=True)
    manifest_path = derived / "partition_manifest_v1.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    PUBLIC_AUDIT_OUT.parent.mkdir(parents=True, exist_ok=True)
    PUBLIC_AUDIT_OUT.write_text(json.dumps(public_audit, indent=2), encoding="utf-8")
    print(json.dumps({
        "private_manifest": str(manifest_path),
        "public_audit": str(PUBLIC_AUDIT_OUT),
        "configs": {
            cid: {
                "role_sample_counts": c["role_sample_counts"],
                "role_group_counts": c["role_group_counts"],
                "excluded_train_rows": c["n_excluded_source_train_rows_group_overlap"],
            }
            for cid, c in public_audit["configs"].items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
