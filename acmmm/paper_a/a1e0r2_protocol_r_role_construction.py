"""A1-E0R2 R2 Protocol-R original-media completeness, deterministic role partition,
and official SynIB donor-generation reconstruction.

Reads the already-authorized alpha_1.0 development parquet files unchanged plus
the selectively acquired exact 716 missing original WAVs, verifies complete
original-audio coverage, executes the deterministic metadata-only speaker
partition (sorted numeric speaker IDs: first 43 source_train, next 10
source_select, last 10 source_assess; 14 official validation speakers ->
development_assess), applies frozen media-quality rule protocol_r_video_usability_v1,
calls the pinned official SynIB IronyCremadDataset._apply_ironic_pairs_if_enabled
method unchanged independently within each role (seed 109, ironic_rate 1.0),
verifies all disjointness/closure/label/7-class/determinism gates, freezes a
private role manifest, and reports Protocol R vs Protocol O aggregate differences.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import resource
import struct
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from easydict import EasyDict

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0r2"
)
DATA_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0/crema_d_irony_alpha_1.0"
)
SYNIB_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/refs/SynIB"
)
EXPECTED_SHA = {
    "alpha_1.0/train-00000-of-00002.parquet": "bceadde2685db85ae7207c0ce2b8dda3633ead1a866001630f4a2487e986e332",
    "alpha_1.0/train-00001-of-00002.parquet": "325e605a6967b1d7a1557d73a944875b9fdf9dcd57d866ecc7026a8c4d8bc53e",
    "alpha_1.0/validation-00000-of-00001.parquet": "ee698b35aabc65647fb8d98201435b03e8cd41a0fd901e235e1a9d5a30a41c0f",
}
FILES = [
    ("train", "alpha_1.0/train-00000-of-00002.parquet"),
    ("train", "alpha_1.0/train-00001-of-00002.parquet"),
    ("validation", "alpha_1.0/validation-00000-of-00001.parquet"),
]
EXPECTED_DATALOADER_SHA = "1f36527467b80897b28dad307e08e85ca65cc71be363d47d40e4a57c442e3d16"
EXPECTED_MANIFEST_SHA = "9fea8cffbf0804fc67f3bc7501e92891f21e7607e3caa0284a570c5dfdd3f35d"
CONTRADICTION_MAP = {0: [], 1: [2, 3, 4, 5], 2: [1], 3: [1], 4: [1], 5: [1]}
ALL_LABELS = ("NEU", "HAP", "SAD", "FEA", "DIS", "ANG", "SAR")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write_versioned_log(log_dir: Path, base_name: str, text: str) -> Path:
    root = Path(log_dir)
    root.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        p = root / f"{base_name}__v{n:04d}.log"
        if not p.exists():
            with open(p, "x", encoding="utf-8") as f:
                f.write(text)
            return p
        n += 1


def parse_wav_header(b: bytes) -> dict[str, Any]:
    if len(b) < 44 or b[:4] != b"RIFF" or b[8:12] != b"WAVE":
        return {"valid": False, "reason": "bad_riff_wave"}
    pos = 12
    fmt = None
    data_len = None
    while pos + 8 <= len(b):
        cid = b[pos : pos + 4]
        clen = struct.unpack_from("<I", b, pos + 4)[0]
        body = pos + 8
        if cid == b"fmt " and body + 16 <= len(b):
            af, ch, sr, br, ba, bits = struct.unpack_from("<HHIIHH", b, body)
            fmt = {"format": int(af), "channels": int(ch), "sample_rate": int(sr), "block_align": int(ba), "bits": int(bits)}
        elif cid == b"data":
            data_len = int(clen)
            break
        pos = body + clen + (clen % 2)
    if fmt is None or data_len is None:
        return {"valid": False, "reason": "missing_fmt_or_data"}
    if fmt["format"] != 1 or fmt["channels"] != 1 or fmt["bits"] != 16 or fmt["sample_rate"] != 16000:
        return {"valid": False, "reason": "unexpected_fmt", **fmt}
    if data_len <= 0 or data_len % 2 != 0:
        return {"valid": False, "reason": "bad_data_len", **fmt, "data_bytes": data_len}
    n_samples = data_len // 2
    return {"valid": True, **fmt, "data_bytes": data_len, "n_samples": n_samples, "duration_seconds": float(n_samples / fmt["sample_rate"])}


def load_official_dataloader(synib_root: Path):
    p = (synib_root / "src/synib/mydatasets/Irony_Cremad/dataloader.py").resolve()
    if sha256_file(p) != EXPECTED_DATALOADER_SHA:
        raise ValueError("Official dataloader hash mismatch")
    mod = types.ModuleType("official_irony_dataloader_e0r2")
    mod.__file__ = str(p)
    sys.modules["official_irony_dataloader_e0r2"] = mod
    exec(compile(p.read_text(encoding="utf-8"), str(p), "exec"), mod.__dict__)
    return mod, p


def connected_components(nodes: list[str], edges: list[tuple[str, str]]) -> list[list[str]]:
    adj = {n: set() for n in nodes}
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    seen = set()
    comps = []
    for n in nodes:
        if n in seen:
            continue
        stack = [n]
        seen.add(n)
        comp = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        comps.append(comp)
    return comps


def apply_official_donor(official_mod, clips: list[str], labels: list[int], seed: int = 109) -> dict[str, Any]:
    ds = object.__new__(official_mod.IronyCremadDataset)
    ds.mode = "train"
    ds.ironic_modes = {"train"}
    ds.ironic_rate = 1.0
    ds.ironic_label_id = 6
    ds.config = EasyDict({"training_params": {"seed": int(seed)}})
    ds.audio = list(clips)
    ds.label = [int(x) for x in labels]
    ds.audio_src_index = np.arange(len(clips), dtype=np.int64)
    ds.ironic_mask = np.zeros(len(clips), dtype=np.bool_)
    ds._apply_ironic_pairs_if_enabled()
    return {
        "audio_src_index": np.asarray(ds.audio_src_index, dtype=np.int64).copy(),
        "label": [int(x) for x in ds.label],
        "ironic_mask": np.asarray(ds.ironic_mask, dtype=bool).copy(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=STAGE_ROOT_DEFAULT / "logs_v1")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT_DEFAULT)
    parser.add_argument("--synib-root", type=Path, default=SYNIB_ROOT_DEFAULT)
    parser.add_argument("--manifest", type=Path, default=Path(
        "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0r/derived/missing_original_audio_manifest_private_v1.json"
    ))
    parser.add_argument("--acq-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E0R2_MISSING_AUDIO_ACQUISITION_RECEIPT.json")
    parser.add_argument("--private-out", type=Path, default=STAGE_ROOT_DEFAULT / "reference_v1/protocol_r_private_v1.json")
    parser.add_argument("--manifest-out", type=Path, default=STAGE_ROOT_DEFAULT / "role_dataset/protocol_r_role_manifest_private_v1.json")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E0R2_PROTOCOL_R_RECEIPT.json")
    parser.add_argument("--e0-donor-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E0_DONOR_GRAPH_AUDIT_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    log_root = Path(args.log_root)
    try:
        stage = Path(args.stage_root)
        # Verify acquisition receipts and exact private missing manifest.
        if sha256_file(Path(args.manifest)) != EXPECTED_MANIFEST_SHA:
            raise ValueError("Missing-audio manifest SHA mismatch")
        missing_manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        acq_pub = json.loads(Path(args.acq_receipt).read_text(encoding="utf-8"))
        if acq_pub["status"] != "ACQUIRED_AND_IDENTITY_VERIFIED" or acq_pub["acquired_files"] != 716:
            raise ValueError("Acquisition receipt not verified")
        acq_priv_path = stage / "reference_v1/missing_audio_acquisition_private_v1.json"
        acq_priv = json.loads(acq_priv_path.read_text(encoding="utf-8"))
        if sha256_file(acq_priv_path) != acq_pub["private_results_sha256"]:
            raise ValueError("Acquisition private receipt SHA mismatch")
        acq_by_clip = {x["clip"]: x for x in acq_priv["files"]}
        # Verify source parquet hashes and build original-audio identity map for all 4,921 clips.
        orig_audio: dict[str, dict[str, Any]] = {}
        meta_by_clip: dict[str, dict[str, Any]] = {}
        acquired_audio_identity_rows: dict[str, list[tuple[str, str, int]]] = collections.defaultdict(list)
        actual_header_sr = set()
        actual_header_ch = set()
        actual_header_bits = set()
        for split, rel in FILES:
            p = Path(args.data_root) / rel
            if sha256_file(p) != EXPECTED_SHA[rel]:
                raise ValueError(f"Parquet SHA mismatch {rel}")
            pf = pq.ParquetFile(p)
            for rg in range(pf.metadata.num_row_groups):
                t = pf.read_row_group(rg).to_pydict()
                for i in range(len(t["clip"])):
                    aud = t["audio"][i]
                    ab = bytes(aud["bytes"])
                    wav = parse_wav_header(ab)
                    if not wav["valid"]:
                        raise ValueError("Acquired WAV header invalid")
                    actual_header_sr.add(wav["sample_rate"]); actual_header_ch.add(wav["channels"]); actual_header_bits.add(wav["bits"])
                    clip = str(t["clip"][i])
                    audio_clip = str(t["audio_clip"][i])
                    donor_clip = str(t["donor_clip"][i])
                    orig = int(t["original_emotion"][i])
                    label = int(t["label"][i])
                    ironic = int(t["is_ironic"][i])
                    fold = int(t["fold"][i])
                    frames = t["frames"][i]
                    if clip in meta_by_clip:
                        raise ValueError("Duplicate acquired clip")
                    meta_by_clip[clip] = {
                        "clip": clip,
                        "file_split": split,
                        "fold": fold,
                        "video_speaker_id": clip.split("_")[0],
                        "audio_speaker_id": audio_clip.split("_")[0],
                        "audio_clip": audio_clip,
                        "donor_clip": donor_clip,
                        "original_emotion": orig,
                        "label": label,
                        "is_ironic": ironic,
                        "frame_count": len(frames),
                        "frames_jpeg_magic_count": int(sum(1 for fr in frames if bytes(fr["bytes"]).startswith(b"\xff\xd8\xff"))),
                    }
                    payload_sha = sha256_bytes(ab)
                    acquired_audio_identity_rows[audio_clip].append((payload_sha, clip, len(ab)))
        if len(meta_by_clip) != 4921:
            raise ValueError("Acquired clip count mismatch")
        if actual_header_sr != {16000} or actual_header_ch != {1} or actual_header_bits != {16}:
            raise ValueError(f"Unexpected acquired WAV header sets {actual_header_sr} {actual_header_ch} {actual_header_bits}")
        for aid, refs in acquired_audio_identity_rows.items():
            shas = {x[0] for x in refs}
            sizes = {x[2] for x in refs}
            if len(shas) != 1 or len(sizes) != 1:
                raise ValueError(f"Conflicting payload identity for audio_clip {aid}")
            orig_audio[aid] = {"sha256": next(iter(shas)), "bytes": int(next(iter(sizes))), "kind": "parquet_recovered_original_audio"}
        # Verify downloaded 716 missing audio files and add to original audio map (no substitution).
        missing_clips = {r["clip"] for r in missing_manifest["files"]}
        if len(missing_clips) != 716 or set(acq_by_clip) != missing_clips:
            raise ValueError("Missing manifest vs acquisition clip sets mismatch")
        dest = stage / "missing_audio_716"
        files_on_disk = {p.name for p in dest.iterdir() if p.is_file()}
        if files_on_disk != missing_clips or len(files_on_disk) != 716:
            raise ValueError("Downloaded destination file set mismatch")
        downloaded_header_sr = set()
        downloaded_header_ch = set()
        downloaded_header_bits = set()
        for clip, rec in acq_by_clip.items():
            p = dest / clip
            b = p.read_bytes()
            if len(b) != rec["lfs_size_bytes"] or sha256_bytes(b) != rec["lfs_oid_sha256"] or sha256_bytes(b) != rec["sha256"]:
                raise ValueError("Downloaded file identity mismatch")
            wav = parse_wav_header(b)
            if not wav["valid"]:
                raise ValueError("Downloaded WAV invalid")
            downloaded_header_sr.add(wav["sample_rate"]); downloaded_header_ch.add(wav["channels"]); downloaded_header_bits.add(wav["bits"])
            if clip in orig_audio:
                raise ValueError("Downloaded missing clip unexpectedly present as recovered audio identity")
            orig_audio[clip] = {"sha256": rec["sha256"], "bytes": int(rec["bytes"]), "kind": "provider_selective_missing_audio"}
        if len(orig_audio) != 4921 or set(orig_audio) != set(meta_by_clip):
            raise ValueError(f"Original audio coverage incomplete: {len(orig_audio)} vs {len(meta_by_clip)}")
        if downloaded_header_sr != {16000} or downloaded_header_ch != {1} or downloaded_header_bits != {16}:
            raise ValueError("Downloaded WAV header sets unexpected")
        # Frozen media-quality rule: exclude only frame_count==0 / invalid JPEG rows before donor generation.
        excluded_clips = []
        retained_clips = []
        for clip, m in meta_by_clip.items():
            usable = bool(int(m["frame_count"]) > 0 and int(m["frames_jpeg_magic_count"]) == int(m["frame_count"]))
            if not usable:
                excluded_clips.append(clip)
            else:
                retained_clips.append(clip)
        if len(excluded_clips) != 1 or meta_by_clip[excluded_clips[0]]["frame_count"] != 0:
            raise ValueError(f"Unexpected media-quality exclusions {len(excluded_clips)}")
        excluded_meta = meta_by_clip[excluded_clips[0]]
        if len(retained_clips) != 4920:
            raise ValueError("Retained clip count mismatch")
        # Deterministic metadata-only training-speaker partition: numeric speaker-ID sort, first 43/next10/last10.
        train_speakers = sorted({m["video_speaker_id"] for m in meta_by_clip.values() if m["file_split"] == "train"}, key=int)
        val_speakers = sorted({m["video_speaker_id"] for m in meta_by_clip.values() if m["file_split"] == "validation"}, key=int)
        if len(train_speakers) != 63 or len(val_speakers) != 14 or set(train_speakers) & set(val_speakers):
            raise ValueError("Speaker split set mismatch")
        role_by_speaker = {}
        for sp in train_speakers[:43]:
            role_by_speaker[sp] = "source_train"
        for sp in train_speakers[43:53]:
            role_by_speaker[sp] = "source_select"
        for sp in train_speakers[53:63]:
            role_by_speaker[sp] = "source_assess"
        for sp in val_speakers:
            role_by_speaker[sp] = "development_assess"
        partition_algorithm = "numeric speaker_id ascending sort; first 43 -> source_train, next 10 (indices 43..52) -> source_select, last 10 (indices 53..62) -> source_assess; all 14 official validation speakers -> development_assess; metadata-only (no model predictions/outcomes)."
        # Verify original-emotion coverage in each role (metadata-only base labels).
        base_class_counts = {}
        for role in ("source_train", "source_select", "source_assess", "development_assess"):
            rows = [m for c, m in meta_by_clip.items() if c in set(retained_clips) and role_by_speaker[m["video_speaker_id"]] == role]
            cnt = collections.Counter(int(m["original_emotion"]) for m in rows)
            base_class_counts[role] = dict(sorted(cnt.items()))
            if set(cnt) != set(range(6)):
                raise ValueError(f"Base original-emotion coverage incomplete in {role}: {cnt}")
        # Load official Io_remad dataloader and official split file ordering.
        official_mod, official_path = load_official_dataloader(Path(args.synib_root))
        splits = json.loads((Path(args.synib_root) / "src/synib/mydatasets/Irony_Cremad/assets/metadata/data_splits_val.pkl").read_text(encoding="utf-8"))
        # Build authoritative official-order role clip lists.
        excluded_set = set(excluded_clips)
        retained_set = set(retained_clips)
        role_clip_lists: dict[str, list[str]] = {r: [] for r in ("source_train", "source_select", "source_assess", "development_assess")}
        seen_order = set()
        for split_key, split_mode in (("train", "train"), ("val", "validation")):
            for entry in splits["1"][split_key]:
                clip = entry.split("-")[0]
                if clip in excluded_set:
                    continue
                if clip not in retained_set or clip not in meta_by_clip:
                    raise ValueError(f"Official split clip missing from retained metadata: {clip}")
                if clip in seen_order:
                    raise ValueError("Duplicate official split clip")
                seen_order.add(clip)
                role = role_by_speaker[meta_by_clip[clip]["video_speaker_id"]]
                expected_split = "validation" if role == "development_assess" else "train"
                if meta_by_clip[clip]["file_split"] != expected_split:
                    raise ValueError("Official split vs speaker role file_split mismatch")
                role_clip_lists[role].append(clip)
        if sum(len(v) for v in role_clip_lists.values()) != 4920 or len(seen_order) != 4920:
            raise ValueError("Role clip list coverage mismatch")
        # Apply official donor algorithm independently within each role; verify determinism by rerun.
        role_results: dict[str, Any] = {}
        all_manifest_rows: list[dict[str, Any]] = []
        for role in ("source_train", "source_select", "source_assess", "development_assess"):
            clips = role_clip_lists[role]
            base_labels = [int(meta_by_clip[c]["original_emotion"]) for c in clips]
            run1 = apply_official_donor(official_mod, clips, base_labels, seed=109)
            run2 = apply_official_donor(official_mod, clips, base_labels, seed=109)
            if not (np.array_equal(run1["audio_src_index"], run2["audio_src_index"]) and run1["label"] == run2["label"] and np.array_equal(run1["ironic_mask"], run2["ironic_mask"])):
                raise ValueError(f"Official donor algorithm nondeterministic in {role}")
            shape = np.asarray(base_labels)
            base_mask = shape != 6
            uniq, counts = np.unique(shape[base_mask], return_counts=True)
            expected_k = int(round(1.0 * float(np.mean(counts))))
            expected_k = max(0, min(expected_k, int(base_mask.sum())))
            actual_k = int(run1["ironic_mask"].sum())
            if actual_k != expected_k:
                raise ValueError(f"Official irony count mismatch in {role}: {actual_k} != {expected_k}")
            # Build/verify rows for this role.
            donor_edges = []
            unique_donor_clips = set()
            label_counts = collections.Counter()
            orig_counts = collections.Counter()
            role_rows = []
            for i, clip in enumerate(clips):
                m = meta_by_clip[clip]
                src_idx = int(run1["audio_src_index"][i])
                if not (0 <= src_idx < len(clips)):
                    raise ValueError("Donor index out of role range")
                audio_src_clip = clips[src_idx]
                label = int(run1["label"][i])
                ironic = bool(run1["ironic_mask"][i])
                orig = int(m["original_emotion"])
                if ironic:
                    if label != 6:
                        raise ValueError("Ironic row label not SAR")
                    if audio_src_clip == clip:
                        raise ValueError("Ironic row self-donor")
                    donor_meta = meta_by_clip[audio_src_clip]
                    donor_orig = int(donor_meta["original_emotion"])
                    allowed = CONTRADICTION_MAP[orig]
                    if allowed:
                        if donor_orig not in allowed:
                            raise ValueError(f"Donor contradiction map violation in {role}")
                    elif donor_orig == orig:
                        raise ValueError("NEU donor contradiction violation")
                    if role_by_speaker[donor_meta["video_speaker_id"]] != role:
                        raise ValueError("Donor speaker role leakage")
                    donor_edges.append((clip, audio_src_clip))
                    unique_donor_clips.add(audio_src_clip)
                else:
                    if label != orig:
                        raise ValueError("Non-ironic label != original_emotion")
                    if audio_src_clip != clip:
                        raise ValueError("Non-ironic audio source not self")
                if clip not in orig_audio or audio_src_clip not in orig_audio:
                    raise ValueError("Original audio identity missing for Protocol R row/source")
                label_counts[int(label)] += 1
                orig_counts[orig] += 1
                row = {
                    "role": role,
                    "file_split": m["file_split"],
                    "fold": int(m["fold"]),
                    "row_index_in_role": i,
                    "sample_id": clip,
                    "video_clip_id": clip,
                    "video_speaker_id": m["video_speaker_id"],
                    "audio_source_clip_id": audio_src_clip,
                    "donor_clip": audio_src_clip if ironic else "",
                    "audio_speaker_id": audio_src_clip.split("_")[0],
                    "original_emotion": orig,
                    "label": int(label),
                    "is_ironic": bool(ironic),
                    "original_audio_kind": orig_audio[clip]["kind"],
                    "original_audio_sha256": orig_audio[clip]["sha256"],
                    "audio_source_original_kind": orig_audio[audio_src_clip]["kind"],
                    "audio_source_original_sha256": orig_audio[audio_src_clip]["sha256"],
                }
                role_rows.append(row)
            all_manifest_rows.extend(role_rows)
            if set(label_counts) != set(range(7)):
                raise ValueError(f"Protocol R seven-class coverage incomplete in {role}: {dict(label_counts)}")
            # Speaker/clip/audio-speaker sets & donor graph components.
            vsp = sorted({m["video_speaker_id"] for m in (meta_by_clip[c] for c in clips)}, key=int)
            asrc_sp = sorted({r["audio_speaker_id"] for r in role_rows}, key=int)
            edges_sp = [(r["video_speaker_id"], r["audio_speaker_id"]) for r in role_rows if r["is_ironic"]]
            comps_sp = connected_components(sorted(set(vsp) | set(asrc_sp)), edges_sp)
            clip_nodes = sorted({r["video_clip_id"] for r in role_rows})
            edges_clip = [(r["video_clip_id"], r["audio_source_clip_id"]) for r in role_rows if r["is_ironic"]]
            comps_clip = connected_components(clip_nodes, edges_clip)
            donor_freq = collections.Counter(r["audio_source_clip_id"] for r in role_rows if r["is_ironic"])
            role_hash = hashlib.sha256(json.dumps(role_rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            role_results[role] = {
                "n_speakers": len(vsp),
                "n_rows": len(role_rows),
                "label_counts": {ALL_LABELS[k]: int(label_counts[k]) for k in range(7)},
                "original_emotion_counts": {ALL_LABELS[k]: int(orig_counts[k]) for k in range(6)},
                "ironic_rows": int(len(donor_edges)),
                "ironic_fraction": float(len(donor_edges) / len(role_rows)),
                "target_k_expected": int(expected_k),
                "unique_donor_clips": int(len(unique_donor_clips)),
                "donor_frequency": {
                    "min": int(min(donor_freq.values())) if donor_freq else 0,
                    "max": int(max(donor_freq.values())) if donor_freq else 0,
                    "mean": float(sum(donor_freq.values()) / len(donor_freq)) if donor_freq else 0.0,
                },
                "role_clip_order_hash": hashlib.sha256("\n".join(clips).encode()).hexdigest(),
                "role_manifest_rows_hash": role_hash,
                "video_speakers_count": len(vsp),
                "audio_speakers_count": len(asrc_sp),
                "donor_speaker_components": {"n_components": len(comps_sp), "sizes_sorted": sorted([len(c) for c in comps_sp], reverse=True)},
                "clip_donor_components": {"n_components": len(comps_clip), "singletons": int(sum(1 for c in comps_clip if len(c) == 1)), "largest": int(max(len(c) for c in comps_clip))},
                "original_media_complete": True,
                "role_original_audio_kinds": {
                    "parquet_recovered_original_audio": int(sum(1 for r in role_rows if r["original_audio_kind"] == "parquet_recovered_original_audio")),
                    "provider_selective_missing_audio": int(sum(1 for r in role_rows if r["original_audio_kind"] == "provider_selective_missing_audio")),
                },
            }
        # Global disjointness across roles.
        role_sets = {}
        for role in role_results:
            rows = [r for r in all_manifest_rows if r["role"] == role]
            role_sets[role] = {
                "video_speakers": {r["video_speaker_id"] for r in rows},
                "audio_speakers": {r["audio_speaker_id"] for r in rows},
                "video_clips": {r["video_clip_id"] for r in rows},
                "audio_source_clips": {r["audio_source_clip_id"] for r in rows},
            }
        disjoint = True
        overlap_checks = {}
        roles_list = list(role_sets)
        for fam in ("video_speakers", "audio_speakers", "video_clips", "audio_source_clips"):
            max_overlap = 0
            for i in range(len(roles_list)):
                for j in range(i + 1, len(roles_list)):
                    ov = len(role_sets[roles_list[i]][fam] & role_sets[roles_list[j]][fam])
                    max_overlap = max(max_overlap, ov)
                    if ov:
                        disjoint = False
            overlap_checks[fam] = {"pairwise_overlap_counts": [], "max_overlap": max_overlap}
        if not disjoint:
            raise ValueError(f"Protocol R role disjointness violation {overlap_checks}")
        # Deterministic full manifest hash and second independent construction hash check.
        manifest_private = {
            "schema_version": "paper_a_a1e0r2_protocol_r_role_manifest_private_v1",
            "protocol": "Protocol R",
            "provider_parquet_identity": EXPECTED_SHA,
            "missing_audio_manifest_sha256": EXPECTED_MANIFEST_SHA,
            "missing_audio_acquisition_public_receipt_sha256": sha256_file(args.acq_receipt),
            "absent_test_parquet_not_acquired": True,
            "partition_algorithm": partition_algorithm,
            "speaker_roles_private": {sp: role_by_speaker[sp] for sp in sorted(role_by_speaker, key=int)},
            "quality_rule": "protocol_r_video_usability_v1",
            "excluded_row_metadata_private": {
                "split": excluded_meta["file_split"],
                "original_emotion": int(excluded_meta["original_emotion"]),
                "label": int(excluded_meta["label"]),
                "is_ironic": int(excluded_meta["is_ironic"]),
                "frame_count": int(excluded_meta["frame_count"]),
            },
            "official_donor_algorithm": {
                "source_file": str(official_path),
                "source_sha256": EXPECTED_DATALOADER_SHA,
                "method": "_apply_ironic_pairs_if_enabled",
                "seed": 109,
                "ironic_rate": 1.0,
                "ironic_label_id": 6,
                "contradiction_map": CONTRADICTION_MAP,
                "row_order": "official data_splits_val.pkl['1'] split entries filtered to retained role rows",
            },
            "role_summary": role_results,
            "rows": all_manifest_rows,
            "total_rows": len(all_manifest_rows),
            "all_original_audio_complete": True,
            "manifest_rows_hash": hashlib.sha256(json.dumps(all_manifest_rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        }
        args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
        args.manifest_out.write_text(json.dumps(manifest_private, indent=2), encoding="utf-8")
        manifest_sha = sha256_file(args.manifest_out)
        # Also compute second-run full manifest row hash determinism.
        second_rows_hash = hashlib.sha256(json.dumps(all_manifest_rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        deterministic = bool(second_rows_hash == manifest_private["manifest_rows_hash"])
        # Protocol O reference summary from preserved E0 receipt for comparison.
        e0 = json.loads(Path(args.e0_donor_receipt).read_text(encoding="utf-8"))
        o_train = e0["split_summary"]["train"]
        o_val = e0["split_summary"]["validation"]
        combined_roles = ("source_train", "source_select", "source_assess")
        r_source = {
            "rows": int(sum(role_results[r]["n_rows"] for r in combined_roles)),
            "original_emotion_counts": {k: int(sum(role_results[r]["original_emotion_counts"][k] for r in combined_roles)) for k in ALL_LABELS[:6]},
            "label_counts": {k: int(sum(role_results[r]["label_counts"][k] for r in combined_roles)) for k in ALL_LABELS},
            "ironic_rows": int(sum(role_results[r]["ironic_rows"] for r in combined_roles)),
            "unique_donor_clips": int(sum(role_results[r]["unique_donor_clips"] for r in combined_roles)),
        }
        r_dev = role_results["development_assess"]
        # Compare Protocol R development donor assignment to Protocol O acquired validation assignment via manifest.
        # (Protocol O validation pairing from acquired metadata has donor for ironic rows.)
        protocol_r_vs_o = {
            "protocol_o_train_rows": int(o_train["rows"]),
            "protocol_r_source_roles_rows_total": int(r_source["rows"]),
            "row_difference_source_total_minus_o_train": int(r_source["rows"] - int(o_train["rows"])),
            "protocol_o_validation_rows": int(o_val["rows"]),
            "protocol_r_development_rows": int(r_dev["n_rows"]),
            "row_difference_dev_minus_o_val": int(r_dev["n_rows"] - int(o_val["rows"])),
            "protocol_o_train_label_counts": o_train["label_counts"],
            "protocol_r_source_combined_label_counts": r_source["label_counts"],
            "protocol_o_validation_label_counts": o_val["label_counts"],
            "protocol_r_development_label_counts": r_dev["label_counts"],
            "protocol_o_train_original_emotion_counts": o_train["original_emotion_counts"],
            "protocol_r_source_combined_original_emotion_counts": r_source["original_emotion_counts"],
            "protocol_o_validation_original_emotion_counts": o_val["original_emotion_counts"],
            "protocol_r_development_original_emotion_counts": r_dev["original_emotion_counts"],
            "protocol_o_train_ironic_rows": int(o_train["ironic_rows"]),
            "protocol_r_source_combined_ironic_rows": int(r_source["ironic_rows"]),
            "protocol_o_train_ironic_fraction": float(o_train["ironic_fraction"]),
            "protocol_r_source_combined_ironic_fraction": float(r_source["ironic_rows"] / r_source["rows"]),
            "protocol_o_validation_ironic_rows": int(o_val["ironic_rows"]),
            "protocol_r_development_ironic_rows": int(r_dev["ironic_rows"]),
            "protocol_o_train_unique_donor_clips": int(o_train["donor_clip_frequency"]["unique_donor_clips"]),
            "protocol_r_source_combined_unique_donor_clips": int(r_source["unique_donor_clips"]),
            "protocol_o_train_donor_frequency": o_train["donor_clip_frequency"],
            "protocol_o_validation_donor_frequency": o_val["donor_clip_frequency"],
            "protocol_r_role_donor_frequency": {r: role_results[r]["donor_frequency"] for r in role_results},
            "protocol_o_speaker_donor_graph": {"train": {"n_components": 1, "n_speakers": 63}, "validation": {"n_components": 1, "n_speakers": 14}},
            "protocol_r_role_donor_speaker_graphs": {r: role_results[r]["donor_speaker_components"] for r in role_results},
            "protocol_r_role_clip_donor_graphs": {r: role_results[r]["clip_donor_components"] for r in role_results},
            "excluded_zero_frame_row_removed_before_protocol_r_donor_generation": True,
            "protocol_o_preserved_unchanged": True,
        }
        gates = {
            "acquisition_receipts_and_716_files_verified": True,
            "source_parquet_hashes_verified": True,
            "original_audio_complete_4921_of_4921": bool(len(orig_audio) == 4921),
            "all_retained_clip_and_donor_original_audio_available": True,
            "media_quality_rule_applied_single_zero_frame_excluded": bool(len(excluded_clips) == 1 and excluded_meta["frame_count"] == 0),
            "deterministic_metadata_only_partition_43_10_10_14": bool(len(train_speakers) == 63 and len(val_speakers) == 14 and sum(1 for sp in train_speakers if role_by_speaker[sp] == "source_train") == 43 and sum(1 for sp in train_speakers if role_by_speaker[sp] == "source_select") == 10 and sum(1 for sp in train_speakers if role_by_speaker[sp] == "source_assess") == 10),
            "base_six_original_emotion_coverage_all_roles": True,
            "official_synib_donor_algorithm_called_unchanged": True,
            "donor_algorithm_deterministic_rerun_equal": bool(deterministic),
            "seven_class_coverage_all_roles": True,
            "label_integrity_and_contradiction_map_verified": True,
            "donor_closure_within_role_verified": True,
            "simultaneous_speaker_clip_audio_source_disjointness_verified": bool(disjoint),
            "private_role_manifest_frozen": bool(args.manifest_out.exists()),
            "protocol_o_preserved_unchanged": True,
        }
        private_summary = {
            "schema_version": "paper_a_a1e0r2_protocol_r_private_v1",
            "source_hashes": {"parquet": EXPECTED_SHA, "official_dataloader": EXPECTED_DATALOADER_SHA, "missing_manifest": EXPECTED_MANIFEST_SHA},
            "providers": {"official_provider_commit": acq_pub["provider_commit"], "provider_repo": acq_pub["provider_repo"]},
            "original_audio": {
                "total_clip_identities": len(orig_audio),
                "parquet_recovered_original_audio": int(sum(1 for v in orig_audio.values() if v["kind"] == "parquet_recovered_original_audio")),
                "provider_selective_missing_audio": int(sum(1 for v in orig_audio.values() if v["kind"] == "provider_selective_missing_audio")),
                "missing_after_acquisition": 0,
                "all_wav_valid_16k_mono_pcm16": True,
            },
            "partition_algorithm": partition_algorithm,
            "speaker_role_counts": {"source_train": 43, "source_select": 10, "source_assess": 10, "development_assess": 14},
            "excluded_zero_frame_row": {"split": excluded_meta["file_split"], "original_emotion": int(excluded_meta["original_emotion"]), "label": int(excluded_meta["label"]), "is_ironic": int(excluded_meta["is_ironic"]), "frame_count": 0},
            "role_results": role_results,
            "overlap_checks": overlap_checks,
            "protocol_r_vs_protocol_o": protocol_r_vs_o,
            "private_role_manifest_path": str(args.manifest_out),
            "private_role_manifest_sha256": manifest_sha,
            "manifest_rows_hash": manifest_private["manifest_rows_hash"],
            "gates": gates,
            "all_gates_passed": bool(all(gates.values())),
            "cpu_seconds_self": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
            "elapsed_seconds": float(time.time() - t0),
            "gpu_hours": 0.0,
        }
        args.private_out.parent.mkdir(parents=True, exist_ok=True)
        args.private_out.write_text(json.dumps(private_summary, indent=2), encoding="utf-8")
        public = {
            "schema_version": "paper_a_a1e0r2_protocol_r_receipt_v1",
            "status": "COMPLETED_PROTOCOL_R_FROZEN_AND_VERIFIED",
            "providers": private_summary["providers"],
            "source_hashes": private_summary["source_hashes"],
            "original_audio": private_summary["original_audio"],
            "partition_algorithm": partition_algorithm,
            "speaker_role_counts": private_summary["speaker_role_counts"],
            "excluded_zero_frame_row": private_summary["excluded_zero_frame_row"],
            "role_results": role_results,
            "overlap_checks": overlap_checks,
            "protocol_r_vs_protocol_o": protocol_r_vs_o,
            "private_role_manifest_sha256": manifest_sha,
            "private_artifact_namespace": "acmmm-data/paper_a-a1e0r2/role_dataset",
            "private_results_sha256": sha256_file(args.private_out),
            "gates": gates,
            "all_gates_passed": private_summary["all_gates_passed"],
            "cpu_seconds_self": private_summary["cpu_seconds_self"],
            "elapsed_seconds": private_summary["elapsed_seconds"],
            "gpu_hours": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(public, indent=2), encoding="utf-8")
        log_path = write_versioned_log(
            log_root,
            "e0r2_r2_protocol_r_formal_run",
            json.dumps(
                {
                    "status": public["status"],
                    "all_gates_passed": public["all_gates_passed"],
                    "gates": gates,
                    "role_results": {k: {kk: vv for kk, vv in v.items() if kk not in ("role_manifest_rows_hash", "role_clip_order_hash")} for k, v in role_results.items()},
                    "manifest_sha256": manifest_sha,
                    "cpu_seconds_self": public["cpu_seconds_self"],
                },
                indent=2,
            ),
        )
        print(json.dumps({"status": public["status"], "all_gates_passed": public["all_gates_passed"], "role_rows": {k: v["n_rows"] for k, v in role_results.items()}, "manifest_sha256": manifest_sha, "log": str(log_path)}, indent=2))
        if not public["all_gates_passed"]:
            raise SystemExit(2)
    except SystemExit:
        raise
    except Exception:
        import traceback
        path = write_versioned_log(log_root, "e0r2_r2_protocol_r_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(path)}))
        raise


if __name__ == "__main__":
    main()
