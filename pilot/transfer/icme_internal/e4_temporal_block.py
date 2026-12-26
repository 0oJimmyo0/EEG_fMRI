"""ICME-R2B-R4 E4 matched-temporal-block experiment (frozen implementation).

Public-safe module: no participant identifiers, scan identifiers, raw signals,
targets, individual predictions, private absolute paths or private hashes are
stored here. Private inputs are read only from task-local private roots named
by environment variables:
  P6B1_PRIVATE_ROOT      existing verified P6-B1 private run root (read-only)
  NEUROBOLT_DATA         existing release data root (read-only)
  ICME_INTERNAL_PRIVATE_ROOT  new ICME-R2B-R4 private output root

E4 reuses the frozen historical P6-B1 nested-alpha Ridge and fixed-effective-DF
implementation (p6b1_fitting.py, hash bound in the frozen spec).  The only new
design object is the frozen temporal-block allocation manifest.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

sys.dont_write_bytecode = True

import numpy as np

SUPPORT_START = 33
SUPPORT_STOP = 533
SUPPORT_COUNT = 501
TR_SECONDS = 2.1
TR_SAMPLES = 420
WINDOW_SAMPLES = 3200
HISTORY_MIN_FRAME_GAP = int(math.ceil(WINDOW_SAMPLES / TR_SAMPLES))  # 8 frames
BUDGET = 720
A_BLOCK_LENGTH = 240
BLOCK_LENGTH = 80
N3_PARTICIPANTS = 3
N9_PARTICIPANTS = 9
ZONE_SIZE = SUPPORT_COUNT // 3  # 167
POSITION_OFFSET = (ZONE_SIZE - BLOCK_LENGTH) // 2  # 43
POSITION_STARTS = {
    "early": POSITION_OFFSET,
    "middle": ZONE_SIZE + POSITION_OFFSET,
    "late": 2 * ZONE_SIZE + POSITION_OFFSET,
}
POSITION_NAMES = ("early", "middle", "late")
PRIMARY_REPRESENTATIONS = ("C1", "C2", "F1", "F2")
PRIMARY_VARIANTS = {
    "C1": "C1_ordered",
    "C2": "C2_ordered",
    "F1": "F1_ordered",
    "F2": "F2_ordered",
}
EXPECTED_DIMS = {"C1": 380, "C2": 1140, "F1": 800, "F2": 800}
ARMS = ("A", "C")
ALPHA_GRID_EXTENDED = (
    1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1,
    1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0,
)
FIXED_DF_RHO = 0.01
UNIVERSES = 4
DRAWS = 12
MASK64 = (1 << 64) - 1

P6B0_MANIFEST_SHA256 = "692ff8d12b58274d1e4c2ac905ab1c0bd8f951e79edae36676e0f6f7ae44215b"
P6B1_FITTING_SHA256 = "690e3366eeee060c010549e84a490d63414399c8c0958ba2fff8faf500f20008"
P6B1_COMMON_SHA256 = "89cf8588ed2e38f8ba7121cb1c8248a713e7e88caea79afe2a240bbb85a43f22"
P6B1_TARGETS_SHA256 = "aafc323d1ad67e21429afea3930975f953876f31a68c58dd830929b739e51163"


class E4Error(RuntimeError):
    """Fail-closed E4 contract/verification error."""


def worktree() -> Path:
    return Path(__file__).resolve().parents[3]


def public_dir() -> Path:
    return worktree() / "pilot/transfer/icme_internal"


def p6b1_dir() -> Path:
    return worktree() / "pilot/transfer/p6/p6b1"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, payload: Any, *, mode: int = 0o644) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(path, mode)


def private_root_from_env(*, create: bool = False) -> Path:
    value = os.environ.get("ICME_INTERNAL_PRIVATE_ROOT")
    if not value:
        raise E4Error("ICME_INTERNAL_PRIVATE_ROOT environment variable required")
    root = Path(value)
    if root.exists() and root.is_symlink():
        raise E4Error("private root must not be symlinked")
    if create:
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not root.is_dir():
        raise E4Error("private root unavailable")
    return root.resolve()


def p6b1_private_root_from_env() -> Path:
    value = os.environ.get("P6B1_PRIVATE_ROOT")
    if not value:
        raise E4Error("P6B1_PRIVATE_ROOT environment variable required")
    root = Path(value)
    if root.is_symlink() or not root.is_dir():
        raise E4Error("P6-B1 private root missing/symlinked")
    return root.resolve()


def data_root_from_env() -> Path:
    value = os.environ.get("NEUROBOLT_DATA")
    if not value:
        raise E4Error("NEUROBOLT_DATA environment variable required")
    root = Path(value)
    if root.is_symlink() or not root.is_dir():
        raise E4Error("NEUROBOLT_DATA root missing/symlinked")
    return root.resolve()


def import_historical_modules() -> dict[str, Any]:
    d = str(p6b1_dir())
    if d not in sys.path:
        sys.path.insert(0, d)
    import p6b1_common as common  # type: ignore
    import p6b1_fitting as fitting  # type: ignore
    import p6b1_targets as targets  # type: ignore
    import p6b1_full_common as full_common  # type: ignore

    if sha256_file(p6b1_dir() / "p6b1_fitting.py") != P6B1_FITTING_SHA256:
        raise E4Error("historical p6b1_fitting.py hash mismatch")
    if sha256_file(p6b1_dir() / "p6b1_common.py") != P6B1_COMMON_SHA256:
        raise E4Error("historical p6b1_common.py hash mismatch")
    if sha256_file(p6b1_dir() / "p6b1_targets.py") != P6B1_TARGETS_SHA256:
        raise E4Error("historical p6b1_targets.py hash mismatch")
    return {
        "common": common,
        "fitting": fitting,
        "targets": targets,
        "full_common": full_common,
    }


def load_p6b0_manifest() -> dict[str, Any]:
    path = worktree() / "pilot/transfer/p6/p6b0/P6B0_ALLOCATION_MANIFEST.json"
    if sha256_file(path) != P6B0_MANIFEST_SHA256:
        raise E4Error("frozen P6-B0 allocation manifest hash mismatch")
    manifest = load_json(path)
    if manifest.get("schema") != "p6b0-allocation-manifest-v1":
        raise E4Error("P6-B0 allocation manifest schema mismatch")
    return manifest


def role_binding(hist: Mapping[str, Any]) -> dict[str, Any]:
    fc = hist["full_common"]
    root = p6b1_private_root_from_env()
    pre = fc.load_full_predeclaration(root)
    rb = fc.verify_full_role_binding(pre)
    if int(len(rb["train_scans"])) != 15 or int(len(rb["participant_aliases"])) != 12:
        raise E4Error("historical role binding counts invalid")
    return {"predeclaration": pre, "binding": rb}


def history_overlap_rows(prev_start: int, prev_length: int, next_start: int) -> dict[str, Any]:
    """Check two contiguous blocks' 16-s histories using frozen frame stride."""
    prev_last = prev_start + prev_length - 1
    frame_index_gap = next_start - prev_last
    sample_gap = frame_index_gap * TR_SAMPLES
    histories_overlap = sample_gap < WINDOW_SAMPLES
    return {
        "prev_last_frame": int(prev_last),
        "next_first_frame": int(next_start),
        "empty_gap_frames": int(next_start - (prev_last + 1)),
        "frame_start_difference": int(frame_index_gap),
        "minimum_required_frame_difference": int(HISTORY_MIN_FRAME_GAP),
        "sample_gap": int(sample_gap),
        "window_samples": int(WINDOW_SAMPLES),
        "history_overlap": bool(histories_overlap),
    }


def validate_block_geometry(blocks: Sequence[Mapping[str, Any]], *, require_position_triplet: bool) -> dict[str, Any]:
    if not blocks:
        raise E4Error("empty block list")
    ordered = sorted(blocks, key=lambda b: int(b["start"]))
    prev = None
    overlap_details = []
    for b in ordered:
        start = int(b["start"])
        end = int(b["end_exclusive"])
        length = int(b["length"])
        if not (0 <= start < end <= SUPPORT_COUNT) or end - start != length:
            raise E4Error("block outside support bounds or length mismatch")
        if int(b.get("support_row_start", SUPPORT_START + start)) != SUPPORT_START + start:
            raise E4Error("block support row start mismatch")
        if int(b.get("support_row_end_inclusive", SUPPORT_START + end - 1)) != SUPPORT_START + end - 1:
            raise E4Error("block support row end mismatch")
        if prev is not None:
            info = history_overlap_rows(int(prev["start"]), int(prev["length"]), start)
            if info["history_overlap"]:
                raise E4Error("separated blocks overlap in 16-s EEG histories")
            overlap_details.append(info)
        prev = b
    if require_position_triplet:
        if len(ordered) != 3 or [b["position"] for b in ordered] != list(POSITION_NAMES):
            raise E4Error("condition B requires ordered early/middle/late blocks")
        for b in ordered:
            if int(b["start"]) != POSITION_STARTS[str(b["position"])] or int(b["length"]) != BLOCK_LENGTH:
                raise E4Error("condition B block position/start mismatch")
    return {
        "n_blocks": len(ordered),
        "total_frames": int(sum(int(b["length"]) for b in ordered)),
        "total_block_duration_seconds": float(sum(int(b["length"]) for b in ordered) * TR_SECONDS),
        "adjacent_separation": overlap_details,
        "all_histories_disjoint": all(not x["history_overlap"] for x in overlap_details),
    }


def _block_entry(position: str, start: int, length: int) -> dict[str, Any]:
    return {
        "position": str(position),
        "start": int(start),
        "end_exclusive": int(start + length),
        "length": int(length),
        "support_row_start": int(SUPPORT_START + start),
        "support_row_end_inclusive": int(SUPPORT_START + start + length - 1),
    }


def build_public_manifest() -> dict[str, Any]:
    manifest = load_p6b0_manifest()
    alloc_by_id = {a["allocation_id"]: a for a in manifest["allocations"]}
    if len(alloc_by_id) != 432:
        raise E4Error("P6-B0 allocation count differs from 432")
    inner_by_key = manifest["inner_partitions"]
    entries = []
    for u in range(UNIVERSES):
        for d in range(DRAWS):
            n3_id = f"u{u}-d{d:02d}-B720-N3"
            if n3_id not in alloc_by_id:
                raise E4Error(f"missing P6-B0 N3 allocation {n3_id}")
            src = alloc_by_id[n3_id]
            slots = [int(s) for s in src["sorted_slots"]]
            if len(slots) != N3_PARTICIPANTS or src["budget"] != BUDGET or src["n_participants"] != N3_PARTICIPANTS:
                raise E4Error("P6-B0 B720 N3 source allocation invalid")
            src_segments = {int(s["slot"]): s for s in src["slot_segments"]}
            # Condition A: exact frozen P6-B1 B720 N3 contiguous 240-frame blocks.
            a_segments = []
            for slot in slots:
                seg = src_segments[slot]
                if int(seg["length"]) != A_BLOCK_LENGTH:
                    raise E4Error("condition A source segment length mismatch")
                block = _block_entry("contiguous", int(seg["start"]), A_BLOCK_LENGTH)
                if block["end_exclusive"] != int(seg["end_exclusive"]):
                    raise E4Error("condition A source segment end mismatch")
                a_segments.append({"slot": slot, "blocks": [block]})
            # Condition B: same participants; three separated early/middle/late 80-frame blocks.
            b_segments = []
            for slot in slots:
                blocks = [_block_entry(name, POSITION_STARTS[name], BLOCK_LENGTH) for name in POSITION_NAMES]
                val = validate_block_geometry(blocks, require_position_triplet=True)
                if val["total_frames"] != A_BLOCK_LENGTH:
                    raise E4Error("condition B participant frame count mismatch")
                b_segments.append({"slot": slot, "blocks": blocks})
            # Condition C: all nine universe participants, one 80-frame block with balanced rotation.
            c_segments = []
            for slot in range(N9_PARTICIPANTS):
                name = POSITION_NAMES[(slot + d) % 3]
                blocks = [_block_entry(name, POSITION_STARTS[name], BLOCK_LENGTH)]
                c_segments.append({"slot": slot, "blocks": blocks})
            kind = f"u{u}:{'-'.join(str(s) for s in slots)}"
            n9_key = f"u{u}:{'-'.join(str(s) for s in range(N9_PARTICIPANTS))}"
            if kind not in inner_by_key or n9_key not in inner_by_key:
                raise E4Error("required inner partition missing from P6-B0 manifest")
            for condition, segs, n, ipk in (
                ("A", a_segments, N3_PARTICIPANTS, src["inner_partition_key"]),
                ("B", b_segments, N3_PARTICIPANTS, src["inner_partition_key"]),
                ("C", c_segments, N9_PARTICIPANTS, n9_key),
            ):
                entry = {
                    "condition": condition,
                    "allocation_id": f"E4-{condition}|u{u}|d{d:02d}|B720|N{n}",
                    "universe": int(u),
                    "draw": int(d),
                    "budget": int(BUDGET),
                    "n_participants": int(n),
                    "frames_per_participant": int(BUDGET // n),
                    "sorted_slots": [int(x["slot"]) for x in segs],
                    "slot_blocks": [
                        {"slot": int(x["slot"]), "blocks": x["blocks"]} for x in segs
                    ],
                    "total_frames": int(sum(int(b["length"]) for x in segs for b in x["blocks"])),
                    "inner_partition_key": str(ipk),
                    "source_p6b0_allocation_id": str(src["allocation_id"]),
                }
                if entry["total_frames"] != BUDGET:
                    raise E4Error("condition observation count not exactly 720")
                if condition in ("A", "B") and entry["sorted_slots"] != slots:
                    raise E4Error("A/B participant sets differ")
                if condition == "C" and entry["sorted_slots"] != list(range(N9_PARTICIPANTS)):
                    raise E4Error("condition C participant universe invalid")
                entries.append(entry)
    # Frozen arithmetic checks.
    if len(entries) != 3 * UNIVERSES * DRAWS:
        raise E4Error("unexpected E4 allocation count")
    for c in ("A", "B", "C"):
        if sum(1 for e in entries if e["condition"] == c) != UNIVERSES * DRAWS:
            raise E4Error("condition entry count mismatch")
    # Position balance for B and C per universe/draw.
    for u in range(UNIVERSES):
        for d in range(DRAWS):
            b_entry = next(e for e in entries if e["condition"] == "B" and e["universe"] == u and e["draw"] == d)
            c_entry = next(e for e in entries if e["condition"] == "C" and e["universe"] == u and e["draw"] == d)
            b_counts = {name: 0 for name in POSITION_NAMES}
            c_counts = {name: 0 for name in POSITION_NAMES}
            for seg in b_entry["slot_blocks"]:
                for b in seg["blocks"]:
                    b_counts[b["position"]] += 1
            for seg in c_entry["slot_blocks"]:
                for b in seg["blocks"]:
                    c_counts[b["position"]] += 1
            if b_counts != {name: 3 for name in POSITION_NAMES} or c_counts != b_counts:
                raise E4Error("B/C temporal position balance mismatch")
    # Across-draw rotation balance for C participants.
    c_counts_by_slot = {(slot, name): 0 for slot in range(N9_PARTICIPANTS) for name in POSITION_NAMES}
    for e in entries:
        if e["condition"] == "C":
            for seg in e["slot_blocks"]:
                for b in seg["blocks"]:
                    c_counts_by_slot[(int(seg["slot"]), b["position"])] += 1
    expected_rotation_count = (DRAWS // 3) * UNIVERSES
    if any(cnt != expected_rotation_count for cnt in c_counts_by_slot.values()):
        raise E4Error("condition C balanced rotation over draws failed")
    return {
        "schema": "icme-r2b-r4-e4-allocation-manifest-v1",
        "stage": "ICME-R2B-R4_E4",
        "frozen_date_utc": "2026-12-21",
        "public_safe": True,
        "source_p6b0_manifest_sha256": P6B0_MANIFEST_SHA256,
        "budget": BUDGET,
        "support_count": SUPPORT_COUNT,
        "support_indices_inclusive": [SUPPORT_START, SUPPORT_STOP],
        "tr_seconds": TR_SECONDS,
        "block_layout": {
            "zone_size_frames": ZONE_SIZE,
            "block_length_frames": BLOCK_LENGTH,
            "position_offset_frames": POSITION_OFFSET,
            "position_starts": POSITION_STARTS,
            "position_end_exclusive": {k: v + BLOCK_LENGTH for k, v in POSITION_STARTS.items()},
            "min_history_disjoint_frame_difference": HISTORY_MIN_FRAME_GAP,
            "history_window_samples": WINDOW_SAMPLES,
            "trigger_step_samples": TR_SAMPLES,
            "condition_B_pairwise_separation_example": history_overlap_rows(
                POSITION_STARTS["early"], BLOCK_LENGTH, POSITION_STARTS["middle"]
            ),
        },
        "conditions": {
            "A": "3 participants x 1 contiguous block x 240 frames",
            "B": "3 participants x 3 separated early/middle/late blocks x 80 frames",
            "C": "9 participants x 1 block x 80 frames; balanced rotation position=(slot+draw) mod 3",
        },
        "expected_outer_fit_states": 3 * UNIVERSES * DRAWS * len(PRIMARY_REPRESENTATIONS),
        "expected_arm_configurations": 3 * UNIVERSES * DRAWS * len(PRIMARY_REPRESENTATIONS) * len(ARMS),
        "allocations": entries,
    }


def build_private_binding() -> dict[str, Any]:
    hist = import_historical_modules()
    reb = role_binding(hist)
    rb = reb["binding"]
    out = {
        "schema": "icme-r2b-r4-e4-private-role-binding-v1",
        "scan_alias_to_participant_alias": {
            str(k): str(v) for k, v in sorted(rb["scan_alias_to_participant_alias"].items())
        },
        "participant_aliases_sorted": [f"participant_{i:03d}" for i in range(12)],
        "universes": {},
    }
    for u in range(UNIVERSES):
        f = rb["folds_by_universe"][str(u)]
        slots = [
            {"slot": int(s["slot"]), "fit_scan_alias": str(s["fit_scan_alias"])}
            for s in rb["slot_by_universe"][str(u)]
        ]
        out["universes"][str(u)] = {
            "fit_participants": list(f["fit_participants"]),
            "held_participants": list(f["held_participants"]),
            "fit_scans": list(f["fit_scans"]),
            "held_scans": list(f["held_scans"]),
            "slots": slots,
        }
    return out


def load_manifests(public_manifest_path: Path, private_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = load_json(public_manifest_path)
    if manifest.get("schema") != "icme-r2b-r4-e4-allocation-manifest-v1":
        raise E4Error("E4 public manifest schema mismatch")
    private_path = private_root / "e4_allocation_private_binding.json"
    if not private_path.is_file() or private_path.is_symlink():
        raise E4Error("E4 private allocation binding missing")
    binding = load_json(private_path)
    if binding.get("schema") != "icme-r2b-r4-e4-private-role-binding-v1":
        raise E4Error("E4 private binding schema mismatch")
    return manifest, binding


def load_feature_caches(private_root: Path, aliases: Sequence[str], variants: Sequence[str]) -> dict[str, dict[str, np.ndarray]]:
    feat_root = private_root / "full" / "features"
    out: dict[str, dict[str, np.ndarray]] = {}
    for alias in sorted(set(str(a) for a in aliases)):
        if not alias.startswith("scan_"):
            raise E4Error("non-anonymized scan alias rejected")
        d = feat_root / alias
        if not d.is_dir() or d.is_symlink():
            raise E4Error(f"feature directory missing for {alias}")
        out[alias] = {}
        for job in ("conventional", "f1f2"):
            npz_path = d / f"{job}.npz"
            meta_path = d / f"{job}.meta.json"
            if not npz_path.is_file() or not meta_path.is_file():
                raise E4Error(f"feature cache missing {job} for {alias}")
            meta = load_json(meta_path)
            if meta.get("alias") != alias or meta.get("job") != job:
                raise E4Error("feature cache meta identity mismatch")
            if meta.get("target_source_opened") is not False:
                raise E4Error("feature cache target-free provenance flag invalid")
            if sha256_file(npz_path) != meta.get("sha256") or int(meta.get("bytes", -1)) != npz_path.stat().st_size:
                raise E4Error("feature cache hash/size mismatch")
            with np.load(npz_path) as z:
                support = np.asarray(z["support_frames"])
                if support.shape != (SUPPORT_COUNT,) or int(support[0]) != SUPPORT_START or int(support[-1]) != SUPPORT_STOP:
                    raise E4Error("feature cache support frames mismatch")
                if not np.array_equal(support, np.arange(SUPPORT_START, SUPPORT_STOP + 1, dtype=support.dtype)):
                    raise E4Error("feature cache support not contiguous frozen support")
                for fam in PRIMARY_REPRESENTATIONS:
                    var = PRIMARY_VARIANTS[fam]
                    if var not in z.files:
                        continue
                    if var not in variants:
                        continue
                    arr = np.asarray(z[var])
                    if arr.shape != (SUPPORT_COUNT, EXPECTED_DIMS[fam]) or not np.isfinite(arr).all():
                        raise E4Error(f"feature cache shape/finiteness mismatch {alias}/{var}")
                    out[alias][var] = arr
    for alias in sorted(set(str(a) for a in aliases)):
        for variant in variants:
            if variant not in out[alias]:
                raise E4Error(f"missing variant {variant} for {alias}")
    return out


def load_training_targets(
    aliases: Sequence[str],
    *,
    hist: Mapping[str, Any] | None = None,
    reb: Mapping[str, Any] | None = None,
    data_root: Path | None = None,
) -> dict[str, np.ndarray]:
    if hist is None:
        hist = import_historical_modules()
    if reb is None:
        reb = role_binding(hist)
    pre = reb["predeclaration"]
    rb = reb["binding"]
    root = data_root_from_env() if data_root is None else Path(data_root).resolve()
    target_loader = hist["targets"].load_training_target_support
    out: dict[str, np.ndarray] = {}
    for alias in sorted(set(str(a) for a in aliases)):
        scan_id = rb["scan_alias_to_id"].get(alias)
        if scan_id is None:
            raise E4Error("unknown scan alias for target load")
        res = target_loader(pre, role_binding=rb, scan_id=scan_id, timing=None, data_root=root)
        arr = np.asarray(res["support_target"], dtype=np.float64)
        if arr.shape != (SUPPORT_COUNT, 64) or not np.isfinite(arr).all():
            raise E4Error("target support shape/finiteness invalid")
        out[alias] = arr
    return out


def entry_slot_to_alias(entry: Mapping[str, Any], private_binding: Mapping[str, Any]) -> dict[int, str]:
    u = str(int(entry["universe"]))
    by_slot = {int(s["slot"]): str(s["fit_scan_alias"]) for s in private_binding["universes"][u]["slots"]}
    out = {}
    for seg in entry["slot_blocks"]:
        slot = int(seg["slot"])
        if slot not in by_slot:
            raise E4Error("allocation slot missing from universe role binding")
        out[slot] = by_slot[slot]
    return out


def held_scan_aliases(entry: Mapping[str, Any], private_binding: Mapping[str, Any]) -> list[str]:
    u = str(int(entry["universe"]))
    out = sorted(str(x) for x in private_binding["universes"][u]["held_scans"])
    if not out:
        raise E4Error("held scan list empty")
    return out


def fit_scan_aliases(entry: Mapping[str, Any], private_binding: Mapping[str, Any]) -> list[str]:
    u = str(int(entry["universe"]))
    out = sorted(str(x) for x in private_binding["universes"][u]["fit_scans"])
    return out


def build_segments(
    entry: Mapping[str, Any],
    slot_to_alias: Mapping[int, str],
    features: Mapping[str, Mapping[str, np.ndarray]],
    targets: Mapping[str, np.ndarray],
    variant: str,
) -> dict[int, dict[str, Any]]:
    segments: dict[int, dict[str, Any]] = {}
    total = 0
    seen_aliases: set[str] = set()
    for seg in entry["slot_blocks"]:
        slot = int(seg["slot"])
        alias = str(slot_to_alias[slot])
        if alias in seen_aliases:
            raise E4Error("duplicate scan alias across allocated slots")
        seen_aliases.add(alias)
        if alias not in features or variant not in features[alias]:
            raise E4Error("missing features for allocated alias/variant")
        if alias not in targets:
            raise E4Error("missing targets for allocated alias")
        x_full = np.asarray(features[alias][variant])
        y_full = np.asarray(targets[alias], dtype=np.float64)
        if x_full.shape[0] != SUPPORT_COUNT or y_full.shape != (SUPPORT_COUNT, 64):
            raise E4Error("support shape mismatch")
        xs, ys = [], []
        length = 0
        for b in seg["blocks"]:
            start = int(b["start"])
            end = int(b["end_exclusive"])
            blen = int(b["length"])
            if not (0 <= start < end <= SUPPORT_COUNT) or end - start != blen:
                raise E4Error("block out of support bounds")
            xs.append(x_full[start:end])
            ys.append(y_full[start:end])
            length += blen
        x = np.concatenate(xs, axis=0)
        y = np.concatenate(ys, axis=0)
        if x.shape[0] != length or y.shape[0] != length or not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise E4Error("allocated segment invalid/non-finite")
        segments[slot] = {
            "alias": alias,
            "x": x,
            "y": y,
            "length": int(length),
            "blocks": [dict(b) for b in seg["blocks"]],
        }
        total += length
    if total != BUDGET or total != int(entry["total_frames"]):
        raise E4Error("allocated frame total differs from exact B720 budget")
    return segments


def validate_entry(
    entry: Mapping[str, Any],
    manifest: Mapping[str, Any],
    private_binding: Mapping[str, Any],
    slot_to_alias: Mapping[int, str],
) -> dict[str, Any]:
    slots = [int(s) for s in entry["sorted_slots"]]
    if sorted(slots) != slots or len(set(slots)) != len(slots):
        raise E4Error("allocation slots invalid")
    if sorted(int(s["slot"]) for s in entry["slot_blocks"]) != slots:
        raise E4Error("slot block coverage mismatch")
    if sorted(slot_to_alias) != slots:
        raise E4Error("slot_to_alias coverage mismatch")
    if int(entry["budget"]) != BUDGET or int(entry["total_frames"]) != BUDGET:
        raise E4Error("budget closure failed")
    n = int(entry["n_participants"])
    if len(slots) != n:
        raise E4Error("participant count mismatch")
    held = set(held_scan_aliases(entry, private_binding))
    fit_scans = set(fit_scan_aliases(entry, private_binding))
    alloc_scans = set(slot_to_alias.values())
    if alloc_scans & held:
        raise E4Error("leakage: allocated scan belongs to outer-held participant")
    if not alloc_scans <= fit_scans:
        raise E4Error("allocated scan not in universe fit scan set")
    if len(alloc_scans) != n:
        raise E4Error("duplicate scan across participants")
    inner = manifest_inner_partition(entry)
    if [int(s) for s in inner["sorted_slots"]] != slots:
        raise E4Error("inner partition slots differ from allocation slots")
    if len(inner["folds"]) != 3:
        raise E4Error("inner partition must have exactly 3 folds")
    validation_frame_counts = []
    for fold in inner["folds"]:
        fs = [int(x) for x in fold["fit_slots"]]
        vs = [int(x) for x in fold["validation_slots"]]
        if sorted(fs + vs) != slots or len(set(fs + vs)) != n or (set(fs) & set(vs)):
            raise E4Error("inner fold does not partition allocated participants")
        if len(vs) != n // 3 or len(fs) != 2 * (n // 3):
            raise E4Error("inner fold participant sizes invalid")
        block_frames = {int(s["slot"]): sum(int(b["length"]) for b in s["blocks"]) for s in entry["slot_blocks"]}
        fit_frames = sum(block_frames[s] for s in fs)
        val_frames = sum(block_frames[s] for s in vs)
        if fit_frames != (2 * BUDGET) // 3 or val_frames != BUDGET // 3:
            raise E4Error("inner fit/validation frame budget mismatch")
        validation_frame_counts.append(val_frames)
    for seg in entry["slot_blocks"]:
        blocks = seg["blocks"]
        is_b = str(entry["condition"]) == "B"
        if is_b:
            validate_block_geometry(blocks, require_position_triplet=True)
        else:
            validate_block_geometry(blocks, require_position_triplet=False)
            if len(blocks) != 1:
                raise E4Error("conditions A/C require exactly one block per participant")
        if sum(int(b["length"]) for b in blocks) != int(entry["frames_per_participant"]):
            raise E4Error("frames_per_participant mismatch")
    return {
        "n_participants": n,
        "total_frames": BUDGET,
        "inner_fit_frames": (2 * BUDGET) // 3,
        "inner_validation_frames": BUDGET // 3,
        "no_outer_held_scan_in_allocation": True,
        "inner_participant_disjoint": True,
        "validation_frame_counts": validation_frame_counts,
    }


def manifest_inner_partition(entry: Mapping[str, Any]) -> dict[str, Any]:
    manifest = load_p6b0_manifest()
    key = str(entry["inner_partition_key"])
    if key not in manifest["inner_partitions"]:
        raise E4Error("inner partition key missing from P6-B0 manifest")
    return manifest["inner_partitions"][key]


def compute_universe_reference_variance(
    universe: int,
    private_binding: Mapping[str, Any],
    targets: Mapping[str, np.ndarray],
    hist: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if hist is None:
        hist = import_historical_modules()
    fit = hist["fitting"]
    u = str(int(universe))
    fit_scans = sorted(str(x) for x in private_binding["universes"][u]["fit_scans"])
    sub = {a: targets[a] for a in fit_scans}
    res = fit.common_reference_variance_from_targets(sub)
    return {
        "mean": np.asarray(res["mean"], dtype=np.float64),
        "variance": np.asarray(res["variance"], dtype=np.float64),
        "summary": dict(res["summary"]),
    }


def _score_predictions(
    entry: Mapping[str, Any],
    predictions_by_scan: Mapping[str, np.ndarray],
    targets: Mapping[str, np.ndarray],
    ref_var: np.ndarray,
    *,
    hist: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if hist is None:
        hist = import_historical_modules()
    fit = hist["fitting"]
    metric_names = (
        "common_reference_nmse", "raw_mse", "pearson_r", "r2_eval",
        "bias", "prediction_variance", "target_variance",
    )
    scan_rows = {}
    for alias, pred in predictions_by_scan.items():
        m = fit.scan_metrics(np.asarray(pred, dtype=np.float64), targets[alias], ref_var)
        scan_rows[alias] = {
            "common_reference_nmse": float(m["common_reference_nmse_roi_macro"]),
            "raw_mse": float(m["raw_mse"]),
            "pearson_r": float(m["pearson_r_roi_macro"]),
            "r2_eval": float(m["r2_eval_roi_macro"]),
            "bias": float(m["bias"]),
            "prediction_variance": float(m["prediction_variance"]),
            "target_variance": float(m["target_variance"]),
        }
    return {"scan_metrics": scan_rows, "metric_names": metric_names}


def fit_and_predict_entry(
    entry: Mapping[str, Any],
    variant: str,
    *,
    features: Mapping[str, Mapping[str, np.ndarray]],
    targets: Mapping[str, np.ndarray],
    private_binding: Mapping[str, Any],
    hist: Mapping[str, Any] | None = None,
    return_state: bool = False,
) -> dict[str, Any]:
    if hist is None:
        hist = import_historical_modules()
    fit = hist["fitting"]
    slot_to_alias = entry_slot_to_alias(entry, private_binding)
    segments = build_segments(entry, slot_to_alias, features, targets, variant)
    inner_def = manifest_inner_partition(entry)
    folds = list(inner_def["folds"])
    if len(folds) != 3:
        raise E4Error("inner folds count invalid")
    inner = fit.inner_selection(
        segments,
        folds,
        alpha_grid=ALPHA_GRID_EXTENDED,
        pca_rank=None,
        budget=BUDGET,
        return_states=False,
    )
    sel_a = float(inner["selected_alpha_normalized"])
    X_outer, Y_outer = fit._concat_slots(segments, sorted(segments))
    state = fit.prepare_design_state(X_outer, Y_outer, pca_rank=None)
    n_train = int(state["n_train"])
    if n_train != BUDGET:
        raise E4Error("outer fit row count differs from B720")
    params_a = fit.ridge_params(state, sel_a * n_train)
    achieved_df_a = float(fit.effective_df(state, sel_a * n_train))
    mapping_c = fit.fixed_df_mapping(state, FIXED_DF_RHO)
    params_c = fit.ridge_params(state, float(mapping_c["alpha_actual"]))
    held = held_scan_aliases(entry, private_binding)
    preds_a: dict[str, np.ndarray] = {}
    preds_c: dict[str, np.ndarray] = {}
    for alias in held:
        Xh = np.asarray(features[alias][variant])
        pa = fit.predict_params(state, params_a, Xh)
        pc = fit.predict_params(state, params_c, Xh)
        if pa.shape != (SUPPORT_COUNT, 64) or pc.shape != (SUPPORT_COUNT, 64):
            raise E4Error("held prediction shape invalid")
        if not (np.isfinite(pa).all() and np.isfinite(pc).all()):
            raise E4Error("non-finite held prediction")
        preds_a[alias] = np.asarray(pa, dtype=np.float32)
        preds_c[alias] = np.asarray(pc, dtype=np.float32)
    common_meta = {
        "schema": "icme-r2b-r4-e4-fit-record-v1",
        "condition": str(entry["condition"]),
        "allocation_id": str(entry["allocation_id"]),
        "universe": int(entry["universe"]),
        "draw": int(entry["draw"]),
        "budget": int(entry["budget"]),
        "n_participants": int(entry["n_participants"]),
        "variant": str(variant),
        "inner_partition_key": str(entry["inner_partition_key"]),
        "held_scan_aliases": list(held),
        "n_fit_rows": n_train,
        "n_features": int(state["n_features"]),
        "design_dimension": int(state["design_dimension"]),
        "rank": int(state["rank"]),
        "feature_zero_variance_count": int(np.sum(state["zero_variance_columns"])),
        "selected_alpha_normalized_A": sel_a,
        "achieved_df_A": achieved_df_a,
        "alpha_actual_A": float(sel_a * n_train),
        "alpha_normalized_C": float(mapping_c["alpha_normalized"]),
        "alpha_actual_C": float(mapping_c["alpha_actual"]),
        "achieved_df_C": float(mapping_c["achieved_df"]),
        "target_df_C": float(mapping_c["target_df"]),
        "target_rel_error_C": float(mapping_c["target_rel_error"]),
        "inner_curves_extended": {str(a): float(inner["alpha_curve_by_string"][str(a)]) for a in ALPHA_GRID_EXTENDED},
        "inner_fold_best_agrees_fraction": float(inner["inner_fold_best_agrees_fraction"]),
        "inner_fold_count": int(len(inner["inner_folds"])),
        "tie_rule": str(inner["tie_rule"]),
        "alpha_upper_boundary_hit_A": bool(sel_a == ALPHA_GRID_EXTENDED[-1]),
        "alpha_historical_upper_boundary_hit_A": bool(sel_a == ALPHA_GRID_EXTENDED[10]),
        "alpha_lower_boundary_hit_A": bool(sel_a == ALPHA_GRID_EXTENDED[0]),
    }
    out = {
        "meta": common_meta,
        "predictions": {"A": preds_a, "C": preds_c},
        "parameters": {
            "A": {"coef": params_a["coef"], "intercept": params_a["intercept"]},
            "C": {"coef": params_c["coef"], "intercept": params_c["intercept"]},
        },
        "state": state if return_state else None,
        "segments": segments if return_state else None,
        "inner": inner if return_state else None,
    }
    return out


def ess_k10_timeseries_matrix(X: np.ndarray, *, K: int = 10) -> dict[str, Any]:
    """P6-D Bartlett/Newey-West K10 ESS per column of a (T, n_series) matrix."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < K + 2:
        raise E4Error("ESS series matrix shape invalid")
    T = int(arr.shape[0])
    centered = arr - arr.mean(axis=0, keepdims=True)
    denom = np.sum(centered * centered, axis=0)
    nonconstant = denom > 1e-24
    rho = np.zeros((K, arr.shape[1]), dtype=np.float64)
    for k in range(1, K + 1):
        num = np.sum(centered[: T - k] * centered[k:], axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            rho[k - 1] = np.where(nonconstant, num / np.where(nonconstant, denom, 1.0), 0.0)
    weights = 1.0 - np.arange(1, K + 1, dtype=np.float64) / (K + 1.0)
    tau_raw = 1.0 + 2.0 * (weights[:, None] * rho).sum(axis=0)
    tau_clamped = np.maximum(1.0, tau_raw)
    ess = np.where(nonconstant, T / tau_clamped, np.nan)
    return {
        "T": T,
        "K": int(K),
        "ess_clamped": ess,
        "tau_clamped": tau_clamped,
        "nonconstant": nonconstant,
        "ess_mean_nonconstant": float(np.nanmean(ess)) if np.any(nonconstant) else float("nan"),
        "ess_median_nonconstant": float(np.nanmedian(ess)) if np.any(nonconstant) else float("nan"),
        "ess_over_T_mean": float(np.nanmean(ess) / T) if np.any(nonconstant) else float("nan"),
        "constant_roi_count": int(np.sum(~nonconstant)),
    }


def allocated_target_ess_k10(entry: Mapping[str, Any], targets: Mapping[str, np.ndarray], slot_to_alias: Mapping[int, str]) -> dict[str, Any]:
    """ESS of allocated target series: within-block ESS summed over separated blocks."""
    per_slot = []
    for seg in entry["slot_blocks"]:
        slot = int(seg["slot"])
        alias = str(slot_to_alias[slot])
        Y = np.asarray(targets[alias], dtype=np.float64)
        block_means = []
        block_ess_values = []
        for b in seg["blocks"]:
            start, end = int(b["start"]), int(b["end_exclusive"])
            ess = ess_k10_timeseries_matrix(Y[start:end, :], K=10)
            vals = ess["ess_clamped"]
            block_means.append(float(np.nanmean(vals)))
            block_ess_values.extend([float(x) for x in vals if np.isfinite(x)])
        per_slot.append({
            "slot": slot,
            "n_blocks": len(seg["blocks"]),
            "allocated_frames": int(sum(int(b["length"]) for b in seg["blocks"])),
            "sum_within_block_mean_roi_ess": float(sum(block_means)),
            "mean_within_block_mean_roi_ess": float(np.mean(block_means)),
            "mean_within_block_ess_over_block_length": float(
                np.mean([m / int(b["length"]) for m, b in zip(block_means, seg["blocks"])])
            ),
            "block_mean_roi_ess_values": block_means,
        })
    return {
        "per_slot": per_slot,
        "condition_mean_sum_within_block_ess": float(np.mean([x["sum_within_block_mean_roi_ess"] for x in per_slot])),
        "condition_mean_within_block_ess_over_length": float(np.mean([x["mean_within_block_ess_over_block_length"] for x in per_slot])),
    }


def effective_rank_summary(singular_values: np.ndarray, n_fit: int) -> dict[str, float]:
    s = np.asarray(singular_values, dtype=np.float64)
    pos = s[s > 0]
    if pos.size == 0:
        raise E4Error("empty positive spectrum")
    lam = (pos * pos) / max(int(n_fit) - 1, 1)
    total = float(lam.sum())
    p = lam / total
    pr = float((total * total) / np.sum(lam * lam))
    entropy_erank = float(np.exp(-np.sum(p * np.log(np.where(p > 0, p, 1.0)))))
    return {
        "positive_rank": int(pos.size),
        "participation_ratio": pr,
        "entropy_erank": entropy_erank,
        "largest_singular_value": float(pos.max()),
        "smallest_positive_singular_value": float(pos.min()),
        "condition_number_positive": float(pos.max() / pos.min()),
        "leading_variance_fraction": float((pos.max() ** 2) / np.sum(s * s)),
    }


def summarize_condition_metric(
    per_draw_participant: np.ndarray,
    participants_sorted_anonymized: bool = True,
) -> dict[str, Any]:
    """Summarize shape (12 draws, 12 participants) into P6-B1-compatible fields."""
    arr = np.asarray(per_draw_participant, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != DRAWS or arr.shape[1] != 12:
        raise E4Error("per-draw participant array shape mismatch")
    participant_values = arr.mean(axis=0)
    per_draw = arr.mean(axis=1)
    vals = np.sort(participant_values)
    return {
        "condition_mean": float(np.mean(participant_values)),
        "condition_participant_values_sorted_anonymized": [float(x) for x in vals],
        "condition_participant_sd_sample": float(np.std(participant_values, ddof=1)),
        "condition_draw_sd_sample": float(np.std(per_draw, ddof=1)),
        "per_draw_condition_mean": [float(x) for x in per_draw],
        "per_draw_participant_matrix": arr,
        "n_participants": 12,
        "n_draws": DRAWS,
    }
