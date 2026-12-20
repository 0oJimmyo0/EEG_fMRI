"""A1-E0R2 independent verification/replay. Imports no production acmmm modules.

Independently recomputes acquisition identities/headers, Protocol-R role-local
donor assignments from the pinned algorithm contract, data materialization
hashes and role wiring, six-class head/init/strict-load/512-D feature hashes
using pinned official SynIB source, probe-step/projection/quarantine invariants,
and resource accounting caps.
"""

from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import importlib
import importlib.util
import json
import math
import os
import pickle
import struct
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torchvision

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0r2"
)
E0_ROOT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0"
)
E0R_ROOT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0r"
)
DATA_ROOT = E0_ROOT / "crema_d_irony_alpha_1.0"
SYNIB_ROOT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/refs/SynIB"
)
MISSING_MANIFEST = E0R_ROOT / "derived/missing_original_audio_manifest_private_v1.json"
MISSING_MANIFEST_SHA = "9fea8cffbf0804fc67f3bc7501e92891f21e7607e3caa0284a570c5dfdd3f35d"
EXPECTED_PARQUET_SHA = {
    "alpha_1.0/train-00000-of-00002.parquet": "bceadde2685db85ae7207c0ce2b8dda3633ead1a866001630f4a2487e986e332",
    "alpha_1.0/train-00001-of-00002.parquet": "325e605a6967b1d7a1557d73a944875b9fdf9dcd57d866ecc7026a8c4d8bc53e",
    "alpha_1.0/validation-00000-of-00001.parquet": "ee698b35aabc65647fb8d98201435b03e8cd41a0fd901e235e1a9d5a30a41c0f",
}
CONTRADICTION_MAP = {0: [], 1: [2, 3, 4, 5], 2: [1], 3: [1], 4: [1], 5: [1]}
ALL_LABELS = ("NEU", "HAP", "SAD", "FEA", "DIS", "ANG", "SAR")
EXPECTED_SOURCE_HASHES = {
    "src/synib/models/crema_d/crema_backbone_fusion_models.py": "077bad63289011118c8e937bf24eea3d65d131316ae67e1e0c4be3a0b89aea99",
    "src/synib/models/model_utils/backbone.py": "27416fffc1e0a9bca8e1e9b5ea2c8fd3ffe0919980d4d386816a1555ab4eb322",
    "src/synib/models/model_utils/fusion_gates.py": "a39f8942e240fce7869cc1b8fe11310d85bdbc29c8c31cc0751d213e9fb955e1",
    "src/synib/models/vlm/synib_mask_model.py": "5d40c11f8440ba0426440a77c7792b24cb2d70440f8c82e426f40821a6efee49",
    "src/synib/training/pipeline/helpers/Loader.py": "afb09a9298390f3b7e8289936ae7f7bfadc55db2c33a93ef5d83135ea8344758",
    "src/synib/training/pipeline/helpers/Trainer.py": "a75c199ae6c0163dd6fb181aaa2b3ea38b6172287fbf5a84e4a4b53cc5e73091",
    "src/synib/training/pipeline/helpers/Monitor_n_Save.py": "db5bd994096cc3d1c250d24c7bda546fd4b480c0c660857f76edd41aff24358d",
    "src/synib/entrypoints/train.py": "f4bbac61babdfdfc8fa28fe35d60838c8ba9e0fa9e9f6e2570c3df8f806b019b",
    "src/synib/utils/schedulers/warmup_scheduler.py": "d99a9b872c7fc44c54fbd53b7de5f0517e17998ae02bd632457ca629165a1c4f",
    "src/synib/utils/system/deterministic.py": "08aef890c074fcd71441f18bdbb602a538b287e158c8791436254d4509cbbc05",
    "src/synib/mydatasets/Irony_Cremad/dataloader.py": "1f36527467b80897b28dad307e08e85ca65cc71be363d47d40e4a57c442e3d16",
    "run/configs/cremad/default.json": "2d012e7f11ea1aca74b1f4554925fc6194f89e32b650fd326c7d2c698ea8d890",
    "run/configs/cremad/uni_audio.json": "ea23d3e3a89da7b83a5d3652138ca011ad994842e18cbcf4fafae5853093515a",
    "run/configs/cremad/uni_video.json": "89f683daa5f8b9b3a446afc9e2b816c1cca002c5dab785961cabdd8e4a78d0ad",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def check(conds: list[bool], label: str) -> None:
    if not all(conds):
        raise ValueError(f"Replay check failed: {label}: {conds}")


def approx(a: float, b: float, tol: float, label: str) -> None:
    if not (np.isfinite(a) and np.isfinite(b) and abs(float(a) - float(b)) <= tol):
        raise ValueError(f"Replay numeric mismatch {label}: {a} vs {b} tol={tol}")


def parse_wav_header_bytes(b: bytes) -> dict[str, Any]:
    if len(b) < 44 or b[:4] != b"RIFF" or b[8:12] != b"WAVE":
        return {"valid": False}
    pos = 12
    fmt = None
    data_len = None
    while pos + 8 <= len(b):
        cid = b[pos : pos + 4]
        clen = struct.unpack_from("<I", b, pos + 4)[0]
        body = pos + 8
        if cid == b"fmt " and body + 16 <= len(b):
            af, ch, sr, br, ba, bits = struct.unpack_from("<HHIIHH", b, body)
            fmt = (af, ch, sr, bits)
        elif cid == b"data":
            data_len = int(clen)
            break
        pos = body + clen + (clen % 2)
    if fmt is None or data_len is None:
        return {"valid": False}
    af, ch, sr, bits = fmt
    valid = bool(af == 1 and ch == 1 and sr == 16000 and bits == 16 and data_len > 0 and data_len % 2 == 0)
    return {"valid": valid, "sample_rate": sr, "channels": ch, "bits": bits, "data_bytes": data_len, "n_samples": data_len // 2, "duration_seconds": float((data_len // 2) / 16000.0)}


def state_dict_sha256(model_or_sd) -> str:
    sd = model_or_sd.state_dict() if isinstance(model_or_sd, torch.nn.Module) else model_or_sd
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(np.asarray(t.numpy()).tobytes())
    return h.hexdigest()


def tensor_sha256(t: torch.Tensor) -> str:
    a = np.ascontiguousarray(t.detach().cpu().to(torch.float32).numpy())
    return sha256_bytes(a.tobytes())


def replay_r1(receipts: Path, stage: Path) -> dict[str, Any]:
    p_ptr = receipts / "A1E0R2_MISSING_AUDIO_POINTER_RECEIPT.json"
    p_acq = receipts / "A1E0R2_MISSING_AUDIO_ACQUISITION_RECEIPT.json"
    pub_ptr = json.loads(p_ptr.read_text())
    pub = json.loads(p_acq.read_text())
    check([pub["status"] == "ACQUIRED_AND_IDENTITY_VERIFIED"], "r1 acquisition status")
    # Manifest identity
    check([sha256_file(MISSING_MANIFEST) == MISSING_MANIFEST_SHA], "r1 manifest sha")
    manifest = json.loads(MISSING_MANIFEST.read_text())
    man_files = manifest["files"]
    check([len(man_files) == 716 and int(manifest["total_missing_files"]) == 716], "r1 manifest count")
    man_by_clip = {r["clip"]: r for r in man_files}
    check([len(man_by_clip) == 716], "r1 manifest clip unique")
    check([pub["manifest_sha256"] == MISSING_MANIFEST_SHA and pub_ptr["manifest_sha256"] == MISSING_MANIFEST_SHA], "r1 manifest sha public")
    # Provider/pointer stage
    check([pub_ptr["provider_repo"] == "CheyneyComputerScience/CREMA-D" and pub_ptr["provider_commit"] == "1658cd342dff90010aa843eaeebd53610a08b1dc"], "r1 pointer provider")
    check([pub["provider_repo"] == "CheyneyComputerScience/CREMA-D" and pub["provider_commit"] == "1658cd342dff90010aa843eaeebd53610a08b1dc"], "r1 acq provider")
    priv_ptr_path = stage / "reference_v1/missing_audio_pointer_resolution_private_v1.json"
    priv_ptr = json.loads(priv_ptr_path.read_text())
    check([sha256_file(priv_ptr_path) == pub_ptr["private_results_sha256"]], "r1 pointer private hash")
    priv_acq_path = stage / "reference_v1/missing_audio_acquisition_private_v1.json"
    priv = json.loads(priv_acq_path.read_text())
    check([sha256_file(priv_acq_path) == pub["private_results_sha256"]], "r1 acq private hash")
    check([sha256_file(p_ptr) == pub["pointer_receipt_sha256"]], "r1 pointer receipt hash linkage")
    check([pub["pointer_receipt_sha256"] == sha256_file(p_ptr) and priv["pointer_receipt_sha256"] == pub["pointer_receipt_sha256"]], "r1 pointer linkage private")
    check([priv["manifest_sha256"] == MISSING_MANIFEST_SHA and priv["provider_repo"] == pub["provider_repo"] and priv["provider_commit"] == pub["provider_commit"]], "r1 acq provider/manifest")
    check([priv["total_files"] == 716 and priv["all_size_match_pointer"] and priv["all_sha256_match_lfs_oid"] and priv["all_wav_valid_16k_mono_pcm16"]], "r1 acq private flags")
    # Pointer resolved files
    resolved = priv_ptr["resolved_files"]
    check([len(resolved) == 716 and priv_ptr["total_files"] == 716], "r1 pointer total")
    res_by_clip = {r["clip"]: r for r in resolved}
    check([len(res_by_clip) == 716 and set(res_by_clip) == set(man_by_clip)], "r1 pointer manifest set")
    check([priv_ptr["total_lfs_size_bytes"] == sum(int(r["lfs_size_bytes"]) for r in resolved) and len({r["lfs_oid_sha256"] for r in resolved}) == 716], "r1 pointer size/unique oid")
    check([pub_ptr["resolved_lfs_object_count"] == 716 and pub_ptr["total_lfs_size_bytes"] == priv_ptr["total_lfs_size_bytes"] and pub_ptr["unique_lfs_oid_count"] == 716 and pub_ptr["all_pointer_git_blob_sha1_verified"] is True and pub_ptr["pointer_stage_completed_before_payload_transfer"] is True], "r1 pointer receipt fields")
    check([pub_ptr["within_cap"] is True and priv_ptr["within_cap"] is True and priv_ptr["total_lfs_size_bytes"] <= 500000000], "r1 pointer cap")
    for r in resolved:
        m = man_by_clip[r["clip"]]
        check([r["split"] == m["split"] and r["provider_path"] == f"AudioWAV/{r['clip']}" and r["provider_commit"] == pub["provider_commit"]], "r1 pointer path/split")
    # Acquisition result exact files, headers, bytes, hashes, durations
    dest = stage / "missing_audio_716"
    on_disk = {p.name for p in dest.iterdir() if p.is_file()}
    check([len(on_disk) == 716 and on_disk == set(man_by_clip)], "r1 exact file set")
    files = priv["files"]
    check([len(files) == 716 and {r["clip"] for r in files} == set(man_by_clip)], "r1 private files set")
    total_bytes = 0
    by_split = {"train": {"files": 0, "bytes": 0}, "validation": {"files": 0, "bytes": 0}}
    durations = []
    checked = 0
    for r in files:
        clip = r["clip"]
        p = dest / clip
        b = p.read_bytes()
        wav = parse_wav_header_bytes(b)
        if not wav["valid"]:
            raise ValueError(f"Replay WAV invalid {r['clip']}")
        sha = sha256_bytes(b)
        size = len(b)
        ptr = res_by_clip[clip]
        check([r["destination_filename"] == clip and r["source_path"] == f"AudioWAV/{clip}"], "r1 file destination/path")
        check([size == int(r["bytes"]) == int(r["lfs_size_bytes"]) == int(ptr["lfs_size_bytes"]) and sha == r["sha256"] == r["lfs_oid_sha256"] == ptr["lfs_oid_sha256"]], "r1 file identity recompute")
        check([int(wav["sample_rate"]) == 16000 and int(wav["channels"]) == 1 and int(wav["bits"]) == 16 and int(wav["n_samples"]) == int(r["wav_n_samples"]) and r["wav_valid"] is True and int(r["wav_sample_rate"]) == 16000 and int(r["wav_channels"]) == 1 and int(r["wav_bits_per_sample"]) == 16], "r1 WAV recompute")
        approx(float(wav["duration_seconds"]), float(r["wav_duration_seconds"]), 1e-12, "r1 duration")
        durations.append(float(wav["duration_seconds"]))
        total_bytes += size
        by_split[r["split"]]["files"] += 1
        by_split[r["split"]]["bytes"] += size
        checked += 1
    check([total_bytes == 57263126 == int(pub["total_bytes"]) == int(priv["total_bytes"])], "r1 total bytes")
    check([by_split == {"train": {"files": 590, "bytes": 47011406}, "validation": {"files": 126, "bytes": 10251720}}], "r1 split bytes")
    check([pub["by_split"] == by_split and priv["by_split"] == by_split], "r1 split public/private")
    check([pub["exact_allowlist_files"] == 716 and pub["acquired_files"] == 716 and pub["all_size_match_pointer"] and pub["all_sha256_match_lfs_oid"] and pub["all_wav_valid_16k_mono_pcm16"]], "r1 receipt flags")
    check([pub["within_cap"] is True and total_bytes <= 500000000], "r1 payload cap")
    approx(float(np.mean(durations)), float(pub["duration_seconds"]["mean"]), 1e-9, "r1 duration mean")
    approx(float(np.min(durations)), float(pub["duration_seconds"]["min"]), 1e-12, "r1 duration min")
    approx(float(np.max(durations)), float(pub["duration_seconds"]["max"]), 1e-12, "r1 duration max")
    check([pub["selective_acquisition_no_clone"] is True and pub["other_alpha_configs_acquired"] is False and pub["confirmation_payload_acquired"] is False], "r1 acquisition scope")
    # Recompute missing identity set from authorized parquet metadata columns only.
    clips_by_split = {"train": set(), "validation": set()}
    audio_by_split = {"train": set(), "validation": set()}
    for split, rel in [
        ("train", "alpha_1.0/train-00000-of-00002.parquet"),
        ("train", "alpha_1.0/train-00001-of-00002.parquet"),
        ("validation", "alpha_1.0/validation-00000-of-00001.parquet"),
    ]:
        p = DATA_ROOT / rel
        check([sha256_file(p) == EXPECTED_PARQUET_SHA[rel]], f"r1 parquet hash {rel}")
        t = pq.read_table(p, columns=["clip", "audio_clip"])
        d = t.to_pydict()
        for i in range(len(d["clip"])):
            clips_by_split[split].add(str(d["clip"][i]))
            audio_by_split[split].add(str(d["audio_clip"][i]))
    check([len(clips_by_split["train"]) == 4043 and len(clips_by_split["validation"]) == 878], "r1 parquet clip counts")
    missing = {"train": clips_by_split["train"] - audio_by_split["train"], "validation": clips_by_split["validation"] - audio_by_split["validation"]}
    check([len(missing["train"]) == 590 and len(missing["validation"]) == 126 and len(missing["train"] | missing["validation"]) == 716], "r1 missing recompute counts")
    check([missing["train"] | missing["validation"] == on_disk], "r1 manifest set equals parquet missing recompute")
    check([all(man_by_clip[c]["split"] == sp for sp, cs in missing.items() for c in cs)], "r1 manifest split recompute")
    # Recovered parquet original audio count and missing target characterization.
    recovered = {c for sp in clips_by_split for c in clips_by_split[sp] if c in audio_by_split[sp]}
    check([len(recovered) == 4205], "r1 recovered count recompute")
    check([all(int(man_by_clip[c].get("is_ironic", 1)) == 1 for c in on_disk)], "r1 missing all ironic targets in manifest")
    # Public scrub
    raw = p_acq.read_text() + p_ptr.read_text()
    check(["AudioWAV/" not in raw and "_DFA_" not in raw and "_IEO_" not in raw and "_TSI_" not in raw], "r1 public receipt privacy")
    return {"passed": True, "files_rehashed": checked, "total_bytes": total_bytes, "missing_by_split": {"train": 590, "validation": 126}, "manifest_equals_parquet_missing": True}


def _connected_components(nodes: list[str], edges: list[tuple[str, str]]) -> list[list[str]]:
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


def _independent_official_donor(role_clips: list[str], base_labels: list[int], seed: int = 109):
    n = len(role_clips)
    labels_np = np.asarray(base_labels, dtype=np.int64)
    base_mask = labels_np != 6
    base_labels_only = labels_np[base_mask]
    if base_labels_only.size == 0:
        return list(range(n)), [int(x) for x in base_labels], np.zeros(n, dtype=bool)
    uniq, counts = np.unique(base_labels_only, return_counts=True)
    k = int(round(1.0 * float(np.mean(counts))))
    k = max(0, min(k, int(base_mask.sum())))
    idx_by_label = {int(l): np.where(labels_np == l)[0] for l in uniq.tolist()}
    candidates = np.where(base_mask)[0]
    candidates_t = torch.sort(torch.as_tensor(candidates, dtype=torch.long)).values
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    chosen = candidates_t[torch.randperm(candidates_t.numel(), generator=gen)][:k].cpu().numpy()
    ironic_mask = np.zeros(n, dtype=bool)
    ironic_mask[chosen] = True
    src = list(range(n))
    labels = [int(x) for x in base_labels]
    for idx in chosen:
        src_label = int(labels_np[idx])
        preferred = CONTRADICTION_MAP.get(src_label, [])
        pool = [idx_by_label[l] for l in preferred if l in idx_by_label]
        if pool:
            donor_candidates = np.concatenate(pool)
            donor_candidates = donor_candidates[donor_candidates != idx]
        else:
            donor_candidates = np.where(labels_np != src_label)[0]
            donor_candidates = donor_candidates[donor_candidates != idx]
        if donor_candidates.size == 0:
            ironic_mask[idx] = False
            continue
        donor_t = torch.sort(torch.as_tensor(donor_candidates, dtype=torch.long)).values
        dg = torch.Generator()
        dg.manual_seed(int(seed + int(idx)))
        donor_idx = int(donor_t[torch.randint(0, donor_t.numel(), (1,), generator=dg)].item())
        src[idx] = donor_idx
        labels[idx] = 6
    return src, labels, ironic_mask


def replay_r2(receipts: Path, stage: Path) -> dict[str, Any]:
    pub = json.loads((receipts / "A1E0R2_PROTOCOL_R_RECEIPT.json").read_text())
    priv_path = stage / "reference_v1/protocol_r_private_v1.json"
    priv = json.loads(priv_path.read_text())
    check([pub["status"] == "COMPLETED_PROTOCOL_R_FROZEN_AND_VERIFIED" and pub["all_gates_passed"] is True and all(pub["gates"].values())], "r2 gates")
    check([sha256_file(priv_path) == pub["private_results_sha256"]], "r2 private hash")
    manifest_path = stage / "role_dataset/protocol_r_role_manifest_private_v1.json"
    manifest = json.loads(manifest_path.read_text())
    check([sha256_file(manifest_path) == pub["private_role_manifest_sha256"] == priv["private_role_manifest_sha256"]], "r2 manifest hash")
    check([priv["all_gates_passed"] is True and all(priv["gates"].values())], "r2 private gates")
    rows = manifest["rows"]
    check([len(rows) == 4920 and int(manifest["total_rows"]) == 4920], "r2 total rows")
    check([int(priv["original_audio"]["total_clip_identities"]) == 4921 and int(priv["original_audio"]["parquet_recovered_original_audio"]) == 4205 and int(priv["original_audio"]["provider_selective_missing_audio"]) == 716 and int(priv["original_audio"]["missing_after_acquisition"]) == 0], "r2 original audio summary")
    check([manifest["all_original_audio_complete"] is True and priv["original_audio"]["all_wav_valid_16k_mono_pcm16"] is True], "r2 original audio flags")
    # Recompute full manifest rows hash as stored.
    rows_hash = sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode())
    check([rows_hash == manifest["manifest_rows_hash"] == priv["manifest_rows_hash"]], "r2 manifest rows hash")
    roles = ["source_train", "source_select", "source_assess", "development_assess"]
    role_rows: dict[str, list[dict[str, Any]]] = {}
    for role in roles:
        rr = [r for r in rows if r["role"] == role]
        rr.sort(key=lambda x: int(x["row_index_in_role"]))
        check([len(rr) > 0 and [int(x["row_index_in_role"]) for x in rr] == list(range(len(rr)))], f"r2 role order {role}")
        role_rows[role] = rr
    expected_counts = {"source_train": 2753, "source_select": 628, "source_assess": 661, "development_assess": 878}
    check([{r: len(role_rows[r]) for r in roles} == expected_counts], "r2 role counts")
    # Speaker partition from manifest and metadata-only disjointness
    speaker_roles = manifest["speaker_roles_private"]
    sp_counts = collections.Counter(speaker_roles.values())
    check([sp_counts["source_train"] == 43 and sp_counts["source_select"] == 10 and sp_counts["source_assess"] == 10 and sp_counts["development_assess"] == 14], "r2 speaker role counts")
    role_speaker_sets = {r: {sp for sp, rr in speaker_roles.items() if rr == r} for r in roles}
    overlap_speakers_max = 0
    for i in range(4):
        for j in range(i + 1, 4):
            overlap_speakers_max = max(overlap_speakers_max, len(role_speaker_sets[roles[i]] & role_speaker_sets[roles[j]]))
    check([overlap_speakers_max == 0], "r2 speaker disjointness")
    role_audio_speakers = {r: {row["audio_speaker_id"] for row in role_rows[r]} for r in roles}
    role_clips = {r: {row["video_clip_id"] for row in role_rows[r]} for r in roles}
    role_audio_sources = {r: {row["audio_source_clip_id"] for row in role_rows[r]} for r in roles}
    for fam_name, sets in [("video_speakers", role_speaker_sets), ("audio_speakers", role_audio_speakers), ("video_clips", role_clips), ("audio_source_clips", role_audio_sources)]:
        max_ov = 0
        for i in range(4):
            for j in range(i + 1, 4):
                max_ov = max(max_ov, len(sets[roles[i]] & sets[roles[j]]))
        check([max_ov == 0], f"r2 disjointness {fam_name}")
        check([pub["overlap_checks"][fam_name]["max_overlap"] == 0 and priv["overlap_checks"][fam_name]["max_overlap"] == 0], f"r2 overlap summary {fam_name}")
    # Acquired missing clip shas for original-audio kind verification.
    priv_acq = json.loads((stage / "reference_v1/missing_audio_acquisition_private_v1.json").read_text())
    acquired_sha = {r["clip"]: r["sha256"] for r in priv_acq["files"]}
    # Per-role independent official donor replay + statistics.
    for role in roles:
        rr = role_rows[role]
        clips = [row["video_clip_id"] for row in rr]
        base_labels = [int(row["original_emotion"]) for row in rr]
        src_idx, out_labels, ironic_mask = _independent_official_donor(clips, base_labels, seed=109)
        src_idx2, out_labels2, ironic_mask2 = _independent_official_donor(clips, base_labels, seed=109)
        check([src_idx == src_idx2 and out_labels == out_labels2 and np.array_equal(ironic_mask, ironic_mask2)], f"r2 donor deterministic {role}")
        donor_edges = []
        unique_donors = set()
        label_counts = collections.Counter()
        orig_counts = collections.Counter()
        ironic_count = 0
        for i, row in enumerate(rr):
            orig = int(row["original_emotion"])
            ironic = bool(ironic_mask[i])
            label = int(out_labels[i])
            donor_clip = clips[src_idx[i]]
            if bool(row["is_ironic"]) != ironic or int(row["label"]) != label or row["audio_source_clip_id"] != donor_clip:
                raise ValueError(f"Replay role donor assignment mismatch {role} row {i}")
            if row["video_speaker_id"] not in role_speaker_sets[role] or speaker_roles[row["video_speaker_id"]] != role:
                raise ValueError("Replay speaker role mismatch")
            if donor_clip not in role_clips[role] or speaker_roles[donor_clip.split("_")[0]] != role:
                raise ValueError("Replay donor closure mismatch")
            if not ironic:
                if label != orig or donor_clip != clips[i]:
                    raise ValueError("Replay non-ironic label/source mismatch")
                if row["donor_clip"] != "":
                    raise ValueError("Replay non-ironic donor_clip nonempty")
            else:
                if label != 6 or donor_clip == clips[i]:
                    raise ValueError("Replay ironic label/self-donor mismatch")
                donor_orig = int(rr[src_idx[i]]["original_emotion"])
                allowed = CONTRADICTION_MAP[orig]
                if allowed:
                    if donor_orig not in allowed:
                        raise ValueError("Replay contradiction map violation")
                elif donor_orig == orig:
                    raise ValueError("Replay NEU contradiction violation")
                if row["donor_clip"] != donor_clip:
                    raise ValueError("Replay donor_clip field mismatch")
                donor_edges.append((clips[i], donor_clip))
                unique_donors.add(donor_clip)
                ironic_count += 1
            label_counts[label] += 1
            orig_counts[orig] += 1
            # Original audio provenance
            if row["original_audio_kind"] == "provider_selective_missing_audio":
                if clips[i] not in acquired_sha or row["original_audio_sha256"] != acquired_sha[clips[i]]:
                    raise ValueError("Replay acquired original audio provenance mismatch")
            elif row["original_audio_kind"] == "parquet_recovered_original_audio":
                if clips[i] in acquired_sha:
                    raise ValueError("Replay recovered audio unexpectedly in acquired missing set")
            else:
                raise ValueError("Replay unknown original_audio_kind")
            if row["audio_source_original_kind"] != row["original_audio_kind"] or (not ironic and row["audio_source_original_sha256"] != row["original_audio_sha256"]):
                # donor source may be a different clip; check kind map by clip
                if row["audio_source_original_kind"] == "provider_selective_missing_audio":
                    if donor_clip not in acquired_sha or row["audio_source_original_sha256"] != acquired_sha[donor_clip]:
                        raise ValueError("Replay donor original audio provenance mismatch")
                elif donor_clip in acquired_sha:
                    raise ValueError("Replay donor recovered provenance mismatch")
        check([set(label_counts) == set(range(7)) and set(orig_counts) == set(range(6))], f"r2 7/6 class coverage {role}")
        expected_k = int(round(1.0 * float(np.mean(list(orig_counts.values())))))
        expected_k = max(0, min(expected_k, len(rr)))
        check([ironic_count == expected_k], f"r2 ironic count expected {role}")
        donor_freq = collections.Counter(r[1] for r in donor_edges)
        role_hash = sha256(json.dumps(rr, sort_keys=True, separators=(",", ":")).encode())
        order_hash = sha256("\n".join(clips).encode())
        pub_r = pub["role_results"][role]
        check([pub_r["n_rows"] == len(rr) and pub_r["n_speakers"] == len(role_speaker_sets[role]) and pub_r["video_speakers_count"] == len(role_speaker_sets[role]) and pub_r["audio_speakers_count"] == len(role_audio_speakers[role])], f"r2 role summary counts {role}")
        check([pub_r["label_counts"] == {ALL_LABELS[k]: int(label_counts[k]) for k in range(7)} and pub_r["original_emotion_counts"] == {ALL_LABELS[k]: int(orig_counts[k]) for k in range(6)}], f"r2 role label counts {role}")
        check([pub_r["ironic_rows"] == ironic_count and pub_r["target_k_expected"] == expected_k and pub_r["unique_donor_clips"] == len(unique_donors)], f"r2 role ironic/donor counts {role}")
        approx(float(pub_r["ironic_fraction"]), float(ironic_count / len(rr)), 1e-12, f"r2 ironic fraction {role}")
        check([pub_r["donor_frequency"] == {"min": int(min(donor_freq.values())) if donor_freq else 0, "max": int(max(donor_freq.values())) if donor_freq else 0, "mean": float(sum(donor_freq.values()) / len(donor_freq)) if donor_freq else 0.0}], f"r2 donor freq {role}")
        check([pub_r["role_clip_order_hash"] == order_hash and pub_r["role_manifest_rows_hash"] == role_hash], f"r2 role hashes {role}")
        check([pub_r["original_media_complete"] is True], f"r2 media complete {role}")
        kinds = collections.Counter(row["original_audio_kind"] for row in rr)
        check([pub_r["role_original_audio_kinds"]["parquet_recovered_original_audio"] == int(kinds["parquet_recovered_original_audio"]) and pub_r["role_original_audio_kinds"]["provider_selective_missing_audio"] == int(kinds["provider_selective_missing_audio"])], f"r2 audio kinds {role}")
        # speaker/clip donor components
        vsp = sorted({row["video_speaker_id"] for row in rr} | {row["audio_speaker_id"] for row in rr}, key=int)
        edges_sp = [(row["video_speaker_id"], row["audio_speaker_id"]) for row in rr if row["is_ironic"]]
        comps_sp = _connected_components(vsp, edges_sp)
        sizes_sp = sorted([len(c) for c in comps_sp], reverse=True)
        if pub_r["donor_speaker_components"] != {"n_components": len(comps_sp), "sizes_sorted": sizes_sp}:
            raise ValueError(f"Replay speaker component mismatch {role}")
        clip_nodes = sorted(role_clips[role])
        edges_clip = [(row["video_clip_id"], row["audio_source_clip_id"]) for row in rr if row["is_ironic"]]
        comps_clip = _connected_components(clip_nodes, edges_clip)
        if pub_r["clip_donor_components"] != {"n_components": len(comps_clip), "singletons": int(sum(1 for c in comps_clip if len(c) == 1)), "largest": int(max(len(c) for c in comps_clip))}:
            raise ValueError(f"Replay clip component mismatch {role}")
    # Excluded zero-frame row metadata
    ex = manifest["excluded_row_metadata_private"]
    check([int(ex["frame_count"]) == 0 and int(ex["label"]) == 6 and int(ex["original_emotion"]) == 0 and int(ex["is_ironic"]) == 1 and ex["split"] == "train"], "r2 excluded zero-frame metadata")
    # Protocol R vs Protocol O comparison recomputed and tied to preserved E0 receipt.
    src_roles = ["source_train", "source_select", "source_assess"]
    r_src_counts = {k: sum(pub["role_results"][r]["original_emotion_counts"][k] for r in src_roles) for k in ALL_LABELS[:6]}
    r_src_labels = {k: sum(pub["role_results"][r]["label_counts"][k] for r in src_roles) for k in ALL_LABELS}
    r_src_ironic = sum(pub["role_results"][r]["ironic_rows"] for r in src_roles)
    r_src_rows = sum(pub["role_results"][r]["n_rows"] for r in src_roles)
    r_src_unique_donors = sum(pub["role_results"][r]["unique_donor_clips"] for r in src_roles)
    e0 = json.loads((receipts / "A1E0_DONOR_GRAPH_AUDIT_RECEIPT.json").read_text())
    o_train = e0["split_summary"]["train"]
    o_val = e0["split_summary"]["validation"]
    vo = pub["protocol_r_vs_protocol_o"]
    check([int(o_train["rows"]) == 4043 and int(o_val["rows"]) == 878], "r2 E0 O rows")
    check([int(vo["protocol_o_train_rows"]) == int(o_train["rows"]) and int(vo["protocol_r_source_roles_rows_total"]) == r_src_rows == 4042 and int(vo["row_difference_source_total_minus_o_train"]) == r_src_rows - int(o_train["rows"]) == -1], "r2 vs O source rows")
    check([int(vo["protocol_o_validation_rows"]) == int(o_val["rows"]) == 878 and int(vo["protocol_r_development_rows"]) == 878 and int(vo["row_difference_dev_minus_o_val"]) == 0], "r2 vs O dev rows")
    check([vo["protocol_o_train_label_counts"] == o_train["label_counts"] and vo["protocol_o_validation_label_counts"] == o_val["label_counts"]], "r2 vs O O labels")
    check([vo["protocol_r_source_combined_label_counts"] == r_src_labels and vo["protocol_r_development_label_counts"] == pub["role_results"]["development_assess"]["label_counts"]], "r2 vs O R labels")
    check([vo["protocol_o_train_original_emotion_counts"] == o_train["original_emotion_counts"] and vo["protocol_o_validation_original_emotion_counts"] == o_val["original_emotion_counts"] and vo["protocol_r_source_combined_original_emotion_counts"] == r_src_counts and vo["protocol_r_development_original_emotion_counts"] == pub["role_results"]["development_assess"]["original_emotion_counts"]], "r2 vs O orig counts")
    check([int(vo["protocol_o_train_ironic_rows"]) == int(o_train["ironic_rows"]) and int(vo["protocol_r_source_combined_ironic_rows"]) == r_src_ironic == 674 and int(vo["protocol_o_validation_ironic_rows"]) == int(o_val["ironic_rows"]) and int(vo["protocol_r_development_ironic_rows"]) == 146], "r2 vs O ironic")
    approx(float(vo["protocol_o_train_ironic_fraction"]), float(o_train["ironic_fraction"]), 1e-12, "r2 vs O train fraction")
    approx(float(vo["protocol_r_source_combined_ironic_fraction"]), float(r_src_ironic / r_src_rows), 1e-12, "r2 vs O R fraction")
    check([int(vo["protocol_o_train_unique_donor_clips"]) == int(o_train["unique_donor_clips"]) and int(vo["protocol_r_source_combined_unique_donor_clips"]) == r_src_unique_donors], "r2 vs O unique donors")
    check([vo["protocol_o_train_donor_frequency"] == o_train["donor_clip_frequency"] and vo["protocol_o_validation_donor_frequency"] == o_val["donor_clip_frequency"]], "r2 vs O donor frequencies")
    check([vo["protocol_r_role_donor_frequency"] == {r: pub["role_results"][r]["donor_frequency"] for r in roles}], "r2 vs O R donor freq")
    check([vo["protocol_o_speaker_donor_graph"] == {"train": {"n_components": 1, "n_speakers": 63}, "validation": {"n_components": 1, "n_speakers": 14}}], "r2 vs O O speaker graphs")
    check([vo["protocol_r_role_donor_speaker_graphs"] == {r: pub["role_results"][r]["donor_speaker_components"] for r in roles}], "r2 vs O R speaker graphs")
    check([vo["protocol_r_role_clip_donor_graphs"] == {r: pub["role_results"][r]["clip_donor_components"] for r in roles}], "r2 vs O R clip graphs")
    check([vo["excluded_zero_frame_row_removed_before_protocol_r_donor_generation"] is True and vo["protocol_o_preserved_unchanged"] is True], "r2 vs O flags")
    # Public scrub
    raw = (receipts / "A1E0R2_PROTOCOL_R_RECEIPT.json").read_text()
    check(["speaker_roles_private" not in raw and "_DFA_" not in raw and "_IEO_" not in raw and "_TSI_" not in raw and "AudioWAV/" not in raw], "r2 public scrub")
    return {"passed": True, "role_rows": expected_counts, "donor_rows_replayed": 4920, "original_audio_kinds_verified": True, "protocol_o_comparison_verified": True}


def replay_r3_data(receipts: Path, stage: Path) -> dict[str, Any]:
    pub = json.loads((receipts / "A1E0R2_PROBE_DATA_RECEIPT.json").read_text())
    priv_path = stage / "reference_v1/probe_data_materialization_private_v1.json"
    priv = json.loads(priv_path.read_text())
    check([pub["status"] == "MATERIALIZED_SOURCE_TRAIN_SOURCE_SELECT_ONLY" and sha256_file(priv_path) == pub["private_results_sha256"]], "r3 data receipt/hash")
    protocol_pub = json.loads((receipts / "A1E0R2_PROTOCOL_R_RECEIPT.json").read_text())
    manifest_path = stage / "role_dataset/protocol_r_role_manifest_private_v1.json"
    protocol_manifest = json.loads(manifest_path.read_text())
    manifest_sha = sha256_file(manifest_path)
    check([pub["protocol_role_manifest_sha256"] == protocol_pub["private_role_manifest_sha256"] == manifest_sha == priv["protocol_role_manifest_sha256"]], "r3 data manifest linkage")
    check([pub["roles_materialized"] == ["source_train", "source_select"] and pub["roles_not_materialized"] == ["source_assess", "development_assess"] and priv["roles_materialized"] == ["source_train", "source_select"] and priv["roles_not_materialized"] == ["source_assess", "development_assess"]], "r3 data role scope")
    check([pub["source_train_rows"] == 2753 and pub["source_select_rows"] == 628 and priv["source_train_rows"] == 2753 and priv["source_select_rows"] == 628], "r3 data role counts")
    media_root = Path(priv["media_root"])
    assets_root = Path(priv["assets_root"])
    split_path = Path(priv["split_metadata_path"])
    norm_path = Path(priv["source_train_only_wav_norm_path"])
    check([sha256_file(split_path) == priv["split_metadata_sha256"] == pub["split_metadata_sha256"]], "r3 split metadata hash")
    check([sha256_file(norm_path) == priv["source_train_only_wav_norm_sha256"] == pub["source_train_only_wav_norm_sha256"]], "r3 source_train norm hash")
    check([int(pub["source_train_only_wav_norm_rows"]) == 2753 and int(priv["source_train_only_wav_norm_rows"]) == 2753], "r3 norm rows")
    # Recompute complete media file manifest hash/size/count.
    entries = []
    total_bytes = 0
    for p in sorted(x for x in media_root.rglob("*") if x.is_file()):
        sz = p.stat().st_size
        total_bytes += sz
        entries.append({"relpath": str(p.relative_to(media_root)), "bytes": sz, "sha256": sha256_file(p)})
    manifest_hash = sha256(json.dumps(entries, sort_keys=True, separators=(",", ":")).encode())
    check([len(entries) == int(pub["file_count"]) == 24011 and total_bytes == int(pub["total_bytes"]) == 608294235 and manifest_hash == pub["media_files_manifest_sha256"] == priv["media_files_manifest_sha256"]], "r3 media files recompute")
    # Split metadata and role wiring
    splits = json.loads(split_path.read_text())
    check([set(splits) == {"1"} and splits["1"]["test"] == []], "r3 split test empty")
    md_train = [x.split("-")[0] for x in splits["1"]["train"]]
    md_val = [x.split("-")[0] for x in splits["1"]["val"]]
    rows_by_role = {r: sorted([x for x in protocol_manifest["rows"] if x["role"] == r], key=lambda x: int(x["row_index_in_role"])) for r in ("source_train", "source_select", "source_assess", "development_assess")}
    check([md_train == [r["video_clip_id"] for r in rows_by_role["source_train"]], md_val == [r["video_clip_id"] for r in rows_by_role["source_select"]]], "r3 split order/role identity")
    allowed = set(md_train) | set(md_val)
    forbidden = {r["video_clip_id"] for r in rows_by_role["source_assess"] + rows_by_role["development_assess"]}
    check([len(allowed) == 3381 and len(set(md_train) & set(md_val)) == 0 and len(allowed & forbidden) == 0], "r3 allowed/forbidden sets")
    # Audio/video/face sets and frame counts
    audio_files = {p.name for p in (media_root / "AudioWAV").glob("*.wav")}
    video_dirs = {p.name for p in (media_root / "Image-01-FPS").iterdir() if p.is_dir()}
    face_files = {p.name for p in (media_root / "Face_features").glob("*.npy")}
    expected_uids = {c.rsplit(".wav", 1)[0] for c in allowed}
    check([audio_files == allowed and len(audio_files) == 3381 and video_dirs == expected_uids and len(video_dirs) == 3381 and face_files == {u + ".npy" for u in expected_uids} and len(face_files) == 3381], "r3 media sets")
    check([not (set(audio_files) & forbidden)], "r3 no forbidden audio files")
    train_frames = [len(list((media_root / "Image-01-FPS" / c.rsplit(".wav", 1)[0]).iterdir())) for c in md_train]
    val_frames = [len(list((media_root / "Image-01-FPS" / c.rsplit(".wav", 1)[0]).iterdir())) for c in md_val]
    check([min(train_frames) == pub["frame_count_summary_source_train"]["min"] == 3 and max(train_frames) == pub["frame_count_summary_source_train"]["max"] == 10], "r3 train frame summary")
    check([min(val_frames) == pub["frame_count_summary_source_select"]["min"] == 1 and max(val_frames) == pub["frame_count_summary_source_select"]["max"] == 124], "r3 val frame summary")
    # Audio kind counts and source_train-only norm differs from official fold0.
    train_kinds = collections.Counter(r["original_audio_kind"] for r in rows_by_role["source_train"])
    val_kinds = collections.Counter(r["original_audio_kind"] for r in rows_by_role["source_select"])
    check([pub["source_train_audio_original_kinds"] == dict(train_kinds) and pub["source_select_audio_original_kinds"] == dict(val_kinds)], "r3 audio original kinds")
    with open(norm_path, "rb") as f:
        src_norm = pickle.loads(f.read())
    with open(SYNIB_ROOT / "src/synib/mydatasets/Irony_Cremad/assets/norms/wav_norm_22050_fold0.pkl", "rb") as f:
        off_norm = pickle.loads(f.read())
    check([all(np.isfinite(float(src_norm[k])) for k in ("mean", "std", "max_duration"))], "r3 norm finite")
    check([not (abs(float(src_norm["mean"]) - float(off_norm["mean"])) < 1e-15 and abs(float(src_norm["std"]) - float(off_norm["std"])) < 1e-15)], "r3 norm not official fold0 reuse")
    check([pub["official_dataloader_sha256"] == EXPECTED_SOURCE_HASHES["src/synib/mydatasets/Irony_Cremad/dataloader.py"]], "r3 dataloader hash")
    return {"passed": True, "files_rehashed": len(entries), "total_bytes": total_bytes, "roles_source_train_source_select_only": True, "norm_source_train_only_distinct": True}


def _install_stubs_and_load_sources() -> dict[str, Any]:
    stubs: dict[str, str] = {}
    if importlib.util.find_spec("wandb") is None:
        m = types.ModuleType("wandb")
        class _W:
            class Image:
                def __init__(self, *a, **k):
                    pass
        def _noop(*a, **k):
            return None
        m.log = m.init = m.finish = m.watch = _noop
        m.Image = _W.Image
        sys.modules["wandb"] = m
        stubs["wandb"] = "noop"
    if importlib.util.find_spec("peft") is None:
        m = types.ModuleType("peft")
        class LoraConfig:
            pass
        class TaskType:
            pass
        m.LoraConfig = LoraConfig
        m.TaskType = TaskType
        m.get_peft_model = lambda model, *a, **k: model
        sys.modules["peft"] = m
        stubs["peft"] = "noop"
    if importlib.util.find_spec("transformers") is None:
        m = types.ModuleType("transformers")
        class _Dummy:
            def __init__(self, *a, **k):
                pass
        for n in ("AutoModel", "AutoTokenizer", "AutoConfig", "BertModel", "BertConfig"):
            setattr(m, n, _Dummy)
        sys.modules["transformers"] = m
        stubs["transformers"] = "noop"
    if importlib.util.find_spec("accelerate") is None:
        m = types.ModuleType("accelerate")
        um = types.ModuleType("accelerate.utils")
        um.set_seed = lambda seed: None
        m.utils = um
        sys.modules["accelerate"] = m
        sys.modules["accelerate.utils"] = um
        stubs["accelerate"] = "noop-set-seed"
    src = SYNIB_ROOT / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    base = src / "synib"
    for pkg, rel in (
        ("synib", ""),
        ("synib.models", "models"),
        ("synib.models.model_utils", "models/model_utils"),
        ("synib.models.vlm", "models/vlm"),
        ("synib.models.crema_d", "models/crema_d"),
    ):
        p = base / rel if rel else base
        m = types.ModuleType(pkg)
        m.__path__ = [str(p)]
        m.__package__ = pkg
        sys.modules[pkg] = m
    for mn in (
        "synib.models.model_utils.backbone",
        "synib.models.model_utils.fusion_gates",
        "synib.models.vlm.synib_mask_model",
        "synib.models.crema_d.crema_backbone_fusion_models",
    ):
        sys.modules.pop(mn, None)
    crema = importlib.import_module("synib.models.crema_d.crema_backbone_fusion_models")
    dl_path = (SYNIB_ROOT / "src/synib/mydatasets/Irony_Cremad/dataloader.py").resolve()
    dl_mod = types.ModuleType("replay_official_irony_dataloader")
    dl_mod.__file__ = str(dl_path)
    sys.modules["replay_official_irony_dataloader"] = dl_mod
    exec(compile(dl_path.read_text(encoding="utf-8"), str(dl_path), "exec"), dl_mod.__dict__)
    det_path = (SYNIB_ROOT / "src/synib/utils/system/deterministic.py").resolve()
    det_mod = types.ModuleType("replay_official_deterministic")
    det_mod.__file__ = str(det_path)
    sys.modules["replay_official_deterministic"] = det_mod
    exec(compile(det_path.read_text(encoding="utf-8"), str(det_path), "exec"), det_mod.__dict__)
    return {"crema": crema, "dataloader": dl_mod, "deterministic": det_mod.deterministic, "stubs": stubs}


def _merge_configs(default: dict[str, Any], method: dict[str, Any]) -> dict[str, Any]:
    import copy
    out = copy.deepcopy(default)
    for k, v in method.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _merge_configs(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _make_args(cfg_model: dict[str, Any], num_classes: int):
    from easydict import EasyDict
    return EasyDict({
        "d_model": int(cfg_model["args"]["d_model"]),
        "num_classes": int(num_classes),
        "fc_inner": int(cfg_model["args"]["fc_inner"]),
        "dropout": float(cfg_model["args"]["dropout"]),
        "clip_grad": bool(cfg_model["args"].get("clip_grad", False)),
        "bias_infusion": {"method": False},
        "multi_loss": {"multi_supervised_w": {"combined": 1, "c": 0, "g": 0}},
    })


def replay_r3_qualification(receipts: Path, stage: Path, sources: dict[str, Any]) -> dict[str, Any]:
    from easydict import EasyDict
    pub = json.loads((receipts / "A1E0R2_BACKBONE_QUALIFICATION_RECEIPT.json").read_text())
    priv_path = stage / "reference_v1/backbone_qualification_private_v1.json"
    priv = json.loads(priv_path.read_text())
    check([pub["status"] == "QUALIFIED_SOURCE_ONLY_SIX_CLASS_UNIMODAL_HEAD_INIT_LOAD_AND_512D_EXTRACTION" and pub["all_gates_passed"] is True and all(pub["gates"].values()) and sha256_file(priv_path) == pub["private_results_sha256"]], "r3 qual status/hash")
    # Actual source hashes equal expected and receipt.
    for rel, exp in EXPECTED_SOURCE_HASHES.items():
        check([sha256_file(SYNIB_ROOT / rel) == exp == pub["source_hashes"][rel] == priv["source_hashes"][rel]], f"r3 qual source hash {rel}")
    env = pub["environment"]
    check([env["torch"] == torch.__version__ and env["torchvision"] == torchvision.__version__ and env["numpy"] == np.__version__, "/paper_a-a1e0r/envs/native_preproc/" in env["python"]], "r3 qual environment")
    check([priv["all_gates_passed"] is True and all(priv["gates"].values())], "r3 qual private gates")
    protocol_pub = json.loads((receipts / "A1E0R2_PROTOCOL_R_RECEIPT.json").read_text())
    data_pub = json.loads((receipts / "A1E0R2_PROBE_DATA_RECEIPT.json").read_text())
    data_priv_path = stage / "reference_v1/probe_data_materialization_private_v1.json"
    data_priv = json.loads(data_priv_path.read_text())
    check([pub["protocol_role_manifest_sha256"] == protocol_pub["private_role_manifest_sha256"] == priv["protocol_role_manifest_sha256"]], "r3 qual protocol manifest linkage")
    check([pub["probe_data_receipt_sha256"] == sha256_file(receipts / "A1E0R2_PROBE_DATA_RECEIPT.json")], "r3 qual probe data receipt hash")
    check([priv["probe_data_private_results_sha256"] == sha256_file(data_priv_path) == data_pub["private_results_sha256"]], "r3 qual probe data private hash")
    media_root = Path(data_priv["media_root"])
    assets_root = Path(data_priv["assets_root"])
    norm_path = Path(data_priv["source_train_only_wav_norm_path"])
    split_path = Path(data_priv["split_metadata_path"])
    cfg = EasyDict({
        "training_params": {"seed": 0},
        "dataset": {
            "assets_root": str(assets_root),
            "data_roots": str(media_root),
            "norm_wav_path": str(norm_path),
            "norm": False,
            "return_data": {"video": True, "spectrogram": True, "audio": False, "face": False},
            "data_split": {"method": "non_inclusive", "fold": 0},
            "fps": 1,
            "sampling_rate": 22050,
            "num_frame": 3,
            "ironic_rate": 0.0,
            "ironic_label_name": "SARCASM",
            "ironic_modes": ["train", "val"],
        },
    })
    dl = sources["dataloader"]
    ds_train = dl.IronyCremadDataset(config=cfg, mode="train")
    ds_val = dl.IronyCremadDataset(config=cfg, mode="val")
    ds_test = dl.IronyCremadDataset(config=cfg, mode="test")
    check([len(ds_train) == 2753 and len(ds_val) == 628 and len(ds_test) == 0], "r3 qual dataset lengths")
    check([set(ds_train.label) == set(range(6)) and set(ds_val.label) == set(range(6)) and int(ds_train.ironic_mask.sum()) == 0 and int(ds_val.ironic_mask.sum()) == 0], "r3 qual source-only labels/irony")
    check([np.array_equal(ds_train.audio_src_index, np.arange(len(ds_train))) and np.array_equal(ds_val.audio_src_index, np.arange(len(ds_val)))], "r3 qual donor identity")
    sw = pub["split_wiring"]
    check([sw["source_train_len"] == 2753 and sw["source_select_len"] == 628 and sw["test_len"] == 0 and sw["roles_materialized"] == ["source_train", "source_select"] and sw["roles_not_materialized"] == ["source_assess", "development_assess"]], "r3 qual split wiring counts")
    check([sw["split_metadata_sha256"] == sha256_file(split_path) and sw["source_train_only_wav_norm"]["sha256"] == sha256_file(norm_path)], "r3 qual split/norm hashes")
    check([sw["source_train_labels"] == sorted(set(int(x) for x in ds_train.label)) == [0, 1, 2, 3, 4, 5] and sw["source_select_labels"] == sorted(set(int(x) for x in ds_val.label)) == [0, 1, 2, 3, 4, 5]], "r3 qual labels sets")
    check([sw["source_train_label_counts"] == {str(k): int(v) for k, v in sorted(collections.Counter(int(x) for x in ds_train.label).items())} and sw["source_select_label_counts"] == {str(k): int(v) for k, v in sorted(collections.Counter(int(x) for x in ds_val.label).items())}], "r3 qual label counts")
    with open(norm_path, "rb") as f:
        src_norm = pickle.loads(f.read())
    with open(SYNIB_ROOT / "src/synib/mydatasets/Irony_Cremad/assets/norms/wav_norm_22050_fold0.pkl", "rb") as f:
        off_norm = pickle.loads(f.read())
    sn = sw["source_train_only_wav_norm"]
    approx(float(sn["mean"]), float(src_norm["mean"]), 1e-15, "r3 qual norm mean")
    approx(float(sn["std"]), float(src_norm["std"]), 1e-15, "r3 qual norm std")
    approx(float(sn["max_duration"]), float(src_norm["max_duration"]), 1e-15, "r3 qual norm maxdur")
    approx(float(sn["diff_vs_official_fold0_norm"]["mean_abs_diff_vs_official_fold0"]), abs(float(src_norm["mean"]) - float(off_norm["mean"])), 1e-15, "r3 qual norm diff mean")
    approx(float(sn["diff_vs_official_fold0_norm"]["std_abs_diff_vs_official_fold0"]), abs(float(src_norm["std"]) - float(off_norm["std"])), 1e-15, "r3 qual norm diff std")
    check([sn["not_reused_official_full_fold_norm"] is True and sn["rows_used"] == 2753], "r3 qual norm flags")
    default_cfg = json.loads((SYNIB_ROOT / "run/configs/cremad/default.json").read_text())
    merged = {
        "audio": _merge_configs(default_cfg, json.loads((SYNIB_ROOT / "run/configs/cremad/uni_audio.json").read_text())),
        "video": _merge_configs(default_cfg, json.loads((SYNIB_ROOT / "run/configs/cremad/uni_video.json").read_text())),
    }
    crema = sources["crema"]
    deterministic = sources["deterministic"]
    # Recompute model structure, deterministic initialization hashes, strict cross-head failures.
    replayed_feature_hashes = {}
    for modality, cls_name in (("audio", "Audio_ResNet"), ("video", "Video_ResNet")):
        cfg_model = merged[modality]["model"]
        check([cfg_model["args"]["num_classes"] == 7], "r3 qual official config 7")
        model_cls = getattr(crema, cls_name)
        deterministic(0)
        m6 = model_cls(args=_make_args(cfg_model, 6), encs=[])
        sd6 = m6.state_dict()
        deterministic(0)
        m6r = model_cls(args=_make_args(cfg_model, 6), encs=[])
        sd6r = m6r.state_dict()
        deterministic(109)
        m6_109 = model_cls(args=_make_args(cfg_model, 6), encs=[])
        sd6_109 = m6_109.state_dict()
        deterministic(109)
        m7 = model_cls(args=_make_args(cfg_model, 7), encs=[])
        sd7 = m7.state_dict()
        check([all(torch.equal(sd6[k], sd6r[k]) for k in sd6) and any(not torch.equal(sd6[k], sd6_109[k]) for k in sd6)], "r3 qual deterministic init replay")
        ih = pub["initialization_hashes"][modality]
        check([state_dict_sha256(sd6) == ih["seed0_state_sha256"] and state_dict_sha256(sd6_109) == ih["seed109_state_sha256"] and state_dict_sha256(sd7) == ih["seed109_7class_state_sha256"]], "r3 qual init hashes replay")
        head_key_w = "aclassifier.weight" if modality == "audio" else "vclassifier.0.weight"
        head_key_b = "aclassifier.bias" if modality == "audio" else "vclassifier.0.bias"
        sc = pub["strict_checkpoint_checks"][modality]
        check([len(sd6) == 122 and len(sd7) == 122 and tuple(sd6[head_key_w].shape) == (6, 512) and tuple(sd6[head_key_b].shape) == (6,) and tuple(sd7[head_key_w].shape) == (7, 512) and tuple(sd7[head_key_b].shape) == (7,)], "r3 qual head shapes replay")
        params6 = sum(p.numel() for p in m6.parameters())
        params7 = sum(p.numel() for p in m7.parameters())
        check([params6 == sc["params_six"] and params7 == sc["params_seven"] and params7 - params6 == sc["param_delta_7_minus_6"] == 513], "r3 qual params replay")
        backbone6 = {k: tuple(v.shape) for k, v in sd6.items() if k not in (head_key_w, head_key_b)}
        backbone7 = {k: tuple(v.shape) for k, v in sd7.items() if k not in (head_key_w, head_key_b)}
        check([backbone6 == backbone7 and sc["backbone_keys_identical_between_6_and_7"] is True], "r3 qual backbone keys replay")
        for target, sd in ((m7, sd6), (m6, sd7)):
            failed = False
            try:
                target.load_state_dict(sd, strict=True)
            except RuntimeError:
                failed = True
            check([failed], "r3 qual cross-head strict fail replay")
        # Feature hashes recomputed from deterministic seed0 model on first batch of each role.
        deterministic(0)
        ext_model = model_cls(args=_make_args(cfg_model, 6), encs=[])
        ext_model.eval()
        feat_store: dict[str, torch.Tensor] = {}
        pred_store: dict[str, torch.Tensor] = {}
        for role_name, ds_role in (("train", ds_train), ("val", ds_val)):
            loader = torch.utils.data.DataLoader(ds_role, batch_size=4, shuffle=False, num_workers=0, collate_fn=dl.collate_fn_padd)
            batch = next(iter(loader))
            with torch.no_grad():
                out1 = ext_model(batch["data"], label=batch["label"], return_features=True, current_step=0, current_epoch=0)
                feat = out1["features"]["combined"].detach().cpu().clone()
                pred = out1["preds"]["combined"].detach().cpu().clone()
                out2 = ext_model(batch["data"], label=batch["label"], return_features=True, current_step=0, current_epoch=0)
                feat2 = out2["features"]["combined"].detach().cpu().clone()
            fe = pub["feature_extraction"][modality][role_name]
            check([tuple(feat.shape) == (4, 512) and tuple(pred.shape) == (4, 6) and torch.isfinite(feat).all() and torch.equal(feat, feat2) and tensor_sha256(feat) == fe["feature_sha256_first_batch"]], f"r3 qual feature replay {modality} {role_name}")
            check([fe["batch_size"] == 4 and fe["rows_in_role"] == len(ds_role) and fe["feature_finite"] is True and fe["repeat_max_abs_diff"] == 0.0 and fe["classifier_input_equals_features_max_abs_diff"] == 0.0 and fe["no_scoring_performed"] is True], f"r3 qual extraction fields {modality} {role_name}")
            if modality == "audio":
                check([list(batch["data"][0].shape) == [4, 257, 188] and fe["batch_spec_shape"] == [4, 257, 188]], "r3 qual audio batch shape")
            else:
                check([list(batch["data"][1].shape) == [4, 3, 3, 224, 224] and fe["batch_video_shape"] == [4, 3, 3, 224, 224]], "r3 qual video batch shape")
            feat_store[role_name] = feat
            pred_store[role_name] = pred
        check([not torch.equal(feat_store["train"], feat_store["val"])], "r3 qual role feature distinction")
    train_py = (SYNIB_ROOT / "src/synib/entrypoints/train.py").read_text()
    loader_py = (SYNIB_ROOT / "src/synib/training/pipeline/helpers/Loader.py").read_text()
    check(['config.model.args.num_classes = int(args.num_classes)' in train_py and '--num_classes' in train_py], "r3 qual official num_classes override present")
    check(['best_model_{}_state_dict' in loader_py and 'enc.load_state_dict(checkpoint["best_model_{}_state_dict".format(val_with)])' in loader_py], "r3 qual official strict encoder load branch")
    check([sw["official_train_py_num_classes_override_present"] is True and sw["no_assessment_scoring"] is True and sw["seven_class_interface_separate"].startswith("official configs remain num_classes=7")], "r3 qual wiring flags")
    # Qualification temporary checkpoints must be deleted; probe quarantine is separate.
    tmp_dir = stage / "training/qualification_tmp_v1"
    check([not tmp_dir.exists() or not any(tmp_dir.iterdir())], "r3 qual temp checkpoints deleted")
    check([all(v["temp_checkpoint_deleted_after_verification"] is True for v in pub["temp_checkpoint_verification"].values())], "r3 qual deletion flags")
    check([all(v["temp_checkpoint_written_bytes"] > 0 and len(v["temp_checkpoint_sha256"]) == 64 for v in pub["temp_checkpoint_verification"].values())], "r3 qual temp hash fields")
    return {"passed": True, "feature_hashes_recomputed": 4, "init_hashes_recomputed": 6, "strict_heads_and_params_replayed": True}


def replay_r3_probe(receipts: Path, stage: Path, sources: dict[str, Any]) -> dict[str, Any]:
    pub = json.loads((receipts / "A1E0R2_BACKBONE_PROBE_RECEIPT.json").read_text())
    priv_path = stage / "training/probe_results_private_v1.json"
    priv = json.loads(priv_path.read_text())
    check([pub["status"] == "COMPLETED_SOURCE_TRAIN_ONLY_BOUNDED_GPU_PROBES" and sha256_file(priv_path) == pub["private_results_sha256"]], "r3 probe status/hash")
    check([pub["max_steps_per_backbone"] == 100 and pub["seed"] == 0 and pub["batch_size"] == 64], "r3 probe global settings")
    check([pub["results"] == priv["results"] and set(pub["results"]) == {"audio", "video"}], "r3 probe public/private result equality")
    check([priv["cuda_available_all_execution"] is True and priv["max_steps_per_backbone"] == 100 and priv["seed"] == 0 and priv["batch_size"] == 64], "r3 probe private flags")
    check([pub["source_hashes"] == priv["source_hashes"]], "r3 probe source hash consistency")
    for rel, exp in EXPECTED_SOURCE_HASHES.items():
        check([sha256_file(SYNIB_ROOT / rel) == exp == pub["source_hashes"][rel]], f"r3 probe source hash {rel}")
    expected_lrs = {"audio": 0.001, "video": 0.0001}
    crema = sources["crema"]
    default_cfg = json.loads((SYNIB_ROOT / "run/configs/cremad/default.json").read_text())
    quarantine_dir = stage / "training/probe_quarantine_v1"
    total_pair = 0.0
    for modality in ("audio", "video"):
        r = pub["results"][modality]
        check([r["executed"] is True and r["optimizer_steps"] == 100 and r["seed"] == 0 and r["batch_size"] == 64 and r["dataset_rows"] == 2753 and r["dataset_role"] == "source_train_only" and r["num_classes"] == 6], f"r3 probe scope {modality}")
        check([r["official_class"] == ("Audio_ResNet" if modality == "audio" else "Video_ResNet") and r["loss_finite_all_steps"] is True and r["final_parameters_finite"] is True], f"r3 probe model flags {modality}")
        check([r["optimizer"] == {"type": "Adam", "learning_rate": expected_lrs[modality], "betas": [0.9, 0.999], "eps": 1e-07, "weight_decay": 0.0001}], f"r3 probe optimizer {modality}")
        check([r["scheduler"]["n_warmup_steps"] == 780 and r["scheduler"]["n_steps_after_probe"] == 100 and r["scheduler"]["lr_values_during_probe_unique"] == [expected_lrs[modality]] and r["scheduler"]["lr_after_probe"] == expected_lrs[modality]], f"r3 probe scheduler {modality}")
        check([r["optimizer_state_steps_unique"] == [100] and r["parameter_tensors_changed"] > 0 and r["parameter_delta_l1"] > 0.0 and r["grad_params_total"] > 0 and r["grad_params_nonzero_first_step"] > 0 and r["grad_params_nonzero_first_step"] <= r["grad_params_total"]], f"r3 probe step state {modality}")
        check([r["initial_state_sha256"] != r["final_state_sha256"] and len(r["initial_state_sha256"]) == 64 and len(r["final_state_sha256"]) == 64], f"r3 probe state hash changed {modality}")
        check([r["batch_sizes_observed"]["min"] == 1 and r["batch_sizes_observed"]["max"] == 64 and r["epochs_containing_probe_steps"] >= 2], f"r3 probe batch/epochs {modality}")
        st = r["step_timing"]
        for key in ("wall_seconds", "data_fetch_wait_seconds", "prep_transfer_seconds", "compute_fwd_bwd_opt_seconds"):
            check([st[key]["n"] == 100 and st[key]["mean"] > 0 and st[key]["max"] >= st[key]["min"] >= 0], f"r3 probe timing {modality} {key}")
        check([st["first_step_each_epoch_wall_seconds"]["n"] == r["epochs_containing_probe_steps"] and st["first_step_each_epoch_wall_seconds"]["mean"] > 0 and st["first_step_each_epoch_wall_seconds"]["max"] >= st["first_step_each_epoch_wall_seconds"]["min"] >= 0], f"r3 probe timing {modality} first_step_each_epoch")
        check([st["wall_seconds"]["mean"] >= st["compute_fwd_bwd_opt_seconds"]["mean"]], "r3 probe wall >= compute")
        g = r["gpu"]
        check(["A6000" in g["name"].upper() and g["total_memory_bytes"] > 0 and 0 < g["peak_allocated_bytes"] <= g["total_memory_bytes"] and g["peak_reserved_bytes"] >= g["peak_allocated_bytes"] > 0 and g["baseline_allocated_bytes"] > 0], f"r3 probe GPU {modality}")
        c = r["cpu"]
        check([c["total_process_cpu_seconds_training"] > 0 and c["loader_only_batch_times_seconds"]["n"] == 10 and c["loader_only_batch_times_seconds"]["mean"] > 0 and c["num_workers"] == 8 and c["loader_only_batches"] == 10], f"r3 probe CPU/loader {modality}")
        # Quarantined checkpoint verify flags, hash, strict load, state hash.
        q = r["quarantined_probe_checkpoint"]
        check([q["quarantined"] is True and q["not_qualified_pretrained_checkpoint"] is True and q["do_not_use_for_feature_extraction"] is True and q["strict_reload_missing"] == 0 and q["strict_reload_unexpected"] == 0 and q["strict_reload_tensor_values_exact_equal"] is True and q["full_training_restart_from_approved_init_required"] is True], f"r3 probe quarantine flags {modality}")
        qp = quarantine_dir / q["filename"]
        check([qp.is_file() and qp.stat().st_size == int(q["bytes"]) and sha256_file(qp) == q["sha256"]], f"r3 probe quarantine file {modality}")
        ckpt = torch.load(qp, map_location="cpu", weights_only=False)
        check([ckpt["probe_only_quarantined_not_qualified"] is True and ckpt["do_not_use_for_feature_extraction"] is True and ckpt["full_training_must_restart_from_approved_initialization"] is True and ckpt["num_classes"] == 6 and ckpt["seed"] == 0 and ckpt["optimizer_steps"] == 100 and ckpt["dataset_role"] == "source_train_only" and ckpt["modality"] == modality], f"r3 probe quarantine metadata {modality}")
        sd = ckpt["model_state_dict"]
        check([len(sd) == 122 and state_dict_sha256(sd) == r["final_state_sha256"]], f"r3 probe quarantine state hash {modality}")
        cfg_model = _merge_configs(default_cfg, json.loads((SYNIB_ROOT / ("run/configs/cremad/uni_audio.json" if modality == "audio" else "run/configs/cremad/uni_video.json")).read_text()))["model"]
        model_cls = getattr(crema, "Audio_ResNet" if modality == "audio" else "Video_ResNet")
        chk_model = model_cls(args=_make_args(cfg_model, 6), encs=[])
        res = chk_model.load_state_dict(sd, strict=True)
        check([list(res.missing_keys) == [] and list(res.unexpected_keys) == []], f"r3 probe quarantine strict reload {modality}")
        check([pub["quarantine_manifest"]["quarantined"] is True and pub["quarantine_manifest"]["not_qualified_pretrained_checkpoint"] is True and pub["quarantine_manifest"]["do_not_use_for_feature_extraction"] is True and pub["quarantine_manifest"]["n_checkpoints"] == 2 and pub["quarantine_manifest"]["private_manifest_sha256"] == sha256_file(priv_path)], "r3 probe quarantine manifest")
        # Projection exact recomputation.
        p = r["projected_full_training_resources_from_probe"]
        mean_wall = st["wall_seconds"]["mean"]
        mean_comp = st["compute_fwd_bwd_opt_seconds"]["mean"]
        max_steps = p["batches_per_epoch"] * p["max_epochs"]
        check([p["batches_per_epoch"] == 44 and p["max_epochs"] == 1500 and p["max_steps_projection"] == 66000 == max_steps and p["last_batch_size_per_epoch"] == 1 and p["patience_epochs"] == 100 and p["source_train_rows"] == 2753 and p["status"] == "PROJECTION_FROM_100_STEP_PROBE_NOT_FULL_TRAINING"], f"r3 probe projection settings {modality}")
        approx(float(p["mean_step_wall_seconds"]), mean_wall, 1e-12, f"r3 probe proj mean wall {modality}")
        approx(float(p["mean_step_compute_seconds"]), mean_comp, 1e-12, f"r3 probe proj mean comp {modality}")
        approx(float(p["projected_hours_per_epoch_wall"]), mean_wall * 44 / 3600.0, 1e-12, f"r3 probe proj epoch {modality}")
        approx(float(p["projected_max_epoch_wall_hours_per_run"]), mean_wall * 66000 / 3600.0, 1e-12, f"r3 probe proj run {modality}")
        approx(float(p["projected_max_epoch_gpu_compute_hours_per_run"]), mean_comp * 66000 / 3600.0, 1e-12, f"r3 probe proj compute {modality}")
        approx(float(p["projected_max_epoch_process_cpu_core_hours_per_run"]), c["total_process_cpu_seconds_training"] / 100.0 * 66000 / 3600.0, 1e-12, f"r3 probe proj cpu {modality}")
        check([len(p["limitations"]) >= 4 and any("not full training" in x.lower() for x in p["limitations"])], f"r3 probe proj limitations {modality}")
        total_pair += float(p["projected_max_epoch_wall_hours_per_run"])
    for modality in ("audio", "video"):
        p = pub["results"][modality]["projected_full_training_resources_from_probe"]
        check([p["projected_pairs_max_epoch_wall_hours_by_seed_count"] == {"one_seed_audio_plus_video": total_pair, "three_seeds_audio_plus_video": 3.0 * total_pair, "five_seeds_audio_plus_video": 5.0 * total_pair}], f"r3 probe pair projections {modality}")
    # Ensure no performance/score claims in public probe receipt.
    raw = (receipts / "A1E0R2_BACKBONE_PROBE_RECEIPT.json").read_text().lower()
    for forbidden in ("accuracy\"", "f1\"", "auroc", "balanced_accuracy", "validation_accuracy", "test_accuracy"):
        check([forbidden not in raw], f"r3 probe no performance claim {forbidden}")
    check(["clip_id" not in raw and "_DFA_" not in raw and "_IEO_" not in raw and "_TSI_" not in raw], "r3 probe public scrub")
    return {"passed": True, "probe_steps_audio": 100, "probe_steps_video": 100, "quarantined_checkpoints_verified": 2, "projections_recomputed": True}


def replay_resources(receipts: Path, stage: Path) -> dict[str, Any]:
    p = receipts / "A1E0R2_RESOURCE_ACCOUNTING_RECEIPT.json"
    pub = json.loads(p.read_text())
    check([pub["status"] == "WITHIN_A1E0R2_CEILINGS", pub["all_caps_passed"] is True], "r4 accounting status")
    check([pub["caps"]["gpu_a6000_hours"] == 2.0 and pub["caps"]["cpu_core_hours"] == 12.0 and pub["caps"]["additional_storage_bytes"] == 21474836480 and pub["caps"]["missing_audio_payload_bytes"] == 500000000], "r4 caps declared")
    jobs = pub["slurm_jobs"]
    valid_prefixes = ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY")
    check([len(jobs) >= 3 and all(j["job_id"] and str(j["state"]).startswith(valid_prefixes) for j in jobs)], "r4 job records")
    gpu_hours = sum(float(j["gpu_hours"]) for j in jobs)
    cpu_core_hours = sum(float(j["allocated_cpu_core_hours"]) for j in jobs)
    approx(gpu_hours, float(pub["totals"]["slurm_gpu_a6000_hours"]), 1e-9, "r4 gpu sum")
    approx(cpu_core_hours, float(pub["totals"]["slurm_allocated_cpu_core_hours"]), 1e-9, "r4 cpu sum")
    for j in jobs:
        approx(float(j["gpu_hours"]), float(j["elapsed_seconds"]) / 3600.0 * int(j["gpus"]), 1e-9, f"r4 job gpu calc {j['job_id']}")
        approx(float(j["allocated_cpu_core_hours"]), float(j["elapsed_seconds"]) * float(j["alloc_cpus"]) / 3600.0, 1e-9, f"r4 job cpu calc {j['job_id']}")
    check([gpu_hours <= 2.0 and cpu_core_hours <= 12.0], "r4 slurm caps")
    check([float(pub["totals"]["total_cpu_core_hours_including_local_scripts"]) <= 12.0 and float(pub["totals"]["total_gpu_a6000_hours"]) <= 2.0], "r4 total caps")
    check([int(pub["totals"]["missing_audio_payload_bytes"]) == 57263126 and int(pub["totals"]["missing_audio_payload_bytes"]) <= 500000000 and int(pub["totals"]["confirmation_payload_bytes"]) == 0 and int(pub["totals"]["checkpoint_download_bytes"]) == 0], "r4 transfer caps")
    check([int(pub["totals"]["stage_root_apparent_bytes"]) <= 21474836480 and int(pub["totals"]["stage_root_apparent_bytes"]) > 0], "r4 storage cap")
    check([pub["local_script_cpu_seconds_recorded_floor"] > 0], "r4 local cpu floor")
    return {"passed": True, "slurm_gpu_a6000_hours": gpu_hours, "slurm_allocated_cpu_core_hours": cpu_core_hours, "within_caps": True}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_DEFAULT)
    parser.add_argument("--receipts-dir", type=Path, default=PUBLIC_RECEIPT_DIR)
    parser.add_argument("--log-root", type=Path, default=STAGE_DEFAULT / "logs_v1")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E0R2_INDEPENDENT_REPLAY_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    log_root = Path(args.log_root)
    try:
        checks: dict[str, Any] = {}
        checks["r1_missing_audio_acquisition"] = replay_r1(Path(args.receipts_dir), Path(args.stage_root))
        checks["r2_protocol_r_roles_and_donors"] = replay_r2(Path(args.receipts_dir), Path(args.stage_root))
        checks["r3_probe_data_materialization"] = replay_r3_data(Path(args.receipts_dir), Path(args.stage_root))
        sources = _install_stubs_and_load_sources()
        checks["r3_backbone_qualification"] = replay_r3_qualification(Path(args.receipts_dir), Path(args.stage_root), sources)
        checks["r3_backbone_probe"] = replay_r3_probe(Path(args.receipts_dir), Path(args.stage_root), sources)
        checks["r4_resource_accounting"] = replay_resources(Path(args.receipts_dir), Path(args.stage_root))
        check([all(v["passed"] for v in checks.values())], "all E0R2 replay stages")
        receipt = {
            "schema_version": "paper_a_a1e0r2_independent_replay_receipt_v1",
            "status": "VERIFIED",
            "stages": checks,
            "all_stages_passed": True,
            "source_receipt_hashes": {
                fn: sha256_file(Path(args.receipts_dir) / fn)
                for fn in (
                    "A1E0R2_MISSING_AUDIO_POINTER_RECEIPT.json",
                    "A1E0R2_MISSING_AUDIO_ACQUISITION_RECEIPT.json",
                    "A1E0R2_PROTOCOL_R_RECEIPT.json",
                    "A1E0R2_PROBE_DATA_RECEIPT.json",
                    "A1E0R2_BACKBONE_QUALIFICATION_RECEIPT.json",
                    "A1E0R2_BACKBONE_PROBE_RECEIPT.json",
                    "A1E0R2_RESOURCE_ACCOUNTING_RECEIPT.json",
                )
            },
            "elapsed_seconds": float(time.time() - t0),
            "gpu_hours": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        root = log_root
        root.mkdir(parents=True, exist_ok=True)
        n = 1
        while True:
            p = root / f"e0r2_independent_replay_formal_run__v{n:04d}.log"
            if not p.exists():
                p.write_text(json.dumps({"status": "VERIFIED", "stages": {k: v["passed"] for k, v in checks.items()}, "elapsed_seconds": receipt["elapsed_seconds"]}, indent=2), encoding="utf-8")
                log_path = p
                break
            n += 1
        print(json.dumps({"status": "VERIFIED", "stages": {k: v["passed"] for k, v in checks.items()}, "log": str(log_path)}, indent=2))
    except Exception:
        import traceback
        root = log_root
        root.mkdir(parents=True, exist_ok=True)
        n = 1
        while True:
            p = root / f"e0r2_independent_replay_failed__v{n:04d}.log"
            if not p.exists():
                p.write_text(traceback.format_exc(), encoding="utf-8")
                print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
                break
            n += 1
        raise


if __name__ == "__main__":
    main()
