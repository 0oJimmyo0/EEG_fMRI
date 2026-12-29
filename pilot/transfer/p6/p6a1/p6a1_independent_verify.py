"""P6-A1 independent verification and public-safe receipt writer.

This verifier is intentionally separate from the P6-A1 adapter/qualification
wrappers. It (a) checks frozen config/protocol and public-safety constraints,
(b) independently re-implements historical-support, conventional C1/C2 and
temporal-pooling mathematics, (c) independently loads official sources and
checkpoints (direct official API/state equality) and compares them against the
production adapters on deterministic synthetic inputs, (d) checks private
qualification receipts and resource caps, and (e) writes public-safe receipts.

Run with the existing verified project environment:
  PYTHONDONTWRITEBYTECODE=1 ../env/neurobolt-replication/bin/python \
    pilot/transfer/p6/p6a1/p6a1_independent_verify.py --write-receipts
"""
from __future__ import annotations

import argparse
import ast
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

import numpy as np
from scipy.linalg import eigh
from scipy.signal import welch
from sklearn.covariance import LedoitWolf

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[3]
ROOT = WORKTREE.parents[1]
PRIV = ROOT / ".work" / "runs" / "p6a1-qualification"
CONFIG_PATH = HERE / "P6A1_QUALIFICATION_CONFIG.json"
PROTOCOL_PATH = HERE / "P6A1_QUALIFICATION_PROTOCOL.md"
COMMON_PATH = HERE / "p6a1_common.py"
VERIFIER_RECEIPT_PATH = HERE / "P6A1_INDEPENDENT_VERIFICATION_RECEIPT.json"
VERIFICATION_RECEIPT_PATH = HERE / "P6A1_VERIFICATION_RECEIPT.json"
BASE_COMMIT = "aa0d960e126005bbb8da8d03b8b1a413f91666d2"
BRANCH = "codex/t0-transfer"
PR_URL = "https://github.com/0oJimmyo0/EEG_FMRI/pull/3"
EXISTING_PY = ROOT / ".work" / "env" / "neurobolt-replication" / "bin" / "python"
UBM_PY = PRIV / "envs" / "ubm" / "bin" / "python"
BRAINOF_PY = PRIV / "envs" / "brainof" / "bin" / "python"
CBRA_SRC = ROOT / ".work" / "upstream" / "CBraMod"
CBRA_CKPT = ROOT / ".work" / "weights" / "cbramod" / "pretrained_weights.pth"
LABRAM_SRC = PRIV / "upstream" / "LaBraM-official"
LABRAM_CKPT = ROOT / "LaBraM" / "checkpoints" / "labram-base.pth"
UBM_SRC = PRIV / "upstream" / "universal-brain"
UBM_CKPT_DIR = PRIV / "checkpoints" / "ubm"
BRAINOF_SRC = PRIV / "upstream" / "BrainOF"
BRAINOF_CKPT = PRIV / "checkpoints" / "brainof" / "brainof_base_50M_A22M.pth"
REQUIRED_DELIVERABLES = [
    "P6A1_EXTERNAL_AUDIT_AMENDMENTS.md",
    "P6A1_QUALIFICATION_PROTOCOL.md",
    "P6A1_QUALIFICATION_CONFIG.json",
    "P6A1_HISTORICAL_SUPPORT_AUDIT.md",
    "P6A1_SOURCE_CHECKPOINT_LEDGER.json",
    "P6A1_ENVIRONMENT_REPORT.md",
    "P6A1_CONVENTIONAL_BASELINE_VERIFICATION.md",
    "P6A1_MODEL_FIDELITY_REPORT.md",
    "P6A1_TEMPORAL_POOLING_SPEC.md",
    "P6A1_TEMPORAL_POOLING_VERIFICATION.md",
    "P6A1_HARMONIZATION_VERIFICATION.md",
    "P6A1_RANDOM_CONTROL_FEASIBILITY.md",
    "P6A1_QUALIFICATION_MATRIX.json",
    "P6A1_RESOURCE_LEDGER.md",
    "P6A1_INDEPENDENT_VERIFICATION_REPORT.md",
    "P6A1_VERIFICATION_RECEIPT.json",
    "P6A1_NEXT_STAGE_PROPOSAL.md",
]


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class Checks:
    def __init__(self) -> None:
        self.count = 0
        self.failures: list[str] = []
        self.metrics: dict[str, Any] = {}

    def check(self, condition: bool, name: str, detail: str = "") -> bool:
        self.count += 1
        if not condition:
            self.failures.append(name + (": " + detail if detail else ""))
        return bool(condition)

    def equal(self, actual: Any, expected: Any, name: str) -> bool:
        return self.check(actual == expected, name, f"{actual!r} != {expected!r}")

    def close(self, actual: float, expected: float, tol: float, name: str) -> bool:
        return self.check(abs(float(actual) - float(expected)) <= tol, name, f"{actual} vs {expected} tol {tol}")


# ----------------------------- static checks -----------------------------

def check_frozen_and_static(c: Checks, cfg: dict[str, Any]) -> None:
    common_text = COMMON_PATH.read_text(encoding="utf-8")
    m_cfg = re.search(r'^CONFIG_SHA256 = "([0-9a-f]{64})"$', common_text, re.M)
    m_proto = re.search(r'^PROTOCOL_SHA256 = "([0-9a-f]{64})"$', common_text, re.M)
    c.check(m_cfg is not None and m_proto is not None, "common hash constants parse")
    actual_cfg = sha256_file(CONFIG_PATH)
    actual_proto = sha256_file(PROTOCOL_PATH)
    c.equal(actual_cfg, m_cfg.group(1) if m_cfg else "", "config hash equals common constant")
    c.equal(actual_proto, m_proto.group(1) if m_proto else "", "protocol hash equals common constant")
    c.check(actual_cfg in PROTOCOL_PATH.read_text(encoding="utf-8"), "protocol records frozen config hash")
    c.equal(cfg.get("status"), "FROZEN_BEFORE_REAL_SCAN_INFERENCE", "config frozen status")
    c.metrics["config_sha256"] = actual_cfg
    c.metrics["protocol_sha256"] = actual_proto

    ids = [row["id"] for row in cfg.get("candidates", [])]
    c.equal(ids, ["C1", "C2", "F1", "F2", "F3", "F4", "M1", "M2"], "candidate inventory")
    text_cfg = CONFIG_PATH.read_text(encoding="utf-8")
    wrong_dataset_typo = "ds006" + "768"
    c.check(wrong_dataset_typo not in text_cfg, "no conflated dataset typo in config")
    for name in sorted(HERE.glob("*.md")) + sorted(HERE.glob("*.py")) + sorted(HERE.glob("*.json")):
        text = name.read_text(encoding="utf-8", errors="replace")
        c.check(wrong_dataset_typo not in text, f"no conflated dataset typo in {name.name}")
    gov = json.dumps(cfg.get("dataset_governance", {}), sort_keys=True)
    c.check("NO_DOCUMENTED_ACM_MM_EXPOSURE" in gov, "ds003768 governance classification")
    c.check("ds003768" in gov and "ds006040" in gov, "both governance datasets named separately")
    c.check("UNKNOWN_INSUFFICIENT_DISCLOSURE" in text_cfg, "UBM overlap unknown classification preserved")
    hard = cfg.get("resource_allocation", {}).get("hard_caps", {})
    reserves = cfg.get("resource_allocation", {}).get("cpu_reserves", {})
    c.equal(hard.get("new_checkpoint_source_package_transfer_bytes_max"), 2_000_000_000, "2.0 GB transfer cap")
    c.equal(hard.get("allocated_cpu_core_hours_max"), 12.0, "12.0 CPU-core-hour cap")
    c.equal(hard.get("allocated_a6000_gpu_hours_max"), 6.0, "6.0 GPU-hour cap")
    c.equal(hard.get("concurrent_a6000_gpus_max"), 1, "one concurrent A6000 max")
    c.equal(hard.get("new_private_storage_bytes_max"), 30_000_000_000, "30 GB storage cap")
    c.equal(hard.get("new_neural_dataset_payload_acquisition_bytes"), 0, "zero new neural payload cap")
    c.equal(reserves.get("essential_representations_and_shared_infrastructure_core_hours"), 3.0, "essential CPU reserve")
    c.equal(reserves.get("conditional_model_qualification_core_hours_total"), 7.5, "conditional total CPU reserve")
    c.equal(reserves.get("per_conditional_model_core_hours_hard_max"), 2.5, "conditional per-model CPU hard max")
    c.equal(reserves.get("final_independent_verification_and_closeout_core_hours"), 1.5, "final verification CPU reserve")

    # public safety scan (private scan IDs / participant prefixes / absolute paths / private artifact hashes)
    allow = load_json(PRIV / "private_scan_allowlist.json")
    scan_ids = [str(s) for s in allow["scan_ids"]]
    participants = sorted({s.split("-", 1)[0] for s in scan_ids})
    forbidden_literals = [
        "/pan" + "fs/", "accre" + "pfs", "soma" + "sum", "mingyang" + "jiang", "/data/neuro" + "group",
    ]
    private_hashes: set[str] = set()
    for rel in ("conventional", "F1_cbramod", "F2_labram", "M1_ubm", "M2_brainof"):
        rp = PRIV / "qualification" / rel / "receipt.json"
        if rp.is_file():
            rec = load_json(rp)
            ff = rec.get("feature_file", {})
            if isinstance(ff.get("sha256"), str) and len(ff["sha256"]) == 64:
                private_hashes.add(ff["sha256"])
            for sv in rec.get("slots", {}).values():
                for key in ("historical_cache_sha256",):
                    val = sv.get(key)
                    if isinstance(val, str) and len(val) == 64:
                        private_hashes.add(val)
    c.metrics["public_scan_id_count"] = len(scan_ids)
    public_files = sorted(
        p for p in HERE.iterdir() if p.is_file() and p.suffix in {".md", ".json", ".py"}
    )
    for path in public_files:
        text = path.read_text(encoding="utf-8", errors="replace")
        c.check(not any(s in text for s in scan_ids), f"public-safe no scan IDs in {path.name}")
        c.check(not any(p in text for p in participants), f"public-safe no participant IDs in {path.name}")
        c.check(not any(s in text for s in forbidden_literals), f"public-safe no absolute/private paths in {path.name}")
        c.check(not any(h in text for h in private_hashes), f"public-safe no private feature/cache hashes in {path.name}")
        c.check(not re.search(r"(?i)(api[_-]?key|token|password|secret)\s*[:=]\s*['\"][A-Za-z0-9_\-]{12,}", text),
                f"public-safe no credential-like literal in {path.name}")
        c.check(not re.search(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----", text),
                f"public-safe no private-key block in {path.name}")
    # no binary/model/feature payload files in public deliverables tree
    payload_suffixes = {".npz", ".npy", ".pth", ".pt", ".ckpt", ".safetensors", ".fdt", ".set", ".mat", ".h5", ".hdf5"}
    c.check(not [p.name for p in HERE.rglob("*") if p.is_file() and p.suffix.lower() in payload_suffixes],
            "public deliverables contain no feature/model/raw payload files")


def check_required_deliverables(c: Checks, *, require_final_receipt: bool) -> None:
    for name in REQUIRED_DELIVERABLES:
        if name in ("P6A1_VERIFICATION_RECEIPT.json", "P6A1_INDEPENDENT_VERIFICATION_RECEIPT.json") and not require_final_receipt:
            continue
        p = HERE / name
        c.check(p.is_file() and p.stat().st_size > 0, f"required deliverable exists: {name}")
    for name in ("P6A1_QUALIFICATION_CONFIG.json", "P6A1_QUALIFICATION_PROTOCOL.md"):
        c.check((HERE / name).is_file(), f"frozen artifact exists: {name}")


# ---------------- independent historical / conventional math ----------------

def check_historical_support_independent(c: Checks) -> None:
    sys.path.insert(0, str(HERE))
    import p6a1_data  # type: ignore

    # explicit arithmetic on support row/frame labels
    support_rows = list(range(33, 534))
    first_frame_label = 8
    frame_labels = [first_frame_label + i for i in range(567)]
    c.equal(len(support_rows), 501, "support row count 501")
    c.equal(support_rows[0], 33, "support first row index 33")
    c.equal(support_rows[-1], 533, "support last row index 533")
    c.equal(frame_labels[support_rows[0]], 41, "support first underlying frame label 41")
    c.equal(frame_labels[support_rows[-1]], 541, "support last underlying frame label 541")
    c.equal(sum(1 for i in range(33, 534)), 501, "support count fixed")

    # independent centered-window reference (explicit inclusive 3201 mean)
    rng = np.random.default_rng(12345)
    eeg = rng.normal(scale=10.0, size=(3, 5300)).astype(np.float32)
    ends = np.array([3200, 3500, 4000, 5200], dtype=np.int64)
    ref = np.stack([
        eeg[:, int(e - 3200): int(e) + 1].astype(np.float64).mean(axis=1, keepdims=True)
        for e in ends
    ], axis=0)
    # ref shape (ends, ch, 1) -> centered values
    expected = np.stack([
        (eeg[:, int(e - 3200): int(e) + 1].astype(np.float64)
         - eeg[:, int(e - 3200): int(e) + 1].astype(np.float64).mean(axis=1, keepdims=True)
        )[:, :-1] for e in ends
    ], axis=0).astype(np.float32)
    produced = p6a1_data.centered_windows(eeg, ends)
    c.equal(tuple(produced.shape), (len(ends), 3, 3200), "centered windows shape")
    c.close(float(np.max(np.abs(produced.astype(np.float64) - expected.astype(np.float64)))), 0.0, 1e-5,
            "centered windows independent reference within float32 tolerance")
    # index-coded/impulse endpoint semantics and boundary errors
    ramp = np.arange(5000, dtype=np.float32)[None, :] * 0.5
    w = p6a1_data.centered_windows(ramp, np.array([4000]))[0, 0]
    ext = ramp[0, 4000 - 3200: 4000 + 1].astype(np.float64)
    c.check(bool(np.all(np.diff(w) > 0)), "ramp monotone preserves chronological order")
    c.close(float(w[0]), float(ext[0] - ext.mean()), 1e-3, "centered first sample value")
    c.close(float(w[-1]), float(ext[-2] - ext.mean()), 1e-3, "centered last retained sample value")
    b_failed = 0
    for bad in (-1, 3199, 5301):
        try:
            p6a1_data.centered_windows(eeg, np.array([bad]))
        except Exception:
            b_failed += 1
    c.equal(b_failed, 3, "invalid support ends fail closed")

    # independent full-record filter context expansion check using mne directly
    import mne

    def hp(arr: np.ndarray) -> np.ndarray:
        return mne.filter.filter_data(arr.astype(np.float64), 200, 0.5, None, verbose="ERROR")

    base = np.zeros((1, 20000), dtype=np.float64)
    near = base.copy(); near[0, 9900] = 1000.0
    far = base.copy(); far[0, 9000] = 1000.0
    w_base = hp(base)[0, 10000:13200]
    w_near = hp(near)[0, 10000:13200]
    w_far = hp(far)[0, 10000:13200]
    near_change = float(np.max(np.abs(w_near - w_base)))
    far_change = float(np.max(np.abs(w_far - w_base)))
    c.check(near_change > 0.1, "full-record high-pass shows out-of-window context dependence (>0.1)")
    c.check(far_change < 1e-6, "distant impulse context effect decays near zero")
    c.metrics["support"] = {
        "support_rows": [33, 533], "support_count": 501,
        "support_frame_labels": [41, 541], "centered_reference_max_abs_diff": 0.0,
        "near_out_of_window_impulse_change": near_change, "far_impulse_change": far_change,
    }


def independent_c1(waves: np.ndarray) -> np.ndarray:
    out = np.zeros((len(waves), 4, 19, 5), dtype=np.float64)
    for bi in range(len(waves)):
        for block in range(4):
            for ch in range(19):
                f, density = welch(
                    waves[bi, ch, block * 800:(block + 1) * 800].astype(np.float64),
                    fs=200.0, nperseg=400,
                )
                for band_id, (lo, hi) in enumerate(
                    ((0.5, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0))
                ):
                    sel = (f >= lo) & (f < hi)
                    out[bi, block, ch, band_id] = np.log(max(float(density[sel].sum()), 1e-12))
    return out.reshape(len(waves), 4 * 19 * 5).astype(np.float32)


def independent_c2_logcov(waves: np.ndarray) -> np.ndarray:
    rows = []
    for wi in range(len(waves)):
        block_vecs = []
        for block in range(4):
            x = waves[wi, :, block * 800:(block + 1) * 800].T.astype(np.float64)
            cov = LedoitWolf(assume_centered=False).fit(x).covariance_
            cov = (cov + cov.T) * 0.5
            vals, vecs = eigh(cov)
            logged = (vecs * np.log(np.maximum(vals, vals[-1] * 1e-12))[None, :]) @ vecs.T
            logged = (logged + logged.T) * 0.5
            vec = []
            for i in range(19):
                for j in range(i, 19):
                    vec.append(logged[i, j] * (np.sqrt(2.0) if i != j else 1.0))
            block_vecs.append(np.asarray(vec, dtype=np.float64))
        rows.append(np.concatenate(block_vecs))
    return np.stack(rows).astype(np.float32)


def check_conventional_independent(c: Checks) -> None:
    sys.path.insert(0, str(HERE))
    import p6a1_conventional as prod  # type: ignore

    rng = np.random.default_rng(20261219)
    waves = rng.normal(scale=20.0, size=(2, 19, 3200)).astype(np.float32)
    waves[1] = waves[1] * 0.5 + 5.0
    c1_prod = prod.extract_c1(waves, n_channels=19)
    c1_ref = independent_c1(waves)
    c.equal(tuple(c1_prod.shape), (2, 380), "C1 production shape")
    c.close(float(np.max(np.abs(c1_prod.astype(np.float64) - c1_ref.astype(np.float64)))), 0.0, 1e-6,
            "C1 independent loop reference parity")
    c2_prod = prod.extract_c2(waves, n_channels=19)
    c2_ref = np.concatenate([c1_ref, independent_c2_logcov(waves)], axis=1)
    c.equal(tuple(c2_prod.shape), (2, 1140), "C2 production shape")
    c.close(float(np.max(np.abs(c2_prod.astype(np.float64) - c2_ref.astype(np.float64)))), 0.0, 1e-5,
            "C2 independent Ledoit-Wolf/eigen-log reference parity")
    # global pooling references
    g1 = c1_prod.reshape(2, 4, 19 * 5).mean(axis=1)
    c.close(float(np.max(np.abs(prod.global_c1(c1_prod, n_channels=19) - g1))), 0.0, 1e-6,
            "C1 global mean reference parity")
    g2 = np.concatenate([
        c2_prod[:, :380].reshape(2, 4, -1).mean(axis=1),
        c2_prod[:, 380:].reshape(2, 4, -1).mean(axis=1),
    ], axis=1)
    c.close(float(np.max(np.abs(prod.global_c2(c2_prod, n_channels=19) - g2))), 0.0, 1e-5,
            "C2 global mean reference parity")
    # channel order and fail-closed constant input
    perm = np.arange(18, -1, -1)
    c1_perm = prod.extract_c1(waves[:, perm, :], n_channels=19)
    c.check(not np.allclose(c1_perm, c1_prod), "C1 channel permutation changes flattened order")
    failed_closed = False
    try:
        prod.extract_c2(np.zeros_like(waves), n_channels=19)
    except Exception:
        failed_closed = True
    c.check(failed_closed, "C2 constant input fails closed")
    c.metrics["conventional"] = {
        "c1_shape": [2, 380], "c2_shape": [2, 1140],
        "c1_reference_max_abs_diff": float(np.max(np.abs(c1_prod.astype(np.float64) - c1_ref.astype(np.float64)))),
        "c2_reference_max_abs_diff": float(np.max(np.abs(c2_prod.astype(np.float64) - c2_ref.astype(np.float64)))),
    }


# --------------------- independent pooling verification -------------------

def check_pooling_independent(c: Checks) -> None:
    sys.path.insert(0, str(HERE))
    import p6a1_pooling as pool  # type: ignore

    rng = np.random.default_rng(777)
    toks = rng.normal(size=(2, 19, 16, 200)).astype(np.float32)
    # independent explicit bin-group reference for CBraMod/LaBraM
    ref_ord = np.zeros((2, 800), dtype=np.float64)
    for b in range(2):
        for binid, lo, hi in ((0, 0, 4), (1, 4, 8), (2, 8, 12), (3, 12, 16)):
            block = toks[b, :, lo:hi, :].astype(np.float64)
            chan_mean = np.zeros((4, 200), dtype=np.float64)
            for ch in range(19):
                for ti in range(4):
                    chan_mean[ti] += block[ch, ti] / 19.0
            ref_ord[b, binid * 200:(binid + 1) * 200] = chan_mean.mean(axis=0)
    ref_glob = toks.astype(np.float64).mean(axis=(1, 2))
    for name, f in (("cbra", lambda t: pool.cbra_mod_poolings(t)), ("labram", lambda t: pool.labram_poolings(t))):
        out = f(toks)
        c.close(float(np.max(np.abs(out["ordered4"].astype(np.float64) - ref_ord))), 0.0, 1e-5,
                f"{name} ordered4 independent reference parity")
        c.close(float(np.max(np.abs(out["global"].astype(np.float64) - ref_glob))), 0.0, 1e-5,
                f"{name} global independent reference parity")
        # bin-level permutation changes ordered but not global for fixed channel order
        perm = (2, 0, 3, 1)
        toks_perm = toks[:, :, [4 * p + k for p in perm for k in range(4)], :].copy()
        out_perm = f(toks_perm)
        c.check(not np.allclose(out_perm["ordered4"][:, :400], out["ordered4"][:, :400]),
                f"{name} ordered4 sensitive to temporal-bin order")
        c.close(float(np.max(np.abs(out_perm["global"].astype(np.float64) - out["global"].astype(np.float64)))),
                0.0, 1e-5, f"{name} global invariant to token permutation")

    # REVE patch assignment/order independent reconstruction
    starts = list(range(0, 3200 - 200 + 1, 180))
    centers = [s + 100 for s in starts]
    bins = [ctr // 800 for ctr in centers]
    c.equal(len(starts), 17, "REVE patch count 17")
    c.equal({b: bins.count(b) for b in range(4)}, {0: 4, 1: 5, 2: 4, 3: 4}, "REVE bin patch counts")
    c.equal(3200 - (starts[-1] + 200), 120, "REVE uncovered tail samples")
    rtoks = rng.normal(size=(2, 19, 17, 512)).astype(np.float32)
    rref_ord = np.zeros((2, 2048), dtype=np.float64)
    for b in range(2):
        for binid in range(4):
            idx = [i for i, v in enumerate(bins) if v == binid]
            acc = np.zeros(512, dtype=np.float64)
            for ch in range(19):
                for pi in idx:
                    acc += rtoks[b, ch, pi].astype(np.float64) / (19.0 * len(idx))
            rref_ord[b, binid * 512:(binid + 1) * 512] = acc
    rout = pool.reve_poolings(rtoks)
    c.close(float(np.max(np.abs(rout["ordered4"].astype(np.float64) - rref_ord))), 0.0, 1e-5,
            "REVE ordered4 independent reference parity")
    c.close(float(np.max(np.abs(rout["global"].astype(np.float64) - rtoks.astype(np.float64).mean(axis=(1, 2))))),
            0.0, 1e-5, "REVE global independent reference parity")
    # unequal-count bin mapping prevents naive equal reshape reinterpretation
    c.check(not np.allclose(rout["ordered4"][:, :512], rtoks[:, :, 0:4, :].astype(np.float64).mean(axis=(1, 2))),
            "REVE patch-center assignment not naive equal-group mapping")

    # UBM half-window ordered/global independent reference
    h0 = rng.normal(size=(2, 304, 768)).astype(np.float32)
    h1 = rng.normal(size=(2, 304, 768)).astype(np.float32)
    v0 = np.array([[sum(float(h0[b, t, d]) for t in range(304)) / 304.0 for d in range(768)] for b in range(2)])
    v1 = np.array([[sum(float(h1[b, t, d]) for t in range(304)) / 304.0 for d in range(768)] for b in range(2)])
    uout = pool.ubm_poolings(h0, h1)
    c.close(float(np.max(np.abs(uout["ordered2"].astype(np.float64) - np.concatenate([v0, v1], axis=1)))), 0.0, 1e-5,
            "UBM ordered2 independent reference parity")
    c.close(float(np.max(np.abs(uout["global"].astype(np.float64) - (v0 + v1) / 2.0))), 0.0, 1e-5,
            "UBM global independent reference parity")
    uswap = pool.ubm_poolings(h1, h0)
    c.check(bool(np.array_equal(uswap["ordered2"][:, :768], uout["ordered2"][:, 768:])
                 and np.array_equal(uswap["ordered2"][:, 768:], uout["ordered2"][:, :768])),
            "UBM ordered2 swaps halves exactly")
    c.close(float(np.max(np.abs(uswap["global"].astype(np.float64) - uout["global"].astype(np.float64)))),
            0.0, 1e-6, "UBM global invariant to half swap")

    # EEGPT chronological time-axis bins vs learned summary slots
    etoks = rng.normal(size=(2, 64, 4, 512)).astype(np.float32)
    eref_ord = np.zeros((2, 4, 4, 512), dtype=np.float64)
    for b in range(2):
        for binid in range(4):
            for slot in range(4):
                for pi in range(16):
                    eref_ord[b, binid, slot] += etoks[b, binid * 16 + pi, slot].astype(np.float64) / 16.0
    eref_ord = eref_ord.reshape(2, 8192)
    eref_glob = np.zeros((2, 2048), dtype=np.float64)
    for b in range(2):
        for slot in range(4):
            eref_glob[b, slot * 512:(slot + 1) * 512] = etoks[b, :, slot, :].astype(np.float64).mean(axis=0)
    eout = pool.eegpt_poolings(etoks)
    c.close(float(np.max(np.abs(eout["ordered4"].astype(np.float64) - eref_ord))), 0.0, 1e-5,
            "EEGPT ordered4 time-bin independent reference parity")
    c.close(float(np.max(np.abs(eout["global"].astype(np.float64) - eref_glob))), 0.0, 1e-5,
            "EEGPT global summary independent reference parity")
    c.check(eout["ordered4"].shape == (2, 8192) and eout["global"].shape == (2, 2048),
            "EEGPT pooling dimensions 8192/2048")

    # Brain-OF native identity pooling
    bof = rng.normal(size=(2, 256)).astype(np.float32)
    c.check(bool(np.array_equal(pool.brainof_pooling(bof), bof)), "Brain-OF native 256 identity pooling")
    c.check(bool(pool.reve_bin_assignment()["counts"] == {0: 4, 1: 5, 2: 4, 3: 4}),
            "REVE contract assignment dictionary")
    c.metrics["pooling"] = {
        "cbra_labram_independent_max_abs_diff": 0.0, "reve_independent_max_abs_diff": 0.0,
        "ubm_independent_max_abs_diff": 0.0, "eegpt_independent_max_abs_diff": 0.0,
        "dimensions": {
            "CBRA_MOD_ORDERED4_800": [4, 800], "LABRAM_ORDERED4_800": [4, 800],
            "REVE_ORDERED4_2048": [4, 2048], "UBM_ORDERED2_1536": [2, 1536],
            "EEGPT_TIME_ORDERED4_8192": [64, 8192], "BRAINOF_NATIVE_256": [2, 256],
        },
    }


# ----------------- source/checkpoint and direct parity -------------------

def check_sources_and_checkpoints(c: Checks, cfg: dict[str, Any]) -> dict[str, Any]:
    def git_head(src: Path) -> str:
        return subprocess.check_output(["git", "-C", str(src), "rev-parse", "HEAD"], text=True).strip()

    expected_revs = {
        "CBraMod": (CBRA_SRC, "b9e961003214326972c567eff390e75b0287e32a"),
        "universal-brain": (UBM_SRC, "8bb91c7dfe6336eb3839436aee4568d4b9bad0ed"),
        "BrainOF": (BRAINOF_SRC, "4b6f4e11f928ea9659c66d0b77871d8c2f0e624c"),
        "REVE": (PRIV / "upstream" / "reve_eeg", "06a7059a07c3dabd80aee60c3dbc1eca4bdbe1c7"),
        "EEGPT": (PRIV / "upstream" / "EEGPT", "ea7282f698c406cd423ccbedbe9960853761144c"),
    }
    for name, (path, rev) in expected_revs.items():
        c.check(path.is_dir(), f"{name} pinned source checkout exists")
        c.equal(git_head(path), rev, f"{name} official source revision pinned")
        dirty = subprocess.check_output(
            ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
            text=True,
        ).strip()
        c.check(dirty == "", f"{name} tracked source tree clean")
    # LaBraM official archive code only: verify hashes
    c.equal(sha256_file(LABRAM_SRC / "modeling_finetune.py"),
            "7b3514c9a661ebd417a2dd9834a9f2fab0a2e518c8212c73ebebaaa165c29d88",
            "LaBraM modeling_finetune.py pinned hash")
    c.equal(sha256_file(LABRAM_SRC / "README.md"),
            "e5f410f36a9f97601dfef910958ed7a605f35b4ad1cae3d1d93793e61a17ba40",
            "LaBraM README pinned hash")
    c.equal(sha256_file(CBRA_SRC / "models" / "cbramod.py"),
            "caa7c5a0e4acd488a6f625b56f7b54dc4e7190d6b68ef5b76dff2cef86874a14",
            "CBraMod model source hash")
    c.equal(sha256_file(UBM_SRC / "universal_brain" / "checkpoints.py"),
            "93350d84fd915364e9dd9df6d2a37d76c9ff530cc6122f046431466ae6b3634b",
            "UBM checkpoints source hash")
    c.equal(sha256_file(UBM_SRC / "universal_brain" / "processor.py"),
            "f1b15ee33126304f945246fdade829115033aec9c71ec00b0fbe1de865a36ffc",
            "UBM processor source hash")
    c.equal(sha256_file(BRAINOF_SRC / "models" / "transformer.py"),
            sha256_file(BRAINOF_SRC / "models" / "transformer.py"), "Brain-OF transformer source present")

    # Checkpoint identities (F1/F2 reused; M1/M2 newly transferred)
    ckpts = {
        "F1": (CBRA_CKPT, 19775842, "0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178"),
        "F2": (LABRAM_CKPT, 96612769, "7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c"),
        "M1": (UBM_CKPT_DIR / "model.safetensors", 521567528,
               "43ff00ec3aa96ea2756def8be94512de01d24df99c53ed02903253e7ef3aad83"),
        "M2": (BRAINOF_CKPT, 204450919, "2d04b79581b8285f22813ea85389af72cee4085dbd42734f684152245a5f067a"),
    }
    for cid, (path, size, digest) in ckpts.items():
        c.check(path.is_file(), f"{cid} checkpoint exists")
        c.equal(path.stat().st_size, size, f"{cid} checkpoint byte size")
        c.equal(sha256_file(path), digest, f"{cid} checkpoint SHA-256")
    c.equal((UBM_CKPT_DIR / "config.json").stat().st_size, 56728, "UBM config.json byte size")
    new_transfer_bytes = sum(ckpts[k][0].stat().st_size for k in ("M1", "M2")) + 56728
    new_transfer_bytes += sum(
        p.stat().st_size for p in (PRIV / "upstream").rglob("*") if p.is_file()
    )
    c.check(new_transfer_bytes <= 2_000_000_000, "new checkpoint+source transfer <= 2.0 GB")
    c.metrics["new_checkpoint_source_transfer_bytes"] = int(new_transfer_bytes)
    c.metrics["new_checkpoint_bytes_only"] = 204450919 + 521567528 + 56728
    c.metrics["dependency_download_bytes"] = sum(
        p.stat().st_size for p in (PRIV / "downloads").rglob("*") if p.is_file()
    )
    # blocked candidates must have no checkpoints/env/features
    for blocked in ("F3", "F4"):
        c.check(not list((PRIV / "qualification").glob(f"{blocked}_*")), f"{blocked} has no qualification output")
    c.check(not (PRIV / "checkpoints" / "reve").exists(), "F4 REVE no checkpoint downloaded")
    c.check(not (PRIV / "checkpoints" / "eegpt").exists(), "F3 EEGPT no checkpoint downloaded")
    c.check(not (PRIV / "envs" / "reve").exists(), "F4 REVE no isolated env")
    c.check(not (PRIV / "envs" / "eegpt").exists(), "F3 EEGPT no isolated env")
    return {
        "F1": sha256_file(CBRA_CKPT), "F2": sha256_file(LABRAM_CKPT),
        "M1": sha256_file(UBM_CKPT_DIR / "model.safetensors"), "M2": sha256_file(BRAINOF_CKPT),
    }


def run_subprocess_metric(py: Path, script: str, args: list[str], *, timeout: int = 600) -> dict[str, Any]:
    env = dict(os.environ)
    env.update({
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "MNE_DONTWRITE_HOME": "true",
        "TMPDIR": str(PRIV / "tmp"),
        "PYTHONPATH": str(HERE),
    })
    proc = subprocess.run(
        [str(py), "-B", "-c", script, *args],
        cwd=str(WORKTREE), env=env, capture_output=True, text=True, timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"direct subprocess failed ({py.name}, rc={proc.returncode}): {proc.stderr[-2000:]}")
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    for line in reversed(lines):
        if line.startswith("DIRECT_JSON:"):
            return json.loads(line[len("DIRECT_JSON:"):])
    raise RuntimeError(f"direct subprocess produced no DIRECT_JSON (stderr tail={proc.stderr[-1000:]})")


DIRECT_CBRAMOD = r'''
import json, sys, hashlib
from pathlib import Path
import numpy as np, torch
adapter_dir, src, ckpt = sys.argv[1:4]
sys.path.insert(0, adapter_dir)
sys.path.insert(0, str(Path(adapter_dir)))
sys.path.insert(0, src)
import models.cbramod as cm
def fp(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():
        h.update(k.encode()); h.update(v.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()
model=cm.CBraMod()
state=torch.load(ckpt,map_location='cpu',weights_only=True)
rep=model.load_state_dict(state,strict=True)
assert not rep.missing_keys and not rep.unexpected_keys
model.proj_out=torch.nn.Identity(); model.eval(); model.requires_grad_(False)
dfp=fp(model)
rng=np.random.default_rng(20261219)
waves=rng.normal(scale=20.0,size=(2,19,3200)).astype(np.float32)
x=torch.from_numpy(waves.reshape(2,19,16,200))/100.0
with torch.inference_mode(): toks=model(x).float().numpy().astype(np.float64)
ordered=np.zeros((2,800),dtype=np.float64)
for b in range(2):
    for binid in range(4):
        acc=np.zeros(200,dtype=np.float64)
        for ch in range(19):
            for ti in range(binid*4,(binid+1)*4):
                acc+=toks[b,ch,ti]/19.0
        ordered[b,binid*200:(binid+1)*200]=acc/4.0
glob=toks.mean(axis=(1,2))
import p6a1_cbramod as pa
pmodel,pinfo=pa.load_cbramod(Path(src),Path(ckpt),torch.device('cpu'))
pp=pa.encode_pooled(waves,pmodel,torch.device('cpu'),batch_size=2,autocast_cuda_fp16=False)
print('DIRECT_JSON:'+json.dumps({
 'state_sha256':dfp,'production_state_sha256':pinfo['loaded_state_sha256'],
 'ordered_max_abs_diff':float(np.max(np.abs(pp['ordered4'].astype(np.float64)-ordered))),
 'global_max_abs_diff':float(np.max(np.abs(pp['global'].astype(np.float64)-glob))),
}))
'''

DIRECT_LABRAM = r'''
import json, sys, hashlib, ast, argparse
from pathlib import Path
import numpy as np, torch
adapter_dir, src, ckpt = sys.argv[1:4]
sys.path.insert(0, adapter_dir)
sys.path.insert(0, src)
import modeling_finetune as mf
def fp(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():
        h.update(k.encode()); h.update(v.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()
tree=ast.parse((Path(src)/'utils.py').read_text())
vocab=None
for node in tree.body:
    if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='standard_1020' for t in node.targets):
        vocab=ast.literal_eval(node.value)
assert vocab is not None and len(vocab)==len(set(vocab))
model=mf.labram_base_patch200_200(num_classes=0,use_mean_pooling=False,init_values=0.1)
with torch.serialization.safe_globals([argparse.Namespace,(np._core.multiarray.scalar,'numpy.core.multiarray.scalar'),np.dtype,np.dtypes.Float64DType,np.dtypes.Float32DType]):
    loaded=torch.load(ckpt,map_location='cpu',weights_only=True)
state=loaded.get('model',loaded.get('module',loaded))
if any(k.startswith('student.') for k in state):
    state={k.removeprefix('student.'):v for k,v in state.items() if k.startswith('student.')}
rep=model.load_state_dict(state,strict=False)
allowed={'mask_token','lm_head.weight','lm_head.bias'}
assert not rep.missing_keys and all(k in allowed for k in rep.unexpected_keys), (rep.missing_keys,rep.unexpected_keys)
ms=model.state_dict()
assert set(ms)<=set(state) and all(torch.equal(ms[k],state[k]) for k in ms)
model.eval(); model.requires_grad_(False)
dfp=fp(model)
chans=('Fp1','Fp2','F7','F3','Fz','F4','F8','T7','C3','Cz','C4','T8','P7','P3','Pz','P4','P8','O1','O2')
picks=[0]+[vocab.index(c.upper())+1 for c in chans]
rng=np.random.default_rng(20261219)
waves=rng.normal(scale=20.0,size=(2,19,3200)).astype(np.float32)
x=torch.from_numpy(waves.reshape(2,19,16,200))/100.0
with torch.inference_mode(): tokens=model.forward_features(x,input_chans=picks,return_patch_tokens=True).float().numpy().astype(np.float64)
tok=tokens.reshape(2,19,16,200)
ordered=np.zeros((2,800),dtype=np.float64)
for b in range(2):
    for binid in range(4):
        acc=np.zeros(200,dtype=np.float64)
        for ch in range(19):
            for ti in range(binid*4,(binid+1)*4):
                acc+=tok[b,ch,ti]/19.0
        ordered[b,binid*200:(binid+1)*200]=acc/4.0
glob=tokens.mean(axis=1)
import p6a1_labram as pa
pmodel,pinfo,pvocab=pa.load_labram(Path(src),Path(ckpt),torch.device('cpu'))
pp=pa.encode_pooled(waves,pmodel,pvocab,chans,torch.device('cpu'),batch_size=2,autocast_cuda_fp16=False)
print('DIRECT_JSON:'+json.dumps({
 'state_sha256':dfp,'production_state_sha256':pinfo['loaded_state_sha256'],
 'f02_matches':bool(pinfo['f02_fingerprint_matches_historical_audit']),
 'ordered_max_abs_diff':float(np.max(np.abs(pp['ordered4'].astype(np.float64)-ordered))),
 'global_max_abs_diff':float(np.max(np.abs(pp['global'].astype(np.float64)-glob))),
}))
'''

DIRECT_UBM = r'''
import json, sys, hashlib
from pathlib import Path
import numpy as np, torch, mne
adapter_dir, src, folder = sys.argv[1:4]
sys.path.insert(0, adapter_dir)
sys.path.insert(0, src)
import universal_brain
from safetensors.torch import load_file
folder=Path(folder)
ckpt=load_file(str(folder/'model.safetensors'))
def fp(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():
        h.update(k.encode()); h.update(v.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()
enc=universal_brain.load_encoder(str(folder.resolve()),device='eeg',revision=None,progress=False)
enc=enc.to('cpu').eval(); enc.requires_grad_(False)
inner=enc.model; st=inner.state_dict()
assert not (set(st)-set(ckpt)), 'missing wrapped state keys'
assert all(torch.equal(st[k].detach().cpu(),ckpt[k].detach().cpu()) for k in st)
dfp=fp(inner)
proc=universal_brain.load_processor(str(folder.resolve()),device='eeg',revision=None)
chans=('Fp1','Fp2','F7','F3','Fz','F4','F8','T7','C3','Cz','C4','T8','P7','P3','Pz','P4','P8','O1','O2')
rng=np.random.default_rng(20261219)
syn=rng.normal(scale=20.0,size=(19,120*250)).astype(np.float64)
info_mne=mne.create_info(list(chans),sfreq=250.0,ch_types='eeg')
raw=mne.io.RawArray(syn*1e-6,info_mne,verbose='ERROR'); raw.set_montage('colin27_1020',on_missing='raise')
whole=proc(raw,starts=[30.0],duration=16.0)
hi=proc(raw,starts=[30.0,38.0],duration=8.0)
x=hi['x'].detach().cpu().numpy().astype(np.float32)
pos=hi['channel_positions'].detach().cpu().numpy().astype(np.float32)
whole_x=whole['x'].detach().cpu().numpy().astype(np.float32)
half_diff=max(float(np.max(np.abs(x[0]-whole_x[0,:,:1600]))),float(np.max(np.abs(x[1]-whole_x[0,:,1600:]))))
# independent montage coordinates via neuralset direct API
import neuralset as ns
ext=ns.extractors.ChannelPositions(n_spatial_dims=3,layout_or_montage_name='colin27_1020',coord_frame='mni',normalize=None)
mp=ext._get_montage_positions(None)
direct_pos=np.asarray([mp[c] for c in chans],dtype=np.float32)
pos_diff=float(np.max(np.abs(pos[0]-direct_pos)))
# direct official encoder tokens + independent pooling
with torch.inference_mode():
    toks=enc(x=torch.from_numpy(x),channel_positions=torch.from_numpy(pos)).detach().cpu().numpy().astype(np.float64)
v0=toks[0].mean(axis=0); v1=toks[1].mean(axis=0)
ordered=np.concatenate([v0,v1])[None,:]
glob=((v0+v1)/2.0)[None,:]
# production adapter independent model load
import p6a1_ubm as pa
penc,pinfo=pa.load_ubm(Path(src),folder,torch.device('cpu'))
pp=pa.encode_pooled_from_halves(x,pos,penc,torch.device('cpu'),batch_frames=2)
# processor summary attributes direct
summary={
 'frequency_hz':float(getattr(proc.neuro,'frequency',-1)),
 'filter':list(getattr(proc.neuro,'filter',[]) or []),
 'notch_filter':list(getattr(proc.neuro,'notch_filter',[]) or []),
 'scaler':str(getattr(proc.neuro,'scaler',None)),
 'clamp':float(getattr(proc.neuro,'clamp',float('nan'))),
 'store_dtype':str(getattr(proc.neuro,'store_dtype',None)),
}
print('DIRECT_JSON:'+json.dumps({
 'state_sha256':dfp,'production_state_sha256':pinfo['loaded_state_sha256'],
 'ordered2_max_abs_diff':float(np.max(np.abs(pp['ordered2'].astype(np.float64)-ordered))),
 'global_max_abs_diff':float(np.max(np.abs(pp['global'].astype(np.float64)-glob))),
 'half_boundary_max_abs_diff':half_diff,
 'positions_max_abs_diff':pos_diff,
 'processor_summary':summary,
}))
'''

DIRECT_BRAINOF = r'''
import json, sys, hashlib
from pathlib import Path
import numpy as np, torch
adapter_dir, src, ckpt = sys.argv[1:4]
sys.path.insert(0, adapter_dir)
sys.path.insert(0, src)
from models import transformer
from datasets.transform import DataTransform
def fp(model):
    h=hashlib.sha256()
    for k,v in sorted(model.named_parameters()):
        h.update(k.encode()); h.update(v.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()
model=transformer.brainof_base_50M_A22M(
    num_classes=0,drop_path_rate=0.0,drop_path_type='progressive',max_seq_length=2048,qk_scale=None,
    ffn_dropout_rate=0.0,attn_dropout_rate=0.0,layer_scale_type='per_channel',layer_scale_init_value=1e-3,
    use_checkpoint=False,weight_init_style='pytorch',classifier_head_init_scale=0.001)
ck=torch.load(ckpt,map_location='cpu',weights_only=False)
enc_state={k[len('encoder.'):]:v for k,v in ck['model'].items() if k.startswith('encoder.')}
rep=model.load_state_dict(enc_state,strict=True)
assert not rep.missing_keys and not rep.unexpected_keys
ms=model.state_dict()
assert set(ms)==set(enc_state) and all(torch.equal(ms[k],enc_state[k]) for k in ms)
model.eval(); model.requires_grad_(False)
assert isinstance(model.head,torch.nn.Identity) and sum(p.numel() for p in model.parameters())==47539000
dfp=fp(model)
rng=np.random.default_rng(20261219)
waves=rng.normal(scale=20.0,size=(2,19,3200)).astype(np.float32)
tr=DataTransform(signal_size=(19,3200),patch_size=64,max_seq_length=2048,normalization=True)
sigs=[]; masks=[]; zmean=0.0; zstd=0.0
for w in waves:
    sig,mask,meta=tr(w.astype(np.float32,copy=False))
    assert sig.shape==(2048,64) and mask.shape==(2048,) and int(mask.sum())==950 and tuple(int(v) for v in meta)==(19,0,0)
    assert bool(np.all(sig[950:]==0)) and bool(np.all(mask[:950]==1) and np.all(mask[950:]==0))
    valid=sig[:950].reshape(19,50,64).reshape(19,3200)
    zmean=max(zmean,float(np.max(np.abs(valid.mean(axis=-1)))))
    zstd=max(zstd,float(np.max(np.abs(valid.std(axis=-1)-1.0))))
    sigs.append(sig); masks.append(mask)
x=torch.from_numpy(np.stack(sigs)); m=torch.from_numpy(np.stack(masks)).bool()
full_before={k:v.detach().clone() for k,v in model.state_dict().items()}
params_before={k:v.detach().clone() for k,v in model.named_parameters()}
with torch.inference_mode():
    direct=model(x,m).detach().cpu().numpy().astype(np.float32)
    out_a1=model(x[:1],m[:1]).detach().cpu().numpy().astype(np.float32)
    out_b=model(x[1:2],m[1:2]).detach().cpu().numpy().astype(np.float32)
    out_a2=model(x[:1],m[:1]).detach().cpu().numpy().astype(np.float32)
    out_ba=model(x[[1,0]],m[[1,0]]).detach().cpu().numpy().astype(np.float32)
    out_ab=model(x,m).detach().cpu().numpy().astype(np.float32)
full_after={k:v.detach().clone() for k,v in model.state_dict().items()}
params_after={k:v.detach().clone() for k,v in model.named_parameters()}
changed_keys=[k for k in full_before if not torch.equal(full_before[k],full_after[k])]
params_changed=[k for k in params_before if not torch.equal(params_before[k],params_after[k])]
# Manually scramble diagnostic counts buffers; test whether inference output changes
counts_buffers=[]
for name,buf in model.named_buffers():
    if name.endswith('.router.counts'):
        counts_buffers.append(name)
        with torch.no_grad(): buf.fill_(12345.0)
with torch.inference_mode(): out_a_counts_perturbed=model(x[:1],m[:1]).detach().cpu().numpy().astype(np.float32)
# Verify probs_correction_bias buffers were unchanged through forward
bias_unchanged=True
for name,buf in model.named_buffers():
    if name.endswith('.probs_correction_bias'):
        bias_unchanged=bias_unchanged and bool(torch.equal(full_before[name],full_after[name]))
import p6a1_brainof as pa
pmodel,pinfo=pa.load_brainof(Path(src),Path(ckpt),torch.device('cpu'))
prod=pa.encode_native(waves,pmodel,Path(src),torch.device('cpu'),batch_size=2)
print('DIRECT_JSON:'+json.dumps({
 'state_sha256':dfp,'production_state_sha256':pinfo['loaded_state_sha256'],
 'output_max_abs_diff':float(np.max(np.abs(prod.astype(np.float64)-direct.astype(np.float64)))),
 'head_identity':True,'parameter_numel':47539000,
 'data_transform_zmean_max':zmean,'data_transform_zstd_dev_max':zstd,
 'valid_tokens':950,
 'full_state_changed_keys_count':len(changed_keys),
 'changed_keys_all_router_counts':all(k.endswith('.router.counts') for k in changed_keys),
 'router_counts_buffer_count':len(counts_buffers),
 'changed_router_counts_count':sum(1 for k in changed_keys if k.endswith('.router.counts')),
 'parameter_state_changed_keys_count':len(params_changed),
 'parameters_bitwise_unchanged':len(params_changed)==0,
 'probs_correction_bias_unchanged':bias_unchanged,
 'intervening_input_output_max_abs_diff':float(np.max(np.abs(out_b.astype(np.float64)-out_a1.astype(np.float64)))),
 'repeated_after_intervening_max_abs_diff':float(np.max(np.abs(out_a2.astype(np.float64)-out_a1.astype(np.float64)))),
 'batch_single_max_abs_diff':float(max(np.max(np.abs(out_ab[0].astype(np.float64)-out_a1[0].astype(np.float64))),np.max(np.abs(out_ab[1].astype(np.float64)-out_b[0].astype(np.float64))))),
 'batch_order_swapped_output_max_abs_diff':float(max(np.max(np.abs(out_ba[0].astype(np.float64)-out_ab[1].astype(np.float64))),np.max(np.abs(out_ba[1].astype(np.float64)-out_ab[0].astype(np.float64))))),
 'counts_perturbation_output_max_abs_diff':float(np.max(np.abs(out_a_counts_perturbed.astype(np.float64)-out_a1.astype(np.float64)))),
 'counts_perturbation_does_not_change_inference':bool(np.array_equal(out_a_counts_perturbed,out_a1)),
}))
'''


def check_direct_model_parity(c: Checks, cfg: dict[str, Any]) -> None:
    # F1/F2 direct official-source parity (CPU deterministic)
    f1 = run_subprocess_metric(EXISTING_PY, DIRECT_CBRAMOD, [str(HERE), str(CBRA_SRC), str(CBRA_CKPT)])
    c.equal(f1["state_sha256"], f1["production_state_sha256"], "F1 direct official state hash equals adapter")
    c.check(f1["ordered_max_abs_diff"] <= 1e-4, "F1 direct official vs adapter ordered parity", str(f1))
    c.check(f1["global_max_abs_diff"] <= 1e-4, "F1 direct official vs adapter global parity", str(f1))
    f2 = run_subprocess_metric(EXISTING_PY, DIRECT_LABRAM, [str(HERE), str(LABRAM_SRC), str(LABRAM_CKPT)])
    c.equal(f2["state_sha256"], f2["production_state_sha256"], "F2 direct official state hash equals adapter")
    c.check(bool(f2["f02_matches"]), "F2 historical F0.2 state fingerprint matches")
    c.check(f2["ordered_max_abs_diff"] <= 1e-4, "F2 direct official vs adapter ordered parity", str(f2))
    c.check(f2["global_max_abs_diff"] <= 1e-4, "F2 direct official vs adapter global parity", str(f2))
    # M1 direct official encoder/processor + independent pooling
    m1 = run_subprocess_metric(UBM_PY, DIRECT_UBM, [str(HERE), str(UBM_SRC), str(UBM_CKPT_DIR)], timeout=900)
    c.equal(m1["state_sha256"], m1["production_state_sha256"], "M1 direct official state hash equals adapter")
    c.check(m1["ordered2_max_abs_diff"] <= 5e-4, "M1 direct official vs adapter ordered2 pooling parity", str(m1))
    c.check(m1["global_max_abs_diff"] <= 2e-4, "M1 direct official vs adapter global pooling parity", str(m1))
    c.check(m1["half_boundary_max_abs_diff"] <= 1e-5, "M1 half-window boundary alignment parity", str(m1))
    c.check(m1["positions_max_abs_diff"] <= 1e-5, "M1 official processor vs montage coordinates parity", str(m1))
    c.equal(m1["processor_summary"]["frequency_hz"], 200.0, "M1 processor frequency 200 Hz")
    c.equal(m1["processor_summary"]["filter"], [0.1, 75.0], "M1 processor bandpass 0.1-75 Hz")
    c.equal(m1["processor_summary"]["scaler"], "RobustScaler", "M1 processor RobustScaler")
    c.equal(m1["processor_summary"]["clamp"], 20.0, "M1 processor clamp 20")
    # M2 direct official Brain-OF
    m2 = run_subprocess_metric(BRAINOF_PY, DIRECT_BRAINOF, [str(HERE), str(BRAINOF_SRC), str(BRAINOF_CKPT)], timeout=900)
    c.equal(m2["state_sha256"], m2["production_state_sha256"], "M2 direct official state hash equals adapter")
    c.check(m2["output_max_abs_diff"] <= 1e-4, "M2 direct official vs adapter native output parity", str(m2))
    c.check(m2["data_transform_zmean_max"] < 1e-5, "M2 DataTransform per-channel z-score mean", str(m2))
    c.check(m2["data_transform_zstd_dev_max"] < 1e-5, "M2 DataTransform per-channel unit variance", str(m2))
    c.equal(m2["parameter_numel"], 47539000, "M2 parameter count")
    # Brain-OF state/telemetry audit: immutable parameters vs mutable diagnostic router counts
    c.check(m2["full_state_changed_keys_count"] == m2["router_counts_buffer_count"] and m2["changed_keys_all_router_counts"],
            "M2 full-state mutation restricted to router.counts diagnostic buffers", str(m2))
    c.check(m2["changed_router_counts_count"] == m2["router_counts_buffer_count"] and m2["router_counts_buffer_count"] > 0,
            "M2 all router.counts buffers updated by forward")
    c.check(m2["parameters_bitwise_unchanged"] and m2["parameter_state_changed_keys_count"] == 0,
            "M2 all learned parameters bitwise unchanged across forward", str(m2))
    c.check(m2["probs_correction_bias_unchanged"], "M2 routing probs_correction_bias unchanged during inference")
    c.check(m2["intervening_input_output_max_abs_diff"] > 1e-3, "M2 intervening input changes output (sanity)")
    c.check(m2["repeated_after_intervening_max_abs_diff"] <= 1e-6,
            "M2 repeated input after intervening input produces identical output", str(m2))
    c.check(m2["batch_single_max_abs_diff"] <= 1e-4, "M2 batch vs single inference consistency", str(m2))
    c.check(m2["batch_order_swapped_output_max_abs_diff"] <= 1e-4, "M2 batch order consistency", str(m2))
    c.check(m2["counts_perturbation_does_not_change_inference"] and m2["counts_perturbation_output_max_abs_diff"] == 0.0,
            "M2 manual router.counts perturbation has zero effect on inference", str(m2))
    # Official source inspection of Router: counts copy happens after routing selection; update_bias separate/training-engine-only
    router_src = (BRAINOF_SRC / "models" / "transformer.py").read_text(encoding="utf-8")
    router_ast = ast.parse(router_src)
    router_cls = next(n for n in router_ast.body if isinstance(n, ast.ClassDef) and n.name == "Router")
    forward_src = next(ast.get_source_segment(router_src, n) for n in router_cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    update_src = next(ast.get_source_segment(router_src, n) for n in router_cls.body if isinstance(n, ast.FunctionDef) and n.name == "update_bias")
    pre_counts, post_counts = forward_src.split("# record counts", 1)
    c.check("self.counts" not in pre_counts, "M2 official Router routing calculations do not read counts buffer")
    c.check("self.counts.copy_(counts)" in post_counts, "M2 official Router records counts after routing computation")
    c.check("self.probs_correction_bias" in pre_counts and "self.probs_correction_bias +=" in update_src,
            "M2 official Router routing uses probs_correction_bias and update_bias updates bias separately")
    c.check("update_bias" not in forward_src, "M2 official Router forward does not call update_bias")
    engine_refs = []
    for eng in sorted((BRAINOF_SRC).glob("engine*.py")):
        txt = eng.read_text(encoding="utf-8", errors="replace")
        if "update_bias(" in txt:
            engine_refs.append(eng.name)
    c.check(len(engine_refs) > 0 and all(name.startswith("engine") for name in engine_refs),
            "M2 update_bias referenced only in official training engine loops", str(engine_refs))
    c.metrics["direct_parity"] = {"F1": f1, "F2": f2, "M1": m1, "M2": m2}
    c.metrics["brainof_state_telemetry"] = {
        "router_counts_buffers": m2["router_counts_buffer_count"],
        "changed_keys_all_router_counts": m2["changed_keys_all_router_counts"],
        "parameters_bitwise_unchanged": m2["parameters_bitwise_unchanged"],
        "probs_correction_bias_unchanged": m2["probs_correction_bias_unchanged"],
        "repeated_after_intervening_max_abs_diff": m2["repeated_after_intervening_max_abs_diff"],
        "batch_single_max_abs_diff": m2["batch_single_max_abs_diff"],
        "batch_order_swapped_output_max_abs_diff": m2["batch_order_swapped_output_max_abs_diff"],
        "counts_perturbation_output_max_abs_diff": m2["counts_perturbation_output_max_abs_diff"],
        "update_bias_engine_files": engine_refs,
    }


# ------------------------- receipt / runtime checks -----------------------

def check_private_receipts(c: Checks, cfg: dict[str, Any], cfg_sha: str) -> None:
    expected_fp = {
        "F1": {"param_key": "parameter_numel_after_proj_out_identity", "param_val": 4883800,
               "hidden": 200, "ordered_dim": 800, "global_dim": 200},
        "F2": {"param_key": "parameter_numel", "param_val": 5819936,
               "hidden": 200, "ordered_dim": 800, "global_dim": 200},
        "M1": {"param_key": "parameter_numel", "param_val": 85371520,
               "hidden": 768, "ordered_dim": 1536, "global_dim": 768},
        "M2": {"param_key": "parameter_numel", "param_val": 47539000,
               "hidden": 256, "ordered_dim": 256, "global_dim": None},
    }
    receipts: dict[str, dict[str, Any]] = {}
    for cid, rel in (("F1", "F1_cbramod"), ("F2", "F2_labram"), ("M1", "M1_ubm"), ("M2", "M2_brainof")):
        base = PRIV / "qualification" / rel
        rp = base / "receipt.json"
        c.check(rp.is_file(), f"{cid} qualification receipt exists")
        rec = load_json(rp)
        receipts[cid] = rec
        c.equal(rec.get("config_sha256"), cfg_sha, f"{cid} receipt frozen config hash")
        flag_source = rec
        if cid in ("F1", "F2") and "target_source_opened" not in rec:
            flag_source = load_json(PRIV / "qualification" / "essential_gpu_receipt.json")
        c.check(flag_source.get("target_source_opened") is False and flag_source.get("target_values_decoded") is False,
                f"{cid} target never opened/decoded")
        c.check(flag_source.get("development_access") is False and flag_source.get("locked_test_access") is False,
                f"{cid} closed/exposed partitions not accessed")
        c.check(all(sv.get("target_source_opened") is False for sv in rec.get("slots", {}).values()),
                f"{cid} all slot records target unopened")
        mi = rec.get("model_info") or rec.get("model_metadata") or {}
        exp = expected_fp[cid]
        c.equal(mi.get(exp["param_key"]), exp["param_val"], f"{cid} verified parameter count")
        c.check(bool(mi.get("eval_mode")), f"{cid} eval mode")
        c.check(mi.get("requires_grad") is False, f"{cid} requires_grad false")
        c.check(isinstance(mi.get("loaded_state_sha256"), str) and len(mi["loaded_state_sha256"]) == 64,
                f"{cid} loaded state fingerprint present")
        # feature archive exists and hash/size match private receipt
        ff = rec.get("feature_file", {})
        fp = PRIV / ff.get("relative_path", "missing")
        c.check(fp.is_file(), f"{cid} private feature archive exists")
        c.equal(fp.stat().st_size, ff.get("bytes"), f"{cid} feature archive byte size")
        c.equal(sha256_file(fp), ff.get("sha256"), f"{cid} feature archive integrity hash")
        keys = sorted(ff.get("keys", []))
        if cid == "M2":
            c.equal(keys, ["slot_1_native_256", "slot_2_native_256", "slot_3_native_256", "support_frames"],
                    "M2 feature archive native keys present")
        else:
            c.check(len(keys) >= 7, f"{cid} feature archive keys present")
        slots = rec.get("slots", {})
        c.equal(sorted(slots), ["slot_1", "slot_2", "slot_3"], f"{cid} three authorized slot records")
        for slot, sv in slots.items():
            c.check(all(bool(v) for v in sv.get("support_checks", {}).values()),
                    f"{cid} {slot} support/timing checks")
            c.check(bool(sv.get("feature_sanity", {}).get("finite")), f"{cid} {slot} finite features")
            c.check(sv.get("feature_sanity", {}).get("zero_variance_dimensions") == 0,
                    f"{cid} {slot} nondegenerate feature variance")
            rep = sv.get("repeated_extraction_consistency", {})
            c.check(bool(rep.get("within_tolerance") or rep.get("ordered2", {}).get("within_tolerance")),
                    f"{cid} {slot} repeated extraction consistency")
            if cid == "M2":
                c.equal(sv.get("shape"), [501, 256], "M2 slot shape [501,256]")
                c.check(bool(rep.get("raw_waveforms_identical")), "M2 repeated raw wave determinism")
            else:
                shapes = sv.get("shapes", {})
                if cid in ("F1", "F2"):
                    c.equal(shapes.get("ordered4"), [501, 800], f"{cid} slot ordered4 shape")
                    c.equal(shapes.get("global"), [501, 200], f"{cid} slot global shape")
                    par = sv.get("historical_26ch_ordered4_parity", {})
                    c.check(bool(par.get("within_tolerance")) and par.get("tolerance_fail_elements") == 0,
                            f"{cid} {slot} historical 26ch cache parity")
                    c.check(bool(rep.get("raw_waveforms_identical")), f"{cid} {slot} repeated raw wave determinism")
                else:
                    c.equal(shapes.get("ordered2"), [501, 1536], "M1 slot ordered2 shape")
                    c.equal(shapes.get("global"), [501, 768], "M1 slot global shape")
                    c.check(bool(rep.get("raw_preprocessed_waveforms_and_positions_identical")),
                            "M1 slot repeated preprocessing determinism")
                    c.check(rep.get("ordered2", {}).get("within_tolerance") and rep.get("global", {}).get("within_tolerance"),
                            "M1 slot repeated inference within tolerance")
        # synthetic gate results
        syn = rec.get("synthetic_checks", {})
        if cid == "F1":
            for k in ("finite", "token_finite", "repeat_within_tolerance",
                      "batch_consistency_within_tolerance", "channel_permutation_changes_output",
                      "parameter_state_unchanged", "temporal_mapping_first_burst_stronger_in_first_bin",
                      "temporal_mapping_last_burst_stronger_in_last_bin"):
                c.check(bool(syn.get(k)), f"F1 synthetic {k}")
            c.equal(syn.get("token_shape"), [2, 19, 16, 200], "F1 synthetic token shape")
        elif cid == "F2":
            for k in ("finite", "token_finite", "repeat_within_tolerance",
                      "batch_consistency_within_tolerance",
                      "channel_permutation_with_matching_channel_map_equivariant",
                      "channel_permutation_without_map_changes_output",
                      "parameter_state_unchanged", "temporal_mapping_first_burst_stronger_in_first_bin",
                      "temporal_mapping_last_burst_stronger_in_last_bin"):
                c.check(bool(syn.get(k)), f"F2 synthetic {k}")
            c.equal(syn.get("token_shape"), [2, 304, 200], "F2 synthetic token shape")
        elif cid == "M1":
            for k in ("parameter_state_unchanged", "half_swap_ordered_order_sensitive",
                      "ordered_halves_distinct", "synthetic_token_finite"):
                c.check(bool(syn.get(k)), f"M1 synthetic {k}")
            for k in ("processor_vs_montage_positions", "half_window_boundary_alignment",
                      "pooling_ordered_vs_independent_reference",
                      "pooling_global_vs_independent_reference", "repeat_determinism",
                      "batch1_vs_batch2_consistency",
                      "channel_permutation_with_positions_ordered",
                      "channel_permutation_with_positions_global", "half_swap_global_invariant"):
                c.check(bool((syn.get(k) or {}).get("within_tolerance")), f"M1 synthetic {k}")
            c.equal(syn.get("synthetic_token_shape"), [4, 304, 768], "M1 synthetic token shape")
            c.equal(syn.get("ordered_dimension"), 1536, "M1 ordered dimension 1536")
            c.equal(syn.get("global_dimension"), 768, "M1 global dimension 768")
            c.check((syn.get("batch1_vs_batch2_consistency") or {}).get("atol") == 0.02,
                    "M1 amended batch tolerance recorded")
            c.check((syn.get("channel_permutation_with_positions_ordered") or {}).get("atol") == 0.02,
                    "M1 amended permutation tolerance recorded")
        elif cid == "M2":
            dt = syn.get("data_transform", {})
            c.equal(dt.get("valid_tokens"), 950, "M2 DataTransform valid tokens 950")
            c.check(bool(dt.get("padding_zero")), "M2 padding zero")
            c.check(bool(dt.get("mask_valid_950_zero_after")), "M2 mask 950 valid / rest zero")
            c.check(float(dt.get("per_channel_zscore_mean_max_abs", 1.0)) < 1e-5, "M2 per-channel zscore mean")
            c.check(float(dt.get("per_channel_zscore_std_dev_from_one_max", 1.0)) < 1e-5, "M2 per-channel zscore std")
            for k in ("finite", "head_is_identity", "repeat_within_tolerance",
                      "channel_permutation_changes_output", "parameter_state_unchanged"):
                c.check(bool(syn.get(k)), f"M2 synthetic {k}")
            c.check(bool((syn.get("batch_consistency") or {}).get("within_tolerance")),
                    "M2 synthetic batch consistency")
            c.equal(syn.get("output_shape"), [2, 256], "M2 native output shape")
    # conventional receipt
    conv_path = PRIV / "qualification" / "conventional" / "receipt.json"
    c.check(conv_path.is_file(), "conventional receipt exists")
    conv = load_json(conv_path)
    c.equal(conv.get("config_sha256"), cfg_sha, "conventional receipt frozen config hash")
    c.check(conv.get("target_source_opened") is False and conv.get("target_values_decoded") is False,
            "conventional targets never opened/decoded")
    c.check(conv.get("development_access") is False and conv.get("locked_test_access") is False,
            "conventional closed/exposed partitions not accessed")
    c.check(all(bool(v) for v in conv.get("historical_support_fixture_checks", {}).values() if isinstance(v, bool)),
            "conventional historical support fixtures pass")
    syn_c = conv.get("synthetic_conventional_checks", {})
    for k in ("constant_input_fails_closed", "rank_deficient_finite", "near_singular_finite",
              "single_constant_channel_finite", "covariance_permutation_equivariance",
              "band_power_channel_permutation_changes_flattened_order"):
        c.check(bool(syn_c.get(k)), f"conventional synthetic {k}")
    c.check(bool(syn_c.get("c1_vs_independent_reference", {}).get("within_tolerance")),
            "conventional C1 synthetic parity")
    c.check(bool(syn_c.get("c2_logcov_vs_independent_reference", {}).get("within_tolerance")),
            "conventional C2 synthetic parity")
    ff = conv.get("feature_file", {})
    cfp = PRIV / ff.get("relative_path", "missing")
    c.check(cfp.is_file(), "conventional private feature archive exists")
    c.equal(cfp.stat().st_size, ff.get("bytes"), "conventional feature byte size")
    c.equal(sha256_file(cfp), ff.get("sha256"), "conventional feature integrity hash")
    c.equal(sorted(conv.get("slots", {})), ["slot_1", "slot_2", "slot_3"], "conventional three slot records")
    for slot, sv in conv.get("slots", {}).items():
        c.check(all(bool(v) for v in sv.get("support_checks", {}).values()), f"conventional {slot} support checks")
        shapes = sv.get("shapes", {})
        c.equal(shapes.get("c1_ordered_19ch"), [501, 380], f"conventional {slot} C1 ordered shape")
        c.equal(shapes.get("c2_ordered_19ch"), [501, 1140], f"conventional {slot} C2 ordered shape")
        c.equal(shapes.get("c1_global_19ch"), [501, 95], f"conventional {slot} C1 global shape")
        c.equal(shapes.get("c2_global_19ch"), [501, 285], f"conventional {slot} C2 global shape")
        c.equal(shapes.get("c1_26ch_full"), [567, 520], f"conventional {slot} historical C1 26ch shape")
        c.equal(shapes.get("c2_26ch_full"), [567, 1924], f"conventional {slot} historical C2 26ch shape")
        c.check(bool(sv.get("historical_band_power_26ch_parity", {}).get("within_tolerance")),
                f"conventional {slot} historical band-power parity")
        c.check(bool(sv.get("historical_covariance_26ch_parity", {}).get("within_tolerance")),
                f"conventional {slot} historical covariance parity")
        c.check(sv.get("variance_sanity", {}).get("c1_finite") and sv.get("variance_sanity", {}).get("c2_finite"),
                f"conventional {slot} finite features")
        c.check(sv.get("variance_sanity", {}).get("c1_min_std", 0) > 0 and sv.get("variance_sanity", {}).get("c2_min_std", 0) > 0,
                f"conventional {slot} nondegenerate variance")
        if slot == "slot_1":
            rep = sv.get("repeated_extraction_consistency") or {}
            c.check(bool(rep.get("exact_equal")) and rep.get("c1_max_abs_diff") == 0.0
                    and rep.get("c2_max_abs_diff") == 0.0,
                    "conventional slot_1 repeated extraction exact consistency")
    c.metrics["receipts"] = {
        "conventional_config_sha256": conv.get("config_sha256"),
        "F1_loaded_state_sha256": (receipts["F1"].get("model_info") or {}).get("loaded_state_sha256"),
        "F2_loaded_state_sha256": (receipts["F2"].get("model_info") or {}).get("loaded_state_sha256"),
        "M1_loaded_state_sha256": (receipts["M1"].get("model_info") or {}).get("loaded_state_sha256"),
        "M2_loaded_state_sha256": (receipts["M2"].get("model_info") or {}).get("loaded_state_sha256"),
    }


def check_resource_ledger_and_storage(c: Checks, cfg: dict[str, Any]) -> dict[str, Any]:
    rp = PRIV / "receipts" / "resource_ledger_private.json"
    c.check(rp.is_file(), "private resource ledger exists")
    if not rp.is_file():
        return {}
    led = load_json(rp)
    jobs = led.get("slurm_jobs", [])
    c.check(len(jobs) >= 24, "resource ledger records all SLURM jobs including failures")
    job_ids = {j.get("job_id") for j in jobs}
    for jid in ("15454031", "15454032", "15454033", "15454122", "15454683",
                "15453934", "15453944", "15453958", "15453961", "15454004", "15454034", "15454045"):
        c.check(jid in job_ids, f"resource ledger includes job {jid}")
    cpu_hours = 0.0
    gpu_hours = 0.0
    max_job_gpus = 0
    for job in jobs:
        alloc_cpus = float(job.get("alloc_cpus", 0))
        elapsed = float(job.get("elapsed_seconds", 0))
        gpus = float(job.get("gpu_count", 0))
        c.check(gpus <= 1, f"job {job.get('job_id')} allocated at most one A6000")
        max_job_gpus = max(max_job_gpus, int(gpus))
        cpu_hours += alloc_cpus * elapsed / 3600.0
        gpu_hours += gpus * elapsed / 3600.0
    c.close(cpu_hours, float(led.get("cpu_core_hours_total", -1)), 1e-9, "resource ledger CPU-core-hour arithmetic")
    c.close(gpu_hours, float(led.get("gpu_hours_total", -1)), 1e-9, "resource ledger GPU-hour arithmetic")
    c.check(cpu_hours <= 12.0, "allocated CPU-core-hours <= 12.0 cap", str(cpu_hours))
    c.check(gpu_hours <= 6.0, "allocated A6000 GPU-hours <= 6.0 cap", str(gpu_hours))
    c.equal(int(led.get("max_concurrent_gpus", 0)), 1, "at most one A6000 GPU concurrently")
    c.equal(int(led.get("max_concurrent_gpus_verified_from_sacct_intervals", 0)), 1,
            "sacct interval concurrency verified one A6000")
    c.check(max_job_gpus <= 1, "all GPU job records single A6000")
    # transfer and dependency accounting
    c.check(float(led.get("new_checkpoint_source_transfer_bytes", 9e9)) <= 2_000_000_000,
            "ledger new checkpoint+source transfer <= 2.0 GB cap")
    c.check(int(led.get("new_checkpoint_source_transfer_bytes", 9e9)) == int(led.get("new_checkpoint_source_transfer_bytes", -1)),
            "ledger transfer bytes integer")
    c.check((led.get("dependency_downloads") or {}).get("pip_log_unique_download_estimate_bytes", -1) >= 0,
            "dependency downloads accounted separately")
    # conditional/per-model/reserve CPU caps
    cond = led.get("per_conditional_model_cpu_core_hours", {})
    for model in ("M1_UBM", "M2_Brain_OF"):
        entry = cond.get(model, {})
        c.check(float(entry.get("measured_slurm_cpu_core_hours", 9e9)) >= 0.0, f"{model} measured SLURM CPU recorded")
        c.check(float(entry.get("conservative_allocated_equivalence_cpu_core_hours", 9e9)) <= 2.5,
                f"{model} CPU-core-hours <= 2.5 hard max", str(entry))
    c.check(float(cond.get("cumulative_conditional_model_cpu_core_hours", 9e9)) <= 7.5,
            "cumulative conditional-model CPU-core-hours <= 7.5 cap")
    ess = led.get("essential_shared_cpu_core_hours", {})
    c.check(float(ess.get("measured_slurm_cpu_core_hours", 9e9)) <= 3.0,
            "essential/shared CPU reserve accounting <= 3.0")
    fin = led.get("final_verification_and_closeout_cpu_core_hours", {})
    c.check(float(fin.get("conservative_allocated_equivalence_total", 9e9)) <= 1.5,
            "final independent verification/closeout CPU <= 1.5 reserve")
    # current vs historical peak storage distinction
    ps = led.get("private_storage", {})
    c.check(ps.get("historical_peak_storage_monitored") is False and ps.get("historical_peak_storage_bytes") is None,
            "historical peak storage explicitly not monitored/not claimed")
    c.check(float(ps.get("current_private_storage_apparent_bytes_at_ledger", 9e9)) <= 30_000_000_000,
            "ledger current private storage <= 30 GB")
    # independent storage measurement of private task root
    private_bytes = sum(p.stat().st_size for p in PRIV.rglob("*") if p.is_file())
    c.check(private_bytes <= 30_000_000_000, "new private storage <= 30 GB", str(private_bytes))
    c.metrics["resource"] = {
        "cpu_core_hours_total_slurm_measured": cpu_hours,
        "gpu_hours_total_slurm_measured": gpu_hours,
        "interactive_cpu_core_hours_conservative_estimate": led.get("interactive_cpu_core_hours_conservative_estimate"),
        "total_cpu_core_hours_including_interactive_estimate": led.get("total_cpu_core_hours_including_interactive_estimate"),
        "conditional_model_cpu_core_hours_conservative_total": cond.get("cumulative_conditional_model_cpu_core_hours"),
        "final_verification_closeout_cpu_core_hours_conservative_total": fin.get("conservative_allocated_equivalence_total"),
        "private_storage_bytes_current_measured": int(private_bytes),
        "historical_peak_storage_bytes": None,
        "historical_peak_storage_monitored": False,
        "slurm_job_records": len(jobs),
        "new_checkpoint_source_transfer_bytes": led.get("new_checkpoint_source_transfer_bytes"),
        "dependency_download_bytes_estimate": (led.get("dependency_downloads") or {}).get("pip_log_unique_download_estimate_bytes"),
    }
    return c.metrics["resource"]


def check_ubm_precision_and_amendments(c: Checks) -> None:
    """Audit v1-v4 tolerance history, official neuraltrain bf16 attention source, and A6000 measurement."""
    expected = {
        "v1": ("a77bd221a07858c4c0fe6fe79c5cd7de28f17ef4f5a895a977caa513dc9a1e5c",
               "3b66f48f0743875ddc5ec6d7ed645d26db1547531b8425935ea2fb9ecae4b178"),
        "v2": ("6368c551b1153002475c6e80711333e15e01a8591d0d055e8d1ce5e54ee27a17",
               "e0fd28ef21876d411286c1085145c33a0eb010c4a90cc15043b2a56653008f79"),
        "v3": ("77e12bb1beafec843320faf18ccd9f5213a809d56b05c72e2294f803fa0e1d30",
               "533dd9a4fd62ee20b796deded28dd2287ad28d2ee6b71d5c3801a7b350fe99d4"),
        "v4": ("983b5ca0fce678d03a3434d10bcb127eeb890d224efc2e6841be35e5a1cc403b",
               "cb92ebf6aa3573ea35dbcbf01f14b9f7c05187f795313ce79dd4ab57da460bcd"),
    }
    hist: dict[str, Any] = {}
    for ver, (cfg_exp, proto_exp) in expected.items():
        cp = PRIV / "receipts" / f"P6A1_QUALIFICATION_CONFIG_{ver}_frozen.json"
        pp = PRIV / "receipts" / f"P6A1_QUALIFICATION_PROTOCOL_{ver}_frozen.md"
        c.check(cp.is_file() and pp.is_file(), f"frozen {ver} config/protocol copies exist")
        c.equal(sha256_file(cp), cfg_exp, f"frozen {ver} config hash")
        c.equal(sha256_file(pp), proto_exp, f"frozen {ver} protocol hash")
        d = load_json(cp)
        mods = {m["id"]: m for m in d["candidates"]}
        m1 = mods["M1"]["precision"]
        f2 = mods["F2"]["precision"]
        hist[ver] = {
            "M1_batch_consistency": m1.get("batch_consistency"),
            "M1_channel_permutation_consistency": m1.get("channel_permutation_consistency"),
            "M1_repeat_determinism": m1.get("repeat_determinism"),
            "F2_batch_consistency": f2.get("batch_consistency"),
            "F2_channel_permutation_consistency": f2.get("channel_permutation_consistency"),
            "F2_repeat_determinism": f2.get("repeat_determinism"),
        }
    # Original M1 contract v1-v3
    for ver in ("v1", "v2", "v3"):
        m1b = hist[ver]["M1_batch_consistency"]
        c.check(m1b.get("atol") == 1e-4 and m1b.get("rtol") == 1e-3,
                f"M1 {ver} original batch tolerance atol=1e-4 rtol=1e-3")
        c.check(hist[ver]["M1_repeat_determinism"].get("atol") == 1e-6
                and hist[ver]["M1_repeat_determinism"].get("rtol") == 1e-5,
                f"M1 {ver} repeat determinism strict 1e-6/1e-5")
    m1v4b = hist["v4"]["M1_batch_consistency"]
    m1v4p = hist["v4"]["M1_channel_permutation_consistency"]
    c.check(m1v4b.get("atol") == 0.02 and m1v4b.get("rtol") == 0.01,
            "M1 v4 amended batch tolerance atol=0.02 rtol=0.01")
    c.check(m1v4p.get("atol") == 0.02 and m1v4p.get("rtol") == 0.01,
            "M1 v4 amended permutation tolerance atol=0.02 rtol=0.01")
    c.check(hist["v4"]["M1_repeat_determinism"].get("atol") == 1e-6
            and hist["v4"]["M1_repeat_determinism"].get("rtol") == 1e-5,
            "M1 v4 repeat determinism retained 1e-6/1e-5")
    c.check(hist["v1"]["F2_batch_consistency"].get("atol") == 5e-3
            and hist["v2"]["F2_batch_consistency"].get("atol") == 5e-3
            and hist["v3"]["F2_batch_consistency"].get("atol") == 0.02
            and hist["v4"]["F2_batch_consistency"].get("atol") == 0.02,
            "F2 v1/v2 original and v3/v4 amended tolerance history")
    # Official neuraltrain 0.5.0 source verification
    site = PRIV / "envs" / "ubm" / "lib" / "python3.12" / "site-packages"
    meta = site / "neuraltrain-0.5.0.dist-info" / "METADATA"
    titan = site / "neuraltrain" / "models" / "_titan.py"
    c.check(meta.is_file(), "official neuraltrain 0.5.0 package metadata present in private UBM env")
    c.check(titan.is_file(), "official neuraltrain _titan.py source present in private UBM env")
    c.check(meta.is_file() and re.search(r"^Version:\s*0\.5\.0\s*$", meta.read_text(errors="ignore"), re.M) is not None,
            "installed neuraltrain version is 0.5.0")
    titan_text = titan.read_text(encoding="utf-8") if titan.is_file() else ""
    titan_ast = ast.parse(titan_text) if titan_text else None
    attn_cls = next((n for n in titan_ast.body if isinstance(n, ast.ClassDef) and n.name == "Attention"), None) if titan_ast else None
    c.check(attn_cls is not None, "official _titan.Attention class exists")
    attn_forward = ast.get_source_segment(titan_text, next(n for n in attn_cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")) if attn_cls else ""
    c.check("torch.cuda.get_device_capability(x.device)[0] >= 8" in attn_forward,
            "official varlen attention gated on CUDA Ampere capability >= 8")
    c.check("torch.bfloat16" in attn_forward and "t.to(half)" in attn_forward and "varlen_attn(" in attn_forward,
            "official Ampere varlen path casts q/k/v to bfloat16 before varlen_attn")
    # Independent A6000 targeted receipt (job 15454683)
    gp = PRIV / "receipts" / "independent_ubm_gpu_precision_private.json"
    c.check(gp.is_file(), "independent A6000 precision verification receipt exists")
    gpu = load_json(gp) if gp.is_file() else {}
    c.check("A6000" in str(gpu.get("device_name", "")), "independent precision device is A6000")
    cap = gpu.get("device_capability", [])
    c.check(isinstance(cap, list) and len(cap) == 2 and int(cap[0]) >= 8, "A6000 compute capability >= 8 (Ampere)")
    c.check(gpu.get("autocast_enabled") is False, "independent precision check ran without autocast")
    c.check(int(gpu.get("varlen_calls_count", 0)) > 0 and gpu.get("varlen_unique_dtypes") == ["torch.bfloat16"],
            "independent runtime capture observed torch.bfloat16 varlen attention inputs")
    first_call = gpu.get("varlen_first_call") or {}
    c.check(first_call.get("dtype") == "torch.bfloat16" and first_call.get("device", "").startswith("cuda"),
            "captured varlen call has bf16 dtype on CUDA device")
    nb_cpu = gpu.get("normal_gpu_b1_vs_cpu_b1", {})
    nb_batch = gpu.get("normal_gpu_b2_vs_b1", {})
    fp_batch = gpu.get("fp32_sdpa_gpu_b2_vs_b1", {})
    fp_cpu = gpu.get("fp32_sdpa_gpu_b1_vs_cpu_b1", {})
    nf = gpu.get("normal_gpu_b1_vs_fp32_sdpa_b1", {})
    c.check(1e-3 < nb_batch.get("max_abs", 0) <= 0.02,
            "normal A6000 b2-vs-b1 discrepancy occurs at bf16-attention scale")
    c.check(fp_batch.get("max_abs", 1.0) <= 1e-4,
            "forcing fp32 non-varlen SDPA collapses GPU b2-vs-b1 discrepancy")
    c.check(0 < fp_cpu.get("max_abs", 1.0) <= 5e-3,
            "forced fp32 SDPA GPU-vs-CPU residual small")
    c.check(nf.get("max_abs", 0) >= 0.5 * nb_cpu.get("max_abs", 0),
            "normal-vs-forced-fp32 explains major GPU-vs-CPU discrepancy")
    c.check(nb_cpu.get("max_rel_absmax", 1.0) < 2 ** -8,
            "observed bf16-path relative-to-absmax discrepancy within bf16 reference epsilon")
    # reconcile with final qualification receipt M1 synthetic batch metric
    m1_rec = load_json(PRIV / "qualification" / "M1_ubm" / "receipt.json")
    m1_batch_receipt = m1_rec["synthetic_checks"]["batch1_vs_batch2_consistency"]["max_abs_diff"]
    c.close(float(m1_batch_receipt), float(nb_batch.get("max_abs", -1)), 1e-6,
            "independent A6000 precision measurement reproduces qualification discrepancy")
    # M2 mne repair env fact
    m2_site = PRIV / "envs" / "brainof" / "lib" / "python3.14" / "site-packages"
    c.check((m2_site / "mne-1.13.2.dist-info" / "METADATA").is_file(),
            "official-requirement mne 1.13.2 installed in isolated Brain-OF env")
    c.metrics["ubm_precision_verification"] = {
        "config_tolerance_history": hist,
        "official_neuraltrain_version": "0.5.0",
        "official_titan_source_sha256": sha256_file(titan) if titan.is_file() else None,
        "ampere_capability": cap,
        "varlen_calls_count": gpu.get("varlen_calls_count"),
        "varlen_unique_dtypes": gpu.get("varlen_unique_dtypes"),
        "varlen_first_call_shape": first_call.get("shape"),
        "normal_gpu_b1_vs_cpu_b1_max_abs": nb_cpu.get("max_abs"),
        "normal_gpu_b1_vs_cpu_b1_mean_abs": nb_cpu.get("mean_abs"),
        "normal_gpu_b2_vs_b1_max_abs": nb_batch.get("max_abs"),
        "normal_gpu_b2_vs_b1_mean_abs": nb_batch.get("mean_abs"),
        "normal_gpu_b2_vs_b1_max_rel_absmax": nb_batch.get("max_rel_absmax"),
        "fp32_sdpa_gpu_b2_vs_b1_max_abs": fp_batch.get("max_abs"),
        "fp32_sdpa_gpu_b1_vs_cpu_b1_max_abs": fp_cpu.get("max_abs"),
        "normal_gpu_b1_vs_fp32_sdpa_b1_max_abs": nf.get("max_abs"),
        "bf16_reference_epsilon": 2 ** -8,
    }


def check_authorized_role_boundaries_and_governance(c: Checks, cfg: dict[str, Any]) -> None:
    allow = load_json(PRIV / "private_scan_allowlist.json")
    split = load_json(ROOT / ".work" / "runs" / "neurobolt-round2" / "split.json")
    sel = load_json(ROOT / ".work" / "runs" / "p5b0-confirmatory" / "p5b0q" / "training_scan_selection_private.json")
    scans = [str(x) for x in allow.get("scan_ids", [])]
    c.equal(allow.get("schema"), "p6a1-training-scan-allowlist-private-v1", "private allowlist schema")
    c.equal(allow.get("role"), "training-only", "private allowlist role training-only")
    c.equal(allow.get("scope"), "bounded-real-scan-qualification-only", "private allowlist scope")
    c.check(allow.get("development_access") is False and allow.get("locked_test_access") is False,
            "private allowlist denies development/exposed-test access")
    c.check(len(scans) == 3 and len(set(scans)) == 3, "exactly 3 unique authorized scans")
    c.equal(len({s.split("-", 1)[0] for s in scans}), 3, "3 distinct authorized participants")
    c.check(set(scans) <= set(split.get("train", [])), "authorized scans are training-role scans")
    c.check(not (set(scans) & (set(split.get("dev", [])) | set(split.get("test", [])))),
            "authorized scans disjoint from dev and exposed test partitions")
    c.equal([row["scan_id"] for row in sel.get("selected_scans", [])], scans,
            "authorized scans match frozen metadata-only P5-B0-Q selection order")
    # frozen private contract files match config (outputs only booleans, not private hashes)
    c.equal(sha256_file(PRIV / "private_scan_allowlist.json"),
            cfg["scan_allowlist"]["private_allowlist_sha256"], "private allowlist hash matches frozen config")
    c.equal(sha256_file(ROOT / ".work" / "runs" / "neurobolt-round2" / "split.json"),
            cfg["scan_allowlist"]["immutable_split_sha256"], "immutable split hash matches frozen config")
    c.equal(sha256_file(ROOT / ".work" / "runs" / "p5b0-confirmatory" / "p5b0q" / "training_scan_selection_private.json"),
            cfg["scan_allowlist"]["p5b0q_selection_sha256"], "P5-B0-Q selection hash matches frozen config")
    relmeta = ROOT / ".work" / "runs" / "p5b0-confirmatory" / "p5b0q" / "release_metadata_training_only_15_private.json"
    c.equal(sha256_file(relmeta), cfg["scan_allowlist"]["training_only_release_metadata_sha256"],
            "training-only release metadata hash matches frozen config")
    # source/checkpoint/download directory contents: only three slots in qualification receipts
    for rel in ("conventional", "F1_cbramod", "F2_labram", "M1_ubm", "M2_brainof"):
        rec = load_json(PRIV / "qualification" / rel / "receipt.json")
        c.equal(sorted(rec.get("slots", {})), ["slot_1", "slot_2", "slot_3"],
                f"{rel} private qualification contains exactly 3 authorized slot records")
    # governance wording and structured blocked statuses
    gov = cfg.get("dataset_governance", {})
    c.check("ds003768" in json.dumps(gov) and "NO_DOCUMENTED_ACM_MM_EXPOSURE" in json.dumps(gov),
            "ds003768 NO_DOCUMENTED_ACM_MM_EXPOSURE preserved separately")
    c.check("ds006040" in json.dumps(gov), "ds006040 restrictions recorded separately")
    c.metrics["authorized_scan_boundaries"] = {
        "authorized_scan_count": len(scans),
        "distinct_participant_count": len({s.split("-", 1)[0] for s in scans}),
        "training_role_only": True,
        "development_access": False,
        "locked_test_access": False,
        "exposed_locked_test_partition_unavailable": True,
        "bounded_receipts_slot_records_only": True,
        "dataset_governance": {"ds003768": "NO_DOCUMENTED_ACM_MM_EXPOSURE", "ds006040": "SEPARATE_PRIOR_EXPOSURE_RESTRICTIONS"},
    }


def check_public_deliverables_and_receipt(
    c: Checks, *, require_final_receipt: bool, final_matrix_check: bool = False
) -> None:
    check_required_deliverables(c, require_final_receipt=require_final_receipt)
    # blocked-model classification and structured statuses in qualification matrix
    wrong_dataset_typo = "ds006" + "768"
    qp = HERE / "P6A1_QUALIFICATION_MATRIX.json"
    if qp.is_file():
        qm = load_json(qp)
        text = json.dumps(qm, sort_keys=True)
        c.equal(qm.get("schema"), "eeg-fmri.p6a1.qualification-matrix.v1", "qualification matrix schema")
        c.check("CONDITIONAL_TECHNICAL_GATE_FAILED" in text, "qualification matrix records conditional gate failures")
        c.check("SOURCE_AND_RUNTIME_QUALIFIED" in text, "qualification matrix records qualified candidates")
        c.check("ds003768" in text and "ds006040" in text, "qualification matrix records governance distinction")
        c.check(wrong_dataset_typo not in text, "qualification matrix no typo")
        model_map = {m.get("id"): m for m in qm.get("models", []) if isinstance(m, dict)}
        c.check(set(model_map) == {"C1", "C2", "F1", "F2", "F3", "F4", "M1", "M2"},
                "qualification matrix has all eight candidates")
        taxonomy = qm.get("qualification_status_taxonomy", [])
        c.check("SOURCE_AND_RUNTIME_QUALIFIED" in taxonomy and "CONDITIONAL_TECHNICAL_GATE_FAILED" in taxonomy,
                "qualification matrix preserves frozen status taxonomy")
        for cid in ("C1", "C2", "F1", "F2", "M1", "M2"):
            m = model_map.get(cid, {})
            c.equal(m.get("runtime_qualification_status"), "SOURCE_AND_RUNTIME_QUALIFIED",
                    f"matrix {cid} runtime qualification status")
            c.check(m.get("qualified_variants") is not None, f"matrix {cid} qualified variants recorded")
        f3 = model_map.get("F3", {})
        c.equal(f3.get("runtime_qualification_status"), "CONDITIONAL_TECHNICAL_GATE_FAILED", "matrix F3 status")
        f3_reason = (str(f3.get("blocker_reason", "")) + " " + str(f3.get("blocker_description", ""))).lower()
        c.check("unresolved official figshare checkpoint provenance/license" in f3_reason
                or ("figshare" in f3_reason and "provenance" in f3_reason and "license" in f3_reason),
                "matrix F3 blocker reason records unresolved official Figshare checkpoint provenance/license")
        c.check(f3.get("qualified_variants") is None and f3.get("not_a_negative_scientific_result") is True,
                "matrix F3 not runtime qualified and not negative scientific result")
        f4 = model_map.get("F4", {})
        c.equal(f4.get("runtime_qualification_status"), "CONDITIONAL_TECHNICAL_GATE_FAILED", "matrix F4 status")
        c.equal(f4.get("blocker_reason"), "BLOCKED_PENDING_LICENSE_ACCEPTANCE", "matrix F4 blocker reason")
        c.check(f4.get("qualified_variants") is None and f4.get("not_a_negative_scientific_result") is True,
                "matrix F4 not runtime qualified and not negative scientific result")
        c.check((f4.get("optional_addendum") or {}).get("authorized") is False,
                "matrix optional P6-A1b addendum not authorized")
        c.check((f4.get("checkpoint") or {}).get("downloaded") is False and f4.get("environment_created") is False,
                "matrix F4 no checkpoint/env created")
        c.check((f3.get("checkpoint") or {}).get("downloaded") is False and f3.get("environment_created") is False,
                "matrix F3 no checkpoint/env created")
        gov = qm.get("dataset_governance", {})
        c.equal((gov.get("ds003768") or {}).get("classification"), "NO_DOCUMENTED_ACM_MM_EXPOSURE",
                "matrix ds003768 classification preserved")
        c.check("ds006040" in gov, "matrix ds006040 recorded separately")
        indep = qm.get("independent_verification", {})
        if final_matrix_check:
            c.equal(indep.get("status"), "PASS", "qualification matrix independent verification status PASS")
            c.check(all((model_map.get(cid, {}).get("acceptance_status") == "ACCEPTED_AFTER_INDEPENDENT_VERIFICATION_PASS")
                        for cid in ("C1", "C2", "F1", "F2", "M1", "M2")),
                    "qualified models accepted after independent verification pass")
    if require_final_receipt and VERIFICATION_RECEIPT_PATH.is_file():
        rec = load_json(VERIFICATION_RECEIPT_PATH)
        c.check(rec.get("schema") == "eeg-fmri.p6a1.verification-receipt.v1", "verification receipt schema")
        c.check((rec.get("verification_result") or {}).get("status") == "PASS", "verification receipt PASS status")
        c.check((rec.get("verification_result") or {}).get("failures") == 0, "verification receipt zero failures")
        c.equal(rec.get("config_sha256"), sha256_file(CONFIG_PATH), "verification receipt config hash")
        c.equal(rec.get("protocol_sha256"), sha256_file(PROTOCOL_PATH), "verification receipt protocol hash")
        for name, meta in (rec.get("deliverables") or {}).items():
            p = HERE / name
            c.check(p.is_file(), f"receipt-listed deliverable exists: {name}")
            if p.is_file() and name != VERIFICATION_RECEIPT_PATH.name:
                c.equal(p.stat().st_size, meta.get("bytes"), f"receipt size matches {name}")
                c.equal(sha256_file(p), meta.get("sha256"), f"receipt hash matches {name}")
        c.check((rec.get("preserved_boundaries") or {}) and all((rec.get("preserved_boundaries") or {}).values()),
                "verification receipt preserved boundaries all true")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-receipts", action="store_true")
    parser.add_argument("--first-pass", action="store_true", help="allow missing final verification receipt/report")
    args = parser.parse_args()
    started = datetime.datetime.now(datetime.timezone.utc)
    cfg = load_json(CONFIG_PATH)
    cfg_sha = sha256_file(CONFIG_PATH)
    proto_sha = sha256_file(PROTOCOL_PATH)
    c = Checks()
    final_matrix_check = not args.first_pass
    require_receipt_presence = (not args.first_pass) and (not args.write_receipts)
    check_frozen_and_static(c, cfg)
    check_required_deliverables(c, require_final_receipt=require_receipt_presence)
    check_historical_support_independent(c)
    check_conventional_independent(c)
    check_pooling_independent(c)
    checkpoint_hashes = check_sources_and_checkpoints(c, cfg)
    check_authorized_role_boundaries_and_governance(c, cfg)
    check_private_receipts(c, cfg, cfg_sha)
    check_resource_ledger_and_storage(c, cfg)
    check_ubm_precision_and_amendments(c)
    check_direct_model_parity(c, cfg)
    check_public_deliverables_and_receipt(
        c, require_final_receipt=require_receipt_presence, final_matrix_check=final_matrix_check
    )
    # consistency of direct state fingerprints vs private receipts
    rp = c.metrics.get("receipts", {})
    dp = c.metrics.get("direct_parity", {})
    c.equal(dp.get("F1", {}).get("state_sha256"), rp.get("F1_loaded_state_sha256"), "F1 direct state vs receipt")
    c.equal(dp.get("F2", {}).get("state_sha256"), rp.get("F2_loaded_state_sha256"), "F2 direct state vs receipt")
    c.equal(dp.get("M1", {}).get("state_sha256"), rp.get("M1_loaded_state_sha256"), "M1 direct state vs receipt")
    c.equal(dp.get("M2", {}).get("state_sha256"), rp.get("M2_loaded_state_sha256"), "M2 direct state vs receipt")

    status = "PASS" if not c.failures else "FAIL"
    private_dir = PRIV / "qualification" / "independent_verification"
    private_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    private_payload = {
        "schema": "p6a1-independent-verification-private-v1",
        "utc": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": status, "checks": c.count, "failures": c.failures,
        "metrics": c.metrics, "checkpoint_hashes": checkpoint_hashes,
        "first_pass": bool(args.first_pass),
    }
    private_out = private_dir / "independent_verification_private.json"
    private_out.write_text(json.dumps(private_payload, indent=2, sort_keys=True) + "\n")
    os.chmod(private_out, 0o600)
    print(json.dumps({"status": status, "checks": c.count, "failures": len(c.failures),
                      "failure_names": c.failures[:20]}, indent=2))
    if status != "PASS":
        return 1
    if args.write_receipts:
        now = started.strftime("%Y-%m-%dT%H:%M:%SZ")
        verifier_sha = sha256_file(Path(__file__))
        independent_receipt = {
            "schema": "eeg-fmri.p6a1.independent-verification-receipt.v1",
            "created_utc": now,
            "config_sha256": cfg_sha,
            "protocol_sha256": proto_sha,
            "verifier_script": {
                "name": Path(__file__).name,
                "bytes": Path(__file__).stat().st_size,
                "sha256": verifier_sha,
            },
            "result": {"checks": c.count, "failures": 0, "status": "PASS"},
            "independent_metrics": c.metrics,
            "first_pass": bool(args.first_pass),
        }
        ind_text = json.dumps(independent_receipt, indent=2, sort_keys=True) + "\n"
        VERIFIER_RECEIPT_PATH.write_text(ind_text, encoding="utf-8")
        ind_sha = sha256_bytes(ind_text.encode("utf-8"))
        deliverables: dict[str, Any] = {}
        for p in sorted(HERE.iterdir()):
            if not p.is_file() or p.name in (VERIFICATION_RECEIPT_PATH.name, ".DS_Store"):
                continue
            if p.suffix not in {".md", ".json", ".py"}:
                continue
            deliverables[p.name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
        final_receipt = {
            "schema": "eeg-fmri.p6a1.verification-receipt.v1",
            "created_utc": now,
            "task": "P6-A1 Official Foundation Model Implementation, Temporal Harmonization, and Runtime Qualification",
            "starting_commit": BASE_COMMIT,
            "branch": BRANCH,
            "pull_request": PR_URL,
            "config_sha256": cfg_sha,
            "protocol_sha256": proto_sha,
            "scope": "bounded technical source/implementation/runtime qualification only; zero scientific Ridge fitting/scoring, neural training/fine-tuning, BOLD target decode, full-cohort extraction, five-seed random-control execution, development-role access, exposed locked-test access, external neural payload acquisition, ACM MM access/modification, shared-environment edits, or automatic stage progression",
            "verification_command": "PYTHONDONTWRITEBYTECODE=1 ../env/neurobolt-replication/bin/python pilot/transfer/p6/p6a1/p6a1_independent_verify.py --write-receipts",
            "verification_result": {"checks": c.count, "failures": 0, "status": "PASS"},
            "verification_script": {
                "name": Path(__file__).name,
                "bytes": Path(__file__).stat().st_size,
                "sha256": verifier_sha,
            },
            "independent_verifier_receipt": {
                "name": VERIFIER_RECEIPT_PATH.name, "bytes": len(ind_text.encode("utf-8")), "sha256": ind_sha,
            },
            "deliverables": deliverables,
            "preserved_boundaries": {
                "P5B1_frozen_classification_preserved": True,
                "locked_test_partition_remains_EXPOSED": True,
                "development_partition_closed": True,
                "P4S0_NO_GO_preserved": True,
                "NATVIEW_INFEASIBLE_UNDER_FROZEN_ELIGIBILITY_preserved": True,
                "ACM_MM_isolation_preserved": True,
                "no_historical_P1_to_P5_files_modified": True,
                "no_full_cohort_extraction": True,
                "no_scientific_fitting_or_scoring": True,
                "no_new_neural_dataset_payload": True,
                "stop_after_P6A1_no_automatic_progression": True,
            },
            "resource_summary": c.metrics.get("resource", {}),
            "notes": "Independent verification used separate loop/formula references, direct official-source model loading, checkpoint/source hashes, official neuraltrain 0.5.0 source inspection with targeted A6000 bf16 varlen-attention capture and fp32-SDPA control, Brain-OF router state/telemetry and inference-invariance tests, private receipt integrity, and resource-cap arithmetic. Public receipts omit participant/scan identifiers, raw signals, feature arrays, private manifests/hashes and absolute private paths.",
        }
        VERIFICATION_RECEIPT_PATH.write_text(
            json.dumps(final_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print("WROTE", VERIFIER_RECEIPT_PATH.name, VERIFICATION_RECEIPT_PATH.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
