#!/usr/bin/env python3
"""Deterministic synthetic tests for CMJ-0B preprocessing (no real HMC data)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

import preprocess as pp


def write_synthetic_subject(root: Path, subject_id: str, epoch2_scale: float = 1.0):
    rec_dir = root / "recordings"
    rec_dir.mkdir(parents=True, exist_ok=True)
    n_records = 60  # 60 s = two 30-s epochs
    ns = 8
    hb = 256 * (ns + 1)
    fixed = (
        b"0       " + b"SYNTH".ljust(80, b" ") + b"Startdate 01.01.24".ljust(80, b" ")
        + b"01.01.24" + b"00.00.00" + str(hb).encode().ljust(8) + b" " * 44
        + str(n_records).encode().ljust(8) + b"1".ljust(8) + str(ns).encode().ljust(4)
    )
    assert len(fixed) == 256
    labels = pp.EXPECTED_CHANNELS
    fields = [
        b"".join(lab.encode().ljust(16, b" ") for lab in labels),
        b"".join(b"x".ljust(80, b" ") for _ in range(ns)),
        b"".join(b"uV".ljust(8, b" ") for _ in range(ns)),
        b"".join((str(-2400 if lab == "ECG" else -800)).encode().ljust(8, b" ") for lab in labels),
        b"".join((str(2400 if lab == "ECG" else 800)).encode().ljust(8, b" ") for lab in labels),
        b"".join(b"-32768".ljust(8, b" ") for _ in range(ns)),
        b"".join(b"32767".ljust(8, b" ") for _ in range(ns)),
        b"".join(b"HP:0.2Hz LP:35Hz".ljust(80, b" ") for _ in range(ns)),
        b"".join(b"256".ljust(8, b" ") for _ in range(ns)),
        b"".join(b" " * 32 for _ in range(ns)),
    ]
    sys_header = b"".join(fields)
    assert len(sys_header) == ns * 256
    t = np.arange(n_records * 256, dtype=np.float64) / 256.0
    data = np.zeros((ns, n_records * 256), dtype="<i2")
    for j, lab in enumerate(labels):
        if j == 0:
            amp_uv = 100.0  # EEG passband 10 Hz
            sig = amp_uv * np.sin(2 * np.pi * 10.0 * t)
        elif j == 1:
            amp_uv = 100.0  # EEG stopband 60 Hz
            sig = amp_uv * np.sin(2 * np.pi * 60.0 * t)
        elif j == 7:
            sig = 100.0 * np.sin(2 * np.pi * 10.0 * t)
        else:
            sig = 20.0 * np.sin(2 * np.pi * 5.0 * t)
        if epoch2_scale != 1.0:
            sig = sig.copy(); sig[t >= 30.0] *= epoch2_scale
        pmin, pmax = pp_du_limits(lab)
        dmin, dmax = -32768, 32767
        dig = np.round((sig - pmin) / (pmax - pmin) * (dmax - dmin) + dmin).astype(np.int64)
        data[j] = np.clip(dig, dmin, dmax).astype("<i2")
    records = data.reshape(ns, n_records, 256).transpose(1, 0, 2).reshape(n_records, ns * 256)
    with open(rec_dir / f"{subject_id}.edf", "wb") as f:
        f.write(fixed + sys_header)
        f.write(records.astype("<i2").tobytes())
    # EDF+ scoring annotations: two stage rows + lights markers (text/TAL structurally matched)
    tals = [b"+0\x14\x14\x00",
            b"+0\x1530\x14Sleep stage W\x14\x00",
            b"+10\x150\x14Lights off@@SaO2\x14\x00",
            b"+30\x1530\x14Sleep stage N1\x14\x00",
            b"+55\x150\x14Lights on@@SaO2\x14\x00"]
    tal_bytes = b"".join(tals)
    # scoring EDF header: 1 annotation signal, header_bytes 512, n_records 1, record_duration 0
    sc_fixed = (
        b"0       " + b"SYNTH".ljust(80, b" ") + b"Startdate 01.01.24".ljust(80, b" ")
        + b"01.01.24" + b"00.00.00" + b"512".ljust(8) + b" " * 44 + b"1".ljust(8)
        + b"0".ljust(8) + b"1".ljust(4)
    )
    sc_fields = [
        b"EDF Annotations".ljust(16, b" "), b"".ljust(80, b" "), b"".ljust(8, b" "),
        b"-32768".ljust(8, b" "), b"32767".ljust(8, b" "), b"-32768".ljust(8, b" "),
        b"32767".ljust(8, b" "), b"".ljust(80, b" "), b"30720".ljust(8, b" "), b" " * 32,
    ]
    with open(rec_dir / f"{subject_id}_sleepscoring.edf", "wb") as f:
        f.write(sc_fixed + b"".join(sc_fields) + tal_bytes + b"\x00" * (30720 - len(tal_bytes)))
    txt = ("Date, Time, Recording onset, Duration, Annotation, Linked channel\n"
           "01.01.01, 00.00.00, 0, 30, Sleep stage W, \n"
           "01.01.01, 00.00.10, 10, 0, Lights off, SaO2\n"
           "01.01.01, 00.00.30, 30, 30, Sleep stage N1, \n"
           "01.01.01, 00.00.55, 55, 0, Lights on, SaO2\n")
    (rec_dir / f"{subject_id}_sleepscoring.txt").write_text(txt)


def pp_du_limits(lab):
    return (-2400.0, 2400.0) if lab == "ECG" else (-800.0, 800.0)


class TestCMJ0BPreprocessing(unittest.TestCase):
    def test_filter_frequency_response_and_resample_shape(self):
        t = np.arange(pp.NATIVE_NSAMP, dtype=np.float64) / pp.NATIVE_SR
        x = np.stack([100.0 * np.sin(2 * np.pi * 10 * t), 100.0 * np.sin(2 * np.pi * 60 * t),
                      100.0 * np.sin(2 * np.pi * 20 * t), 100.0 * np.sin(2 * np.pi * 10 * t),
                      100.0 * np.sin(2 * np.pi * 10 * t), 100.0 * np.sin(2 * np.pi * 60 * t),
                      100.0 * np.sin(2 * np.pi * 20 * t), 100.0 * np.sin(2 * np.pi * 10 * t)])
        y = pp.filter_resample_epoch(x)
        self.assertEqual(y.shape, (8, 3000))
        self.assertTrue(np.isfinite(y).all())
        # EEG/EOG passband 10Hz preserved; 60Hz strongly attenuated; EMG 20Hz passband;
        # ECG 10Hz passband
        rms = np.sqrt(np.mean(y.astype(np.float64) ** 2, axis=1))
        self.assertGreater(rms[0], 40.0)
        self.assertLess(rms[1], 20.0)
        self.assertGreater(rms[2], 40.0)
        self.assertGreater(rms[3], 40.0)
        self.assertLess(rms[5], 20.0)
        self.assertGreater(rms[6], 40.0)
        self.assertGreater(rms[7], 40.0)
        # constant and saturated inputs finite
        const = np.full((8, pp.NATIVE_NSAMP), -800.0)
        sat = np.tile(np.array([-800.0, 800.0]), (8, pp.NATIVE_NSAMP // 2))
        self.assertTrue(np.isfinite(pp.filter_resample_epoch(const)).all())
        self.assertTrue(np.isfinite(pp.filter_resample_epoch(sat)).all())

    def test_epoch_alignment_unit_conversion_diagnostics_and_isolation(self):
        with tempfile.TemporaryDirectory(prefix="cmj0b_pre_", ignore_cleanup_errors=True) as td:
            root = Path(td)
            write_synthetic_subject(root, "SN001")
            cache = root / "cache"
            rec = pp.build_subject_cache("SN001", "source_train", root, cache, stats=None, write=True, normalized_target=False)
            self.assertEqual(rec["epochs"], 2)
            sp = pp.signals_path(cache, "source_train", "SN001")
            lp = pp.labels_path(cache, "source_train", "SN001")
            self.assertTrue(sp.is_file() and lp.is_file())
            with h5py.File(sp, "r") as f:
                self.assertNotIn("labels", f)
                self.assertEqual(f["signals"].shape, (2, 8, 3000))
                self.assertEqual(tuple(f["epoch_onsets_seconds"][:]), (0.0, 30.0))
                self.assertEqual(tuple(f["epoch_original_index"][:]), (0, 1))
                self.assertEqual(f["high_clipping_flag"].shape, (2, 8))
                # raw max adjacent jump stored in physical uV, nonzero
                self.assertTrue(float(f["raw_max_adjacent_jump"][:].max()) > 0.0)
                # physical-unit conversion/filter parity for epoch 0 vs independent direct path
                signals = f["signals"][:]
            labels = np.load(lp)
            self.assertEqual(labels.dtype, np.int8)
            self.assertEqual(labels.tolist(), [0, 1])
            # direct expected path from written EDF header/data
            header, sigs = pp.parse_edf_header(root / "recordings/SN001.edf")
            mm = pp.signal_memmap(root / "recordings/SN001.edf", header, sigs)
            raw = pp.extract_raw_epoch(mm, sigs, header, 0)
            scale = np.array([(s["physmax"] - s["physmin"]) / (s["digmax"] - s["digmin"]) for s in sigs])
            pmin = np.array([s["physmin"] for s in sigs]); dmin = np.array([s["digmin"] for s in sigs])
            phys = pmin[:, None] + (raw.astype(np.float64) - dmin[:, None]) * scale[:, None]
            expected = pp.filter_resample_epoch(phys)
            np.testing.assert_allclose(signals[0], expected, rtol=0, atol=1e-5)

    def test_future_epoch_independence(self):
        with tempfile.TemporaryDirectory(prefix="cmj0b_future_", ignore_cleanup_errors=True) as td:
            root = Path(td); write_synthetic_subject(root, "SN001", epoch2_scale=1.0)
            c1 = root / "cache1"; pp.build_subject_cache("SN001", "source_train", root, c1, stats=None, write=True, normalized_target=False)
            root2 = root / "raw2"; write_synthetic_subject(root2, "SN001", epoch2_scale=4.0)
            c2 = root / "cache2"; pp.build_subject_cache("SN001", "source_train", root2, c2, stats=None, write=True, normalized_target=False)
            with h5py.File(pp.signals_path(c1, "source_train", "SN001"), "r") as f1, h5py.File(pp.signals_path(c2, "source_train", "SN001"), "r") as f2:
                self.assertTrue(np.array_equal(f1["signals"][0], f2["signals"][0]))
                self.assertFalse(np.array_equal(f1["signals"][1], f2["signals"][1]))

    def test_source_stats_formula_and_normalization(self):
        with tempfile.TemporaryDirectory(prefix="cmj0b_stats_", ignore_cleanup_errors=True) as td:
            root = Path(td); write_synthetic_subject(root, "SN001")
            cache = root / "cache"; pp.build_subject_cache("SN001", "source_train", root, cache, stats=None, write=True, normalized_target=False)
            # compute exact stats directly on persisted float32 values
            with h5py.File(pp.signals_path(cache, "source_train", "SN001"), "r") as f:
                arr = f["signals"][:]
            q = np.quantile(arr.astype(np.float32), [0.25, 0.5, 0.75], method="linear", axis=(0, 2))
            med = q[1]; iqr = q[2] - q[0]
            stats = {"median": med.tolist(), "iqr": iqr.tolist()}
            r2 = pp.build_subject_cache("SN001", "source_train", root, root / "cache_norm", stats=stats, write=True, normalized_target=True, source_stats_sha="test")
            with h5py.File(pp.signals_path(root / "cache_norm", "source_train", "SN001"), "r") as f:
                norm = f["signals"][:]
            expected = np.clip((arr.astype(np.float64) - med[None, :, None]) / np.maximum(iqr[None, :, None], 1e-6), -20.0, 20.0).astype(np.float32)
            self.assertEqual(norm.dtype, np.float32)
            np.testing.assert_allclose(norm, expected, rtol=0, atol=1e-6)

    def test_sealed_subject_rejected(self):
        with tempfile.TemporaryDirectory(prefix="cmj0b_sealed_", ignore_cleanup_errors=True) as td:
            with self.assertRaises(Exception):
                pp.build_subject_cache("SN014", "source_train", Path(td), Path(td) / "cache", stats=None, write=False)
        # also test a sealed subject from the frozen manifest
        guard = pp.load_guard()
        sealed_id = sorted(guard.partitions["sealed_final_test"]["subject_ids"])[0]
        with tempfile.TemporaryDirectory(prefix="cmj0b_sealed2_", ignore_cleanup_errors=True) as td:
            with self.assertRaises(Exception):
                pp.build_subject_cache(sealed_id, "sealed_final_test", Path(td), Path(td) / "cache", stats=None, write=False)

    def test_access_dev_labels_guard(self):
        from cmj0b_access import read_labels, labels_path
        with tempfile.TemporaryDirectory(prefix="cmj0b_access_", ignore_cleanup_errors=True) as td:
            cache = Path(td)
            guard = pp.load_guard()
            dev_id = sorted(guard.partitions["dev_test"]["subject_ids"])[0]
            p = labels_path(cache, "dev_test", dev_id); p.parent.mkdir(parents=True, exist_ok=True)
            np.save(p, np.array([0, 1], dtype=np.int8))
            with self.assertRaises(Exception):
                read_labels(cache, "dev_test", dev_id)
            arr = read_labels(cache, "dev_test", dev_id, allow_dev_test_labels=True)
            self.assertEqual(arr.tolist(), [0, 1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
