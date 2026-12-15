"""Project-specific ERP CORE P3 processing; not an author-pipeline reproduction.

The source sequence follows pinned ERP CORE P3 scripts 1, 5, 6, and
Rereference_Add_Uncorrected_Bipolars_P3.txt, with the S2D-approved no-ICA
artifact rule. APIs are documented at:
https://mne.tools/1.12/generated/mne.io.read_raw_eeglab.html
https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html
https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.butter.html
https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html
"""

from __future__ import annotations

import csv
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt


SFREQ_IN = 1024
SFREQ_OUT = 200
DELAY_S = 0.026
BASELINE_SAMPLES = 40
EPOCH_SAMPLES = 200
SCALP_CHANNELS = (
    "FP1", "F3", "F7", "FC3", "C3", "C5", "P3", "P7", "PO7", "PO3",
    "O1", "OZ", "PZ", "CPZ", "FP2", "FZ", "F4", "F8", "FC4", "FCZ",
    "CZ", "C4", "C6", "P4", "P8", "PO8", "PO4", "O2",
)
STIMULI = frozenset({11, 12, 13, 14, 15, 21, 22, 23, 24, 25, 31, 32, 33, 34, 35,
                     41, 42, 43, 44, 45, 51, 52, 53, 54, 55})
TARGETS = frozenset({11, 22, 33, 44, 55})


class PreprocessError(ValueError):
    """Input does not satisfy the frozen P3 preprocessing contract."""


@dataclass(frozen=True)
class Trial:
    onset_s: float
    code: int
    label: int


@dataclass
class EpochResult:
    eeg: np.ndarray
    eog: np.ndarray
    labels: np.ndarray
    source_onsets_s: np.ndarray
    rejection_counts: dict[str, int]
    eligible_class_counts: dict[str, int]
    retained_class_counts: dict[str, int]
    total_stimuli: int


def _normalized_names(names: Iterable[str]) -> list[str]:
    out = [str(name).strip().upper() for name in names]
    if len(out) != len(set(out)):
        raise PreprocessError("duplicate channel names")
    return out


def channel_indices(channel_names: Iterable[str]) -> dict[str, int]:
    names = _normalized_names(channel_names)
    required = (*SCALP_CHANNELS, "P9", "P10", "HEOG_LEFT", "HEOG_RIGHT", "VEOG_LOWER")
    missing = [name for name in required if name not in names]
    if missing:
        raise PreprocessError(f"required channels are absent: {missing}")
    return {name: names.index(name) for name in required}


def validate_channel_metadata(channel_rows: list[Mapping[str, str]], raw_names: list[str]) -> None:
    """Require the pinned source channel inventory/order and microvolt metadata."""
    if not channel_rows:
        raise PreprocessError("empty channels.tsv")
    table_names = [str(row.get("name", "")).strip() for row in channel_rows]
    if _normalized_names(table_names) != _normalized_names(raw_names):
        raise PreprocessError("EEGLAB channel order differs from pinned channels.tsv")
    indices = channel_indices(raw_names)
    if len(raw_names) != 33:
        raise PreprocessError("expected 30 scalp/reference EEG and three ocular channels")
    for name in (*SCALP_CHANNELS, "P9", "P10"):
        row = channel_rows[indices[name]]
        if str(row.get("type", "")).strip().upper() != "EEG":
            raise PreprocessError(f"scalp/reference channel is not labeled EEG: {name}")
        unit = str(row.get("units", "")).strip().replace("µ", "u").lower()
        if unit not in {"microv", "uv", "µv"}:
            raise PreprocessError(f"EEG channel units are not microvolts: {name}")
    for name in ("HEOG_LEFT", "HEOG_RIGHT", "VEOG_LOWER"):
        row = channel_rows[indices[name]]
        if str(row.get("type", "")).strip().upper() != "EOG":
            raise PreprocessError(f"ocular derivation channel is not labeled EOG: {name}")
        unit = str(row.get("units", "")).strip().replace("µ", "u").lower()
        if unit not in {"microv", "uv", "µv"}:
            raise PreprocessError(f"ocular channel units are not microvolts: {name}")


def verify_mne_volt_scale(raw_data_v: np.ndarray) -> dict[str, float]:
    """Check MNE's documented volt-valued data against robust smoke ranges."""
    x = np.asarray(raw_data_v, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] != 33 or x.shape[1] < SFREQ_IN:
        raise PreprocessError("expected 33 continuous channels at 1024 Hz")
    if not np.isfinite(x).all():
        raise PreprocessError("nonfinite raw recording values")
    centered = x[:, : min(x.shape[1], 60 * SFREQ_IN)]
    centered = centered - centered.mean(axis=1, keepdims=True)
    channel_sd_v = np.std(centered, axis=1)
    median_sd_v = float(np.median(channel_sd_v))
    if not 5e-7 <= median_sd_v <= 5e-3:
        raise PreprocessError("MNE returned values outside the frozen physical-voltage smoke range")
    return {"median_channel_sd_volts": median_sd_v,
            "median_channel_sd_microvolts": median_sd_v * 1e6,
            "min_channel_sd_volts": float(channel_sd_v.min()),
            "max_channel_sd_volts": float(channel_sd_v.max())}


def reference_and_derive_eog(data_v: np.ndarray, channel_names: Iterable[str]) -> tuple[np.ndarray, np.ndarray]:
    """Apply P9/P10 average reference and the author-defined bipolar EOG pairs."""
    x = np.asarray(data_v, dtype=np.float64)
    names = list(channel_names)
    idx = channel_indices(names)
    if x.ndim != 2 or x.shape[0] != len(names):
        raise PreprocessError("raw channel data and names disagree")
    ref = (x[idx["P9"]] + x[idx["P10"]]) / 2.0
    eeg = np.stack([x[idx[name]] - ref for name in SCALP_CHANNELS], axis=0)
    heog = x[idx["HEOG_LEFT"]] - x[idx["HEOG_RIGHT"]]
    veog = x[idx["VEOG_LOWER"]] - x[idx["FP2"]]
    eog = np.stack([heog, veog], axis=0)
    return eeg, eog


def resample_1024_to_200(data: np.ndarray) -> np.ndarray:
    x = np.asarray(data, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise PreprocessError("continuous signals must be finite [channels, samples]")
    # Polyphase FIR provides the antialiasing low-pass; fixed ratio is 25/128.
    return resample_poly(x, up=25, down=128, axis=-1, window=("kaiser", 5.0), padtype="line")


def highpass_0p1(data: np.ndarray, sfreq: int = SFREQ_OUT) -> np.ndarray:
    x = np.asarray(data, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise PreprocessError("high-pass input must be finite [channels, samples]")
    if sfreq != SFREQ_OUT:
        raise PreprocessError("the frozen high-pass operates at 200 Hz only")
    x = x - x.mean(axis=1, keepdims=True)
    sos = butter(2, 0.1, btype="highpass", fs=sfreq, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def parse_event_rows(rows: list[Mapping[str, str]]) -> tuple[list[Trial], list[float]]:
    required = {"onset", "sample", "trial_type", "value"}
    if not rows or not required.issubset(rows[0]):
        raise PreprocessError("events.tsv does not match the pinned P3 event schema")
    all_stimuli: list[Trial] = []
    stimulus_times: list[float] = []
    responses: list[float] = []
    for row in rows:
        try:
            onset = float(row["onset"])
            sample = int(row["sample"])
            code = int(row["value"])
        except (TypeError, ValueError) as exc:
            raise PreprocessError("invalid event onset/sample/value") from exc
        if not np.isfinite(onset) or onset < 0:
            raise PreprocessError("invalid event onset")
        if abs(sample - round(onset * SFREQ_IN)) > 1:
            raise PreprocessError("events.tsv sample and onset disagree by more than one original sample")
        kind = str(row["trial_type"]).strip().lower()
        if kind == "stimulus":
            if code not in STIMULI:
                raise PreprocessError("unrecognized P3 stimulus code")
            label = int(code in TARGETS)
            all_stimuli.append(Trial(onset, code, label))
            corrected_sample = int(np.floor((onset + DELAY_S) * SFREQ_OUT + 1e-12))
            stimulus_times.append(corrected_sample / SFREQ_OUT)
        elif kind == "response":
            if code not in {201, 202}:
                raise PreprocessError("unrecognized P3 response code")
            if code == 201:
                responses.append(onset)
        elif kind in {"n/a", "boundary", ""}:
            continue
        else:
            raise PreprocessError(f"unexpected P3 event kind: {kind}")
    if not all_stimuli:
        raise PreprocessError("no P3 stimulus events found")
    correct = []
    for trial, corrected_s in zip(all_stimuli, stimulus_times):
        if any(corrected_s + 0.2 <= response <= corrected_s + 1.0 for response in responses):
            correct.append(trial)
    return correct, sorted(stimulus_times)


def parse_events_tsv(path: Path) -> tuple[list[Trial], list[float]]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return parse_event_rows(rows)


def _artifact_reasons(eeg: np.ndarray, eog: np.ndarray) -> tuple[str, ...]:
    if not np.isfinite(eeg).all() or not np.isfinite(eog).all():
        return ("nonfinite",)
    eeg_ptp = np.ptp(eeg, axis=1)
    eog_ptp = np.ptp(eog, axis=1)
    reasons = []
    if np.any(eeg_ptp > 150.0):
        reasons.append("scalp_ptp_above_150uv")
    if np.any(eeg_ptp < 0.5):
        reasons.append("scalp_ptp_below_0p5uv")
    if np.any(eog_ptp > 100.0):
        reasons.append("bipolar_eog_ptp_above_100uv")
    return tuple(reasons)


def epoch_recording(eeg_uv: np.ndarray, eog_uv: np.ndarray, stimuli: list[Trial],
                    corrected_stimulus_times_s: list[float], sfreq: int = SFREQ_OUT) -> EpochResult:
    """Create corrected half-open 1 s epochs and one common deterministic mask."""
    eeg = np.asarray(eeg_uv, dtype=np.float64)
    eog = np.asarray(eog_uv, dtype=np.float64)
    if sfreq != SFREQ_OUT or eeg.ndim != 2 or eeg.shape[0] != 28 or eog.shape != (2, eeg.shape[1]):
        raise PreprocessError("expected 28 EEG and two bipolar EOG channels at 200 Hz")
    if not corrected_stimulus_times_s:
        raise PreprocessError("complete P3 stimulus timeline is required")
    rejected = {"recording_boundary": 0, "subsequent_stimulus": 0,
                "scalp_ptp_above_150uv": 0, "scalp_ptp_below_0p5uv": 0,
                "bipolar_eog_ptp_above_100uv": 0, "nonfinite": 0}
    eligible = {"non_target": 0, "target": 0}
    retained = {"non_target": 0, "target": 0}
    eeg_rows, eog_rows, labels, onsets = [], [], [], []
    for trial in stimuli:
        # The source uses earlier rounding. Floor after applying the 26 ms shift.
        event_sample = int(np.floor((trial.onset_s + DELAY_S) * sfreq + 1e-12))
        shifted_s = event_sample / sfreq
        start, stop = event_sample - BASELINE_SAMPLES, event_sample + (EPOCH_SAMPLES - BASELINE_SAMPLES)
        key = "target" if trial.label else "non_target"
        if start < 0 or stop > eeg.shape[1]:
            rejected["recording_boundary"] += 1
            continue
        # A different stimulus in the corrected half-open interval contaminates the epoch.
        next_pos = bisect_right(corrected_stimulus_times_s, shifted_s)
        next_time = corrected_stimulus_times_s[next_pos] if next_pos < len(corrected_stimulus_times_s) else None
        if next_time is not None and next_time < stop / sfreq:
            rejected["subsequent_stimulus"] += 1
            continue
        e = eeg[:, start:stop].copy()
        o = eog[:, start:stop].copy()
        if e.shape[1] != EPOCH_SAMPLES or o.shape[1] != EPOCH_SAMPLES:
            rejected["recording_boundary"] += 1
            continue
        e -= e[:, :BASELINE_SAMPLES].mean(axis=1, keepdims=True)
        o -= o[:, :BASELINE_SAMPLES].mean(axis=1, keepdims=True)
        eligible[key] += 1
        reasons = _artifact_reasons(e, o)
        for reason in reasons:
            rejected[reason] += 1
        if reasons:
            continue
        retained[key] += 1
        eeg_rows.append(e.astype(np.float32))
        eog_rows.append(o.astype(np.float32))
        labels.append(trial.label)
        onsets.append(trial.onset_s)
    eeg_out = np.stack(eeg_rows) if eeg_rows else np.empty((0, 28, EPOCH_SAMPLES), np.float32)
    eog_out = np.stack(eog_rows) if eog_rows else np.empty((0, 2, EPOCH_SAMPLES), np.float32)
    return EpochResult(eeg_out, eog_out, np.asarray(labels, dtype=np.int64), np.asarray(onsets),
                       rejected, eligible, retained, len(corrected_stimulus_times_s))


def load_channel_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def check_smoke_retention(result: EpochResult) -> float:
    eligible_total = sum(result.eligible_class_counts.values())
    retained_total = sum(result.retained_class_counts.values())
    retention = retained_total / eligible_total if eligible_total else 0.0
    if not eligible_total or retention < 0.5 or min(result.retained_class_counts.values(), default=0) < 20:
        raise PreprocessError(
            "frozen smoke retention/class-count pause rule was reached; "
            f"eligible={result.eligible_class_counts}; retained={result.retained_class_counts}; "
            f"retention={retention:.6f}; rejection_counts={result.rejection_counts}"
        )
    return retention


def preprocess_eeglab_recording(set_path: Path, channels_path: Path, events_path: Path) -> tuple[EpochResult, dict[str, object]]:
    """Read one explicitly allowlisted recording and return common-mask epochs."""
    import mne

    set_path, channels_path, events_path = Path(set_path), Path(channels_path), Path(events_path)
    if not set_path.is_file() or not channels_path.is_file() or not events_path.is_file():
        raise PreprocessError("allowlisted EEGLAB/event files are incomplete")
    raw = mne.io.read_raw_eeglab(set_path, eog=(), preload=True, verbose="ERROR")
    if int(round(raw.info["sfreq"])) != SFREQ_IN:
        raise PreprocessError("EEGLAB sampling frequency differs from pinned 1024 Hz metadata")
    rows = load_channel_rows(channels_path)
    validate_channel_metadata(rows, raw.ch_names)
    raw_v = raw.get_data()
    units = verify_mne_volt_scale(raw_v)
    resampled_v = resample_1024_to_200(raw_v)
    eeg_v, eog_v = reference_and_derive_eog(resampled_v, raw.ch_names)
    eeg_uv = highpass_0p1(eeg_v) * 1e6
    eog_uv = highpass_0p1(eog_v) * 1e6
    trials, all_stimulus_times = parse_events_tsv(events_path)
    result = epoch_recording(eeg_uv, eog_uv, trials, all_stimulus_times)
    eligible_total = sum(result.eligible_class_counts.values())
    retention = (sum(result.retained_class_counts.values()) / eligible_total) if eligible_total else 0.0
    summary: dict[str, object] = {
        "mne_sfreq_hz": float(raw.info["sfreq"]),
        "mne_returned_data_unit": "volts per MNE Raw convention; verified against microvolt source metadata and smoke amplitude range",
        "mne_volt_scale_smoke": units,
        "raw_channel_order_sha256": __import__("hashlib").sha256("\n".join(raw.ch_names).encode()).hexdigest(),
        "scalp_channels": list(SCALP_CHANNELS),
        "reference": "average(P9,P10)",
        "eog_derivations": {"HEOG": "HEOG_left-HEOG_right", "VEOG": "VEOG_lower-FP2"},
        "continuous_samples_1024hz": int(raw.n_times),
        "continuous_samples_200hz": int(resampled_v.shape[1]),
        "stimulus_events": len(all_stimulus_times),
        "correct_response_trials": len(trials),
        "eligible_by_class": result.eligible_class_counts,
        "retained_by_class": result.retained_class_counts,
        "rejection_counts_overlapping_reasons": result.rejection_counts,
        "retention_fraction_after_boundary_and_stimulus_checks": retention,
        "epochs_shape": list(result.eeg.shape),
    }
    check_smoke_retention(result)
    return result, summary
