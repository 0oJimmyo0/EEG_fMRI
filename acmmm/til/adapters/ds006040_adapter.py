"""TIL-0D: ds006040 8-subject dev-only adapter (sub-010..029 remain untouched)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from acmmm.til.protocols.schema import TILDatasetBundle


DS006040_DEV_SUBJECTS = (
    "sub-001", "sub-002", "sub-004", "sub-005",
    "sub-006", "sub-007", "sub-008", "sub-009",
)
DEFAULT_DS006040_DERIVED = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/ds006040-mm5bo/derived"
)


def load_ds006040_til_dev_only(derived_dir: Path = DEFAULT_DS006040_DERIVED) -> TILDatasetBundle:
    """Load 8-dev-subject EEG (285-D) + ROI_clean (445-D) for GRAD vs IMGRAD smoke test."""
    cpu_npz = np.load(derived_dir / "mm5c_cpu_features_private.npz", allow_pickle=False)
    roi_npz = np.load(derived_dir / "mm5cr_roi_psc_detrended_v1_private.npz", allow_pickle=False)

    # Subject-disjoint split: 5 source_train, 1 source_val, 2 target_eval
    role_map = {
        "sub-001": "source_train",
        "sub-002": "source_train",
        "sub-004": "source_train",
        "sub-005": "source_train",
        "sub-006": "source_train",
        "sub-007": "source_val",
        "sub-008": "target_eval",
        "sub-009": "target_eval",
    }

    s_ids, g_ids, env_ids, mod_a, mod_b, y_list, roles = [], [], [], [], [], [], []
    run_ids, w_starts = [], []
    for sub in DS006040_DEV_SUBJECTS:
        p = sub.replace("-", "_")
        eeg_bp = np.asarray(cpu_npz[f"{p}_log_band_power"], dtype=np.float32)
        eeg_cov = np.asarray(cpu_npz[f"{p}_log_covariance"], dtype=np.float32)
        eeg = np.concatenate([eeg_bp, eeg_cov], axis=1)
        roi = np.asarray(roi_npz[f"{p}_roi_psc_detrended"], dtype=np.float32)
        grad_mask = np.asarray(cpu_npz[f"{p}_grad_mask"], dtype=np.int64)
        run_id = np.asarray(cpu_npz[f"{p}_run_id"], dtype=np.int64)
        starts = np.asarray(roi_npz[f"{p}_kept_start_idx"], dtype=np.int64)

        assert len(eeg) == len(roi) == len(grad_mask) == len(run_id) == len(starts)
        for i in range(len(eeg)):
            s_ids.append(f"{sub}_w{i}_r{int(run_id[i])}_s{int(starts[i])}")
            g_ids.append(sub)
            env_ids.append(role_map[sub])
            roles.append(role_map[sub])
            mod_a.append(eeg[i])
            mod_b.append(roi[i])
            y_list.append(int(grad_mask[i]))
            run_ids.append(int(run_id[i]))
            w_starts.append(int(starts[i]))

    return TILDatasetBundle(
        dataset_id="ds006040_dev8_eeg_roi",
        sample_id=np.asarray(s_ids),
        group_id=np.asarray(g_ids),
        environment_id=np.asarray(env_ids),
        modality_a=np.stack(mod_a, axis=0).astype(np.float32),
        modality_b=np.stack(mod_b, axis=0).astype(np.float32),
        target=np.asarray(y_list, dtype=np.int64),
        split_role=np.asarray(roles),
        observation_provenance="ds006040 8-dev caches (mm5c_cpu_features + mm5cr_roi_psc_detrended_v1)",
        n_classes=2,
        participant_id=np.asarray(g_ids),
        run_id=np.asarray(run_ids, dtype=np.int64),
        window_start=np.asarray(w_starts, dtype=np.int64),
    )
