"""TIL-1A: Hardened 4-role dataset schema (source_train, source_select, source_assess, target_assess)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


VALID_SPLIT_ROLES_V2 = ("source_train", "source_select", "source_assess", "target_assess")


@dataclass
class TILDatasetBundleV2:
    """Four-way group-disjoint multimodal dataset contract for TIL-1."""

    dataset_id: str
    sample_id: np.ndarray
    group_id: np.ndarray
    environment_id: np.ndarray
    modality_a: np.ndarray
    modality_b: np.ndarray
    target: np.ndarray
    split_role: np.ndarray
    observation_provenance: str
    n_classes: int
    participant_id: np.ndarray | None = None
    run_id: np.ndarray | None = None
    video_id: np.ndarray | None = None
    original_timestamp: np.ndarray | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        n = len(self.sample_id)
        if n == 0:
            raise ValueError("Empty TILDatasetBundleV2")
        for arr_name, arr in (
            ("group_id", self.group_id),
            ("environment_id", self.environment_id),
            ("modality_a", self.modality_a),
            ("modality_b", self.modality_b),
            ("target", self.target),
            ("split_role", self.split_role),
        ):
            if len(arr) != n:
                raise ValueError(f"Length mismatch for {arr_name}: {len(arr)} != {n}")
        if self.modality_a.ndim != 2 or self.modality_b.ndim != 2:
            raise ValueError("modality_a and modality_b must be 2D arrays")
        if not np.all(np.isfinite(self.modality_a)) or not np.all(np.isfinite(self.modality_b)):
            raise ValueError("Non-finite values in modality features")
        if len(set(self.sample_id.tolist())) != n:
            raise ValueError("Duplicate sample_id detected")
        if int(self.target.min()) < 0 or int(self.target.max()) >= self.n_classes:
            raise ValueError(f"Invalid class labels outside [0, {self.n_classes - 1}]")
        roles = set(str(r) for r in self.split_role.tolist())
        if not roles.issubset(set(VALID_SPLIT_ROLES_V2)):
            raise ValueError(f"Invalid split_role values: {roles - set(VALID_SPLIT_ROLES_V2)}")
        if not self.observation_provenance:
            raise ValueError("observation_provenance must be non-empty")

        role_groups: dict[str, set[Any]] = {}
        for r in VALID_SPLIT_ROLES_V2:
            mask = self.split_role == r
            if np.any(mask):
                role_groups[r] = set(self.group_id[mask].tolist())
        role_list = list(role_groups.keys())
        for i in range(len(role_list)):
            for j in range(i + 1, len(role_list)):
                overlap = role_groups[role_list[i]] & role_groups[role_list[j]]
                if overlap:
                    raise ValueError(
                        f"Group leakage between {role_list[i]} and {role_list[j]}: {sorted(overlap)[:5]}"
                    )

    def role_indices(self, role: str) -> np.ndarray:
        if role not in VALID_SPLIT_ROLES_V2:
            raise ValueError(f"Unknown split_role: {role}")
        return np.where(self.split_role == role)[0]
