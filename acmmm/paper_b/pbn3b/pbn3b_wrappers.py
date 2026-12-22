#!/usr/bin/env python3
"""PB-N3B wrappers hardening PB-N3A access semantics without modifying PB-N3A.

- Current-row-only visual authorization: feature_row must equal event tick.
- Retrospective acquisition is rejected.
- Policy views delegate to the unchanged PB-N3A strict view.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PBN3A_DIR = os.path.abspath(os.path.join(HERE, "..", "pbn3a"))
if PBN3A_DIR not in sys.path:
    sys.path.insert(0, PBN3A_DIR)

from pbn3a_wear_adapter import AcquisitionSession, periodic_visual_indices  # noqa: E402


class CurrentRowAcquisitionWrapper:
    """Timeline wrapper enforcing current-row-only authorization before visual access."""

    def __init__(self, participant_id: str, inertial_store, visual_store, *, visual_cost: float = 1.0, inertial_cost: float = 0.0):
        self._session = AcquisitionSession(
            participant_id, inertial_store, visual_store,
            visual_cost=visual_cost, inertial_cost=inertial_cost,
        )
        self.participant_id = participant_id
        self._last_event_tick = -1
        self.acquisition_events = []

    @property
    def session(self) -> AcquisitionSession:
        return self._session

    @property
    def T(self) -> int:
        return self._session.T

    @property
    def visual_count(self) -> int:
        return self._session.visual_count

    @property
    def total_visual_cost(self) -> float:
        return self._session.total_visual_cost

    def authorize_current_visual(self, tick: int) -> dict:
        return self.authorize_visual(feature_row=tick, at_tick=tick)

    def authorize_visual(self, feature_row: int, at_tick: int) -> dict:
        # Validate current-row-only before touching PB-N3A session or payload stores.
        if isinstance(feature_row, bool) or isinstance(at_tick, bool):
            raise ValueError("indices must be integers, not bool")
        row = int(feature_row)
        tick = int(at_tick)
        if row != feature_row or tick != at_tick:
            raise ValueError("indices must be integers")
        if row < tick:
            raise ValueError("retrospective visual acquisition is forbidden")
        if row > tick:
            raise ValueError("future-row visual authorization is forbidden")
        if tick < self._last_event_tick:
            raise ValueError("authorization events must be chronological")
        if tick >= self.T:
            raise ValueError("event tick out of range")
        event = self._session.authorize_visual(row, tick)
        self._last_event_tick = tick
        self.acquisition_events.append({"feature_row": row, "at_tick": tick})
        return event

    def authorize_periodic_current(self, stride: int, phase: int = 0) -> int:
        idx = periodic_visual_indices(self.T, stride, phase)
        for t in idx:
            self.authorize_current_visual(int(t))
        return int(idx.size)

    def build_policy_view(self, decision_tick: int, payloads):
        return self._session.build_policy_view(decision_tick, payloads)

    def collect_authorized_payloads(self, decision_tick: int):
        return self._session.collect_authorized_payloads(decision_tick)

    def reset_participant(self, participant_id, inertial_store, visual_store, *, visual_cost=None, inertial_cost=None):
        self._session.reset_participant(
            participant_id, inertial_store, visual_store,
            visual_cost=visual_cost, inertial_cost=inertial_cost,
        )
        self.participant_id = participant_id
        self._last_event_tick = -1
        self.acquisition_events = []


def validate_current_row_schedule(mask: np.ndarray, T: int) -> np.ndarray:
    """Validate a binary visual mask encodes only current-row authorizations.

    A current-row schedule has no retrospective/future event metadata: row t with
    mask=1 means authorization at event tick t for feature row t. This helper
    enforces shape/binary values and returns int8 copy; rollout code indexes
    visual row t only when mask[t]==1 at the same timeline row.
    """
    arr = np.asarray(mask)
    if arr.shape != (int(T),):
        raise ValueError("visual mask length mismatch")
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError("visual mask must be binary {0,1}")
    return arr.astype(np.int8, copy=True)
