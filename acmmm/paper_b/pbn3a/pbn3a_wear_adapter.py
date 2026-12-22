#!/usr/bin/env python3
"""PB-N3A strict temporal acquisition adapter for WEAR processed features.

The adapter models authorized software feature access and policy visibility only.
Feature computation and physical sensor/camera acquisition are outside this module.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from pbn3a_wear_data import ProcessedFeatureStore, TOL, _as_int

INERTIAL = 0
VISUAL = 1


class UnavailablePayload:
    """Singleton sentinel for unavailable payload slots; numeric inspection forbidden."""

    def __repr__(self) -> str:
        return "<UNAVAILABLE>"

    def __array__(self, *args, **kwargs):
        raise RuntimeError("UNAVAILABLE sentinel must never be inspected as an array")

    def __float__(self):
        raise RuntimeError("UNAVAILABLE sentinel must never be inspected as a float")


UNAVAILABLE = UnavailablePayload()


def periodic_visual_schedule(T: int, stride: int, phase: int = 0) -> np.ndarray:
    """Binary visual authorization schedule over ticks 0..T-1 at t % stride == phase."""
    t_n = _as_int(T, "T")
    s = _as_int(stride, "stride")
    p = _as_int(phase, "phase")
    if t_n < 1 or s < 1 or p < 0 or p >= s:
        raise ValueError("require T>=1, stride>=1, 0<=phase<stride")
    out = np.zeros(t_n, dtype=np.int8)
    out[p::s] = 1
    return out


def periodic_visual_indices(T: int, stride: int, phase: int = 0) -> np.ndarray:
    return np.flatnonzero(periodic_visual_schedule(T, stride, phase)).astype(np.int64)


class AcquisitionSession:
    """Participant-bound strict policy view plus explicit visual authorization ledger."""

    def __init__(
        self,
        participant_id: str,
        inertial_store: ProcessedFeatureStore,
        visual_store: ProcessedFeatureStore,
        *,
        visual_cost: float = 1.0,
        inertial_cost: float = 0.0,
    ) -> None:
        if not isinstance(inertial_store, ProcessedFeatureStore) or not isinstance(visual_store, ProcessedFeatureStore):
            raise ValueError("stores must be ProcessedFeatureStore instances")
        if inertial_store.modality != "inertial" or visual_store.modality != "visual":
            raise ValueError("store modalities must be inertial/visual respectively")
        if not isinstance(participant_id, str) or not participant_id:
            raise ValueError("participant_id must be non-empty string")
        if inertial_store.participant_id != participant_id or visual_store.participant_id != participant_id:
            raise ValueError("store participant identity mismatch")
        if inertial_store.T != visual_store.T:
            raise ValueError("inertial and visual stores must align row count T")
        for name, a, b in (
            ("support_start_s", inertial_store.support_start_s, visual_store.support_start_s),
            ("support_end_s", inertial_store.support_end_s, visual_store.support_end_s),
            ("earliest_availability_s", inertial_store.earliest_availability_s, visual_store.earliest_availability_s),
        ):
            if not np.allclose(a, b, atol=TOL, rtol=TOL, equal_nan=False):
                raise ValueError(f"stores temporal alignment mismatch in {name}")
        self._validate_costs(visual_cost, inertial_cost)
        self.participant_id = participant_id
        self.inertial_store = inertial_store
        self.visual_store = visual_store
        self.visual_cost = float(visual_cost)
        self.inertial_cost = float(inertial_cost)
        self.T = inertial_store.T
        self.D_inertial = inertial_store.D
        self.D_visual = visual_store.D
        self.boundary_reset_count = 0
        self._clear_state()

    @staticmethod
    def _validate_costs(visual_cost: float, inertial_cost: float) -> None:
        vc, ic = float(visual_cost), float(inertial_cost)
        if not (math.isfinite(vc) and vc > 0.0):
            raise ValueError("visual_cost must be positive finite")
        if not (math.isfinite(ic) and ic >= 0.0):
            raise ValueError("inertial_cost must be non-negative finite")

    def _clear_state(self) -> None:
        self.visual_authorized = np.zeros(self.T, dtype=bool)
        self.visual_auth_event_tick = np.full(self.T, -1, dtype=np.int64)
        self.authorized_rows: list[int] = []
        self.visual_count = 0
        self.total_visual_cost = 0.0

    def reset_participant(
        self,
        participant_id: str,
        inertial_store: ProcessedFeatureStore,
        visual_store: ProcessedFeatureStore,
        *,
        visual_cost: Optional[float] = None,
        inertial_cost: Optional[float] = None,
    ) -> None:
        """Reset all policy/authorization/cost state at participant boundary."""
        vc = self.visual_cost if visual_cost is None else visual_cost
        ic = self.inertial_cost if inertial_cost is None else inertial_cost
        self._validate_costs(vc, ic)
        if not isinstance(inertial_store, ProcessedFeatureStore) or not isinstance(visual_store, ProcessedFeatureStore):
            raise ValueError("stores must be ProcessedFeatureStore instances")
        if inertial_store.modality != "inertial" or visual_store.modality != "visual":
            raise ValueError("store modalities invalid")
        if inertial_store.participant_id != participant_id or visual_store.participant_id != participant_id:
            raise ValueError("store participant identity mismatch")
        if inertial_store.T != visual_store.T:
            raise ValueError("stores must align row count T")
        for a, b in (
            (inertial_store.support_start_s, visual_store.support_start_s),
            (inertial_store.support_end_s, visual_store.support_end_s),
            (inertial_store.earliest_availability_s, visual_store.earliest_availability_s),
        ):
            if not np.allclose(a, b, atol=TOL, rtol=TOL, equal_nan=False):
                raise ValueError("stores temporal alignment mismatch")
        if self.inertial_store is inertial_store and self.visual_store is visual_store:
            # Reset still clears state even for same participant stores.
            pass
        self.participant_id = participant_id
        self.inertial_store = inertial_store
        self.visual_store = visual_store
        self.visual_cost = float(vc)
        self.inertial_cost = float(ic)
        self.T = inertial_store.T
        self.D_inertial = inertial_store.D
        self.D_visual = visual_store.D
        self._clear_state()
        self.boundary_reset_count += 1

    def decision_time_s(self, tick: int) -> float:
        t = _as_int(tick, "tick")
        if not (0 <= t < self.T):
            raise ValueError("tick out of range")
        return float(self.inertial_store.support_end_s[t])

    def authorize_visual(self, feature_row: int, at_tick: int) -> Dict[str, Any]:
        """Explicit authorized visual acquisition event; charges cost once.

        The event authorizes one currently available processed visual feature row.
        It does not read/materialize the feature payload.
        """
        row = _as_int(feature_row, "feature_row")
        t = _as_int(at_tick, "at_tick")
        if not (0 <= t < self.T):
            raise ValueError("at_tick out of range")
        if not (0 <= row < self.T):
            raise ValueError("feature_row out of range")
        if row > t:
            raise ValueError("cannot authorize a future visual feature row")
        if float(self.visual_store.earliest_availability_s[row]) > self.decision_time_s(t) + TOL:
            raise ValueError("visual feature not yet available at event tick")
        if self.visual_authorized[row]:
            raise ValueError("duplicate visual authorization for feature row")
        self.visual_authorized[row] = True
        self.visual_auth_event_tick[row] = t
        self.authorized_rows.append(row)
        self.visual_count += 1
        self.total_visual_cost = float(self.visual_count) * self.visual_cost
        return {
            "participant": self.participant_id,
            "feature_row": row,
            "at_tick": t,
            "availability_s": float(self.visual_store.earliest_availability_s[row]),
            "event_time_s": self.decision_time_s(t),
            "cost": self.visual_cost,
            "count_after": self.visual_count,
            "total_cost_after": self.total_visual_cost,
        }

    def authorize_periodic(self, stride: int, phase: int = 0) -> int:
        idx = periodic_visual_indices(self.T, stride, phase)
        for t in idx:
            self.authorize_visual(int(t), int(t))
        return int(idx.size)

    def _check_visual_key_allowed(self, u: int, decision_tick: int) -> bool:
        if u >= decision_tick:
            raise ValueError("current/future visual payload is not accepted by policy interface")
        if not self.visual_authorized[u]:
            raise ValueError("unauthorized visual payload is not accepted by policy interface")
        if int(self.visual_auth_event_tick[u]) >= decision_tick:
            raise ValueError("visual payload was not authorized strictly before decision time")
        return True

    def build_policy_view(self, decision_tick: int, payloads: Mapping[Tuple[int, int], Any]) -> Dict[str, Any]:
        """Strict observed-payload policy view at decision tick t.

        Inertial keys 0<=u<=t are default-observed; visual keys require u<t and
        prior explicit authorization (event_tick<t). Unauthorized/current/future
        visual keys are rejected before payload inspection. No store feature
        arrays are read and no labels/annotations are accepted or returned.
        """
        t = _as_int(decision_tick, "decision_tick")
        if not (0 <= t < self.T):
            raise ValueError("decision_tick out of range")
        if not isinstance(payloads, Mapping):
            raise ValueError("payloads must be a mapping")
        obs_i = np.zeros((t + 1, self.D_inertial), dtype=np.float64)
        obs_v = np.zeros((t + 1, self.D_visual), dtype=np.float64)
        mask_i = np.zeros(t + 1, dtype=np.int8)
        mask_v = np.zeros(t + 1, dtype=np.int8)
        for key, value in payloads.items():
            if not (isinstance(key, tuple) and len(key) == 2):
                raise ValueError("payload keys must be (time, modality) tuples")
            u_raw, m_raw = key
            u = _as_int(u_raw, "payload time index")
            m = _as_int(m_raw, "payload modality index")
            if m not in (INERTIAL, VISUAL):
                raise ValueError("payload modality must be 0 (inertial) or 1 (visual)")
            if u < 0 or u >= self.T:
                raise ValueError("payload key time index out of range")
            if m == INERTIAL:
                if u > t:
                    raise ValueError("future inertial payload is not accepted by policy interface")
            else:
                # Authorization key check precedes any value inspection/conversion.
                self._check_visual_key_allowed(u, t)
            if value is UNAVAILABLE:
                continue
            if isinstance(value, UnavailablePayload):
                raise ValueError("UNAVAILABLE sentinel must be the module singleton")
            arr = np.asarray(value, dtype=np.float64)
            required_shape = (self.D_inertial,) if m == INERTIAL else (self.D_visual,)
            if arr.shape != required_shape:
                raise ValueError(f"observed payload must have shape {required_shape}")
            if not np.isfinite(arr).all():
                raise ValueError("observed payload must be finite")
            if m == INERTIAL:
                obs_i[u, :] = arr
                mask_i[u] = 1
            else:
                obs_v[u, :] = arr
                mask_v[u] = 1
        ref = np.zeros((t + 1, 2), dtype=np.int8)
        ref[:, INERTIAL] = 1
        if t > 0:
            prior_visual = self.visual_authorized[:t] & (self.visual_auth_event_tick[:t] < t)
            ref[:t, VISUAL] = prior_visual.astype(np.int8)
        return {
            "t": t,
            "obs": {"inertial": obs_i, "visual": obs_v},
            "mask": {"inertial": mask_i, "visual": mask_v},
            "times_ticks": np.arange(t + 1, dtype=np.int64),
            "support_start_s": np.array(self.inertial_store.support_start_s[: t + 1], dtype=np.float64, copy=True),
            "support_end_s": np.array(self.inertial_store.support_end_s[: t + 1], dtype=np.float64, copy=True),
            "availability_s": np.array(self.inertial_store.earliest_availability_s[: t + 1], dtype=np.float64, copy=True),
            "decision_time_s": float(self.inertial_store.support_end_s[t]),
            "costs": np.array([self.inertial_cost, self.visual_cost], dtype=np.float64),
            "reference_schedule": ref,
            "visual_count": int(self.visual_count),
            "total_visual_cost": float(self.total_visual_cost),
            "provenance": {
                "inertial_window_end_verified": bool(self.inertial_store.window_end_provenance_verified),
                "visual_window_end_verified": bool(self.visual_store.window_end_provenance_verified),
                "visual_unknown_or_noncausal_support": bool(self.visual_store.unknown_or_noncausal_support),
            },
        }

    def collect_authorized_payloads(self, decision_tick: int) -> Dict[Tuple[int, int], Any]:
        """Data-layer helper: materialize default inertial and strictly earlier authorized visual rows.

        This is the only helper here that calls store.read_row; policy view never uses it.
        """
        t = _as_int(decision_tick, "decision_tick")
        if not (0 <= t < self.T):
            raise ValueError("decision_tick out of range")
        payloads: Dict[Tuple[int, int], Any] = {}
        for u in range(t + 1):
            payloads[(u, INERTIAL)] = self.inertial_store.read_row(u)
        for u in range(t):
            if self.visual_authorized[u] and int(self.visual_auth_event_tick[u]) < t:
                payloads[(u, VISUAL)] = self.visual_store.read_row(u)
        return payloads

    def state_digest_fields(self) -> Dict[str, Any]:
        return {
            "participant": self.participant_id,
            "T": self.T,
            "visual_count": int(self.visual_count),
            "total_visual_cost": float(self.total_visual_cost),
            "authorized_rows": list(self.authorized_rows),
            "boundary_reset_count": int(self.boundary_reset_count),
        }
