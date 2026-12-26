"""P6-C private binary shard store for random-encoder matrix artifacts/predictions.

Layout matches the frozen P6-C config:
  artifacts/{encoder_id}/u{universe}.bin + .index.json
  predictions/{encoder_id}/u{universe}.bin + .index.json
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class P6CShardWriter:
    def __init__(self, private_root: Path, encoder_id: str, universe: int):
        self.private_root = Path(private_root)
        self.encoder_id = str(encoder_id)
        self.universe = int(universe)
        adir = self.private_root / "artifacts" / self.encoder_id
        pdir = self.private_root / "predictions" / self.encoder_id
        adir.mkdir(parents=True, exist_ok=True, mode=0o700)
        pdir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.artifact_path = adir / f"u{self.universe}.bin"
        self.pred_path = pdir / f"u{self.universe}.bin"
        self.index_path = adir / f"u{self.universe}.index.json"
        self.pred_index_path = pdir / f"u{self.universe}.index.json"
        for p in (self.artifact_path, self.pred_path, self.index_path, self.pred_index_path):
            if p.exists() or p.is_symlink():
                raise FileExistsError(f"refusing to overwrite existing P6-C shard file {p.name}")
        self._af = self.artifact_path.open("wb")
        self._pf = self.pred_path.open("wb")
        self._a_off = 0
        self._p_off = 0
        self.records: list[dict[str, Any]] = []

    def add_record(self, metadata: Mapping[str, Any], arrays: Mapping[str, np.ndarray], predictions: np.ndarray) -> None:
        art_entries: dict[str, Any] = {}
        for key, arr in arrays.items():
            a = np.ascontiguousarray(np.asarray(arr))
            if not np.isfinite(a).all():
                raise ValueError(f"non-finite artifact array {key}")
            dtype = a.dtype.newbyteorder("<")
            a = a.astype(dtype, copy=False)
            raw = a.tobytes(order="C")
            self._af.write(raw)
            art_entries[str(key)] = {
                "offset": int(self._a_off), "nbytes": int(len(raw)),
                "shape": [int(x) for x in a.shape], "dtype": str(dtype),
            }
            self._a_off += len(raw)
        pred = np.ascontiguousarray(np.asarray(predictions, dtype=np.float32))
        if pred.ndim != 3 or pred.shape[1:] != (501, 64) or not np.isfinite(pred).all():
            raise ValueError("prediction array must be finite (n_held,501,64) float32")
        rawp = pred.astype(np.dtype("<f4"), copy=False).tobytes(order="C")
        self._pf.write(rawp)
        rec = dict(metadata)
        rec["artifact_arrays"] = art_entries
        rec["prediction"] = {
            "offset": int(self._p_off), "nbytes": int(len(rawp)),
            "shape": [int(x) for x in pred.shape], "dtype": "<f4",
        }
        self.records.append(rec)
        self._p_off += len(rawp)

    def finalize(self) -> dict[str, Any]:
        self._af.flush(); self._af.close()
        self._pf.flush(); self._pf.close()
        os.chmod(self.artifact_path, 0o600); os.chmod(self.pred_path, 0o600)
        artifact_index = {
            "schema": "p6c-random-artifact-shard-index-v1",
            "encoder_id": self.encoder_id, "universe": self.universe,
            "artifact_file": self.artifact_path.name, "artifact_sha256": _sha_file(self.artifact_path),
            "artifact_bytes": int(self._a_off), "prediction_binary_name": self.pred_path.name,
            "record_count": len(self.records), "records": self.records,
        }
        prediction_index = {
            "schema": "p6c-random-prediction-shard-index-v1",
            "encoder_id": self.encoder_id, "universe": self.universe,
            "prediction_file": self.pred_path.name, "prediction_sha256": _sha_file(self.pred_path),
            "prediction_bytes": int(self._p_off), "record_count": len(self.records),
        }
        self.index_path.write_text(json.dumps(artifact_index, indent=2) + "\n", encoding="utf-8")
        self.pred_index_path.write_text(json.dumps(prediction_index, indent=2) + "\n", encoding="utf-8")
        os.chmod(self.index_path, 0o600); os.chmod(self.pred_index_path, 0o600)
        return {
            "schema": "p6c-random-shard-receipt-v1",
            "encoder_id": self.encoder_id, "universe": self.universe,
            "record_count": len(self.records),
            "artifact_index_relative": str(self.index_path.relative_to(self.private_root)),
            "artifact_bin_relative": str(self.artifact_path.relative_to(self.private_root)),
            "artifact_bytes": int(self._a_off), "artifact_sha256": artifact_index["artifact_sha256"],
            "prediction_index_relative": str(self.pred_index_path.relative_to(self.private_root)),
            "prediction_bin_relative": str(self.pred_path.relative_to(self.private_root)),
            "prediction_bytes": int(self._p_off), "prediction_sha256": prediction_index["prediction_sha256"],
            "index_sha256": _sha_file(self.index_path), "prediction_index_sha256": _sha_file(self.pred_index_path),
        }
