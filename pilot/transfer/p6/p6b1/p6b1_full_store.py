"""Private binary shard store for P6-B1 full fit artifacts and predictions.

Simple deterministic layout: arrays appended sequentially to binary files, with
a JSON index giving offset/length/dtype/shape per record. Supports efficient
streaming verification of complete matrix artifacts/predictions without
committing private arrays or relying on pickle.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np


class ShardWriter:
    def __init__(self, private_root: Path, task_id: str, universe: int):
        self.private_root = Path(private_root)
        self.task_id = str(task_id)
        self.universe = int(universe)
        adir = self.private_root / "full" / "artifacts" / self.task_id
        pdir = self.private_root / "full" / "predictions" / self.task_id
        adir.mkdir(parents=True, exist_ok=True, mode=0o700)
        pdir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.artifact_path = adir / f"u{self.universe}.bin"
        self.pred_path = pdir / f"u{self.universe}.bin"
        self.index_path = adir / f"u{self.universe}.index.json"
        self.pred_index_path = pdir / f"u{self.universe}.index.json"
        for p in (self.artifact_path, self.pred_path, self.index_path, self.pred_index_path):
            if p.exists():
                raise FileExistsError(f"refusing to overwrite existing shard file {p.name}")
        self._af = self.artifact_path.open("wb")
        self._pf = self.pred_path.open("wb")
        self._a_off = 0
        self._p_off = 0
        self.records: list[dict[str, Any]] = []

    def add_record(
        self,
        metadata: Mapping[str, Any],
        arrays: Mapping[str, np.ndarray],
        predictions: np.ndarray,
    ) -> None:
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
        import hashlib

        def sha(p: Path) -> str:
            h = hashlib.sha256()
            with p.open("rb") as f:
                for b in iter(lambda: f.read(1 << 20), b""):
                    h.update(b)
            return h.hexdigest()

        artifact_index = {
            "schema": "p6b1-full-artifact-shard-index-v1",
            "task_id": self.task_id, "universe": self.universe,
            "artifact_file": self.artifact_path.name, "artifact_sha256": sha(self.artifact_path),
            "artifact_bytes": int(self._a_off), "prediction_binary_name": self.pred_path.name,
            "record_count": len(self.records), "records": self.records,
        }
        prediction_index = {
            "schema": "p6b1-full-prediction-shard-index-v1",
            "task_id": self.task_id, "universe": self.universe,
            "prediction_file": self.pred_path.name, "prediction_sha256": sha(self.pred_path),
            "prediction_bytes": int(self._p_off), "record_count": len(self.records),
        }
        self.index_path.write_text(json.dumps(artifact_index, indent=2) + "\n", encoding="utf-8")
        self.pred_index_path.write_text(json.dumps(prediction_index, indent=2) + "\n", encoding="utf-8")
        os.chmod(self.index_path, 0o600); os.chmod(self.pred_index_path, 0o600)
        return {
            "schema": "p6b1-full-shard-receipt-v1",
            "task_id": self.task_id, "universe": self.universe,
            "record_count": len(self.records),
            "artifact_index_relative": str(self.index_path.relative_to(self.private_root)),
            "artifact_bin_relative": str(self.artifact_path.relative_to(self.private_root)),
            "artifact_bytes": int(self._a_off), "artifact_sha256": artifact_index["artifact_sha256"],
            "prediction_index_relative": str(self.pred_index_path.relative_to(self.private_root)),
            "prediction_bin_relative": str(self.pred_path.relative_to(self.private_root)),
            "prediction_bytes": int(self._p_off), "prediction_sha256": prediction_index["prediction_sha256"],
            "index_sha256": sha(self.index_path), "prediction_index_sha256": sha(self.pred_index_path),
        }


def read_array_from_index(private_root: Path, index_relative: str, task_id: str, universe: int, record_index: int, key: str) -> np.ndarray:
    idx_path = Path(private_root) / index_relative
    if idx_path.parent.name != task_id:
        raise ValueError("shard index path/task mismatch")
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    if idx.get("task_id") != task_id or int(idx.get("universe", -1)) != int(universe):
        raise ValueError("shard index identity mismatch")
    entry = idx["records"][record_index]["artifact_arrays"][key]
    art_path = idx_path.parent / idx["artifact_file"]
    arr = np.fromfile(art_path, dtype=np.dtype(entry["dtype"]), count=int(np.prod(entry["shape"])), offset=int(entry["offset"]))
    return arr.reshape(tuple(entry["shape"]))


def read_prediction_from_index(private_root: Path, artifact_index_relative: str, task_id: str, universe: int, record_index: int) -> tuple[np.ndarray, dict[str, Any]]:
    idx_path = Path(private_root) / artifact_index_relative
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    if idx.get("task_id") != task_id or int(idx.get("universe", -1)) != int(universe):
        raise ValueError("shard index identity mismatch")
    pred_dir = Path(private_root) / "full" / "predictions" / task_id
    pidx = json.loads((pred_dir / f"u{universe}.index.json").read_text(encoding="utf-8"))
    if pidx.get("task_id") != task_id or int(pidx.get("universe", -1)) != int(universe):
        raise ValueError("prediction index identity mismatch")
    pred_path = pred_dir / pidx["prediction_file"]
    if not pred_path.is_file():
        raise FileNotFoundError("prediction binary missing")
    rec = idx["records"][record_index]
    entry = rec["prediction"]
    arr = np.fromfile(pred_path, dtype=np.dtype("<f4"), count=int(np.prod(entry["shape"])), offset=int(entry["offset"]))
    return arr.reshape(tuple(entry["shape"])), rec
