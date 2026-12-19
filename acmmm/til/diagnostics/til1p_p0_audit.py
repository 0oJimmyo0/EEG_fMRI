"""TIL-1P P0: Read-only historical artifact diagnosis; does not modify TIL-1H outputs."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from acmmm.til.baselines.models import InteractionMLP, JointAdditiveFusion, UnimodalMLP
from acmmm.til.baselines.models_v2 import FrozenAdditivePlusResidual

HAC_ROOT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1h-hac")
OUT_ROOT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1p-results")
MANIFEST_PATH = HAC_ROOT / "derived/partition_manifest_v1.json"
CATALOG_PATH = HAC_ROOT / "derived/features_v1/feature_catalog_v1.json"
RGB_PATH = HAC_ROOT / "derived/features_v1/features_rgb_slowfast_r101_global_2304_v1.npy"
AUDIO_PATH = HAC_ROOT / "derived/features_v1/features_audio_avenet_layer3_mean_256_v1.npy"
RESULTS_PATH = HAC_ROOT / "results/h3h4_results_private_v1.json"
PRED_PATH = HAC_ROOT / "results/h3h4_predictions_private_v1.npz"
CONFIG_IDS = ("HAC_LODO_AC_TO_HUMAN", "HAC_LODO_HC_TO_ANIMAL", "HAC_LODO_HA_TO_CARTOON")
SEEDS = (0, 1, 2, 3, 4)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _nll_unclip(logits: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    m = np.max(x, axis=1, keepdims=True)
    sh = x - m
    lz = m[:, 0] + np.log(np.sum(np.exp(sh), axis=1))
    return lz - x[np.arange(len(y)), y]


def _metrics(logits: np.ndarray, y: np.ndarray, g: np.ndarray) -> dict[str, float]:
    un = _nll_unclip(logits, y)
    uniq = np.unique(g)
    return {
        "nll_unclipped_micro": float(np.mean(un)),
        "nll_unclipped_group_macro": float(np.mean([float(np.mean(un[g == u])) for u in uniq])),
        "accuracy": float(np.mean(np.argmax(logits, axis=1) == y)),
    }


def _load_bundle():
    manifest = json.load(open(MANIFEST_PATH))
    catalog = json.load(open(CATALOG_PATH))["rows"]
    rgb = np.load(RGB_PATH, allow_pickle=False)
    audio = np.load(AUDIO_PATH, allow_pickle=False)
    cat = {r["sample_id"]: (i, r) for i, r in enumerate(catalog)}
    out = {}
    for cid in CONFIG_IDS:
        recs = manifest["configs"][cid]["records"]
        A = np.zeros((len(recs), 2304), dtype=np.float32)
        B = np.zeros((len(recs), 256), dtype=np.float32)
        y = np.zeros(len(recs), dtype=np.int64)
        g = np.empty(len(recs), dtype=object)
        role = np.empty(len(recs), dtype=object)
        for i, r in enumerate(recs):
            row_idx, row = cat[r["sample_id"]]
            if row["extraction_status"] != "ok":
                raise ValueError("Historical catalog extraction status not ok")
            A[i] = rgb[row_idx]
            B[i] = audio[row_idx]
            y[i] = int(r["label"])
            g[i] = r["group_id"]
            role[i] = r["split_role"]
        out[cid] = {"A": A, "B": B, "y": y, "g": g.astype(str), "role": role.astype(str)}
    return out


def _old_forward_all(res_rec: dict[str, Any], bundle: dict[str, Any], state_path: Path, cap_h: int | None = None):
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    ms = state["model_states"]
    norm = state["normalization_stats"]

    def norm_a(x):
        return torch.from_numpy(((x - norm["mean_a"]) / norm["std_a"]).astype(np.float32))

    def norm_b(x):
        return torch.from_numpy(((x - norm["mean_b"]) / norm["std_b"]).astype(np.float32))

    A_t, B_t = norm_a(bundle["A"]), norm_b(bundle["B"])
    models: dict[str, Any] = {}
    m_a = UnimodalMLP(2304, 64, 7); m_a.load_state_dict(ms["unimodal_a"]); m_a.eval()
    m_b = UnimodalMLP(256, 64, 7); m_b.load_state_dict(ms["unimodal_b"]); m_b.eval()
    m_int = InteractionMLP(2304, 256, 64, 7); m_int.load_state_dict(ms["int_erm"]); m_int.eval()
    m_aj = JointAdditiveFusion(2304, 256, 64, 7); m_aj.load_state_dict(ms["add_joint"]); m_aj.eval()
    h_cap = int(ms["add_cap"]["g_a.0.weight"].shape[0])
    m_ac = JointAdditiveFusion(2304, 256, h_cap, 7); m_ac.load_state_dict(ms["add_cap"]); m_ac.eval()
    m_res = FrozenAdditivePlusResidual(JointAdditiveFusion(2304, 256, h_cap, 7), 2304, 256, 7, rank=16)
    m_res.load_state_dict(ms["frozen_add_plus_res"]); m_res.eval()
    with torch.no_grad():
        preds = {
            "unimodal_a": m_a(A_t).numpy(),
            "unimodal_b": m_b(B_t).numpy(),
            "add_indep": (m_a(A_t) + m_b(B_t)).numpy(),
            "add_joint": m_aj(A_t, B_t).numpy(),
            "add_cap": m_ac(A_t, B_t).numpy(),
            "int_erm": m_int(A_t, B_t).numpy(),
            "frozen_add_plus_res": m_res(A_t, B_t).numpy(),
        }
    return preds


def main() -> None:
    t0 = time.time()
    bundles = _load_bundle()
    priv = json.load(open(RESULTS_PATH))
    npz = np.load(PRED_PATH, allow_pickle=False)
    per_config: dict[str, Any] = {}
    for cid in CONFIG_IDS:
        cfg = priv["configs"][cid]
        recs = sorted(cfg["seed_records"], key=lambda r: int(r["seed"]))
        bundle = bundles[cid]
        roles = {r: np.where(bundle["role"] == r)[0] for r in ("source_train", "source_select", "source_assess", "target_assess")}
        per_seed = []
        for rec in recs:
            seed = int(rec["seed"])
            state_path = Path(rec["model_states_file"])
            preds_all = _old_forward_all(rec, bundle, state_path)
            role_metrics = {}
            for role, idx in roles.items():
                role_metrics[role] = {
                    m: _metrics(preds_all[m][idx], bundle["y"][idx], bundle["g"][idx])
                    for m in preds_all
                }
            # Confirm saved prediction parity on assessment roles (source_assess/target_assess/source_select).
            parity = {}
            for role_name, role_key in (("source_select", "source_select"), ("source_assess", "source_assess"), ("target_assess", "target_assess")):
                idx = roles[role_key]
                for m in preds_all:
                    if m == "add_indep" and not (f"{cid}__s{seed}__{role_name}__add_indep" in npz):
                        continue
                    key = f"{cid}__s{seed}__{role_name}__{m}"
                    if key in npz:
                        d = float(np.max(np.abs(npz[key].astype(np.float64) - preds_all[m][idx].astype(np.float64))))
                        parity[key] = d
            sel_add = rec["selected_add"]
            sel_uni = rec["selected_uni"]
            r_src_sa = role_metrics["source_assess"]
            r_tgt_ta = role_metrics["target_assess"]
            r_src_sel = role_metrics["source_select"]
            r_train = role_metrics["source_train"]
            # group macro residual utility vs selected additive and vs add_cap
            delta_selected_src = r_src_sa[sel_add]["nll_unclipped_group_macro"] - r_src_sa["frozen_add_plus_res"]["nll_unclipped_group_macro"]
            delta_cap_src = r_src_sa["add_cap"]["nll_unclipped_group_macro"] - r_src_sa["frozen_add_plus_res"]["nll_unclipped_group_macro"]
            delta_selected_tgt = r_tgt_ta[sel_add]["nll_unclipped_group_macro"] - r_tgt_ta["frozen_add_plus_res"]["nll_unclipped_group_macro"]
            history_like_keys = [k for k in rec if "history" in k.lower() or "loss" in k.lower()]
            per_seed.append({
                "seed": seed,
                "selected_uni": sel_uni,
                "selected_add": sel_add,
                "param_counts": rec["param_counts"],
                "fit_seconds": rec["fit_seconds"],
                "fit_seconds_available": True,
                "training_loss_history_available": bool(len(history_like_keys) > 0),
                "stored_seed_record_keys": sorted(rec.keys()),
                "source_train_vs_source_select_nll_micro": {
                    m: {
                        "train_micro": r_train[m]["nll_unclipped_micro"],
                        "select_micro": r_src_sel[m]["nll_unclipped_micro"],
                        "select_minus_train_micro": r_src_sel[m]["nll_unclipped_micro"] - r_train[m]["nll_unclipped_micro"],
                        "select_group_macro": r_src_sel[m]["nll_unclipped_group_macro"],
                        "train_group_macro": r_train[m]["nll_unclipped_group_macro"],
                    } for m in preds_all
                },
                "source_assess_nll_residual_vs_selected_add": {
                    "nll_selected_add": r_src_sa[sel_add]["nll_unclipped_group_macro"],
                    "nll_frozen_add_plus_res": r_src_sa["frozen_add_plus_res"]["nll_unclipped_group_macro"],
                    "selected_add_minus_residual": float(delta_selected_src),
                    "add_cap_minus_residual": float(delta_cap_src),
                    "residual_uses_selected_add": False,
                    "historical_frozen_base": "add_cap",
                },
                "target_assess_nll_residual_vs_selected_add": {
                    "selected_add_minus_residual": float(delta_selected_tgt),
                },
                "decomposition_I_src_stored": float(rec["decomposition"]["source_assess"]["I"]),
                "decomposition_I_tgt_stored": float(rec["decomposition"]["target_assess"]["I"]),
                "state_forward_vs_saved_npz_max_abs_diff": float(max(parity.values())) if parity else None,
            })
        per_config[cid] = {
            "n_seeds": len(per_seed),
            "selected_add_counts": {k: sum(1 for r in per_seed if r["selected_add"] == k) for k in ("add_indep", "add_joint", "add_cap")},
            "selected_uni_counts": {k: sum(1 for r in per_seed if r["selected_uni"] == k) for k in ("unimodal_a", "unimodal_b")},
            "mean_source_residual_utility_vs_selected_add": float(np.mean([r["source_assess_nll_residual_vs_selected_add"]["selected_add_minus_residual"] for r in per_seed])),
            "mean_source_residual_utility_vs_add_cap": float(np.mean([r["source_assess_nll_residual_vs_selected_add"]["add_cap_minus_residual"] for r in per_seed])),
            "mean_target_residual_utility_vs_selected_add": float(np.mean([r["target_assess_nll_residual_vs_selected_add"]["selected_add_minus_residual"] for r in per_seed])),
            "mean_source_I_src_stored": float(np.mean([r["decomposition_I_src_stored"] for r in per_seed])),
            "mean_source_I_tgt_stored": float(np.mean([r["decomposition_I_tgt_stored"] for r in per_seed])),
            "source_I_src_seed_sd": float(np.std([r["decomposition_I_src_stored"] for r in per_seed], ddof=1)),
            "per_seed": per_seed,
        }
        print(cid, "mean_res_vs_selected", per_config[cid]["mean_source_residual_utility_vs_selected_add"], "mean_res_vs_addcap", per_config[cid]["mean_source_residual_utility_vs_add_cap"], "selected_add", per_config[cid]["selected_add_counts"], flush=True)
    out = {
        "schema_version": "til1p_p0_historical_diagnosis_v1",
        "historical_artifacts_preserved": True,
        "source_files": {
            "results": str(RESULTS_PATH), "results_sha256": _sha256_file(RESULTS_PATH),
            "predictions": str(PRED_PATH), "predictions_sha256": _sha256_file(PRED_PATH),
        },
        "configs": per_config,
        "elapsed_seconds": float(time.time() - t0),
    }
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    out_path = OUT_ROOT / "p0_historical_diagnosis_v1.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("WROTE", out_path)


if __name__ == "__main__":
    main()
