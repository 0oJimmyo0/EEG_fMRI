"""Model-Independent A7 Matched Transfer Benchmark CLI (v1.0.0).

Supports:
  - Versioned manifest loading and integrity validation (`a7_1a_manifests_and_schedules_v1`
    or synthetic `a7_benchmark_manifest_v1`).
  - Generic prediction import schema (`a7_predictions_import_v1` JSON) AND compact
    NPZ+JSON cache (`a7_predictions_cache_v1`).
  - Arbitrary `model_id`, original/swapped predictions (`orig_full`, `orig_yn`, `swap_full`,
    `swap_yn`), baseline states (`u0`), optional replay control, optional logit margins
    (`d11`, `d22`, `d12`, `d21`) for `V/Q/I` decomposition, and paired intervention IDs.
  - Strict separation of FAMILY_A_B60P4, FAMILY_B_B60P4, and FAMILY_B_B62P2.
  - Empty-cohort NA handling (never zero) and exact matched point-estimate weighting in
    composition-clustered bootstrap.

Zero PyTorch / model-specific dependencies (pure stdlib + NumPy).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
from typing import Any

import numpy as np

CLI_VERSION = "1.0.0"
MANIFEST_SCHEMAS = {"a7_benchmark_manifest_v1"}
PRED_JSON_SCHEMA = "a7_predictions_import_v1"
PRED_CACHE_SCHEMA = "a7_predictions_cache_v1"
VALID_FAMILIES = {"FAMILY_A_B60P4", "FAMILY_B_B60P4", "FAMILY_B_B62P2"}
VALID_WORDINGS = ("orig_full", "orig_yn", "swap_full", "swap_yn")
VALID_COHORTS = ("INIT_FAIL", "INIT_MAST", "ALL")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_manifest(path: str) -> dict[str, Any]:
    """Load either the A7-1A private bundle or a generic v1 manifest JSON."""
    with open(path) as f:
        data = json.load(f)
    if "family_a_interventions" in data:
        # Canonical A7-1A bundle normalized to model-independent intervention view
        families = {
            "FAMILY_A_B60P4": data.get("family_a_interventions", []),
            "FAMILY_B_B60P4": data.get("family_b_b60p4", []),
            "FAMILY_B_B62P2": data.get("family_b_b62p2", []),
        }
        return {
            "schema_version": data.get("schema_version", "a7_1a_bundle"),
            "source_sha256": sha256_file(path),
            "seeds": list(data.get("seeds", [])),
            "families": families,
        }
    if data.get("schema_version") not in MANIFEST_SCHEMAS:
        raise ValueError(f"Unsupported manifest schema: {data.get('schema_version')}")
    fams = data.get("families", {})
    unknown = set(fams.keys()) - VALID_FAMILIES
    if unknown:
        raise ValueError(f"Unknown family keys in manifest: {sorted(unknown)}")
    return {
        "schema_version": data["schema_version"],
        "source_sha256": sha256_file(path),
        "seeds": list(data.get("seeds", [])),
        "families": fams,
    }


def validate_manifest_data(manifest: dict[str, Any]) -> dict[str, Any]:
    """Validate structural invariants on a loaded manifest."""
    counts = {}
    seen_ids = set()
    for fname, lst in manifest["families"].items():
        if fname not in VALID_FAMILIES:
            raise ValueError(f"Invalid family: {fname}")
        for r in lst:
            iid = r.get("intervention_id")
            if not iid:
                raise ValueError(f"Missing intervention_id in {fname}")
            if (fname, iid) in seen_ids:
                raise ValueError(f"Duplicate intervention_id {(fname, iid)}")
            seen_ids.add((fname, iid))
            for req in ("seed", "draw", "focal_comp", "local_arm_id", "distant_arm_id", "target_pair_keys"):
                if req not in r:
                    raise ValueError(f"Missing required field '{req}' in {fname}:{iid}")
            if r["local_arm_id"] == r["distant_arm_id"]:
                raise ValueError(f"local_arm_id equals distant_arm_id in {fname}:{iid}")
            if not r["target_pair_keys"]:
                raise ValueError(f"Empty target_pair_keys in {fname}:{iid}")
        counts[fname] = len(lst)
    return {"valid": True, "schema_version": manifest["schema_version"], "family_counts": counts}


class PredictionStore:
    """Unified accessor over either `a7_predictions_import_v1` JSON or `a7_predictions_cache_v1` NPZ+JSON."""

    def __init__(self, model_id: str, schema_version: str, u0: dict, arm: dict, replay: dict | None = None):
        self.model_id = model_id
        self.schema_version = schema_version
        self._u0 = u0        # (seed, pair_key) -> dict
        self._arm = arm      # (arm_id, update, pair_key) -> dict
        self._replay = replay or {}  # (seed, update, pair_key) -> dict

    @classmethod
    def from_json(cls, path: str) -> "PredictionStore":
        with open(path) as f:
            data = json.load(f)
        if data.get("schema_version") != PRED_JSON_SCHEMA:
            raise ValueError(f"Unsupported prediction schema: {data.get('schema_version')}")
        model_id = data.get("model_id")
        if not model_id or not isinstance(model_id, str):
            raise ValueError("Prediction file must specify non-empty string 'model_id'")
        u0 = {}
        for rec in data.get("baseline_predictions", []):
            key = (int(rec["seed"]), str(rec["pair_key"]))
            u0[key] = rec
        arm = {}
        for rec in data.get("arm_predictions", []):
            key = (str(rec["arm_id"]), int(rec["update"]), str(rec["pair_key"]))
            arm[key] = rec
        rp = {}
        for rec in data.get("replay_predictions", []):
            key = (int(rec["seed"]), int(rec["update"]), str(rec["pair_key"]))
            rp[key] = rec
        return cls(model_id, PRED_JSON_SCHEMA, u0, arm, rp)

    @classmethod
    def from_cache_index(cls, index_path: str) -> "PredictionStore":
        with open(index_path) as f:
            meta = json.load(f)
        if meta.get("schema_version") != PRED_CACHE_SCHEMA:
            raise ValueError(f"Unsupported cache schema: {meta.get('schema_version')}")
        npz_path = os.path.join(os.path.dirname(os.path.abspath(index_path)), meta["npz_file"])
        if sha256_file(npz_path) != meta["npz_sha256"]:
            raise ValueError("CACHE_NPZ_SHA256_MISMATCH")
        with np.load(npz_path) as _z:
            npz = {k: _z[k] for k in _z.files}
        pks = meta["pair_keys"]
        seeds = meta["seeds"]
        updates = meta["updates"]
        arm_ids = meta["arm_ids"]
        arm_offsets = npz["arm_offsets"]
        arm_pair_ids = npz["arm_pair_ids"]

        u0_d = {}
        for si, sd in enumerate(seeds):
            for pi, pk in enumerate(pks):
                u0_d[(int(sd), pk)] = {
                    "orig_full": float(npz["u0_orig_full"][si, pi]),
                    "swap_full": float(npz["u0_swap_full"][si, pi]),
                    "orig_yn": float(npz["u0_orig_yn"][si, pi]),
                    "swap_yn": float(npz["u0_swap_yn"][si, pi]),
                    "d": npz["u0_d"][si, pi].astype(np.float64),
                }
        rp_d = {}
        for si, sd in enumerate(seeds):
            for ui, u in enumerate(updates):
                for pi, pk in enumerate(pks):
                    rp_d[(int(sd), int(u), pk)] = {
                        "orig_full": float(npz["rp_orig_full"][si, ui, pi]),
                        "swap_full": float(npz["rp_swap_full"][si, ui, pi]),
                        "orig_yn": float(npz["rp_orig_yn"][si, ui, pi]),
                        "swap_yn": float(npz["rp_swap_yn"][si, ui, pi]),
                        "d": npz["rp_d"][si, ui, pi].astype(np.float64),
                    }
        arm_d = {}
        for ai, aid in enumerate(arm_ids):
            s_off, e_off = int(arm_offsets[ai]), int(arm_offsets[ai + 1])
            for pos in range(s_off, e_off):
                pk = pks[int(arm_pair_ids[pos])]
                for ui, u in enumerate(updates):
                    arm_d[(aid, int(u), pk)] = {
                        "orig_full": float(npz["arm_orig_full"][ui, pos]),
                        "swap_full": float(npz["arm_swap_full"][ui, pos]),
                        "orig_yn": float(npz["arm_orig_yn"][ui, pos]),
                        "swap_yn": float(npz["arm_swap_yn"][ui, pos]),
                        "d": npz["arm_d"][ui, pos].astype(np.float64),
                    }
        return cls(str(meta["model_id"]), PRED_CACHE_SCHEMA, u0_d, arm_d, rp_d)

    def get_u0(self, seed: int, pk: str) -> dict:
        key = (int(seed), str(pk))
        if key not in self._u0:
            raise KeyError(f"MISSING_BASELINE_PREDICTION: seed={seed}, pair_key={pk}")
        return self._u0[key]

    def get_arm(self, arm_id: str, update: int, pk: str) -> dict:
        key = (str(arm_id), int(update), str(pk))
        if key not in self._arm:
            raise KeyError(f"MISSING_ARM_PREDICTION: arm_id={arm_id}, update={update}, pair_key={pk}")
        return self._arm[key]

    def get_replay(self, seed: int, update: int, pk: str) -> dict | None:
        return self._replay.get((int(seed), int(update), str(pk)))


def hierarchical_point_and_weights(items: list[dict]) -> tuple[float, np.ndarray, np.ndarray, dict]:
    if not items:
        return float("nan"), np.array([]), np.array([]), {}
    by_sd_dk = collections.defaultdict(list)
    for idx, it in enumerate(items):
        by_sd_dk[(it["seed"], it["draw"])].append(idx)
    seed_vals = {}
    weights = np.zeros(len(items), dtype=np.float64)
    vals = np.array([it["val"] for it in items], dtype=np.float64)
    present_seeds = sorted({sd for sd, _ in by_sd_dk})
    for sd in present_seeds:
        draws = sorted({dk for s, dk in by_sd_dk if s == sd})
        d_vals = []
        for dk in draws:
            idxs = by_sd_dk[(sd, dk)]
            d_vals.append(float(np.mean(vals[idxs])))
            w = 1.0 / (len(present_seeds) * len(draws) * len(idxs))
            for i in idxs:
                weights[i] = w
        seed_vals[sd] = float(np.mean(d_vals))
    pt = float(np.mean([seed_vals[sd] for sd in present_seeds]))
    if abs(float(np.sum(weights)) - 1.0) > 1e-12:
        raise ValueError("BOOTSTRAP_WEIGHT_SUM_MISMATCH")
    if abs(float(np.sum(weights * vals)) - pt) > 1e-12:
        raise ValueError("BOOTSTRAP_POINT_WEIGHT_MISMATCH")
    return pt, vals, weights, seed_vals


def clustered_bootstrap(vals: np.ndarray, weights: np.ndarray, clusters: list[str], seed: int, n_boot: int) -> tuple[float, float, int]:
    uniq = sorted(set(clusters))
    k = len(uniq)
    if k < 2 or len(vals) == 0:
        return float("nan"), float("nan"), k
    c2i = {c: i for i, c in enumerate(uniq)}
    cid = np.array([c2i[c] for c in clusters], dtype=np.int64)
    wsum = np.bincount(cid, weights=weights, minlength=k)
    wvsum = np.bincount(cid, weights=weights * vals, minlength=k)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, k, size=k)
        boots[b] = float(np.sum(wvsum[pick]) / np.sum(wsum[pick]))
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), k


def score_family(
    manifest: dict[str, Any],
    preds: PredictionStore,
    family: str,
    update: int,
    cohort: str,
    wording: str,
    n_boot: int = 5000,
    boot_seed: int = 20270101,
) -> dict[str, Any]:
    if family not in VALID_FAMILIES:
        raise ValueError(f"POOLING_OR_INVALID_FAMILY: {family} (families must be scored strictly separately)")
    if cohort not in VALID_COHORTS:
        raise ValueError(f"Invalid cohort: {cohort}")
    if wording not in VALID_WORDINGS:
        raise ValueError(f"Invalid wording: {wording}")
    lst = manifest["families"].get(family, [])
    items_ld, items_loc, items_dst, items_rep = [], [], [], []
    n_empty = 0
    tot_tgts = 0
    rep_l = reg_l = ret_l = pf_l = 0
    has_replay = True
    for r in lst:
        sd, dk = int(r["seed"]), str(r["draw"])
        tpks = list(r["target_pair_keys"])
        if cohort == "ALL":
            cpks = tpks
        elif cohort == "INIT_FAIL":
            cpks = [pk for pk in tpks if float(preds.get_u0(sd, pk)["orig_full"]) < 0.5]
        else:
            cpks = [pk for pk in tpks if float(preds.get_u0(sd, pk)["orig_full"]) > 0.5]
        if not cpks:
            n_empty += 1
            continue
        tot_tgts += len(cpks)
        lvals = [float(preds.get_arm(r["local_arm_id"], update, pk)[wording]) for pk in cpks]
        dvals = [float(preds.get_arm(r["distant_arm_id"], update, pk)[wording]) for pk in cpks]
        meta = {"seed": sd, "draw": dk, "focal_comp": str(r["focal_comp"])}
        items_loc.append({**meta, "val": float(np.mean(lvals))})
        items_dst.append({**meta, "val": float(np.mean(dvals))})
        items_ld.append({**meta, "val": float(np.mean(lvals)) - float(np.mean(dvals))})
        rvals = []
        for pk, lv in zip(cpks, lvals):
            b0 = float(preds.get_u0(sd, pk)[wording]) > 0.5
            bl = lv > 0.5
            rep_l += int(not b0 and bl)
            reg_l += int(b0 and not bl)
            ret_l += int(b0 and bl)
            pf_l += int(not b0 and not bl)
            rp = preds.get_replay(sd, update, pk)
            if rp is None:
                has_replay = False
            else:
                rvals.append(float(rp[wording]))
        if has_replay and rvals:
            items_rep.append({**meta, "val": float(np.mean(rvals))})

    if not items_ld:
        return {
            "cli_version": CLI_VERSION, "model_id": preds.model_id,
            "family": family, "update": update, "cohort": cohort, "wording": wording,
            "n_interventions": len(lst), "n_nonempty": 0, "n_empty_na": n_empty, "n_targets": 0,
            "local_mean": None, "distant_mean": None, "replay_mean": None, "ld_mean": None,
            "comp_ci95_lo": None, "comp_ci95_hi": None, "n_comp_clusters": 0,
        }
    pt_ld, vals_ld, w_ld, sv_ld = hierarchical_point_and_weights(items_ld)
    pt_loc, *_ = hierarchical_point_and_weights(items_loc)
    pt_dst, *_ = hierarchical_point_and_weights(items_dst)
    pt_rep = hierarchical_point_and_weights(items_rep)[0] if (has_replay and items_rep) else None
    ci_lo, ci_hi, n_cc = clustered_bootstrap(vals_ld, w_ld, [it["focal_comp"] for it in items_ld], boot_seed, n_boot)
    sv = np.array([sv_ld[s] for s in sorted(sv_ld)], dtype=np.float64)
    return {
        "cli_version": CLI_VERSION,
        "model_id": preds.model_id,
        "family": family,
        "update": update,
        "cohort": cohort,
        "wording": wording,
        "n_interventions": len(lst),
        "n_nonempty": len(items_ld),
        "n_empty_na": n_empty,
        "n_targets": tot_tgts,
        "local_mean": round(pt_loc, 6),
        "distant_mean": round(pt_dst, 6),
        "replay_mean": round(pt_rep, 6) if pt_rep is not None else None,
        "ld_mean": round(pt_ld, 6),
        "ld_seed_sd": round(float(np.std(sv, ddof=1)) if len(sv) > 1 else 0.0, 6),
        "ld_pos": int(np.sum(sv > 1e-12)),
        "ld_neg": int(np.sum(sv < -1e-12)),
        "ld_tie": int(np.sum(np.abs(sv) <= 1e-12)),
        "comp_ci95_lo": round(ci_lo, 6) if np.isfinite(ci_lo) else None,
        "comp_ci95_hi": round(ci_hi, 6) if np.isfinite(ci_hi) else None,
        "n_comp_clusters": n_cc,
        "local_transitions": {"repaired": rep_l, "regressed": reg_l, "retained": ret_l, "persist_fail": pf_l},
    }


def _load_preds_auto(path: str) -> PredictionStore:
    with open(path) as f:
        meta = json.load(f)
    sv = meta.get("schema_version")
    if sv == PRED_CACHE_SCHEMA:
        return PredictionStore.from_cache_index(path)
    if sv == PRED_JSON_SCHEMA:
        return PredictionStore.from_json(path)
    raise ValueError(f"Unsupported prediction file schema_version: {sv}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=f"A7 Model-Independent Matched Transfer Benchmark CLI v{CLI_VERSION}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_vm = sub.add_parser("validate-manifest")
    p_vm.add_argument("--manifest", required=True)

    p_vp = sub.add_parser("validate-predictions")
    p_vp.add_argument("--predictions", required=True)

    p_sc = sub.add_parser("score")
    p_sc.add_argument("--manifest", required=True)
    p_sc.add_argument("--predictions", required=True)
    p_sc.add_argument("--family", required=True, choices=sorted(VALID_FAMILIES))
    p_sc.add_argument("--update", type=int, required=True)
    p_sc.add_argument("--cohort", required=True, choices=list(VALID_COHORTS))
    p_sc.add_argument("--wording", default="orig_full", choices=list(VALID_WORDINGS))
    p_sc.add_argument("--n-boot", type=int, default=5000)
    p_sc.add_argument("--boot-seed", type=int, default=20270101)
    p_sc.add_argument("--output", default=None)

    args = ap.parse_args(argv)
    if args.cmd == "validate-manifest":
        m = load_manifest(args.manifest)
        res = validate_manifest_data(m)
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "validate-predictions":
        ps = _load_preds_auto(args.predictions)
        print(json.dumps({
            "valid": True,
            "model_id": ps.model_id,
            "schema_version": ps.schema_version,
            "n_baseline": len(ps._u0),
            "n_arm_predictions": len(ps._arm),
            "n_replay_predictions": len(ps._replay),
        }, indent=2))
        return 0
    if args.cmd == "score":
        m = load_manifest(args.manifest)
        validate_manifest_data(m)
        ps = _load_preds_auto(args.predictions)
        out = score_family(m, ps, args.family, args.update, args.cohort, args.wording, args.n_boot, args.boot_seed)
        txt = json.dumps(out, indent=2)
        if args.output:
            with open(args.output, "w") as f:
                f.write(txt + "\n")
        print(txt)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
