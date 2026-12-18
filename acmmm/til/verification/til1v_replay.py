"""TIL-1-V Task E: Complete independent replay & fail-closed integrity checks.

Strictly avoids importing acmmm.til.baselines.*, acmmm.til.verification.metrics*,
til1d_runner, or til1v_runner.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

HIST_DIR = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1-results")
TIL1V_DIR = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1v-results")

MODEL_NAMES = (
    "unimodal_a",
    "unimodal_b",
    "add_indep",
    "add_joint",
    "add_cap",
    "int_erm",
    "mro_adapted",
    "frozen_add_plus_res",
)
ADD_POOL = ("add_indep", "add_joint", "add_cap")
UNI_POOL = ("unimodal_a", "unimodal_b")


def _dataset_family(cid: str) -> str:
    if cid.startswith("HUST_"):
        return "HUST"
    if cid.startswith("MMSA_"):
        return "MMSA"
    return cid


def _independent_eval(logits: np.ndarray, targets: np.ndarray, groups: np.ndarray, n_classes: int) -> dict[str, float]:
    x = logits.astype(np.float64)
    m = np.max(x, axis=1, keepdims=True)
    shifted = x - m
    log_z = m[:, 0] + np.log(np.sum(np.exp(shifted), axis=1))
    unclip = log_z - x[np.arange(len(targets)), targets]

    exps = np.exp(shifted)
    probs = exps / np.sum(exps, axis=1, keepdims=True)
    p_true = np.clip(probs[np.arange(len(targets)), targets], 1e-7, 1.0 - 1e-7)
    clip = -np.log(p_true)

    onehot = np.eye(n_classes, dtype=np.float64)[targets]
    brier = np.sum((probs - onehot) ** 2, axis=1)

    uniq_g = list(dict.fromkeys(groups.tolist()))
    preds = np.argmax(logits, axis=1)
    recalls, f1s = [], []
    for c in range(n_classes):
        mask = targets == c
        if np.any(mask):
            tp = int(np.sum((preds == c) & mask))
            fn = int(np.sum((preds != c) & mask))
            fp = int(np.sum((preds == c) & (~mask)))
            recalls.append(tp / max(tp + fn, 1))
            denom = 2 * tp + fp + fn
            f1s.append((2 * tp / denom) if denom > 0 else 0.0)

    return {
        "nll_clipped_micro": float(np.mean(clip)),
        "nll_clipped_group_macro": float(np.mean([np.mean(clip[groups == g]) for g in uniq_g])),
        "nll_clipped_class_balanced": float(np.mean([np.mean(clip[targets == c]) for c in range(n_classes) if np.any(targets == c)])),
        "nll_unclipped_micro": float(np.mean(unclip)),
        "nll_unclipped_group_macro": float(np.mean([np.mean(unclip[groups == g]) for g in uniq_g])),
        "nll_unclipped_class_balanced": float(np.mean([np.mean(unclip[targets == c]) for c in range(n_classes) if np.any(targets == c)])),
        "brier_micro": float(np.mean(brier)),
        "brier_group_macro": float(np.mean([np.mean(brier[groups == g]) for g in uniq_g])),
        "bacc": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
    }


def _verify_donor_bijection(donor: np.ndarray, targets: np.ndarray, groups: np.ndarray | None = None) -> None:
    n = len(targets)
    if donor.shape != (n,):
        raise ValueError(f"Donor shape mismatch: {donor.shape} != ({n},)")
    if not np.array_equal(np.sort(donor), np.arange(n, dtype=np.int64)):
        raise ValueError("Donor index array is not a valid permutation")
    if not np.array_equal(targets[donor], targets):
        raise ValueError("Donor permutation violated target stratum invariance")
    if groups is not None and not np.array_equal(groups[donor], groups):
        raise ValueError("Donor permutation violated group stratum invariance")


def verify_and_replay(
    hist_res: dict[str, Any],
    hist_npz: Any,
    v_res: dict[str, Any],
    v_npz: Any,
    tol: float = 1e-6,
) -> dict[str, Any]:
    max_diff = 0.0
    n_checks = 0
    max_uni_a_shift = 0.0

    # 1. Verify historical TIL-1D metrics, gains, EMAP, and progression gates by unique dataset family
    hist_families_pos_src: set[str] = set()
    hist_families_tloss: set[str] = set()
    hist_families_stable: set[str] = set()
    hist_families_emap: set[str] = set()
    unique_families: set[str] = set()

    for cid, hcfg in hist_res["configs"].items():
        fam = _dataset_family(cid)
        unique_families.add(fam)
        nc = int(hcfg["n_classes"])
        y_sa, g_sa = hist_npz[f"{cid}__sa_target"], hist_npz[f"{cid}__sa_group_id"]
        y_ta, g_ta = hist_npz[f"{cid}__ta_target"], hist_npz[f"{cid}__ta_group_id"]

        g_src_l, g_tgt_l, tl_l, emap_l = [], [], [], []
        for sr in hcfg["seed_runs"]:
            seed = int(sr["seed"])
            for mname in MODEL_NAMES:
                for sp, (y_sp, g_sp) in (("sa", (y_sa, g_sa)), ("ta", (y_ta, g_ta))):
                    m_calc = _independent_eval(hist_npz[f"{cid}__s{seed}__{sp}__{mname}"], y_sp, g_sp, nc)
                    for hk, vk in (
                        ("nll_micro", "nll_clipped_micro"),
                        ("nll_group_macro", "nll_clipped_group_macro"),
                        ("nll_class_balanced", "nll_clipped_class_balanced"),
                        ("bacc", "bacc"),
                        ("macro_f1", "macro_f1"),
                    ):
                        diff = abs(m_calc[vk] - float(sr["metrics"][mname][sp][hk]))
                        max_diff = max(max_diff, diff)
                        n_checks += 1
                        if diff > tol:
                            raise ValueError(f"Hist mismatch {cid} s{seed} {mname} {sp} {hk}: {diff}")

            g_src = float(sr["metrics"]["add_cap"]["sa"]["nll_group_macro"] - sr["metrics"]["int_erm"]["sa"]["nll_group_macro"])
            g_tgt = float(sr["metrics"]["add_cap"]["ta"]["nll_group_macro"] - sr["metrics"]["int_erm"]["ta"]["nll_group_macro"])
            if abs(g_src - float(sr["gains"]["g_source_assess"])) > tol:
                raise ValueError(f"Corrupted g_source_assess in {cid} s{seed}")
            if abs((g_src - g_tgt) - float(sr["gains"]["transport_loss"])) > tol:
                raise ValueError(f"Corrupted transport_loss in {cid} s{seed}")
            g_src_l.append(g_src)
            g_tgt_l.append(g_tgt)
            tl_l.append(g_src - g_tgt)
            emap_l.append(float(sr["gains"]["emap_sa_diff"]))

        if float(np.mean(g_src_l)) >= 0.02:
            hist_families_pos_src.add(fam)
        if float(np.mean(tl_l)) >= 0.02:
            hist_families_tloss.add(fam)
        if float(np.mean(g_src_l)) >= 0.02 and float(np.mean(g_tgt_l)) >= 0.02:
            hist_families_stable.add(fam)
        if float(np.mean(emap_l)) >= 0.02:
            hist_families_emap.add(fam)

    # 2. Verify TIL-1-V Task B & C metrics, source-select comparator selection, and donor bijections
    for cid, vcfg in v_res["configs"].items():
        nc = int(hist_res["configs"][cid]["n_classes"])
        y_sel, g_sel = v_npz[f"{cid}__sel_target"], v_npz[f"{cid}__sel_group_id"]
        y_sa, g_sa = v_npz[f"{cid}__sa_target"], v_npz[f"{cid}__sa_group_id"]
        y_ta, g_ta = v_npz[f"{cid}__ta_target"], v_npz[f"{cid}__ta_group_id"]
        is_hust = cid.startswith("HUST_LODO_")
        if is_hust:
            y_tm, g_tm = v_npz[f"{cid}__tm_target"], v_npz[f"{cid}__tm_group_id"]

        for sr in vcfg["seed_runs"]:
            seed = int(sr["seed"])
            # Check split-identity disjointness via group IDs
            if set(g_sel.tolist()) & set(g_sa.tolist()) or set(g_sel.tolist()) & set(g_ta.tolist()) or set(g_sa.tolist()) & set(g_ta.tolist()):
                raise ValueError(f"Split group leakage detected in {cid}")

            for mname in MODEL_NAMES:
                l_sel = v_npz[f"{cid}__s{seed}__sel__{mname}"]
                l_sa = hist_npz[f"{cid}__s{seed}__sa__{mname}"]
                l_ta = hist_npz[f"{cid}__s{seed}__ta__{mname}"]
                temp = float(sr["temperatures"][mname])

                checks = [
                    ("sel", l_sel, y_sel, g_sel),
                    ("sa", l_sa, y_sa, g_sa),
                    ("ta", l_ta, y_ta, g_ta),
                    ("sa_temp", l_sa / temp, y_sa, g_sa),
                    ("ta_temp", l_ta / temp, y_ta, g_ta),
                ]
                if is_hust:
                    for tk in ("ta_matched", "ta_matched_cc", "ta_matched_gc"):
                        checks.append((tk, v_npz[f"{cid}__s{seed}__{tk}__{mname}"], y_tm, g_tm))
                    checks.append(("ta_matched_temp", v_npz[f"{cid}__s{seed}__ta_matched__{mname}"] / temp, y_tm, g_tm))

                for sp_name, l_arr, y_arr, g_arr in checks:
                    calc = _independent_eval(l_arr, y_arr, g_arr, nc)
                    for k, v in calc.items():
                        diff = abs(v - float(sr["models"][mname][sp_name][k]))
                        max_diff = max(max_diff, diff)
                        n_checks += 1
                        if diff > tol:
                            raise ValueError(f"TIL-1-V mismatch {cid} s{seed} {mname} {sp_name} {k}: {diff}")

            # Verify source-select comparator selection
            expected_add = min(ADD_POOL, key=lambda m: sr["models"][m]["sel"]["nll_unclipped_group_macro"])
            expected_uni = min(UNI_POOL, key=lambda m: sr["models"][m]["sel"]["nll_unclipped_group_macro"])
            if sr["selected_add"] != expected_add or sr["selected_uni"] != expected_uni:
                raise ValueError(f"Comparator selection mismatch in {cid} s{seed}")

            # Verify donor bijections & unimodal_a invariance on HUST time-matched interventions
            if is_hust:
                d_cc = v_npz[f"{cid}__s{seed}__tm_cc_donor"]
                d_gc = v_npz[f"{cid}__s{seed}__tm_gc_donor"]
                _verify_donor_bijection(d_cc, y_tm, None)
                _verify_donor_bijection(d_gc, y_tm, g_tm)
                for sp_r in ("ta_matched_cc", "ta_matched_gc"):
                    du = abs(
                        sr["models"]["unimodal_a"]["ta_matched"]["nll_unclipped_group_macro"]
                        - sr["models"]["unimodal_a"][sp_r]["nll_unclipped_group_macro"]
                    )
                    max_uni_a_shift = max(max_uni_a_shift, du)
                    if du > tol:
                        raise ValueError(f"unimodal_a shifted under {sp_r} in {cid} s{seed}: {du}")

    return {
        "status": "VERIFIED",
        "n_metric_checks": n_checks,
        "max_abs_diff": max_diff,
        "max_unimodal_a_shift": max_uni_a_shift,
        "unique_dataset_families": sorted(unique_families),
        "gates_by_family": {
            "criterion_1_three_families": len(unique_families) >= 3,
            "criterion_2_pos_source_families": sorted(hist_families_pos_src),
            "criterion_3_transport_loss_families": sorted(hist_families_tloss),
            "criterion_4_emap_families": sorted(hist_families_emap),
            "criterion_5_stable_control_families": sorted(hist_families_stable),
        },
    }


def main() -> None:
    hist_res = json.loads((HIST_DIR / "til1d_results.json").read_text(encoding="utf-8"))
    hist_npz = np.load(HIST_DIR / "til1d_preds_private.npz", allow_pickle=False)
    v_res = json.loads((TIL1V_DIR / "til1v_results.json").read_text(encoding="utf-8"))
    v_npz = np.load(TIL1V_DIR / "til1v_private.npz", allow_pickle=False)
    receipt = verify_and_replay(hist_res, hist_npz, v_res, v_npz)
    (TIL1V_DIR / "til1v_replay_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
