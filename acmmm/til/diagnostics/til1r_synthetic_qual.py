"""TIL-1R Task C: Synthetic observability qualification (oracles + models_v2 across 7 regimes)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.til.baselines.models_v2 import fit_and_predict_til_v2
from acmmm.til.diagnostics.interventions import apply_class_conditional_repairing
from acmmm.til.protocols.schema_v2 import TILDatasetBundleV2
from acmmm.til.verification.til1v_replay import _independent_eval

OUT_DIR = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1v-results")
SEEDS = (0, 1, 2, 3, 4)


def _make_splits(rng: np.random.Generator, n_tr: int = 600, n_sel: int = 300, n_sa: int = 300, n_ta: int = 300):
    roles = np.asarray(
        ["source_train"] * n_tr + ["source_select"] * n_sel + ["source_assess"] * n_sa + ["target_assess"] * n_ta,
        dtype=str,
    )
    envs = np.asarray(["src"] * (n_tr + n_sel + n_sa) + ["tgt"] * n_ta, dtype=str)
    gids = []
    for r, n in (("tr", n_tr), ("sel", n_sel), ("sa", n_sa), ("ta", n_ta)):
        for i in range(n):
            gids.append(f"{r}_g{i // 20:02d}")
    n_tot = len(roles)
    a = np.concatenate([rng.normal(0, 1, (n_tot, 1)), rng.normal(0, 0.5, (n_tot, 3))], axis=1).astype(np.float32)
    b = np.concatenate([rng.normal(0, 1, (n_tot, 1)), rng.normal(0, 0.5, (n_tot, 3))], axis=1).astype(np.float32)
    return roles, envs, np.asarray(gids, dtype=str), a, b


def _sample_y(rng: np.random.Generator, logits_pos: np.ndarray) -> np.ndarray:
    p = 1.0 / (1.0 + np.exp(-np.clip(logits_pos, -30.0, 30.0)))
    return (rng.uniform(0.0, 1.0, size=len(p)) < p).astype(np.int64)


def _two_class_logits(pos_logit: np.ndarray) -> np.ndarray:
    z = np.zeros((len(pos_logit), 2), dtype=np.float64)
    z[:, 1] = pos_logit
    return z


def _build_regime(regime: str, seed: int) -> tuple[TILDatasetBundleV2, dict[str, np.ndarray]]:
    rng = np.random.default_rng(10000 + seed)
    roles, envs, gids, a, b = _make_splits(rng)
    is_tgt = envs == "tgt"
    a0 = a[:, 0].astype(np.float64)
    b0 = b[:, 0].astype(np.float64)

    if regime == "1_unimodal_only":
        true_logit = 2.5 * a0
        uni_logit, add_logit = true_logit, true_logit
    elif regime == "2_additive":
        true_logit = 2.0 * a0 + 2.0 * b0
        uni_logit, add_logit = 2.0 * a0, true_logit
    elif regime == "3_stable_xor":
        true_logit = 3.5 * np.tanh(2.5 * a0 * b0)
        uni_logit, add_logit = np.zeros_like(a0), np.zeros_like(a0)
    elif regime == "4_reversal":
        true_logit = np.where(is_tgt, -3.5 * np.tanh(2.5 * a0 * b0), 3.5 * np.tanh(2.5 * a0 * b0))
        uni_logit, add_logit = np.zeros_like(a0), np.zeros_like(a0)
    elif regime == "5_marginal_degradation":
        b_clean0 = b0.copy()
        b[is_tgt, 0] = (b_clean0[is_tgt] + rng.normal(0.0, 1.5, size=int(is_tgt.sum()))).astype(np.float32)
        true_logit = 3.5 * np.tanh(2.5 * a0 * b_clean0)
        uni_logit, add_logit = np.zeros_like(a0), np.zeros_like(a0)
    elif regime == "6_class_prior_shift":
        offset = np.where(is_tgt, 1.8, 0.0)
        true_logit = 2.0 * a0 + 2.0 * b0 + offset
        uni_logit = 2.0 * a0 + offset
        add_logit = true_logit
    else:
        raise ValueError(f"Unknown regime: {regime}")

    y = _sample_y(rng, true_logit)
    sids = np.asarray([f"{regime}::s{seed}::{i:04d}" for i in range(len(y))], dtype=str)
    bundle = TILDatasetBundleV2(
        dataset_id=regime,
        sample_id=sids,
        group_id=gids,
        environment_id=envs,
        modality_a=a,
        modality_b=b,
        target=y,
        split_role=roles,
        observation_provenance=f"TIL-1R Task C synthetic {regime} seed={seed}",
        n_classes=2,
    )
    oracles = {
        "uni_oracle": _two_class_logits(uni_logit),
        "add_oracle": _two_class_logits(add_logit),
        "int_oracle": _two_class_logits(true_logit),
    }
    return bundle, oracles


def _decomp(r_uni: float, r_add: float, r_int: float) -> dict[str, float]:
    u = r_uni - r_add
    i = r_add - r_int
    m = r_uni - r_int
    if abs(m - (u + i)) > 1e-12:
        raise AssertionError(f"Identity M = U + I violated: {m} != {u} + {i}")
    return {"U": float(u), "I": float(i), "M": float(m)}


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    regimes = (
        "1_unimodal_only",
        "2_additive",
        "3_stable_xor",
        "4_reversal",
        "5_marginal_degradation",
        "6_class_prior_shift",
    )
    report: dict[str, Any] = {"seeds": list(SEEDS), "regimes": {}}

    for reg in regimes:
        oracle_runs, learned_runs = [], []
        emap_diffs, cc_shifts, uni_a_cc_shifts = [], [], []
        for seed in SEEDS:
            bundle, oracles = _build_regime(reg, seed)
            sa = bundle.role_indices("source_assess")
            ta = bundle.role_indices("target_assess")
            sel = bundle.role_indices("source_select")

            # 1. Oracle verification
            o_sa = {k: _independent_eval(v[sa], bundle.target[sa], bundle.group_id[sa], 2)["nll_unclipped_group_macro"] for k, v in oracles.items()}
            o_ta = {k: _independent_eval(v[ta], bundle.target[ta], bundle.group_id[ta], 2)["nll_unclipped_group_macro"] for k, v in oracles.items()}
            d_o_sa = _decomp(o_sa["uni_oracle"], o_sa["add_oracle"], o_sa["int_oracle"])
            d_o_ta = _decomp(o_ta["uni_oracle"], o_ta["add_oracle"], o_ta["int_oracle"])
            oracle_runs.append({"sa": d_o_sa, "ta": d_o_ta, "L_I": d_o_sa["I"] - d_o_ta["I"]})

            # 2. Learned models_v2 + class-conditional repairing
            b_cc, _ = apply_class_conditional_repairing(bundle, seed=100 + seed, roles=("source_assess",))
            res = fit_and_predict_til_v2(
                bundle,
                hidden_dim=64,
                seed=seed,
                epochs=80,
                run_emap=True,
                extra_eval={"sa_cc": (b_cc.modality_a[sa], b_cc.modality_b[sa])},
            )
            sel_nll = {
                m: _independent_eval(res["preds"][m]["source_select"], bundle.target[sel], bundle.group_id[sel], 2)["nll_unclipped_group_macro"]
                for m in ("unimodal_a", "unimodal_b", "add_indep", "add_joint", "add_cap")
            }
            best_uni = min(("unimodal_a", "unimodal_b"), key=lambda m: sel_nll[m])
            best_add = min(("add_indep", "add_joint", "add_cap"), key=lambda m: sel_nll[m])

            l_sa = {m: _independent_eval(res["preds"][m]["source_assess"], bundle.target[sa], bundle.group_id[sa], 2)["nll_unclipped_group_macro"] for m in (best_uni, best_add, "int_erm")}
            l_ta = {m: _independent_eval(res["preds"][m]["target_assess"], bundle.target[ta], bundle.group_id[ta], 2)["nll_unclipped_group_macro"] for m in (best_uni, best_add, "int_erm")}
            d_l_sa = _decomp(l_sa[best_uni], l_sa[best_add], l_sa["int_erm"])
            d_l_ta = _decomp(l_ta[best_uni], l_ta[best_add], l_ta["int_erm"])
            learned_runs.append({"sa": d_l_sa, "ta": d_l_ta, "L_I": d_l_sa["I"] - d_l_ta["I"]})

            src_sub = res["emap"]["source_sub_idx"]
            e_nll = _independent_eval(res["emap"]["source_emap_int_erm"], bundle.target[sa][src_sub], bundle.group_id[sa][src_sub], 2)["nll_unclipped_group_macro"]
            i_sub = _independent_eval(res["preds"]["int_erm"]["source_assess"][src_sub], bundle.target[sa][src_sub], bundle.group_id[sa][src_sub], 2)["nll_unclipped_group_macro"]
            emap_diffs.append(float(e_nll - i_sub))

            cc_int = _independent_eval(res["preds"]["int_erm"]["sa_cc"], bundle.target[sa], bundle.group_id[sa], 2)["nll_unclipped_group_macro"]
            cc_shifts.append(float(cc_int - l_sa["int_erm"]))
            cc_ua = _independent_eval(res["preds"]["unimodal_a"]["sa_cc"], bundle.target[sa], bundle.group_id[sa], 2)["nll_unclipped_group_macro"]
            sa_ua = _independent_eval(res["preds"]["unimodal_a"]["source_assess"], bundle.target[sa], bundle.group_id[sa], 2)["nll_unclipped_group_macro"]
            uni_a_cc_shifts.append(float(abs(cc_ua - sa_ua)))

            # Regime 7: Logit miscalibration sensitivity on Regime 2 (additive) & Regime 3 (XOR)
            if reg in ("2_additive", "3_stable_xor") and seed == 0:
                m_base = _independent_eval(res["preds"]["int_erm"]["target_assess"], bundle.target[ta], bundle.group_id[ta], 2)
                m_scaled = _independent_eval(res["preds"]["int_erm"]["target_assess"] * 5.0, bundle.target[ta], bundle.group_id[ta], 2)
                report["7_logit_miscalibration_" + reg] = {
                    "bacc_diff": float(abs(m_base["bacc"] - m_scaled["bacc"])),
                    "macro_f1_diff": float(abs(m_base["macro_f1"] - m_scaled["macro_f1"])),
                    "nll_unclipped_base": m_base["nll_unclipped_group_macro"],
                    "nll_unclipped_scaled_5x": m_scaled["nll_unclipped_group_macro"],
                    "brier_base": m_base["brier_group_macro"],
                    "brier_scaled_5x": m_scaled["brier_group_macro"],
                }

        def _agg(runs):
            return {
                "U_src": float(np.mean([r["sa"]["U"] for r in runs])),
                "I_src": float(np.mean([r["sa"]["I"] for r in runs])),
                "M_src": float(np.mean([r["sa"]["M"] for r in runs])),
                "U_tgt": float(np.mean([r["ta"]["U"] for r in runs])),
                "I_tgt": float(np.mean([r["ta"]["I"] for r in runs])),
                "M_tgt": float(np.mean([r["ta"]["M"] for r in runs])),
                "L_I": float(np.mean([r["L_I"] for r in runs])),
            }

        report["regimes"][reg] = {
            "oracle": _agg(oracle_runs),
            "learned": _agg(learned_runs),
            "emap_sa_diff_mean": float(np.mean(emap_diffs)),
            "cc_repair_int_erm_shift_mean": float(np.mean(cc_shifts)),
            "unimodal_a_cc_max_shift": float(np.max(uni_a_cc_shifts)),
        }
        print(
            f"[{reg}] oracle(I_src={report['regimes'][reg]['oracle']['I_src']:+.3f}, L_I={report['regimes'][reg]['oracle']['L_I']:+.3f}) | "
            f"learned(U_src={report['regimes'][reg]['learned']['U_src']:+.3f}, I_src={report['regimes'][reg]['learned']['I_src']:+.3f}, "
            f"L_I={report['regimes'][reg]['learned']['L_I']:+.3f}, EMAP={report['regimes'][reg]['emap_sa_diff_mean']:+.3f})",
            flush=True,
        )

    report["elapsed_seconds"] = float(time.time() - t0)
    (OUT_DIR / "til1r_synthetic_qual.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"DONE in {report['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
