"""A2-S6B synthetic controls: official parity, EMAP chunk parity, additive/XOR, convergence, leakage."""

from __future__ import annotations

import importlib.util
import json
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from acmmm.paper_a import a2s6b_common as c
from acmmm.paper_a import a2s6b_models as M
from acmmm.paper_a import a2s6b_official_common_fusions as off
from acmmm.paper_a import a2s6b_core as core
from acmmm.paper_a import a2s6b_train as tr

warnings.filterwarnings("ignore")


def _train_control(arch: str, spec: dict[str, Any], X1tr, X2tr, ytr, X1te, X2te, yte,
                   seed: int, epochs: int = 500, lr: float = 1e-2, wd: float = 0.0) -> dict[str, Any]:
    dev = torch.device("cpu")
    r = tr.train_supervised(arch, spec, X1tr, X2tr, ytr, (lr, wd), seed, epochs=epochs,
                            val_data=None, max_epochs=epochs, patience=0, device=dev)
    model = r["model"].eval()
    with torch.no_grad():
        eta = M.center_logits(model(torch.tensor(X1te, dtype=torch.float32),
                                    torch.tensor(X2te, dtype=torch.float32))).numpy()
    met = core.obs_metrics(eta, yte, int(spec["K"]))
    return {"arch": arch, "seed": seed, "first_train_loss": r["first_train_loss"],
            "final_train_loss": r["final_train_loss"], "test_nll": met["nll_mean_obs"],
            "test_accuracy": met["accuracy"], "params": int(M.param_count(model))}


def main() -> None:
    t0 = time.time(); checks: list[dict[str, Any]] = []
    def add(name: str, cond: bool, detail: Any = None) -> None:
        checks.append({"check": name, "passed": bool(cond), "detail": detail})
    dev = torch.device("cpu")
    # 1. Official MultiBench fusion forward parity with identical parameters.
    seed = 1234
    torch.manual_seed(seed); official_lrtf = off.LowRankTensorFusion([8, 8], 4, 2, flatten=True)
    torch.manual_seed(seed); adapter = M.LRTFAdapter(8, 4, 2, K=3)
    # Copy all official tensors (including list factors) into adapter.fusion explicitly.
    adapter.fusion.fusion_weights.data.copy_(official_lrtf.fusion_weights.data)
    adapter.fusion.fusion_bias.data.copy_(official_lrtf.fusion_bias.data)
    for i, f in enumerate(official_lrtf.factors):
        adapter.fusion.factors[i].data.copy_(f.data)
    z1 = torch.randn(7, 8); z2 = torch.randn(7, 8)
    with torch.no_grad():
        o1 = official_lrtf([z1, z2]); a1 = adapter.fusion([z1, z2]); a1_head = adapter(z1, z2)
    max_lrtf_parity = float(torch.max(torch.abs(o1 - a1)).item())
    add("official_LRTF_forward_parity_identical_parameters", max_lrtf_parity <= 1e-7,
        {"max_abs_diff": max_lrtf_parity, "output_shape": list(a1_head.shape),
         "official_factor_type": type(official_lrtf.factors[0]).__name__,
         "adapter_factor_type": type(adapter.fusion.factors[0]).__name__,
         "adapter_parameter_count": int(M.param_count(adapter))})
    torch.manual_seed(seed); official_mif = off.MultiplicativeInteractions2Modal([8, 8], 4, "matrix")
    torch.manual_seed(seed); mif_ad = M.MIFAdapter(8, 4, K=3)
    mif_ad.fusion.load_state_dict(official_mif.state_dict())
    with torch.no_grad():
        o2 = official_mif([z1, z2]); a2 = mif_ad.fusion([z1, z2]); a2_head = mif_ad(z1, z2)
    max_mif_parity = float(torch.max(torch.abs(o2 - a2)).item())
    add("official_MIF_forward_parity_identical_parameters", max_mif_parity <= 1e-7,
        {"max_abs_diff": max_mif_parity, "output_shape": list(a2_head.shape),
         "adapter_parameter_count": int(M.param_count(mif_ad))})
    # 2. Official EMAP arbitrary-logit parity and exact chunked parity against brute product.
    emap_path = c.stage() / "refs/EMAP_EMNLP2020/emap.py"
    spec_mod = importlib.util.spec_from_file_location("official_emap_a2s6b", emap_path)
    official_emap_mod = importlib.util.module_from_spec(spec_mod); spec_mod.loader.exec_module(official_emap_mod)
    rng = np.random.default_rng(20261223)
    L = rng.normal(size=(5, 5, 3))
    idx2 = {i: {j: L[i, j].copy() for j in range(5)} for i in range(5)}
    got = np.asarray(official_emap_mod.emap(idx2), dtype=np.float64)
    exp = L.mean(axis=1) + L.mean(axis=0) - L.mean(axis=(0, 1))
    max_emap_official = float(np.max(np.abs(got - exp)))
    add("official_EMAP_arbitrary_logit_formula_parity", max_emap_official <= 1e-12, {"max_abs_diff": max_emap_official})
    # Chunked nonlinear model EMAP vs brute exhaustive.
    spec_ctl = M.choose_architecture_spec(8, 3, h_add=8)
    model = M.build_model("CONCAT", spec_ctl, 7, dev).eval()
    N = 6; z1e = rng.normal(size=(N, 8)); z2e = rng.normal(size=(N, 8))
    z1r = rng.normal(size=(N, 8)); z2r = rng.normal(size=(N, 8))
    terms = core.chunked_emap_terms(model, z1e, z2e, z1r, z2r, 3, dev, max_pairs=7)
    with torch.no_grad():
        t1e = torch.tensor(z1e, dtype=torch.float32); t2e = torch.tensor(z2e, dtype=torch.float32)
        t1r = torch.tensor(z1r, dtype=torch.float32); t2r = torch.tensor(z2r, dtype=torch.float32)
        t1 = torch.stack([M.center_logits(model(t1e[i:i+1].repeat(N, 1), t2r)).mean(0) for i in range(N)])
        t2 = torch.stack([M.center_logits(model(t1r, t2e[i:i+1].repeat(N, 1))).mean(0) for i in range(N)])
        allpairs = M.center_logits(model(t1r.repeat_interleave(N, dim=0), t2r.repeat(N, 1))).reshape(N, N, 3)
        const = allpairs.mean(dim=(0, 1))
        brute = t1 + t2 - const[None, :]
    max_chunk = float(np.max(np.abs(terms["emap_obs"] - brute.numpy())))
    add("chunked_EMAP_exact_parity_against_brute_product", max_chunk <= 1e-6, {"max_abs_diff": max_chunk})
    # 3. Synthetic additive and XOR controls.
    n = 2000; d = 8; rng2 = np.random.default_rng(777)
    X1 = rng2.normal(size=(n, d)); X2 = rng2.normal(size=(n, d))
    logit_add = 2.4 * X1[:, 0] - 1.8 * X1[:, 1] + 1.8 * X2[:, 0] + 0.4 * X2[:, 1] * X2[:, 2]
    p_add = 1.0 / (1.0 + np.exp(-logit_add)); y_add = (rng2.uniform(size=n) < p_add).astype(np.int64)
    # deterministic XOR on signs of first coordinates (balanced)
    y_xor = ((X1[:, 0] > 0) ^ (X2[:, 0] > 0)).astype(np.int64)
    spec_syn = M.choose_architecture_spec(8, 2, h_add=12)
    split = 1500
    add_results = []
    for arch in ("ADD", "CONCAT"):
        r = _train_control(arch, spec_syn, X1[:split], X2[:split], y_add[:split], X1[split:], X2[split:], y_add[split:], 42, epochs=300, lr=3e-3, wd=1e-3)
        add_results.append(r)
    add("synthetic_additive_learned_by_ADD_and_CONCAT",
        all(r["test_accuracy"] >= 0.75 and r["test_nll"] < 0.55 for r in add_results), add_results)
    xor_results = []
    for arch in M.ARCHS:
        if arch in ("U1", "U2"):
            continue
        # Use three seeds for every fusion architecture to expose initialization sensitivity.
        for seed_i in (42, 1042, 2042):
            r = _train_control(arch, spec_syn, X1[:split], X2[:split], y_xor[:split], X1[split:], X2[split:], y_xor[split:], seed_i, epochs=800, lr=5e-3, wd=1e-4)
            xor_results.append(r)
    by_arch: dict[str, list[dict[str, Any]]] = {}
    for r in xor_results:
        by_arch.setdefault(r["arch"], []).append(r)
    add("synthetic_XOR_ADD_fails_interaction_architectures_learn",
        all(r["test_accuracy"] <= 0.70 for r in by_arch["ADD"])
        and all(max(r["test_accuracy"] for r in by_arch[a]) >= 0.90 for a in ("CONCAT", "LRTF", "MIF")),
        {a: {"acc_mean": float(np.mean([r["test_accuracy"] for r in rs])),
             "nll_mean": float(np.mean([r["test_nll"] for r in rs]))} for a, rs in by_arch.items()})
    add("synthetic_convergence_finite_decreasing",
        all(np.isfinite(r["final_train_loss"]) and r["final_train_loss"] < r["first_train_loss"] for r in add_results + xor_results),
        {"n_runs": len(add_results) + len(xor_results)})
    # 4. Training-only preprocessing leakage control.
    X1alt = X1.copy(); X2alt = X2.copy(); X1alt[split:] *= 100.0; X2alt[split:] += 50.0
    from acmmm.paper_a import a2s5_experiment as ex5
    Za1, _, Za2, _, _ = ex5._preprocess(X1[:split], X2[:split], X1[split:], X2[split:], 8, "raw_centered_pca")
    Zb1, _, Zb2, _, _ = ex5._preprocess(X1[:split], X2[:split], X1alt[split:], X2alt[split:], 8, "raw_centered_pca")
    max_train_leak_shift = float(max(np.max(np.abs(Za1 - Zb1)), np.max(np.abs(Za2 - Zb2))))
    add("preprocessing_train_features_invariant_to_eval_outliers", max_train_leak_shift == 0.0,
        {"max_abs_train_shift": max_train_leak_shift})
    # Split isolation from frozen splits
    splits = c.read_json(c.SOURCE_A2S5_STAGE / "prepared/splits_private_v1.json")
    split_ok = True; split_errs = []
    for task in c.DATASET_TASKS:
        for fold in splits["datasets"][task]["outer_folds"]:
            ev = set(fold["eval_groups"]); trg = set(fold["all_outer_train_groups"])
            if ev & trg:
                split_ok = False; split_errs.append(task)
    add("frozen_split_group_isolation", split_ok, split_errs)
    all_ok = all(x["passed"] for x in checks)
    receipt = {
        "schema_version": "paper_a_a2s6b_synthetic_controls_receipt_v1",
        "status": "A2S6B_SYNTHETIC_CONTROLS_PASSED" if all_ok else "A2S6B_SYNTHETIC_CONTROLS_FAILED",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "frozen_config_sha256": c.sha_file(c.config_path()),
        "checks_total": len(checks), "checks_passed": sum(1 for x in checks if x["passed"]),
        "all_checks_passed": all_ok, "checks": checks,
        "additive_results": add_results, "xor_results": xor_results,
        "xor_by_arch": {a: {"accuracy_mean": float(np.mean([r["test_accuracy"] for r in rs])),
                            "accuracy_sd": float(np.std([r["test_accuracy"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
                            "nll_mean": float(np.mean([r["test_nll"] for r in rs])),
                            "nll_sd": float(np.std([r["test_nll"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0}
                        for a, rs in by_arch.items()},
        "wall_s": float(time.time() - t0),
        "notes": "Synthetic controls use no real development outcomes; XOR/additive labels are synthetic. Official reference classes imported from the pinned vendored common_fusions source; factor-registration adaptation verified forward parity.",
    }
    out = c.PUBLIC_RECEIPT_DIR / "A2S6B_SYNTHETIC_CONTROLS_RECEIPT.json"
    c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "checks": checks, "receipt_sha256": c.sha_file(out)}, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
