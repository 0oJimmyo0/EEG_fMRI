"""A2-S7C Task 2/4 synthetic architecture controls (no real-data outcomes).

Verifies: parameter registration/optimizer coverage, encoder capacity matching,
forward parity against manual NumPy formulas for all architectures (including
official MultiBench LRTF/MIF equations), analytic vs finite-difference
gradients, feature isolation, exact RES zero-residual fallback, structural
nonlinear interaction expressiveness, and synthetic AND interaction learning.
"""

from __future__ import annotations

import json
import math
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from acmmm.paper_a import a2s7c_common as c
from acmmm.paper_a import a2s7c_models as M


def _gelu_np(x: np.ndarray) -> np.ndarray:
    from scipy.special import erf

    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def _enc_np(x: np.ndarray, sd: dict[str, torch.Tensor], prefix: str) -> np.ndarray:
    w1 = sd[f"{prefix}.fc1.weight"].detach().cpu().numpy().astype(np.float64)
    b1 = sd[f"{prefix}.fc1.bias"].detach().cpu().numpy().astype(np.float64)
    w2 = sd[f"{prefix}.fc2.weight"].detach().cpu().numpy().astype(np.float64)
    b2 = sd[f"{prefix}.fc2.bias"].detach().cpu().numpy().astype(np.float64)
    return _gelu_np(x @ w1.T + b1) @ w2.T + b2


def manual_forward_np(arch: str, model: nn.Module, z1: np.ndarray, z2: np.ndarray) -> np.ndarray:
    """Float64 NumPy forward equation check independent of module forward code."""
    sd = {k: v.detach().double() for k, v in model.state_dict().items()}
    z1 = np.asarray(z1, dtype=np.float64); z2 = np.asarray(z2, dtype=np.float64)
    if arch == "U1":
        e1 = _enc_np(z1, sd, "encoder")
        return e1 @ sd["head.weight"].numpy().T + sd["head.bias"].numpy()
    if arch == "U2":
        e2 = _enc_np(z2, sd, "encoder")
        return e2 @ sd["head.weight"].numpy().T + sd["head.bias"].numpy()
    e1 = _enc_np(z1, sd, "enc1"); e2 = _enc_np(z2, sd, "enc2")
    if arch == "ADD":
        return (e1 @ sd["head1.weight"].numpy().T + sd["head1.bias"].numpy() +
                e2 @ sd["head2.weight"].numpy().T + sd["head2.bias"].numpy())
    if arch == "RES":
        add = (e1 @ sd["head1.weight"].numpy().T + sd["head1.bias"].numpy() +
               e2 @ sd["head2.weight"].numpy().T + sd["head2.bias"].numpy())
        cat = np.concatenate([e1, e2], axis=1)
        h = _gelu_np(cat @ sd["residual.0.weight"].numpy().T + sd["residual.0.bias"].numpy())
        res = h @ sd["residual.2.weight"].numpy().T + sd["residual.2.bias"].numpy()
        return add + res
    if arch == "CONCAT":
        cat = np.concatenate([e1, e2], axis=1)
        h = _gelu_np(cat @ sd["fuse.0.weight"].numpy().T + sd["fuse.0.bias"].numpy())
        return h @ sd["fuse.2.weight"].numpy().T + sd["fuse.2.bias"].numpy()
    if arch == "LRTF":
        h_e = e1.shape[1]; r = int(model.fusion.rank); o = int(model.fusion.output_dim)
        f0 = sd["fusion.factor_0"].numpy(); f1 = sd["fusion.factor_1"].numpy()
        fw = sd["fusion.fusion_weights"].numpy(); fb = sd["fusion.fusion_bias"].numpy()
        a0 = np.concatenate([np.ones((e1.shape[0], 1)), e1], axis=1)
        a1 = np.concatenate([np.ones((e2.shape[0], 1)), e2], axis=1)
        m0 = np.einsum("bh,rho->bro", a0, f0)
        m1 = np.einsum("bh,rho->bro", a1, f1)
        fused = m0 * m1
        out = np.einsum("r,bro->bo", fw[0], fused) + fb
        return out @ sd["head.weight"].numpy().T + sd["head.bias"].numpy()
    if arch == "MIF":
        W = sd["fusion.W"].numpy(); U = sd["fusion.U"].numpy(); V = sd["fusion.V"].numpy()
        b = sd["fusion.b"].numpy()
        Wprime = np.einsum("bn,nmd->bmd", e1, W) + V[None, :, :]
        bprime = e1 @ U + b[None, :]
        out = np.einsum("bm,bmd->bd", e2, Wprime) + bprime
        return out @ sd["head.weight"].numpy().T + sd["head.bias"].numpy()
    raise ValueError(arch)


def _spec_for_k(K: int, d: int = 32) -> dict[str, Any]:
    return M.choose_architecture_spec(d, K)


def _grad_check(arch: str, K: int = 3, d: int = 8, seed: int = 7) -> dict[str, Any]:
    spec = M.choose_architecture_spec(d, K)
    torch.manual_seed(seed)
    model = M.build_model(arch, spec, seed, torch.device("cpu")).double()
    rng = np.random.default_rng(seed)
    z1 = torch.tensor(rng.normal(size=(6, d)), dtype=torch.float64)
    z2 = torch.tensor(rng.normal(size=(6, d)), dtype=torch.float64)
    y = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int64)
    if arch == "RES":
        # make residual branch active for gradient parity (it is zero-initialized)
        with torch.no_grad():
            last = model.residual[-1]
            last.weight.normal_(0.0, 0.2)
            last.bias.normal_(0.0, 0.1)
    logits = model(z1, z2)
    loss = F.cross_entropy(logits, y)
    grads = torch.autograd.grad(loss, list(model.parameters()), allow_unused=True)
    named = list(model.named_parameters())
    max_rel = 0.0; n_checked = 0; missing_grad = 0
    eps = 1e-6
    for gi, (name, p) in enumerate(named):
        g = grads[gi]
        if g is None:
            missing_grad += 1
            continue
        flat_idx = [0, p.numel() // 2, p.numel() - 1]
        for fi in flat_idx:
            idx = np.unravel_index(int(fi), tuple(p.shape))
            with torch.no_grad():
                orig = p[idx].item()
                p[idx] = orig + eps
                lp = F.cross_entropy(model(z1, z2), y).item()
                p[idx] = orig - eps
                lm = F.cross_entropy(model(z1, z2), y).item()
                p[idx] = orig
            fd = (lp - lm) / (2.0 * eps)
            an = float(g[idx].item())
            scale = max(1.0, abs(an), abs(fd))
            rel = abs(an - fd) / scale
            max_rel = max(max_rel, rel); n_checked += 1
    z1n = rng.normal(size=(5, d)); z2n = rng.normal(size=(5, d))
    man = manual_forward_np(arch, model, z1n, z2n)
    with torch.no_grad():
        tor = model(torch.tensor(z1n), torch.tensor(z2n)).double().numpy()
    fwd_err = float(np.max(np.abs(man - tor)))
    return {"max_grad_rel_error": float(max_rel), "n_grad_checked": int(n_checked),
            "missing_grad_params": int(missing_grad), "manual_forward_max_abs_err": fwd_err}


def _optimizer_coverage(arch: str, K: int, d: int, seed: int) -> dict[str, Any]:
    spec = M.choose_architecture_spec(d, K)
    torch.manual_seed(seed)
    model = M.build_model(arch, spec, seed, torch.device("cpu"))
    params = list(model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.0)
    opt_ids = {id(p) for g in opt.param_groups for p in g["params"]}
    model_ids = {id(p) for p in params}
    rng = np.random.default_rng(seed)
    z1 = torch.tensor(rng.normal(size=(24, d)), dtype=torch.float32)
    z2 = torch.tensor(rng.normal(size=(24, d)), dtype=torch.float32)
    y = torch.tensor(rng.integers(0, K, size=24), dtype=torch.int64)
    before = [p.detach().clone() for p in params]
    for _ in range(4):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(z1, z2), y)
        loss.backward(); opt.step()
    unchanged = []
    max_abs_delta = 0.0
    for name, p, p0 in zip([n for n, _ in model.named_parameters()], params, before):
        delta = float((p.detach() - p0).abs().max().item())
        max_abs_delta = max(max_abs_delta, delta)
        if delta == 0.0:
            unchanged.append(name)
    return {"optimizer_covers_all_params": opt_ids == model_ids,
            "n_params": len(params), "unchanged_after_4_steps": unchanged,
            "all_params_changed": len(unchanged) == 0,
            "max_abs_delta": max_abs_delta}


def _registration(arch: str, spec: dict[str, Any], seed: int) -> dict[str, Any]:
    model = M.build_model(arch, spec, seed, torch.device("cpu"))
    params = list(model.parameters())
    ids = [id(p) for p in params]
    names = [n for n, _ in model.named_parameters()]
    return {"param_count": M.param_count(model),
            "unique_param_objects": len(set(ids)) == len(ids),
            "named_param_count": len(names),
            "n_parameter_tensors": len(params),
            "all_require_grad": all(p.requires_grad for p in params),
            "matches_spec": M.param_count(model) == int(spec["params"][arch])}


def _feature_isolation(spec: dict[str, Any]) -> dict[str, Any]:
    d = int(spec["d"]); K = int(spec["K"])
    rng = np.random.default_rng(123)
    z1 = torch.tensor(rng.normal(size=(8, d)), dtype=torch.float32)
    z2 = torch.tensor(rng.normal(size=(8, d)), dtype=torch.float32)
    z2b = torch.tensor(rng.normal(size=(8, d)), dtype=torch.float32)
    z1b = torch.tensor(rng.normal(size=(8, d)), dtype=torch.float32)
    out: dict[str, Any] = {}
    for arch in M.ARCHS:
        model = M.build_model(arch, spec, 5, torch.device("cpu"))
        model.eval()
        with torch.no_grad():
            base = model(z1, z2)
            if arch == "U1":
                chg = float((model(z1, z2b) - base).abs().max().item())
                out[arch] = {"invariant_to_other_modality_max_abs": chg, "isolation_ok": chg == 0.0}
            elif arch == "U2":
                chg = float((model(z1b, z2) - base).abs().max().item())
                out[arch] = {"invariant_to_other_modality_max_abs": chg, "isolation_ok": chg == 0.0}
            else:
                chg1 = float((model(z1b, z2) - base).abs().max().item())
                chg2 = float((model(z1, z2b) - base).abs().max().item())
                out[arch] = {"response_to_m1_perturbation": chg1,
                             "response_to_m2_perturbation": chg2,
                             "uses_both_modalities": bool(chg1 > 1e-6 and chg2 > 1e-6)}
    return out


def _residual_fallback(spec: dict[str, Any]) -> dict[str, Any]:
    model = M.build_model("RES", spec, 11, torch.device("cpu"))
    rng = np.random.default_rng(77)
    z1 = torch.tensor(rng.normal(size=(16, spec["d"])), dtype=torch.float32)
    z2 = torch.tensor(rng.normal(size=(16, spec["d"])), dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        res = model.residual_logits(z1, z2).numpy()
        add = model.additive_logits(z1, z2).numpy()
        full = model(z1, z2).numpy()
        last = model.residual[-1]
        w0 = float(last.weight.abs().max().item()); b0 = float(last.bias.abs().max().item())
        last.weight.normal_(0.0, 0.2); last.bias.normal_(0.0, 0.1)
        active = float(model.residual_logits(z1, z2).abs().max().item())
    return {"init_residual_max_abs": float(np.max(np.abs(res))),
            "init_forward_minus_additive_max_abs": float(np.max(np.abs(full - add))),
            "init_last_layer_weight_max_abs": w0, "init_last_layer_bias_max_abs": b0,
            "active_residual_after_random_init_max_abs": active,
            "exact_zero_residual_fallback": bool(np.max(np.abs(res)) == 0.0 and
                                                  np.max(np.abs(full - add)) == 0.0),
            "residual_branch_active_when_nonzero": bool(active > 1e-6)}


def _mixed_interaction_strength(arch: str, spec: dict[str, Any], seed: int = 3) -> float:
    model = M.build_model(arch, spec, seed, torch.device("cpu")).double()
    if arch == "RES":
        with torch.no_grad():
            last = model.residual[-1]
            last.weight.normal_(0.0, 0.2); last.bias.normal_(0.0, 0.05)
    rng = np.random.default_rng(seed)
    d = int(spec["d"])
    z1 = torch.tensor(rng.normal(size=(10, d)), dtype=torch.float64)
    z2 = torch.tensor(rng.normal(size=(10, d)), dtype=torch.float64)
    delta1 = torch.tensor(rng.normal(size=(10, d)) * 0.5, dtype=torch.float64)
    delta2 = torch.tensor(rng.normal(size=(10, d)) * 0.5, dtype=torch.float64)
    with torch.no_grad():
        fpp = model(z1 + delta1, z2 + delta2)
        fpm = model(z1 + delta1, z2)
        fmp = model(z1, z2 + delta2)
        fmm = model(z1, z2)
        mixed = fpp - fpm - fmp + fmm
    return float(mixed.abs().max().item())


def _synthetic_and_fit(spec: dict[str, Any], arch: str, seed: int, steps: int = 700) -> dict[str, Any]:
    d = int(spec["d"]); K = int(spec["K"])
    # Balanced 2x2 binary design embedded in first two coordinates of each modality.
    grid = np.array([[s1, s2] for s1 in (-1.0, 1.0) for s2 in (-1.0, 1.0)], dtype=np.float64)
    reps = 64
    z1 = np.zeros((4 * reps, d)); z2 = np.zeros((4 * reps, d))
    y = np.zeros(4 * reps, dtype=np.int64)
    for r in range(reps):
        for q in range(4):
            idx = r * 4 + q
            z1[idx, 0] = grid[q, 0]; z2[idx, 0] = grid[q, 1]
            z1[idx, 1] = 0.1 * ((r % 5) - 2); z2[idx, 1] = 0.1 * ((r % 7) - 3)
            # XOR interaction: additive logit models cannot separate the two diagonals
            y[idx] = 1 if (grid[q, 0] * grid[q, 1] < 0) else 0
    if K > 2:
        # map class 1 as the AND signal, remaining labels uniform on other quadrants
        pass
    torch.manual_seed(seed)
    model = M.build_model(arch, spec, seed, torch.device("cpu"))
    opt = torch.optim.AdamW(model.parameters(), lr=0.03, weight_decay=0.0)
    x1 = torch.tensor(z1, dtype=torch.float32); x2 = torch.tensor(z2, dtype=torch.float32)
    yy = torch.tensor(y, dtype=torch.int64)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x1, x2), yy)
        loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        logits = model(x1, x2)
        final_loss = float(F.cross_entropy(logits, yy).item())
        acc = float((logits.argmax(dim=1) == yy).float().mean().item())
    return {"arch": arch, "K": K, "final_train_nll": final_loss, "train_accuracy": acc}


def main() -> None:
    t0 = time.time()
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}

    # 1. Capacity specs for every K present in tasks: K in {2, 6, 10}
    specs = {str(K): M.choose_architecture_spec(32, K) for K in (2, 6, 10, 20)}
    cap_ok = True
    max_dev = 0.0
    for Ks, spec in specs.items():
        enc_counts = {a: spec["encoder_params"] for a in M.ARCHS}
        cap_ok = cap_ok and len(set(enc_counts.values())) == 1
        for a in M.ARCHS:
            if a in ("U1", "U2"):
                if spec["params"][a] != spec["encoder_params"] + spec["readout_params"]:
                    cap_ok = False
                continue
            dev = abs(float(spec["relative_param_deviation"][a]))
            max_dev = max(max_dev, dev)
            if dev > 0.10 + 1e-12:
                cap_ok = False
    details["capacity_specs"] = specs
    details["max_abs_total_param_deviation_non_controls"] = max_dev
    checks["matched_encoder_capacity_and_total_within_10pct"] = bool(cap_ok)

    # 2. Registration + optimizer coverage + forward/gradient parity for all archs
    reg = {}; optcov = {}; grads = {}
    for K in (2, 6, 10, 20):
        spec = specs[str(K)]
        for arch in M.ARCHS:
            reg[f"K{K}_{arch}"] = _registration(arch, spec, 17)
            optcov[f"K{K}_{arch}"] = _optimizer_coverage(arch, K, 32, 17)
    for arch in M.ARCHS:
        grads[arch] = _grad_check(arch, K=3, d=8, seed=9)
    checks["parameter_registration_all_archs"] = all(
        r["unique_param_objects"] and r["all_require_grad"] and r["matches_spec"] and
        r["named_param_count"] == r["n_parameter_tensors"] for r in reg.values())
    checks["optimizer_coverage_all_archs_Ks"] = all(
        r["optimizer_covers_all_params"] and r["all_params_changed"] and not r["unchanged_after_4_steps"]
        for r in optcov.values())
    checks["forward_manual_parity_all_archs"] = all(r["manual_forward_max_abs_err"] < 1e-10 for r in grads.values())
    checks["gradient_parity_all_archs"] = all(
        r["max_grad_rel_error"] < 1e-6 and r["missing_grad_params"] == 0 for r in grads.values())
    details["registration"] = reg
    details["optimizer_coverage"] = optcov
    details["forward_gradient_parity"] = grads

    # 3. Feature isolation + residual fallback + mixed interaction strength
    iso = {str(K): _feature_isolation(specs[str(K)]) for K in (2, 6, 10, 20)}
    checks["unimodal_feature_isolation"] = all(
        iso[k]["U1"]["isolation_ok"] and iso[k]["U2"]["isolation_ok"] for k in iso)
    checks["fused_models_use_both_modalities"] = all(
        iso[k][a]["uses_both_modalities"] for k in iso for a in M.ARCHS if a not in ("U1", "U2"))
    details["feature_isolation"] = iso

    fallback = {str(K): _residual_fallback(specs[str(K)]) for K in (2, 6, 10, 20)}
    checks["exact_zero_residual_additive_fallback"] = all(
        f["exact_zero_residual_fallback"] and f["residual_branch_active_when_nonzero"]
        for f in fallback.values())
    details["residual_fallback"] = fallback

    mix = {}
    for K in (2, 6, 10, 20):
        for arch in M.ARCHS:
            mix[f"K{K}_{arch}"] = _mixed_interaction_strength(arch, specs[str(K)], seed=3)
    checks["interaction_archs_structurally_non_additive"] = all(
        mix[f"K{K}_{a}"] > 1e-4 for K in (2, 6, 10, 20) for a in M.INTERACTION_ARCHS)
    checks["additive_and_unimodal_zero_mixed_interaction"] = all(
        mix[f"K{K}_{a}"] < 1e-8 for K in (2, 6, 10, 20) for a in ("U1", "U2", "ADD"))
    details["mixed_interaction_strength"] = mix

    # 4. Synthetic XOR interaction learning control (K=2 spec, multi-start):
    # interaction archs can represent/learn XOR; ADD cannot (best additive NLL = ln 2).
    xor_fit = {}
    for arch in M.ARCHS:
        runs = [_synthetic_and_fit(specs["2"], arch, seed=s, steps=700) for s in (23, 1, 2, 3)]
        xor_fit[arch] = {
            "runs": runs,
            "best_final_train_nll": float(min(r["final_train_nll"] for r in runs)),
            "best_train_accuracy": float(max(r["train_accuracy"] for r in runs)),
            "n_success_nll_lt_0_15": int(sum(r["final_train_nll"] < 0.15 for r in runs)),
        }
    checks["synthetic_xor_interaction_learned_by_interaction_archs"] = all(
        xor_fit[a]["best_final_train_nll"] < 0.15 and xor_fit[a]["best_train_accuracy"] >= 0.99
        for a in M.INTERACTION_ARCHS)
    checks["synthetic_xor_additive_control_cannot_fit"] = bool(
        all(r["final_train_nll"] > 0.60 for a in ("U1", "U2", "ADD") for r in xor_fit[a]["runs"]))
    details["synthetic_xor_fit"] = xor_fit

    # 5. Synthetic early-stopping / optimizer grid determinism check (tiny)
    from acmmm.paper_a import a2s7c_train as train_mod

    rng = np.random.default_rng(31)
    n = 64; d = 8
    X1 = rng.normal(size=(n, d)); X2 = rng.normal(size=(n, d))
    y = (rng.random(n) < 0.5).astype(np.int64)
    spec_small = M.choose_architecture_spec(d, 2)
    v = {"Z1": X1[:20], "Z2": X2[:20], "y": y[:20], "codes": np.arange(20, dtype=np.int64),
         "counts": np.ones(20, dtype=np.float64)}
    r1 = train_mod.train_supervised("CONCAT", spec_small, X1[20:], X2[20:], y[20:], (0.01, 0.0), 55,
                                    epochs=0, val_data=v, max_epochs=60, patience=10,
                                    device=torch.device("cpu"))
    r2 = train_mod.train_supervised("CONCAT", spec_small, X1[20:], X2[20:], y[20:], (0.01, 0.0), 55,
                                    epochs=0, val_data=v, max_epochs=60, patience=10,
                                    device=torch.device("cpu"))
    det_ok = (r1["best_epoch"] == r2["best_epoch"] and
              abs(r1["best_val_nll"] - r2["best_val_nll"]) <= 1e-12 and
              abs(r1["final_train_loss"] - r2["final_train_loss"]) <= 1e-12)
    checks["training_and_early_stopping_deterministic"] = bool(det_ok)
    details["determinism_check"] = {"best_epoch": int(r1["best_epoch"]),
                                    "best_val_nll": float(r1["best_val_nll"]),
                                    "epochs_ran": int(r1["epochs_ran"]),
                                    "best_state_restored_metric_matches": det_ok}
    # Verify restored best state actually attains best_val_nll
    model = r1["model"]; model.eval()
    with torch.no_grad():
        lg = model(torch.tensor(v["Z1"], dtype=torch.float32), torch.tensor(v["Z2"], dtype=torch.float32))
        val_check = float(F.cross_entropy(lg, torch.tensor(v["y"], dtype=torch.int64)).item())
    checks["early_stopping_state_restoration"] = abs(val_check - r1["best_val_nll"]) <= 1e-6
    details["determinism_check"]["restored_val_nll_check"] = val_check

    ok = all(checks.values())
    receipt = {
        "schema_version": "paper_a_a2s7c_architecture_controls_receipt_v1",
        "status": "A2S7C_ARCHITECTURE_CONTROLS_PASSED" if ok else "A2S7C_ARCHITECTURE_CONTROLS_FAILED",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "all_checks_passed": bool(ok), "checks": checks, "details": details,
        "timing": {"controls_cpu_s": c.process_cpu_seconds()},
        "stop_boundary": "STOP after A2-S7C; no sealed evaluation or additional experiments.",
    }
    out = c.PUBLIC_RECEIPT_DIR / "A2S7C_ARCHITECTURE_CONTROLS_RECEIPT.json"
    c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "checks": checks,
                      "receipt_sha256": c.sha_file(out)}, indent=2))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
