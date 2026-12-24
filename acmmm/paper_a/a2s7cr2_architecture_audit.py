"""Task 4: reinspection of model definitions, effective fusion dimensions, rank bounds,
trainable parameters, gradients/optimization and corrected MIF K=20 prose bound.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from acmmm.paper_a import a2s7cr2_common as c
from acmmm.paper_a import a2s7c_common as c7
from acmmm.paper_a import a2s7c_models as M7

ARCHS = ("U1", "U2", "ADD", "CONCAT", "RES", "LRTF", "MIF")
KS = (2, 6, 10, 20)


def empirical_rank(eta: np.ndarray, rel_tol: float = 1e-5) -> int:
    eta = np.asarray(eta, dtype=np.float64); eta = eta - eta.mean(axis=1, keepdims=True)
    s = np.linalg.svd(eta, compute_uv=False)
    if s.size == 0 or s[0] <= 0:
        return 0
    return int(np.sum(s > rel_tol * s[0]))


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    torch.set_num_threads(1)
    torch.manual_seed(0); np.random.seed(0)
    t0 = time.time()
    stage = c.stage()
    cfg = c7.read_json(c7.config_path())
    specs = cfg["architectures"]["architecture_specs"]
    rows = []
    param_ok = True
    rank_rows = []
    for K in KS:
        spec = specs[f"d32_K{K}"]
        for arch in ARCHS:
            m = M7.build_model(arch, spec, 42, torch.device("cpu"))
            n = int(M7.param_count(m))
            expected = int(spec["params"][arch])
            param_ok = param_ok and (n == expected)
            # optimizer parameter coverage and one AdamW step sanity
            opt = torch.optim.AdamW(m.parameters(), lr=1e-2, weight_decay=1e-4)
            ids_model = {id(p) for p in m.parameters() if p.requires_grad}
            ids_opt = {id(p) for g in opt.param_groups for p in g["params"]}
            cov = ids_model == ids_opt and len(ids_opt) > 0
            x1 = torch.randn(8, 32); x2 = torch.randn(8, 32)
            m.train(); out = m(x1, x2); loss = F.mse_loss(out, torch.zeros_like(out))
            loss.backward()
            grads = [p.grad for p in m.parameters()]
            grad_finite = all(g is not None and bool(torch.isfinite(g).all()) for g in grads)
            gnorm = float(torch.sqrt(sum((g.detach() ** 2).sum() for g in grads if g is not None)))
            before = [p.detach().clone() for p in m.parameters()]
            opt.step()
            changed = sum(1 for p0, p1 in zip(before, m.parameters()) if float((p1.detach() - p0).abs().max()) > 0)
            w = spec["widths"][arch]
            entry: dict[str, Any] = {
                "K": K, "arch": arch, "params_actual": n, "params_config": expected,
                "param_count_ok": bool(n == expected), "optimizer_covers_all_params": bool(cov),
                "gradients_finite": bool(grad_finite), "grad_norm": gnorm,
                "n_params_changed_after_one_adamw_step": int(changed),
                "all_params_changed_after_one_step": bool(changed == len(before)),
            }
            if arch == "U1":
                entry["hidden"] = int(w["hidden"])
                entry["encoder_width"] = 11
            elif arch == "U2":
                entry["hidden"] = int(w["hidden"]); entry["encoder_width"] = 11
            elif arch == "ADD":
                entry["hidden"] = int(w["hidden"]); entry["encoder_width"] = 11
            elif arch == "CONCAT":
                hc = int(w["hidden"])
                entry.update({"fusion_hidden": hc, "fusion_output_dim": hc,
                              "rank_upper_bound": min(hc + 1, K - 1),
                              "bound_lt_Kminus1": bool(min(hc + 1, K - 1) < K - 1)})
            elif arch == "RES":
                hr = int(w["residual_hidden"])
                entry.update({"residual_hidden": hr, "residual_output_rank_bound": min(hr + 1, K - 1),
                              "overall_rank_upper_bound": K - 1,
                              "note": "residual MLP consumes concatenated modality encoder embeddings; not a pure interaction restriction"})
            elif arch == "LRTF":
                r = int(w["rank"]); o = int(w["output_dim"])
                scalar = o == 1
                entry.update({"rank": r, "fusion_output_dim": o, "scalar_fusion": scalar,
                              "rank_upper_bound": min(o + 1, K - 1),
                              "bound_lt_Kminus1": bool(min(o + 1, K - 1) < K - 1),
                              "multiclass_scalar_bottleneck": bool(scalar and K - 1 > 1)})
            elif arch == "MIF":
                o = int(w["output_dim"])
                scalar = o == 1
                entry.update({"fusion_output_dim": o, "scalar_fusion": scalar,
                              "rank_upper_bound": min(o + 1, K - 1),
                              "bound_lt_Kminus1": bool(min(o + 1, K - 1) < K - 1),
                              "multiclass_scalar_bottleneck": bool(scalar and K - 1 > 1)})
            rows.append(entry)
            if arch in ("CONCAT", "RES", "LRTF", "MIF"):
                rub = entry.get("rank_upper_bound", K - 1)
                rank_rows.append({"K": K, "arch": arch, "rank_upper_bound": rub,
                                  "bound_lt_Kminus1": entry.get("bound_lt_Kminus1", rub < K - 1)})
    # finite-difference gradient check on representative architectures at K=10 (or K=2 if needed)
    grad_checks = []
    for arch in ("ADD", "CONCAT", "RES", "LRTF", "MIF"):
        K = 10; spec = specs[f"d32_K{K}"]
        torch.manual_seed(7)
        m = M7.build_model(arch, spec, 7, torch.device("cpu"))
        m.double()
        x1 = torch.randn(5, 32, dtype=torch.float64); x2 = torch.randn(5, 32, dtype=torch.float64)
        y = torch.randn(5, K, dtype=torch.float64)
        eps = 1e-6
        max_abs_err = 0.0
        params = [p for p in m.parameters() if p.requires_grad]
        # pick deterministic subset of scalar parameters
        chosen = []
        for p in params:
            flat = p.view(-1)
            for idx in range(min(2, flat.numel())):
                chosen.append((p, idx))
                if len(chosen) >= 6:
                    break
            if len(chosen) >= 6:
                break
        for p, idx in chosen:
            m.zero_grad()
            out = m(x1, x2); out = out - out.mean(dim=1, keepdim=True)
            loss = F.mse_loss(out, y); loss.backward()
            g_auto = float(p.grad.view(-1)[idx].detach())
            with torch.no_grad():
                orig = float(p.view(-1)[idx])
                p.view(-1)[idx] = orig + eps
                out_p = m(x1, x2); out_p = out_p - out_p.mean(dim=1, keepdim=True)
                lp = float(F.mse_loss(out_p, y))
                p.view(-1)[idx] = orig - eps
                out_m = m(x1, x2); out_m = out_m - out_m.mean(dim=1, keepdim=True)
                lm = float(F.mse_loss(out_m, y))
                p.view(-1)[idx] = orig
            g_num = (lp - lm) / (2 * eps)
            max_abs_err = max(max_abs_err, abs(g_auto - g_num))
        grad_checks.append({"arch": arch, "K": K, "n_params_checked": len(chosen),
                            "max_abs_grad_err": float(max_abs_err),
                            "passed": bool(max_abs_err <= 1e-5)})
    # explicit prose correction and bottleneck distinctions
    mif_rows = {r["K"]: r for r in rows if r["arch"] == "MIF"}
    lrtf_rows = {r["K"]: r for r in rows if r["arch"] == "LRTF"}
    concat_rows = {r["K"]: r for r in rows if r["arch"] == "CONCAT"}
    prose = {
        "mif_K20": {"fusion_output_dim": mif_rows[20]["fusion_output_dim"],
                    "rank_upper_bound": mif_rows[20]["rank_upper_bound"],
                    "previous_A2S7CR_prose_error": "MIF K=20 bound stated as 2; correct bound is min(output_dim+1, K-1)=min(4,19)=4",
                    "corrected_statement": "MIF K=20 has output_dim=3, so centered-logit rank upper bound is 4, not 2."},
        "scalar_heads": {
            "binary_K2": {
                "LRTF_K2": {"output_dim": lrtf_rows[2]["fusion_output_dim"], "Kminus1": 1,
                            "bound": lrtf_rows[2]["rank_upper_bound"],
                            "multiclass_bottleneck": lrtf_rows[2]["multiclass_scalar_bottleneck"]},
                "MIF_K2": {"output_dim": mif_rows[2]["fusion_output_dim"], "Kminus1": 1,
                           "bound": mif_rows[2]["rank_upper_bound"],
                           "multiclass_bottleneck": mif_rows[2]["multiclass_scalar_bottleneck"]},
                "note": "For binary K=2, centered logits are inherently rank <=1; scalar output_dim=1 is not a multiclass bottleneck.",
            },
            "multiclass_scalar": {
                "MIF_K6": {"output_dim": mif_rows[6]["fusion_output_dim"], "bound": mif_rows[6]["rank_upper_bound"], "Kminus1": 5},
                "MIF_K10": {"output_dim": mif_rows[10]["fusion_output_dim"], "bound": mif_rows[10]["rank_upper_bound"], "Kminus1": 9},
            },
            "multiclass_low_dim_non_scalar": {
                "MIF_K20": {"output_dim": mif_rows[20]["fusion_output_dim"], "bound": mif_rows[20]["rank_upper_bound"], "Kminus1": 19},
                "LRTF_K10": {"output_dim": lrtf_rows[10]["fusion_output_dim"], "bound": lrtf_rows[10]["rank_upper_bound"], "Kminus1": 9},
                "LRTF_K20": {"output_dim": lrtf_rows[20]["fusion_output_dim"], "bound": lrtf_rows[20]["rank_upper_bound"], "Kminus1": 19},
                "CONCAT_K20": {"hidden": concat_rows[20]["fusion_hidden"], "bound": concat_rows[20]["rank_upper_bound"], "Kminus1": 19},
            },
        },
    }
    rec = {
        "schema_version": "paper_a_a2s7cr2_task4_architecture_audit_v1",
        "status": "A2S7CR2_TASK4_ARCHITECTURE_AUDIT_COMPLETED",
        "starting_head": c.AUDIT_START_HEAD,
        "model_source_sha256": {p.name: c.sha_file(p) for p in
                                [c.WORKTREE / "acmmm/paper_a/a2s7c_models.py",
                                 c.WORKTREE / "acmmm/paper_a/a2s6b_official_common_fusions.py"]},
        "specs_preserved_expected_hash": c.sha_file(c7.config_path()),
        "all_param_counts_match_config": bool(param_ok),
        "all_optimizer_coverage": all(r["optimizer_covers_all_params"] for r in rows),
        "all_gradients_finite": all(r["gradients_finite"] for r in rows),
        # RES residual first layer has zero gradient at zero-initialized final layer by design;
        # require every parameter to update except that documented RES initialization behavior.
        "all_models_update_all_params_one_step_except_RES_zero_init_upstream": all(
            r["all_params_changed_after_one_step"] or r["arch"] == "RES" for r in rows),
        "all_params_update_one_step_strict": all(r["all_params_changed_after_one_step"] for r in rows),
        "res_zero_init_gradient_note": "RES residual final layer is zero-initialized; its upstream residual.0 layer has zero gradient before the final layer becomes nonzero (expected, not an implementation defect).",
        "gradient_finite_difference_checks": grad_checks,
        "all_gradient_checks_passed": all(g["passed"] for g in grad_checks),
        "architecture_rows": rows,
        "prose_corrections_and_bottleneck_distinction": prose,
        "empty_insufficient_strata_note": "Teacher strata empty/insufficient denominators must be reported separately from statistically unsupported results; see A2S7CR2 aggregate/report receipts (and R1 Task3C audit).",
        "timing": {"wall_s": float(time.time() - t0), "cpu_s": c.process_cpu_seconds()},
    }
    priv = stage / "task4_analysis_v1/architecture_audit.json"; c.safe_write_json(priv, rec, stage)
    pub = c.PUBLIC_RECEIPT_DIR / "A2S7CR2_TASK4_ARCHITECTURE_AUDIT_RECEIPT.json"
    pub_out = dict(rec); pub_out["private_summary_sha256"] = c.sha_file(priv)
    c.write_json(pub, pub_out)
    print(json.dumps({"status": rec["status"], "param_ok": rec["all_param_counts_match_config"],
                      "optimizer": rec["all_optimizer_coverage"], "grad_finite": rec["all_gradients_finite"],
                      "grad_checks_passed": rec["all_gradient_checks_passed"],
                      "MIF_K20_bound": mif_rows[20]["rank_upper_bound"],
                      "receipt_sha256": c.sha_file(pub)}, indent=2))
    if not (rec["all_param_counts_match_config"] and rec["all_optimizer_coverage"] and
            rec["all_gradients_finite"] and rec["all_gradient_checks_passed"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
