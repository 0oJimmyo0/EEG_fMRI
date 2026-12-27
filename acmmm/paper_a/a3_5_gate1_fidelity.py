"""A3-5 Gate 1: MSCR source, fidelity and parity qualification.

Executes the pinned official MSCR class (loaded read-only from the private
reference clone with dependency stubs, no package installation) against the
independently written A3-5 core on synthetic fixtures.

Checks:
  - source pin / transfer size / license audit
  - exact per-sample JSD parity
  - exact loss parity (gate on/off, hyperparameters, weights)
  - exact permutation-average operator parity vs official shuffle structure
  - gradient parity & routing (FSR updates only fusion; task trains all;
    detach necessity; finite-difference check)
  - AdamW optimizer-step parity over multiple steps
  - zero-penalty / inactive-epoch parity with Vanilla matched supervision
  - inference behavior (joint logits only, eval/train identical, deterministic)
  - activation interval endpoint semantics vs official `_fsr_is_active`
  - component-only semantics (dom-only, syn-only, zero)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import types
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RECEIPTS = os.path.join(WORKTREE, "acmmm/paper_a/receipts")
if os.path.join(WORKTREE, "acmmm/paper_a") not in sys.path:
    sys.path.insert(0, os.path.join(WORKTREE, "acmmm/paper_a"))
from a3_5_mscr_core import (  # noqa: E402
    MSCRConfig, build_mscr_model, js_divergence, mscr_terms_from_logits,
    mscr_terms_permuted, is_fsr_active,
)

DATA_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
REF_ROOT = os.path.join(DATA_ROOT, "paper_a-a3_5/refs")
OFFICIAL_DIR = os.path.join(REF_ROOT, "MSCR_official")
OFFICIAL_PIN = "bba18bae0090819062a30e8b9517f2a141ca41f5"
PAPER_PDF = os.path.join(REF_ROOT, "mscr_2610.24395v2.pdf")
PAPER_TXT = os.path.join(REF_ROOT, "mscr_2610.24395v2.txt")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def apparent_bytes(path: str) -> int:
    total = 0
    for dp, dns, fns in os.walk(path):
        dns[:] = [d for d in dns if d != "__pycache__"]
        for fn in fns:
            total += os.path.getsize(os.path.join(dp, fn))
    return total


def load_official_fsr():
    """Load the exact pinned official Bias_Infusion_MCR_FSR class without installs."""
    for name in [
        "tqdm", "wandb", "pytorch_metric_learning", "pytorch_metric_learning.losses",
        "utils", "utils.GS_Plugin", "utils.MinNormSolver",
    ]:
        if name not in sys.modules:
            m = types.ModuleType(name)
            if name == "tqdm":
                m.tqdm = lambda x, **k: x
            if name == "wandb":
                m.log = lambda *a, **k: None
                m.init = lambda *a, **k: None
            if name == "pytorch_metric_learning.losses":
                m.NTXentLoss = object
            if name in ("utils", "pytorch_metric_learning"):
                m.__path__ = []
            if name == "utils.GS_Plugin":
                m.GSPlugin = object
            if name == "utils.MinNormSolver":
                m.MinNormSolver = object
            sys.modules[name] = m
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "official_mscr_bias_infusion",
        os.path.join(OFFICIAL_DIR, "agents/general_agent/helpers/MSCR_bias_Infusion.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Bias_Infusion_MCR_FSR


def official_obj(cls, cfg: MSCRConfig, epoch: int = 1):
    obj = object.__new__(cls)
    obj.agent = types.SimpleNamespace(device=torch.device("cpu"), logs={"current_epoch": int(epoch)})
    obj.fsr_tau_dom = float(cfg.tau_dom)
    obj.fsr_use_gate = bool(cfg.use_gate)
    obj.fsr_gate_kappa = float(cfg.gate_kappa)
    obj.fsr_gate_tau = float(cfg.gate_tau)
    obj.fsr_margin = float(cfg.margin)
    obj.use_fsr = bool(cfg.use_fsr)
    obj.fsr_starting_epoch = int(cfg.start_epoch)
    obj.fsr_ending_epoch = int(cfg.end_epoch)
    return obj


def official_terms_from_logits(cls, cfg, joint, shufa, shufv, u1, u2, y):
    obj = official_obj(cls, cfg)
    out = {"preds": {
        "fsr_joint": joint, "fsr_shufa": shufa, "fsr_shufv": shufv,
        "fsr_c": u1, "fsr_g": u2, "fsr_label": y,
    }}
    return obj.get_fsr_losses(out)


def reference_total_loss(model, x1, x2, y, cfg: MSCRConfig, perm_seed: int, cls):
    z1, z2 = model.encode(x1, x2)
    u1, u2 = model.unimodal_logits(z1, z2)
    joint = model.fuse(z1, z2)
    task = F.cross_entropy(joint, y) + F.cross_entropy(u1, y) + F.cross_entropy(u2, y)
    if not is_fsr_active(1, cfg) or (cfg.lambda_dom == 0.0 and cfg.lambda_syn == 0.0):
        zero = task.new_zeros(())
        return task, {k: zero for k in ("fsr_dom", "fsr_syn", "fsr_s1", "fsr_s2", "fsr_l12", "fsr_lref", "fsr_gate")}
    z1d, z2d = z1.detach(), z2.detach()
    gen = torch.Generator(device=z1.device).manual_seed(int(perm_seed))
    K = int(cfg.num_samples)
    perms = [torch.randperm(z1.shape[0], generator=gen, device=z1.device) for _ in range(K)]
    joint_d = model.fuse(z1d, z2d)
    shufa = torch.cat([model.fuse(z1d[p], z2d) for p in perms], dim=0)
    shufv = torch.cat([model.fuse(z1d, z2d[p]) for p in perms], dim=0)
    joint_rep = torch.cat([joint_d] * K, dim=0)
    y_rep = torch.cat([y] * K, dim=0)
    obj = official_obj(cls, cfg)
    terms = obj.get_fsr_losses({"preds": {
        "fsr_joint": joint_rep, "fsr_shufa": shufa, "fsr_shufv": shufv,
        "fsr_c": torch.cat([u1.detach()] * K, dim=0),
        "fsr_g": torch.cat([u2.detach()] * K, dim=0),
        "fsr_label": y_rep,
    }})
    fsr_total = cfg.lambda_dom * terms["fsr_dom"] + cfg.lambda_syn * terms["fsr_syn"]
    return task + fsr_total, terms


def grad_vector(model) -> torch.Tensor:
    parts = []
    for n, p in model.named_parameters():
        if p.grad is None:
            parts.append(torch.zeros_like(p).reshape(-1))
        else:
            parts.append(p.grad.detach().reshape(-1))
    return torch.cat(parts)


def max_param_diff(a, b) -> float:
    return float(max((pa.detach() - pb.detach()).abs().max().item() for pa, pb in zip(a.parameters(), b.parameters())))


def test_source() -> dict[str, Any]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=OFFICIAL_DIR, text=True).strip()
    key_files = [
        "README.md", "agents/general_agent/helpers/MSCR_bias_Infusion.py",
        "models/MSCR_Models.py", "configs/CREMA_D/release/res/MSCR.json",
        "configs/CREMA_D/release/vit/MSCR.json", "configs/AVE/release/res/MSCR.json",
        "configs/UCF/res/MSCR.json",
    ]
    file_hashes = {f: sha256_file(os.path.join(OFFICIAL_DIR, f)) if os.path.exists(os.path.join(OFFICIAL_DIR, f)) else None for f in key_files}
    root_licenses = [f for f in os.listdir(OFFICIAL_DIR) if "licen" in f.lower() or "copying" in f.lower()]
    all_license_files = subprocess.check_output(["git", "ls-files"], cwd=OFFICIAL_DIR, text=True).splitlines()
    license_files = [f for f in all_license_files if "licen" in f.lower() or "copying" in f.lower()]
    repo_bytes = apparent_bytes(OFFICIAL_DIR)
    paper_bytes = os.path.getsize(PAPER_PDF) + os.path.getsize(PAPER_TXT)
    return {
        "official_repo": "https://github.com/chenxinyu991-collab/MSCR",
        "pin_expected": OFFICIAL_PIN,
        "pin_actual": head,
        "pin_ok": bool(head == OFFICIAL_PIN),
        "official_file_hashes_sha256": file_hashes,
        "repo_apparent_bytes": repo_bytes,
        "paper_pdf_plus_txt_bytes": paper_bytes,
        "total_reference_transfer_apparent_bytes": repo_bytes + paper_bytes,
        "transfer_cap_bytes": 30 * 1024 * 1024,
        "transfer_within_cap": bool(repo_bytes + paper_bytes <= 30 * 1024 * 1024),
        "repo_level_license_file_found": bool(root_licenses),
        "root_license_files": root_licenses,
        "bundled_license_files": license_files,
        "license_note": "No root-level repository license file is present. Only bundled third-party dataset/model license files exist under datasets/. Paper Appendix E notes MCR repo MIT, InterSHAP no license, Wav2Vec2 Apache-2.0, HuBERT CC-BY-NC-SA-4.0, ViViT MIT. We reused no official files in the public worktree; parity tests executed the locally cloned official class read-only.",
        "paper": "arXiv:2610.24395v2 (NeurIPS 2026)",
    }


def run_tests(cls) -> tuple[dict[str, Any], dict[str, Any]]:
    checks: dict[str, bool] = {}
    metrics: dict[str, Any] = {}
    torch.manual_seed(20261226)

    # 1. JSD parity
    lp = torch.randn(128, 3) * 2.0
    lq = torch.randn(128, 3) * 2.0
    obj = official_obj(cls, MSCRConfig())
    jsd_off = obj._per_sample_js_divergence(lp, lq)
    jsd_ours = js_divergence(lp, lq)
    jsd_err = float((jsd_off - jsd_ours).abs().max().item())
    sym = float((js_divergence(lp, lq) - js_divergence(lq, lp)).abs().max().item())
    nonneg = bool(float(js_divergence(lp, lq).min().item()) >= -1e-7)
    checks["jsd_exact_parity"] = bool(jsd_err <= 1e-7 and sym <= 1e-7 and nonneg)
    metrics["jsd_parity"] = {"max_abs_diff": jsd_err, "symmetry_err": sym, "nonnegative": nonneg}

    # 2. Primitive loss parity across configs/weights
    B = 64
    joint = torch.randn(B, 3, requires_grad=True)
    shufa = torch.randn(B, 3, requires_grad=True)
    shufv = torch.randn(B, 3, requires_grad=True)
    u1 = torch.randn(B, 3, requires_grad=True)
    u2 = torch.randn(B, 3, requires_grad=True)
    y = torch.randint(0, 3, (B,))
    cfgs = [
        MSCRConfig(use_gate=True, gate_tau=1.5, lambda_dom=0.02, lambda_syn=0.03),
        MSCRConfig(use_gate=False, lambda_dom=0.02, lambda_syn=0.05),
        MSCRConfig(use_gate=True, gate_tau=1.2, lambda_dom=0.05, lambda_syn=0.03, margin=0.04),
        MSCRConfig(use_gate=True, lambda_dom=0.0, lambda_syn=0.03),
        MSCRConfig(use_gate=True, lambda_dom=0.02, lambda_syn=0.0),
        MSCRConfig(use_gate=True, lambda_dom=0.0, lambda_syn=0.0),
    ]
    max_loss_err = 0.0
    for cfg in cfgs:
        off = official_terms_from_logits(cls, cfg, joint, shufa, shufv, u1, u2, y)
        ours = mscr_terms_from_logits(joint, shufa, shufv, u1, u2, y, cfg)
        for k in off:
            max_loss_err = max(max_loss_err, float((off[k] - ours[k]).abs().item()))
    metrics["primitive_loss_parity"] = {"max_abs_diff": max_loss_err}
    checks["loss_exact_parity_all_configs"] = bool(max_loss_err <= 1e-6)

    # 3. Permuted operator parity vs official repeated batch construction
    d_in, h = 16, 8
    model = build_mscr_model(d_in=d_in, h=h, n_cls=3)
    x1 = torch.randn(24, d_in); x2 = torch.randn(24, d_in)
    yy = torch.randint(0, 3, (24,))
    cfg = MSCRConfig(use_gate=True, lambda_dom=0.02, lambda_syn=0.03, num_samples=6)
    z1, z2 = model.encode(x1, x2)
    u1, u2 = model.unimodal_logits(z1, z2)
    gen = torch.Generator(device=z1.device).manual_seed(777)
    ours_perm = mscr_terms_permuted(z1.detach(), z2.detach(), u1.detach(), u2.detach(), yy, model.fuse, cfg, gen)
    # reference repeated construction with identical permutation generator
    z1d, z2d = z1.detach(), z2.detach()
    gen2 = torch.Generator(device=z1.device).manual_seed(777)
    K = cfg.num_samples
    perms = [torch.randperm(24, generator=gen2, device=z1.device) for _ in range(K)]
    joint_d = model.fuse(z1d, z2d)
    shufa = torch.cat([model.fuse(z1d[p], z2d) for p in perms], dim=0)
    shufv = torch.cat([model.fuse(z1d, z2d[p]) for p in perms], dim=0)
    objc = official_obj(cls, cfg)
    off_perm = objc.get_fsr_losses({"preds": {
        "fsr_joint": torch.cat([joint_d] * K, dim=0), "fsr_shufa": shufa, "fsr_shufv": shufv,
        "fsr_c": torch.cat([u1.detach()] * K, dim=0), "fsr_g": torch.cat([u2.detach()] * K, dim=0),
        "fsr_label": torch.cat([yy] * K, dim=0),
    }})
    perm_err = max(float((off_perm[k] - ours_perm[k]).abs().item()) for k in off_perm)
    metrics["permuted_operator_parity"] = {"max_abs_diff": perm_err, "num_samples": K}
    checks["permuted_operator_exact_parity"] = bool(perm_err <= 1e-6)

    # 4. Gradient parity & routing
    model_a = build_mscr_model(d_in=d_in, h=h, n_cls=3)
    model_b = build_mscr_model(d_in=d_in, h=h, n_cls=3)
    model_b.load_state_dict(model_a.state_dict())
    gen_a = torch.Generator().manual_seed(4242)
    loss_a, parts_a = model_a.training_loss(x1, x2, yy, epoch=1, penalty_scale=1.0, cfg=cfg, perm_gen=gen_a, return_parts=True)
    loss_b, off_terms_b = reference_total_loss(model_b, x1, x2, yy, cfg, perm_seed=4242, cls=cls)
    loss_a.backward(); loss_b.backward()
    loss_diff = abs(float(loss_a.item()) - float(loss_b.item()))
    grad_diff = float((grad_vector(model_a) - grad_vector(model_b)).abs().max().item())
    metrics["gradient_parity"] = {"loss_abs_diff": loss_diff, "grad_max_abs_diff": grad_diff}
    checks["gradient_parity_official"] = bool(loss_diff <= 1e-6 and grad_diff <= 1e-5)

    # Routing: FSR-only grads flow only to fusion trunk/cls_head
    model_r = build_mscr_model(d_in=d_in, h=h, n_cls=3)
    z1r, z2r = model_r.encode(x1, x2)
    u1r, u2r = model_r.unimodal_logits(z1r, z2r)
    gen_r = torch.Generator().manual_seed(4242)
    terms_r = mscr_terms_permuted(z1r.detach(), z2r.detach(), u1r.detach(), u2r.detach(), yy, model_r.fuse, cfg, gen_r)
    fsr_only = cfg.lambda_dom * terms_r["fsr_dom"] + cfg.lambda_syn * terms_r["fsr_syn"]
    model_r.zero_grad(set_to_none=True)
    fsr_only.backward()
    def pnorm(names):
        vals = []
        for n, p in model_r.named_parameters():
            if any(n.startswith(nm) for nm in names):
                vals.append(0.0 if p.grad is None else float(p.grad.abs().sum().item()))
        return float(sum(vals))
    enc_g = pnorm(["e1.", "e2."])
    uni_g = pnorm(["q1.", "q2."])
    fus_g = pnorm(["trunk.", "cls_head."])
    checks["fsr_grad_routes_only_to_fusion"] = bool(enc_g == 0.0 and uni_g == 0.0 and fus_g > 0.0)
    metrics["fsr_grad_routing"] = {"encoder_grad_abs_sum": enc_g, "unimodal_head_grad_abs_sum": uni_g, "fusion_grad_abs_sum": fus_g}

    # Task-only grads touch all parameter groups
    model_t = build_mscr_model(d_in=d_in, h=h, n_cls=3)
    jt, u1t, u2t, _, _ = model_t.forward_components(x1, x2)
    task_t = model_t.task_loss(jt, u1t, u2t, yy)
    model_t.zero_grad(set_to_none=True)
    task_t.backward()
    def pnorm_m(model, names):
        return float(sum(0.0 if p.grad is None else float(p.grad.abs().sum().item()) for n, p in model.named_parameters() if any(n.startswith(nm) for nm in names)))
    task_groups = {
        "encoder": pnorm_m(model_t, ["e1.", "e2."]),
        "unimodal_head": pnorm_m(model_t, ["q1.", "q2."]),
        "fusion": pnorm_m(model_t, ["trunk.", "cls_head."]),
    }
    checks["task_grad_reaches_all_groups"] = bool(all(v > 0.0 for v in task_groups.values()))
    metrics["task_grad_routing"] = task_groups

    # Detach necessity sanity: undetached FSR variant would leak encoder grads
    model_nd = build_mscr_model(d_in=d_in, h=h, n_cls=3)
    z1n, z2n = model_nd.encode(x1, x2)
    u1n, u2n = model_nd.unimodal_logits(z1n, z2n)
    gen_nd = torch.Generator().manual_seed(4242)
    terms_nd = mscr_terms_permuted(z1n, z2n, u1n, u2n, yy, model_nd.fuse, cfg, gen_nd)
    (cfg.lambda_dom * terms_nd["fsr_dom"] + cfg.lambda_syn * terms_nd["fsr_syn"]).backward()
    leak = pnorm_m(model_nd, ["e1.", "e2."])
    checks["detach_blocks_encoder_leakage"] = bool(leak > 0.0)
    metrics["detach_necessity_encoder_grad_abs_sum_without_detach"] = leak

    # Finite-difference check (float64, small model)
    torch.manual_seed(11)
    m64 = build_mscr_model(d_in=8, h=4, n_cls=3).double()
    x1d = torch.randn(10, 8, dtype=torch.float64)
    x2d = torch.randn(10, 8, dtype=torch.float64)
    yd = torch.randint(0, 3, (10,))
    cfg_small = MSCRConfig(num_samples=2, use_gate=True, lambda_dom=0.02, lambda_syn=0.03)
    def loss_fn():
        g = torch.Generator().manual_seed(99)
        return m64.training_loss(x1d, x2d, yd, epoch=1, penalty_scale=1.0, cfg=cfg_small, perm_gen=g)
    m64.zero_grad(set_to_none=True)
    loss_fn().backward()
    fd_errs = []
    with torch.no_grad():
        for name in ["cls_head.weight", "trunk.0.weight"]:
            p = dict(m64.named_parameters())[name]
            flat = p.view(-1)
            for idx in [0, min(1, flat.numel() - 1)]:
                orig = float(flat[idx].item())
                eps = 1e-6
                flat[idx] = orig + eps
                lp_ = float(loss_fn().item())
                flat[idx] = orig - eps
                lm_ = float(loss_fn().item())
                flat[idx] = orig
                num = (lp_ - lm_) / (2 * eps)
                ana = float(p.grad.view(-1)[idx].item())
                fd_errs.append(abs(num - ana))
    fd_max = float(max(fd_errs)) if fd_errs else 0.0
    checks["finite_difference_gradient_check"] = bool(fd_max <= 1e-5)
    metrics["finite_difference_max_abs_err"] = fd_max

    # 5. Optimizer-step parity (3 steps, AdamW)
    torch.manual_seed(1234)
    m_ours = build_mscr_model(d_in=d_in, h=h, n_cls=3)
    m_ref = build_mscr_model(d_in=d_in, h=h, n_cls=3)
    m_ref.load_state_dict(m_ours.state_dict())
    opt_o = torch.optim.AdamW(m_ours.parameters(), lr=3e-3, weight_decay=1e-4)
    opt_r = torch.optim.AdamW(m_ref.parameters(), lr=3e-3, weight_decay=1e-4)
    step_diffs = []
    for step in range(3):
        opt_o.zero_grad(set_to_none=True); opt_r.zero_grad(set_to_none=True)
        gen_o = torch.Generator().manual_seed(9000 + step)
        lo, _ = m_ours.training_loss(x1, x2, yy, epoch=1, penalty_scale=1.0, cfg=cfg, perm_gen=gen_o, return_parts=True)
        lr_, _ = reference_total_loss(m_ref, x1, x2, yy, cfg, perm_seed=9000 + step, cls=cls)
        lo.backward(); lr_.backward()
        opt_o.step(); opt_r.step()
        step_diffs.append({"loss_diff": abs(float(lo.item()) - float(lr_.item())), "param_max_diff": max_param_diff(m_ours, m_ref)})
    metrics["optimizer_step_parity"] = step_diffs
    checks["optimizer_step_parity"] = bool(all(s["loss_diff"] <= 1e-6 and s["param_max_diff"] <= 1e-5 for s in step_diffs))

    # 6. Zero-penalty / inactive-epoch parity with Vanilla matched supervision
    torch.manual_seed(555)
    m_van = build_mscr_model(d_in=d_in, h=h, n_cls=3)
    m_zero = build_mscr_model(d_in=d_in, h=h, n_cls=3)
    m_zero.load_state_dict(m_van.state_dict())
    cfg_van = MSCRConfig(use_fsr=False)
    cfg_on = MSCRConfig(use_fsr=True, start_epoch=1, end_epoch=20)
    l_van, _ = m_van.training_loss(x1, x2, yy, epoch=1, penalty_scale=1.0, cfg=cfg_van, perm_gen=torch.Generator().manual_seed(1), return_parts=True)
    l_zero, parts_zero = m_zero.training_loss(x1, x2, yy, epoch=1, penalty_scale=0.0, cfg=cfg_on, perm_gen=torch.Generator().manual_seed(1), return_parts=True)
    l_van.backward(); l_zero.backward()
    zero_loss_diff = abs(float(l_van.item()) - float(l_zero.item()))
    zero_grad_diff = float((grad_vector(m_van) - grad_vector(m_zero)).abs().max().item())
    # optimizer step equality
    m_van2 = build_mscr_model(d_in=d_in, h=h, n_cls=3); m_zero2 = build_mscr_model(d_in=d_in, h=h, n_cls=3); m_zero2.load_state_dict(m_van2.state_dict())
    o_v = torch.optim.AdamW(m_van2.parameters(), lr=3e-3, weight_decay=1e-4)
    o_z = torch.optim.AdamW(m_zero2.parameters(), lr=3e-3, weight_decay=1e-4)
    l_v2, _ = m_van2.training_loss(x1, x2, yy, epoch=1, penalty_scale=1.0, cfg=cfg_van, perm_gen=torch.Generator().manual_seed(1), return_parts=True)
    l_z2, _ = m_zero2.training_loss(x1, x2, yy, epoch=1, penalty_scale=0.0, cfg=cfg_on, perm_gen=torch.Generator().manual_seed(1), return_parts=True)
    l_v2.backward(); l_z2.backward(); o_v.step(); o_z.step()
    zero_step_param_diff = max_param_diff(m_van2, m_zero2)
    # inactive epoch parity
    m_inact = build_mscr_model(d_in=d_in, h=h, n_cls=3)
    l_inact, parts_inact = m_inact.training_loss(x1, x2, yy, epoch=21, penalty_scale=1.0, cfg=cfg_on, perm_gen=torch.Generator().manual_seed(1), return_parts=True)
    j_in, u1_in, u2_in, _, _ = m_inact.forward_components(x1, x2)
    l_taskonly = m_inact.task_loss(j_in, u1_in, u2_in, yy)
    inactive_diff = abs(float(l_inact.item()) - float(l_taskonly.item()))
    metrics["zero_penalty_parity"] = {
        "loss_abs_diff": zero_loss_diff, "grad_max_abs_diff": zero_grad_diff,
        "adamw_step_param_max_diff": zero_step_param_diff,
        "inactive_epoch_loss_abs_diff": inactive_diff,
        "inactive_fsr_total": float(parts_inact["fsr_total"].item()),
        "zero_penalty_fsr_total": float(parts_zero["fsr_total"].item()),
        "zero_penalty_fsr_active_flag": float(parts_zero["fsr_active"].item()),
    }
    checks["zero_penalty_parity_vanilla"] = bool(
        zero_loss_diff == 0.0 and zero_grad_diff == 0.0 and zero_step_param_diff <= 1e-12
        and inactive_diff <= 1e-6 and float(parts_inact["fsr_total"].item()) == 0.0
    )

    # 7. Activation interval semantics vs official _fsr_is_active (inclusive)
    obj_act = official_obj(cls, MSCRConfig(use_fsr=True, start_epoch=1, end_epoch=20), epoch=1)
    interval_ok = True
    for ep in (0, 1, 20, 21):
        obj_act.agent.logs["current_epoch"] = int(ep)
        off_active = bool(obj_act._fsr_is_active())
        ours_active = is_fsr_active(ep, MSCRConfig(use_fsr=True, start_epoch=1, end_epoch=20))
        if off_active != ours_active:
            interval_ok = False
    checks["activation_interval_inclusive_parity"] = interval_ok

    # 8. Component-only semantics vs official weighted terms
    comp_cfg = MSCRConfig(use_gate=True, lambda_dom=0.02, lambda_syn=0.03)
    z1c, z2c = model.encode(x1, x2)
    u1c, u2c = model.unimodal_logits(z1c, z2c)
    # use training_loss with explicit comp cfgs on fresh copies; compare to task + weighted terms
    comp_ok = True
    comp_metrics = {}
    for name, ldom, lsyn in (("dom_only", 0.02, 0.0), ("syn_only", 0.0, 0.03), ("full", 0.02, 0.03)):
        mc = build_mscr_model(d_in=d_in, h=h, n_cls=3)
        mc.load_state_dict(model.state_dict())
        ccfg = MSCRConfig(use_gate=True, lambda_dom=ldom, lambda_syn=lsyn)
        tot, prt = mc.training_loss(x1, x2, yy, epoch=1, penalty_scale=1.0, cfg=ccfg, perm_gen=torch.Generator().manual_seed(808), return_parts=True)
        # official reference terms with identical permuted construction
        mr = build_mscr_model(d_in=d_in, h=h, n_cls=3)
        mr.load_state_dict(model.state_dict())
        tot_r, terms_r = reference_total_loss(mr, x1, x2, yy, ccfg, perm_seed=808, cls=cls)
        diff = abs(float(tot.item()) - float(tot_r.item()))
        comp_metrics[name] = {"loss_abs_diff": diff, "fsr_total": float(prt["fsr_total"].item()), "fsr_dom": float(prt["fsr_dom"].item()), "fsr_syn": float(prt["fsr_syn"].item())}
        if diff > 1e-5:
            comp_ok = False
    checks["component_only_semantics"] = comp_ok
    metrics["component_only"] = comp_metrics

    # 9. Inference behavior: joint only, deterministic, train/eval identical, invariant to MSCR config
    minf = build_mscr_model(d_in=d_in, h=h, n_cls=3)
    minf.eval()
    with torch.no_grad():
        lo1 = minf.forward_logits(x1, x2)
        lo2 = minf.forward_logits(x1, x2)
        minf.train()
        lo3 = minf.forward_logits(x1, x2)
    infer_ok = bool(torch.equal(lo1, lo2) and torch.equal(lo1, lo3) and lo1.shape == (x1.shape[0], 3))
    checks["inference_joint_deterministic"] = infer_ok
    metrics["inference"] = {"eval_train_max_diff": float((lo1 - lo3).abs().max().item()), "shape": list(lo1.shape)}

    return checks, metrics


def build_matrix(src: dict[str, Any]) -> dict[str, Any]:
    return {
        "official_pin": {"repo": src["official_repo"], "commit": OFFICIAL_PIN, "paper": src["paper"]},
        "license": {
            "repo_root_license_file": False,
            "bundled_third_party_licenses": src["bundled_license_files"],
            "paper_appendix_E": "MCR repo MIT; InterSHAP no license stated; Wav2Vec2 Apache-2.0; HuBERT CC-BY-NC-SA-4.0; ViViT MIT.",
            "public_repo_use": "No official source copied into public worktree; parity harness loads private read-only clone.",
        },
        "components": [
            {"component": "L_task (joint + 2 unimodal CE, weights 1/1/1)",
             "official_source": "paper Eq.5/Algorithm1; official configs multi_supervised_w {combined,c,g:1}",
             "status": "EXACT_SEMANTICS_ADAPTED_ARCH",
             "note": "Applied to all five arms (matched supervision) via CONCAT fusion + unimodal linear heads."},
            {"component": "L_MCR (MIPD + CEB prior-work parent)",
             "official_source": "paper Eq.5; Bias_Infusion_MCR.before_backward; released MSCR configs l=0.1/num_samples=6",
             "status": "OMITTED_PRIOR_WORK",
             "note": "Excluded: benchmark has no MCR arm; paper Appendix D defines MSCR-only (L_task+MSCR) performing comparably and ablations are relative to MCR baseline; including MCR would confound Vanilla vs MSCR comparison."},
            {"component": "Anti-dominance L_dom (JSD sensitivities + smoothmax tau=10)",
             "official_source": "paper Eq.7-8; Bias_Infusion_MCR_FSR.get_fsr_losses lines 4294-4301",
             "status": "EXACT_IMPLEMENTATION_PARITY",
             "note": "Independent JSD/loss/gradient parity verified against pinned official class."},
            {"component": "Synergy L_syn (margin hinge + additive detached reference)",
             "official_source": "paper Eq.9-10; get_fsr_losses lines 4303-4328",
             "status": "EXACT_IMPLEMENTATION_PARITY",
             "note": "Reference = 0.5*(u1+u2) detached; hinge max(0,m+CE(joint)-CE(ref))."},
            {"component": "Proficiency-aware gate g (detached)",
             "official_source": "paper Eq.11; get_fsr_losses lines 4314-4323; class default gate=True, CREMA-D config gate=False",
             "status": "DOCUMENTED_DISCREPANCY_USE_PAPER_GATED",
             "note": "README warns supplied configs use gate=false; we follow paper gated formulation (kappa=5, tau=1.5 for ResNet row of Table 6) for both domains."},
            {"component": "Hyperparameters lambda/margin/tau",
             "official_source": "paper Table 6 CREMA-D ResNet: lambda_dom=0.02, lambda_syn=0.03, m=0.05, tau=10, kappa=5, tau=1.5; released CREMA-D config: lambda_syn=0.05, gate_tau=1.2, gate=false",
             "status": "DOCUMENTED_DISCREPANCY_USE_PAPER_TABLE6_BASE_WITH_FROZEN_MULTIPLIER_GRID",
             "note": "Base weights from paper Table 6; protocol freezes 4-point multiplier grid for every regularized arm."},
            {"component": "Batch-permutation operator (6 samples, concat random perms)",
             "official_source": "MCR_Model_FSR.forward lines 5105-5159 + shuffle_data/shuffle_ids; configs num_samples=6, shuffle_type=rand",
             "status": "EXACT_OPERATOR_PARITY_RNG_ISOLATED",
             "note": "Six independent perms; independent torch.Generator for masking/shuffle to keep minibatch order identical across arms."},
            {"component": "Gradient routing (detached features/unimodal logits/gate; FSR updates only fusion)",
             "official_source": "paper Algorithm 1 lines 13-22; MCR_Model_FSR._detach_feat_container; get_fsr_losses detach calls",
             "status": "EXACT_IMPLEMENTATION_PARITY",
             "note": "Verified zero encoder/unimodal-head gradient from FSR, nonzero fusion gradient; task trains all."},
            {"component": "Training schedule / activation interval",
             "official_source": "paper Appendix A [10,30] ResNet; released CREMA-D config [3,12]",
             "status": "ADAPTED_TO_BENCHMARK_SCHEDULE",
             "note": "Our early-stopped runs select epochs 1..~5; protocol uses inclusive [1,20] matching patience=20 so MSCR is active before checkpoint selection, then task-only late phase."},
            {"component": "Inference behavior",
             "official_source": "official forward output preds['combined']; FSR branch train-only",
             "status": "EXACT_IMPLEMENTATION_PARITY",
             "note": "Evaluation uses joint logits only; deterministic eval/train; FSR/gate/unimodal reference unused at inference."},
            {"component": "Optimizer / architecture / data protocol",
             "official_source": "Official uses Adam lr1e-5/1e-4, wd1e-5/1e-4, ResNet encoders, batch 32/128, 100 epochs; our protocol follows prior A3-4R/A3-2R controlled benchmark",
             "status": "BENCHMARK_PROTOCOL_MATCHED_ACROSS_ARMS",
             "note": "AdamW lr {1e-3,3e-3}, wd 1e-4, batch 256, max 100 epochs, patience 20, val_sel early stop, val_cal temperature; identical across arms and domains."},
        ],
        "relevance": "MSCR is a fusion-level regularizer that targets modality dominance and synergistic gain without touching encoders; the controlled Task A (LP-feasible additive) vs Task B (LP-infeasible) benchmark plus generic logit-L2 control directly tests whether any benefit is interaction-selective or generic regularization.",
    }


def main() -> None:
    cls = load_official_fsr()
    src = test_source()
    checks, metrics = run_tests(cls)
    checks = {"source_pin_ok": src["pin_ok"], "transfer_within_30mb": src["transfer_within_cap"], **checks}
    status = "A3_5_GATE1_FIDELITY_VERIFIED" if all(checks.values()) else "A3_5_GATE1_FIDELITY_FAILED"
    receipt = {
        "schema_version": "paper_a_a3_5_gate1_fidelity_v1",
        "status": status,
        "checks": checks,
        "metrics": metrics,
        "source": src,
        "source_fidelity_matrix": build_matrix(src),
        "adapted_config_base": MSCRConfig().as_dict(),
    }
    out = os.path.join(RECEIPTS, "A3_5_GATE1_FIDELITY_RECEIPT.json")
    with open(out, "w", encoding="utf-8") as fp:
        json.dump(receipt, fp, indent=2, sort_keys=True, default=str)
    print(json.dumps({"status": status, "checks": checks, "metrics": metrics}, indent=2, default=str))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
