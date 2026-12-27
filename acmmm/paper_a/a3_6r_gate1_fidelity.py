"""A3-6R Gate 1 pre-training fidelity tests (zero training outcomes).

Checks:
  - frozen protocol hash / Gate 0 receipt hash / preserved official pins
  - i.i.d. core parity on new MSCR configs (UNGATED, RELEASED) against pinned
    official Bias_Infusion_MCR_FSR (gate off, epochs 3-12 inclusive)
  - zero-penalty parity for every new arm vs VANILLA (loss, grads, AdamW step)
  - gradient routing: fusion-only L2 -> fusion params only; intact L2 -> encoders too
  - active schedule boundaries for released/ungated/ext/L2 fusion EP/ALL
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import types

import torch
import torch.nn.functional as F

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm/paper_a")
RECEIPTS = os.path.join(P, "receipts")
if P not in sys.path:
    sys.path.insert(0, P)
import a3_6r_core as C  # noqa: E402
from a3_5_mscr_core import MSCRConfig, build_mscr_model, mscr_terms_from_logits, mscr_terms_permuted, is_fsr_active  # noqa: E402

DATA = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
OFFICIAL = os.path.join(DATA, "paper_a-a3_5/refs/MSCR_official")
OFFICIAL_PIN = "bba18bae0090819062a30e8b9517f2a141ca41f5"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for c in iter(lambda: fp.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load_official_cls():
    for name in ["tqdm", "wandb", "pytorch_metric_learning", "pytorch_metric_learning.losses",
                 "utils", "utils.GS_Plugin", "utils.MinNormSolver"]:
        if name not in sys.modules:
            m = types.ModuleType(name)
            if name == "tqdm": m.tqdm = lambda x, **k: x
            if name == "wandb": m.log = lambda *a, **k: None; m.init = lambda *a, **k: None
            if name == "pytorch_metric_learning.losses": m.NTXentLoss = object
            if name in ("utils", "pytorch_metric_learning"): m.__path__ = []
            if name == "utils.GS_Plugin": m.GSPlugin = object
            if name == "utils.MinNormSolver": m.MinNormSolver = object
            sys.modules[name] = m
    spec = importlib.util.spec_from_file_location(
        "official_mscr_bi_a36r", os.path.join(OFFICIAL, "agents/general_agent/helpers/MSCR_bias_Infusion.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Bias_Infusion_MCR_FSR


def official_terms(cls, cfg: MSCRConfig, joint, shufa, shufv, u1, u2, y):
    obj = object.__new__(cls)
    obj.agent = types.SimpleNamespace(device=torch.device("cpu"), logs={"current_epoch": 1})
    obj.fsr_tau_dom = cfg.tau_dom; obj.fsr_use_gate = cfg.use_gate
    obj.fsr_gate_kappa = cfg.gate_kappa; obj.fsr_gate_tau = cfg.gate_tau
    obj.fsr_margin = cfg.margin; obj.use_fsr = cfg.use_fsr
    obj.fsr_starting_epoch = cfg.start_epoch; obj.fsr_ending_epoch = cfg.end_epoch
    return obj.get_fsr_losses({"preds": {"fsr_joint": joint, "fsr_shufa": shufa, "fsr_shufv": shufv,
                                         "fsr_c": u1, "fsr_g": u2, "fsr_label": y}})


def grad_vec(model):
    out = []
    for _, p in model.named_parameters():
        out.append(torch.zeros_like(p).reshape(-1) if p.grad is None else p.grad.detach().reshape(-1))
    return torch.cat(out)


def main():
    t0 = __import__("time").time()
    proto_path = os.path.join(P, "A3_6R_FROZEN_PROTOCOL.json")
    freeze = json.load(open(os.path.join(RECEIPTS, "A3_6R_FROZEN_PROTOCOL_RECEIPT.json")))
    gate0 = json.load(open(os.path.join(RECEIPTS, "A3_6R_GATE0_AUDIT_RECEIPT.json")))
    proto = json.load(open(proto_path))
    checks = {}
    metrics = {}
    checks["protocol_and_gate0_pins"] = bool(
        sha(proto_path) == freeze["protocol_sha256"]
        and sha(os.path.join(RECEIPTS, "A3_6R_GATE0_AUDIT_RECEIPT.json")) == freeze["gate0_receipt_sha256"]
        and gate0["status"] == "A3_6R_GATE0_VERIFIED"
    )
    pin = __import__("subprocess").check_output(["git", "rev-parse", "HEAD"], cwd=OFFICIAL, text=True).strip()
    checks["official_mscr_pin_preserved"] = bool(pin == OFFICIAL_PIN)
    cls = load_official_cls()
    torch.manual_seed(20261227)
    B = 64
    joint = torch.randn(B, 3, requires_grad=True); shufa = torch.randn(B, 3, requires_grad=True)
    shufv = torch.randn(B, 3, requires_grad=True); u1 = torch.randn(B, 3, requires_grad=True)
    u2 = torch.randn(B, 3, requires_grad=True); y = torch.randint(0, 3, (B,))
    max_par = 0.0
    for arm in ("MSCR_UNGATED", "MSCR_RELEASED", "MSCR_EXT"):
        cfg = C.ARM_CONFIGS[arm]
        off = official_terms(cls, cfg, joint, shufa, shufv, u1, u2, y)
        ours = mscr_terms_from_logits(joint, shufa, shufv, u1, u2, y, cfg)
        for k in off:
            max_par = max(max_par, float((off[k] - ours[k]).abs().item()))
    checks["official_loss_parity_new_mscr_configs"] = bool(max_par <= 1e-6)
    metrics["max_loss_parity_diff"] = max_par

    # zero-penalty parity: all new arms with pen=0 equal VANILLA loss/grads/step
    torch.manual_seed(7)
    x1 = torch.randn(48, 16); x2 = torch.randn(48, 16); yy = torch.randint(0, 3, (48,))
    def make(arm_name):
        torch.manual_seed(1234)
        m = build_mscr_model(d_in=16, h=8, n_cls=3)
        return m
    m0 = make("VANILLA")
    base_state = {k: v.clone() for k, v in m0.state_dict().items()}
    def loss_grad_step(arm_name, pen):
        m = make(arm_name); m.load_state_dict(base_state)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
        opt.zero_grad(set_to_none=True)
        sg = torch.Generator().manual_seed(555)
        # historical MSCR config with pen=0 must not consume shuffle RNG (production arms do, but loss/grad unaffected)
        loss, _ = C.arm_loss_components(m, x1, x2, yy, epoch=1, arm=arm_name, pen=pen, shuffle_gen=sg)
        loss.backward()
        g = grad_vec(m).clone()
        opt.step()
        return float(loss.item()), g, torch.cat([p.detach().reshape(-1) for p in m.parameters()])
    l_van, g_van, p_van = loss_grad_step("VANILLA", 0.0)
    metrics["zero_penalty"] = {}
    zero_ok = True
    for arm in ("MSCR_UNGATED", "MSCR_RELEASED", "MSCR_EXT", "INTACT_L2", "L2_FUSION_EP", "L2_FUSION_ALL"):
        l, g, p = loss_grad_step(arm, 0.0)
        dl = abs(l - l_van); dg = float((g - g_van).abs().max().item()); dp = float((p - p_van).abs().max().item())
        metrics["zero_penalty"][arm] = {"loss_diff": dl, "grad_max_diff": dg, "adamw_step_param_max_diff": dp}
        zero_ok = zero_ok and dl <= 1e-7 and dg <= 1e-7 and dp <= 1e-8
    checks["zero_penalty_parity_all_new_arms"] = bool(zero_ok)

    # gradient routing: fusion-only L2 penalty only fusion params; intact L2 reaches encoders
    def route_check(arm):
        m = make(arm)
        joint_l, u1_l, u2_l, z1, z2 = m.forward_components(x1, x2)
        if arm == "L2_FUSION_EP":
            pen = C.fusion_l2_penalty(m, z1, z2)
        else:
            pen = C.intact_l2_penalty(joint_l)
        m.zero_grad(set_to_none=True)
        pen.backward()
        def norm(prefixes):
            return float(sum(0.0 if p.grad is None else float(p.grad.abs().sum().item())
                             for n, p in m.named_parameters() if any(n.startswith(q) for q in prefixes)))
        return {"encoder": norm(["e1.", "e2."]), "unimodal_head": norm(["q1.", "q2."]), "fusion": norm(["trunk.", "cls_head."])}
    r_fus = route_check("L2_FUSION_EP"); r_int = route_check("INTACT_L2")
    checks["gradient_routing_verified"] = bool(
        r_fus["encoder"] == 0.0 and r_fus["unimodal_head"] == 0.0 and r_fus["fusion"] > 0.0
        and r_int["encoder"] > 0.0 and r_int["fusion"] > 0.0
    )
    metrics["gradient_routing"] = {"fusion_only_l2": r_fus, "intact_l2": r_int}

    # schedules
    sched_ok = True
    for arm, cfg in C.ARM_CONFIGS.items():
        if arm == "MSCR_RELEASED":
            expected = {2: False, 3: True, 12: True, 13: False}
        else:
            expected = {0: False, 1: True, 20: True, 21: False}
        for ep, v in expected.items():
            sched_ok = sched_ok and (is_fsr_active(ep, cfg) == v)
    for arm, expected in (("L2_FUSION_EP", {0: False, 1: True, 20: True, 21: False}),
                          ("L2_FUSION_ALL", {0: True, 1: True, 20: True, 21: True})):
        for ep, v in expected.items():
            sched_ok = sched_ok and (C.l2_active(arm, ep) == v)
    checks["schedule_boundaries_verified"] = bool(sched_ok)
    # official _fsr_is_active endpoint parity for released config
    obj = object.__new__(cls)
    obj.agent = types.SimpleNamespace(device=torch.device("cpu"), logs={"current_epoch": 2})
    obj.use_fsr = True; obj.fsr_starting_epoch = 3; obj.fsr_ending_epoch = 12
    par_ok = True
    for ep in (2, 3, 12, 13):
        obj.agent.logs["current_epoch"] = ep
        par_ok = par_ok and (bool(obj._fsr_is_active()) == is_fsr_active(ep, C.ARM_CONFIGS["MSCR_RELEASED"]))
    checks["official_released_schedule_parity"] = bool(par_ok)

    status = "A3_6R_GATE1_FIDELITY_VERIFIED" if all(checks.values()) else "A3_6R_GATE1_FIDELITY_FAILED"
    rec = {"schema_version": "paper_a_a3_6r_gate1_fidelity_v1", "status": status,
           "protocol_sha256": sha(proto_path), "checks": checks, "metrics": metrics,
           "elapsed_s": __import__("time").time() - t0}
    json.dump(rec, open(os.path.join(RECEIPTS, "A3_6R_GATE1_FIDELITY_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": status, "checks": checks, "metrics": metrics}, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
