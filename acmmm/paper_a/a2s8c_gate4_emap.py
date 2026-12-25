"""A2-S8C Gate 4: Reliance (EMAP D1/D2) vs Predictive Utility (U, V, J) at 100% dev budget.

Because A2-S8B did not save neural checkpoints, this script runs deterministic
refits using the EXACT S8B recipe and saved selected (lr, wd, epochs) for
f=0..4, o=0, b=100% across all 4 tasks:
  - MIF_SINGLE (avg over 3 init seeds)
  - MIF_ENS3   (3-init averaged logits)
  - NL_ADD_SINGLE (additive identity control: L_D1 ≈ 0, L_D2 ≈ 0)

Uses exact batched multiclass EMAP projection over unique feature marginals:
  - D1: outer-train reference distribution
  - D2: outer-eval reference distribution
For very large reference sets (>300 unique vectors per modality, e.g., HAR),
uses a deterministic fixed-seed marginal subsample of size M_ref=200 and explicitly
records exact vs subsampled status and note in the receipt.

Reports L_D1, L_D2, U_SINGLE, U_ENS, V, and J jointly per task.
Explicitly warns: product-marginal EMAP evaluates unsupported cross-modal
combinations, and L > 0 does NOT imply U > 0.
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np

from acmmm.paper_a import a2s8c_common as c


def _emap_multiclass_torch(models: list, K: int, z1_ev: np.ndarray, z2_ev: np.ndarray,
                           z1_ref: np.ndarray, z2_ref: np.ndarray, device, *,
                           max_ref_uniq: int = 200, max_pairs: int = 131072,
                           seed: int = 8840) -> tuple[np.ndarray, bool]:
    """Compute exact (or fixed-seed marginal-subsampled) product-marginal EMAP logits
    averaged over `models` (1 model for SINGLE, 3 models for ENS3)."""
    import torch

    def uniq_w(arr: np.ndarray, cap: int | None):
        U, inv, cnt = np.unique(np.asarray(arr, dtype=np.float32), axis=0,
                                return_inverse=True, return_counts=True)
        w = cnt.astype(np.float64) / float(cnt.sum())
        sub = False
        if cap is not None and U.shape[0] > cap:
            rng = np.random.default_rng(seed)
            idx = np.sort(rng.choice(U.shape[0], size=cap, replace=False, p=w))
            U = U[idx]
            w = np.full(cap, 1.0 / float(cap), dtype=np.float64)
            sub = True
        return U, inv.astype(np.int64), w, sub

    def fwd_c(a, b):
        acc = None
        for m in models:
            eta = m(a, b)
            eta = eta - eta.mean(dim=-1, keepdim=True)
            acc = eta if acc is None else (acc + eta)
        return (acc / float(len(models))).double()

    U1e, inv1e, _, _ = uniq_w(z1_ev, None)
    U2e, inv2e, _, _ = uniq_w(z2_ev, None)
    U1r, _, w1r, s1 = uniq_w(z1_ref, max_ref_uniq)
    U2r, _, w2r, s2 = uniq_w(z2_ref, max_ref_uniq)
    is_approx = bool(s1 or s2)

    for m in models:
        m.eval()
    with torch.no_grad():
        z1e_t = torch.as_tensor(U1e, dtype=torch.float32, device=device)
        z2r_t = torch.as_tensor(U2r, dtype=torch.float32, device=device)
        w2r_t = torch.as_tensor(w2r, dtype=torch.float64, device=device)
        A, B = z1e_t.shape[0], z2r_t.shape[0]
        row_e = np.empty((A, K), dtype=np.float64)
        step = max(1, max_pairs // max(1, B))
        for s in range(0, A, step):
            r = min(step, A - s)
            row_e[s:s + r] = torch.einsum(
                "rbk,b->rk",
                fwd_c(z1e_t[s:s + r].repeat_interleave(B, dim=0), z2r_t.repeat(r, 1)).reshape(r, B, K),
                w2r_t,
            ).cpu().numpy()

        z1r_t = torch.as_tensor(U1r, dtype=torch.float32, device=device)
        z2e_t = torch.as_tensor(U2e, dtype=torch.float32, device=device)
        w1r_t = torch.as_tensor(w1r, dtype=torch.float64, device=device)
        Ar, Be = z1r_t.shape[0], z2e_t.shape[0]
        col_e = np.empty((Be, K), dtype=np.float64)
        step = max(1, max_pairs // max(1, Ar))
        for s in range(0, Be, step):
            r = min(step, Be - s)
            col_e[s:s + r] = torch.einsum(
                "rak,a->rk",
                fwd_c(z1r_t.repeat(r, 1), z2e_t[s:s + r].repeat_interleave(Ar, dim=0)).reshape(r, Ar, K),
                w1r_t,
            ).cpu().numpy()

        grand = np.zeros(K, dtype=np.float64)
        step = max(1, max_pairs // max(1, B))
        for s in range(0, Ar, step):
            r = min(step, Ar - s)
            rm = torch.einsum(
                "rbk,b->rk",
                fwd_c(z1r_t[s:s + r].repeat_interleave(B, dim=0), z2r_t.repeat(r, 1)).reshape(r, B, K),
                w2r_t,
            ).cpu().numpy()
            grand += (w1r[s:s + r, None] * rm).sum(axis=0)
    return row_e[inv1e] + col_e[inv2e] - grand[None, :], is_approx


def main() -> None:
    import torch
    from torch import nn
    from torch.nn import functional as F
    from acmmm.paper_a import a2s7e_models as M7E

    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    priv = c.read_json(c.S8B_STAGE / "manifests_v1/nested_splits_private_v1.json")["datasets"]
    nn_root = c.S8B_STAGE / "runs_neural_v1"
    cvx_root = c.S8B_STAGE / "runs_cvx_v1"

    def make_model(arch: str, K: int, iseed: int):
        torch.manual_seed(int(iseed)); np.random.seed(int(iseed))
        mod = M7E.NeuralFusion(arch, d=c.DIM, h=64, hf=128, lrtf_rank=16, lrtf_out=32, mif_out=16, device=device)
        if K != 2:
            if arch == "MIF":
                mod.head = nn.Linear(16, K)
            else:
                mod.head1 = nn.Linear(64, K); mod.head2 = nn.Linear(64, K)
        return mod.to(device)

    def refit_one(arch: str, K: int, Z1t, Z2t, yt, lr: float, wd: float, epochs: int, iseed: int):
        mod = make_model(arch, K, iseed)
        tx1 = torch.as_tensor(Z1t, dtype=torch.float32, device=device)
        tx2 = torch.as_tensor(Z2t, dtype=torch.float32, device=device)
        ty = torch.as_tensor(yt, dtype=torch.int64, device=device)
        opt = torch.optim.AdamW(mod.parameters(), lr=float(lr), weight_decay=float(wd))
        rng_b = torch.Generator(device="cpu").manual_seed(int(iseed) + 777)
        n = int(ty.numel()); bs = min(256, n)
        for _ in range(int(epochs)):
            mod.train()
            pm = torch.randperm(n, generator=rng_b)
            for s in range(0, n, bs):
                idx = pm[s:s + bs].to(device)
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(mod(tx1[idx], tx2[idx]), ty[idx]).backward()
                opt.step()
        return mod

    out_tasks: dict[str, Any] = {}
    for task in c.TASKS:
        X1, X2, y, groups = c.load_task_arrays(task)
        K = c.TASK_K[task]
        g_to_r: dict[str, list[int]] = {}
        for i, g in enumerate(groups.tolist()):
            g_to_r.setdefault(str(g), []).append(i)

        f_rows = []
        max_replay_diff = 0.0
        any_approx = False
        for fobj in priv[task]["outer_folds"]:
            f = int(fobj["fold"])
            bobj = fobj["orderings"]["0"]["100"]
            sel_r = np.array([i for g in bobj["selected_groups"] for i in g_to_r[g]], dtype=np.int64)
            ev_r = np.array([i for g in fobj["eval_groups"] for i in g_to_r[g]], dtype=np.int64)
            Z1t, Z2t, Z1e, Z2e, _ = c.preprocess_pair_train_only(X1[sel_r], X2[sel_r], X1[ev_r], X2[ev_r], c.DIM)
            ye, ge = y[ev_r], groups[ev_r]

            jn = c.read_json(nn_root / task / f"f{f}_o0_b100.json")
            nz_n = np.load(nn_root / task / f"f{f}_o0_b100.npz", allow_pickle=False)
            jc = c.read_json(cvx_root / task / f"f{f}_o0_b100.json")
            r_prev = float(jc["models"]["PREV"]["metrics"]["group_nll"])

            # Refit MIF (3 inits) and NL_ADD (init 42 for exact additive identity control)
            hp_m = jn["models"]["MIF_SINGLE"]
            mif_mods = [refit_one("MIF", K, Z1t, Z2t, y[sel_r], hp_m["selected_lr"], hp_m["selected_wd"], hp_m["selected_epochs"], s) for s in c.INIT_SEEDS]
            hp_a = jn["models"]["NL_ADD_SINGLE"]
            add_mod0 = refit_one("NL_ADD", K, Z1t, Z2t, y[sel_r], hp_a["selected_lr"], hp_a["selected_wd"], hp_a["selected_epochs"], 42)

            # Verify refit fidelity against saved S8B logits
            with torch.no_grad():
                for s, mod in zip(c.INIT_SEEDS, mif_mods):
                    mod.eval()
                    L_chk = mod(torch.as_tensor(Z1e, dtype=torch.float32, device=device), torch.as_tensor(Z2e, dtype=torch.float32, device=device)).cpu().numpy().astype(np.float64)
                    L_chk -= L_chk.mean(axis=1, keepdims=True)
                    max_replay_diff = max(max_replay_diff, float(np.max(np.abs(L_chk - nz_n[f"MIF_init{s}"]))))

            # Compute D1 (train ref) & D2 (eval ref) EMAP for MIF_SINGLE, MIF_ENS3, and NL_ADD identity control
            l_d1_s, l_d2_s = [], []
            for s, mod in zip(c.INIT_SEEDS, mif_mods):
                Lf = nz_n[f"MIF_init{s}"]
                rf = float(c.metrics_from_logits(Lf, ye, ge)["group_nll"])
                L1, ap1 = _emap_multiclass_torch([mod], K, Z1e, Z2e, Z1t, Z2t, device, seed=8840 + f)
                L2, ap2 = _emap_multiclass_torch([mod], K, Z1e, Z2e, Z1e, Z2e, device, seed=8850 + f)
                any_approx = any_approx or ap1 or ap2
                l_d1_s.append(float(c.metrics_from_logits(L1, ye, ge)["group_nll"]) - rf)
                l_d2_s.append(float(c.metrics_from_logits(L2, ye, ge)["group_nll"]) - rf)

            Lf_ens = nz_n["MIF_ENS3"]
            rf_ens = float(c.metrics_from_logits(Lf_ens, ye, ge)["group_nll"])
            L1_e, ap1e = _emap_multiclass_torch(mif_mods, K, Z1e, Z2e, Z1t, Z2t, device, seed=8840 + f)
            L2_e, ap2e = _emap_multiclass_torch(mif_mods, K, Z1e, Z2e, Z1e, Z2e, device, seed=8850 + f)
            any_approx = any_approx or ap1e or ap2e
            ld1_ens = float(c.metrics_from_logits(L1_e, ye, ge)["group_nll"]) - rf_ens
            ld2_ens = float(c.metrics_from_logits(L2_e, ye, ge)["group_nll"]) - rf_ens

            # Additive identity control (NL_ADD init 42)
            rf_a0 = float(c.metrics_from_logits(nz_n["NL_ADD_init42"], ye, ge)["group_nll"])
            La1, _ = _emap_multiclass_torch([add_mod0], K, Z1e, Z2e, Z1t, Z2t, device, seed=8840 + f)
            add_id_err = abs(float(c.metrics_from_logits(La1, ye, ge)["group_nll"]) - rf_a0)

            r_m_s = float(hp_m["metrics"]["group_nll"])
            r_a_s = float(hp_a["metrics"]["group_nll"])
            r_a_e = float(jn["models"]["NL_ADD_ENS3"]["metrics"]["group_nll"])
            j_m = float(np.mean([float(c.metrics_from_logits(nz_n[f"MIF_init{s}"], ye, ge)["group_nll"]) for s in c.INIT_SEEDS]) - rf_ens)

            f_rows.append({
                "fold": f,
                "L_D1_MIF_SINGLE": float(np.mean(l_d1_s)),
                "L_D2_MIF_SINGLE": float(np.mean(l_d2_s)),
                "L_D1_MIF_ENS3": ld1_ens,
                "L_D2_MIF_ENS3": ld2_ens,
                "U_SINGLE": r_a_s - r_m_s,
                "U_ENS": r_a_e - rf_ens,
                "V_MIF_SINGLE": r_prev - r_m_s,
                "V_MIF_ENS3": r_prev - rf_ens,
                "J_MIF": j_m,
                "add_identity_abs_L_D1": float(add_id_err),
            })

        out_tasks[task] = {
            "max_refit_logit_diff": max_replay_diff,
            "used_marginal_subsample_gt200": any_approx,
            "mean": {k: float(np.mean([r[k] for r in f_rows])) for k in f_rows[0] if k != "fold"},
            "max_add_identity_abs_L_D1": float(max(r["add_identity_abs_L_D1"] for r in f_rows)),
            "folds": f_rows,
        }
        print(f"[EMAP] {task} L_D1_s={out_tasks[task]['mean']['L_D1_MIF_SINGLE']:+.4f} U_s={out_tasks[task]['mean']['U_SINGLE']:+.4f} add_err={out_tasks[task]['max_add_identity_abs_L_D1']:.2e} replay={max_replay_diff:.2e}", flush=True)

    receipt = {
        "schema_version": "paper_a_a2s8c_gate4_emap_v1",
        "status": "A2S8C_GATE4_EMAP_COMPLETE",
        "date": "2026-12-25",
        "device": str(device),
        "budget_pct": 100,
        "ordering": 0,
        "caveat": "Product-marginal EMAP evaluates unsupported cross-modal combinations; L > 0 measures interaction reliance and does NOT imply predictive utility U > 0.",
        "tasks": out_tasks,
        "elapsed_s": float(time.time() - t0),
    }
    c.write_json(c.PUBLIC_RECEIPT_DIR / "A2S8C_GATE4_EMAP_RECEIPT.json", receipt)
    print(json.dumps({"status": receipt["status"], "tasks": {t: v["mean"] for t, v in out_tasks.items()}}, indent=2))


if __name__ == "__main__":
    main()
