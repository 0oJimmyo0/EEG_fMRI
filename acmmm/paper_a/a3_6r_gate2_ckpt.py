"""A3-6R Gate 2 supplemental: checkpoint-level diagnostics (separate from training).

For each of the 20 Gate-2 representative cells, evaluate the frozen selected
checkpoint (saved for seed42; deterministically re-derived from the historical
selected lr/pen for other seeds with logits verified against the Gate-2 plain
replay) on val_sel, val_cal, eval. Reports gate/hinge/dominance/synergy
diagnostic terms computed on clean features; labels are used only for
diagnostic NLL/accuracy/gate terms, never for selection.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(WORKTREE, "acmmm/paper_a") not in sys.path:
    sys.path.insert(0, os.path.join(WORKTREE, "acmmm/paper_a"))
import a3_6r_common as COM  # noqa: E402
from a3_5_mscr_core import MSCRModel  # noqa: E402
import a3_6r_gate2 as G2  # noqa: E402

STAGE = COM.A36R_STAGE
OUT_DIR = os.path.join(STAGE, "gate2", "checkpoint")
WEIGHT_DIR = os.path.join(STAGE, "weights_gate2")
RECEIPTS = os.path.join(WORKTREE, "acmmm/paper_a/receipts")


def split_diag(model, cfg, x1, x2, y, seed, offset):
    device = next(model.parameters()).device
    x1t = torch.as_tensor(x1, dtype=torch.float32, device=device)
    x2t = torch.as_tensor(x2, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y, dtype=torch.long, device=device)
    model.eval()
    with torch.no_grad():
        joint, u1, u2, z1, z2 = model.forward_components(x1t, x2t)
        logits = model.forward_logits(x1t, x2t)
        gen = torch.Generator(device=device).manual_seed(int(seed) + 400003 + int(offset))
        terms = G2.mscr_terms_permuted_diag(z1.detach(), z2.detach(), u1.detach(), u2.detach(),
                                           yt, model.fuse, cfg, gen, need_diag=True)
        diag = terms.pop("_diag")
        ce = torch.nn.functional.cross_entropy(logits, yt).item()
        acc = float((logits.argmax(1) == yt).float().mean().item())
    return {
        "nll": float(ce), "acc": float(acc),
        "logits": logits.cpu().numpy().astype(np.float64),
        "dom": float(terms["fsr_dom"].item()), "syn": float(terms["fsr_syn"].item()),
        "s1": float(terms["fsr_s1"].item()), "s2": float(terms["fsr_s2"].item()),
        "l12": float(terms["fsr_l12"].item()), "lref": float(terms["fsr_lref"].item()),
        "gate": float(terms["fsr_gate"].item()),
        "gate_mean_from_diag": float(diag["gate_mean"]), "gate_std": float(diag["gate_std"]),
        "gate_gt_half_frac": float(diag["gate_gt_half_frac"]),
        "syn_active_frac": float(diag["syn_active_frac"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    t0 = time.time()
    cells = G2.CELLS_G2
    summary = {}
    max_replay_logit_err = 0.0
    for (seed, dom, mp, budget, task) in cells:
        cp = os.path.join(OUT_DIR, f"seed{seed}", f"{dom}_{mp}_{budget}_{task}.npz")
        if os.path.exists(cp) and not args.overwrite:
            continue
        hm = G2.hist_meta(seed, dom, mp, budget, task)
        data = COM.get_cell_arrays(seed, dom, mp, budget, task)
        cfg = G2.CORE.ARM_CONFIGS["MSCR_FULL"]
        model = MSCRModel(d_in=data["x1_tr"].shape[1], h=64, n_cls=3).to(device)
        wpath = os.path.join(WEIGHT_DIR, f"seed{seed}", f"{dom}_{mp}_{budget}_{task}.pt")
        if os.path.exists(wpath):
            model.load_state_dict(torch.load(wpath, map_location=device))
            state_src = "saved_seed42_weights"
        else:
            r = G2.train_candidate(seed, dom, mp, budget, task, "MSCR_FULL", hm["lr"], hm["pen"], args.device,
                                   mode="plain", save_history=False)
            model.load_state_dict(r["_state_dict"])
            state_src = "deterministic_retrain_selected_candidate"
        outs = {}
        for tag, off in (("vs", 0), ("vc", 1), ("ev", 2)):
            x1, x2, y = data[f"x1_{tag}"], data[f"x2_{tag}"], data[f"y_{tag}"]
            d = split_diag(model, cfg, x1, x2, y, seed, off)
            for k, v in d.items():
                if k != "logits":
                    outs[f"{tag}_{k}"] = v
            if tag == "ev":
                outs["logits_ev"] = d["logits"]
                outs["y_ev"] = y
                rp = np.load(os.path.join(STAGE, "gate2", "replay", f"seed{seed}", f"{dom}_{mp}_{budget}_{task}.npz"))
                err = float(np.max(np.abs(d["logits"] - rp["logits_ev"].astype(np.float64))))
                max_replay_logit_err = max(max_replay_logit_err, err)
                outs["replay_logit_max_err"] = err
                outs["matches_replay"] = bool(err <= 1e-5 and int(rp["epoch"]) == int(hm["epoch"]))
        outs.update({"seed": seed, "domain": dom, "mapping": mp, "budget": budget, "task": task,
                     "lr": hm["lr"], "pen": hm["pen"], "selected_epoch": hm["epoch"],
                     "state_source": state_src})
        COM.save_npz_atomic(cp, outs)
        summary[f"seed{seed}_{dom}_{task}"] = {
            "selected_epoch": hm["epoch"], "state_source": state_src,
            "replay_logit_max_err": outs["replay_logit_max_err"],
            "ev_gate": outs["ev_gate"], "ev_syn_active_frac": outs["ev_syn_active_frac"],
            "vs_gate": outs["vs_gate"], "vs_syn_active_frac": outs["vs_syn_active_frac"],
            "vc_gate": outs["vc_gate"], "vc_syn_active_frac": outs["vc_syn_active_frac"],
            "ev_nll": outs["ev_nll"], "vs_nll": outs["vs_nll"], "vc_nll": outs["vc_nll"],
            "ev_acc": outs["ev_acc"], "vs_acc": outs["vs_acc"], "vc_acc": outs["vc_acc"],
        }
        print(f"[G2 ckpt seed{seed} {dom} {task}] ep={hm['epoch']} gate(vs/vc/ev)={outs['vs_gate']:.4f}/{outs['vc_gate']:.4f}/{outs['ev_gate']:.4f} matched={outs['matches_replay']} err={outs['replay_logit_max_err']:.2e} t={time.time()-t0:.1f}s", flush=True)
    n_files = len([f for r, d, fs in os.walk(OUT_DIR) for f in fs if f.endswith(".npz")]) if os.path.exists(OUT_DIR) else 0
    rec = {"schema_version": "paper_a_a3_6r_gate2_checkpoint_v1",
           "status": "A3_6R_GATE2_CHECKPOINT_VERIFIED" if (n_files == 20 and max_replay_logit_err <= 1e-5) else "A3_6R_GATE2_CHECKPOINT_FAILED",
           "n_files": n_files, "expected": 20, "max_replay_logit_err": max_replay_logit_err,
           "summary": summary, "elapsed_s": time.time() - t0}
    os.makedirs(RECEIPTS, exist_ok=True)
    json.dump(rec, open(os.path.join(RECEIPTS, "A3_6R_GATE2_CHECKPOINT_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": rec["status"], "n_files": n_files, "max_err": max_replay_logit_err}, indent=2))


if __name__ == "__main__":
    main()
