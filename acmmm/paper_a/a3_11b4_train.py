"""A3-11B4 Steps 4–6 — Controlled supervision scaling (B60/B120/B240/B480), Schedules A & B, controls.

Primary predeclared arm: Schedule A (fixed exposure: 160 updates x 1920 pairs = 307,200 pres/run),
B480 (480 blocks / 3,840 recs / 15,360 directed pairs), fixed B3 60-block PCA128, FUSE2 vs ADD2.
Secondary: refit fit-only PCA128 within each budget + Schedule B (fixed 20 epochs, batch_size=1920).
Controls: strict_0ms PCA128 vs real_pre200ms PCA128 (B60), B3 full-batch continuity replay,
audio/video word probes, privileged posterior matching, timing & nuisance probes, unimodal baselines.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
if P not in sys.path:
    sys.path.insert(0, P)

import a3_11a_r3_build as r3
import a3_11b1_train as b1t
import a3_11b2_train_and_diagnose as b2t
import a3_11b3_train_and_select as b3t

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B3 = os.path.join(DATA, "paper_a-a3_11b3")
B4 = os.path.join(DATA, "paper_a-a3_11b4")
MAN_PATH = os.path.join(B4, "nested_inventories_b4_v1.json")
FEAT_B4_PATH = os.path.join(B4, "features", "b4_all_features_private.npz")
FEAT_B3_PATH = os.path.join(B3, "features", "audio_crops_mean6_9_b3.npz")
RUNS_B4 = os.path.join(B4, "runs")
PROTO_PATH = os.path.join(P, "A3_11B4_FROZEN_PROTOCOL.json")

BUDGETS = ["B60", "B120", "B240", "B480"]
BATCH_SIZE = 1920
FIXED_UPDATES_A = 160  # 160 * 1920 = 307,200 presentations/run
FIXED_EPOCHS_B = 20
SEEDS = [42, 1027, 3407, 67, 666]
TARGETS = ["cmd_mismatch", "col_mismatch"]
CMDS = ["bin", "lay", "place", "set"]
COLS = ["blue", "green", "red", "white"]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_sup(blks: list[dict], raw_media: dict, feat_idx: dict) -> dict:
    rows = []
    for blk in blks:
        q0, q1 = r3.make_supports(blk, raw_media)
        for r in q0 + q1:
            ak = (r["audio"]["spk"], r["audio"]["code"])
            vk = (r["video"]["spk"], r["video"]["code"])
            am = raw_media[ak]
            vm = raw_media[vk]
            rows.append({
                "spk": r["audio"]["spk"],
                "a_idx": feat_idx[ak],
                "v_idx": feat_idx[vk],
                "cmd_mismatch": int(r["audio"]["cmd"] != r["video"]["cmd"]),
                "col_mismatch": int(r["audio"]["col"] != r["video"]["col"]),
                "timing": [
                    float(am["cmd_col_dur_s"]), float(vm["cmd_col_dur_s"]),
                    float(am["gap_col_to_prep_s"]), float(vm["gap_col_to_prep_s"]),
                    abs(float(am["cmd_col_dur_s"]) - float(vm["cmd_col_dur_s"])),
                    abs(float(am["gap_col_to_prep_s"]) - float(vm["gap_col_to_prep_s"])),
                ],
                "nuisance": [
                    float(r["audio"]["prep"] == r["video"]["prep"]),
                    float(r["audio"]["let"] == r["video"]["let"]),
                    float(r["audio"]["dig"] == r["video"]["dig"]),
                    float(r["audio"]["adv"] == r["video"]["adv"]),
                ],
            })
    return {
        "spk": np.array([x["spk"] for x in rows]),
        "a_idx": np.array([x["a_idx"] for x in rows], dtype=np.int64),
        "v_idx": np.array([x["v_idx"] for x in rows], dtype=np.int64),
        "cmd_mismatch": np.array([x["cmd_mismatch"] for x in rows], dtype=np.int64),
        "col_mismatch": np.array([x["col_mismatch"] for x in rows], dtype=np.int64),
        "timing": np.array([x["timing"] for x in rows], dtype=np.float32),
        "nuisance": np.array([x["nuisance"] for x in rows], dtype=np.float32),
    }


def make_balanced_batch_indices(n_total: int, batch_size: int, n_updates: int, seed: int) -> list[np.ndarray]:
    """Complete block-balanced permutation cycling (exact speaker exposure every epoch!)."""
    rng = np.random.default_rng(seed)
    batches = []
    buf = np.array([], dtype=np.int64)
    while len(batches) < n_updates:
        if len(buf) < batch_size:
            perm = rng.permutation(n_total)
            buf = np.concatenate([buf, perm])
        batches.append(buf[:batch_size])
        buf = buf[batch_size:]
    return batches


def train_minibatch_arm(
    arm: str,
    xv_tr: torch.Tensor,
    xa_tr: torch.Tensor,
    y_tr: torch.Tensor,
    xv_dv: torch.Tensor,
    xa_dv: torch.Tensor,
    batches: list[np.ndarray],
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    b1t.set_seed(seed)
    model = b2t.make_asym_model(arm, d_v=int(xv_tr.shape[1]), d_a=int(xa_tr.shape[1]), h=64).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4, fused=(device.type == "cuda"))
    model.train()
    for b_idx in batches:
        bi = torch.from_numpy(b_idx).to(device)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(xv_tr[bi], xa_tr[bi]), y_tr[bi])
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        tr_l = model(xv_tr, xa_tr)
        dv_l = model(xv_dv, xa_dv)
        tr_s = (tr_l[:, 1] - tr_l[:, 0]).cpu().numpy().astype(np.float64)
        dv_s = (dv_l[:, 1] - dv_l[:, 0]).cpu().numpy().astype(np.float64)
    return tr_s, dv_s


def eval_arm_group(
    arm_list: list[str],
    A_std: np.ndarray,
    V_std: np.ndarray,
    fit_sup: dict,
    dev_sup: dict,
    n_updates: int,
    seeds: list[int],
    device: torch.device,
    tag: str,
    saved_logits: dict,
) -> dict:
    xa_tr = torch.from_numpy(A_std[fit_sup["a_idx"]]).to(device)
    xv_tr = torch.from_numpy(V_std[fit_sup["v_idx"]]).to(device)
    xa_dv = torch.from_numpy(A_std[dev_sup["a_idx"]]).to(device)
    xv_dv = torch.from_numpy(V_std[dev_sup["v_idx"]]).to(device)
    n_tr = len(fit_sup["spk"])
    out = {"n_updates": n_updates, "presentations": n_updates * BATCH_SIZE, "targets": {}, "gates": {}}
    for target in TARGETS:
        y_tr_np = fit_sup[target]
        y_dv_np = dev_sup[target]
        y_tr_t = torch.from_numpy(y_tr_np).to(device)
        out["targets"][target] = {}
        for arm in arm_list:
            srows = []
            for seed in seeds:
                batches = make_balanced_batch_indices(n_tr, BATCH_SIZE, n_updates, seed + (1000 if target == "col_mismatch" else 0))
                tr_s, dv_s = train_minibatch_arm(arm, xv_tr, xa_tr, y_tr_t, xv_dv, xa_dv, batches, seed, device)
                tr_m, _ = b1t.speaker_macro_metrics(y_tr_np, tr_s, fit_sup["spk"])
                dv_m, dv_ps = b1t.speaker_macro_metrics(y_dv_np, dv_s, dev_sup["spk"])
                srows.append({"tr": tr_m, "dv": dv_m, "ps": dv_ps, "gap": tr_m["auroc"] - dv_m["auroc"]})
                saved_logits[f"{tag}__{arm}__{target}__seed{seed}__dv"] = dv_s
            out["targets"][target][arm] = {
                "dev_auroc": float(np.mean([r["dv"]["auroc"] for r in srows])),
                "dev_auroc_sd": float(np.std([r["dv"]["auroc"] for r in srows])),
                "dev_acc": float(np.mean([r["dv"]["acc"] for r in srows])),
                "dev_nll": float(np.mean([r["dv"]["nll"] for r in srows])),
                "dev_u": float(np.mean([r["dv"]["u"] for r in srows])),
                "train_auroc": float(np.mean([r["tr"]["auroc"] for r in srows])),
                "train_dev_gap": float(np.mean([r["gap"] for r in srows])),
                "per_speaker_auroc": {
                    sp: float(np.mean([r["ps"][sp]["auroc"] for r in srows]))
                    for sp in sorted(set(str(x) for x in dev_sup["spk"]), key=lambda x: int(x[1:]))
                },
                "per_seed_auroc": [float(r["dv"]["auroc"]) for r in srows],
            }
        if "FUSE2" in out["targets"][target] and "ADD2" in out["targets"][target]:
            f2 = out["targets"][target]["FUSE2"]
            a2 = out["targets"][target]["ADD2"]
            da = f2["dev_auroc"] - a2["dev_auroc"]
            out["targets"][target]["FUSE2_minus_ADD2"] = {"dev_auroc": da, "dev_u": f2["dev_u"] - a2["dev_u"]}
            out["gates"][target] = {
                "fuse2_auroc_ge_080": f2["dev_auroc"] >= 0.80,
                "fuse2_minus_add2_ge_010": da >= 0.10,
                "fuse2_u_gt_0": f2["dev_u"] > 0.0,
                "primary_pass": (f2["dev_auroc"] >= 0.80) and (da >= 0.10) and (f2["dev_u"] > 0.0),
            }
    return out


def fit_only_pca_transform(A_raw: np.ndarray, V_raw: np.ndarray, fit_rec_mask: np.ndarray, pca_k: int = 128) -> tuple[np.ndarray, np.ndarray]:
    A_std = b3t.apply_fit_only_pca(A_raw[fit_rec_mask], A_raw, pca_k)
    mu_v = V_raw[fit_rec_mask].mean(0)
    sd_v = V_raw[fit_rec_mask].std(0) + 1e-6
    V_std = ((V_raw - mu_v) / sd_v).astype(np.float32)
    return A_std, V_std


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(args.device)
    os.makedirs(RUNS_B4, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    man = json.load(open(MAN_PATH))
    fb4 = np.load(FEAT_B4_PATH, allow_pickle=False)
    fb3 = np.load(FEAT_B3_PATH, allow_pickle=False)
    spks_arr = fb4["spks"]
    codes_arr = fb4["codes"]
    roles_arr = fb4["roles"]
    feat_idx = {(str(s), str(c)): i for i, (s, c) in enumerate(zip(spks_arr, codes_arr))}
    raw_media = {(r["spk"], r["code"]): r for r in man["recordings"].values()}

    A_raw = fb4["audio_4bin"].astype(np.float32)
    V_raw = fb4["video_mean"].astype(np.float32)

    dev_sup = build_sup(man["dev_blocks"], raw_media, feat_idx)
    assert len(dev_sup["spk"]) == 576
    fit_sups = {}
    fit_rec_masks = {}
    for bk in BUDGETS:
        blks = man["inventories"][bk]
        fit_sups[bk] = build_sup(blks, raw_media, feat_idx)
        used = {(b["spk"], rc["code"]) for b in blks for cl in b["cells"].values() for rc in cl}
        fit_rec_masks[bk] = np.array([(str(s), str(c)) in used for s, c in zip(spks_arr, codes_arr)])

    seeds = [42] if args.replay else SEEDS
    saved_logits = {}

    # Fixed B3 60-block PCA128 + normalization (PRIMARY scaling transform!)
    A_b60_fix, V_b60_fix = fit_only_pca_transform(A_raw, V_raw, fit_rec_masks["B60"], pca_k=128)

    sched_a_fixed_pca = {}
    sched_b_fixed_pca = {}
    sched_a_refit_pca = {}
    word_probes_refit = {}
    pm_refit = {}

    dev_rec_mask = np.array([str(r) == "dev" for r in roles_arr])
    dev_rec_idx = np.where(dev_rec_mask)[0]
    dev_pos = {int(ri): p for p, ri in enumerate(dev_rec_idx)}
    da_pos = np.array([dev_pos[int(i)] for i in dev_sup["a_idx"]])
    dv_pos = np.array([dev_pos[int(i)] for i in dev_sup["v_idx"]])
    y_cmd_dv = np.array([CMDS.index(raw_media[(str(spks_arr[i]), str(codes_arr[i]))]["cmd"]) for i in dev_rec_idx])
    y_col_dv = np.array([COLS.index(raw_media[(str(spks_arr[i]), str(codes_arr[i]))]["col"]) for i in dev_rec_idx])

    for bk in BUDGETS:
        fs = fit_sups[bk]
        n_upd_b = (len(fs["spk"]) * FIXED_EPOCHS_B) // BATCH_SIZE  # 20, 40, 80, 160
        arms = ["AUDIO_ONLY", "VIDEO_ONLY", "ADD2", "FUSE2"] if bk == "B480" else ["ADD2", "FUSE2"]

        # Schedule A (fixed 160 updates = 307,200 pres/run), fixed B3 PCA128
        sched_a_fixed_pca[bk] = eval_arm_group(arms, A_b60_fix, V_b60_fix, fs, dev_sup, FIXED_UPDATES_A, seeds, device, f"sA_fix_{bk}", saved_logits)
        # Schedule B (fixed 20 epochs, minibatch 1920), fixed B3 PCA128
        sched_b_fixed_pca[bk] = eval_arm_group(["ADD2", "FUSE2"], A_b60_fix, V_b60_fix, fs, dev_sup, n_upd_b, seeds, device, f"sB_fix_{bk}", saved_logits)

        # Secondary: refit PCA128 + normalization within budget (Schedule A)
        A_ref, V_ref = fit_only_pca_transform(A_raw, V_raw, fit_rec_masks[bk], pca_k=128)
        sched_a_refit_pca[bk] = eval_arm_group(["ADD2", "FUSE2"], A_ref, V_ref, fs, dev_sup, FIXED_UPDATES_A, seeds, device, f"sA_ref_{bk}", saved_logits)

        # Word probes & privileged posterior matching per budget (refit PCA128)
        fit_rec_idx = np.where(fit_rec_masks[bk])[0]
        xa_r_tr = torch.from_numpy(A_ref[fit_rec_idx]).to(device)
        xa_r_dv = torch.from_numpy(A_ref[dev_rec_idx]).to(device)
        xv_r_tr = torch.from_numpy(V_ref[fit_rec_idx]).to(device)
        xv_r_dv = torch.from_numpy(V_ref[dev_rec_idx]).to(device)
        yc_tr = torch.tensor([CMDS.index(raw_media[(str(spks_arr[i]), str(codes_arr[i]))]["cmd"]) for i in fit_rec_idx], device=device)
        yk_tr = torch.tensor([COLS.index(raw_media[(str(spks_arr[i]), str(codes_arr[i]))]["col"]) for i in fit_rec_idx], device=device)
        wp_b, pm_b = {}, {}
        for target, yt_w, yd_w, name in (("cmd_mismatch", yc_tr, y_cmd_dv, "cmd"), ("col_mismatch", yk_tr, y_col_dv, "col")):
            ac_a, ac_v, pm_aucs = [], [], []
            for seed in seeds:
                _, pa_dv = b1t.train_word_classifier(xa_r_tr, yt_w, xa_r_dv, seed, device, use_mlp=True)
                _, pv_dv = b1t.train_word_classifier(xv_r_tr, yt_w, xv_r_dv, seed, device, use_mlp=True)
                ac_a.append(float(np.mean(pa_dv.argmax(1) == yd_w)))
                ac_v.append(float(np.mean(pv_dv.argmax(1) == yd_w)))
                pm_p = np.clip(1.0 - np.sum(pa_dv[da_pos] * pv_dv[dv_pos], axis=1), 1e-12, 1.0 - 1e-12)
                dv_s = np.log(pm_p / (1.0 - pm_p))
                pm_aucs.append(b1t.speaker_macro_metrics(dev_sup[target], dv_s, dev_sup["spk"])[0]["auroc"])
            wp_b[name] = {"audio_mlp_dev_acc": float(np.mean(ac_a)), "video_mlp_dev_acc": float(np.mean(ac_v))}
            pm_b[target] = {"pm_mlp_dev_auroc": float(np.mean(pm_aucs))}
        word_probes_refit[bk] = wp_b
        pm_refit[bk] = pm_b
        print(f"  [{bk}] sA_fix FUSE2 cmd={sched_a_fixed_pca[bk]['targets']['cmd_mismatch']['FUSE2']['dev_auroc']:.4f} col={sched_a_fixed_pca[bk]['targets']['col_mismatch']['FUSE2']['dev_auroc']:.4f} | sA_ref cmd={sched_a_refit_pca[bk]['targets']['cmd_mismatch']['FUSE2']['dev_auroc']:.4f} col={sched_a_refit_pca[bk]['targets']['col_mismatch']['FUSE2']['dev_auroc']:.4f}", flush=True)

    # Crop isolation control on B60: strict_0ms PCA128 vs real_pre200ms PCA128 (Schedule A)
    b3_map = {f"{str(s)}/{str(c)}": i for i, (s, c) in enumerate(zip(fb3["spks"], fb3["codes"]))}
    A_strict_b60 = np.zeros_like(A_raw)
    for i, (s, c) in enumerate(zip(spks_arr, codes_arr)):
        k = f"{str(s)}/{str(c)}"
        if k in b3_map:
            A_strict_b60[i] = fb3["strict_0ms__4bin"][b3_map[k]]
    A_strict_pca, V_strict_pca = fit_only_pca_transform(A_strict_b60, V_raw, fit_rec_masks["B60"], pca_k=128)
    crop_ctrl_strict = eval_arm_group(["ADD2", "FUSE2"], A_strict_pca, V_strict_pca, fit_sups["B60"], dev_sup, FIXED_UPDATES_A, seeds, device, "ctrl_strict_B60", saved_logits)

    # B3 continuity replay (full-batch 20 epochs on B60)
    b3_cont = b2t.run_suite(A_b60_fix, V_raw, fit_rec_masks["B60"], fit_sups["B60"], dev_sup, raw_media, spks_arr, codes_arr, device, seeds, "b3_cont", saved_logits)

    # Timing & nuisance controls on B480 (strictly no cmd/col/filename!)
    fs_big = fit_sups["B480"]
    t_mu, t_sd = fs_big["timing"].mean(0), fs_big["timing"].std(0) + 1e-6
    n_mu, n_sd = fs_big["nuisance"].mean(0), fs_big["nuisance"].std(0) + 1e-6
    t_tr, t_dv = ((fs_big["timing"] - t_mu) / t_sd).astype(np.float32), ((dev_sup["timing"] - t_mu) / t_sd).astype(np.float32)
    n_tr, n_dv = ((fs_big["nuisance"] - n_mu) / n_sd).astype(np.float32), ((dev_sup["nuisance"] - n_mu) / n_sd).astype(np.float32)
    controls = {}
    for target in TARGETS:
        y_tr_t = torch.from_numpy(fs_big[target]).to(device)
        controls[target] = {}
        for pname, xtr_np, xdv_np in (("timing_only", t_tr, t_dv), ("nuisance_only", n_tr, n_dv)):
            xt_tr, xt_dv = torch.from_numpy(xtr_np).to(device), torch.from_numpy(xdv_np).to(device)
            aucs, us = [], []
            for seed in seeds:
                b1t.set_seed(seed)
                pr = nn.Linear(xt_tr.shape[1], 2).to(device)
                opt = torch.optim.AdamW(pr.parameters(), lr=0.01, weight_decay=1e-4, fused=(device.type == "cuda"))
                for _ in range(100):
                    opt.zero_grad(set_to_none=True)
                    F.cross_entropy(pr(xt_tr), y_tr_t).backward()
                    opt.step()
                with torch.no_grad():
                    dv_s = (pr(xt_dv)[:, 1] - pr(xt_dv)[:, 0]).cpu().numpy()
                m, _ = b1t.speaker_macro_metrics(dev_sup[target], dv_s, dev_sup["spk"])
                aucs.append(m["auroc"]); us.append(m["u"])
                saved_logits[f"{pname}__{target}__seed{seed}__dv"] = dv_s
            controls[target][pname] = {"dev_auroc": float(np.mean(aucs)), "dev_u": float(np.mean(us)), "flag_gt_060": float(np.mean(aucs)) > 0.60}

    if args.replay:
        full = np.load(os.path.join(RUNS_B4, "all_logits_b4_private.npz"), allow_pickle=False)
        max_d = max(float(np.max(np.abs(full[k] - arr))) for k, arr in saved_logits.items())
        json.dump({"replay_n_arrays": len(saved_logits), "max_abs_diff": max_d}, open(os.path.join(R, "A3_11B4_TRAIN_REPLAY_RECEIPT.json"), "w"), indent=2)
        print(f"B4 TRAIN REPLAY max_abs_diff={max_d:.3e} over {len(saved_logits)} arrays")
        return

    logits_path = os.path.join(RUNS_B4, "all_logits_b4_private.npz")
    np.savez_compressed(
        logits_path,
        dev_spk=dev_sup["spk"],
        dev_cmd_mismatch=dev_sup["cmd_mismatch"],
        dev_col_mismatch=dev_sup["col_mismatch"],
        **saved_logits,
    )

    receipt = {
        "schema_version": "paper_a_a3_11b4_train_receipt_v1",
        "status": "A3_11B4_TRAIN_COMPLETE",
        "date": "2026-12-29",
        "device": str(device),
        "elapsed_s": round(time.time() - t0, 2),
        "peak_gpu_mib": round(float(torch.cuda.max_memory_allocated() / (1024 ** 2)), 2) if torch.cuda.is_available() else 0.0,
        "protocol_sha256": sha256_file(PROTO_PATH),
        "private_logits_sha256": sha256_file(logits_path),
        "primary_arm_predeclared": "sched_a_fixed_pca.B480",
        "primary_gates": sched_a_fixed_pca["B480"]["gates"],
        "sched_a_fixed_pca": sched_a_fixed_pca,
        "sched_b_fixed_pca": sched_b_fixed_pca,
        "sched_a_refit_pca": sched_a_refit_pca,
        "crop_control_strict_b60": crop_ctrl_strict,
        "b3_continuity_fullbatch_b60": b3_cont,
        "word_probes_refit_pca": word_probes_refit,
        "posterior_matching_refit_pca": pm_refit,
        "timing_and_nuisance_controls_b480": controls,
    }
    out_rcpt = os.path.join(R, "A3_11B4_TRAIN_RECEIPT.json")
    with open(out_rcpt, "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"Wrote {out_rcpt} (elapsed={receipt['elapsed_s']}s)")
    for t in TARGETS:
        f2 = sched_a_fixed_pca["B480"]["targets"][t]["FUSE2"]
        a2 = sched_a_fixed_pca["B480"]["targets"][t]["ADD2"]
        g = sched_a_fixed_pca["B480"]["gates"][t]
        print(f"  [PRIMARY B480 {t}] FUSE2 AUROC={f2['dev_auroc']:.4f} U={f2['dev_u']:+.4f} | ADD2={a2['dev_auroc']:.4f} | d={f2['dev_auroc']-a2['dev_auroc']:+.4f} | PASS={g['primary_pass']}")


if __name__ == "__main__":
    main()
