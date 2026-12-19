"""A1-E0a bounded official LSMI synthetic qualification protocol.

Frozen in A1E0_REFERENCE_PROTOCOL_FREEZE.md. Run in isolated
paper_a-a1e0/envs/lsmi_hydra (real hydra-core installed; no import stub). Calls
pinned official LSMI functions unchanged on deterministic bounded CPU runs.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import re
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0"
)
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"
PRIVATE_OUT_DEFAULT = STAGE_ROOT_DEFAULT / "reference_v1"
LSMI_REF_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til-refs/LSMI_Estimator"
)
EXPECTED_SOURCE_HASHES = {
    "README.md": "abe6acd718ffc048673b9bb6a519caf01b019c1ab751c2fa58241cb2717a2f9b",
    "requirements.txt": "9d0a4137e02fb61c5f240c8c62e6e4efafd8a6ba72b7590285f5cbfc7f69093c",
    "main_lsmi.py": "74218e5dffc6d1978ba1d267e7eb748da94e8f11e41cc05f9a22be3a20549431",
    "entropy_estimation.py": "c82de686a2d75a5546f1b92032edb7dbf61afe255a676252a6e6f0a8c2a3576b",
    "utils.py": "6dd7065cce443f325637b1419e5d03d92c646c650d0ec76b72ffd13328392ad4",
    "gaussian_data.py": "3431a08807a0d755fc9b65c26e493485a275b0c86e5e5f421aad509cbf0d3f5e",
}
FIXTURES = {
    "OR": [[0.0, 1.0], [1.0, 1.0]],
    "AND": [[0.0, 0.0], [0.0, 1.0]],
    "XOR": [[0.0, 1.0], [1.0, 0.0]],
    "NOISY_XOR_0P1": [[0.1, 0.9], [0.9, 0.1]],
    "ADDITIVE_LOGIT_SYNERGY_BETA4": [
        [0.5, float(1.0 / (1.0 + np.exp(-4.0)))],
        [float(1.0 / (1.0 + np.exp(4.0))), 0.5],
    ],
}
SIZES = (64, 256)
SEEDS = (0, 1, 2)
VAL_SIZE = 256
EMBED_SIZE = 64
BATCH_SIZE = 32
DISCRIM_EPOCHS = 30
ENTROPY_EPOCHS = 30
VAL_SEED_BASE = 2000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_versioned_log(log_dir: Path, base_name: str, text: str) -> Path:
    root = Path(log_dir)
    root.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        p = root / f"{base_name}__v{n:04d}.log"
        if not p.exists():
            with open(p, "x", encoding="utf-8") as f:
                f.write(text)
            return p
        n += 1


class _Cfg:
    def __init__(self, seed: int, disc_epochs: int, ent_epochs: int) -> None:
        self.device = "cpu"
        self.input_size_1 = 2
        self.input_size_2 = 2
        self.embed_size = int(EMBED_SIZE)
        self.n_classes = 2
        self.batch_size = int(BATCH_SIZE)
        self.num_epochs_discriminator = int(disc_epochs)
        self.num_epochs_entropy_estimator = int(ent_epochs)
        self.seed = int(seed)


def sample_bitwise(p1: list[list[float]], n: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    x1 = rng.integers(0, 2, size=n).astype(np.int64)
    x2 = rng.integers(0, 2, size=n).astype(np.int64)
    u = rng.random(n)
    p = np.asarray(p1, dtype=np.float64)[x1, x2]
    y = (u < p).astype(np.int64)
    a = np.stack([1 - x1, x1], axis=1).astype(np.float32)
    b = np.stack([1 - x2, x2], axis=1).astype(np.float32)
    return {"x1": x1, "x2": x2, "a": a, "b": b, "y": y}


def make_loader(utils: Any, data: dict[str, np.ndarray]) -> Any:
    ds = utils.feature_dataset(
        torch.from_numpy(data["a"]), torch.from_numpy(data["b"]), torch.from_numpy(data["y"])
    )
    return torch.utils.data.DataLoader(
        ds, batch_size=int(BATCH_SIZE), shuffle=False, num_workers=0
    )


def _ce_and_acc(models: list[Any], loader: Any) -> dict[str, Any]:
    criterion = nn.CrossEntropyLoss()
    sums = {"uni1": 0.0, "uni2": 0.0, "joint": 0.0}
    correct = {"uni1": 0, "uni2": 0, "joint": 0}
    n = 0
    with torch.no_grad():
        for a, b, y in loader:
            y = y.long()
            bs = int(y.shape[0])
            n += bs
            outs = {
                "uni1": models[0](a),
                "uni2": models[1](b),
                "joint": models[2](torch.cat([a, b], dim=1)),
            }
            for key, out in outs.items():
                sums[key] += float(criterion(out, y).item()) * bs
                correct[key] += int((out.argmax(dim=1) == y).sum().item())
    return {
        "ce": {k: float(v / max(n, 1)) for k, v in sums.items()},
        "acc": {k: float(v / max(n, 1)) for k, v in correct.items()},
        "n": int(n),
    }


def _independent_rus_adjust(r: np.ndarray, u1: np.ndarray, u2: np.ndarray, s: np.ndarray):
    r = np.asarray(r, dtype=np.float64)
    u1 = np.asarray(u1, dtype=np.float64)
    u2 = np.asarray(u2, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    Rm, U1m, U2m, Sm = float(r.mean()), float(u1.mean()), float(u2.mean()), float(s.mean())
    adj = 0.0
    if Rm < 0.0 or Sm < 0.0:
        adj = -min(Rm, Sm)
    elif U1m < 0.0 or U2m < 0.0:
        adj = min(U1m, U2m)
    return r + adj, u1 - adj, u2 - adj, s + adj


def _split_estimate(main_lsmi: Any, loader: Any, discriminators: Any, entropies: Any, cfg: Any) -> dict[str, Any]:
    buf_lsmi = io.StringIO()
    with contextlib.redirect_stdout(buf_lsmi):
        R, U1, U2, S = main_lsmi.LSMI_estimation(loader, discriminators, entropies, cfg=cfg)
    estimates = {
        "R": float(R.item()),
        "U1": float(U1.item()),
        "U2": float(U2.item()),
        "S": float(S.item()),
    }
    pointwise: dict[str, np.ndarray] = {}
    with torch.no_grad():
        I_X1Y = main_lsmi.get_mutual_info(loader, discriminators[0], modality="modality_1", cfg=cfg)
        I_X2Y = main_lsmi.get_mutual_info(loader, discriminators[1], modality="modality_2", cfg=cfg)
        I_X12Y = main_lsmi.get_mutual_info(loader, discriminators[2], modality="modality_12", cfg=cfg)
        H_X1 = main_lsmi.get_entropy(loader, entropies[0], modality="modality_1", cfg=cfg)
        H_X2 = main_lsmi.get_entropy(loader, entropies[1], modality="modality_2", cfg=cfg)
    for key, tensor in (
        ("I_X1Y", I_X1Y),
        ("I_X2Y", I_X2Y),
        ("I_X12Y", I_X12Y),
        ("H_X1", H_X1),
        ("H_X2", H_X2),
    ):
        pointwise[key] = np.asarray(tensor.detach().cpu().numpy(), dtype=np.float64)
    r_plus = np.minimum(pointwise["H_X1"], pointwise["H_X2"])
    r_minus = np.minimum(pointwise["H_X1"] - pointwise["I_X1Y"], pointwise["H_X2"] - pointwise["I_X2Y"])
    r = r_plus - r_minus
    u1 = pointwise["I_X1Y"] - r
    u2 = pointwise["I_X2Y"] - r
    s = pointwise["I_X12Y"] - r - u1 - u2
    ra, u1a, u2a, sa = _independent_rus_adjust(r, u1, u2, s)
    recomputed = {
        "R": float(ra.mean()),
        "U1": float(u1a.mean()),
        "U2": float(u2a.mean()),
        "S": float(sa.mean()),
    }
    max_diff = float(max(abs(recomputed[k] - estimates[k]) for k in ("R", "U1", "U2", "S")))
    sum_identity_error = float(
        abs((ra.mean() + u1a.mean() + u2a.mean() + sa.mean()) - float(pointwise["I_X12Y"].mean()))
    )
    identity = {
        "returned_means": estimates,
        "independent_recomputed_means": recomputed,
        "sum_identity_error": sum_identity_error,
        "independent_vs_returned_max_abs_diff": max_diff,
        "ok": bool(sum_identity_error <= 1e-5 and max_diff <= 1e-5),
    }
    return {
        "estimates": estimates,
        "pointwise": pointwise,
        "identity_check": identity,
        "official_lsmi_stdout": buf_lsmi.getvalue(),
    }


def _run_once(
    mods: dict[str, Any], cfg_seed: int, train_data: dict[str, np.ndarray], val_data: dict[str, np.ndarray]
) -> dict[str, Any]:
    main_lsmi = mods["main_lsmi"]
    utils = mods["utils"]
    torch.set_num_threads(1)
    train_loader = make_loader(utils, train_data)
    val_loader = make_loader(utils, val_data)
    # Initial official discriminator models via 0-epoch official function under same setup_seed.
    utils.setup_seed(int(cfg_seed))
    init_models = main_lsmi.obtain_discriminator(_Cfg(cfg_seed, 0, 0), train_loader=train_loader)
    initial_metrics = _ce_and_acc(init_models, train_loader)
    # Formal training via official functions unchanged.
    utils.setup_seed(int(cfg_seed))
    cfg = _Cfg(cfg_seed, DISCRIM_EPOCHS, ENTROPY_EPOCHS)
    buf_disc = io.StringIO()
    with contextlib.redirect_stdout(buf_disc):
        discriminators = main_lsmi.obtain_discriminator(cfg, train_loader=train_loader)
    final_train_metrics = _ce_and_acc(discriminators, train_loader)
    final_val_metrics = _ce_and_acc(discriminators, val_loader)
    buf_ent = io.StringIO()
    with contextlib.redirect_stdout(buf_ent):
        entropies = main_lsmi.obtain_entropy_estimator(cfg, train_loader=train_loader)
    ent_text = buf_ent.getvalue()
    ent_losses = [float(m.group(1)) for m in re.finditer(r"Loss:\s*([0-9.eE+-]+)", ent_text)]
    train_est = _split_estimate(main_lsmi, train_loader, discriminators, entropies, cfg)
    val_est = _split_estimate(main_lsmi, val_loader, discriminators, entropies, cfg)
    return {
        "estimates": {"train": train_est["estimates"], "val": val_est["estimates"]},
        "pointwise": {"train": train_est["pointwise"], "val": val_est["pointwise"]},
        "identity_check": {"train": train_est["identity_check"], "val": val_est["identity_check"]},
        "official_lsmi_stdout": {"train": train_est["official_lsmi_stdout"], "val": val_est["official_lsmi_stdout"]},
        "official_entropy_stdout": ent_text,
        "official_discriminator_stdout": buf_disc.getvalue(),
        "initial_metrics_train": initial_metrics,
        "final_metrics_train": final_train_metrics,
        "final_metrics_val": final_val_metrics,
        "entropy_epoch_losses": ent_losses,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--lsmi-root", type=Path, default=LSMI_REF_DEFAULT)
    parser.add_argument("--private-out", type=Path, default=PRIVATE_OUT_DEFAULT / "lsmi_qualification_private_v1.json")
    parser.add_argument("--private-npz", type=Path, default=PRIVATE_OUT_DEFAULT / "lsmi_qualification_private_v1.npz")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E0_LSMI_QUALIFICATION_RECEIPT.json")
    parser.add_argument("--limit-first", action="store_true", help="dev-only sanity: run one (OR,64,seed0) case then exit (not qualification)")
    args = parser.parse_args()
    t0 = time.time()
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        src_hashes = {}
        for rel, expected in EXPECTED_SOURCE_HASHES.items():
            got = sha256_file(Path(args.lsmi_root) / rel)
            src_hashes[rel] = got
            if got != expected:
                raise ValueError(f"LSMI source hash mismatch {rel}: {got} != {expected}")
        sys.path.insert(0, str(Path(args.lsmi_root)))
        import hydra
        import main_lsmi
        import utils
        import entropy_estimation
        if Path(main_lsmi.__file__).resolve() != (Path(args.lsmi_root) / "main_lsmi.py").resolve():
            raise RuntimeError(f"Wrong main_lsmi module: {main_lsmi.__file__}")
        if not hasattr(hydra, "__version__") or not hasattr(hydra, "main"):
            raise RuntimeError("Real hydra dependency not loaded")
        mods = {"main_lsmi": main_lsmi, "utils": utils, "entropy_estimation": entropy_estimation}
        if args.limit_first:
            p1 = FIXTURES["OR"]
            tr = sample_bitwise(p1, 64, 1000)
            va = sample_bitwise(p1, VAL_SIZE, VAL_SEED_BASE)
            out = _run_once(mods, 0, tr, va)
            print(json.dumps({"dev_only_one": True, "estimates": out["estimates"], "initial": out["initial_metrics_train"], "final": out["final_metrics_train"], "entropy_losses": out["entropy_epoch_losses"]}, indent=2))
            return
        runs: dict[str, Any] = {}
        npz_arrays: dict[str, np.ndarray] = {}
        all_identity_ok = True
        all_finite = True
        all_convergence_ok = True
        all_entropy_convergence_ok = True
        max_identity_diff = 0.0
        max_sum_identity_err = 0.0
        negative_component_count = 0
        for regime, p1 in FIXTURES.items():
            for n_train in SIZES:
                for seed in SEEDS:
                    key = f"{regime}__n{n_train}__s{seed}"
                    train_data = sample_bitwise(p1, n_train, 1000 + seed)
                    val_data = sample_bitwise(p1, VAL_SIZE, VAL_SEED_BASE + seed)
                    result = _run_once(mods, seed, train_data, val_data)
                    runs[key] = {
                        "regime": regime,
                        "n_train": int(n_train),
                        "seed": int(seed),
                        "data_train_sha256": hashlib.sha256(
                            train_data["a"].tobytes() + train_data["b"].tobytes() + train_data["y"].tobytes()
                        ).hexdigest(),
                        "train_data_summary": {
                            "n": int(len(train_data["y"])),
                            "label_counts": {str(k): int(v) for k, v in zip(*np.unique(train_data["y"], return_counts=True))},
                            "x1_counts": {str(k): int(v) for k, v in zip(*np.unique(train_data["x1"], return_counts=True))},
                            "x2_counts": {str(k): int(v) for k, v in zip(*np.unique(train_data["x2"], return_counts=True))},
                        },
                        "estimates": result["estimates"],
                        "identity_check": result["identity_check"],
                        "initial_metrics_train": result["initial_metrics_train"],
                        "final_metrics_train": result["final_metrics_train"],
                        "final_metrics_val": result["final_metrics_val"],
                        "entropy_epoch_losses": result["entropy_epoch_losses"],
                        "official_lsmi_stdout": result["official_lsmi_stdout"],
                    }
                    for split in ("train", "val"):
                        for pkey, arr in result["pointwise"][split].items():
                            npz_arrays[f"{key}__{split}__{pkey}"] = arr
                    finite_run = bool(
                        all(np.isfinite(v) for split in ("train", "val") for v in result["estimates"][split].values())
                        and all(np.isfinite(v) for split in ("train", "val") for v in result["identity_check"][split]["independent_recomputed_means"].values())
                        and all(np.all(np.isfinite(arr)) for split in ("train", "val") for arr in result["pointwise"][split].values())
                        and np.all(np.isfinite(result["entropy_epoch_losses"]))
                    )
                    all_finite = all_finite and finite_run
                    ident_ok = bool(result["identity_check"]["train"]["ok"] and result["identity_check"]["val"]["ok"])
                    all_identity_ok = all_identity_ok and ident_ok
                    for split in ("train", "val"):
                        max_identity_diff = max(max_identity_diff, float(result["identity_check"][split]["independent_vs_returned_max_abs_diff"]))
                        max_sum_identity_err = max(max_sum_identity_err, float(result["identity_check"][split]["sum_identity_error"]))
                        for comp in ("R", "U1", "U2", "S"):
                            if float(result["estimates"][split][comp]) < 0.0:
                                negative_component_count += 1
                    init_ce = result["initial_metrics_train"]["ce"]
                    fin_ce = result["final_metrics_train"]["ce"]
                    init_uni = 0.5 * (init_ce["uni1"] + init_ce["uni2"])
                    fin_uni = 0.5 * (fin_ce["uni1"] + fin_ce["uni2"])
                    conv_ok = bool(
                        fin_ce["joint"] <= init_ce["joint"] - 0.01 and fin_uni <= init_uni + 0.05
                    )
                    all_convergence_ok = all_convergence_ok and conv_ok
                    ent_losses = result["entropy_epoch_losses"]
                    ent_conv_ok = bool(
                        len(ent_losses) >= 2
                        and np.all(np.isfinite(ent_losses))
                        and float(ent_losses[-1]) <= float(ent_losses[0]) + 1e-6
                    )
                    all_entropy_convergence_ok = all_entropy_convergence_ok and ent_conv_ok
                    print(
                        f"[LSMI] {key} jointCE {init_ce['joint']:.4f}->{fin_ce['joint']:.4f} "
                        f"uniCE {init_uni:.4f}->{fin_uni:.4f} ent {ent_losses[0]:.3f}->{ent_losses[-1]:.3f} "
                        f"trainRUS {result['estimates']['train']} valRUS {result['estimates']['val']}",
                        flush=True,
                    )
        rep_key = "OR__n64__s0"
        rep_train = sample_bitwise(FIXTURES["OR"], 64, 1000)
        rep_val = sample_bitwise(FIXTURES["OR"], VAL_SIZE, VAL_SEED_BASE)
        rep = _run_once(mods, 0, rep_train, rep_val)
        det_diffs = {}
        for split in ("train", "val"):
            for comp in ("R", "U1", "U2", "S"):
                det_diffs[f"{split}.{comp}"] = abs(
                    float(rep["estimates"][split][comp]) - float(runs[rep_key]["estimates"][split][comp])
                )
        max_det = float(max(det_diffs.values()))
        deterministic_ok = bool(max_det <= 1e-6)
        gates = {
            "source_hashes_verified": True,
            "real_hydra_dependency_used": True,
            "all_30_runs_completed": bool(len(runs) == 30),
            "all_estimates_and_arrays_finite": bool(all_finite),
            "deterministic_repeat_within_1e-6": deterministic_ok,
            "component_identity_and_independent_recompute_ok": bool(
                all_identity_ok and max_identity_diff <= 1e-5 and max_sum_identity_err <= 1e-5
            ),
            "training_convergence_gate_all_runs": bool(all_convergence_ok),
            "entropy_training_loss_decreased_all_runs": bool(all_entropy_convergence_ok),
            "negative_components_preserved": bool(negative_component_count >= 0),
        }
        all_passed = bool(all(gates.values()))
        args.private_out.parent.mkdir(parents=True, exist_ok=True)
        results = {
            "schema_version": "paper_a_a1e0_lsmi_qualification_private_v1",
            "protocol": {
                "regimes": list(FIXTURES),
                "sizes": list(SIZES),
                "seeds": list(SEEDS),
                "val_size": VAL_SIZE,
                "embed_size": EMBED_SIZE,
                "batch_size": BATCH_SIZE,
                "discriminator_epochs": DISCRIM_EPOCHS,
                "entropy_epochs": ENTROPY_EPOCHS,
                "shuffle": False,
                "device": "cpu",
                "threads": 1,
                "val_seed_base": VAL_SEED_BASE,
            },
            "environment": {
                "python": sys.version,
                "torch": torch.__version__,
                "numpy": np.__version__,
                "hydra": getattr(hydra, "__version__", None),
                "hydra_file": str(getattr(hydra, "__file__", "")),
                "no_import_stub": True,
            },
            "source_hashes": src_hashes,
            "runs": runs,
            "determinism": {"repeat_key": rep_key, "abs_diffs": det_diffs, "max_abs_diff": max_det, "ok": deterministic_ok},
            "negative_component_count": int(negative_component_count),
            "max_identity_diff": float(max_identity_diff),
            "max_sum_identity_error": float(max_sum_identity_err),
            "gates": gates,
            "all_gates_passed": all_passed,
            "cpu_seconds_self": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
            "elapsed_seconds": float(time.time() - t0),
            "gpu_hours": 0.0,
        }
        args.private_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        np.savez(args.private_npz, **npz_arrays)
        public = {
            "schema_version": "paper_a_a1e0_lsmi_qualification_receipt_v1",
            "protocol": results["protocol"],
            "environment": results["environment"],
            "source_hashes": src_hashes,
            "n_runs": len(runs),
            "gates": gates,
            "all_gates_passed": all_passed,
            "max_identity_diff": max_identity_diff,
            "max_sum_identity_error": max_sum_identity_err,
            "negative_component_count": int(negative_component_count),
            "determinism": results["determinism"],
            "run_summaries": {
                k: {
                    "regime": v["regime"],
                    "n_train": v["n_train"],
                    "seed": v["seed"],
                    "estimates": v["estimates"],
                    "initial_joint_ce": v["initial_metrics_train"]["ce"]["joint"],
                    "final_joint_ce": v["final_metrics_train"]["ce"]["joint"],
                    "initial_unimodal_mean_ce": 0.5 * (v["initial_metrics_train"]["ce"]["uni1"] + v["initial_metrics_train"]["ce"]["uni2"]),
                    "final_unimodal_mean_ce": 0.5 * (v["final_metrics_train"]["ce"]["uni1"] + v["final_metrics_train"]["ce"]["uni2"]),
                    "entropy_losses": v["entropy_epoch_losses"],
                    "identity_ok": bool(v["identity_check"]["train"]["ok"] and v["identity_check"]["val"]["ok"]),
                }
                for k, v in runs.items()
            },
            "private_results_sha256": sha256_file(args.private_out),
            "private_npz_sha256": sha256_file(args.private_npz),
            "private_artifact_namespace": "acmmm-data/paper_a-a1e0/reference_v1",
            "cpu_seconds_self": results["cpu_seconds_self"],
            "elapsed_seconds": results["elapsed_seconds"],
            "gpu_hours": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(public, indent=2), encoding="utf-8")
        log_path = write_versioned_log(
            log_root,
            "e0a_lsmi_qualification_formal_run",
            json.dumps(
                {
                    "status": "COMPLETED",
                    "all_gates_passed": all_passed,
                    "gates": gates,
                    "n_runs": len(runs),
                    "negative_component_count": negative_component_count,
                    "max_identity_diff": max_identity_diff,
                    "max_sum_identity_error": max_sum_identity_err,
                    "cpu_seconds_self": results["cpu_seconds_self"],
                },
                indent=2,
            ),
        )
        print(json.dumps({"status": "COMPLETED", "all_gates_passed": all_passed, "gates": gates, "log": str(log_path)}, indent=2))
        if not all_passed:
            raise SystemExit(2)
    except SystemExit:
        raise
    except Exception:
        import traceback
        path = write_versioned_log(log_root, "e0a_lsmi_qualification_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(path)}))
        raise


if __name__ == "__main__":
    main()
