"""A2-L official-LSMI adapter and adapted trajectory paths.

Loads pinned official GeWu-Lab/LSMI_Estimator source unchanged and reuses
official cls_network/MargKernel/get_mutual_info/get_entropy/LSMI_estimation/
RUS_adjustment. The only adapted training differences from the official scripts
are documented protocol adaptations: optional Adam weight_decay regularization,
checkpoint state capture at frozen epochs, source_train-only fitting /
source_select-only selection, and deterministic CPU loaders. The official
entropy training loop (including its absence of optimizer.zero_grad()) is
preserved verbatim.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import math
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2l_common as common  # noqa: E402

LN2 = common.LN2


class _Cfg:
    def __init__(
        self,
        cfg_seed: int,
        disc_epochs: int,
        ent_epochs: int,
        input_size_1: int,
        input_size_2: int,
        n_classes: int,
        batch_size: int,
        embed_size: int,
    ) -> None:
        self.device = "cpu"
        self.input_size_1 = int(input_size_1)
        self.input_size_2 = int(input_size_2)
        self.embed_size = int(embed_size)
        self.n_classes = int(n_classes)
        self.batch_size = int(batch_size)
        self.num_epochs_discriminator = int(disc_epochs)
        self.num_epochs_entropy_estimator = int(ent_epochs)
        self.seed = int(cfg_seed)


def load_official_modules(lsmi_root: Path) -> dict[str, Any]:
    for rel, exp in common.EXPECTED_LSMI_SOURCE_HASHES.items():
        p = Path(lsmi_root) / rel
        if not p.is_file():
            raise FileNotFoundError(f"Official LSMI source missing: {p}")
        got = common.sha256_file(p)
        if got != exp:
            raise ValueError(f"Official LSMI source hash mismatch {rel}: {got} != {exp}")
    if str(lsmi_root) not in sys.path:
        sys.path.insert(0, str(lsmi_root))
    import hydra  # real installed hydra, no stub
    import main_lsmi
    import utils
    import entropy_estimation

    if Path(main_lsmi.__file__).resolve() != (Path(lsmi_root) / "main_lsmi.py").resolve():
        raise RuntimeError(f"Imported wrong official main_lsmi: {main_lsmi.__file__}")
    if Path(entropy_estimation.__file__).resolve() != (Path(lsmi_root) / "entropy_estimation.py").resolve():
        raise RuntimeError(f"Imported wrong official entropy_estimation: {entropy_estimation.__file__}")
    if Path(utils.__file__).resolve() != (Path(lsmi_root) / "utils.py").resolve():
        raise RuntimeError(f"Imported wrong official utils: {utils.__file__}")
    if not hasattr(hydra, "__version__") or not hasattr(hydra, "main"):
        raise RuntimeError("Real hydra dependency not loaded")
    return {
        "main_lsmi": main_lsmi,
        "utils": utils,
        "entropy_estimation": entropy_estimation,
        "hydra": hydra,
        "hydra_file": str(getattr(hydra, "__file__", "")),
        "source_hashes": dict(common.EXPECTED_LSMI_SOURCE_HASHES),
    }


def sample_fixture_bitwise(p1: list[list[float]], n: int, seed: int) -> dict[str, np.ndarray]:
    """Exact E0/E1C synthetic sampling protocol (bitwise fixed)."""
    rng = np.random.default_rng(int(seed))
    x1 = rng.integers(0, 2, size=int(n)).astype(np.int64)
    x2 = rng.integers(0, 2, size=int(n)).astype(np.int64)
    u = rng.random(int(n))
    p = np.asarray(p1, dtype=np.float64)[x1, x2]
    y = (u < p).astype(np.int64)
    a = np.stack([1 - x1, x1], axis=1).astype(np.float32)
    b = np.stack([1 - x2, x2], axis=1).astype(np.float32)
    return {"x1": x1, "x2": x2, "a": a, "b": b, "y": y}


def make_loader(utils: Any, data: dict[str, np.ndarray], batch_size: int) -> Any:
    ds = utils.feature_dataset(
        torch.from_numpy(np.ascontiguousarray(data["a"], dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(data["b"], dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(data["y"], dtype=np.int64)),
    )
    return torch.utils.data.DataLoader(
        ds, batch_size=int(batch_size), shuffle=False, num_workers=0, drop_last=False
    )


def verify_loader_order(loader: Any, data: dict[str, np.ndarray]) -> dict[str, Any]:
    """Verify deterministic sequential loader order/labels/class counts."""
    a_list, b_list, y_list = [], [], []
    with torch.no_grad():
        for a, b, y in loader:
            a_list.append(a.cpu().numpy())
            b_list.append(b.cpu().numpy())
            y_list.append(y.cpu().numpy())
    a_got = np.concatenate(a_list, axis=0)
    b_got = np.concatenate(b_list, axis=0)
    y_got = np.concatenate(y_list, axis=0)
    ok = bool(
        np.array_equal(a_got, np.ascontiguousarray(data["a"], dtype=np.float32))
        and np.array_equal(b_got, np.ascontiguousarray(data["b"], dtype=np.float32))
        and np.array_equal(y_got, np.ascontiguousarray(data["y"], dtype=np.int64))
    )
    counts = {str(int(c)): int(np.sum(data["y"] == c)) for c in range(int(np.max(data["y"])) + 1)} if len(data["y"]) else {}
    return {
        "order_labels_exact": ok,
        "n_rows": int(len(data["y"])),
        "class_counts": counts,
        "class_prior": {k: float(v / max(len(data["y"]), 1)) for k, v in counts.items()},
        "loader_shuffle": False,
        "loader_num_workers": 0,
        "drop_last": False,
    }


def ce_and_acc(models: list[Any], loader: Any) -> dict[str, Any]:
    criterion = nn.CrossEntropyLoss()
    sums = {"uni1": 0.0, "uni2": 0.0, "joint": 0.0}
    correct = {"uni1": 0, "uni2": 0, "joint": 0}
    n = 0
    for model in models:
        model.eval()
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


def clone_state_dicts(models: list[Any]) -> list[OrderedDict[str, torch.Tensor]]:
    out: list[OrderedDict[str, torch.Tensor]] = []
    for model in models:
        sd = OrderedDict()
        for k in sorted(model.state_dict().keys()):
            v = model.state_dict()[k]
            sd[k] = v.detach().cpu().clone()
        out.append(sd)
    return out


def state_hash_from_state_dicts(state_dicts: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for mi, sd in enumerate(state_dicts):
        for k in sorted(sd.keys()):
            arr = sd[k].detach().cpu().contiguous().numpy()
            h.update(f"{mi}:{k}:{arr.dtype}:{arr.shape}:".encode())
            h.update(arr.tobytes())
    return h.hexdigest()


def state_hash_models(models: list[Any]) -> str:
    return state_hash_from_state_dicts([m.state_dict() for m in models])


def save_state_bundle(
    path: Path,
    trajectory_id: str,
    model_kind: str,
    epoch: int,
    config: dict[str, Any],
    state_dicts: list[dict[str, Any]],
) -> dict[str, Any]:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing state bundle: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    obj = {
        "schema_version": "paper_a_a2l_lsmi_checkpoint_state_v1",
        "trajectory_id": str(trajectory_id),
        "model_kind": str(model_kind),
        "epoch": int(epoch),
        "config": common.json_safe(config),
        "state_hash": state_hash_from_state_dicts(state_dicts),
        "state_dicts": [OrderedDict({k: v.detach().cpu().clone() for k, v in sd.items()}) for sd in state_dicts],
    }
    torch.save(obj, path)
    return {
        "path": str(path.name),
        "sha256": common.sha256_file(path),
        "state_hash": obj["state_hash"],
        "bytes": int(path.stat().st_size),
    }


def load_state_bundle(path: Path) -> dict[str, Any]:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if obj.get("schema_version") != "paper_a_a2l_lsmi_checkpoint_state_v1":
        raise ValueError(f"Unexpected state bundle schema: {obj.get('schema_version')}")
    if state_hash_from_state_dicts(obj["state_dicts"]) != obj.get("state_hash"):
        raise ValueError(f"State bundle hash mismatch: {path}")
    return obj


def train_discriminators_adapted(
    mods: dict[str, Any],
    cfg: Any,
    train_loader: Any,
    checkpoints: tuple[int, ...],
    weight_decay: float,
) -> dict[str, Any]:
    """Official obtain_discriminator loop + weight_decay + checkpoint snapshots.

    Preserves official initialization order, Adam lr=1e-3, StepLR step_size=15
    gamma=0.1, CE loss=CE1+CE2+CEjoint, optimizer.zero_grad per batch, and
    per-epoch scheduler.step(). Snapshots do not consume RNG or modify models.
    """
    utils = mods["utils"]
    model_1 = utils.cls_network(input_dim=cfg.input_size_1, hidden_dim=cfg.embed_size, output_dim=cfg.n_classes).to(cfg.device)
    model_2 = utils.cls_network(input_dim=cfg.input_size_2, hidden_dim=cfg.embed_size, output_dim=cfg.n_classes).to(cfg.device)
    model_j = utils.cls_network(input_dim=cfg.input_size_1 + cfg.input_size_2, hidden_dim=cfg.embed_size, output_dim=cfg.n_classes).to(cfg.device)
    models = [model_1, model_2, model_j]
    optimizer = torch.optim.Adam(
        [p for model in models for p in model.parameters()],
        lr=common.LR,
        weight_decay=float(weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=common.DISC_STEP_SIZE, gamma=common.STEP_GAMMA)
    criterion = torch.nn.CrossEntropyLoss()
    num_epochs = cfg.num_epochs_discriminator
    states_by_epoch: dict[int, list[OrderedDict[str, torch.Tensor]]] = {}
    epoch_losses: list[dict[str, Any]] = []
    for epoch in range(num_epochs):
        losses = 0.0
        num_samples = 0
        for batch in train_loader:
            modal_1, modal_2, labels = mods["main_lsmi"].obtain_feature_input(batch, device=cfg.device)
            batch_size = modal_1.shape[0]
            out_1 = models[0](modal_1)
            out_2 = models[1](modal_2)
            out_j = models[2](torch.cat([modal_1, modal_2], dim=1))
            optimizer.zero_grad()
            loss_1 = criterion(out_1, labels)
            loss_2 = criterion(out_2, labels)
            loss_j = criterion(out_j, labels)
            loss = loss_1 + loss_2 + loss_j
            loss.backward()
            optimizer.step()
            losses += loss.item() * batch_size
            num_samples += batch_size
        scheduler.step()
        epoch_losses.append({
            "epoch": int(epoch + 1),
            "mean_total_ce_train_loop": float(losses / max(num_samples, 1)),
            "lr_after_step": float(optimizer.param_groups[0]["lr"]),
        })
        if (epoch + 1) in checkpoints:
            states_by_epoch[int(epoch + 1)] = clone_state_dicts(models)
    return {
        "models": models,
        "states_by_epoch": states_by_epoch,
        "epoch_losses": epoch_losses,
        "final_state_hash": state_hash_models(models),
    }


def train_entropy_estimator_adapted(
    mods: dict[str, Any],
    cfg: Any,
    train_loader: Any,
    checkpoints: tuple[int, ...],
    weight_decay: float,
) -> dict[str, Any]:
    """Official obtain_entropy_estimator loop + weight_decay + checkpoints.

    IMPORTANT: official entropy loop omits optimizer.zero_grad(); this behavior
    is preserved verbatim (documented adaptation boundary; official parity gate).
    """
    MargKernel = mods["entropy_estimation"].MargKernel
    model_1 = MargKernel(dim=cfg.input_size_1).to(cfg.device)
    model_2 = MargKernel(dim=cfg.input_size_2).to(cfg.device)
    models = [model_1, model_2]
    optimizer = torch.optim.Adam(
        [p for model in models for p in model.parameters()],
        lr=common.LR,
        weight_decay=float(weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=common.ENT_STEP_SIZE, gamma=common.STEP_GAMMA)
    num_epochs = cfg.num_epochs_entropy_estimator
    states_by_epoch: dict[int, list[OrderedDict[str, torch.Tensor]]] = {}
    epoch_losses: list[dict[str, Any]] = []
    for epoch in range(num_epochs):
        for model in models:
            model.train()
        losses = 0.0
        for batch in train_loader:
            modal_1, modal_2, _ = mods["main_lsmi"].obtain_feature_input(batch, device=cfg.device)
            batch_size = modal_1.shape[0]
            loss_1 = model_1(modal_1)
            loss_2 = model_2(modal_2)
            loss = loss_1 + loss_2
            loss.backward()
            # Official main_lsmi.py deliberately/intentionally omits zero_grad here;
            # preserving exact upstream implementation behavior is required.
            optimizer.step()
            losses += loss.item() * batch_size
        scheduler.step()
        epoch_losses.append({
            "epoch": int(epoch + 1),
            "mean_total_entropy_loss_train_loop": float(losses / max(len(train_loader.dataset), 1)),
            "lr_after_step": float(optimizer.param_groups[0]["lr"]),
        })
        if (epoch + 1) in checkpoints:
            states_by_epoch[int(epoch + 1)] = clone_state_dicts(models)
    return {
        "models": models,
        "states_by_epoch": states_by_epoch,
        "epoch_losses": epoch_losses,
        "final_state_hash": state_hash_models(models),
    }


def train_adapted_with_pre_entropy_eval(
    mods: dict[str, Any],
    cfg: Any,
    train_loader: Any,
    loaders: dict[str, Any],
    pre_entropy_roles: tuple[str, ...],
    checkpoints: tuple[int, ...],
    weight_decay: float,
) -> dict[str, Any]:
    """Run adapted disc training, pre-entropy CE eval in frozen role order, then
    entropy training, preserving the qualified E0/E1C adapter RNG-stream order.

    The official E0/E1C adapters perform final discriminator CE evaluation on
    role loaders after discriminator training and before entropy estimator
    creation; DataLoader iterator creation consumes deterministic torch RNG, so
    this wrapper mirrors that exact call order with only the allowed source roles
    provided at the call site. It does not touch any role not passed in `loaders`.
    """
    utils = mods["utils"]
    utils.setup_seed(int(cfg.seed))
    disc_res = train_discriminators_adapted(mods, cfg, train_loader, checkpoints, float(weight_decay))
    pre_entropy_metrics = {}
    for role in pre_entropy_roles:
        pre_entropy_metrics[role] = ce_and_acc(disc_res["models"], loaders[role])
    ent_res = train_entropy_estimator_adapted(mods, cfg, train_loader, checkpoints, float(weight_decay))
    return {
        "disc_res": disc_res,
        "ent_res": ent_res,
        "pre_entropy_discriminator_metrics": pre_entropy_metrics,
    }


def build_models_from_state_dicts(
    mods: dict[str, Any],
    cfg: Any,
    disc_state_dicts: list[dict[str, Any]],
    ent_state_dicts: list[dict[str, Any]],
) -> tuple[list[Any], list[Any]]:
    utils = mods["utils"]
    MargKernel = mods["entropy_estimation"].MargKernel
    # Construct fresh modules, then strictly load saved states; constructors may
    # consume process RNG but this helper is only used after training/selection
    # or in separate replay/evaluation processes.
    d_models = [
        utils.cls_network(input_dim=cfg.input_size_1, hidden_dim=cfg.embed_size, output_dim=cfg.n_classes).to(cfg.device),
        utils.cls_network(input_dim=cfg.input_size_2, hidden_dim=cfg.embed_size, output_dim=cfg.n_classes).to(cfg.device),
        utils.cls_network(input_dim=cfg.input_size_1 + cfg.input_size_2, hidden_dim=cfg.embed_size, output_dim=cfg.n_classes).to(cfg.device),
    ]
    e_models = [
        MargKernel(dim=cfg.input_size_1).to(cfg.device),
        MargKernel(dim=cfg.input_size_2).to(cfg.device),
    ]
    for m, sd in zip(d_models, disc_state_dicts):
        m.load_state_dict(sd, strict=True)
        m.eval()
    for m, sd in zip(e_models, ent_state_dicts):
        m.load_state_dict(sd, strict=True)
        m.eval()
    return d_models, e_models


def rus_adjust_np(
    r: np.ndarray, u1: np.ndarray, u2: np.ndarray, s: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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


def split_estimate(
    main_lsmi: Any,
    loader: Any,
    discriminators: list[Any],
    entropies: list[Any],
    cfg: Any,
) -> dict[str, Any]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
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
    r_pre = r_plus - r_minus
    u1_pre = pointwise["I_X1Y"] - r_pre
    u2_pre = pointwise["I_X2Y"] - r_pre
    s_pre = pointwise["I_X12Y"] - r_pre - u1_pre - u2_pre
    r, u1, u2, s = rus_adjust_np(r_pre, u1_pre, u2_pre, s_pre)
    recomputed = {"R": float(r.mean()), "U1": float(u1.mean()), "U2": float(u2.mean()), "S": float(s.mean())}
    max_diff = float(max(abs(recomputed[k] - estimates[k]) for k in ("R", "U1", "U2", "S")))
    sum_identity_error = float(abs((r.mean() + u1.mean() + u2.mean() + s.mean()) - float(pointwise["I_X12Y"].mean())))
    identity = {
        "returned_means": estimates,
        "independent_recomputed_means": recomputed,
        "sum_identity_error": sum_identity_error,
        "independent_vs_returned_max_abs_diff": max_diff,
        "identity_tolerance": common.IDENTITY_TOL,
        "ok": bool(sum_identity_error <= common.IDENTITY_TOL and max_diff <= common.IDENTITY_TOL),
    }
    pointwise_all = dict(pointwise)
    pointwise_all.update({
        "r_pre": r_pre,
        "u1_pre": u1_pre,
        "u2_pre": u2_pre,
        "s_pre": s_pre,
        "r_adj": r,
        "u1_adj": u1,
        "u2_adj": u2,
        "s_adj": s,
    })
    return {
        "estimates": estimates,
        "estimates_bits": {k: float(v / LN2) for k, v in estimates.items()},
        "pointwise": pointwise_all,
        "identity_check": identity,
        "negative_component_counts": {k: int(1 if float(v) < 0.0 else 0) for k, v in estimates.items()},
        "official_lsmi_stdout": buf.getvalue(),
    }


def units_probe(mods: dict[str, Any]) -> dict[str, Any]:
    main_lsmi = mods["main_lsmi"]
    utils = mods["utils"]
    x = np.asarray([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    y = np.asarray([0, 1, 0, 1], dtype=np.int64)
    ds = utils.feature_dataset(torch.from_numpy(x), torch.from_numpy(x.copy()), torch.from_numpy(y))
    loader = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)

    class FakeModel(nn.Module):
        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return torch.stack([20.0 * z[:, 0], 20.0 * z[:, 1]], dim=1)

    cfg = _Cfg(0, 0, 0, 2, 2, 2, 4, 8)
    val = main_lsmi.get_mutual_info(loader, FakeModel(), modality="modality_1", cfg=cfg)
    mean = float(val.mean().item())
    return {
        "perfect_deterministic_2class_get_mutual_info_mean": mean,
        "ln2_nats": LN2,
        "abs_diff_vs_ln2": float(abs(mean - LN2)),
        "abs_diff_vs_one_bit_numeric_1p0": float(abs(mean - 1.0)),
        "natural_log_nats_verified": bool(abs(mean - LN2) <= common.UNIT_TOL and abs(mean - 1.0) > 0.1),
    }


def rus_probe(mods: dict[str, Any]) -> dict[str, Any]:
    main_lsmi = mods["main_lsmi"]
    cases = [
        ([-0.5, 0.2], [0.1, 0.1], [0.2, 0.2], [-0.1, 0.4]),
        ([0.1, 0.2], [-0.3, 0.1], [0.05, 0.05], [0.2, 0.3]),
        ([0.1, 0.2], [0.2, 0.3], [0.1, 0.4], [0.0, 0.1]),
    ]
    recs = []
    for i, (r, u1, u2, s) in enumerate(cases):
        to = lambda v: torch.tensor(v, dtype=torch.float64)
        rr, uu1, uu2, ss = main_lsmi.RUS_adjustment([to(r), to(u1), to(u2), to(s)])
        ours = rus_adjust_np(np.asarray(r), np.asarray(u1), np.asarray(u2), np.asarray(s))
        max_diff = float(max(
            np.max(np.abs(rr.numpy() - ours[0])),
            np.max(np.abs(uu1.numpy() - ours[1])),
            np.max(np.abs(uu2.numpy() - ours[2])),
            np.max(np.abs(ss.numpy() - ours[3])),
        ))
        sum_err = float(abs((rr + uu1 + uu2 + ss).mean().item() - (to(r) + to(u1) + to(u2) + to(s)).mean().item()))
        ru1_err = float(abs((rr + uu1).mean().item() - (to(r) + to(u1)).mean().item()))
        ru2_err = float(abs((rr + uu2).mean().item() - (to(r) + to(u2)).mean().item()))
        recs.append({
            "case": i,
            "max_abs_diff_vs_independent": max_diff,
            "sum_preservation_error": sum_err,
            "r_plus_u1_preservation_error": ru1_err,
            "r_plus_u2_preservation_error": ru2_err,
        })
    ok = all(
        x["max_abs_diff_vs_independent"] <= common.RUS_PROBE_TOL
        and x["sum_preservation_error"] <= common.RUS_PROBE_TOL
        and x["r_plus_u1_preservation_error"] <= common.RUS_PROBE_TOL
        and x["r_plus_u2_preservation_error"] <= common.RUS_PROBE_TOL
        for x in recs
    )
    return {"cases": recs, "max_abs_diff_vs_independent": float(max(x["max_abs_diff_vs_independent"] for x in recs)), "ok": bool(ok)}


def objective_fidelity(
    main_lsmi: Any,
    loader: Any,
    discriminators: list[Any],
    cfg: Any,
) -> dict[str, Any]:
    """Compare official get_mutual_info log-score to independent formula/sampling."""
    out: dict[str, Any] = {}
    for mi, (model, modality) in enumerate(
        ((discriminators[0], "modality_1"), (discriminators[1], "modality_2"), (discriminators[2], "modality_12"))
    ):
        official = main_lsmi.get_mutual_info(loader, model, modality=modality, cfg=cfg)
        model.eval()
        indep_parts = []
        with torch.no_grad():
            for a, b, y in loader:
                if modality == "modality_1":
                    x = a
                elif modality == "modality_2":
                    x = b
                else:
                    x = torch.cat([a, b], dim=1)
                logits = model(x)
                y = y.long()
                rows = torch.arange(logits.shape[0])
                indep = math.log(cfg.n_classes) + torch.log_softmax(logits, dim=1)[rows, y]
                indep_parts.append(indep.detach().cpu())
        indep_t = torch.cat(indep_parts, dim=0)
        diff = (official.detach().cpu() - indep_t).abs()
        out[modality] = {
            "official_mean": float(official.mean().item()),
            "independent_mean": float(indep_t.mean().item()),
            "max_abs_per_sample_diff": float(diff.max().item()) if diff.numel() else 0.0,
            "n_samples": int(official.numel()),
        }
    out["all_ok"] = bool(all(v["max_abs_per_sample_diff"] <= common.RECOMPUTE_TOL for k, v in out.items() if k in ("modality_1", "modality_2", "modality_12")))
    out["n_samples_expected"] = int(cfg.batch_size * 0)  # filled by caller if needed
    return out


def constant_baseline_from_loader(loader: Any, p_train: np.ndarray, n_classes: int) -> dict[str, Any]:
    """No-information feature-independent baseline on exact same loader/labels.

    NOINFO_PRIOR: constant class-prior logits log p_train(c), no feature input;
    CE = mean_i(-log p_train(y_i)) and official MI-proxy mean = mean_i(logK+log p_train(y_i)).
    """
    p = np.asarray(p_train, dtype=np.float64)
    if p.shape != (int(n_classes),) or not np.all(np.isfinite(p)) or np.any(p <= 0.0) or abs(float(p.sum()) - 1.0) > 1e-12:
        raise ValueError("Invalid source_train prior for baseline")
    ce_sum = 0.0
    mi_sum = 0.0
    n = 0
    y_all = []
    with torch.no_grad():
        for _a, _b, y in loader:
            y_np = y.cpu().numpy().astype(np.int64)
            y_all.append(y_np)
            ce_sum += float(np.sum(-np.log(p[y_np])))
            mi_sum += float(np.sum(math.log(int(n_classes)) + np.log(p[y_np])))
            n += int(len(y_np))
    y_cat = np.concatenate(y_all, axis=0) if y_all else np.asarray([], dtype=np.int64)
    counts = {str(c): int(np.sum(y_cat == c)) for c in range(int(n_classes))}
    return {
        "kind": "NOINFO_PRIOR_CONSTANT_FEATURE_INDEPENDENT",
        "constant_logits": [float(np.log(p[c])) for c in range(int(n_classes))],
        "source_train_prior": p.tolist(),
        "n_rows": int(n),
        "class_counts": counts,
        "ce_nats": float(ce_sum / max(n, 1)),
        "official_mi_proxy_mean_nats": float(mi_sum / max(n, 1)),
        "feature_independent": True,
        "same_loader_labels_used": True,
    }


def noinfo_uniform_baseline_from_loader(loader: Any, n_classes: int) -> dict[str, Any]:
    n = 0
    y_all = []
    with torch.no_grad():
        for _a, _b, y in loader:
            y_np = y.cpu().numpy().astype(np.int64)
            y_all.append(y_np)
            n += int(len(y_np))
    counts = {str(c): int(sum(int(np.sum(a == c)) for a in y_all)) for c in range(int(n_classes))}
    return {
        "kind": "NOINFO_UNIFORM_CONSTANT_FEATURE_INDEPENDENT",
        "constant_logits": [0.0] * int(n_classes),
        "n_rows": int(n),
        "class_counts": counts,
        "ce_nats": float(math.log(int(n_classes))),
        "official_mi_proxy_mean_nats": 0.0,
        "feature_independent": True,
        "same_loader_labels_used": True,
    }
