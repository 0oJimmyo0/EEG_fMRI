"""A1-E1A minimal source-faithful launcher for official SynIB unimodal training.

Reuses the pinned official ``synib.entrypoints.train`` entrypoint, config
merging/CLI parsing, ``Agent``/``Loader``/``Trainer``/``Validator_Tester``/
``Monitor_n_Save``/``Evaluator`` classes, official ``Audio_ResNet`` and
``Video_ResNet`` model classes, official ``IronyCremadDataset`` transforms and
preprocessing, official Adam optimizer and ``WarmupScheduler``+cosine schedule,
official per-epoch validation, early stopping and best-validation-accuracy
checkpoint selection. The launcher only:

* installs import-only runtime compatibility shims for optional external
  packages absent from the verified isolated environment (no package installs,
  no network, no W&B I/O; see ``install_runtime_shims``);
* redirects dataset/assets/output paths through a frozen derived config file
  and uses the frozen primary seed 0 (the official fold CLI override is omitted
  because official fold 0 maps to seed 109, not 0);
* subclasses ``Agent`` observationally to snapshot initial/real state hashes,
  role membership, optimizer/scheduler settings, timings, peak GPU memory and
  final logs without changing training behavior;
* extracts logs/checkpoint summaries after the official run and preserves
  failures.

Official SynIB source is never modified.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import importlib.util
import json
import os
import resource
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e1a"
)
E0R2_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0r2"
)
SYNIB_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/refs/SynIB"
)
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"
# Pinned SynIB source expectations (verified against E0R2 readiness/qualification
# receipts and the pinned commit 3f3d3b86b7487a51175fe362e3b911ddd4c06e16).
SOURCE_HASH_EXPECTATIONS = {
    "src/synib/entrypoints/train.py": "f4bbac61babdfdfc8fa28fe35d60838c8ba9e0fa9e9f6e2570c3df8f806b019b",
    "src/synib/training/pipeline/agent.py": None,
    "src/synib/training/pipeline/helpers/Loader.py": "afb09a9298390f3b7e8289936ae7f7bfadc55db2c33a93ef5d83135ea8344758",
    "src/synib/training/pipeline/helpers/Trainer.py": "a75c199ae6c0163dd6fb181aaa2b3ea38b6172287fbf5a84e4a4b53cc5e73091",
    "src/synib/training/pipeline/helpers/Monitor_n_Save.py": "db5bd994096cc3d1c250d24c7bda546fd4b480c0c660857f76edd41aff24358d",
    "src/synib/training/pipeline/helpers/Evaluator.py": "8216ddfb6d51cc0d651299f8e85bb99c76d410e89770f2bd5c0feac5e93763ce",
    "src/synib/training/pipeline/helpers/Validator_Tester.py": None,
    "src/synib/training/pipeline/helpers/Bias_Infusion.py": None,
    "src/synib/models/crema_d/crema_backbone_fusion_models.py": "077bad63289011118c8e937bf24eea3d65d131316ae67e1e0c4be3a0b89aea99",
    "src/synib/models/model_utils/backbone.py": "27416fffc1e0a9bca8e1e9b5ea2c8fd3ffe0919980d4d386816a1555ab4eb322",
    "src/synib/models/model_utils/fusion_gates.py": "a39f8942e240fce7869cc1b8fe11310d85bdbc29c8c31cc0751d213e9fb955e1",
    "src/synib/models/vlm/synib_mask_model.py": "5d40c11f8440ba0426440a77c7792b24cb2d70440f8c82e426f40821a6efee49",
    "src/synib/mydatasets/Irony_Cremad/dataloader.py": "1f36527467b80897b28dad307e08e85ca65cc71be363d47d40e4a57c442e3d16",
    "src/synib/utils/schedulers/warmup_scheduler.py": "d99a9b872c7fc44c54fbd53b7de5f0517e17998ae02bd632457ca629165a1c4f",
    "src/synib/utils/system/deterministic.py": "08aef890c074fcd71441f18bdbb602a538b287e158c8791436254d4509cbbc05",
    "src/synib/utils/configuration/config.py": None,
    "run/configs/cremad/default.json": "2d012e7f11ea1aca74b1f4554925fc6194f89e32b650fd326c7d2c698ea8d890",
    "run/configs/cremad/uni_audio.json": "ea23d3e3a89da7b83a5d3652138ca011ad994842e18cbcf4fafae5853093515a",
    "run/configs/cremad/uni_video.json": "89f683daa5f8b9b3a446afc9e2b816c1cca002c5dab785961cabdd8e4a78d0ad",
}
MODALITY = {
    "audio": {"model_class": "Audio_ResNet", "lr": 0.001, "expected_params": 11173318, "head_key": "aclassifier.weight"},
    "video": {"model_class": "Video_ResNet", "lr": 0.0001, "expected_params": 11179590, "head_key": "vclassifier.0.weight"},
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def state_dict_sha256(model_or_sd) -> str:
    sd = model_or_sd.state_dict() if isinstance(model_or_sd, torch.nn.Module) else model_or_sd
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(np.asarray(t.numpy()).tobytes())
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


def json_safe(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        x = obj.detach().cpu()
        return x.tolist() if x.numel() > 1 else float(x.item())
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (int, float, str, bool)) or obj is None:
        return obj
    return str(obj)


def _make_module(name: str, *, package: bool = False, file_name: str | None = None) -> types.ModuleType:
    m = types.ModuleType(name)
    if package:
        m.__path__ = []
    m.__file__ = file_name or f"<runtime-shim:{name}>"
    return m


def install_runtime_shims() -> dict[str, str]:
    """Install minimal import-only/runtime-compatibility shims for absent optional packages.

    The official training path only needs these packages for W&B logging,
    Accelerator single-process orchestration, CPU/GPU metric helpers, optional
    LoRA/VLM imports not used by unimodal CREMA ResNet training, and unused
    matplotlib imports. No shim opens a network connection or changes official
    optimizer/model/data/training code.
    """
    stubs: dict[str, str] = {}
    # W&B: no-op; never network.
    if "wandb" not in sys.modules and importlib.util.find_spec("wandb") is None:
        m = _make_module("wandb", package=True, file_name="<runtime-shim:wandb>")
        class _Run:
            def __init__(self, *a, **k):
                pass
            def log(self, *a, **k):
                return None
            def finish(self, *a, **k):
                return None
            def watch(self, *a, **k):
                return None
            class Image:
                def __init__(self, *a, **k):
                    pass
        m.run = None
        m.init = lambda *a, **k: _Run()
        m.log = lambda *a, **k: None
        m.watch = lambda *a, **k: None
        m.finish = lambda *a, **k: None
        m.log_table = lambda *a, **k: None
        m.log_image = lambda *a, **k: None
        m.Image = _Run.Image
        sys.modules["wandb"] = m
        stubs["wandb"] = "no-op local shim (no network, no W&B I/O; official Trainer logs remain in checkpoint)"
    # Accelerate: single-process no-DDP shim.
    if "accelerate" not in sys.modules and importlib.util.find_spec("accelerate") is None:
        acc = _make_module("accelerate", package=True, file_name="<runtime-shim:accelerate>")
        utils = _make_module("accelerate.utils", file_name="<runtime-shim:accelerate.utils>")
        class DistributedDataParallelKwargs:
            def __init__(self, *a, **k):
                pass
        class Accelerator:
            def __init__(self, *a, **k):
                self.is_main_process = True
                self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
                self.gradient_accumulation_steps = int(k.get("gradient_accumulation_steps", 1))
                self.sync_gradients = True
            def prepare(self, *objects):
                return objects[0] if len(objects) == 1 else tuple(objects)
            @contextlib.contextmanager
            def accumulate(self, model):
                yield
            def backward(self, loss):
                loss.backward()
            def gather(self, obj):
                return obj
            def unwrap_model(self, model):
                return model
            def get_state_dict(self, model):
                return {k: v.detach().clone() for k, v in model.state_dict().items()}
            def save(self, obj, path):
                torch.save(obj, path)
            def wait_for_everyone(self):
                return None
            def clip_grad_norm_(self, params, max_norm):
                return torch.nn.utils.clip_grad_norm_(params, max_norm)
        utils.set_seed = lambda seed: None
        acc.Accelerator = Accelerator
        acc.DistributedDataParallelKwargs = DistributedDataParallelKwargs
        acc.utils = utils
        sys.modules["accelerate"] = acc
        sys.modules["accelerate.utils"] = utils
        stubs["accelerate"] = "single-process no-DDP shim (main_process=True, prepare passthrough, backward=loss.backward, save=torch.save)"
    # Torchmetrics: faithful selection metrics; ECE logging only.
    if "torchmetrics" not in sys.modules and importlib.util.find_spec("torchmetrics") is None:
        tm = _make_module("torchmetrics", package=True, file_name="<runtime-shim:torchmetrics>")
        class Accuracy:
            def __init__(self, task="multiclass", num_classes=None, top_k=1, **kwargs):
                self.task = str(task).lower()
                self.num_classes = int(num_classes) if num_classes is not None else None
                self.top_k = int(top_k)
            def __call__(self, preds, target):
                preds = preds.detach().cpu()
                target = target.detach().cpu()
                if self.task == "multiclass":
                    t = target.long().flatten()
                    if preds.dim() == 1:
                        p = preds.long().flatten()
                        correct = (p == t)
                    elif preds.dim() == 2:
                        if self.top_k > 1:
                            k = min(self.top_k, preds.shape[1])
                            top = preds.topk(k, dim=1).indices
                            correct = top.eq(t.unsqueeze(1)).any(dim=1)
                        else:
                            correct = preds.argmax(dim=1).eq(t)
                    else:
                        raise ValueError(f"Unsupported multiclass preds shape {tuple(preds.shape)}")
                    return torch.tensor(float(correct.float().mean().item()), dtype=torch.float32)
                # binary: torchmetrics accepts logits/probs or one-hot targets here.
                if target.dim() > 1 and target.shape[-1] == 2:
                    t = target.argmax(dim=-1).long().flatten()
                else:
                    t = target.long().flatten()
                if preds.dim() > 1 and preds.shape[-1] == 2:
                    p = preds.argmax(dim=-1).long().flatten()
                elif preds.dim() == 0:
                    p = preds.long().flatten()
                else:
                    p = (preds.float().flatten() > 0.5).long()
                if self.num_classes == 2 and preds.dim() > 1 and preds.shape[-1] == 2:
                    # one-hot target already argmaxed above; direct argmax matches torchmetrics binary convention
                    pass
                return torch.tensor(float(p.eq(t).float().mean().item()), dtype=torch.float32)
        class F1Score:
            def __init__(self, task="multiclass", num_classes=None, average="macro", top_k=1, **kwargs):
                self.task = str(task).lower()
                self.num_classes = int(num_classes) if num_classes is not None else None
                self.average = average
                self.top_k = int(top_k)
            def __call__(self, preds, target):
                preds = preds.detach().cpu()
                target = target.detach().cpu()
                if self.task == "multiclass":
                    t = target.long().flatten().numpy()
                    if preds.dim() == 1:
                        p = preds.long().flatten().numpy()
                    else:
                        p = preds.argmax(dim=1).long().numpy()
                    labels = list(range(self.num_classes)) if self.num_classes is not None else sorted(set(t.tolist()) | set(p.tolist()))
                    per = []
                    tp_all = fp_all = fn_all = 0
                    weights_count = []
                    for l in labels:
                        tp = int(((p == l) & (t == l)).sum())
                        fp = int(((p == l) & (t != l)).sum())
                        fn = int(((p != l) & (t == l)).sum())
                        denom = 2 * tp + fp + fn
                        per.append(float(2 * tp / denom) if denom > 0 else 0.0)
                        tp_all += tp; fp_all += fp; fn_all += fn
                        weights_count.append(int((t == l).sum()))
                    if self.average is None:
                        return torch.tensor(per, dtype=torch.float32)
                    if self.average == "micro":
                        den = 2 * tp_all + fp_all + fn_all
                        return torch.tensor(float(2 * tp_all / den) if den > 0 else 0.0, dtype=torch.float32)
                    if self.average == "weighted":
                        tot = float(sum(weights_count))
                        val = float(sum(f * c for f, c in zip(per, weights_count)) / tot) if tot > 0 else 0.0
                        return torch.tensor(val, dtype=torch.float32)
                    return torch.tensor(float(np.mean(per)) if per else 0.0, dtype=torch.float32)
                # binary
                if target.dim() > 1 and target.shape[-1] == 2:
                    t = target.argmax(dim=-1).long().flatten().numpy()
                else:
                    t = target.long().flatten().numpy()
                if preds.dim() > 1 and preds.shape[-1] == 2:
                    p = preds.argmax(dim=-1).long().flatten().numpy()
                else:
                    p = (preds.float().flatten().numpy() > 0.5).astype(np.int64)
                per = []
                for l in (0, 1):
                    tp = int(((p == l) & (t == l)).sum()); fp = int(((p == l) & (t != l)).sum()); fn = int(((p != l) & (t == l)).sum())
                    den = 2 * tp + fp + fn
                    per.append(float(2 * tp / den) if den > 0 else 0.0)
                if self.average is None:
                    return torch.tensor(per, dtype=torch.float32)
                if self.average == "micro":
                    tp = int(((p == 1) & (t == 1)).sum()); fp = int(((p == 1) & (t == 0)).sum()); fn = int(((p == 0) & (t == 1)).sum())
                    den = 2 * tp + fp + fn
                    return torch.tensor(float(2 * tp / den) if den > 0 else 0.0, dtype=torch.float32)
                return torch.tensor(float(np.mean(per)), dtype=torch.float32)
        class CohenKappa:
            def __init__(self, task="multiclass", num_classes=None, **kwargs):
                self.task = str(task).lower()
                self.num_classes = int(num_classes) if num_classes is not None else None
            def __call__(self, preds, target):
                preds = preds.detach().cpu(); target = target.detach().cpu()
                if self.task == "multiclass":
                    t = target.long().flatten().numpy()
                    p = preds.argmax(dim=1).long().flatten().numpy() if preds.dim() > 1 else preds.long().flatten().numpy()
                else:
                    t = target.argmax(dim=-1).long().flatten().numpy() if target.dim() > 1 and target.shape[-1] == 2 else target.long().flatten().numpy()
                    p = preds.argmax(dim=-1).long().flatten().numpy() if preds.dim() > 1 and preds.shape[-1] == 2 else (preds.float().flatten().numpy() > 0.5).astype(np.int64)
                n = int(t.size)
                if n == 0:
                    return torch.tensor(0.0)
                labels = sorted(set(t.tolist()) | set(p.tolist()))
                po = float((p == t).sum() / n)
                pe = 0.0
                for l in labels:
                    pe += float((t == l).sum() / n) * float((p == l).sum() / n)
                kappa = float((po - pe) / (1.0 - pe)) if abs(1.0 - pe) > 1e-15 else 0.0
                return torch.tensor(kappa, dtype=torch.float32)
        class CalibrationError:
            def __init__(self, num_classes=None, task="multiclass", n_bins=15, norm="l1", **kwargs):
                self.num_classes = int(num_classes) if num_classes is not None else None
                self.task = str(task).lower()
                self.n_bins = int(n_bins)
            def __call__(self, preds, target):
                # Standard top-label ECE logging approximation (not used for selection/early stopping).
                preds = preds.detach().cpu().float()
                target = target.detach().cpu()
                if self.task == "binary" or (preds.dim() > 1 and preds.shape[-1] == 2 and target.dim() > 1):
                    if preds.dim() > 1 and preds.shape[-1] == 2:
                        probs = preds.softmax(dim=1)
                        conf, pred = probs.max(dim=1)
                        lab = target.argmax(dim=1) if target.dim() > 1 else target.long().flatten()
                    else:
                        conf = preds.flatten()
                        pred = (conf > 0.5).long()
                        lab = target.long().flatten()
                    correct = pred.eq(lab).float()
                else:
                    probs = preds.softmax(dim=1) if preds.dim() > 1 else preds.softmax(dim=0).unsqueeze(0)
                    conf, pred = probs.max(dim=1)
                    correct = pred.eq(target.long().flatten()).float()
                bins = torch.clamp((conf * self.n_bins).floor().long(), 0, self.n_bins - 1)
                ece = 0.0
                n = conf.numel()
                for b in range(self.n_bins):
                    mask = bins == b
                    cnt = int(mask.sum().item())
                    if cnt > 0:
                        ece += (cnt / n) * abs(float(conf[mask].mean().item()) - float(correct[mask].mean().item()))
                return torch.tensor(float(ece), dtype=torch.float32)
        tm.Accuracy = Accuracy
        tm.F1Score = F1Score
        tm.CohenKappa = CohenKappa
        tm.CalibrationError = CalibrationError
        sys.modules["torchmetrics"] = tm
        stubs["torchmetrics"] = "faithful multiclass Accuracy/F1/CohenKappa shims for official Evaluator; standard top-label ECE logging shim (not used for selection)"
    # pytorch_metric_learning unused in General_Bias_Infusion path.
    if "pytorch_metric_learning" not in sys.modules and importlib.util.find_spec("pytorch_metric_learning") is None:
        pml = _make_module("pytorch_metric_learning", package=True)
        losses = _make_module("pytorch_metric_learning.losses")
        class NTXentLoss:
            def __init__(self, *a, **k):
                pass
            def __call__(self, *a, **k):
                raise RuntimeError("NTXentLoss shim is unused for unimodal General_Bias_Infusion")
        losses.NTXentLoss = NTXentLoss
        pml.losses = losses
        sys.modules["pytorch_metric_learning"] = pml
        sys.modules["pytorch_metric_learning.losses"] = losses
        stubs["pytorch_metric_learning"] = "import-only stub; NTXentLoss unused by frozen unimodal recipe"
    if "peft" not in sys.modules and importlib.util.find_spec("peft") is None:
        peft = _make_module("peft")
        class LoraConfig:
            def __init__(self, *a, **k):
                pass
        class TaskType:
            pass
        peft.LoraConfig = LoraConfig
        peft.TaskType = TaskType
        peft.get_peft_model = lambda model, *a, **k: model
        sys.modules["peft"] = peft
        stubs["peft"] = "import-only stub for imported non-CREMA VLM modules; LoRA unused"
    if "transformers" not in sys.modules and importlib.util.find_spec("transformers") is None:
        tr = _make_module("transformers")
        class _Dummy:
            def __init__(self, *a, **k):
                pass
        for n in ("AutoModel", "AutoTokenizer", "AutoConfig", "BertModel", "BertConfig", "CLIPImageProcessor", "CLIPVisionModel"):
            setattr(tr, n, _Dummy)
        sys.modules["transformers"] = tr
        stubs["transformers"] = "import-only stub for imported non-CREMA HM/VLM modules; CREMA ResNet path unaffected"
    if "matplotlib" not in sys.modules and importlib.util.find_spec("matplotlib") is None:
        mm = _make_module("matplotlib", package=True)
        mm.__path__ = []
        mm.__file__ = "<runtime-shim:matplotlib>"
        mp = _make_module("matplotlib.pyplot")
        mp.__file__ = "<runtime-shim:matplotlib.pyplot>"
        mc = _make_module("matplotlib.colors")
        mc.__file__ = "<runtime-shim:matplotlib.colors>"
        class ListedColormap:
            def __init__(self, *a, **k):
                pass
        mc.ListedColormap = ListedColormap
        mm.pyplot = mp
        mm.colors = mc
        sys.modules["matplotlib"] = mm
        sys.modules["matplotlib.pyplot"] = mp
        sys.modules["matplotlib.colors"] = mc
        stubs["matplotlib"] = "import-only stub for official warmup scheduler/corr_metrics imports; no plotting"
    if "openTSNE" not in sys.modules and importlib.util.find_spec("openTSNE") is None:
        ot = _make_module("openTSNE")
        class TSNE:
            def __init__(self, *a, **k):
                pass
            def fit_transform(self, X):
                return np.asarray(X)
        ot.TSNE = TSNE
        sys.modules["openTSNE"] = ot
        stubs["openTSNE"] = "import-only stub; t-SNE helper unused by training"
    return stubs


def verify_source_hashes(synib_root: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for rel, exp in SOURCE_HASH_EXPECTATIONS.items():
        p = synib_root / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing official source file {rel}")
        got = sha256_file(p)
        if exp is not None and got != exp:
            raise ValueError(f"Pinned official source hash mismatch {rel}: {got} != {exp}")
        hashes[rel] = got
    return hashes


def main() -> None:
    parser = argparse.ArgumentParser(description="A1-E1A source-faithful official SynIB unimodal training launcher")
    parser.add_argument("--modality", choices=["audio", "video"], required=True)
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--e0r2-root", type=Path, default=E0R2_ROOT_DEFAULT)
    parser.add_argument("--synib-root", type=Path, default=SYNIB_ROOT_DEFAULT)
    parser.add_argument("--config-path", type=Path, required=True)
    parser.add_argument("--default-config-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--run-kind", choices=["preflight", "full"], default="full")
    parser.add_argument("--expected-train-rows", type=int, required=True)
    parser.add_argument("--expected-val-rows", type=int, required=True)
    parser.add_argument("--expected-init-state-sha256", required=True)
    parser.add_argument("--expected-config-sha256", default=None)
    parser.add_argument("--expected-protocol-manifest-sha256", required=True)
    parser.add_argument("--expected-probe-data-receipt-sha256", required=True)
    parser.add_argument("--expected-qualification-receipt-sha256", required=True)
    parser.add_argument("--expected-probe-receipt-sha256", required=True)
    parser.add_argument("--frozen-spec-path", type=Path, default=None)
    parser.add_argument("--frozen-spec-sha256", default=None)
    args = parser.parse_args()

    stage = Path(args.stage_root)
    e0r2 = Path(args.e0r2_root)
    synib_root = Path(args.synib_root)
    output_dir = Path(args.output_dir)
    log_root = Path(args.log_root)
    modality = args.modality
    mod_cfg = MODALITY[modality]
    t0 = time.time()
    try:
        # Fresh output namespace: never reuse probe/failed checkpoints.
        if output_dir.exists() and any(output_dir.iterdir()):
            raise ValueError(f"Refusing non-empty output namespace {output_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)
        # Verify frozen input receipts/hashes before source/data access.
        protocol_manifest_path = e0r2 / "role_dataset/protocol_r_role_manifest_private_v1.json"
        if sha256_file(protocol_manifest_path) != args.expected_protocol_manifest_sha256:
            raise ValueError("Protocol R manifest hash mismatch")
        protocol_pub = json.loads((PUBLIC_RECEIPT_DIR / "A1E0R2_PROTOCOL_R_RECEIPT.json").read_text())
        if protocol_pub["private_role_manifest_sha256"] != args.expected_protocol_manifest_sha256:
            raise ValueError("Protocol R public/private manifest linkage mismatch")
        data_pub_path = PUBLIC_RECEIPT_DIR / "A1E0R2_PROBE_DATA_RECEIPT.json"
        qual_pub_path = PUBLIC_RECEIPT_DIR / "A1E0R2_BACKBONE_QUALIFICATION_RECEIPT.json"
        probe_pub_path = PUBLIC_RECEIPT_DIR / "A1E0R2_BACKBONE_PROBE_RECEIPT.json"
        if sha256_file(data_pub_path) != args.expected_probe_data_receipt_sha256:
            raise ValueError("Probe data receipt hash mismatch")
        if sha256_file(qual_pub_path) != args.expected_qualification_receipt_sha256:
            raise ValueError("Qualification receipt hash mismatch")
        if sha256_file(probe_pub_path) != args.expected_probe_receipt_sha256:
            raise ValueError("Probe receipt hash mismatch")
        data_pub = json.loads(data_pub_path.read_text())
        qual_pub = json.loads(qual_pub_path.read_text())
        probe_pub = json.loads(probe_pub_path.read_text())
        if not (data_pub["status"] == "MATERIALIZED_SOURCE_TRAIN_SOURCE_SELECT_ONLY" and qual_pub["all_gates_passed"] and probe_pub["status"] == "COMPLETED_SOURCE_TRAIN_ONLY_BOUNDED_GPU_PROBES"):
            raise ValueError("Frozen prerequisite receipts not PASS")
        probe_receipt_private = e0r2 / "training/probe_results_private_v1.json"
        if sha256_file(probe_receipt_private) != probe_pub["private_results_sha256"]:
            raise ValueError("Probe private results hash mismatch")
        # Frozen spec hash check for full launches.
        if args.run_kind == "full":
            if not args.frozen_spec_path or not args.frozen_spec_path.is_file() or not args.frozen_spec_sha256:
                raise ValueError("Full launch requires frozen pre-training spec path+SHA")
            if sha256_file(args.frozen_spec_path) != args.frozen_spec_sha256:
                raise ValueError("Frozen pre-training spec hash mismatch")
        if args.expected_config_sha256 is not None and sha256_file(args.config_path) != args.expected_config_sha256:
            raise ValueError("Derived config hash mismatch")
        # Verify official source hashes
        source_hashes = verify_source_hashes(synib_root)
        # Install runtime shims before importing official entrypoint.
        stubs = install_runtime_shims()
        # Insert official src path first; import official train entrypoint module.
        src_path = str(synib_root / "src")
        if src_path not in sys.path:
            sys.path.insert(0, src_path)
        train_path = (synib_root / "src/synib/entrypoints/train.py").resolve()
        spec = importlib.util.spec_from_file_location("e1a_official_train_entrypoint", str(train_path))
        if spec is None or spec.loader is None:
            raise RuntimeError("Cannot load official train.py")
        train_mod = importlib.util.module_from_spec(spec)
        sys.modules["e1a_official_train_entrypoint"] = train_mod
        spec.loader.exec_module(train_mod)
        if Path(getattr(train_mod, "__file__", "")).resolve() != train_path:
            raise RuntimeError("Official train.py module identity mismatch")
        # Verify official config merge before constructing Agent.
        config_obj = train_mod.process_config_default(str(args.config_path), str(args.default_config_path or (synib_root / "run/configs/cremad/default.json")), printing=False)
        expected_merged_checks = {
            "seed_set_in_method_config": json.loads(args.config_path.read_text()).get("training_params", {}).get("seed") == 0,
            "official_data_split_method": str(config_obj.dataset.data_split.get("method")) == "non_inclusive",
            "official_return_data": dict(config_obj.dataset.return_data) == {"video": True, "spectrogram": True, "audio": False, "face": False},
            "official_sampling_rate": int(config_obj.dataset.sampling_rate) == 22050,
            "official_model_class": str(config_obj.model.model_class) == mod_cfg["model_class"],
            "official_max_epoch": (int(config_obj.early_stopping.max_epoch) == 1500) if args.run_kind == "full" else (int(config_obj.early_stopping.max_epoch) >= 1),
            "official_end_of_epoch_check": bool(config_obj.early_stopping.end_of_epoch_check) is True,
            "official_patience": (int(config_obj.early_stopping.n_steps_stop) == 100) if args.run_kind == "full" else (int(config_obj.early_stopping.n_steps_stop) >= 1),
            "official_validate_with": str(config_obj.early_stopping.validate_with) == "accuracy",
            "official_dataloader_class": str(config_obj.dataset.dataloader_class) == "IronyCremadDataloader",
        }
        if not all(expected_merged_checks.values()):
            raise ValueError(f"Derived config merge verification failed: {expected_merged_checks}")
        # Load protocol manifest for role checks.
        protocol_manifest = json.loads(protocol_manifest_path.read_text())
        rows_by_role = {r: [x for x in protocol_manifest["rows"] if x["role"] == r] for r in ("source_train", "source_select", "source_assess", "development_assess")}
        expected_train_items = [x["video_clip_id"] for x in sorted(rows_by_role["source_train"], key=lambda z: int(z["row_index_in_role"]))]
        expected_val_items = [x["video_clip_id"] for x in sorted(rows_by_role["source_select"], key=lambda z: int(z["row_index_in_role"]))]
        expected_train_labels = {x["video_clip_id"]: int(x["original_emotion"]) for x in rows_by_role["source_train"]}
        expected_val_labels = {x["video_clip_id"]: int(x["original_emotion"]) for x in rows_by_role["source_select"]}
        allowed_source_items = set(expected_train_items) | set(expected_val_items)
        forbidden_items = {x["video_clip_id"] for x in rows_by_role["source_assess"] + rows_by_role["development_assess"]}
        if allowed_source_items & forbidden_items:
            raise ValueError("Protocol manifest source/assessment item overlap")

        snapshot: dict[str, Any] = {}

        class ObservingAgent(train_mod.Agent):
            def __init__(self, config):
                super().__init__(config)
                # Observational snapshot after official model/optimizer/scheduler initialization.
                self._e1a_init_time = time.time()
                ds_train = self.data_loader.train_loader.dataset
                ds_val = self.data_loader.valid_loader.dataset
                ds_test = self.data_loader.test_loader.dataset
                train_items = list(ds_train.item)
                val_items = list(ds_val.item)
                if len(train_items) != args.expected_train_rows or len(val_items) != args.expected_val_rows:
                    raise ValueError(f"Train/val row count mismatch: {len(train_items)}/{len(val_items)} expected {args.expected_train_rows}/{args.expected_val_rows}")
                if len(ds_test) != 0:
                    raise ValueError(f"Official test loader must be empty (no assessment/confirmation access), got {len(ds_test)}")
                if len(set(train_items)) != len(train_items) or len(set(val_items)) != len(val_items) or set(train_items) & set(val_items):
                    raise ValueError("Train/val row identity overlap/duplicate")
                if set(train_items) & forbidden_items or set(val_items) & forbidden_items:
                    raise ValueError("Assessment clip leaked into training/validation dataset")
                if args.run_kind == "full":
                    if train_items != expected_train_items or val_items != expected_val_items:
                        raise ValueError("Full training dataset order/identity differs from frozen Protocol R source_train/source_select")
                    for it, lab in zip(train_items, ds_train.label):
                        if int(lab) != expected_train_labels[it]:
                            raise ValueError("Train original six-class label mismatch")
                    for it, lab in zip(val_items, ds_val.label):
                        if int(lab) != expected_val_labels[it]:
                            raise ValueError("Val original six-class label mismatch")
                else:
                    if not set(train_items) <= set(expected_train_items) or not set(val_items) <= set(expected_val_items):
                        raise ValueError("Preflight subset uses non-source_train/source_select items")
                    for it, lab in zip(train_items, ds_train.label):
                        if int(lab) != expected_train_labels[it]:
                            raise ValueError("Preflight train original label mismatch")
                    for it, lab in zip(val_items, ds_val.label):
                        if int(lab) != expected_val_labels[it]:
                            raise ValueError("Preflight val original label mismatch")
                if set(int(x) for x in ds_train.label) != set(range(6)) or set(int(x) for x in ds_val.label) != set(range(6)):
                    raise ValueError("Six original-emotion classes not both present in train/val")
                if not np.array_equal(np.asarray(ds_train.audio_src_index), np.arange(len(ds_train), dtype=np.int64)) or not np.array_equal(np.asarray(ds_val.audio_src_index), np.arange(len(ds_val), dtype=np.int64)):
                    raise ValueError("Training/validation audio source swapped (must be original audio)")
                if int(np.asarray(ds_train.ironic_mask).sum()) != 0 or int(np.asarray(ds_val.ironic_mask).sum()) != 0:
                    raise ValueError("Ironic mask nonempty in source-only training")
                if int(config.training_params.seed) != 0:
                    raise ValueError(f"Expected frozen seed 0, got {config.training_params.seed}")
                if str(config.model.model_class) != mod_cfg["model_class"] or int(config.model.args.num_classes) != 6:
                    raise ValueError("Model class/num_classes mismatch")
                sd = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                init_sha = state_dict_sha256(sd)
                if init_sha != args.expected_init_state_sha256:
                    raise ValueError(f"Seed0 official initialization hash mismatch: {init_sha} != {args.expected_init_state_sha256}")
                if len(sd) != 122 or tuple(sd[mod_cfg["head_key"]].shape) != (6, 512):
                    raise ValueError("Six-class official state key/head shape mismatch")
                if not all(bool(torch.isfinite(v).all().item()) for v in sd.values() if v.is_floating_point()):
                    raise ValueError("Nonfinite initial parameters")
                n_params = int(sum(p.numel() for p in self.model.parameters()))
                if n_params != mod_cfg["expected_params"]:
                    raise ValueError(f"Parameter count mismatch {n_params} != {mod_cfg['expected_params']}")
                # Optimizer/scheduler actual settings
                pg = self.optimizer.param_groups
                if len(pg) != 1:
                    raise ValueError("Unexpected optimizer param group count")
                opt_set = {
                    "class": type(self.optimizer).__name__,
                    "lr": float(pg[0]["lr"]),
                    "betas": [float(pg[0]["betas"][0]), float(pg[0]["betas"][1])],
                    "eps": float(pg[0]["eps"]),
                    "weight_decay": float(pg[0]["weight_decay"]),
                    "n_optimizer_params": int(sum(p.numel() for p in self.model.parameters() if p.requires_grad)),
                }
                if opt_set != {"class": "Adam", "lr": float(mod_cfg["lr"]), "betas": [0.9, 0.999], "eps": 1e-07, "weight_decay": 0.0001, "n_optimizer_params": n_params}:
                    raise ValueError(f"Optimizer settings mismatch {opt_set}")
                sched_set = {
                    "class": type(self.scheduler).__name__,
                    "base_lr": float(self.scheduler.base_lr),
                    "n_warmup_steps": int(self.scheduler.n_warmup_steps),
                    "after_scheduler_class": type(self.scheduler.after_scheduler).__name__,
                    "T_0": int(getattr(self.scheduler.after_scheduler, "T_0", -1)),
                    "T_mult": int(getattr(self.scheduler.after_scheduler, "T_mult", -1)),
                }
                if sched_set != {"class": "WarmupScheduler", "base_lr": float(mod_cfg["lr"]), "n_warmup_steps": 780, "after_scheduler_class": "CosineAnnealingWarmRestarts", "T_0": 4, "T_mult": 2}:
                    raise ValueError(f"Scheduler settings mismatch {sched_set}")
                # Save initial state before optimizer steps (observational artifact only).
                initial_path = output_dir / "initial_state_dict.pt"
                torch.save(sd, initial_path)
                snapshot.update({
                    "initial_state_sha256": init_sha,
                    "initial_state_dict_path": str(initial_path),
                    "initial_state_dict_sha256": sha256_file(initial_path),
                    "n_state_keys": len(sd),
                    "head_key": mod_cfg["head_key"],
                    "head_shape": list(sd[mod_cfg["head_key"]].shape),
                    "n_parameters": n_params,
                    "optimizer": opt_set,
                    "scheduler": sched_set,
                    "seed": int(config.training_params.seed),
                    "model_class": str(config.model.model_class),
                    "num_classes": int(config.model.args.num_classes),
                    "train_rows": len(train_items),
                    "val_rows": len(val_items),
                    "test_rows": len(ds_test),
                    "train_labels": sorted(set(int(x) for x in ds_train.label)),
                    "val_labels": sorted(set(int(x) for x in ds_val.label)),
                    "train_label_counts": {str(k): int(v) for k, v in sorted(__import__("collections").Counter(int(x) for x in ds_train.label).items())},
                    "val_label_counts": {str(k): int(v) for k, v in sorted(__import__("collections").Counter(int(x) for x in ds_val.label).items())},
                    "train_audio_source_identity": True,
                    "val_audio_source_identity": True,
                    "train_ironic_mask_zero": True,
                    "val_ironic_mask_zero": True,
                    "config": {
                        "save_base_dir": str(config.model.save_base_dir),
                        "save_dir": str(config.model.save_dir),
                        "batch_size": int(config.training_params.batch_size),
                        "test_batch_size": int(config.training_params.test_batch_size),
                        "data_loader_workers": int(config.training_params.data_loader_workers),
                        "max_epoch": int(config.early_stopping.max_epoch),
                        "n_steps_stop": int(config.early_stopping.n_steps_stop),
                        "n_steps_stop_after": int(config.early_stopping.n_steps_stop_after),
                        "save_every_valstep": int(config.early_stopping.save_every_valstep),
                        "validate_with": str(config.early_stopping.validate_with),
                        "end_of_epoch_check": bool(config.early_stopping.end_of_epoch_check),
                        "return_data": dict(config.dataset.return_data),
                        "sampling_rate": int(config.dataset.sampling_rate),
                        "num_frame": int(config.dataset.num_frame),
                        "ironic_rate": float(config.dataset.ironic_rate),
                        "data_roots": str(config.dataset.data_roots),
                        "assets_root": str(config.dataset.assets_root),
                        "norm_wav_path": str(config.dataset.norm_wav_path),
                    },
                    "expected_config_sha256": args.expected_config_sha256,
                    "config_path": str(args.config_path),
                    "default_config_path": str(args.default_config_path or (synib_root / "run/configs/cremad/default.json")),
                    "run_kind": args.run_kind,
                })
                snapshot["_agent"] = self
                torch.cuda.reset_peak_memory_stats()

            def run(self):
                self._e1a_run_start = time.perf_counter()
                self._e1a_rusage_self_start = resource.getrusage(resource.RUSAGE_SELF)
                self._e1a_rusage_children_start = resource.getrusage(resource.RUSAGE_CHILDREN)
                try:
                    super().run()
                finally:
                    self._e1a_run_end = time.perf_counter()
                    self._e1a_peak_allocated = int(torch.cuda.max_memory_allocated())
                    self._e1a_peak_reserved = int(torch.cuda.max_memory_reserved())

            def finalize(self):
                super().finalize()
                ru_self_end = resource.getrusage(resource.RUSAGE_SELF)
                ru_ch_end = resource.getrusage(resource.RUSAGE_CHILDREN)
                snapshot.update({
                    "run_wall_seconds": float(self._e1a_run_end - self._e1a_run_start),
                    "training_run_plus_finalize_seconds": float(time.time() - self._e1a_init_time),
                    "peak_allocated_bytes": int(self._e1a_peak_allocated),
                    "peak_reserved_bytes": int(self._e1a_peak_reserved),
                    "process_cpu_self_seconds": float((ru_self_end.ru_utime + ru_self_end.ru_stime) - (self._e1a_rusage_self_start.ru_utime + self._e1a_rusage_self_start.ru_stime)),
                    "process_cpu_children_seconds": float((ru_ch_end.ru_utime + ru_ch_end.ru_stime) - (self._e1a_rusage_children_start.ru_utime + self._e1a_rusage_children_start.ru_stime)),
                    "early_stop_flag": bool(self.evaluators.train_evaluator.get_early_stop()),
                    "final_logs_epoch": int(self.logs.get("current_epoch", -1)),
                    "final_logs_step": int(self.logs.get("current_step", -1)),
                    "final_logs_steps_no_improve": int(self.logs.get("steps_no_improve", -1)),
                    "final_logs_seed": int(self.logs.get("seed", -1)),
                    "final_logs": json_safe(self.logs),
                    "saved_step": int(self.logs.get("saved_step", -1)),
                })
                # Keep snapshot in memory accessible after main() returns.
                ObservingAgent.last_snapshot = snapshot

        ObservingAgent.last_snapshot = snapshot
        train_mod.Agent = ObservingAgent
        official_argv = [
            sys.argv[0],
            "--config", str(args.config_path),
            "--default_config", str(args.default_config_path or (synib_root / "run/configs/cremad/default.json")),
            "--ironic_rate", "0.0",
            "--num_classes", "6",
            "--lr", str(mod_cfg["lr"]),
            "--wd", "0.0001",
            "--cls", "mlp",
            "--batch_size", "64",
        ]
        saved_argv = sys.argv[:]
        sys.argv = official_argv
        official_main_start = time.perf_counter()
        try:
            train_mod.cli()
        finally:
            sys.argv = saved_argv
            official_main_wall = time.perf_counter() - official_main_start
        snap = dict(ObservingAgent.last_snapshot)
        snap.pop("_agent", None)
        # Locate official checkpoint path from snapshot config.
        checkpoint_file = Path(snap["config"]["save_base_dir"]) / snap["config"]["save_dir"]
        if not checkpoint_file.is_file():
            raise FileNotFoundError(f"Official checkpoint not produced: {checkpoint_file}")
        ckpt = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
        required_keys = ["model_state_dict", "best_model_accuracy_state_dict", "best_model_loss_state_dict", "optimizer_state_dict", "scheduler_state_dict", "logs", "configs"]
        missing = [k for k in required_keys if k not in ckpt]
        if missing:
            raise ValueError(f"Official checkpoint missing required keys: {missing}")
        if "best_model_accuracy_state_dict" not in ckpt:
            raise ValueError("Official checkpoint missing selected best_model_accuracy_state_dict")
        best_sd = ckpt["best_model_accuracy_state_dict"]
        best_sha = state_dict_sha256(best_sd)
        model_sd_sha = state_dict_sha256(ckpt["model_state_dict"])
        # Persist selected checkpoint standalone (copy from official checkpoint) for unambiguous feature provenance.
        selected_path = output_dir / "selected_best_accuracy_state_dict.pt"
        torch.save({"state_dict": best_sd, "state_dict_sha256": best_sha, "source_checkpoint": str(checkpoint_file), "source_checkpoint_sha256": sha256_file(checkpoint_file), "modality": modality, "seed": 0, "num_classes": 6, "source_train_rows": snap["train_rows"], "source_select_rows": snap["val_rows"]}, selected_path)
        # Persist curves/optimizer/scheduler state artifacts and summaries.
        curves = {
            "schema_version": "paper_a_a1e1a_training_curves_private_v1",
            "modality": modality,
            "seed": 0,
            "train_logs": json_safe(ckpt["logs"].get("train_logs", {})),
            "val_logs": json_safe(ckpt["logs"].get("val_logs", {})),
            "test_logs": json_safe(ckpt["logs"].get("test_logs", {})),
            "best_logs": json_safe(ckpt["logs"].get("best_logs", {})),
        }
        curves_path = output_dir / "training_curves_private.json"
        curves_path.write_text(json.dumps(curves, indent=2), encoding="utf-8")
        opt_state_path = output_dir / "optimizer_state_dict_last.pt"
        sched_state_path = output_dir / "scheduler_state_dict_last.pt"
        torch.save(ckpt["optimizer_state_dict"], opt_state_path)
        torch.save(ckpt["scheduler_state_dict"], sched_state_path)
        train_logs = ckpt["logs"].get("train_logs", {})
        val_logs = ckpt["logs"].get("val_logs", {})
        best_acc_log = ckpt["logs"].get("best_logs", {}).get("best_vaccuracy", {})
        # Determine actual stopping reason from official logs/flag.
        early = bool(snap["early_stop_flag"])
        max_epoch = int(snap["config"]["max_epoch"])
        final_epoch = int(snap["final_logs_epoch"])
        n_steps_stop = int(snap["config"]["n_steps_stop"])
        if early:
            stopping_reason = f"early_stopping_patience_{n_steps_stop}_validation_epochs"
        elif final_epoch >= max_epoch:
            stopping_reason = f"max_epoch_reached_{max_epoch}"
        else:
            stopping_reason = "stopped_before_max_epoch_without_early_stop_flag"
        # Extract optimizer/scheduler state summaries without dumping raw arrays.
        opt_steps = set()
        for st in ckpt["optimizer_state_dict"].get("state", {}).values():
            if isinstance(st, dict) and "step" in st:
                s = st["step"]
                opt_steps.add(int(s.item()) if torch.is_tensor(s) else int(s))
        scheduler_state_keys = sorted(ckpt["scheduler_state_dict"].keys()) if isinstance(ckpt["scheduler_state_dict"], dict) else []
        summary = {
            "schema_version": "paper_a_a1e1a_training_run_summary_private_v1",
            "status": "COMPLETED_OFFICIAL_SOURCE_ONLY_TRAINING",
            "run_kind": args.run_kind,
            "modality": modality,
            "seed": 0,
            "official_entrypoint_path": str(train_path),
            "official_entrypoint_sha256": sha256_file(train_path),
            "source_hashes": source_hashes,
            "config_path": str(args.config_path),
            "config_sha256": sha256_file(args.config_path),
            "default_config_path": str(args.default_config_path or (synib_root / "run/configs/cremad/default.json")),
            "default_config_sha256": sha256_file(args.default_config_path or (synib_root / "run/configs/cremad/default.json")),
            "frozen_spec_path": str(args.frozen_spec_path) if args.frozen_spec_path else None,
            "frozen_spec_sha256": args.frozen_spec_sha256,
            "official_cli_argv": official_argv,
            "official_cli_flags": {
                "fold_omitted_for_frozen_seed0": True,
                "ironic_rate": 0.0, "num_classes": 6, "lr": float(mod_cfg["lr"]), "wd": 0.0001, "cls": "mlp", "batch_size": 64,
            },
            "runtime_shim_names": sorted(stubs.keys()),
            "runtime_shims": stubs,
            "protocol_role_manifest_sha256": args.expected_protocol_manifest_sha256,
            "probe_data_receipt_sha256": args.expected_probe_data_receipt_sha256,
            "qualification_receipt_sha256": args.expected_qualification_receipt_sha256,
            "probe_receipt_sha256": args.expected_probe_receipt_sha256,
            "snapshot": snap,
            "snapshot_curves_file": str(curves_path),
            "snapshot_curves_sha256": sha256_file(curves_path),
            "official_checkpoint_path": str(checkpoint_file),
            "official_checkpoint_bytes": checkpoint_file.stat().st_size,
            "official_checkpoint_sha256": sha256_file(checkpoint_file),
            "official_checkpoint_keys": sorted(ckpt.keys()),
            "selected_state_dict_path": str(selected_path),
            "selected_state_dict_sha256": best_sha,
            "selected_state_dict_file_sha256": sha256_file(selected_path),
            "checkpoint_model_state_dict_sha256": model_sd_sha,
            "optimizer_state_dict_path": str(opt_state_path),
            "optimizer_state_dict_file_sha256": sha256_file(opt_state_path),
            "optimizer_state_steps_unique": sorted(opt_steps),
            "scheduler_state_dict_path": str(sched_state_path),
            "scheduler_state_dict_file_sha256": sha256_file(sched_state_path),
            "scheduler_state_dict_keys": scheduler_state_keys,
            "best_accuracy_log": json_safe(best_acc_log),
            "train_log_steps": sorted(int(x) for x in train_logs.keys()),
            "val_log_steps": sorted(int(x) for x in val_logs.keys()),
            "n_train_epochs_logged": len(train_logs),
            "n_val_epochs_logged": len(val_logs),
            "early_stop_flag": early,
            "stopping_reason": stopping_reason,
            "max_epoch_config": max_epoch,
            "patience_config": n_steps_stop,
            "final_epoch_logged": final_epoch,
            "final_step_logged": int(snap["final_logs_step"]),
            "steps_no_improve_logged": int(snap["final_logs_steps_no_improve"]),
            "official_main_wall_seconds": float(official_main_wall),
            "launcher_wall_seconds_including_setup": float(time.time() - t0),
            "environment": {
                "python": sys.executable,
                "torch": torch.__version__,
                "torchvision": torchvision.__version__,
                "cuda": torch.version.cuda,
                "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "cuda_available": bool(torch.cuda.is_available()),
            },
            "job": {
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "slurm_node": os.environ.get("SLURMD_NODENAME"),
                "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
                "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "hostname": os.environ.get("HOSTNAME"),
            },
            "probe_checkpoint_reused": False,
        }
        summary_path = output_dir / "training_run_summary_private.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        log_path = write_versioned_log(log_root, f"e1a_train_{modality}_{args.run_kind}_completed", json.dumps({
            "status": summary["status"],
            "modality": modality,
            "run_kind": args.run_kind,
            "job": summary["job"],
            "final_epoch_logged": final_epoch,
            "final_step_logged": int(snap["final_logs_step"]),
            "stopping_reason": stopping_reason,
            "best_accuracy_log": summary["best_accuracy_log"],
            "official_main_wall_seconds": official_main_wall,
            "launcher_wall_seconds": summary["launcher_wall_seconds_including_setup"],
            "checkpoint_sha256": summary["official_checkpoint_sha256"],
            "selected_state_dict_sha256": best_sha,
        }, indent=2))
        print(json.dumps({"status": summary["status"], "modality": modality, "stopping_reason": stopping_reason, "checkpoint": str(checkpoint_file), "selected_state_dict_sha256": best_sha, "log": str(log_path)}, indent=2))
    except Exception:
        import traceback
        tb = traceback.format_exc()
        try:
            # Preserve partial failure metadata if output dir exists.
            failure = {"status": "FAILED", "modality": modality, "run_kind": args.run_kind, "traceback": tb, "wall_seconds": float(time.time() - t0)}
            if output_dir.exists() and output_dir.is_dir():
                (output_dir / "training_run_failure_private.json").write_text(json.dumps(failure, indent=2), encoding="utf-8")
        except Exception:
            pass
        path = write_versioned_log(log_root, f"e1a_train_{modality}_{args.run_kind}_failed", tb)
        print(json.dumps({"status": "FAILED", "modality": modality, "failure_log": str(path)}))
        raise


if __name__ == "__main__":
    main()
