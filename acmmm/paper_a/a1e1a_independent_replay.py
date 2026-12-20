"""A1-E1A independent zero-production-import verification/replay.

Imports no production ``acmmm`` modules. Independently verifies:
1) pre-training source/data/config/init/parameter/preprocessing fidelity and
   preflight reproducibility/early-stopping evidence;
2) full audio/video training provenance, role isolation, strict checkpoint
   loading/actual tensors, scheduler/optimizer/selection semantics, independent
   source_select metrics recomputed from frozen selected state;
3) full Protocol R role media and reconstructed pairings via independent donor
   reconstruction and media hashes;
4) frozen 512-D feature files/provenance and independent GPU feature replay;
5) resource accounting and public/private boundaries.
"""

from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import importlib
import importlib.util
import json
import pickle
import re
import struct
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision
from easydict import EasyDict

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e1a"
)
E0R2_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0r2"
)
SYNIB_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/refs/SynIB"
)
LOG_ROOT_DEFAULT = STAGE_DEFAULT / "logs_v1"
EXPECTED_SOURCE_HASHES = {
    "src/synib/entrypoints/train.py": "f4bbac61babdfdfc8fa28fe35d60838c8ba9e0fa9e9f6e2570c3df8f806b019b",
    "src/synib/training/pipeline/helpers/Loader.py": "afb09a9298390f3b7e8289936ae7f7bfadc55db2c33a93ef5d83135ea8344758",
    "src/synib/training/pipeline/helpers/Trainer.py": "a75c199ae6c0163dd6fb181aaa2b3ea38b6172287fbf5a84e4a4b53cc5e73091",
    "src/synib/training/pipeline/helpers/Monitor_n_Save.py": "db5bd994096cc3d1c250d24c7bda546fd4b480c0c660857f76edd41aff24358d",
    "src/synib/training/pipeline/helpers/Evaluator.py": "8216ddfb6d51cc0d651299f8e85bb99c76d410e89770f2bd5c0feac5e93763ce",
    "src/synib/models/crema_d/crema_backbone_fusion_models.py": "077bad63289011118c8e937bf24eea3d65d131316ae67e1e0c4be3a0b89aea99",
    "src/synib/models/model_utils/backbone.py": "27416fffc1e0a9bca8e1e9b5ea2c8fd3ffe0919980d4d386816a1555ab4eb322",
    "src/synib/models/model_utils/fusion_gates.py": "a39f8942e240fce7869cc1b8fe11310d85bdbc29c8c31cc0751d213e9fb955e1",
    "src/synib/models/vlm/synib_mask_model.py": "5d40c11f8440ba0426440a77c7792b24cb2d70440f8c82e426f40821a6efee49",
    "src/synib/mydatasets/Irony_Cremad/dataloader.py": "1f36527467b80897b28dad307e08e85ca65cc71be363d47d40e4a57c442e3d16",
    "src/synib/utils/schedulers/warmup_scheduler.py": "d99a9b872c7fc44c54fbd53b7de5f0517e17998ae02bd632457ca629165a1c4f",
    "src/synib/utils/system/deterministic.py": "08aef890c074fcd71441f18bdbb602a538b287e158c8791436254d4509cbbc05",
    "run/configs/cremad/default.json": "2d012e7f11ea1aca74b1f4554925fc6194f89e32b650fd326c7d2c698ea8d890",
    "run/configs/cremad/uni_audio.json": "ea23d3e3a89da7b83a5d3652138ca011ad994842e18cbcf4fafae5853093515a",
    "run/configs/cremad/uni_video.json": "89f683daa5f8b9b3a446afc9e2b816c1cca002c5dab785961cabdd8e4a78d0ad",
}
EXPECTED_INIT = {"audio": "8e041708107b73c1690c858d03a56f41877bb9461914a7d4ef3997bd320320ad", "video": "f322c8d784a41583e87cee0580ecb1116d0bdc5c6358b4cc070de4ea71e4fa1a"}
EXPECTED_PARAMS6 = {"audio": 11173318, "video": 11179590}
EXPECTED_PARAMS7 = {"audio": 11173831, "video": 11180103}
CONTRADICTION_MAP = {0: [], 1: [2, 3, 4, 5], 2: [1], 3: [1], 4: [1], 5: [1]}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def state_dict_sha256(sd) -> str:
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode()); h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode()); h.update(np.asarray(t.numpy()).tobytes())
    return h.hexdigest()


def check(conds: list[bool], label: str) -> None:
    if not all(conds):
        raise ValueError(f"Replay check failed: {label}: {conds}")


def approx(a: float, b: float, tol: float, label: str) -> None:
    if not (np.isfinite(a) and np.isfinite(b) and abs(float(a) - float(b)) <= tol):
        raise ValueError(f"Replay numeric mismatch {label}: {a} vs {b} tol={tol}")


def write_versioned_log(log_dir: Path, base_name: str, text: str) -> Path:
    root = Path(log_dir); root.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        p = root / f"{base_name}__v{n:04d}.log"
        if not p.exists():
            with open(p, "x", encoding="utf-8") as f:
                f.write(text)
            return p
        n += 1


def install_stubs_and_load_official(synib_root: Path):
    if importlib.util.find_spec("wandb") is None:
        m = types.ModuleType("wandb"); m.__file__ = "<replay-shim:wandb>"
        class _Img:
            def __init__(self, *a, **k): pass
        m.run = None; m.Image = _Img; m.log = m.init = m.finish = m.watch = lambda *a, **k: None
        sys.modules["wandb"] = m
    if importlib.util.find_spec("peft") is None:
        m = types.ModuleType("peft"); m.__file__ = "<replay-shim:peft>"
        class LoraConfig: pass
        class TaskType: pass
        m.LoraConfig = LoraConfig; m.TaskType = TaskType; m.get_peft_model = lambda model, *a, **k: model
        sys.modules["peft"] = m
    if importlib.util.find_spec("transformers") is None:
        m = types.ModuleType("transformers"); m.__file__ = "<replay-shim:transformers>"
        class _D:
            def __init__(self, *a, **k): pass
        for n in ("AutoModel", "AutoTokenizer", "AutoConfig", "BertModel", "BertConfig", "CLIPImageProcessor", "CLIPVisionModel"):
            setattr(m, n, _D)
        sys.modules["transformers"] = m
    if importlib.util.find_spec("accelerate") is None:
        m = types.ModuleType("accelerate"); m.__file__ = "<replay-shim:accelerate>"
        um = types.ModuleType("accelerate.utils"); um.__file__ = "<replay-shim:accelerate.utils>"
        um.set_seed = lambda seed: None
        m.utils = um
        sys.modules["accelerate"] = m; sys.modules["accelerate.utils"] = um
    src = str(synib_root / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    base = synib_root / "src/synib"
    for pkg, rel in (("synib", ""), ("synib.models", "models"), ("synib.models.model_utils", "models/model_utils"), ("synib.models.vlm", "models/vlm"), ("synib.models.crema_d", "models/crema_d")):
        p = base / rel if rel else base
        m = types.ModuleType(pkg); m.__path__ = [str(p)]; m.__package__ = pkg; sys.modules[pkg] = m
    for mn in ("synib.models.model_utils.backbone", "synib.models.model_utils.fusion_gates", "synib.models.vlm.synib_mask_model", "synib.models.crema_d.crema_backbone_fusion_models"):
        sys.modules.pop(mn, None)
    crema = importlib.import_module("synib.models.crema_d.crema_backbone_fusion_models")
    dl_path = (synib_root / "src/synib/mydatasets/Irony_Cremad/dataloader.py").resolve()
    dl = types.ModuleType("replay_main_dl_e1a"); dl.__file__ = str(dl_path); sys.modules["replay_main_dl_e1a"] = dl
    exec(compile(dl_path.read_text(encoding="utf-8"), str(dl_path), "exec"), dl.__dict__)
    det_path = (synib_root / "src/synib/utils/system/deterministic.py").resolve()
    det = types.ModuleType("replay_main_det_e1a"); det.__file__ = str(det_path); sys.modules["replay_main_det_e1a"] = det
    exec(compile(det_path.read_text(encoding="utf-8"), str(det_path), "exec"), det.__dict__)
    return crema, dl, det.deterministic


def merge_configs(default: dict, method: dict) -> dict:
    out = copy.deepcopy(default)
    for k, v in method.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = merge_configs(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def independent_donor(role_clips: list[str], base_labels: list[int], seed: int = 109):
    n = len(role_clips)
    labels_np = np.asarray(base_labels, dtype=np.int64)
    base_mask = labels_np != 6
    base_labels_only = labels_np[base_mask]
    uniq, counts = np.unique(base_labels_only, return_counts=True)
    k = int(round(1.0 * float(np.mean(counts))))
    k = max(0, min(k, int(base_mask.sum())))
    idx_by_label = {int(l): np.where(labels_np == l)[0] for l in uniq.tolist()}
    candidates = np.where(base_mask)[0]
    candidates_t = torch.sort(torch.as_tensor(candidates, dtype=torch.long)).values
    gen = torch.Generator(); gen.manual_seed(seed)
    chosen = candidates_t[torch.randperm(candidates_t.numel(), generator=gen)][:k].cpu().numpy()
    ironic = np.zeros(n, dtype=bool); ironic[chosen] = True
    src = list(range(n)); labels = [int(x) for x in base_labels]
    for idx in chosen:
        src_label = int(labels_np[idx]); preferred = CONTRADICTION_MAP.get(src_label, [])
        pool = [idx_by_label[l] for l in preferred if l in idx_by_label]
        if pool:
            dc = np.concatenate(pool); dc = dc[dc != idx]
        else:
            dc = np.where(labels_np != src_label)[0]; dc = dc[dc != idx]
        donor_t = torch.sort(torch.as_tensor(dc, dtype=torch.long)).values
        dg = torch.Generator(); dg.manual_seed(seed + int(idx))
        d_idx = int(donor_t[torch.randint(0, donor_t.numel(), (1,), generator=dg)].item())
        src[idx] = d_idx; labels[idx] = 6
    return src, labels, ironic


def eval_official_val(crema, dl, modality: str, state_sd: dict, summary: dict, rows_by_role: dict, asset_override_role: str | None = None):
    cfg_method = json.loads(Path(summary["config_path"]).read_text())
    cfg_default = json.loads(Path(summary["default_config_path"]).read_text())
    cfg_dict = merge_configs(cfg_default, cfg_method)
    cfg = EasyDict(copy.deepcopy(cfg_dict))
    cfg.training_params.seed = 0
    cfg.training_params.batch_size = 64
    cfg.dataset.ironic_rate = 0.0
    cfg.dataset.ironic_modes = ["train", "val"]
    ds_val = dl.IronyCremadDataset(config=cfg, mode="val")
    expected_items = [x["video_clip_id"] for x in sorted(rows_by_role["source_select"], key=lambda z: int(z["row_index_in_role"]))]
    expected_labels = {x["video_clip_id"]: int(x["original_emotion"]) for x in rows_by_role["source_select"]}
    check([list(ds_val.item) == expected_items and len(ds_val) == 628], "replay official val identity/order")
    check([all(int(l) == expected_labels[c] for c, l in zip(ds_val.item, ds_val.label))], "replay official val labels")
    args = EasyDict(copy.deepcopy(cfg.model.args)); args.num_classes = 6; args.cls_type = "mlp"
    model_cls = getattr(crema, "Audio_ResNet" if modality == "audio" else "Video_ResNet")
    model = model_cls(args=args, encs=[])
    res = model.load_state_dict(state_sd, strict=True)
    check([list(res.missing_keys) == [] and list(res.unexpected_keys) == []], "replay strict eval load")
    model.eval()
    loader = torch.utils.data.DataLoader(ds_val, batch_size=int(cfg.training_params.test_batch_size), shuffle=False, num_workers=0, collate_fn=dl.collate_fn_padd)
    logits_list = []; labels_list = []
    with torch.no_grad():
        for served in loader:
            out = model(served["data"], label=served["label"], current_epoch=0)
            logits_list.append(out["preds"]["combined"].detach().cpu())
            labels_list.append(served["label"].detach().cpu())
    logits = torch.cat(logits_list); labels = torch.cat(labels_list)
    pred = logits.argmax(dim=1).numpy(); y = labels.numpy()
    acc = float((pred == y).mean())
    from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score
    macro_f1 = float(f1_score(y, pred, labels=list(range(6)), average="macro", zero_division=0))
    bacc = float(balanced_accuracy_score(y, pred))
    support = {int(c): int((y == c).sum()) for c in range(6)}
    recall = {int(c): float(((pred == c) & (y == c)).sum() / support[c]) if support[c] > 0 else 0.0 for c in range(6)}
    check([abs(accuracy_score(y, pred) - acc) < 1e-12], "replay sklearn accuracy match")
    return {"accuracy": acc, "macro_f1": macro_f1, "balanced_accuracy": bacc, "support": support, "recall": recall, "n_rows": int(y.size), "logits_sha256": hashlib.sha256(np.ascontiguousarray(logits.to(torch.float32).numpy()).tobytes()).hexdigest()}


def replay_pre_training(receipts: Path, stage: Path, e0r2: Path, synib_root: Path, crema, dl, deterministic) -> dict[str, Any]:
    fr = json.loads((receipts / "A1E1A_PRE_TRAINING_FREEZE_RECEIPT.json").read_text())
    spec_path = stage / "training/frozen_spec_v1.json"
    check([fr["status"] == "PRE_TRAINING_FIDELITY_GATE_PASS_FROZEN" and fr["all_gates_passed"] is True and all(fr["gates"].values())], "freeze gates")
    check([sha256_file(spec_path) == fr["frozen_spec_sha256"]], "frozen spec hash")
    spec = json.loads(spec_path.read_text())
    check([spec["all_gates_passed"] is True and all(spec["gates"].values())], "spec gates")
    check([fr["private_results_sha256"] == sha256_file(stage / "reference_v1/pre_training_static_verification_private_v1.json")], "freeze private hash")
    # Source hashes / pinned commit
    for rel, exp in EXPECTED_SOURCE_HASHES.items():
        p = synib_root / rel
        check([p.exists() and sha256_file(p) == exp], f"source hash {rel}")
        if rel in spec["source_hashes"]:
            check([spec["source_hashes"][rel] == exp], f"spec source hash {rel}")
    head = subprocess.check_output(["git", "-C", str(synib_root), "rev-parse", "HEAD"], text=True).strip()
    check([head == "3f3d3b86b7487a51175fe362e3b911ddd4c06e16"], "pinned SynIB git HEAD")
    # Config hashes and deterministic config overrides
    for modality in ("audio", "video"):
        cfgp = stage / f"training/configs/{modality}_source_only6_seed0.json"
        check([sha256_file(cfgp) == fr["configs"][modality]["config_sha256"] == spec["configs"][modality]["full_config_sha256"]], f"config hash {modality}")
        cfg = json.loads(cfgp.read_text())
        check([cfg["training_params"]["seed"] == 0 and cfg["dataset"]["data_roots"] == spec["inputs"]["training_media_root"] and cfg["dataset"]["assets_root"] == spec["inputs"]["training_assets_root"] and cfg["dataset"]["norm_wav_path"] == spec["inputs"]["norm_path"] and cfg["model"]["load_ongoing"] is False and "pretrained_model" not in cfg["model"]], f"config fields {modality}")
    # Input hashes and E0R2 receipts unchanged
    e0r2_final = json.loads((receipts / "A1E0R2_FINAL_VERIFICATION_RECEIPT.json").read_text())
    for fn, meta in e0r2_final["receipts"].items():
        if fn == "A1E0R2_FINAL_VERIFICATION_RECEIPT.json":
            continue
        check([sha256_file(receipts / fn) == meta["sha256"]], f"preserved E0R2 receipt {fn}")
    protocol_path = e0r2 / "role_dataset/protocol_r_role_manifest_private_v1.json"
    check([sha256_file(protocol_path) == fr["input_hashes"]["protocol_role_manifest_sha256"]], "protocol manifest hash")
    protocol = json.loads(protocol_path.read_text())
    rows_by_role = {r: sorted([x for x in protocol["rows"] if x["role"] == r], key=lambda z: int(z["row_index_in_role"])) for r in ("source_train", "source_select", "source_assess", "development_assess")}
    check([{r: len(rows_by_role[r]) for r in rows_by_role} == {"source_train": 2753, "source_select": 628, "source_assess": 661, "development_assess": 878}], "protocol role counts")
    # Independent official model param/head/init recomputation.
    for modality, cls_name in (("audio", "Audio_ResNet"), ("video", "Video_ResNet")):
        cls = getattr(crema, cls_name)
        def args_for(n):
            return EasyDict({"d_model": 512, "num_classes": n, "fc_inner": 64, "dropout": 0.1, "clip_grad": False, "bias_infusion": {"method": False}, "multi_loss": {"multi_supervised_w": {"combined": 1, "c": 0, "g": 0}}})
        deterministic(0); m6 = cls(args=args_for(6), encs=[])
        sd6 = {k: v.detach().cpu().clone() for k, v in m6.state_dict().items()}
        deterministic(7); m6b = cls(args=args_for(6), encs=[])
        check([state_dict_sha256(sd6) == EXPECTED_INIT[modality]], f"seed0 init hash recompute {modality}")
        check([state_dict_sha256(sd6) != state_dict_sha256(m6b.state_dict())], f"seed7 differs {modality}")
        deterministic(109); m7 = cls(args=args_for(7), encs=[])
        p6 = int(sum(p.numel() for p in m6.parameters())); p7 = int(sum(p.numel() for p in m7.parameters()))
        check([p6 == EXPECTED_PARAMS6[modality] and p7 == EXPECTED_PARAMS7[modality] and p7 - p6 == 513], f"param counts {modality}")
        head_w = "aclassifier.weight" if modality == "audio" else "vclassifier.0.weight"
        check([len(sd6) == 122 and len(m7.state_dict()) == 122 and tuple(sd6[head_w].shape) == (6, 512) and tuple(m7.state_dict()[head_w].shape) == (7, 512)], f"head shapes {modality}")
        res6 = cls(args=args_for(6), encs=[]).load_state_dict(sd6, strict=True)
        check([list(res6.missing_keys) == [] and list(res6.unexpected_keys) == []], f"strict self load {modality}")
        failed = False
        try:
            cls(args=args_for(7), encs=[]).load_state_dict(sd6, strict=True)
        except RuntimeError:
            failed = True
        check([failed], f"cross-head strict fail {modality}")
    # Independent official training dataset role/label/isolation checks.
    media_root = Path(spec["inputs"]["training_media_root"])
    assets_root = Path(spec["inputs"]["training_assets_root"])
    norm_path = Path(spec["inputs"]["norm_path"])
    check([media_root == stage.parent / "paper_a-a1e0r2/role_dataset/probe_media_v1" or str(media_root).endswith("paper_a-a1e0r2/role_dataset/probe_media_v1")], "training media root path")
    ds_cfg = EasyDict({"training_params": {"seed": 0}, "dataset": {"assets_root": str(assets_root), "data_roots": str(media_root), "norm_wav_path": str(norm_path), "norm": False, "return_data": {"video": True, "spectrogram": True, "audio": False, "face": False}, "data_split": {"method": "non_inclusive", "fold": 0}, "fps": 1, "sampling_rate": 22050, "num_frame": 3, "ironic_rate": 0.0, "ironic_label_name": "SARCASM", "ironic_modes": ["train", "val"]}})
    ds_train = dl.IronyCremadDataset(config=ds_cfg, mode="train")
    ds_val = dl.IronyCremadDataset(config=ds_cfg, mode="val")
    ds_test = dl.IronyCremadDataset(config=ds_cfg, mode="test")
    exp_train = [x["video_clip_id"] for x in rows_by_role["source_train"]]
    exp_val = [x["video_clip_id"] for x in rows_by_role["source_select"]]
    check([len(ds_train) == 2753 and len(ds_val) == 628 and len(ds_test) == 0 and list(ds_train.item) == exp_train and list(ds_val.item) == exp_val], "replay official source roles")
    check([all(int(l) == int(r["original_emotion"]) for l, r in zip(ds_train.label, rows_by_role["source_train"])) and all(int(l) == int(r["original_emotion"]) for l, r in zip(ds_val.label, rows_by_role["source_select"]))], "replay original six-class labels")
    check([set(int(x) for x in ds_train.label) == set(range(6)) and set(int(x) for x in ds_val.label) == set(range(6)) and int(ds_train.ironic_mask.sum()) == 0 and int(ds_val.ironic_mask.sum()) == 0 and np.array_equal(ds_train.audio_src_index, np.arange(2753)) and np.array_equal(ds_val.audio_src_index, np.arange(628))], "replay source-only labels/audio identity")
    forbidden = {x["video_clip_id"] for x in rows_by_role["source_assess"] + rows_by_role["development_assess"]}
    actual_audio = {p.name for p in (media_root / "AudioWAV").glob("*.wav")}
    check([actual_audio == set(exp_train) | set(exp_val) and len(actual_audio) == 3381 and not (actual_audio & forbidden)], "replay training media isolation")
    train_tf = [type(t).__name__ for t in ds_train.video_transforms["train"].transforms]
    val_tf = [type(t).__name__ for t in ds_val.video_transforms["val"].transforms]
    check([train_tf == ["ToTensor", "RandomResizedCrop", "RandomHorizontalFlip", "Normalize"] and val_tf == ["ToTensor", "Resize", "Normalize"]], "replay official transforms")
    # Preflight reproducibility/early stop files
    pre = spec["preflight_verification"]
    for modality in ("audio", "video"):
        pair = []
        for run in (1, 2):
            key = f"repro_{modality}_run{run}"
            out = stage / f"training/preflight/run_repro_{modality}_run{run}"
            sp = out / "training_run_summary_private.json"
            s = json.loads(sp.read_text())
            check([s["status"] == "COMPLETED_OFFICIAL_SOURCE_ONLY_TRAINING" and s["snapshot"]["initial_state_sha256"] == EXPECTED_INIT[modality]], f"preflight {key} status/init")
            check([sha256_file(sp) == pre[key]["summary_sha256"] and s["official_checkpoint_sha256"] == pre[key]["checkpoint_sha256"]], f"preflight {key} hashes")
            ck = torch.load(s["official_checkpoint_path"], map_location="cpu", weights_only=False)
            check([state_dict_sha256(ck["best_model_accuracy_state_dict"]) == pre[key]["selected_state_sha256"] == s["selected_state_dict_sha256"] and state_dict_sha256(ck["model_state_dict"]) == pre[key]["final_model_state_sha256"]], f"preflight {key} states")
            check([abs(pre[key]["independent_recomputed_val_accuracy"] - pre[key]["selected_best_accuracy"]) <= 1e-7 and pre[key]["selected_best_accuracy"] == max(pre[key]["logged_val_accuracies"])], f"preflight {key} metrics/selection")
            pair.append((s["snapshot"]["initial_state_sha256"], s["selected_state_dict_sha256"], s["checkpoint_model_state_dict_sha256"], pre[key]["logged_val_accuracies"]))
        check([pair[0] == pair[1]], f"preflight reproducibility exact {modality}")
    early = pre["early_audio"]
    es = json.loads((stage / "training/preflight/run_early_audio/training_run_summary_private.json").read_text())
    check([es["early_stop_flag"] is True and es["stopping_reason"].startswith("early_stopping_patience") and early["status"] == "PASS"], "preflight early stopping")
    eck = torch.load(es["official_checkpoint_path"], map_location="cpu", weights_only=False)
    check([state_dict_sha256(eck["best_model_accuracy_state_dict"]) == es["selected_state_dict_sha256"]], "preflight early selected state")
    check([abs(es["best_accuracy_log"]["acc"]["combined"] - early["selected_best_accuracy"]) <= 1e-12 and abs(early["independent_recomputed_val_accuracy"] - early["selected_best_accuracy"]) <= 1e-7], "preflight early accuracy")
    return {"passed": True, "preflight_repro_exact_audio": True, "preflight_repro_exact_video": True, "preflight_early_stop_verified": True, "official_source_hashes_verified": len(EXPECTED_SOURCE_HASHES), "official_model_heads_params_init_recomputed": True}


def replay_full_training(receipts: Path, stage: Path, e0r2: Path, synib_root: Path, crema, dl, deterministic) -> dict[str, Any]:
    vr_path = receipts / "A1E1A_BACKBONE_TRAINING_VERIFICATION_RECEIPT.json"
    vr = json.loads(vr_path.read_text())
    priv_path = stage / "reference_v1/backbone_training_verification_private_v1.json"
    priv = json.loads(priv_path.read_text())
    check([vr["status"] == "FULL_BACKBONE_TRAINING_TECHNICALLY_VERIFIED" and vr["all_checks_passed"] is True and sha256_file(priv_path) == vr["private_results_sha256"]], "full verification receipt/hash")
    fr = json.loads((receipts / "A1E1A_PRE_TRAINING_FREEZE_RECEIPT.json").read_text())
    check([vr["freeze_receipt_sha256"] == sha256_file(receipts / "A1E1A_PRE_TRAINING_FREEZE_RECEIPT.json") and vr["frozen_spec_sha256"] == fr["frozen_spec_sha256"]], "full verification freeze linkage")
    protocol = json.loads((e0r2 / "role_dataset/protocol_r_role_manifest_private_v1.json").read_text())
    rows_by_role = {r: sorted([x for x in protocol["rows"] if x["role"] == r], key=lambda z: int(z["row_index_in_role"])) for r in ("source_train", "source_select", "source_assess", "development_assess")}
    forbidden = {x["video_clip_id"] for x in rows_by_role["source_assess"] + rows_by_role["development_assess"]}
    media_root = Path(json.loads((stage / "training/frozen_spec_v1.json").read_text())["inputs"]["training_media_root"])
    audio_files = {p.name for p in (media_root / "AudioWAV").glob("*.wav")}
    check([len(audio_files) == 3381 and not (audio_files & forbidden)], "full replay training media isolation")
    results = {}
    for modality in ("audio", "video"):
        rpub = vr["results"][modality]
        summary_path = stage / f"training/runs/{modality}_seed0/training_run_summary_private.json"
        summary = json.loads(summary_path.read_text())
        check([summary["status"] == "COMPLETED_OFFICIAL_SOURCE_ONLY_TRAINING" and summary["run_kind"] == "full" and summary["modality"] == modality and summary["seed"] == 0 and summary["probe_checkpoint_reused"] is False], f"full replay summary {modality}")
        check([summary["snapshot"]["initial_state_sha256"] == EXPECTED_INIT[modality] == rpub["initial_state_sha256"] and summary["snapshot"]["n_parameters"] == EXPECTED_PARAMS6[modality]], f"full replay init/params {modality}")
        check([summary["snapshot"]["train_rows"] == 2753 and summary["snapshot"]["val_rows"] == 628 and summary["snapshot"]["test_rows"] == 0 and summary["snapshot"]["train_audio_source_identity"] is True and summary["snapshot"]["val_audio_source_identity"] is True], f"full replay roles {modality}")
        ckpt_path = Path(summary["official_checkpoint_path"])
        check([ckpt_path.is_file() and sha256_file(ckpt_path) == summary["official_checkpoint_sha256"] == rpub["checkpoint_sha256"]], f"full replay ckpt hash {modality}")
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        req = ["model_state_dict", "best_model_accuracy_state_dict", "best_model_loss_state_dict", "optimizer_state_dict", "scheduler_state_dict", "logs", "configs"]
        check([all(k in ck for k in req)], f"full replay ckpt keys {modality}")
        selected_path = Path(summary["selected_state_dict_path"])
        selected_obj = torch.load(selected_path, map_location="cpu", weights_only=False)
        selected_sd = selected_obj["state_dict"]
        check([sha256_file(selected_path) == summary["selected_state_dict_file_sha256"] == rpub["selected_state_dict_file_sha256"] and state_dict_sha256(selected_sd) == summary["selected_state_dict_sha256"] == rpub["selected_state_sha256"]], f"full replay selected hash {modality}")
        check([state_dict_sha256(ck["best_model_accuracy_state_dict"]) == state_dict_sha256(selected_sd) and all(torch.equal(selected_sd[k], ck["best_model_accuracy_state_dict"][k]) for k in selected_sd) and all(torch.equal(selected_sd[k], selected_obj["state_dict"][k]) for k in selected_sd)], f"full replay selected tensor values {modality}")
        check([state_dict_sha256(ck["model_state_dict"]) == rpub["final_model_state_sha256"]], f"full replay model state hash {modality}")
        # Selected state must not equal probe quarantine files; no probe path referenced.
        probe = json.loads((e0r2 / "training/probe_results_private_v1.json").read_text())
        probe_hashes = {probe["results"][m]["quarantined_probe_checkpoint"]["sha256"] for m in ("audio", "video")}
        check([summary["selected_state_dict_sha256"] not in probe_hashes and summary["official_checkpoint_sha256"] not in probe_hashes and "probe_quarantine" not in str(summary_path)], f"full replay no probe reuse {modality}")
        # Strict official load of selected state + cross-head fail + fresh seed0 init recompute.
        cfg_m = json.loads(Path(summary["config_path"]).read_text()); cfg_d = json.loads(Path(summary["default_config_path"]).read_text())
        merged = merge_configs(cfg_d, cfg_m)
        margs = EasyDict(copy.deepcopy(merged["model"]["args"])); margs.num_classes = 6; margs.cls_type = "mlp"
        cls = getattr(crema, "Audio_ResNet" if modality == "audio" else "Video_ResNet")
        model = cls(args=margs, encs=[])
        res = model.load_state_dict(selected_sd, strict=True)
        check([list(res.missing_keys) == [] and list(res.unexpected_keys) == [] and all(torch.equal(model.state_dict()[k], selected_sd[k]) for k in selected_sd)], f"replay strict official selected load {modality}")
        margs7 = EasyDict(copy.deepcopy(merged["model"]["args"])); margs7.num_classes = 7; margs7.cls_type = "mlp"
        failed = False
        try:
            cls(args=margs7, encs=[]).load_state_dict(selected_sd, strict=True)
        except RuntimeError:
            failed = True
        check([failed], f"replay selected cross-head strict fail {modality}")
        deterministic(0); fresh = cls(args=margs, encs=[])
        check([state_dict_sha256(fresh.state_dict()) == EXPECTED_INIT[modality]], f"replay seed0 init recompute full {modality}")
        # Optimizer / scheduler / early-stop semantics independent replay.
        logs = ck["logs"]
        train_logs = logs["train_logs"]; val_logs = logs["val_logs"]
        check([len(train_logs) > 0 and len(val_logs) > 0 and set(train_logs.keys()) == set(val_logs.keys())], f"replay log keys {modality}")
        lr_flat = []
        for key in sorted(train_logs.keys(), key=lambda x: int(x)):
            lr_flat.extend(float(v) for v in train_logs[key]["learning_rate"])
        check([len(lr_flat) == int(summary["snapshot"]["final_logs_step"])], f"replay lr length {modality}")
        # Independent torch scheduler replay without importing SynIB WarmupScheduler.
        dummy = torch.nn.Parameter(torch.zeros(1))
        base_lr = 0.001 if modality == "audio" else 0.0001
        opt_i = torch.optim.Adam([dummy], lr=base_lr, betas=(0.9, 0.999), eps=1e-07, weight_decay=0.0001)
        after_i = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer=opt_i, T_0=4, T_mult=2)
        expected_lrs = []
        for k in range(1, len(lr_flat) + 1):
            if k < 780:
                for pg in opt_i.param_groups:
                    pg["lr"] = base_lr
            else:
                after_i.step(k)
            expected_lrs.append(float(opt_i.param_groups[0]["lr"]))
        max_lr_diff = float(np.max(np.abs(np.asarray(lr_flat) - np.asarray(expected_lrs)))) if lr_flat else 0.0
        check([max_lr_diff <= 1e-12], f"replay lr schedule mismatch {modality}: {max_lr_diff}")
        opt = ck["optimizer_state_dict"]; pg = opt["param_groups"]
        check([len(pg) == 1 and "initial_lr" in pg[0] and float(pg[0]["initial_lr"]) == base_lr and tuple(pg[0]["betas"]) == (0.9, 0.999) and float(pg[0]["eps"]) == 1e-07 and float(pg[0]["weight_decay"]) == 0.0001], f"replay optimizer defaults {modality}")
        opt_steps = set()
        for st in opt["state"].values():
            if isinstance(st, dict) and "step" in st:
                s = st["step"]; opt_steps.add(int(s.item()) if torch.is_tensor(s) else int(s))
        exp_step = int(summary["snapshot"]["final_logs_step"]) + (1 if (summary["early_stop_flag"] and int(summary["final_epoch_logged"]) < int(summary["snapshot"]["config"]["max_epoch"])) else 0)
        check([opt_steps == {exp_step}], f"replay optimizer state steps {modality}")
        sched_state = torch.load(summary["scheduler_state_dict_path"], map_location="cpu", weights_only=False)
        check([isinstance(sched_state, dict) and sched_state == ck["scheduler_state_dict"] and sha256_file(Path(summary["scheduler_state_dict_path"])) == summary["scheduler_state_dict_file_sha256"]], f"replay scheduler state {modality}")
        check([len(sched_state) == 0 and summary["scheduler_state_dict_keys"] == []], f"replay official empty WarmupScheduler state_dict behavior {modality}")
        # Checkpoint selection independent replay.
        val_key_map = {int(k): k for k in val_logs.keys()}
        val_steps = sorted(val_key_map.keys())
        accs = {s: float(val_logs[val_key_map[s]]["acc"]["combined"]) for s in val_steps}
        best_log = logs["best_logs"]["best_vaccuracy"]
        best_acc = float(best_log["acc"]["combined"]); best_step = int(best_log["step"])
        check([abs(best_acc - max(accs.values())) <= 1e-12 and abs(accs[best_step] - best_acc) <= 1e-12], f"replay best accuracy selection {modality}")
        max_seen = -1.0; first_best = None
        for s in val_steps:
            if accs[s] > max_seen:
                max_seen = accs[s]; first_best = s
        check([first_best == best_step], f"replay first strict max step {modality}")
        check([bool(summary["early_stop_flag"]) == rpub["early_stop_flag"] and summary["stopping_reason"] == rpub["stopping_reason"]], f"replay stopping reason {modality}")
        if summary["early_stop_flag"]:
            check([summary["stopping_reason"].startswith("early_stopping_patience")], f"replay early reason {modality}")
        else:
            check([summary["stopping_reason"].startswith("max_epoch") or int(summary["final_epoch_logged"]) == 1500], f"replay max epoch reason {modality}")
        # Independent source_select metrics recompute from selected state using official val loader/model on CPU.
        diag = eval_official_val(crema, dl, modality, selected_sd, summary, rows_by_role)
        pub_diag = rpub["source_select_diagnostics"]
        check([abs(diag["accuracy"] - float(pub_diag["accuracy"])) <= 1e-7 and abs(diag["accuracy"] - best_acc) <= 1e-7], f"replay source_select accuracy {modality}")
        check([abs(diag["macro_f1"] - float(pub_diag["macro_f1"])) <= 1e-7 and abs(diag["balanced_accuracy"] - float(pub_diag["balanced_accuracy"])) <= 1e-7], f"replay source_select f1/bacc {modality}")
        check([diag["support"] == {int(k): int(v) for k, v in pub_diag["per_class_support"].items()}], f"replay source_select support {modality}")
        check([rpub["strict_load_exact_tensor_equal"] is True and rpub["selected_state_distinct_from_probe_quarantine"] is True and rpub["optimizer_state_steps"] == [exp_step]], f"replay rpub flags {modality}")
        results[modality] = {
            "passed": True,
            "final_epoch": int(summary["final_epoch_logged"]),
            "final_step": int(summary["snapshot"]["final_logs_step"]),
            "optimizer_state_steps": exp_step,
            "early_stop_flag": bool(summary["early_stop_flag"]),
            "stopping_reason": summary["stopping_reason"],
            "best_val_accuracy_logged": best_acc,
            "best_val_accuracy_step": best_step,
            "val_epochs_logged": len(val_logs),
            "independent_source_select_metrics": {"accuracy": diag["accuracy"], "macro_f1": diag["macro_f1"], "balanced_accuracy": diag["balanced_accuracy"], "support": diag["support"]},
            "scheduler_lr_replay_max_abs_diff": max_lr_diff,
            "scheduler_lr_replay_steps": len(lr_flat),
            "selected_state_sha256": summary["selected_state_dict_sha256"],
        }
    return {"passed": True, "modalities": results}


def replay_full_media(receipts: Path, stage: Path, e0r2: Path) -> dict[str, Any]:
    mp_path = receipts / "A1E1A_FULL_ROLE_MEDIA_RECEIPT.json"
    mp = json.loads(mp_path.read_text())
    priv_path = stage / "reference_v1/full_role_media_private_v1.json"
    priv = json.loads(priv_path.read_text())
    check([mp["status"] == "FULL_PROTOCOL_R_MEDIA_MATERIALIZED_AND_PAIRINGS_VERIFIED" and sha256_file(priv_path) == mp["private_results_sha256"]], "full media receipt/hash")
    protocol_path = e0r2 / "role_dataset/protocol_r_role_manifest_private_v1.json"
    check([sha256_file(protocol_path) == mp["protocol_role_manifest_sha256"]], "media protocol manifest hash")
    protocol = json.loads(protocol_path.read_text())
    roles = ["source_train", "source_select", "source_assess", "development_assess"]
    rows_by_role = {r: sorted([x for x in protocol["rows"] if x["role"] == r], key=lambda z: int(z["row_index_in_role"])) for r in roles}
    expected_counts = {"source_train": 2753, "source_select": 628, "source_assess": 661, "development_assess": 878}
    check([{r: len(rows_by_role[r]) for r in roles} == expected_counts], "media role counts")
    all_rows = [r for role in roles for r in rows_by_role[role]]
    all_clips = [r["video_clip_id"] for r in all_rows]
    check([len(all_clips) == 4920 and len(set(all_clips)) == 4920], "media row/clip uniqueness")
    media_root = Path(priv["media_root"])
    entries = []
    total = 0
    for p in sorted(x for x in media_root.rglob("*") if x.is_file()):
        sz = p.stat().st_size
        total += sz
        entries.append({"relpath": str(p.relative_to(media_root)), "bytes": sz, "sha256": sha256_file(p)})
    mhash = hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    check([len(entries) == int(mp["file_count"]) and total == int(mp["total_apparent_bytes"]) and mhash == mp["media_files_manifest_sha256"] == priv["media_files_manifest_sha256"]], "full media files manifest recompute")
    check([mp["total_apparent_bytes"] <= 10737418240], "full media storage within 10GiB")
    audio_files = {p.name for p in (media_root / "AudioWAV").glob("*.wav")}
    video_dirs = {p.name for p in (media_root / "Image-01-FPS").iterdir() if p.is_dir()}
    exp_uids = {c.rsplit(".wav", 1)[0] for c in all_clips}
    check([audio_files == set(all_clips) and len(audio_files) == 4920 and video_dirs == exp_uids and len(video_dirs) == 4920 and len({p.name for p in (media_root / "Face_features").glob("*.npy")}) == 4920], "full media audio/video/face sets")
    # Verify all original audio hashes and WAV validity, and independent protocol donor replay.
    for r in all_rows:
        p = media_root / "AudioWAV" / r["video_clip_id"]
        if sha256_file(p) != r["original_audio_sha256"]:
            raise ValueError("Replay full media original audio hash mismatch")
        b = p.read_bytes()
        if len(b) < 44 or b[:4] != b"RIFF" or b[8:12] != b"WAVE":
            raise ValueError("Replay full media invalid WAV")
    role_checks = {}
    for role in roles:
        rr = rows_by_role[role]
        clips = [r["video_clip_id"] for r in rr]
        base_labels = [int(r["original_emotion"]) for r in rr]
        src_i, lab_i, ironic_i = independent_donor(clips, base_labels, 109)
        src_i2, lab_i2, ironic_i2 = independent_donor(clips, base_labels, 109)
        check([src_i == src_i2 and lab_i == lab_i2 and np.array_equal(ironic_i, ironic_i2)], f"replay donor determinism {role}")
        for i, row in enumerate(rr):
            if clips[int(src_i[i])] != row["audio_source_clip_id"] or int(lab_i[i]) != int(row["label"]) or bool(ironic_i[i]) != bool(row["is_ironic"]):
                raise ValueError(f"Replay donor pairing mismatch {role} row {i}")
            if not (media_root / "AudioWAV" / row["audio_source_clip_id"]).is_file() or not (media_root / "Image-01-FPS" / row["video_clip_id"].rsplit(".wav", 1)[0]).is_dir():
                raise ValueError("Replay reconstructed media pair path missing")
        assets_root = Path(priv["assets_root"]) / role
        split_path = assets_root / "metadata/data_splits_val.pkl"
        split = json.loads(split_path.read_text())
        check([split == {"1": {"train": [], "val": [f"{c}-0" for c in clips], "test": []}}], f"replay role assets split {role}")
        check([sha256_file(split_path) == mp["role_verification"][role]["role_split_sha256"]], f"replay role split hash {role}")
        check([mp["role_verification"][role]["official_dataset_order_matches_manifest"] is True and mp["role_verification"][role]["official_audio_src_index_matches_frozen_manifest"] is True], f"replay role verification flags {role}")
        row_hash = hashlib.sha256("\n".join(clips).encode()).hexdigest()
        check([mp["role_verification"][role]["row_order_hash"] == row_hash], f"replay role row order hash {role}")
    check([mp["confirmation_or_test_accessed"] is False and mp["assessment_media_extracted_after_training_verification"] is True], "full media scope flags")
    return {"passed": True, "files_rehashed": len(entries), "total_apparent_bytes": total, "original_audio_hash_checks": len(all_rows), "role_donor_pairings_replayed": 4920}


def replay_features(receipts: Path, stage: Path, e0r2: Path) -> dict[str, Any]:
    fp_path = receipts / "A1E1A_FEATURE_QUALIFICATION_RECEIPT.json"
    fp = json.loads(fp_path.read_text())
    priv_path = stage / "features/feature_provenance_private_v1.json"
    priv = json.loads(priv_path.read_text())
    check([fp["status"] == "FROZEN_512D_FEATURES_EXTRACTED_ALL_PROTOCOL_R_ROLES_VERIFIED" and sha256_file(priv_path) == fp["private_results_sha256"]], "feature receipt/hash")
    check([fp["all_roles_extracted_twice_bitwise_deterministic"] is True and fp["pairings_verified_against_frozen_protocol_r"] is True and fp["classifier_input_equals_features_exact"] is True], "feature flags")
    check([fp["no_readout_fit_scoring_calibration_pid_lsmi_or_assessment_metrics"] is True and fp["confirmation_or_test_accessed"] is False], "feature scope flags")
    vr_sha = sha256_file(receipts / "A1E1A_BACKBONE_TRAINING_VERIFICATION_RECEIPT.json")
    mp_sha = sha256_file(receipts / "A1E1A_FULL_ROLE_MEDIA_RECEIPT.json")
    check([fp["training_verification_receipt_sha256"] == vr_sha and fp["full_role_media_receipt_sha256"] == mp_sha], "feature prerequisite receipt linkage")
    protocol_path = e0r2 / "role_dataset/protocol_r_role_manifest_private_v1.json"
    check([fp["protocol_role_manifest_sha256"] == sha256_file(protocol_path)], "feature protocol manifest hash")
    protocol = json.loads(protocol_path.read_text())
    roles = ["source_train", "source_select", "source_assess", "development_assess"]
    rows_by_role = {r: sorted([x for x in protocol["rows"] if x["role"] == r], key=lambda z: int(z["row_index_in_role"])) for r in roles}
    vr = json.loads((receipts / "A1E1A_BACKBONE_TRAINING_VERIFICATION_RECEIPT.json").read_text())
    expected_files = {stage / "features/features_v1" / m / f"{r}_features.npy" for m in ("audio", "video") for r in roles}
    actual_files = {p for p in (stage / "features/features_v1").rglob("*") if p.is_file()}
    check([actual_files == expected_files and len(actual_files) == 8], "feature files exact eight arrays only")
    feat_results = {}
    for modality in ("audio", "video"):
        # Verify selected checkpoint file/state matches full verification and private provenance.
        check([fp["results"][modality]["selected_state_sha256"] == vr["results"][modality]["selected_state_sha256"] and fp["results"][modality]["checkpoint_sha256"] == vr["results"][modality]["checkpoint_sha256"]], f"feature checkpoint provenance {modality}")
        role_res = {}
        for role in roles:
            rr = rows_by_role[role]
            path = stage / "features/features_v1" / modality / f"{role}_features.npy"
            arr = np.load(path)
            check([arr.dtype == np.float32 and arr.ndim == 2 and arr.shape == (len(rr), 512) and bool(np.isfinite(arr).all())], f"feature array finite/shape {modality} {role}")
            pub_r = fp["results"][modality]["roles"][role]
            check([pub_r["feature_shape"] == [len(rr), 512] and pub_r["all_finite"] is True and pub_r["repeat_bitwise_equal"] is True and pub_r["repeat_max_abs_diff"] == 0.0 and pub_r["classifier_input_equals_features_exact"] is True], f"feature role flags {modality} {role}")
            check([sha256_file(path) == pub_r["feature_array_sha256"] == priv["results"][modality]["roles"][role]["feature_array_sha256"]], f"feature file hash {modality} {role}")
            row_hash = hashlib.sha256("\n".join(x["video_clip_id"] for x in rr).encode()).hexdigest()
            check([pub_r["role_row_order_hash"] == row_hash], f"feature row order hash {modality} {role}")
            swaps = sum(1 for x in rr if x["audio_source_clip_id"] != x["video_clip_id"])
            check([pub_r["reconstructed_ironic_audio_swap_pairs"] == swaps and pub_r["pairing_manifest_verified"] is True], f"feature swap pairings {modality} {role}")
            mapping_rows = priv["row_mapping_private"][modality][role]["rows"]
            check([len(mapping_rows) == len(rr) and all(mapping_rows[i]["video_clip_id"] == rr[i]["video_clip_id"] and mapping_rows[i]["audio_source_clip_id"] == rr[i]["audio_source_clip_id"] and int(mapping_rows[i]["label"]) == int(rr[i]["label"]) and bool(mapping_rows[i]["is_ironic"]) == bool(rr[i]["is_ironic"]) and int(mapping_rows[i]["row_index"]) == i for i in range(len(rr)))], f"feature private row mapping {modality} {role}")
            role_res[role] = {"rows": len(rr), "shape": list(arr.shape), "feature_sha256": pub_r["feature_array_sha256"], "all_finite": True, "pairing_swaps": swaps, "repeat_bitwise_equal": True}
        feat_results[modality] = role_res
    # Independent GPU feature replay receipt.
    fr_path = receipts / "A1E1A_FEATURE_REPLAY_RECEIPT.json"
    fr = json.loads(fr_path.read_text())
    fr_priv_path = stage / "reference_v1/feature_replay_private_v1.json"
    fr_priv = json.loads(fr_priv_path.read_text())
    check([fr["status"] == "VERIFIED" and sha256_file(fr_priv_path) == fr["private_results_sha256"] and fr["zero_production_acmmm_imports"] is True], "feature replay receipt/status")
    check([fr["feature_receipt_sha256"] == sha256_file(fp_path) and fr["verification_receipt_sha256"] == vr_sha and fr["media_receipt_sha256"] == mp_sha], "feature replay receipt linkage")
    check([fr["all_roles_replayed_within_tolerance"] is True and fr["max_abs_diff_across_all_roles"] <= float(fr["tolerance"]) == 1e-6], "feature replay tolerance")
    check([fr["no_scoring_or_assessment_metrics"] is True and fr["confirmation_or_test_accessed"] is False], "feature replay scope")
    for modality in ("audio", "video"):
        check([fr["results"][modality]["selected_state_sha256"] == vr["results"][modality]["selected_state_sha256"]], f"feature replay selected state {modality}")
        for role in roles:
            rr = fr["results"][modality]["roles"][role]
            check([rr["max_abs_diff_vs_saved"] <= float(fr["tolerance"]) and rr["saved_feature_sha256"] == feat_results[modality][role]["feature_sha256"] and rr["pairing_and_order_verified"] is True], f"feature replay role {modality} {role}")
    return {"passed": True, "modalities": feat_results, "feature_replay_max_abs_diff": fr["max_abs_diff_across_all_roles"], "feature_replay_bitwise_equal_all_roles": fr["bitwise_equal_all_roles"], "feature_replay_job": fr.get("job")}


def replay_resources(receipts: Path, stage: Path) -> dict[str, Any]:
    p = receipts / "A1E1A_RESOURCE_ACCOUNTING_RECEIPT.json"
    pub = json.loads(p.read_text())
    check([pub["status"] == "WITHIN_A1E1A_CEILINGS" and pub["all_caps_passed"] is True and all(pub["checks"].values())], "resource accounting gates")
    check([pub["caps"]["gpu_a6000_hours"] == 24.0 and pub["caps"]["max_concurrent_a6000_gpus"] == 2 and pub["caps"]["allocated_cpu_core_hours"] == 200.0 and pub["caps"]["additional_storage_bytes"] == 10737418240], "resource caps declared")
    jobs = pub["slurm_jobs"]
    valid_prefixes = ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY")
    check([len(jobs) >= 8 and all(j["job_id"] and str(j["state"]).startswith(valid_prefixes) for j in jobs)], "resource job records")
    gpu_hours = sum(float(j["gpu_hours"]) for j in jobs)
    cpu_core_hours = sum(float(j["allocated_cpu_core_hours"]) for j in jobs)
    approx(gpu_hours, float(pub["totals"]["slurm_gpu_a6000_hours"]), 1e-9, "resource gpu sum")
    approx(cpu_core_hours, float(pub["totals"]["slurm_allocated_cpu_core_hours"]), 1e-9, "resource cpu sum")
    for j in jobs:
        approx(float(j["gpu_hours"]), float(j["elapsed_seconds"]) / 3600.0 * int(j["gpus"]), 1e-9, f"resource job gpu {j['job_id']}")
        approx(float(j["allocated_cpu_core_hours"]), float(j["elapsed_seconds"]) * float(j["alloc_cpus"]) / 3600.0, 1e-9, f"resource job cpu {j['job_id']}")
    check([gpu_hours <= 24.0 and cpu_core_hours <= 200.0 and int(pub["totals"]["max_concurrent_a6000_gpus_observed"]) <= 2], "resource slurm caps/concurrency")
    check([float(pub["totals"]["total_cpu_core_hours_including_local_scripts"]) <= 200.0 and float(pub["totals"]["total_gpu_a6000_hours"]) <= 24.0], "resource totals caps")
    check([int(pub["totals"]["new_dataset_download_bytes"]) == 0 and int(pub["totals"]["new_checkpoint_download_bytes"]) == 0 and int(pub["totals"]["confirmation_access_bytes"]) == 0], "resource zero download/confirmation")
    check([int(pub["totals"]["stage_root_apparent_bytes_at_accounting"]) <= 10737418240 and int(pub["totals"]["stage_root_apparent_bytes_at_accounting"]) > 0], "resource storage cap")
    check([pub["local_script_cpu_seconds_recorded_floor"] > 0], "resource local cpu floor")
    return {"passed": True, "slurm_gpu_a6000_hours": gpu_hours, "slurm_allocated_cpu_core_hours": cpu_core_hours, "max_concurrent_a6000_gpus_observed": int(pub["totals"]["max_concurrent_a6000_gpus_observed"]), "within_caps": True}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_DEFAULT)
    parser.add_argument("--e0r2-root", type=Path, default=E0R2_DEFAULT)
    parser.add_argument("--synib-root", type=Path, default=SYNIB_DEFAULT)
    parser.add_argument("--receipts-dir", type=Path, default=PUBLIC_RECEIPT_DIR)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E1A_INDEPENDENT_REPLAY_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    try:
        checked: dict[str, Any] = {}
        crema, dl, deterministic = install_stubs_and_load_official(Path(args.synib_root))
        checked["pre_training_fidelity_and_preflight"] = replay_pre_training(Path(args.receipts_dir), Path(args.stage_root), Path(args.e0r2_root), Path(args.synib_root), crema, dl, deterministic)
        checked["full_backbone_training_verification"] = replay_full_training(Path(args.receipts_dir), Path(args.stage_root), Path(args.e0r2_root), Path(args.synib_root), crema, dl, deterministic)
        checked["full_role_media_and_pairings"] = replay_full_media(Path(args.receipts_dir), Path(args.stage_root), Path(args.e0r2_root))
        checked["feature_extraction_and_replay"] = replay_features(Path(args.receipts_dir), Path(args.stage_root), Path(args.e0r2_root))
        checked["resource_accounting"] = replay_resources(Path(args.receipts_dir), Path(args.stage_root))
        check([all(v["passed"] for v in checked.values())], "all A1-E1A replay stages")
        receipt = {
            "schema_version": "paper_a_a1e1a_independent_replay_receipt_v1",
            "status": "VERIFIED",
            "stages": checked,
            "all_stages_passed": True,
            "source_receipt_hashes": {
                fn: sha256_file(Path(args.receipts_dir) / fn)
                for fn in (
                    "A1E1A_PRE_TRAINING_FREEZE_RECEIPT.json",
                    "A1E1A_BACKBONE_TRAINING_VERIFICATION_RECEIPT.json",
                    "A1E1A_FULL_ROLE_MEDIA_RECEIPT.json",
                    "A1E1A_FEATURE_QUALIFICATION_RECEIPT.json",
                    "A1E1A_FEATURE_REPLAY_RECEIPT.json",
                    "A1E1A_RESOURCE_ACCOUNTING_RECEIPT.json",
                )
            },
            "elapsed_seconds": float(time.time() - t0),
            "gpu_hours": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        log_path = write_versioned_log(args.log_root, "e1a_independent_replay_formal_run", json.dumps({"status": "VERIFIED", "stages": {k: v["passed"] for k, v in checked.items()}, "elapsed_seconds": receipt["elapsed_seconds"], "public_receipt_sha256": sha256_file(args.public_receipt)}, indent=2))
        print(json.dumps({"status": "VERIFIED", "stages": {k: v["passed"] for k, v in checked.items()}, "elapsed_seconds": receipt["elapsed_seconds"], "log": str(log_path)}, indent=2))
    except Exception:
        import traceback
        path = write_versioned_log(Path(args.log_root), "e1a_independent_replay_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(path)}))
        raise


if __name__ == "__main__":
    main()
