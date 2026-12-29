"""Official architecture-matched fully random downstream encoders for P6-C.

Constructs CBraMod (F1) and LaBraM Base (F2) from the pinned official source
under explicit deterministic seeding, without loading any pretrained checkpoint
or tokenizer/quantizer state. Records full parameter/buffer provenance and
state fingerprints for P6-C qualification and extraction.
"""
from __future__ import annotations

import hashlib
import importlib
import random
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

_P6A1_DIR_STR = str(Path(__file__).resolve().parent.parent / "p6a1")
if _P6A1_DIR_STR not in sys.path:
    sys.path.insert(0, _P6A1_DIR_STR)

from p6a1_common import CHANNELS_19, WINDOW_SAMPLES
from p6a1_data import DataContractError
from p6c_common import ARCHITECTURES, ENCODER_SPECS, P6A1_DIR, P6CError, RANDOM_SEEDS, sha256_bytes

if str(P6A1_DIR) not in sys.path:
    sys.path.insert(0, str(P6A1_DIR))

EXPECTED_SOURCE = {
    "F1": {
        "repo_revision": "b9e961003214326972c567eff390e75b0287e32a",
        "model_source_file": "models/cbramod.py",
        "model_source_sha256": "caa7c5a0e4acd488a6f625b56f7b54dc4e7190d6b68ef5b76dff2cef86874a14",
        "checkpoint_sha256": "0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178",
    },
    "F2": {
        "repo_revision": "c431221e6cfd23dbfa9950e0180682fb322b0548",
        "model_source_file": "modeling_finetune.py",
        "model_source_sha256": "7b3514c9a661ebd417a2dd9834a9f2fab0a2e518c8212c73ebebaaa165c29d88",
        "readme_sha256": "e5f410f36a9f97601dfef910958ed7a605f35b4ad1cae3d1d93793e61a17ba40",
        "checkpoint_sha256": "7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c",
    },
}
INITIALIZATION_PROTOCOL = (
    "clean CPU construction after RNG seeding in exact order: random.seed(seed); "
    "numpy.random.seed(seed); torch.manual_seed(seed); if CUDA available "
    "torch.cuda.manual_seed_all(seed); no checkpoint load; no pretrained tensor copy; "
    "official source constructor and its official initialization/fix_init_weight applied; "
    "post-construction Identity head/proj_out treatment identical to P6-A1 pretrained arm; "
    "then requires_grad_(False), eval(), optional device move."
)


def _seed_everything(seed: int) -> dict[str, Any]:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    cuda_available = bool(torch.cuda.is_available())
    if cuda_available:
        torch.cuda.manual_seed_all(int(seed))
    return {"python_random_seed": int(seed), "numpy_seed": int(seed), "torch_seed": int(seed),
            "cuda_seed_all_called": cuda_available, "seed_order": [
                "random.seed(seed)", "numpy.random.seed(seed)", "torch.manual_seed(seed)",
                "if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)"]}


def state_fingerprint(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


def key_layout_digest(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode("utf-8")); h.update(b"\0")
        h.update(str(tuple(tensor.shape)).encode("ascii")); h.update(b"\0")
        h.update(str(tensor.dtype).encode("ascii")); h.update(b"\n")
    return h.hexdigest()


def parameter_provenance(model: torch.nn.Module) -> dict[str, Any]:
    """Classify every state entry as learned parameter, fixed parameter, or buffer."""
    param_by_name = dict(model.named_parameters())
    buffer_by_name = dict(model.named_buffers())
    state = model.state_dict()
    entries = []
    learned = []
    fixed = []
    buffers = []
    for name, tensor in state.items():
        if name in param_by_name:
            req = bool(param_by_name[name].requires_grad)
            role = "learned_parameter" if req else "fixed_nonlearned_parameter"
            if req:
                learned.append(name)
            else:
                fixed.append(name)
        elif name in buffer_by_name:
            role = "buffer"
            buffers.append(name)
        else:
            raise P6CError(f"state entry not found in parameter/buffer provenance: {name}")
        digest = hashlib.sha256(tensor.detach().contiguous().cpu().numpy().tobytes()).hexdigest()
        entries.append({
            "name": name, "shape": [int(x) for x in tensor.shape], "dtype": str(tensor.dtype),
            "numel": int(tensor.numel()), "requires_grad_at_construction": bool(param_by_name[name].requires_grad) if name in param_by_name else False,
            "role": role, "tensor_sha256": digest,
        })
    return {
        "entries": entries,
        "learned_parameter_names": learned,
        "learned_parameter_count": len(learned),
        "learned_parameter_numel": int(sum(state[k].numel() for k in learned)),
        "fixed_nonlearned_parameter_names": fixed,
        "fixed_nonlearned_parameter_count": len(fixed),
        "buffer_names": buffers,
        "buffer_count": len(buffers),
    }


def verify_official_source(arch: str, source_root: Path) -> dict[str, Any]:
    source_root = Path(source_root).resolve()
    ep = EXPECTED_SOURCE[arch]
    if arch == "F1":
        import p6a1_cbramod as adapter
        info = adapter.verify_source(source_root)
        if info.get("source_revision") != ep["repo_revision"] or info.get("model_source_sha256") != ep["model_source_sha256"]:
            raise P6CError("CBraMod source identity differs from frozen P6-C contract")
        return info
    if arch == "F2":
        import p6a1_labram as adapter
        info = adapter.verify_source(source_root)
        if info.get("model_source_sha256") != ep["model_source_sha256"] or info.get("readme_sha256") != ep["readme_sha256"]:
            raise P6CError("LaBraM source identity differs from frozen P6-C contract")
        return info
    raise P6CError(f"unknown architecture {arch}")


def _add_source_path(source_root: Path) -> None:
    text = str(Path(source_root).resolve())
    if text not in sys.path:
        sys.path.insert(0, text)


def _construct_cbramod(source_root: Path):
    _add_source_path(source_root)
    import models.cbramod as cbramod_module  # type: ignore
    module_file = Path(cbramod_module.__file__).resolve()
    if not module_file.is_relative_to(Path(source_root).resolve()):
        raise P6CError("imported CBraMod module outside pinned source root")
    model = cbramod_module.CBraMod()
    model.proj_out = torch.nn.Identity()
    if not isinstance(model.proj_out, torch.nn.Identity):
        raise P6CError("CBraMod proj_out not Identity")
    return model, {"constructor": "official CBraMod(); proj_out=torch.nn.Identity()", "module_file": str(module_file)}


def _construct_labram(source_root: Path):
    _add_source_path(source_root)
    import modeling_finetune as labram_module  # type: ignore
    module_file = Path(labram_module.__file__).resolve()
    if not module_file.is_relative_to(Path(source_root).resolve()):
        raise P6CError("imported LaBraM module outside pinned source root")
    model = labram_module.labram_base_patch200_200(num_classes=0, use_mean_pooling=False, init_values=0.1)
    if not isinstance(model.head, torch.nn.Identity):
        raise P6CError("LaBraM head not Identity")
    if getattr(model, "fc_norm", None) is not None:
        raise P6CError("LaBraM fc_norm unexpectedly present with use_mean_pooling=False")
    if not isinstance(model.norm, torch.nn.LayerNorm):
        raise P6CError("LaBraM final norm is not LayerNorm as expected for use_mean_pooling=False")
    # Audit that the released downstream forward contains no VQ-NSP quantizer/tokenizer module.
    forbidden = [n for n, m in model.named_modules() if any(tok in n.lower() or tok in type(m).__name__.lower() for tok in ("quant", "vq", "tokenizer"))]
    if forbidden:
        raise P6CError(f"unexpected LaBraM tokenizer/quantizer module present: {forbidden[:3]}")
    return model, {"constructor": "official labram_base_patch200_200(num_classes=0, use_mean_pooling=False, init_values=0.1)", "module_file": str(module_file)}


def build_random_encoder(arch: str, seed: int, source_root: Path, device: torch.device | str | None = None) -> tuple[torch.nn.Module, dict[str, Any]]:
    if arch not in ARCHITECTURES or int(seed) not in RANDOM_SEEDS:
        raise P6CError("invalid P6-C architecture/seed")
    encoder_id = f"{arch}_random_seed{int(seed)}"
    source_info = verify_official_source(arch, Path(source_root))
    seed_info = _seed_everything(int(seed))
    if arch == "F1":
        model, construct_info = _construct_cbramod(Path(source_root))
    else:
        model, construct_info = _construct_labram(Path(source_root))
    state_before = state_fingerprint(model)
    layout = key_layout_digest(model)
    prov = parameter_provenance(model)
    fixed_digests = {}
    for k in prov["fixed_nonlearned_parameter_names"]:
        t = model.state_dict()[k]
        if t.numel() > 0 and torch.count_nonzero(t).item() != 0:
            if arch == "F1" and k == "patch_embedding.mask_encoding":
                raise P6CError("CBraMod fixed mask_encoding not zero")
        fixed_digests[k] = hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()
    if arch == "F1":
        if prov["fixed_nonlearned_parameter_names"] != ["patch_embedding.mask_encoding"]:
            raise P6CError(f"unexpected CBraMod fixed non-learned parameters: {prov['fixed_nonlearned_parameter_names']}")
        if torch.count_nonzero(model.state_dict()["patch_embedding.mask_encoding"]).item() != 0:
            raise P6CError("CBraMod mask_encoding not zero")
        if prov["buffer_count"] != 0:
            raise P6CError(f"unexpected CBraMod buffers: {prov['buffer_names']}")
    else:
        if prov["fixed_nonlearned_parameter_count"] != 0:
            raise P6CError(f"unexpected LaBraM fixed non-learned parameters: {prov['fixed_nonlearned_parameter_names']}")
        if prov["buffer_count"] != 0:
            raise P6CError(f"unexpected LaBraM buffers: {prov['buffer_names']}")
    model.requires_grad_(False)
    if any(p.requires_grad for p in model.parameters()):
        raise P6CError("random encoder parameter requires_grad unexpectedly true after freeze")
    model.eval()
    if device is not None:
        model = model.to(device)
    state_after = state_fingerprint(model)
    if state_after != state_before:
        raise P6CError("random encoder state changed during freeze/device move")
    info = {
        "schema": "p6c-random-encoder-info-v1",
        "architecture": arch,
        "seed": int(seed),
        "encoder_id": encoder_id,
        "variant": ENCODER_SPECS[encoder_id]["variant"],
        "source": source_info,
        "constructor": construct_info,
        "initialization_protocol": INITIALIZATION_PROTOCOL,
        "rng_seed": seed_info,
        "checkpoint_path_used": False,
        "checkpoint_loaded": False,
        "pretrained_state_loaded": False,
        "tokenizer_quantizer_instantiated": False,
        "tokenizer_audit": ("CBraMod has no separate tokenizer/quantizer module in downstream forward; all learned encoder weights are randomly initialized."
                           if arch == "F1" else
                           "LaBraM VQ-NSP tokenizer is a pretraining-only target generator; released downstream forward uses TemporalConv patch embedding and does not instantiate/invoke/load VQ-NSP codebook or vqnsp.pth; this is fully random downstream encoding, not tokenizer-only/partially pretrained."),
        "state_fingerprint_sha256": state_after,
        "state_fingerprint_after_device_move_matches": state_after == state_before,
        "key_layout_sha256": layout,
        "parameter_numel": int(sum(p.numel() for p in model.parameters())),
        "state_tensor_count": int(len(model.state_dict())),
        "learned_parameter_count": int(prov["learned_parameter_count"]),
        "learned_parameter_numel": int(prov["learned_parameter_numel"]),
        "fixed_nonlearned_parameter_names": prov["fixed_nonlearned_parameter_names"],
        "fixed_nonlearned_parameter_digests": fixed_digests,
        "buffer_names": prov["buffer_names"],
        "provenance_counts": {k: int(v) for k, v in {
            "learned_parameter": prov["learned_parameter_count"],
            "fixed_nonlearned_parameter": prov["fixed_nonlearned_parameter_count"],
            "buffer": prov["buffer_count"],
        }.items()},
        "requires_grad_frozen": True,
        "eval_mode": bool(not model.training),
        "device": str(device) if device is not None else "cpu",
        "torch_version": str(torch.__version__),
        "cuda_runtime": str(torch.version.cuda),
    }
    if arch == "F2":
        import p6a1_labram as lb_adapter
        vocab = lb_adapter.source_channel_vocabulary(Path(source_root) / "utils.py")
        info["standard_1020_vocab_size"] = len(vocab)
        info["standard_1020_vocab_sha256"] = sha256_bytes(",".join(vocab).encode("utf-8"))
        picks = lb_adapter.input_chans_for_channels(vocab, CHANNELS_19)
        info["input_chans_19"] = picks
    info["_provenance_entries_private"] = prov["entries"]
    return model, info


def build_official_pretrained_for_audit(arch: str, source_root: Path, checkpoint_path: Path, device: torch.device | str | None = None):
    """Load official pretrained arm only for Task-1 architecture/provenance parity audit."""
    if arch == "F1":
        import p6a1_cbramod as adapter
        model, info = adapter.load_cbramod(Path(source_root), Path(checkpoint_path), device if device is not None else torch.device("cpu"))
        return model, info, None
    if arch == "F2":
        import p6a1_labram as adapter
        model, info, vocab = adapter.load_labram(Path(source_root), Path(checkpoint_path), device if device is not None else torch.device("cpu"))
        return model, info, vocab
    raise P6CError("unknown architecture")


def encode_random_pooled(arch: str, model: torch.nn.Module, waves: np.ndarray, device: torch.device | str, *,
                         vocab: Sequence[str] | None = None, batch_size: int | None = None,
                         autocast_cuda_fp16: bool = True) -> dict[str, np.ndarray]:
    if arch == "F1":
        import p6a1_cbramod as adapter
        out = adapter.encode_pooled(waves, model, torch.device(device), batch_size=16 if batch_size is None else int(batch_size), autocast_cuda_fp16=autocast_cuda_fp16)
    elif arch == "F2":
        if vocab is None:
            raise P6CError("LaBraM random encoder requires standard_1020 vocab")
        import p6a1_labram as adapter
        out = adapter.encode_pooled(waves, model, vocab, CHANNELS_19, torch.device(device), batch_size=8 if batch_size is None else int(batch_size), autocast_cuda_fp16=autocast_cuda_fp16)
    else:
        raise P6CError("unknown architecture")
    ordered = np.asarray(out["ordered4"])
    if ordered.shape != (waves.shape[0], 800) or ordered.dtype != np.float32 or not np.isfinite(ordered).all():
        raise P6CError("random encoder pooled ordered features invalid")
    return {"ordered4": ordered, "global": np.asarray(out["global"])}
