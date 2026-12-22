"""A2-S5 Enrico feature extraction: official frozen ResNet-18 ImageNet1K_V1 pooled 512-d."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision
from PIL import Image
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

from acmmm.paper_a import a2s5_common as c

WEIGHT_PATH = c.SOURCE_A2S4 / "weights/torch/hub/checkpoints/resnet18-f37072fd.pth"
WEIGHT_SHA = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
WEIGHT_SIZE = 46_830_571


def main() -> None:
    t0 = time.time()
    stage = c.stage(); prep = stage / "prepared"; root = stage / "data/enrico"
    if c.sha_file(WEIGHT_PATH) != WEIGHT_SHA or WEIGHT_PATH.stat().st_size != WEIGHT_SIZE:
        raise RuntimeError("Official ResNet-18 weight verification failed")
    manifest = c.read_json(prep / "enrico_dev_manifest_private_v1.json")
    screens = manifest["screens"]
    classes = manifest["classes"]; class_idx = {k: i for i, k in enumerate(classes)}
    ids = [r["screen_id"] for r in screens]
    y = np.asarray([class_idx[r["topic"]] for r in screens], dtype=np.int8)
    groups = np.asarray([r["group"] for r in screens], dtype="U")
    if len(ids) != 1174:
        raise RuntimeError(f"Unexpected development screen count {len(ids)}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(8 if device.type == "cpu" else 4)
    model = resnet18(weights=None)
    state = torch.load(WEIGHT_PATH, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"ResNet state mismatch {missing[:2]} {unexpected[:2]}")
    model.fc = torch.nn.Identity()
    model = model.to(device).eval()
    tf = ResNet18_Weights.IMAGENET1K_V1.transforms()
    def extract(kind: str, ext: str) -> np.ndarray:
        feats = []
        batch = []; batch_ids = []
        def flush():
            nonlocal batch, batch_ids
            if not batch:
                return
            x = torch.stack(batch, dim=0).to(device)
            with torch.inference_mode():
                out = model(x)
            feats.append(out.detach().cpu().numpy().astype(np.float32))
            batch = []; batch_ids = []
        for sid in ids:
            p = root / kind / f"{sid}.{ext}"
            with Image.open(p) as im:
                img = im.convert("RGB")
                batch.append(tf(img))
            batch_ids.append(sid)
            if len(batch) >= 64:
                flush()
        flush()
        arr = np.concatenate(feats, axis=0)
        if arr.shape != (len(ids), 512) or not np.isfinite(arr).all():
            raise RuntimeError(f"Bad feature array {kind}: {arr.shape}")
        return arr
    ss = extract("screenshots", "jpg")
    wf = extract("wireframes", "png")
    out = prep / "enrico_dev_features_private_v1.npz"
    np.savez(out, screenshot_features=ss, wireframe_features=wf, y=y,
             screen_ids=np.asarray(ids, dtype="U"), group_names=groups,
             class_names=np.asarray(classes, dtype="U"))
    rcpt = {
        "schema_version": "paper_a_a2s5_enrico_resnet_features_receipt_v1",
        "status": "A2S5_ENRICO_RESNET18_FEATURES_COMPLETE",
        "date": "2026-12-22",
        "device_used": str(device),
        "torch_version": torch.__version__, "torchvision_version": torchvision.__version__,
        "weights_source": "existing verified official torchvision ResNet18_ImageNet1K_V1 checkpoint reused read-only from A2-S4",
        "weights_sha256": WEIGHT_SHA, "weights_bytes": WEIGHT_SIZE,
        "official_transforms": "ResNet18_Weights.IMAGENET1K_V1.transforms() (Resize 256, CenterCrop 224, ToTensor, ImageNet Normalize)",
        "pooled_feature_dim": 512,
        "n_screens": len(ids),
        "screenshot_shape": list(ss.shape), "wireframe_shape": list(wf.shape),
        "screenshot_sha256": c.arr_sha(ss), "wireframe_sha256": c.arr_sha(wf),
        "private_feature_file_hash": c.sha_file(out), "private_feature_file_bytes": out.stat().st_size,
        "gpu_hours": 0.0 if device.type == "cpu" else float(time.time() - t0) / 3600.0,
        "wall_s": float(time.time() - t0),
        "sealed_reserve_screens_excluded": manifest["reserve"]["screen_ids"].__len__(),
        "reserve_feature_extraction": "not performed; reserve images untouched",
    }
    rp = stage / "receipts/A2S5_ENRICO_RESNET_FEATURES_RECEIPT.json"
    c.write_json(rp, rcpt)
    print(json.dumps({"status": rcpt["status"], "device": str(device), "wall_s": rcpt["wall_s"],
                      "feature_file_sha256": rcpt["private_feature_file_hash"], "receipt_sha": c.sha_file(rp)}, indent=2))


if __name__ == "__main__":
    main()
