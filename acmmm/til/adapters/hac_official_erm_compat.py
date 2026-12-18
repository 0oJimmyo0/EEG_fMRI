"""TIL-1H H2.3: Runtime compatibility adapter for pinned official `train_ERM.py` on HAC RGB+Audio.

Goal: run the official pinned training script/training implementation without rewriting its training loop, optimizer,
recipe, or evaluation logic. Compatibility only resolves runtime mismatches documented in H2 report:
1. NumPy>=1.24 removed `np.int` used by installed mmaction SampleFrames.
2. Installed mmaction==0.13.0 lacks pinned vendored SlowFast `get_feature`/`get_predict` methods and returns single
   `cls_score` from SlowFastHead; patches implement the exact pinned vendored methods/logic (citations below).
3. Official dataloader_HAC passes decoded in-memory `video` array while installed RawFrameDecode reads disk frames;
   `Compose` returns only dict while official dataloader unpacks `(data, frame_inds)`. `CompatHACDOMAIN` preserves the
   official CSV split logic (including target test source=False appending train CSV), pyav decode, official transform
   pipelines, official `get_spectrogram_piece` timing/noise, and output tuple, with a preloaded-frame decoder adapter.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

WORKTREE = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11")
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))

from acmmm.til.adapters.hac_adapter import PreloadedVideoFrameDecode, _run_transforms  # noqa: E402

_PATCHED = False


def _install_mmaction_patches() -> None:
    global _PATCHED
    if _PATCHED:
        return
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if not hasattr(np, "int"):
        np.int = int  # type: ignore[attr-defined]
    from mmaction.models.backbones.resnet3d_slowfast import ResNet3dSlowFast
    from mmaction.models.heads.slowfast_head import SlowFastHead

    # Exact pinned vendored SlowFast get_feature + get_predict semantics:
    # MMDG_Benchmark/Action recognition/mmaction/models/backbones/resnet3d_slowfast.py @ 82180e88 lines 517-576.
    def get_feature(self, x):
        x_slow = nn.functional.interpolate(
            x, mode="nearest", scale_factor=(1.0 / self.resample_rate, 1.0, 1.0)
        )
        x_slow = self.slow_path.conv1(x_slow)
        x_slow = self.slow_path.maxpool(x_slow)
        x_fast = nn.functional.interpolate(
            x,
            mode="nearest",
            scale_factor=(1.0 / (self.resample_rate // self.speed_ratio), 1.0, 1.0),
        )
        x_fast = self.fast_path.conv1(x_fast)
        x_fast = self.fast_path.maxpool(x_fast)
        if self.slow_path.lateral:
            x_fast_lateral = self.slow_path.conv1_lateral(x_fast)
            x_slow = torch.cat((x_slow, x_fast_lateral), dim=1)
        for i, layer_name in enumerate(self.slow_path.res_layers):
            if i == 3:
                break
            res_layer = getattr(self.slow_path, layer_name)
            x_slow = res_layer(x_slow)
            res_layer_fast = getattr(self.fast_path, layer_name)
            x_fast = res_layer_fast(x_fast)
            if i != len(self.slow_path.res_layers) - 1 and self.slow_path.lateral:
                lateral_name = self.slow_path.lateral_connections[i]
                conv_lateral = getattr(self.slow_path, lateral_name)
                x_fast_lateral = conv_lateral(x_fast)
                x_slow = torch.cat((x_slow, x_fast_lateral), dim=1)
        return x_slow, x_fast

    def get_predict(self, x):
        x_slow, x_fast = x
        x_slow = getattr(self.slow_path, "layer4")(x_slow)
        x_fast = getattr(self.fast_path, "layer4")(x_fast)
        return x_slow, x_fast

    ResNet3dSlowFast.get_feature = get_feature
    ResNet3dSlowFast.get_predict = get_predict

    # Exact pinned vendored SlowFastHead forward with default reduce_channel=False:
    # MMDG_Benchmark/Action recognition/mmaction/models/heads/slowfast_head.py @ 82180e88 lines 67-96.
    # (Installed 0.13.0 standard head lacks tuple feature return; installed __init__ has fc_cls(2304,num_classes)
    # matching the official replacement nn.Linear(2304,num_classes).)
    def slowfast_head_forward(self, x):
        x_fast, x_slow = x
        x_fast = self.avg_pool(x_fast)
        x_slow = self.avg_pool(x_slow)
        feat = torch.cat((x_slow, x_fast), dim=1)
        if self.dropout is not None:
            feat = self.dropout(feat)
        feat = feat.view(feat.size(0), -1)
        cls_score = self.fc_cls(feat)
        return cls_score, feat

    SlowFastHead.forward = slowfast_head_forward
    _PATCHED = True


def _register_preloaded_decoder() -> None:
    from mmaction.datasets.registry import PIPELINES

    PIPELINES.register_module(name="PreloadedVideoFrameDecode", module=PreloadedVideoFrameDecode, force=True)


def _build_transforms(cfg: Any, split: str) -> tuple[list[Any], list[dict[str, Any]]]:
    import mmcv
    from mmcv.utils import build_from_cfg
    from mmaction.datasets.registry import PIPELINES

    pipe_cfg = cfg.data.train.pipeline if split == "train" else cfg.data.val.pipeline
    official = [dict(d) for d in pipe_cfg]
    _register_preloaded_decoder()
    adapted = []
    n_repl = 0
    for d in official:
        dd = dict(d)
        if dd["type"] == "RawFrameDecode":
            dd["type"] = "PreloadedVideoFrameDecode"
            n_repl += 1
        adapted.append(dd)
    if n_repl != 1:
        raise RuntimeError(f"Expected one RawFrameDecode in official {split} pipeline, got {n_repl}")
    transforms = [build_from_cfg(dict(d), PIPELINES) for d in adapted]
    return transforms, official


class CompatHACDOMAIN:
    """Drop-in compatibility dataset for official train_ERM.py HACDOMAIN semantics."""

    def __init__(
        self,
        split: str = "test",
        source: bool = True,
        domain: list[str] | tuple[str, ...] = ("human",),
        modality: str = "rgb",
        cfg: Any = None,
        cfg_flow: Any = None,
        use_video: bool = True,
        use_flow: bool = False,
        use_audio: bool = True,
        datapath: str = "/path/to/HAC_DATA_ROOT",
    ) -> None:
        if use_flow:
            raise NotImplementedError("TIL-1H official baseline is RGB+Audio only; optical flow is excluded")
        if not (use_video and use_audio):
            raise NotImplementedError("TIL-1H compat baseline requires both video and audio")
        import csv

        self.base_path = datapath
        self.video_list: list[str] = []
        self.prefix_list: list[str] = []
        self.label_list: list[str] = []
        self.use_video = use_video
        self.use_audio = use_audio
        self.use_flow = use_flow
        doms = [domain] if isinstance(domain, str) else list(domain)
        for dom in doms:
            prefix = dom + "/"
            # Exact official HACDOMAIN.__init__ CSV behavior: target test (split='test', source=False) also
            # appends official train CSV rows.
            csv_path = os.path.join(self.base_path, "HAC_Splits", f"HAC_{split}_only_{dom}.csv")
            with open(csv_path, newline="", encoding="utf-8") as f:
                for row in csv.reader(f):
                    self.video_list.append(row[0])
                    self.prefix_list.append(prefix)
                    self.label_list.append(row[1])
            if split == "test" and not source:
                train_csv = os.path.join(self.base_path, "HAC_Splits", f"HAC_train_only_{dom}.csv")
                with open(train_csv, newline="", encoding="utf-8") as f:
                    for row in csv.reader(f):
                        self.video_list.append(row[0])
                        self.prefix_list.append(prefix)
                        self.label_list.append(row[1])
        self.domain = doms
        self.split = split
        self.source = source
        self.modality = modality
        self.cfg = cfg
        self.train = split == "train"
        self.interval = 9
        self.pipeline_transforms, self.official_pipeline = _build_transforms(cfg, split)

    def __len__(self) -> int:
        return len(self.video_list)

    def __getitem__(self, index: int):
        import imageio.v3 as iio
        import soundfile as sf
        import dataloaders.dataloader_HAC as dlh

        label1 = int(self.label_list[index])
        if self.use_video:
            video_file = os.path.join(
                self.base_path, "HAC_Splits", self.prefix_list[index], "videos", self.video_list[index]
            )
            vid = iio.imread(video_file, plugin="pyav")
            frame_num = int(vid.shape[0])
            start_frame = 0
            end_frame = frame_num - 1
            # Official dataloader_HAC always reads transform metadata fields from cfg.data.val.
            filename_tmpl = self.cfg.data.val.get("filename_tmpl", "{:06}.jpg")
            modality = self.cfg.data.val.get("modality", "RGB")
            start_index = self.cfg.data.val.get("start_index", start_frame)
            data = dict(
                frame_dir=video_file,
                total_frames=end_frame - start_frame,
                label=-1,
                start_index=start_index,
                video=vid,
                frame_num=frame_num,
                filename_tmpl=filename_tmpl,
                modality=modality,
            )
            data, frame_inds = _run_transforms(self.pipeline_transforms, data, capture_frame_inds=True)
            if frame_inds is None:
                raise RuntimeError("SampleFrames did not produce frame_inds")
        else:
            frame_inds = None
        if self.use_audio:
            audio_path = os.path.join(
                self.base_path, "HAC_Splits", self.prefix_list[index], "audio",
                self.video_list[index][:-4] + ".wav",
            )
            start_time = float(frame_inds[0]) / 24.0
            end_time = float(frame_inds[-1]) / 24.0
            samples, samplerate = sf.read(audio_path)
            duration = len(samples) / float(samplerate)
            spectrogram = dlh.get_spectrogram_piece(
                samples, start_time, end_time, duration, samplerate, training=self.train
            )
        return data, 0, spectrogram.astype(np.float32), label1


def install_compat(workdir: str | Path | None = None) -> None:
    """Install runtime compatibility patches; optionally import official dataloader from workdir and swap class."""
    if workdir is None:
        workdir = os.environ.get("TIL1H_ERM_WORKDIR")
    if workdir:
        wd = str(Path(workdir).resolve())
        if wd not in sys.path:
            sys.path.insert(0, wd)
    _install_mmaction_patches()
    _register_preloaded_decoder()
    import dataloaders.dataloader_HAC as dlh

    dlh.HACDOMAIN = CompatHACDOMAIN
