#!/usr/bin/env python3
"""CMJ-0B shared four-branch 1D residual CNN and gated fusion (protocol-frozen architecture)."""
from __future__ import annotations

import torch
import torch.nn as nn


class ResBlock1d(nn.Module):
    """Residual block: Conv1d(k=5,s=2) -> BN -> ReLU -> Conv1d(k=5,s=1) -> BN + shortcut -> ReLU."""
    def __init__(self, in_ch: int, out_ch: int, stride: int = 2):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=5, stride=stride, padding=2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=5, stride=1, padding=2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True)
        if in_ch == out_ch and stride == 1:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, padding=0, bias=False),
                nn.BatchNorm1d(out_ch, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True),
            )
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class BranchEncoder(nn.Module):
    """Independent modality encoder: stem 32ch k15 s5 -> blocks 32/64/128 s2 -> global average pooling."""
    def __init__(self, in_channels: int):
        super().__init__()
        self.stem = nn.Conv1d(in_channels, 32, kernel_size=15, stride=5, padding=7, bias=False)
        self.stem_bn = nn.BatchNorm1d(32, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True)
        self.relu = nn.ReLU(inplace=False)
        self.block1 = ResBlock1d(32, 32, stride=2)
        self.block2 = ResBlock1d(32, 64, stride=2)
        self.block3 = ResBlock1d(64, 128, stride=2)
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.stem_bn(self.stem(x)))
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.pool(x).flatten(1)


class ModalityGate(nn.Module):
    """Linear(128,32,bias=True) -> Tanh -> Linear(32,1,bias=False)."""
    def __init__(self, dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 32, bias=True),
            nn.Tanh(),
            nn.Linear(32, 1, bias=False),
        )

    def forward(self, rep: torch.Tensor) -> torch.Tensor:
        return self.net(rep).squeeze(-1)


class GatedFusion(nn.Module):
    def __init__(self, dim: int = 128, n_branches: int = 4):
        super().__init__()
        self.gates = nn.ModuleList([ModalityGate(dim) for _ in range(n_branches)])

    def forward(self, reps: list[torch.Tensor]):
        scores = torch.stack([g(r) for g, r in zip(self.gates, reps)], dim=1)  # (B, 4)
        weights = torch.softmax(scores, dim=1)
        fused = sum(weights[:, i:i + 1] * reps[i] for i in range(len(reps)))
        return fused, weights


class CMJ0BModel(nn.Module):
    CHANNEL_LAYOUT = {"EEG": 4, "EOG": 2, "EMG": 1, "ECG": 1}
    MODALITY_ORDER = ("EEG", "EOG", "EMG", "ECG")

    def __init__(self):
        super().__init__()
        self.encoders = nn.ModuleDict({m: BranchEncoder(CMJ0BModel.CHANNEL_LAYOUT[m]) for m in self.MODALITY_ORDER})
        self.fusion = GatedFusion(dim=128, n_branches=4)
        self.classifier = nn.Linear(128, 5, bias=True)

    def forward(self, eeg: torch.Tensor, eog: torch.Tensor, emg: torch.Tensor, ecg: torch.Tensor):
        inputs = {"EEG": eeg, "EOG": eog, "EMG": emg, "ECG": ecg}
        reps = [self.encoders[m](inputs[m]) for m in self.MODALITY_ORDER]
        fused, weights = self.fusion(reps)
        logits = self.classifier(fused)
        return logits, weights

    def split_inputs(self, x: torch.Tensor):
        """Split cached tensor (B, 8, L) ordered EEG4, EOG2, EMG1, ECG1."""
        return x[:, 0:4], x[:, 4:6], x[:, 6:7], x[:, 7:8]


def count_parameters_independent() -> dict:
    """Exact parameter counts by module/branch without relying on approximations."""
    m = CMJ0BModel()
    per = {}
    for name, p in m.named_parameters():
        per[name] = int(p.numel())
    total = sum(per.values())
    trainable = sum(int(p.numel()) for p in m.parameters() if p.requires_grad)
    branch_totals = {}
    for b in CMJ0BModel.MODALITY_ORDER:
        branch_totals[b] = sum(v for k, v in per.items() if k.startswith(f"encoders.{b}."))
    fusion_total = sum(v for k, v in per.items() if k.startswith("fusion."))
    classifier_total = sum(v for k, v in per.items() if k.startswith("classifier."))
    return {"total": int(total), "trainable": int(trainable), "per_branch": branch_totals,
            "fusion": int(fusion_total), "classifier": int(classifier_total),
            "per_parameter": per}
