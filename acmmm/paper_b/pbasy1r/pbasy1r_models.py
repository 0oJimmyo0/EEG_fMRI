#!/usr/bin/env python3
"""PB-ASY1R new architectures R1, R2, R3 (+ mappings R4-R6)."""
from __future__ import annotations
import os, sys
import torch
import torch.nn as nn
HERE=os.path.dirname(os.path.abspath(__file__))
PB=os.path.abspath(os.path.join(HERE,".."))
for rel in ("pbasy","pbasy1"):
    p=os.path.abspath(os.path.join(PB,rel))
    if p not in sys.path: sys.path.insert(0,p)
from pbasy_common import HIDDEN, NUM_CLASSES  # noqa: E402
from pbasy_models import (  # noqa: E402
    ArrivalGRUASY1, CorrectableASY1, CorrectableRecurrence, make_projection,
)

class ReadoutR1(nn.Module):
    """LayerNorm(c), LayerNorm(m) -> Linear(256,128)->GELU->Linear(128,19)."""
    def __init__(self):
        super().__init__()
        self.ln_c=nn.LayerNorm(HIDDEN,eps=1e-5,elementwise_affine=True)
        self.ln_m=nn.LayerNorm(HIDDEN,eps=1e-5,elementwise_affine=True)
        self.fc1=nn.Linear(2*HIDDEN,128,bias=True)
        self.gelu=nn.GELU()
        self.fc2=nn.Linear(128,NUM_CLASSES,bias=True)
    def forward(self,x):
        c=x[...,:HIDDEN]; m=x[...,HIDDEN:]
        u=self.ln_c(c); v=self.ln_m(m)
        return self.fc2(self.gelu(self.fc1(torch.cat([u,v],dim=-1))))

class ReadoutR2(nn.Module):
    """LayerNorm(c), LayerNorm(m) -> [u;v;u*v] Linear(384,128)->GELU->Linear(128,19)."""
    def __init__(self):
        super().__init__()
        self.ln_c=nn.LayerNorm(HIDDEN,eps=1e-5,elementwise_affine=True)
        self.ln_m=nn.LayerNorm(HIDDEN,eps=1e-5,elementwise_affine=True)
        self.fc1=nn.Linear(3*HIDDEN,128,bias=True)
        self.gelu=nn.GELU()
        self.fc2=nn.Linear(128,NUM_CLASSES,bias=True)
    def forward(self,x):
        c=x[...,:HIDDEN]; m=x[...,HIDDEN:]
        u=self.ln_c(c); v=self.ln_m(m)
        return self.fc2(self.gelu(self.fc1(torch.cat([u,v,u*v],dim=-1))))

class CorrectableRModule(nn.Module):
    """M5 recurrence/transport with new nonlinear or interaction readout."""
    def __init__(self, interaction: bool):
        super().__init__()
        self.interaction=bool(interaction)
        self.inertial_proj=make_projection(600,HIDDEN)
        self.visual_proj=make_projection(2048,HIDDEN)
        self.core=CorrectableRecurrence(HIDDEN,NUM_CLASSES)
        self.core.wo = ReadoutR2() if self.interaction else ReadoutR1()

class ReadoutR3(nn.Module):
    """LayerNorm(hidden) -> Linear(128,128)->GELU->Linear(128,19)."""
    def __init__(self):
        super().__init__()
        self.ln=nn.LayerNorm(HIDDEN,eps=1e-5,elementwise_affine=True)
        self.fc1=nn.Linear(HIDDEN,128,bias=True)
        self.gelu=nn.GELU()
        self.fc2=nn.Linear(128,NUM_CLASSES,bias=True)
    def forward(self,h):
        return self.fc2(self.gelu(self.fc1(self.ln(h))))

class DelayGRUR3(ArrivalGRUASY1):
    def __init__(self):
        super().__init__(delay_conditioned=True)
        self.classifier=ReadoutR3()

def build_new_model(arm: str) -> nn.Module:
    if arm=="R1": return CorrectableRModule(False)
    if arm=="R2": return CorrectableRModule(True)
    if arm=="R3": return DelayGRUR3()
    if arm=="R4": return CorrectableASY1()
    if arm=="R5": return CorrectableRModule(True)
    if arm=="R6": return ArrivalGRUASY1(delay_conditioned=True)
    raise ValueError(arm)
