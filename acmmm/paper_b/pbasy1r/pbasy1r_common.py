#!/usr/bin/env python3
"""PB-ASY1R shared constants and frozen protocol verification."""
from __future__ import annotations
import os, sys, json, hashlib
HERE=os.path.dirname(os.path.abspath(__file__))
PB_DIR=os.path.abspath(os.path.join(HERE,".."))
for rel in ("pbasy","pbasy1","pbn3b","pbn3c"):
    p=os.path.abspath(os.path.join(PB_DIR,rel))
    if p not in sys.path:
        sys.path.insert(0,p)
PROTOCOL_PATH=os.path.join(HERE,"CMJ_PBASY1R_PROTOCOL_FROZEN.json")
PROTOCOL_SHA256="b2a5753e2353d20d8421490645fdf20886c775667b4f9fbbe6e665588d8a2c6a"
PRIVATE_ROOT="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbasy1r"
OLD_PRIVATE_ROOT="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbasy"
SEEDS=[42,1027,3407,67,666]
REGIMES=["fixed0","fixed1","fixed2","fixed4","fixed8","iid_uniform_0_8","correlated_0_8"]
NEW_ARMS=["R1","R2","R3","R4","R5","R6"]
ARMS_ALL=["M2","M3","M4","M5","R1","R2","R3","R4","R5","R6"]
TRAIN_DELAY={"R1":"iid_uniform_0_8","R2":"iid_uniform_0_8","R3":"iid_uniform_0_8","R4":"zero_delay","R5":"zero_delay","R6":"zero_delay"}
ARM_REGIMES={a: list(REGIMES) for a in ["M2","M3","M4","M5","R1","R2","R3"]}
ARM_REGIMES.update({"R4":["fixed0"],"R5":["fixed0"],"R6":["fixed0"]})
def verify_protocol():
    got=hashlib.sha256(open(PROTOCOL_PATH,"rb").read()).hexdigest()
    if got!=PROTOCOL_SHA256:
        raise RuntimeError(f"PB-ASY1R protocol hash mismatch {got}")
    d=json.load(open(PROTOCOL_PATH,encoding="utf-8"))
    if d.get("status")!="FROZEN_BEFORE_SCORING":
        raise RuntimeError("PB-ASY1R protocol not frozen")
    return got
