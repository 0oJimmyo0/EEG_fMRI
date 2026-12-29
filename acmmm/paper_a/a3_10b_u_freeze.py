"""A3-10B-U uniform AdamW(fused=True) protocol freeze and reusable-run hash manifest."""
from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import time

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV_10B = os.path.join(DATA, "paper_a-a3_10b")
PRIV_10BU = os.path.join(DATA, "paper_a-a3_10b_u")
RUN_10B = os.path.join(PRIV_10B, "runs")

SEEDS = [42, 1027, 3407, 67, 666]
DIRECTIONS = ["up", "down"]
ASSIGNMENTS = [0, 1, 2]
ALPHAS = [0.01, 0.10]
TARGETS = ["color_diff", "texture_diff"]
STARTING_HEAD = "7745cdabf9a9be8d37c3e8a3266cf13b91d509ea"


def sha_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atag(alpha: float) -> str:
    return f"{alpha:.2f}".replace(".", "p")


def parse_provenance() -> dict[tuple, str]:
    pat = re.compile(r"^\[done ([^/]+)/([^/]+)/([^/]+)/([^/]+)/a([^/]+)/k(\d+)/s(\d+)/a(\d+)\]")
    prov = {}
    for fn, flag in [("shard0.log", "fused_false"), ("shard1.log", "fused_false"), ("solo_fused.log", "fused_true")]:
        for line in open(os.path.join(PRIV_10B, fn)):
            m = pat.match(line)
            if m:
                var, arm, tgt, direc, at, k, sd, ag = m.groups()
                prov[(arm, var, tgt, direc, float(at.replace("p", ".")), int(k), int(sd), int(ag))] = flag
    for arm in ("FUSE2", "ADD2"):
        key = (arm, "primary", "color_diff", "up", 0.01, 1, 42, 0)
        if key not in prov:
            prov[key] = "fused_false_smoke"
    return prov


def all_fuse2_specs() -> list[dict]:
    specs = []
    for k in (1, 10, 170):
        var = "k10_sm" if k == 10 else "primary"
        for alpha in ALPHAS:
            for d in DIRECTIONS:
                for sd in SEEDS:
                    for ag in ASSIGNMENTS:
                        for tgt in TARGETS:
                            specs.append({"variant": var, "arm": "FUSE2", "target": tgt, "direction": d, "alpha": alpha, "k": k, "seed": sd, "assignment": ag})
    for alpha in ALPHAS:
        for d in DIRECTIONS:
            for sd in SEEDS:
                for ag in ASSIGNMENTS:
                    for tgt in TARGETS:
                        specs.append({"variant": "k10_orig_rr", "arm": "FUSE2", "target": tgt, "direction": d, "alpha": alpha, "k": 10, "seed": sd, "assignment": ag})
    return specs


def main() -> None:
    t0 = time.time()
    prov = parse_provenance()
    specs = all_fuse2_specs()
    assert len(specs) == 480

    reusable = []
    to_train = []
    for sp in specs:
        key = ("FUSE2", sp["variant"], sp["target"], sp["direction"], sp["alpha"], sp["k"], sp["seed"], sp["assignment"])
        flag = prov[key]
        rdir = os.path.join(
            RUN_10B, sp["variant"], "FUSE2", sp["target"], sp["direction"],
            f"a{atag(sp['alpha'])}", f"k{sp['k']}", f"seed{sp['seed']}", f"assign{sp['assignment']}"
        )
        assert os.path.exists(os.path.join(rdir, "meta.json"))
        if flag == "fused_true":
            reusable.append({
                **sp,
                "meta_sha256": sha_file(os.path.join(rdir, "meta.json")),
                "eval_logits_sha256": sha_file(os.path.join(rdir, "eval_logits.npz")),
                "diag_epoch20_logits_sha256": sha_file(os.path.join(rdir, "diag_epoch20_logits.npz")),
                "state_epoch20_sha256": sha_file(os.path.join(rdir, "state_epoch20.pt")),
            })
        else:
            to_train.append({**sp, "historical_optimizer_flag": flag})

    assert len(reusable) == 266, f"Expected 266 reusable, got {len(reusable)}"
    assert len(to_train) == 214, f"Expected 214 to train, got {len(to_train)}"

    os.makedirs(PRIV_10BU, exist_ok=True)
    man_path = os.path.join(PRIV_10BU, "reusable_manifest_v1.json")
    json.dump({"reusable_fused_true": reusable, "to_train_fused_true": to_train}, open(man_path, "w"), indent=2, sort_keys=True)
    man_sha = sha_file(man_path)

    reus_counts = dict(sorted(collections.Counter((r["variant"], f"k{r['k']}") for r in reusable).items()))
    train_counts = dict(sorted(collections.Counter((r["variant"], f"k{r['k']}") for r in to_train).items()))

    proto = {
        "schema_version": "paper_a_a3_10b_u_frozen_protocol_v1",
        "status": "FROZEN_BEFORE_A3_10B_U_TRAINING",
        "date": "2026-12-28",
        "branch": "codex/acmmm-audit",
        "starting_head": STARTING_HEAD,
        "optimizer": "AdamW(lr=0.001, weight_decay=1e-4, fused=True)",
        "uniform_grid": {
            "arm": "FUSE2",
            "total_runs": 480,
            "reused_existing_fused_true": 266,
            "newly_trained_fused_true": 214,
            "reused_breakdown": {f"{k[0]}_{k[1]}": v for k, v in reus_counts.items()},
            "trained_breakdown": {f"{k[0]}_{k[1]}": v for k, v in train_counts.items()},
            "seeds": SEEDS,
            "directions": DIRECTIONS,
            "assignments": ASSIGNMENTS,
            "alphas": ALPHAS,
            "targets": TARGETS,
            "fixed_epochs": 20,
            "recorded_epochs": [1, 2, 5, 10, 20],
        },
        "reusable_manifest_private": {
            "label": "private:paper_a-a3_10b_u/reusable_manifest_v1.json",
            "sha256": man_sha,
            "bytes": int(os.path.getsize(man_path)),
        },
        "historical_a3_10b_protocol_sha256": sha_file(os.path.join(P, "A3_10B_FROZEN_PROTOCOL.json")),
        "historical_a3_10b_r_correction_sha256": sha_file(os.path.join(P, "A3_10B_R_FROZEN_CORRECTION.json")),
        "scope": {
            "cpu_core_hour_cap": 3.0,
            "additional_private_gib_cap": 2.0,
            "no_tuning": True,
            "no_methodology_changes": True,
            "no_new_confirmatory_hypotheses": True,
            "no_downloads": True,
            "no_sealed_access": True,
            "no_icme": True,
            "no_paper_b": True,
            "preserve_historical": True,
        },
        "primary_hypotheses_unchanged": {
            "H1": "M(170, 0.10) - M(10, 0.10) > 0",
            "H2": "M(10, 0.10) - M(10, 0.01) > 0",
            "H3": "[M(170, 0.10) - M(170, 0.01)] - [M(10, 0.10) - M(10, 0.01)] two-sided",
        },
    }
    proto_path = os.path.join(P, "A3_10B_U_FROZEN_PROTOCOL.json")
    json.dump(proto, open(proto_path, "w"), indent=2, sort_keys=True)
    proto_sha = sha_file(proto_path)

    receipt = {
        "schema_version": "paper_a_a3_10b_u_freeze_receipt_v1",
        "status": "A3_10B_U_PROTOCOL_FROZEN_VERIFIED",
        "date": "2026-12-28",
        "starting_head": STARTING_HEAD,
        "protocol_sha256": proto_sha,
        "reusable_manifest_sha256": man_sha,
        "n_reusable": len(reusable),
        "n_to_train": len(to_train),
        "reused_breakdown": proto["uniform_grid"]["reused_breakdown"],
        "trained_breakdown": proto["uniform_grid"]["trained_breakdown"],
        "elapsed_s": time.time() - t0,
    }
    json.dump(receipt, open(os.path.join(R, "A3_10B_U_FREEZE_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
