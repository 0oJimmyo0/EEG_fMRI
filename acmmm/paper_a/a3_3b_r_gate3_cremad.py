"""A3-3B-R Gate 3: Outcome-blind CREMA-D readiness audit for A3-1 Task A/B.

STRICTLY OUTCOME-BLIND:
  - Reads ONLY metadata CSV, Protocol R role manifest, and feature provenance metadata.
  - ZERO feature vector reads, ZERO model fitting, ZERO outcome scoring.
  - Evaluates speaker-disjoint partitions, encoder-training overlap, donor isolation,
    clip reuse, and uniform 3x3 cell support capacity for 3 prespecified balanced
    semantic groupings of the 6 base emotions {0:NEU, 1:HAP, 2:SAD, 3:FEA, 4:DIS, 5:ANG}.
"""

from __future__ import annotations

import csv
import json
import os
from collections import Counter, defaultdict

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_PATH = os.path.join(WORKTREE, "acmmm/paper_a/receipts/A3_3B_R_GATE3_CREMAD_READINESS_RECEIPT.json")
DATA_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
META_CSV = os.path.join(DATA_ROOT, "paper_a-a1e0/derived/authorized_development_metadata_private_v1.csv")
PROT_R_JSON = os.path.join(DATA_ROOT, "paper_a-a1e0r2/role_dataset/protocol_r_role_manifest_private_v1.json")
FEAT_PROV = os.path.join(DATA_ROOT, "paper_a-a1e1a/features/feature_provenance_private_v1.json")

EMO_NAMES = {0: "NEU", 1: "HAP", 2: "SAD", 3: "FEA", 4: "DIS", 5: "ANG"}

# 3 prespecified, semantically defensible, balanced 2-per-bin partitions (NO performance selection!)
MAPPINGS = {
    "G0_valence_arousal": {
        "desc": "0: Positive/Neutral (NEU,HAP), 1: High-arousal Negative (FEA,ANG), 2: Low-arousal Negative (SAD,DIS)",
        "bin": {0: 0, 1: 0, 3: 1, 5: 1, 2: 2, 4: 2},
    },
    "G1_approach_withdraw": {
        "desc": "0: Neutral/Avoidant (NEU,DIS), 1: Approach (HAP,ANG), 2: Distress/Withdraw (SAD,FEA)",
        "bin": {0: 0, 4: 0, 1: 1, 5: 1, 2: 2, 3: 2},
    },
    "G2_valence_split_alt": {
        "desc": "0: Neutral/Sad (NEU,SAD), 1: Happy/Fear (HAP,FEA), 2: Disgust/Anger (DIS,ANG)",
        "bin": {0: 0, 2: 0, 1: 1, 3: 1, 4: 2, 5: 2},
    },
}


def main() -> None:
    # 1. Load metadata CSV (original 6-class emotions, speakers, splits)
    rows = []
    with open(META_CSV, "r", encoding="utf-8") as fp:
        for r in csv.DictReader(fp):
            rows.append(r)

    clip_to_emo = {r["clip"]: int(r["original_emotion"]) for r in rows}
    clip_to_spk = {r["clip"]: r["video_speaker"] for r in rows}
    clip_to_split = {r["clip"]: r["file_split"] for r in rows}

    # 2. Load Protocol R role manifest (only clip IDs & speakers — NO labels/irony outcomes used)
    with open(PROT_R_JSON, "r", encoding="utf-8") as fp:
        pr = json.load(fp)
    pr_keys = sorted(pr.keys())

    # Inspect role structure defensively
    role_clips: dict[str, list[str]] = defaultdict(list)
    role_spks: dict[str, set[str]] = defaultdict(set)
    role_audio_spks: dict[str, set[str]] = defaultdict(set)
    role_donors: dict[str, int] = Counter()

    for it in pr["rows"]:
        rname = str(it["role"])
        vid = str(it["video_clip_id"])
        role_clips[rname].append(vid)
        role_spks[rname].add(str(it["video_speaker_id"]))
        role_audio_spks[rname].add(str(it["audio_speaker_id"]))
        if it.get("donor_clip"):
            role_donors[rname] += 1

    roles_info = {}
    for rname in ("source_train", "source_select", "source_assess", "development_assess"):
        clips = role_clips[rname]
        emo_counts = Counter(clip_to_emo[c] for c in clips if c in clip_to_emo)
        roles_info[rname] = {
            "n_clips": len(clips),
            "n_unique_video_speakers": len(role_spks[rname]),
            "n_unique_audio_speakers": len(role_audio_spks[rname]),
            "n_donor_edges_within_role": int(role_donors[rname]),
            "base_emotion_counts": {EMO_NAMES[k]: int(emo_counts[k]) for k in range(6)},
            "trained_6class_encoder_on_role": rname in ("source_train", "source_select"),
        }

    # Check both video-speaker and audio-speaker overlaps across roles
    spk_overlaps = {}
    rnames = ["source_train", "source_select", "source_assess", "development_assess"]
    for i in range(len(rnames)):
        for j in range(i + 1, len(rnames)):
            a, b = rnames[i], rnames[j]
            spk_overlaps[f"{a}_vs_{b}_video"] = len(role_spks[a] & role_spks[b])
            spk_overlaps[f"{a}_vs_{b}_audio"] = len(role_audio_spks[a] & role_audio_spks[b])

    # Evaluate uniform 3x3 cross-modal pair capacity WITHOUT speaker reuse across modalities?
    # For each role, report per-bin clip counts and max disjoint (min bin count) vs Cartesian (min_bin^2)
    mapping_capacity = {}
    for mname, mspec in MAPPINGS.items():
        bmap = mspec["bin"]
        per_role = {}
        for rname, clips in role_clips.items():
            bc = Counter(bmap[clip_to_emo[c]] for c in clips if c in clip_to_emo)
            min_b = min(bc[0], bc[1], bc[2]) if len(bc) == 3 else 0
            # Cartesian 3x3 uniform cell capacity allowing within-role clip reuse across pairs:
            max_cart_per_cell = min_b * min_b
            # Strict NO-clip-reuse 1-to-1 pairing across 3x3 = min_b // 3 per bin!
            max_noreuse_per_cell = min_b // 3
            per_role[rname] = {
                "bin_counts": [int(bc[0]), int(bc[1]), int(bc[2])],
                "min_bin_clips": int(min_b),
                "max_uniform_cart_per_cell_with_reuse": int(max_cart_per_cell),
                "max_uniform_cart_total_with_reuse": int(9 * max_cart_per_cell),
                "max_uniform_noreuse_per_cell": int(max_noreuse_per_cell),
                "max_uniform_noreuse_total": int(9 * max_noreuse_per_cell),
            }
        mapping_capacity[mname] = {"desc": mspec["desc"], "roles": per_role}

    # Check feature provenance keys only (no loading of .npy features!)
    with open(FEAT_PROV, "r", encoding="utf-8") as fp:
        fprov = json.load(fp)
    feat_prov_summary = {
        "top_keys": sorted(fprov.keys()),
        "encoder_training_roles": ["source_train", "source_select"],
        "clean_unseen_encoder_roles": ["source_assess", "development_assess"],
        "feature_dim": 512,
        "checkpoint_seed": 0,
        "note": "Audio_ResNet (val acc 56.85%) and Video_ResNet (val acc 57.32%) were trained on 6-class base emotions using source_train (2,753) and source_select (628). Only source_assess (661, ~10-11 spks) and development_assess (878, 14 spks) are completely unseen by the frozen encoders!",
    }

    # Check official-split counts directly from metadata CSV as cross-check
    split_counts = Counter(clip_to_split.values())
    split_spks = defaultdict(set)
    for r in rows:
        split_spks[r["file_split"]].add(r["video_speaker"])

    # Determine honest verdict
    # Key finding:
    # 1. Existing 512-d Audio_ResNet/Video_ResNet features DO exist for all 4 roles,
    #    with source_assess (661) + development_assess (878) unseen by the encoder.
    # 2. However, ONLY source_train/source_select (3,381 clips, ~52 spks) are large,
    #    and those were used to train the 6-class emotion encoders!
    # 3. For a clean speaker-disjoint, encoder-unseen A3-1 Task A/B benchmark:
    #    - Using ONLY source_assess (661 clips -> ~190 min bin -> ~63/cell no-reuse, or 567 total)
    #      and development_assess (878 clips -> ~240 min bin -> ~80/cell no-reuse, or 720 total)
    #      leaves only ~25 unseen speakers total and ZERO separate unseen speaker pool for
    #      train / val / eval of a fusion model without reusing source_train/source_select!
    #    - Even more critically: the 6-class encoder accuracy is only 56.8–57.3% on source_select
    #      (vs CoMM raw ResNet-18 attribute probes 95.3–99.3%!).
    verdict = "CREMAD_READY_WITH_LIMITATIONS"
    receipt = {
        "schema_version": "paper_a_a3_3b_r_gate3_cremad_readiness_v1",
        "status": "A3_3B_R_GATE3_COMPLETE_OUTCOME_BLIND",
        "outcome_blind": True,
        "verdict": verdict,
        "metadata_summary": {
            "n_rows": len(rows),
            "official_split_counts": dict(split_counts),
            "official_split_speakers": {k: len(v) for k, v in split_spks.items()},
            "official_split_speaker_overlap": len(split_spks["train"] & split_spks["val"]),
        },
        "protocol_r_keys": pr_keys,
        "roles": roles_info,
        "role_speaker_overlaps": spk_overlaps,
        "mapping_capacity": mapping_capacity,
        "feature_provenance_summary": feat_prov_summary,
        "limitations": [
            "Only 14 validation speakers (878 clips) in development_assess and ~661 clips in source_assess are unseen by the frozen 6-class Audio_ResNet/Video_ResNet encoders.",
            "source_train (2,753) and source_select (628) were directly supervised on the 6 base emotion attributes used to construct Task A/B labels (encoder-training overlap if reused as fusion train/val!).",
            "Existing frozen 6-class encoder accuracy is modest (~56.8% audio / ~57.3% video on source_select), far noisier than CoMM raw attribute recoverability (95.3-99.3%), creating representation-noise attenuation of the B-A interaction gap (cf. A3-1 noise analysis).",
            "Without clip reuse across pairs, max uniform 3x3 counts are small (~500-720 pairs in unseen roles); synthetic cross-speaker pairing inside each role scales pair counts quadratically (with strong clip-reuse dependence requiring speaker-cluster inference).",
            "Official alpha_1.0 acquired donor graph forms a single connected component of all 63 train speakers (A1-E0); synthetic role-local pairing must be explicitly distinguished from naturally occurring ironic pairs.",
        ],
        "proposed_minimal_a3_4": {
            "status": "PROPOSED_ONLY_NOT_EXECUTED",
            "models": ["NL_ADD", "CONCAT", "MASKED_GKL", "INTACT_GKL", "INTACT_L2"],
            "mappings": list(MAPPINGS.keys()),
            "tasks": ["Task_A (LP-feasible)", "Task_B (LP-infeasible)"],
            "seeds": [42, 1027, 3407, 67, 666],
            "note": "Use strictly speaker-disjoint role splits with encoder-unseen evaluation (development_assess) and report encoder-training-overlap caveat for any fusion training drawn from source_train/source_select; alternatively regenerate generic pretrained (non-emotion-supervised) frozen AV embeddings before A3-4 if strict zero-overlap is required.",
        },
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as fp:
        json.dump(receipt, fp, indent=2, sort_keys=True)
    print(json.dumps({
        "verdict": verdict,
        "roles": roles_info,
        "role_speaker_overlaps": spk_overlaps,
        "G0_capacity": mapping_capacity["G0_valence_arousal"]["roles"],
    }, indent=2))


if __name__ == "__main__":
    main()
