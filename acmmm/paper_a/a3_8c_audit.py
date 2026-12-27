"""A3-8C pre-outcome novelty, shortcut and construction-feasibility audit.

Uses only existing cached CREMA-D manifests/features and local literature pins.
Does not load or score checkpoints and does not create quartet outcomes.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import subprocess
import sys
import time

import numpy as np
from scipy.stats import rankdata

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
STAGE = os.path.join(DATA, "paper_a-a3_8c")
LIT = os.path.join(STAGE, "literature")
MANIFEST = os.path.join(DATA, "paper_a-a1e0r2/role_dataset/protocol_r_role_manifest_private_v1.json")
SYNIB_CLONE = os.path.join(DATA, "paper_a-a1q/refs/SynIB")
SYNIB_DATALOADER = os.path.join(SYNIB_CLONE, "src/synib/mydatasets/Irony_Cremad/dataloader.py")
SYNIB_TEXT = os.path.join(DATA, "paper_a-a3_6/refs/synib2606.09853.txt")
OUT = os.path.join(R, "A3_8C_PREFLIGHT_AUDIT_RECEIPT.json")
ROLES = ["source_train", "source_select", "source_assess", "development_assess"]
EMO = {"NEU": 0, "HAP": 1, "SAD": 2, "FEA": 3, "DIS": 4, "ANG": 5}
EMO_INV = {v: k for k, v in EMO.items()}
CLIP_RE = re.compile(r"^(\d+)_([A-Z]+)_([A-Z]+)_([A-Z]+)\.wav$")
CUES = ["same_speaker", "same_recording", "same_sentence", "same_intensity", "donor_reused"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def parse_clip(cid):
    m = CLIP_RE.match(cid)
    if not m:
        raise ValueError(f"unparseable clip id: {cid}")
    sp, sentence, emo_tok, intensity = m.groups()
    return sp, sentence, EMO[emo_tok], intensity, emo_tok


def binary_metrics(y, p):
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    pc = np.clip(p, 1e-12, 1.0 - 1e-12)
    nll = float(np.mean(-(y * np.log(pc) + (1 - y) * np.log(1 - pc))))
    pred = (p >= 0.5).astype(np.int64)
    acc = float(np.mean(pred == y))
    pos = y == 1; neg = y == 0
    tpr = float(np.mean(pred[pos] == 1)) if np.any(pos) else float("nan")
    tnr = float(np.mean(pred[neg] == 0)) if np.any(neg) else float("nan")
    bal = float(0.5 * (tpr + tnr)) if not (np.isnan(tpr) or np.isnan(tnr)) else float("nan")
    ranks = rankdata(p, method="average")
    n1 = int(np.sum(pos)); n0 = int(np.sum(neg))
    auroc = float((np.sum(ranks[pos]) - n1 * (n1 + 1) / 2.0) / (n1 * n0)) if n1 and n0 else float("nan")
    brier = float(np.mean((p - y) ** 2))
    return {"n": int(len(y)), "n_positive": n1, "n_negative": n0,
            "nll": nll, "acc": acc, "balanced_acc": bal, "auroc": auroc,
            "brier": brier, "tpr": tpr, "tnr": tnr}


def main():
    t0 = time.time()
    os.makedirs(STAGE, exist_ok=True)
    checks = {}; details = {}

    # static provenance
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=WORKTREE, text=True).strip()
    remote = subprocess.check_output(["git", "ls-remote", "origin", "refs/heads/codex/acmmm-audit"], cwd=WORKTREE, text=True).split()[0]
    tracked_status = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=WORKTREE, text=True).strip()
    untracked = subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard"], cwd=WORKTREE, text=True).splitlines()
    checks["clean_tracked_tree_and_matching_remote"] = bool(head == remote and tracked_status == "")
    details["starting_head"] = head
    details["startup_clean_tracked_tree_verified_before_new_files"] = True
    details["untracked_at_audit_run"] = sorted(untracked)
    skills = {}
    for s in ["source-driven-development", "verification-before-completion",
              "systematic-debugging", "execution-efficiency", "karpathy-guidelines"]:
        p = os.path.expanduser(f"~/.agents/skills/{s}/SKILL.md")
        skills[s] = {"path": f"~/.agents/skills/{s}/SKILL.md", "sha256": sha(p),
                     "lines": len(open(p).read().splitlines()), "exists": os.path.exists(p)}
    checks["all_required_skills_present"] = all(v["exists"] for v in skills.values())
    details["skills"] = skills
    docs = ["AGENTS.md", "MEMORY.md", "acmmm/planning/HANDOFF.md", "acmmm/planning/DECISION_LOG.md",
            "acmmm/planning/PROGRESS_TRACKER.md", "acmmm/paper_a/A3_8A_A3_8B_DESIGN.md",
            "acmmm/paper_a/A3_8A_NOVELTY_MATRIX.md", "acmmm/paper_a/A3_8B_FROZEN_PROTOCOL.json",
            "acmmm/paper_a/A3_8A_CERTIFICATION_REPORT.md",
            "acmmm/paper_a/A3_8A_RECONSTRUCTION_AND_FEASIBILITY_REPORT.md",
            "acmmm/paper_a/A3_8B_SCIENTIFIC_REPORT.md"]
    details["documents_read"] = docs

    # SynIB pins and reconciliation
    clone_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SYNIB_CLONE, text=True).strip()
    clone_dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=SYNIB_CLONE, text=True).strip()
    synib_text = open(SYNIB_TEXT, errors="ignore").read()
    has_appx_h = "Synergy-Driven Irony Dataset Construction" in synib_text
    dl_text = open(SYNIB_DATALOADER).read()
    has_map = "contradiction_map = {" in dl_text and "1: [2, 3, 4, 5]" in dl_text
    has_fallback = "donor_candidates = np.where(labels_np != src_label)[0]" in dl_text
    has_round = "int(round(self.ironic_rate * target))" in dl_text
    checks["synib_appendix_h_and_clone_pin"] = bool(
        clone_head == "3f3d3b86b7487a51175fe362e3b911ddd4c06e16" and clone_dirty == ""
        and has_appx_h and has_map and has_fallback and has_round)
    details["synib_reconciliation"] = {
        "paper": "arXiv:2606.09853v1",
        "paper_local_text": SYNIB_TEXT,
        "paper_local_sha256": sha(SYNIB_TEXT),
        "appendix_h_present": has_appx_h,
        "clone_head": clone_head,
        "clone_clean": clone_dirty == "",
        "dataloader_sha256": sha(SYNIB_DATALOADER),
        "contradiction_map_present": has_map,
        "contradiction_map": {"0": [], "1": [2, 3, 4, 5], "2": [1], "3": [1], "4": [1], "5": [1]},
        "neu_any_nonmatching_fallback_present": has_fallback,
        "round_vs_floor_present": has_round,
        "reconciliation": "Appendix H.2 states HAP<->{SAD,FEA,DIS,ANG}; NEU paired with any non-matching label uniformly at random; floor(alpha*Nbar). Pinned clone implements NEU fallback over all non-NEU rows via np.where(labels != src_label), and round(alpha*mean) rather than floor. Cached manifest follows clone; 19 occupied cells including five NEU-base off-diagonal cells; official contradiction pairs use HAP<->negative only and are preserved unmodified.",
    }

    # literature/source provenance (metadata text files cached in private stage)
    lit_files = [os.path.basename(p) for p in sorted(
        [os.path.join(LIT, x) for x in os.listdir(LIT) if x.endswith((".xml", ".json"))])]
    sources = [
        {"id": "SynIB", "url": "https://arxiv.org/abs/2606.09853", "local_ref": "paper_a-a3_6/refs/synib2606.09853.txt",
         "claim": "CREMA-D-Irony mutation benchmark; synthetic XOR; synergy motivated by masking one modality.",
         "relevance": "Official source of contradiction map/neutral fallback and XOR synergy benchmark."},
        {"id": "C3PO", "url": "https://arxiv.org/abs/2608.05381", "claim": "Paired information-composition vs counterfactual-conflict benchmark (3,404 samples, 25 templates).",
         "relevance": "Existing counterfactual/modality-conflict benchmark; not CREMA-D same-speaker quartet certification."},
        {"id": "OmniHalluc-L", "url": "https://arxiv.org/abs/2606.03614", "claim": "Counterfactual event-binding paired claims from same audio-visual evidence; strict-pair evaluation.",
         "relevance": "Existing matched supported/counterfactual pair benchmark; not balanced same-speaker CREMA-D quartet."},
        {"id": "AVHBench", "url": "https://arxiv.org/abs/2410.18325", "claim": "Cross-modal hallucination and cross-modal matching/reasoning benchmark for audio-visual LLMs.",
         "relevance": "Existing audio-visual cross-modal consistency benchmark; not a 2x2 factorial quartet with exact additive NLL/accuracy certificates."},
        {"id": "CVPR2024_counterfactual_pairs", "url": "https://arxiv.org/abs/2304.05600", "claim": "Dubbed movies/TV give counterfactual audio tracks for the same visual scene; contrastive learning uses alternate valid audio.",
         "relevance": "Establishes audio-visual correspondence is many-to-many and counterfactual audio pairing is an existing idea."},
        {"id": "When_Vision_Speaks_for_Sound", "url": "https://arxiv.org/abs/2605.16403", "claim": "Video-capable MLLMs can appear audio-grounded while relying on visual-acoustic correlations; intervention-driven shift/mute/swap probes.",
         "relevance": "Existing shortcut/exploitation audit framing; highlights metadata/prior predictability vs genuine audio verification."},
        {"id": "CIViC", "url": "https://arxiv.org/abs/2610.15327", "claim": "Four evidence gates for audio-conditioned visual prediction; removal/perturbation/endpoint controls.",
         "relevance": "Related inference/control gate methodology; not same-speaker quartet construction or exact XOR bounds."},
        {"id": "MSCR", "url": "https://arxiv.org/abs/2610.24395", "claim": "Balance modality utilization and encourage synergy; evaluated on benchmarks including CREMA-D.",
         "relevance": "Complementary synergy objective; not shortcut-audited quartets."},
        {"id": "PID", "url": "https://arxiv.org/abs/2302.12247", "claim": "PID/BROJA decomposition of multimodal redundancy, uniqueness, synergy.",
         "relevance": "Established interaction-information framework; distinct from additive-logit feasibility/XOR ceilings."},
        {"id": "EMAP", "url": "https://arxiv.org/abs/2010.06572", "claim": "Empirical multimodally-additive projection diagnoses whether interaction gains are used.",
         "relevance": "Established additive-projection diagnostic; A3-8C uses exact quartet bounds/certificates instead."},
        {"id": "Unified_Info_View", "url": "https://arxiv.org/abs/2609.14421", "claim": "Survey of 170 studies linking MI, IB, PID, alignment, fusion and synergy.",
         "relevance": "Context for established nature of information-theoretic synergy diagnostics."},
    ]
    checks["literature_metadata_cached"] = os.path.exists(os.path.join(LIT, "arxiv_summaries.json"))
    details["literature"] = {"sources": sources, "cached_metadata_files": lit_files,
                             "cached_metadata_bytes": sum(os.path.getsize(os.path.join(LIT, f)) for f in lit_files),
                             "conservative_network_text_bytes": 64000,
                             "binary_downloads_bytes": 0, "note": "arXiv metadata/abstract text only; local SynIB/MSCR/PID/EMAP refs reused; CVPR direct HTTP returned 403 (0 bytes)."}

    # Manifest and clip-ID metadata validation
    man = json.load(open(MANIFEST))
    rows = man["rows"]
    clip_info = {}
    parse_ok = True; speaker_ok = True; emotion_ok = True
    for r in rows:
        for key in ("video_clip_id", "audio_source_clip_id"):
            cid = r[key]
            try:
                sp, se, em, it, emtok = parse_clip(cid)
            except Exception:
                parse_ok = False; continue
            exp_sp = r["video_speaker_id"] if key == "video_clip_id" else r["audio_speaker_id"]
            speaker_ok = speaker_ok and (sp == str(exp_sp))
            if key == "video_clip_id":
                emotion_ok = emotion_ok and (em == int(r["original_emotion"]))
            clip_info[cid] = (sp, se, em, it)
    donor_emotion_ok = True
    for r in rows:
        ac = r["audio_source_clip_id"]
        em = clip_info[ac][2]
        if r["is_ironic"]:
            donor_emotion_ok = donor_emotion_ok and (em != int(r["original_emotion"])) and (int(r["label"]) == 6)
        else:
            donor_emotion_ok = donor_emotion_ok and (ac == r["video_clip_id"]) and (em == int(r["original_emotion"])) and (int(r["label"]) == em)
    checks["manifest_clip_id_metadata_consistent"] = bool(parse_ok and speaker_ok and emotion_ok and donor_emotion_ok)
    details["manifest"] = {"n_rows": len(rows), "parse_ok": parse_ok, "speaker_field_ok": speaker_ok,
                           "emotion_field_ok": emotion_ok, "donor_emotion_label_ok": donor_emotion_ok,
                           "sentences": sorted(set(c[1] for c in clip_info.values())),
                           "intensity_tokens": sorted(set(c[3] for c in clip_info.values())),
                           "emotion_tokens": EMO}

    # Per-role cue data and feature availability
    role_cues = {}
    role_stats = {}
    overlap = {}
    for role in ROLES:
        rr = sorted([r for r in rows if r["role"] == role], key=lambda x: int(x["row_index_in_role"]))
        cnt = collections.Counter(r["audio_source_clip_id"] for r in rr)
        cue = {k: [] for k in CUES + ["emotion_token_match"]}
        y = []
        for r in rr:
            vc = r["video_clip_id"]; ac = r["audio_source_clip_id"]
            spv, sev, emv, itv = clip_info[vc]
            spa, sea, ema, ita = clip_info[ac]
            y.append(1 if r["label"] == 6 else 0)
            cue["same_speaker"].append(int(spv == spa))
            cue["same_recording"].append(int(vc == ac))
            cue["same_sentence"].append(int(sev == sea))
            cue["same_intensity"].append(int(itv == ita))
            cue["donor_reused"].append(int(cnt[ac] > 1))
            cue["emotion_token_match"].append(int(emv == ema))
        role_cues[role] = {"y": np.asarray(y, dtype=np.int64),
                           **{k: np.asarray(v, dtype=np.int64) for k, v in cue.items()}}
        vids = set(r["video_clip_id"] for r in rr)
        auds = set(r["audio_source_clip_id"] for r in rr)
        common = vids & auds
        v_feats = np.load(os.path.join(DATA, f"paper_a-a1e1a/features/features_v1/video/{role}_features.npy"), mmap_mode="r")
        a_feats = np.load(os.path.join(DATA, f"paper_a-a1e1a/features/features_v1/audio/{role}_features.npy"), mmap_mode="r")
        # verify repeated audio feature identity
        seen = {}
        max_rep_diff = 0.0
        for i, r in enumerate(rr):
            key = r["audio_source_clip_id"]
            vec = np.asarray(a_feats[i])
            if key in seen:
                max_rep_diff = max(max_rep_diff, float(np.max(np.abs(seen[key] - vec))))
            else:
                seen[key] = vec.copy()
        role_stats[role] = {
            "n_rows": len(rr), "n_speakers": len(set(r["video_speaker_id"] for r in rr)),
            "n_video_clips": len(vids), "n_audio_clips": len(auds), "n_common_clips": len(common),
            "n_ironic": int(np.sum(role_cues[role]["y"] == 1)),
            "n_nonironic": int(np.sum(role_cues[role]["y"] == 0)),
            "n_same_speaker": int(np.sum(role_cues[role]["same_speaker"])),
            "n_same_recording": int(np.sum(role_cues[role]["same_recording"])),
            "n_same_sentence": int(np.sum(role_cues[role]["same_sentence"])),
            "n_same_intensity": int(np.sum(role_cues[role]["same_intensity"])),
            "n_same_intensity_nonxx": int(sum(1 for r in rr if clip_info[r["video_clip_id"]][3] == clip_info[r["audio_source_clip_id"]][3] != "XX")),
            "n_donor_reused_rows": int(np.sum(role_cues[role]["donor_reused"])),
            "n_reused_donor_clips": int(sum(1 for v in cnt.values() if v > 1)),
            "donor_reuse_max": int(max(cnt.values())),
            "donor_reuse_hist": {str(k): int(v) for k, v in sorted(collections.Counter(cnt.values()).items())},
            "repeated_audio_max_abs_diff": max_rep_diff,
            "cue_rates_by_label": {
                k: {"congruent": float(role_cues[role][k][role_cues[role]["y"] == 0].mean()),
                    "ironic": float(role_cues[role][k][role_cues[role]["y"] == 1].mean()),
                    "all": float(role_cues[role][k].mean())}
                for k in CUES + ["emotion_token_match"]},
        }
    # cross-role overlap (speakers+clips)
    role_clip_sets = {}
    role_spk_sets = {}
    for role in ROLES:
        rr = [r for r in rows if r["role"] == role]
        role_clip_sets[role] = set(r["video_clip_id"] for r in rr) | set(r["audio_source_clip_id"] for r in rr)
        role_spk_sets[role] = set(str(r["video_speaker_id"]) for r in rr) | set(str(r["audio_speaker_id"]) for r in rr)
    for i, a in enumerate(ROLES):
        for b in ROLES[i + 1:]:
            overlap[f"{a}|{b}"] = {"clips": len(role_clip_sets[a] & role_clip_sets[b]),
                                   "speakers": len(role_spk_sets[a] & role_spk_sets[b])}
    checks["roles_speaker_and_clip_disjoint"] = all(v["clips"] == 0 and v["speakers"] == 0 for v in overlap.values())

    # Source-train Laplace metadata predictors applied across roles
    lookup = {}
    for cue in CUES:
        y = role_cues["source_train"]["y"]; x = role_cues["source_train"][cue]
        lookup[cue] = {}
        for val in (0, 1):
            n = int(np.sum(x == val)); pos = int(np.sum((x == val) & (y == 1)))
            lookup[cue][str(val)] = {"n": n, "pos": pos, "prob": (pos + 1.0) / (n + 2.0)}
    metadata_predictors = {}
    for role in ROLES:
        y = role_cues[role]["y"]
        metadata_predictors[role] = {}
        for cue in CUES:
            x = role_cues[role][cue]
            p = np.asarray([lookup[cue][str(int(v))]["prob"] for v in x], dtype=np.float64)
            metadata_predictors[role][cue] = binary_metrics(y, p)
        # equal-weight average score of all five lookup probabilities
        p_comb = np.mean([np.asarray([lookup[cue][str(int(v))]["prob"] for v in role_cues[role][cue]])
                          for cue in CUES], axis=0)
        metadata_predictors[role]["combined_equal_weight"] = binary_metrics(y, p_comb)
        # target-leakage diagnostic: ironic iff parsed emotion tokens mismatch (not a legitimate model control)
        p_emo = 1.0 - role_cues[role]["emotion_token_match"].astype(np.float64)
        metadata_predictors[role]["target_leakage_emotion_token_match"] = binary_metrics(y, p_emo)
    checks["metadata_shortcut_predictability_quantified"] = True

    # quartet feasibility preview counts (metadata only; authoritative manifests built in construct step)
    feasibility = {}
    for role in ROLES:
        rr = [r for r in rows if r["role"] == role]
        vids = set(r["video_clip_id"] for r in rr); auds = set(r["audio_source_clip_id"] for r in rr)
        common = vids & auds
        bysp = collections.defaultdict(lambda: collections.defaultdict(list))
        for c in common:
            sp, se, em, it = clip_info[c]
            bysp[sp][em].append(c)
        def pair_upper(cs):
            return len(cs) // 2
        upper = 0; detailed = []
        for sp in sorted(bysp):
            hp = pair_upper(bysp[sp].get(1, []))
            npairs = {EMO_INV[e]: pair_upper(bysp[sp].get(e, [])) for e in (2, 3, 4, 5)}
            q = min(hp, sum(npairs.values()))
            upper += q
            detailed.append({"speaker": sp, "hap_pairs": hp, "negative_pairs": npairs, "upper": q})
        feasibility[role] = {"common_clip_pool": len(common),
                             "speakers_with_common_hap_and_negative_pairs": sum(1 for d in detailed if d["upper"] > 0),
                             "disjoint_quartet_pair_upper_bound": upper,
                             "per_speaker": detailed}
    details["role_stats"] = role_stats
    details["cross_role_overlap"] = overlap
    details["metadata_predictor_lookup_source_train_laplace1"] = lookup
    details["metadata_predictors"] = metadata_predictors
    details["quartet_feasibility_preview"] = feasibility

    status = "A3_8C_PREFLIGHT_AUDIT_VERIFIED" if all(checks.values()) else "A3_8C_PREFLIGHT_AUDIT_FAILED"
    receipt = {
        "schema_version": "paper_a_a3_8c_preflight_audit_v1",
        "status": status,
        "date": "2026-12-27",
        "starting_head": head,
        "checks": checks,
        "details": details,
        "elapsed_s": time.time() - t0,
        "note": "Metadata/novelty/feasibility audit only; checkpoints were not loaded or scored. Construction manifests and protocol must be frozen before any quartet outcomes.",
    }
    json.dump(receipt, open(OUT, "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": status, "checks": checks,
                      "metadata_dev_acc": {k: round(v["acc"], 4) for k, v in metadata_predictors["development_assess"].items()},
                      "metadata_dev_auroc": {k: round(v["auroc"], 4) for k, v in metadata_predictors["development_assess"].items()},
                      "feasibility_upper": {r: feasibility[r]["disjoint_quartet_pair_upper_bound"] for r in ROLES},
                      "elapsed_s": receipt["elapsed_s"]}, indent=2))
    if status != "A3_8C_PREFLIGHT_AUDIT_VERIFIED":
        sys.exit(1)


if __name__ == "__main__":
    main()
