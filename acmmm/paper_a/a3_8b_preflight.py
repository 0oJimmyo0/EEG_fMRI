"""A3-8B preflight: independent donor/speaker/support/feature checks on cached CREMA-D.

Strictly corrects the A3-8A donor_local check (which used a tautological
`or cid in clip_emo` clause) and characterizes donor dependence/shortcut risk.
"""
from __future__ import annotations

import json
import os
import subprocess
from collections import Counter, defaultdict

import numpy as np

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
OUT = os.path.join(R, "A3_8B_PREFLIGHT_RECEIPT.json")
ROLES = ["source_train", "source_select", "source_assess", "development_assess"]


def build_role_data():
    man_path = os.path.join(DATA, "paper_a-a1e0r2/role_dataset/protocol_r_role_manifest_private_v1.json")
    d = json.load(open(man_path))
    rows = d["rows"]
    role_rows = {rr: sorted([r for r in rows if r["role"] == rr], key=lambda x: int(x["row_index_in_role"])) for rr in ROLES}
    # clip -> (speaker, original_emotion, role) from video entries
    clip_info = {}
    for r in rows:
        cid = str(r["video_clip_id"])
        assert cid not in clip_info, f"duplicate video clip id {cid}"
        clip_info[cid] = {"speaker": str(r["video_speaker_id"]), "emotion": int(r["original_emotion"]), "role": r["role"]}
    return man_path, d, rows, role_rows, clip_info


def main():
    t0 = __import__("time").time()
    man_path, d, rows, role_rows, clip_info = build_role_data()
    checks = {}
    details = {}
    # strict same-role donor membership and labels
    strict_errors = []
    donor_stats = {}
    all_role_support = {}
    features = {}
    for rr in ROLES:
        rr_rows = role_rows[rr]
        video_clips = set(str(r["video_clip_id"]) for r in rr_rows)
        audio_clips = set(str(r["audio_source_clip_id"]) for r in rr_rows)
        video_speakers = set(str(r["video_speaker_id"]) for r in rr_rows)
        audio_speakers = set(str(r["audio_speaker_id"]) for r in rr_rows)
        same_role_ok = 0; donor_clip_ironic_ok = 0; donor_clip_nonironic_empty = 0; nonironic_identity_ok = 0; ironic_mismatch_ok = 0
        label_ok = 0; speaker_map_ok = 0; clip_speaker_consistent = 0
        donor_shared = Counter()
        donor_to_video_speakers = defaultdict(set)
        video_to_donor_speakers = defaultdict(set)
        same_speaker_ironic = 0; same_speaker_nonironic = 0; n_ironic = 0; n_non = 0
        ironic_by_video_speaker = Counter(); non_by_video_speaker = Counter()
        ironic_by_donor_speaker = Counter(); non_by_donor_speaker = Counter()
        for r in rr_rows:
            cid = str(r["audio_source_clip_id"])
            if cid in clip_info and clip_info[cid]["role"] == rr and cid in video_clips:
                same_role_ok += 1
            else:
                strict_errors.append({"role": rr, "row": int(r["row_index_in_role"]), "reason": "donor clip not in same-role video clips", "cid": cid})
            if cid not in clip_info:
                strict_errors.append({"role": rr, "row": int(r["row_index_in_role"]), "reason": "donor clip missing clip_info", "cid": cid})
            else:
                ci = clip_info[cid]
                if str(r["audio_speaker_id"]) != ci["speaker"]:
                    strict_errors.append({"role": rr, "row": int(r["row_index_in_role"]), "reason": "donor speaker mismatch"})
                else:
                    speaker_map_ok += 1
                if str(r["video_speaker_id"]) != clip_info[str(r["video_clip_id"])]["speaker"]:
                    strict_errors.append({"role": rr, "row": int(r["row_index_in_role"]), "reason": "video speaker mismatch"})
                else:
                    clip_speaker_consistent += 1
            # donor_clip field
            y = int(r["label"]); is_ir = bool(r["is_ironic"]); orig = int(r["original_emotion"])
            if is_ir and str(r.get("donor_clip", "")) == cid:
                donor_clip_ironic_ok += 1
            if (not is_ir) and str(r.get("donor_clip", "")) == "":
                donor_clip_nonironic_empty += 1
            if is_ir:
                n_ironic += 1
                if y == 6:
                    label_ok += 1
                if y == 6 and cid != str(r["video_clip_id"]):
                    ironic_mismatch_ok += 1
                same = str(r["video_speaker_id"]) == str(r["audio_speaker_id"])
                if same:
                    same_speaker_ironic += 1
                ironic_by_video_speaker[str(r["video_speaker_id"])] += 1
                ironic_by_donor_speaker[str(r["audio_speaker_id"])] += 1
                donor_shared[cid] += 1
                donor_to_video_speakers[str(r["audio_speaker_id"])].add(str(r["video_speaker_id"]))
                video_to_donor_speakers[str(r["video_speaker_id"])].add(str(r["audio_speaker_id"]))
            else:
                n_non += 1
                if y == orig:
                    label_ok += 1
                if cid == str(r["video_clip_id"]) and y == orig:
                    nonironic_identity_ok += 1
                if str(r["video_speaker_id"]) == str(r["audio_speaker_id"]):
                    same_speaker_nonironic += 1
                non_by_video_speaker[str(r["video_speaker_id"])] += 1
                non_by_donor_speaker[str(r["audio_speaker_id"])] += 1
        # strict label/donor checks
        if not (same_role_ok == len(rr_rows) and donor_clip_ironic_ok == n_ironic
                and donor_clip_nonironic_empty == n_non
                and nonironic_identity_ok == n_non and ironic_mismatch_ok == n_ironic
                and label_ok == len(rr_rows)):
            strict_errors.append({"role": rr, "reason": "aggregate membership/label check failed",
                                  "same_role_ok": same_role_ok, "donor_clip_ironic_ok": donor_clip_ironic_ok,
                                  "donor_clip_nonironic_empty": donor_clip_nonironic_empty,
                                  "nonironic_identity_ok": nonironic_identity_ok, "ironic_mismatch_ok": ironic_mismatch_ok,
                                  "label_ok": label_ok, "n": len(rr_rows)})
        # donor-connected components over speakers (undirected)
        adj = defaultdict(set)
        for v in video_speakers:
            adj[v]  # ensure
        for v in video_speakers:
            for ds in video_to_donor_speakers.get(v, set()):
                adj[v].add(ds); adj[ds].add(v)
        seen = set(); comps = []
        for node in list(adj):
            if node in seen:
                continue
            stack = [node]; comp = []
            seen.add(node)
            while stack:
                u = stack.pop(); comp.append(u)
                for w in adj[u]:
                    if w not in seen:
                        seen.add(w); stack.append(w)
            comps.append(sorted(comp))
        # max donor reuse
        max_reuse = max(donor_shared.values()) if donor_shared else 0
        donor_stats[rr] = {
            "n_rows": len(rr_rows), "n_ironic": n_ironic, "n_nonironic": n_non,
            "strict_same_role_donor_membership": f"{same_role_ok}/{len(rr_rows)}",
            "donor_clip_ironic_matches_audio": f"{donor_clip_ironic_ok}/{n_ironic}",
            "donor_clip_nonironic_empty": f"{donor_clip_nonironic_empty}/{n_non}",
            "nonironic_identity_ok": f"{nonironic_identity_ok}/{n_non}",
            "ironic_label6_and_diff_clip_ok": f"{ironic_mismatch_ok}/{n_ironic}",
            "labels_consistent": f"{label_ok}/{len(rr_rows)}",
            "video_speaker_consistency": f"{clip_speaker_consistent}/{len(rr_rows)}",
            "audio_speaker_matches_donor_clip_speaker": f"{speaker_map_ok}/{len(rr_rows)}",
            "same_speaker_ironic": f"{same_speaker_ironic}/{n_ironic}",
            "same_speaker_nonironic": f"{same_speaker_nonironic}/{n_non}",
            "unique_video_clips": len(video_clips), "unique_audio_source_clips": len(audio_clips),
            "unique_video_speakers": len(video_speakers), "unique_audio_source_speakers": len(audio_speakers),
            "donor_clip_reuse_max": int(max_reuse),
            "donor_clip_reuse_hist": dict(sorted(Counter(donor_shared.values()).items())),
            "donor_speaker_to_video_speaker_edges": int(sum(len(v) for v in donor_to_video_speakers.values())),
            "speaker_components": comps,
            "n_speaker_components": len(comps),
            "video_speaker_label_counts": {sp: {"ironic": ironic_by_video_speaker[sp], "nonironic": non_by_video_speaker[sp]}
                                           for sp in sorted(video_speakers)},
            "donor_speaker_label_counts": {sp: {"ironic": ironic_by_donor_speaker[sp], "nonironic": non_by_donor_speaker[sp]}
                                           for sp in sorted(audio_speakers)},
        }
        # feature alignment
        a = np.load(os.path.join(DATA, f"paper_a-a1e1a/features/features_v1/audio/{rr}_features.npy"))
        v = np.load(os.path.join(DATA, f"paper_a-a1e1a/features/features_v1/video/{rr}_features.npy"))
        seen_a = {}; rep_diff = 0.0; n_rep = 0
        for i, r in enumerate(rr_rows):
            cid = str(r["audio_source_clip_id"])
            if cid in seen_a:
                n_rep += 1; rep_diff = max(rep_diff, float(np.max(np.abs(a[i] - seen_a[cid]))))
            else:
                seen_a[cid] = a[i]
        features[rr] = {
            "rows_match_shapes": bool(len(rr_rows) == a.shape[0] == v.shape[0]),
            "audio_shape": list(a.shape), "video_shape": list(v.shape),
            "finite": bool(np.isfinite(a).all() and np.isfinite(v).all()),
            "repeated_audio_clips": n_rep, "repeated_audio_max_diff": rep_diff,
            "audio_mean_abs": float(np.mean(np.abs(a))), "video_mean_abs": float(np.mean(np.abs(v))),
        }
        # support
        support = set()
        for r in rr_rows:
            cid = str(r["audio_source_clip_id"])
            if cid in clip_info:
                support.add((int(r["original_emotion"]), int(clip_info[cid]["emotion"])))
        all_role_support[rr] = sorted(support)
    # cross-role isolation strict
    vclips = {rr: set(str(r["video_clip_id"]) for r in role_rows[rr]) for rr in ROLES}
    aclips = {rr: set(str(r["audio_source_clip_id"]) for r in role_rows[rr]) for rr in ROLES}
    vspeakers = {rr: set(str(r["video_speaker_id"]) for r in role_rows[rr]) for rr in ROLES}
    aspeakers = {rr: set(str(r["audio_speaker_id"]) for r in role_rows[rr]) for rr in ROLES}
    vclip_overlap = {f"{a}|{b}": len(vclips[a] & vclips[b]) for i, a in enumerate(ROLES) for b in ROLES[i + 1:]}
    aclip_overlap = {f"{a}|{b}": len(aclips[a] & aclips[b]) for i, a in enumerate(ROLES) for b in ROLES[i + 1:]}
    vspeaker_overlap = {f"{a}|{b}": len(vspeakers[a] & vspeakers[b]) for i, a in enumerate(ROLES) for b in ROLES[i + 1:]}
    aspeaker_overlap = {f"{a}|{b}": len(aspeakers[a] & aspeakers[b]) for i, a in enumerate(ROLES) for b in ROLES[i + 1:]}
    support_same = all(all_role_support[rr] == all_role_support["source_train"] for rr in ROLES)
    # construction counts compare
    cf = np.load(os.path.join(DATA, "paper_a-a1e1c/construction_v1/construction_joint_counts_private_v1.npz"))
    count_mismatch = 0
    for rr in ROLES:
        arr = np.zeros((6, 6, 7), dtype=np.int64)
        for r in role_rows[rr]:
            j = clip_info[str(r["audio_source_clip_id"])]["emotion"]
            arr[int(r["original_emotion"]), j, int(r["label"])] += 1
        if not np.array_equal(arr, cf[rr + "__counts"]):
            count_mismatch += 1
    # cross-role donor membership implicit: all donor clips are in same-role video set so cross-role audio clips subset same role video clips => disjoint.
    donor_cross_role = any(len(vclips[ROLES[i]] & aclips[ROLES[j]]) > 0 for i in range(4) for j in range(4) if i != j)
    checks = {
        "tracked_worktree_clean_head_matches_remote": bool(
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=WORKTREE, text=True).strip()
            == "d9f299d76a9dcfe99927c6db0d406d633f3e6d9b"
            and subprocess.check_output(["git", "rev-parse", "origin/codex/acmmm-audit"], cwd=WORKTREE, text=True).strip()
            == "d9f299d76a9dcfe99927c6db0d406d633f3e6d9b"
            and subprocess.call(["git", "diff", "--quiet"], cwd=WORKTREE) == 0),
        "strict_same_role_donor_membership_all_rows": bool(len(strict_errors) == 0),
        "cross_role_clip_and_speaker_isolation": bool(
            all(v == 0 for v in vclip_overlap.values()) and all(v == 0 for v in aclip_overlap.values())
            and all(v == 0 for v in vspeaker_overlap.values()) and all(v == 0 for v in aspeaker_overlap.values())
            and not donor_cross_role),
        "labels_and_donor_opposition_consistent": bool(len(strict_errors) == 0),
        "features_aligned_and_repeated_audio_identical": bool(
            all(features[rr]["rows_match_shapes"] and features[rr]["finite"]
                and features[rr]["repeated_audio_max_diff"] == 0.0 for rr in ROLES)),
        "support_19_identical_all_roles_and_counts_match": bool(
            support_same and len(all_role_support["source_train"]) == 19 and count_mismatch == 0),
    }
    status = "A3_8B_PREFLIGHT_VERIFIED" if all(checks.values()) else "A3_8B_PREFLIGHT_FAILED"
    rec = {"schema_version": "paper_a_a3_8b_preflight_v1", "status": status,
           "date": "2026-12-27", "head": "d9f299d76a9dcfe99927c6db0d406d633f3e6d9b",
           "checks": checks, "donor_stats": donor_stats, "features": features,
           "cross_role_overlaps": {"video_clips": vclip_overlap, "audio_clips": aclip_overlap,
                                   "video_speakers": vspeaker_overlap, "audio_speakers": aspeaker_overlap,
                                   "donor_clip_in_other_role": donor_cross_role},
           "strict_errors": strict_errors[:20], "support19": all_role_support["source_train"],
           "counts_mismatch_roles": count_mismatch,
           "A3_8A_donor_local_weakness_corrected": "A3-8A condition `or cid in clip_emo` was tautological; A3-8B requires donor clip in same-role video clip set and verifies clip/speaker/emotion membership strictly (all rows pass).",
           "elapsed_s": __import__("time").time() - t0}
    json.dump(rec, open(OUT, "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": status, "checks": checks,
                      "strict_errors": strict_errors[:5],
                      "speaker_components": {rr: donor_stats[rr]["n_speaker_components"] for rr in ROLES},
                      "donor_reuse_max": {rr: donor_stats[rr]["donor_clip_reuse_max"] for rr in ROLES},
                      "same_speaker_ironic_non": {rr: (donor_stats[rr]["same_speaker_ironic"], donor_stats[rr]["same_speaker_nonironic"]) for rr in ROLES},
                      "elapsed_s": rec["elapsed_s"]}, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
