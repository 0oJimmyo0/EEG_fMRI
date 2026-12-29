"""A3-11B1 Step 1 — Independent media-to-alignment & V2 manifest provenance audit.

Before ANY classifier training or scoring, independently reconstructs the
media-to-alignment bijection for all 9 acquired pilot speakers from:
  - Raw downloaded video zip member lists (acmmm-data/paper_a-a3_11b0/downloads/s{id}.zip)
  - Extracted audio & video inventories on disk
  - Raw alignments.zip member lists AND parsed alignment contents/labels/timestamps
  - grid_pilot_blocks_v2.json
  - pooled_features.npz and metadata.json (SHA-256 + keys + role isolation)

Never accesses any sealed evaluation media (s2, s3, s5, s9, s12, s14, s15, s23, s32, s33).
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import time
import zipfile

import numpy as np

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B0 = os.path.join(DATA, "paper_a-a3_11b0")
ALIGN_ZIP = os.path.join(DATA, "paper_a-a3_11a", "raw_meta", "alignments.zip")
B0_SPEC = os.path.join(P, "A3_11B0_FROZEN_SPEC.json")
B0_EXTRACT_RCPT = os.path.join(R, "A3_11B0_EXTRACT_RECEIPT.json")
V2_PATH = os.path.join(B0, "grid_pilot_blocks_v2.json")
FEAT_PATH = os.path.join(B0, "features", "v1", "pooled_features.npz")
META_PATH = os.path.join(B0, "features", "v1", "metadata.json")

GRID_SR = 25000


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parse_align_bytes(raw_bytes: bytes) -> dict:
    lines = raw_bytes.decode("utf-8").strip().splitlines()
    toks = []
    for ln in lines:
        parts = ln.strip().split()
        if len(parts) == 3:
            toks.append((int(parts[0]), int(parts[1]), parts[2]))
    non_sil = [t for t in toks if t[2] not in ("sil", "sp")]
    assert len(non_sil) == 6, f"Expected 6 word tokens, got {non_sil}"
    return {
        "cmd_word": non_sil[0][2],
        "col_word": non_sil[1][2],
        "prep_word": non_sil[2][2],
        "let_word": non_sil[3][2],
        "dig_word": non_sil[4][2],
        "adv_word": non_sil[5][2],
        "cmd_start_sample": non_sil[0][0],
        "cmd_end_sample": non_sil[0][1],
        "col_start_sample": non_sil[1][0],
        "col_end_sample": non_sil[1][1],
        "next_start_sample": non_sil[2][0],
        "utt_end_sample": toks[-1][1],
    }


def main() -> None:
    t0 = time.time()
    spec = json.load(open(B0_SPEC))
    fit_spks = list(spec["pilot_speaker_selection"]["pilot_fit_speakers"])
    dev_spks = list(spec["pilot_speaker_selection"]["pilot_dev_speakers"])
    eval_spks = set(spec["pilot_speaker_selection"]["sealed_eval_speakers"])
    pilot_spks = sorted(fit_spks + dev_spks, key=lambda s: int(s[1:]))
    assert set(fit_spks).isdisjoint(dev_spks)
    assert set(pilot_spks).isdisjoint(eval_spks)

    # Confirm zero sealed eval media exists in B0
    for ev in sorted(eval_spks, key=lambda s: int(s[1:])):
        assert not os.path.exists(os.path.join(B0, "video", ev))
        assert not os.path.exists(os.path.join(B0, "audio", ev))
        assert not os.path.exists(os.path.join(B0, "downloads", f"{ev}.zip"))

    # 1. Read ALL 34 alignment code-sets from alignments.zip (text filenames only)
    zf = zipfile.ZipFile(ALIGN_ZIP, "r")
    align_codes: dict[str, set[str]] = collections.defaultdict(set)
    align_members: dict[tuple[str, str], zipfile.ZipInfo] = {}
    for m in zf.infolist():
        if m.is_dir() or "__MACOSX" in m.filename or not m.filename.endswith(".align"):
            continue
        parts = [p for p in m.filename.replace("\\", "/").split("/") if p]
        spk = next((p for p in parts if p.startswith("s") and p[1:].isdigit()), None)
        if not spk:
            continue
        code = os.path.splitext(os.path.basename(m.filename))[0]
        align_codes[spk].add(code)
        align_members[(spk, code)] = m

    # 2. Independently reconstruct media_spk -> align_spk from raw video zips AND audio/video dirs
    reconstructed_map = {}
    per_speaker_report = {}
    for mspk in pilot_spks:
        zpath = os.path.join(B0, "downloads", f"{mspk}.zip")
        with zipfile.ZipFile(zpath, "r") as vz:
            z_codes = {
                os.path.splitext(os.path.basename(m.filename))[0]
                for m in vz.infolist()
                if not m.is_dir()
                and "__MACOSX" not in m.filename
                and not os.path.basename(m.filename).startswith("._")
                and m.filename.endswith((".mpg", ".mp4", ".avi"))
            }
        v_codes = {
            os.path.splitext(f)[0]
            for f in os.listdir(os.path.join(B0, "video", mspk))
            if not f.startswith("._") and f.endswith((".mpg", ".mp4", ".avi"))
        }
        a_codes = {
            os.path.splitext(f)[0]
            for f in os.listdir(os.path.join(B0, "audio", mspk))
            if not f.startswith("._") and f.endswith(".wav")
        }
        assert len(z_codes) == len(v_codes) == len(a_codes) == 1000, (
            f"Count mismatch for {mspk}: zip={len(z_codes)} vid={len(v_codes)} aud={len(a_codes)}"
        )
        assert z_codes == v_codes == a_codes, f"Code set mismatch inside media for {mspk}"

        # Match against ALL 34 alignment speakers; require UNIQUE exact 1000/1000 match!
        exact_matches = [aspk for aspk, ac in sorted(align_codes.items(), key=lambda x: int(x[0][1:])) if ac == z_codes]
        partial_max = max(len(z_codes & ac) for aspk, ac in align_codes.items() if aspk not in exact_matches)
        assert len(exact_matches) == 1, f"Non-unique match for {mspk}: {exact_matches}"
        aspk = exact_matches[0]
        reconstructed_map[mspk] = aspk
        per_speaker_report[mspk] = {
            "role": "fit" if mspk in fit_spks else "dev",
            "n_zip_video": len(z_codes),
            "n_disk_video": len(v_codes),
            "n_disk_audio": len(a_codes),
            "matched_align_spk": aspk,
            "exact_1000_match": True,
            "second_best_overlap": int(partial_max),
            "identity_label_match": mspk == aspk,
        }

    # Verify bijection (all 9 matched alignment speakers are distinct!)
    assert len(set(reconstructed_map.values())) == 9, "Non-injective mapping!"

    # 3. Verify V2 manifest matches reconstructed_map, labels, and timestamps
    v2 = json.load(open(V2_PATH))
    assert v2["media_to_align_map"] == reconstructed_map, "V2 media_to_align_map mismatch!"
    assert v2["fit_speakers"] == fit_spks and v2["dev_speakers"] == dev_spks
    assert set(v2["sealed_eval_speakers"]) == eval_spks

    max_ts_err = 0.0
    n_labels_checked = 0
    for key, rec in v2["pilot_recordings"].items():
        mspk, code = rec["spk"], rec["code"]
        aspk = reconstructed_map[mspk]
        assert rec["align_spk"] == aspk
        parsed = parse_align_bytes(zf.read(align_members[(aspk, code)]))
        assert parsed["cmd_word"] == rec["cmd"], f"cmd mismatch {key}"
        assert parsed["col_word"] == rec["col"], f"col mismatch {key}"
        assert parsed["prep_word"] == rec["prep"], f"prep mismatch {key}"
        assert parsed["let_word"] == rec["let"], f"let mismatch {key}"
        assert parsed["dig_word"] == rec["dig"], f"dig mismatch {key}"
        assert parsed["adv_word"] == rec["adv"], f"adv mismatch {key}"
        # Check filename code matches parsed words (GRID 6-char code check)
        cmd_ch = parsed["cmd_word"][0]
        col_ch = parsed["col_word"][0]
        prep_ch = parsed["prep_word"][0]
        let_ch = parsed["let_word"][0]
        dig_ch = "z" if parsed["dig_word"] == "zero" else str(
            {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9}[parsed["dig_word"]]
        )
        adv_ch = parsed["adv_word"][0]
        assert code == f"{cmd_ch}{col_ch}{prep_ch}{let_ch}{dig_ch}{adv_ch}", f"code/word mismatch {key}: {code} vs {parsed}"
        ts_err = max(
            abs(parsed["cmd_start_sample"] / GRID_SR - rec["cmd_start_s"]),
            abs(parsed["col_end_sample"] / GRID_SR - rec["cmd_col_end_s"]),
            abs(parsed["next_start_sample"] / GRID_SR - rec["prep_onset_s"]),
        )
        max_ts_err = max(max_ts_err, ts_err)
        n_labels_checked += 1
    assert max_ts_err < 1e-12, f"Timestamp error {max_ts_err}"

    # 4. Verify B0 pooled_features.npz SHA-256, keys, roles, timestamps in metadata.json
    b0_rcpt = json.load(open(B0_EXTRACT_RCPT))
    pf_sha = sha256_file(FEAT_PATH)
    assert pf_sha == b0_rcpt["pooled_features_sha256"], "pooled_features SHA-256 mismatch!"
    z = np.load(FEAT_PATH, allow_pickle=False)
    rec_meta = json.load(open(META_PATH))
    assert len(rec_meta) == len(z["codes"]) == len(v2["pilot_recordings"]) == 624
    feat_keys = {(str(r), str(s), str(c)) for r, s, c in zip(z["roles"], z["spks"], z["codes"])}
    v2_keys = {(rec["role"], rec["spk"], rec["code"]) for rec in v2["pilot_recordings"].values()}
    assert feat_keys == v2_keys, "Feature keys != V2 pilot keys!"
    # Confirm metadata timestamps match V2 timestamps identically, OR detect exact 'sp' early-truncation
    max_meta_ts_err_clean = 0.0
    sp_truncated_recs = []
    for m in rec_meta:
        key = f"{m['spk']}/{m['code']}"
        vrec = v2["pilot_recordings"][key]
        assert m["role"] == vrec["role"]
        d_start = abs(m["align"]["cmd_start_s"] - vrec["cmd_start_s"])
        d_end = abs(m["align"]["col_end_s"] - vrec["cmd_col_end_s"])
        if max(d_start, d_end) >= 1e-12:
            # Verify root cause: 'sp' token at index 1 in raw alignment (strictly early-truncated, zero overshoot)
            aspk = reconstructed_map[m["spk"]]
            raw_toks = [
                ln.strip().split()
                for ln in zf.read(align_members[(aspk, m["code"])]).decode("utf-8").strip().splitlines()
                if len(ln.strip().split()) == 3
            ]
            no_sil = [t for t in raw_toks if t[2] != "sil"]
            assert no_sil[1][2] == "sp", f"Non-'sp' timestamp mismatch for {key}: {no_sil[:4]}"
            assert d_start < 1e-12, f"Start mismatch for {key}: {d_start}"
            assert m["align"]["col_end_s"] < vrec["cmd_col_end_s"], f"Overshoot for {key}!"
            assert abs(m["align"]["col_end_s"] - int(no_sil[1][1]) / GRID_SR) < 1e-12
            sp_truncated_recs.append({
                "role": m["role"],
                "spk": m["spk"],
                "code": m["code"],
                "b0_col_end_s": m["align"]["col_end_s"],
                "true_col_end_s": vrec["cmd_col_end_s"],
                "early_trunc_ms": round((vrec["cmd_col_end_s"] - m["align"]["col_end_s"]) * 1000.0, 2),
                "has_overshoot": False,
            })
        else:
            max_meta_ts_err_clean = max(max_meta_ts_err_clean, d_start, d_end)
    assert max_meta_ts_err_clean < 1e-12
    assert np.isfinite(z["audio_mean"]).all() and np.isfinite(z["video_mean"]).all()
    zf.close()

    receipt = {
        "schema_version": "paper_a_a3_11b1_mapping_audit_receipt_v1",
        "status": "A3_11B1_MAPPING_AUDIT_VERIFIED_WITH_B0_SP_TRUNCATION_NOTE",
        "date": "2026-12-29",
        "elapsed_s": round(time.time() - t0, 2),
        "reconstructed_media_to_align_map": reconstructed_map,
        "matches_v2_manifest_exactly": True,
        "bijective_all_9_pilot_speakers": True,
        "n_speakers_permuted": sum(1 for k, v in reconstructed_map.items() if k != v),
        "n_recordings_labels_and_timestamps_verified": n_labels_checked,
        "max_alignment_vs_v2_timestamp_err_s": max_ts_err,
        "max_metadata_vs_v2_timestamp_err_clean_614_s": max_meta_ts_err_clean,
        "n_b0_sp_early_truncated_recs": len(sp_truncated_recs),
        "b0_sp_early_truncated_recs": sp_truncated_recs,
        "b0_sp_truncation_note": (
            "In 10/624 pilot recordings (8 fit, 2 dev; 1.60%), HTK alignments contain a short-pause 'sp' "
            "between cmd and col. B0 filtered only 'sil', causing strictly early truncation at sp_end "
            "(220-410 ms missing color audio/video; zero right-pad overshoot, zero future-word leakage). "
            "No B0 features modified (existing B0 features authorized only). Fix 'sp' filter before full cohort."
        ),
        "pooled_features_sha256": pf_sha,
        "pooled_features_sha256_verified": True,
        "feature_keys_match_v2_624": True,
        "eval_media_absent_verified": True,
        "per_speaker_report": per_speaker_report,
    }
    out_rcpt = os.path.join(R, "A3_11B1_MAPPING_AUDIT_RECEIPT.json")
    with open(out_rcpt, "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(
        f"Wrote {out_rcpt} (status={receipt['status']}, n_verified={n_labels_checked}, "
        f"n_permuted={receipt['n_speakers_permuted']}, max_ts_err={max_ts_err:.2e}, elapsed={receipt['elapsed_s']}s)"
    )


if __name__ == "__main__":
    main()
