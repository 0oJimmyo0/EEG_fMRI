"""A3-11B0 pilot block construction v2 — verified Zenodo 3625687 media<->align bijection.

Preserves grid_pilot_blocks_v1.json and R4 artifacts unmodified.
Uses the exact 1,000/1,000 code-set bijection between the 9 acquired pilot media
speakers (video/s{id} & audio/s{id}) and alignments.zip text directories:
  s1->s1, s6->s5, s7->s7, s13->s12, s16->s16, s17->s17, s18->s19, s28->s29, s29->s28

NOTE: No evaluation media is ever accessed. Speaker roles (6 fit / 3 dev / 10 sealed eval)
are strictly defined by media speaker ID.
"""
from __future__ import annotations

import json
import os
import sys
import time
from fractions import Fraction

import numpy as np

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
if P not in sys.path:
    sys.path.insert(0, P)

import a3_11a_r3_build as r3
import a3_11a_r4_build as r4
import a3_11b0_build_pilot_blocks as b1

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV = os.path.join(DATA, "paper_a-a3_11b0")
SPEC_PATH = os.path.join(P, "A3_11B0_FROZEN_SPEC.json")

MEDIA_TO_ALIGN = {
    "s1": "s1",
    "s6": "s5",
    "s7": "s7",
    "s13": "s12",
    "s16": "s16",
    "s17": "s17",
    "s18": "s19",
    "s28": "s29",
    "s29": "s28",
}


def main() -> None:
    t0 = time.time()
    spec = json.load(open(SPEC_PATH))
    fit_spks = list(spec["pilot_speaker_selection"]["pilot_fit_speakers"])
    dev_spks = list(spec["pilot_speaker_selection"]["pilot_dev_speakers"])
    eval_spks = list(spec["pilot_speaker_selection"]["sealed_eval_speakers"])
    assert set(fit_spks).isdisjoint(dev_spks)
    assert set(fit_spks + dev_spks).isdisjoint(eval_spks)

    raw_orig = r3.parse_raw()

    # Remap alignments strictly for the 9 acquired pilot media speakers ONLY
    # Verify exact 1,000/1,000 existence in BOTH audio/ and video/ on disk!
    raw_media = {}
    for mspk, aspk in MEDIA_TO_ALIGN.items():
        arecs = [rec for (sp, _), rec in raw_orig.items() if sp == aspk]
        assert len(arecs) == 1000, f"Expected 1000 alignments for {aspk}, got {len(arecs)}"
        for rec in arecs:
            code = rec["code"]
            ap = os.path.join(PRIV, "audio", mspk, f"{code}.wav")
            vp = os.path.join(PRIV, "video", mspk, f"{code}.mpg")
            assert os.path.exists(ap) and os.path.exists(vp), f"Missing media for {mspk}/{code}"
            new_rec = dict(rec)
            new_rec["spk"] = mspk
            new_rec["align_spk"] = aspk
            raw_media[(mspk, code)] = new_rec

    # Reuse exact R4 pairing + MILP builder (fit: 10 blk/spk = 60 blks / 480 recs; dev: 6 blk/spk = 18 blks / 144 recs)
    fit_blks, fit_res = b1.solve_role_blocks("fit", fit_spks, per_spk=10, raw=raw_media, seed=42)
    dev_blks, dev_res = b1.solve_role_blocks("dev", dev_spks, per_spk=6, raw=raw_media, seed=1027)

    pilot_recs = {}
    for role, blks in [("fit", fit_blks), ("dev", dev_blks)]:
        for blk in blks:
            s = blk["spk"]
            for cl in blk["cells"].values():
                for rc in cl:
                    c = rc["code"]
                    meta_r = raw_media[(s, c)]
                    pilot_recs[f"{s}/{c}"] = {
                        "key": f"{s}/{c}",
                        "role": role,
                        "spk": s,
                        "align_spk": MEDIA_TO_ALIGN[s],
                        "code": c,
                        "cmd": meta_r["cmd"],
                        "col": meta_r["col"],
                        "prep": meta_r["prep"],
                        "let": meta_r["let"],
                        "dig": meta_r["dig"],
                        "adv": meta_r["adv"],
                        "cmd_start_s": meta_r["cmd_start_s"],
                        "col_start_s": meta_r["col_start_s"],
                        "cmd_col_end_s": meta_r["cmd_col_end_s"],
                        "prep_onset_s": meta_r["prep_onset_s"],
                        "cmd_col_dur_s": meta_r["cmd_col_dur_s"],
                        "gap_col_to_prep_s": meta_r["gap_col_to_prep_s"],
                        "end_sample_25k": meta_r["end_sample"],
                    }

    out_manifest = {
        "schema_version": "paper_a_a3_11b0_pilot_blocks_v2",
        "date": "2026-12-29",
        "media_to_align_map": MEDIA_TO_ALIGN,
        "fit_speakers": fit_spks,
        "dev_speakers": dev_spks,
        "sealed_eval_speakers": eval_spks,
        "fit_blocks": fit_blks,
        "dev_blocks": dev_blks,
        "pilot_recordings": pilot_recs,
    }
    out_path = os.path.join(PRIV, "grid_pilot_blocks_v2.json")
    with open(out_path, "w") as f:
        json.dump(out_manifest, f, indent=2, sort_keys=True)

    receipt = {
        "schema_version": "paper_a_a3_11b0_pilot_blocks_v2_receipt",
        "status": "A3_11B0_PILOT_BLOCKS_V2_VERIFIED" if (fit_res["passes_03_exact"] and dev_res["passes_03_exact"]) else "A3_11B0_PILOT_BLOCKS_V2_EXCEEDS_03",
        "date": "2026-12-29",
        "elapsed_s": round(time.time() - t0, 2),
        "media_to_align_map": MEDIA_TO_ALIGN,
        "zenodo_speaker_permutation_finding": (
            "In official Zenodo 3625687, alignments.zip speaker folder labels are permuted relative to "
            "video s{id}.zip and audio_25k.zip for 5/9 pilot speakers: "
            "s6->s5, s13->s12, s18->s19, s28->s29, s29->s28 (1000/1000 exact filename match verified; "
            "s1, s7, s16, s17 match identically). This also implies R4 metadata-only splits indexed "
            "alignments.zip labels rather than media speaker IDs; historical R4 preserved unmodified."
        ),
        "speaker_disjoint_fit_dev_eval": True,
        "total_unique_pilot_recordings": len(pilot_recs),
        "all_624_media_verified_on_disk": True,
        "private_manifest_path": out_path,
        "fit": fit_res,
        "dev": dev_res,
    }
    rcpt_path = os.path.join(R, "A3_11B0_PILOT_BLOCKS_V2_RECEIPT.json")
    with open(rcpt_path, "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"FIT: {fit_res['n_blocks']} blocks / {fit_res['n_unique_recordings']} recs / max_dev={fit_res['max_abs_dev_exact']} ({fit_res['max_abs_dev_float']:.5f}) pass03={fit_res['passes_03_exact']}")
    print(f"DEV: {dev_res['n_blocks']} blocks / {dev_res['n_unique_recordings']} recs / max_dev={dev_res['max_abs_dev_exact']} ({dev_res['max_abs_dev_float']:.5f}) pass03={dev_res['passes_03_exact']}")
    print(f"Wrote {rcpt_path} (status={receipt['status']})")


if __name__ == "__main__":
    main()
