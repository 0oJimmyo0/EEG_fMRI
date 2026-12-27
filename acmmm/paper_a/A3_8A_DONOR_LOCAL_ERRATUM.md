# A3-8A Erratum — `donor_local` Verification Weakness Corrected in A3-8B Preflight

**Date:** 2026-12-27  
**Preserved historical artifacts (unmodified):** `A3_8A_RECONSTRUCTION_AND_FEASIBILITY_REPORT.md`, `a3_8a_reconstruct.py`, `receipts/A3_8A_RECONSTRUCTION_FEASIBILITY_RECEIPT.json`.  
**Correction receipt:** `receipts/A3_8B_PREFLIGHT_RECEIPT.json` (`A3_8B_PREFLIGHT_VERIFIED`).

## Finding

In A3-8A `a3_8a_reconstruct.py`, the variable `donor_local` was computed as
`all(cid in role_video_clips or cid in clip_emo ...)`. Because `clip_emo` contained clips from **all** roles, the `or cid in clip_emo` clause was tautological for every cached donor clip and made the local check vacuous. The A3-8A receipt also separately reported `donor_clip_in_same_role_video_set == n_rows` for every role (all rows matched), but this was not enforced as an independent check with clip/speaker/emotion consistency.

## Corrected strict A3-8B preflight check

`a3_8b_preflight.py` independently requires, for **every row of every role**:
- `audio_source_clip_id` is a `video_clip_id` belonging to the **same role**;
- donor clip's `video_speaker_id` matches `audio_speaker_id` and donor context is internally consistent;
- labels: non-ironic `label == original_emotion` and `audio_source_clip_id == video_clip_id`; ironic `label == 6` and `audio_source_clip_id != video_clip_id`;
- `donor_clip` field matches `audio_source_clip_id` for ironic rows and is empty for non-ironic rows;
- all cross-role video clip, audio clip, video speaker and audio speaker overlays are zero;
- cached feature rows align 1:1 and repeated donor audio features are identical.

**Result:** `A3_8B_PREFLIGHT_VERIFIED`; all `4,920` rows pass strict same-role donor membership and label/clip/speaker consistency; cross-role overlaps all `0`; channel/support/feature checks unchanged. The A3-8A **conclusions were unaffected**; only the strength of the earlier `donor_local` verification statement is corrected.
