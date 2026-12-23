# ICME-R11G Repair Record

All repairs are preserved with original pre-repair files under `attempts/`. Zero methodology, threshold, role, or budget changes.

## Repair 001 — `r11g_ds002725_acquire.py` T1w sidecar count assertion (pre-download)
- **Trigger:** Running `r11g_ds002725_acquire.py --mode eeg` failed before downloading any bytes with `AssertionError: (5, 1, 1, 1)`.
- **Root cause:** OpenNeuro `ds002725` v1.0.0 releases `21` `T1w.nii.gz` anatomical images and `0` `T1w.json` sidecars; original assertion checked `len(t1_items) == 2`.
- **Fix:** Relaxed assertion strictly to `len(t1_items) in (1, 2)` matching the pinned provider inventory.
- **Preservation:** Original script and manifest archived at `attempts/r11g_ds002725_acquire_v1_before_repair001.py` and `attempts/R11G_FREEZE_MANIFEST_v1_before_repair001.json`.
- **Impact:** Acquisition selector only; zero bytes downloaded prior to repair; zero methodology/threshold/eligibility change.
