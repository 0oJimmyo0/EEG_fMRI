# ICME-R8 MULTI-CLARID Timing and Reference Recovery (existing R2A pilots only)

## Timing / dummy-volume ambiguity

- Metadata searched: 45 local raw metadata/sidecar/text files; search terms ['dummy', 'discard', 'steady state', 'steady-state', 'equilibration', 'scanner trigger', 'discard volumes']; dummy-specific hits: {} (documentation silent).

- All three pilots have 300 Scanner triggers and 300 BOLD volumes, exact 2.0 s / 1000-sample step, first trigger sample 1 (0-based 0) and last onset 598 s. This is **count consistency**, not proof of whether unlogged dummy volumes were discarded before the first trigger. SliceTiming is present (37 slices). Physical synchronization remains UNRESOLVED.

## Prospective common-average reference

- Synthetic fixtures: shared additive reference removed max abs error 1.110e-15; projector rank 11 (C−1); output channel mean max abs 1.110e-15 (zero tolerance 1e-12). Non-uniform per-channel reference residual 3.338 (not removed); mixed non-scalp contamination leak 1.102.

- Real pilots: CAR applied prospectively to 63 scalp channels excluding 9 non-scalp channels; all finite, zero flatline channels, max channel mean after CAR ~1e-15; standard 19 all present. Physical original reference metadata remains `Unknown`; CAR defines a new known mean-scalp reference track and cannot claim to recover the original physical reference or fix unequal per-channel reference effects. **Qualified as prospective separate track only; dummy timing remains BLOCKED.**

## Author-preprocessed EEG track

- Documented: Brain Vision Recorder, BrainVision Analyzer 2.3 MR-artifact correction, 0.3–125 Hz bandpass, downsampling to 500 Hz, subsequent CWL correction; exact artifact/filter parameters/order unavailable. Qualified only as a separate declared author-preprocessed track with residual-artifact limitations; original R2A decisions preserved.

