# Native recording inspection — MM-2A.2

**Status: NOT PERFORMED / BLOCKED.** No EEG or fMRI signal payload was downloaded, opened, extracted, or read. No participant/run was selected.

The repository-level permission conflict in [MM_2A_ACQUISITION_DECISION.md](MM_2A_ACQUISITION_DECISION.md) required stopping before signal access. Accordingly every recording-level property below remains unknown from this session:

| Required check | Result |
|---|---|
| EEG file readability, shape, actual channel names/order | NOT INSPECTED |
| EEG physical units, sampling and contiguous duration | NOT INSPECTED |
| EEG missing intervals, markers and artifact provenance | NOT INSPECTED |
| fMRI actual format, shape, volume count and TR header | NOT INSPECTED |
| CIFTI axes, grayordinate order and cortical/subcortical coverage | NOT INSPECTED |
| Spatial affine/template, atlas compatibility and confounds | NOT INSPECTED |
| Matched interval, scanner triggers, offsets and clock drift | NOT INSPECTED |
| Existing lag correction in released arrays | NOT INSPECTED |
| Finite values, constant/corrupt channels and eligible windows | NOT INSPECTED |

No shape compatibility, input compatibility, temporal-support count, or native model result is claimed. Do not infer any item from source paper figures or filenames.
