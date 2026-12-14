# MM-2A asset verification

**Status: NO DATA ASSETS ACQUIRED.** Public listing metadata only; checked 2026-12-13.

| Asset/source | Public listing evidence | Local payload | Integrity status |
|---|---|---|---|
| CineBrain preprocessed EEG archive | HF provider tree lists 11,952,926,720 bytes for an example participant path pattern. | None | Provider LFS object metadata is available; no object was downloaded, and participant-specific identifiers/OIDs are intentionally omitted from Git. |
| CineBrain preprocessed fMRI archive | HF provider tree lists 4,119,562,240 bytes for an example participant path pattern. | None | Same limitation. |
| CineBrain raw fMRI archive | HF provider tree lists 20,691,783,680 bytes. | None | Excluded from proposed minimum; EEG+raw fMRI would exceed 20 GB. |
| CineBrain CIFTI release | ModelScope listing is advertised. | None | Exact files, revision, byte counts, integrity metadata and license not verified. |
| NATVIEW/NEMAR | Public catalog permits filtering; reported full NEMAR release is 274,868,366,536 bytes. | None | License field null; per-run identity/size and paired availability not verified. |

No neural data or checkpoint bytes were transferred, so actual downloaded bytes and local hashes are zero/nonexistent. No project storage quota was obtained: filesystem-wide free capacity is not a project quota. No data extraction or archive listing occurred.

The CineBrain 16,072,488,960-byte figure is a sum of provider-listed compressed archive sizes, not an extracted-size estimate and not a run-level allowlist. It must not be used as authorization to fetch participant archives while the scope conflict remains.
