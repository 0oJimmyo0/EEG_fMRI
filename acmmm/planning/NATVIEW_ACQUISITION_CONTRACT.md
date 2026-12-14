# Proposed NATVIEW first-recording acquisition contract

**Status: proposal only; no signal data or headers accessed.** NATVIEW is the preferred first *technical feasibility candidate*, not the final primary paper dataset. CineBrain remains a major subsequent candidate. Selection here is metadata-based and not based on model scores.

## Provider, rights, and source identity

- Official [NATVIEW portal](https://fcon_1000.projects.nitrc.org/indi/retro/nat_view.html) and [per-subject download index](https://fcon_1000.projects.nitrc.org/indi/retro/NAT_VIEW/nat_view_links.html).
- Official [download instructions](https://fcon_1000.projects.nitrc.org/indi/retro/NAT_VIEW/Instructions_Download_Neuroimaging_EEGFMRI_NATVIEW.pdf) explain row-filtered `raw_file_list.csv` / `processed_file_list.csv` acquisition from the public S3 bucket without AWS keys.
- Official preprocessing source: `NathanKlineInstitute/NATVIEW_EEGFMRI`, pinned source revision `a7ac63d526e13817e1031e8a910cc58b46a18ae7`.
- Dataset page says de-identified data/code are shared under CC BY 4.0 and that the 22 participants consented to open-science sharing. The central FCP/INDI page separately requires NITRC registration and describes unrestricted use for noncommercial purposes. These statements support academic noncommercial research after required registration; they do not establish unrestricted redistribution or settle commercial reuse. No dataset-specific signed DUA was found in the reviewed pages. Obtain/confirm NITRC registration and institutional research-use basis before transfer. The official repository's code license is CC BY-SA 4.0, distinct from the dataset page's data statement. Do not redistribute the naturalistic video archive: stimulus rights are separate, and `video.tar.gz` is not required.

## Deterministic candidate rule

Use the first lexicographic provider participant/session entry whose official public file manifests contain a complete `ses-01`, `task-inscapes`, 600-second naturalistic run with (a) processed continuous EEG `.set` and JSON/channel/event sidecars, (b) corresponding preprocessed MNI152 3-mm fMRI volume and BOLD JSON, and (c) raw EEG and fMRI scanner-trigger/physiology recording sidecars. This deterministic metadata rule was fixed without signal/header access or downstream scores. Treat this participant as a **technical-development participant**; it cannot later be described as entirely untouched confirmation. Do not finalize later cohort splits here.

The selected participant identifier and exact object keys reside only in the owner-only private manifest outside the Git worktree. Public files use `{subject}` placeholders.

## Allowlisted product classes and byte totals

Exact HTTP `HEAD` metadata were queried against official S3 objects; no object bodies were requested. Provider object sizes and ETags/Last-Modified values are retained in the private manifest. ETags are opaque provider identifiers and are not assumed to be cryptographic checksums.

| Product class / example path under `s3://fcp-indi/data/Projects/NATVIEW_EEGFMRI/` | Count | Bytes | Purpose |
|---|---:|---:|---|
| `preproc_data/{subject}/ses-01/eeg/{subject}_ses-01_task-inscapes_eeg.set` | 1 | 41,484,056 | Processed continuous EEG candidate |
| Matching EEG JSON, channels TSV, events TSV | 3 | 70,297 | Sampling/provenance/channel/event metadata |
| `preproc_data/{subject}/ses-01/func/{subject}_ses-01_task-inscapes_bold/func_preproc/func_pp_nofilt_sm0.mni152.3mm.nii.gz` | 1 | 86,591,107 | Preprocessed volumetric BOLD candidate |
| Matching BOLD JSON | 1 | 1,910 | BOLD acquisition/processing metadata |
| Raw EEG and fMRI `recording-trigger_physio.json` and `.tsv.gz` pairs | 4 | 5,278 | Scanner/physiology timing sidecars |
| **Core allowlist total** | **10** | **128,150,648** | Minimum currently listed EEG–fMRI pair and timing files |
| Optional electrodes TSV/JSON, event/channel JSON, scans TSV, nuisance `func_mcdt.1D`, Schaefer-400 time-series TSV | 7 | 969,546 | QC, nuisance and optional comparison information |
| **Full proposed allowlist including optional QC** | **17** | **129,120,194** | Still far below the 20 GB transfer cap |

These are provider-listed bytes, not transferred bytes. The payload products are individual BIDS-style files rather than whole-subject TAR archives; the provider guide supports row-filtering its CSV manifest, so unrelated runs need not be fetched. Expected staged storage is approximately the same byte total because the `.nii.gz` remains compressed. Add a documented 2x staging margin: under 259 MB, not including filesystem allocation overhead. No anatomical scan, other run, raw EEG/BOLD payload, stimulus video, atlas download or model checkpoint is included. The optional Schaefer-400 TSV is not Brain-JEPA's required 450-region representation.

## Transfer and integrity sequence after approval

Run only after the amendment is active, the exact private allowlist has a fresh receipt, the destination quota is confirmed, and an approved data-transfer host is identified. The currently inspected `gw01.vm.accre.vu` is not verified as an approved data-transfer node; `aws` is not installed there. The provider documents the official row-filtered bash downloader and AWS CLI, with no credentials required for the public bucket. Use it only over verified TLS; do **not** use the guide's optional `--no-verify-ssl` workaround.

The private owner-only folder now contains exact processed/raw selected CSVs with 8 and 9 rows respectively (17 files total), derived by exact string membership from the official CSV manifests and checked one-to-one against the private JSON allowlist. The official standalone `NAT_VIEW_download_links.sh` was inspected from the provider URL; its SHA-256 at review is `1d9974714c9c744df56fb6ba0c2da2e0702ab6c7f78c5ba47178e3042bef1975`. It invokes `aws s3 cp --no-sign-request` per CSV row, retains participant-relative output paths, does not verify hashes, and only comments the TLS-disabling flag as an optional firewall workaround. Never enable that flag. Its current SHA is a pinned source identity for review, not a guarantee the provider will keep the same file; recheck immediately before use.

After all approvals, use these commands **only on a confirmed approved transfer host**; the private environment variables/files are intentionally not printed here:

```bash
set -euo pipefail
test "$(hostname -f)" = "$APPROVED_TRANSFER_HOST"
command -v aws
aws --version
test -r "$PRIVATE_ALLOWLIST"
test -r "$PRIVATE_PROCESSED_CSV"
test -r "$PRIVATE_RAW_CSV"
mkdir -p "$PRIVATE_LOG" "$APPROVED_DESTINATION"
test -w "$APPROVED_DESTINATION"
quota -s
sha256sum "$PRIVATE_PROCESSED_CSV" "$PRIVATE_RAW_CSV"
curl --fail --location --proto '=https' --tlsv1.2 \
  https://fcon_1000.projects.nitrc.org/indi/retro/NAT_VIEW/NAT_VIEW_download_links.sh \
  --output "$PRIVATE_DOWNLOADER"
printf '%s  %s\n' "$APPROVED_DOWNLOADER_SHA256" "$PRIVATE_DOWNLOADER" | sha256sum --check
bash "$PRIVATE_DOWNLOADER" -i "$PRIVATE_PROCESSED_CSV" -o "$APPROVED_DESTINATION/processed" >"$PRIVATE_LOG/processed.log" 2>&1
bash "$PRIVATE_DOWNLOADER" -i "$PRIVATE_RAW_CSV" -o "$APPROVED_DESTINATION/raw" >"$PRIVATE_LOG/raw.log" 2>&1
python3 - "$PRIVATE_ALLOWLIST" "$APPROVED_DESTINATION" <<'PY' >"$PRIVATE_LOG/verify.log" 2>&1
import hashlib, json, pathlib, subprocess, sys
manifest = json.load(open(sys.argv[1]))
root = pathlib.Path(sys.argv[2])
expected = set()
total = 0
for index, item in enumerate(manifest["objects"], 1):
    uri = item["s3_uri"]
    group = "processed" if "/preproc_data/" in uri else "raw"
    rel = subprocess.check_output(
        ["bash", "-c", 'filepath="$1"; printf "%s" "${filepath#*/*/*/*/*/*/*/}"', "_", uri],
        text=True,
    )
    path = root / group / rel
    expected.add(path.resolve())
    if not path.is_file() or path.stat().st_size != int(item["bytes"]):
        raise SystemExit("missing or byte-count mismatch")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    total += path.stat().st_size
    # Keep per-file path/hash evidence in this private log only.
    print(index, digest)
actual = {p.resolve() for category in ("processed", "raw") for p in (root / category).rglob("*") if p.is_file()}
if actual != expected or total != int(manifest["including_optional_total_bytes"]):
    raise SystemExit("allowlist set or aggregate byte total mismatch")
print("PASS", len(expected), total)
PY
```

Before those invocations, an independently reviewed validation step must assert CSV rows match the authorized JSON keys exactly, 8 processed + 9 raw = 17, and the private manifest totals 129,120,194 bytes; the provider downloader itself does not enforce this. Logs and destinations remain private because the official script prints participant-relative paths. After transfer, a fresh independent checker must verify exact expected relative paths, every byte count against recorded HEAD `Content-Length`, total bytes, and local SHA-256, then save evidence outside Git. Because the provider supplied no independent cryptographic checksum in the inspected listing, local SHA-256 establishes later local identity only.

The present host fails the `aws` prerequisite, is not confirmed as an approved transfer host, and has no confirmed user/project quota. Do not run the commands here or install AWS CLI in this task. The exact selected CSVs are prepared privately so a future approved task need not repeat the dataset selection.

This is a command proposal, not an execution instruction. `aws`, user/project quota, approved transfer-node status, and current user registration remain unresolved.

## Inspection boundary and stop conditions

After a fresh approved receipt, inspect only this participant's matched Inscapes run on CPU. Verify actual EEG continuity/channel/units/provenance, fMRI spatial/time axes/TR, scanner markers and run boundaries, released lag conventions, and valid native-model temporal support. Stop if the provider manifest changed, any file is absent/ambiguous, counts exceed the cap, registration/terms are unresolved, file size/hash cannot be checked, the products are not matched, extraction exceeds storage, or the host/storage is not approved. Do not inspect other runs or participants, infer a physiological lag by optimizing similarity, download weights, or run forward inference.

## NATVIEW versus CineBrain

NATVIEW is preferred for this technical acquisition because its original provider provides row-selectable individual objects and exact public metadata sizes; the 17-object proposed manifest is about 129 MB. CineBrain's previously qualified participant-level EEG+fMRI TAR pair is about 16.07 GB under the same 20 GB payload cap, but a documented run-level extraction path and CIFTI axes/license remain unresolved. This does not make NATVIEW the final paper dataset: Brain-JEPA's exact ROI extraction, NATVIEW derivative continuity/timing, and the independent participant count all remain feasibility issues. CineBrain remains a major candidate for later multimedia experiments after its own access and spatial products pass review.
