# Proposed NATVIEW first-recording acquisition contract

**Status: acquisition and CPU inspection completed under MM-2A.2.** NATVIEW is a technical-development feasibility sample, not the final primary dataset. CineBrain remains a major subsequent candidate. Selection was metadata-based and not based on model scores. Actual results and unresolved limitations are in `MM_2A_RECORDING_VERIFICATION.md`.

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

Run only after NITRC/INDI registration and noncommercial use are confirmed, the exact private allowlist has a fresh receipt, and the destination is prepared. Read-only checks verified the current ACCRE gateway, external HTTPS access, writable group PanFS storage and quota; no separate transfer-node designation was found in ACCRE's documentation. The provider documents the official row-filtered downloader and AWS CLI. AWS CLI is not currently available in the shell, and the site's module error prevents loading its R-bundle extension. `curl` and `wget` are available; exact-object HTTPS fallback still needs a post-registration HEAD-only validation. Use verified TLS; do **not** use the guide's optional `--no-verify-ssl` workaround.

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

## Current ACCRE technical preflight (2026-12-14)

- The current host is an ACCRE gateway. ACCRE's [overview](https://help.accre.vanderbilt.edu/index.php?title=Overview) describes gateways as user-access nodes connected to the external network; its [cheat sheet](https://help.accre.vanderbilt.edu/index.php?title=ACCRE_Cheat_Sheet) lists `wget` for Internet downloads. A current HTTPS metadata request to the official NATVIEW page succeeded from this gateway. No separate transfer-node requirement was found in the reviewed ACCRE documentation.
- The existing project directory is under the approved group PanFS `/data` storage and is writable. `accre_storage` reported group storage usage/quota/limit as 24.0/25.5/25.9 TiB (last reported 2026-12-13), which is about 1.5 TiB below quota and 1.9 TiB below the limit. The proposed <=259 MB staging margin fits the reported headroom. Place future files in a dedicated owner-only child directory, created only after external permissions and the fresh receipt pass.
- `curl` and `wget` are installed. AWS CLI is not on the current PATH. Lmod lists it only as an extension through `r-bundle-bioconductor`; loading that existing bundle failed because the ACCRE `StdEnvACCRE/2023` module references an unavailable `check_vm` function. No software was installed and no module-system workaround was attempted.
- The inspected official provider downloader uses AWS CLI. The provider's individual-download page points to the same public S3 host for participant archives, but the exact-object HTTPS fallback for this private allowlist has not been verified. After NITRC/INDI access is confirmed, validate the exact object URLs with HEAD-only requests and compare current provider sizes/ETags; use the official downloader if its module path is available, otherwise use an independently reviewed per-object `curl`/`wget` command with verified TLS, exact destinations, resumability, byte checks, local SHA-256 and exact-set validation. Do not use a recursive archive route or begin transfer before the external access conditions and fresh receipt pass.

**Acquisition outcome (2026-12-14):** The researcher confirmed active NITRC/INDI registration and noncommercial academic research use. A fresh owner-only receipt verified the exact 17-object allowlist against current official HTTPS HEAD metadata, the approved gateway, writable owner-only persistent project storage, and quota. Direct exact-object HTTPS transfer from the official public S3 virtual-hosted endpoint was validated and used because AWS CLI was unavailable. All 17 objects (129,120,194 bytes) were acquired and each matched its provider-listed length; local SHA-256 values are recorded privately. No provider SHA-256 was available, so local hashes establish local identity only. An initial transfer attempt failed before a URL was passed to curl and transferred zero bytes. The argument error was corrected, verified using one allowlisted metadata object, and the exact acquisition then passed. No other files were acquired.

The researcher also stated there is no IRB concern. No additional supervisory or institutional approval requirement was found in repository policy and none was invented; the agent did not make an institutional determination. The acquisition did not expand beyond the exact existing run allowlist despite the standing policy supporting later evidence-driven expansion.

## Inspection boundary and stop conditions

**Historical MM-2A.2 conclusion, refined by MM-2D:** CPU inspection established a readable EEG set (60 channels, 250 Hz, 639.468 s; boundary annotations) and 4-D fMRI NIfTI (288 volumes, TR 2.1 s). The MNE `event` table had 286 retained `R128` events, but original EEGLAB `urevent` provenance later established 288 events at TR spacing, matching the 288 retained BOLD volumes ordinally; two marker times lie within removed EEG gaps. Run-specific dummy-volume invocation remains uncertain. The physio sidecars remain internally inconsistent. The NIfTI qform/sform codes conflict with the MNI152 label, while pinned CCS source and exact derivative suffix support a standard-space registration path. See `RECORDING_TIMING_CONTRACT.md` and `NATIVE_RECORDING_INSPECTION.md`; no physiological lag, header edit or atlas extraction was performed. The initial one-run transfer approval expired at MM-2A.2 completion; MM-2D is the current completed scope.

## NATVIEW versus CineBrain

NATVIEW is preferred for this technical acquisition because its original provider provides row-selectable individual objects and exact public metadata sizes; the 17-object proposed manifest is about 129 MB. CineBrain's previously qualified participant-level EEG+fMRI TAR pair is about 16.07 GB under the same 20 GB payload cap, but a documented run-level extraction path and CIFTI axes/license remain unresolved. This does not make NATVIEW the final paper dataset: Brain-JEPA's exact ROI extraction, NATVIEW derivative continuity/timing, and the independent participant count all remain feasibility issues. CineBrain remains a major candidate for later multimedia experiments after its own access and spatial products pass review.
