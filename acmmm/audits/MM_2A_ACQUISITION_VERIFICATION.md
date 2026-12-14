# MM-2A.2 acquisition verification

**Date:** 2026-12-14
**Acquisition status:** PASS for the exact authorized allowlist.
**Overall MM-2A.2 status:** PARTIAL; recording timing and native fMRI input remain unresolved.
**Scope:** one NATVIEW Inscapes development run, 17 explicitly allowlisted objects only.

## Authorization and access

- The repository contains the approved additive ACM MM-only MM-2A.2 exception in `AGENTS.md`; no executable guard was changed. It does not alter ICME, ICML, locked-data, source-fidelity, privacy or cluster protections.
- The researcher confirmed active NITRC/INDI registration and noncommercial academic research use. The researcher previously stated there is no IRB concern. No additional supervisor requirement appears in repository policy; the agent did not make an institutional determination or invent a separate approval gate.
- The original provider's registration/use conditions were respected. No account was created and no agreement was accepted on the researcher's behalf.
- The exact preexisting private allowlist remained the boundary. The evidence-driven expansion principle does not authorize expansion of this run's scope.

## Fresh transfer receipt and technical preflight

Before any GET, a mode-0600 private receipt revalidated the 17-object allowlist against current official S3 HTTPS HEAD responses, including Content-Length, ETag and Last-Modified. All matched the existing manifest. Processed/raw selected CSVs had 8/9 rows and reconciled one-to-one to 17 unique objects; expected total was 129,120,194 bytes. No object body was requested during the HEAD checks.

The transfer ran from an ACCRE gateway to newly created owner-only persistent project storage outside every Git worktree. `curl` and Python were available; AWS CLI was not, and an existing Lmod extension path failed at the site's module error, so no module workaround or installation was attempted. The exact-object public S3 virtual-hosted HTTPS path returned matching metadata. AWS documents the HTTPS virtual-hosted request format and anonymous GET when the object permits public access ([URL format](https://docs.aws.amazon.com/AmazonS3/latest/userguide/VirtualHosting.html), [GetObject permissions](https://docs.aws.amazon.com/AmazonS3/latest/API/API_GetObject.html)). TLS verification remained enabled.

## Transfer and integrity result

- Transferred/acquired: **17 files; 129,120,194 bytes**.
- Exact file set: **PASS**; no unallowlisted file remained in the destination.
- Every file: provider-listed byte length matched; local SHA-256 computed and recorded privately.
- Provider integrity limitation: no independent provider SHA-256 was available. Local SHA-256 establishes local artifact identity only; ETags were not treated as cryptographic hashes.
- The NIfTI remained gzip-compressed; no archive or extraction step occurred. Actual stored payload was 129,120,194 bytes plus filesystem allocation, below the 50 GB limit. Cumulative transfer was far below 20 GB.
- One initial curl call failed before a URL argument was supplied; exit code 2 and zero data bytes. Root cause was the omitted positional URL. The error was preserved privately, corrected, verified with a GET of one allowlisted metadata object (155 bytes), then the exact 17-object transfer passed. That smoke object was counted once in the 129,120,194-byte total.

## Scope accounting

| Check | Result |
|---|---|
| Exact one-run/17-object allowlist | PASS |
| Fresh provider metadata receipt before GET | PASS |
| Destination owner-only and outside Git worktrees | PASS |
| Transfer total and exact paths/lengths | PASS |
| Private local SHA-256 for each file | PASS |
| Archive extraction | None |
| Additional participants, runs, datasets, stimuli, atlases | None |
| Checkpoints | 0 downloaded |
| Preprocessing or model inference | None |
| Training, GPU-hours, Slurm jobs | 0 / 0 / 0 |
| Locked NeuroBOLT data | No access |
| ICME/ICML experiment files/permissions | Unchanged |

The actual recording findings and scientific limitations are in `MM_2A_RECORDING_VERIFICATION.md`. Private allowlist, receipts, object keys, participant identity, absolute storage path and hashes are excluded from this public-safe audit.
