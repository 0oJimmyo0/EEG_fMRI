# MM-2A.2 acquisition verification — stopped before signal transfer

**Date:** 2026-12-14

**Status:** BLOCKED / NOT RUN. The repository scope amendment is active, but external access conditions and the fresh transfer receipt are not yet verified. No signal payload or header was accessed.

## Authorization and policy

- The researcher approved the narrow scope in the prior authorization; the repository owner explicitly approved it in the current authorization.
- The approved additive exception is recorded in root `AGENTS.md`. `pilot/BASELINE_FIDELITY_GATE.md` and `pilot/SELF_AUDIT_PROTOCOL.md` now clarify that the exception applies only to ACM MM MM-2A.2. No executable guard changed.
- Repository policy does not require a separate supervisor sign-off. The researcher stated there is no IRB concern. Vanderbilt's public guidance describes an HRPP/IRB process for determining non-human-subjects status and says exempt human-subjects research is reviewed unless determined not to be human-subjects research. It does not let this agent determine whether a formal record applies to this project. No additional institutional approval requirement is presumed here; the researcher's statement is recorded, and applicable institutional policy remains the researcher's responsibility.
- The original NATVIEW portal says users with INDI datasets must register through the 1000 Functional Connectomes Project on NITRC for access. A public S3 endpoint does not substitute for that registration. Registration status is not available in the repository or shell; no account was created and no agreement accepted.

## Technical preflight

| Requirement | Evidence | Status |
|---|---|---|
| Exact existing allowlist | Private mode-700 directory; 17 objects, 129,120,194 expected bytes; private JSON mode 600; selected CSVs mode 600 and contain 7/8 data rows (8/9 lines including headers) | VERIFIED metadata only; provider metadata must be rechecked in fresh receipt |
| Approved dataset/run scope | Existing deterministic candidate record specifies one development participant, one matched 600-second Inscapes run; no participant identity copied here | VERIFIED as an existing metadata selection; no signal correspondence yet |
| Researcher and repository-owner approval | Written in current task sequence | VERIFIED for repository scope |
| Additional supervisor approval | No such additional approval role is specified by current repository policy | NOT REQUIRED by repository policy; institutional PI/HRPP roles remain case-specific |
| NITRC/INDI registration and use basis | Original INDI page requires registration for dataset access and states noncommercial use after registration | UNVERIFIED for this researcher; BLOCKS signal transfer |
| Institutional HRPP/IRB applicability | Researcher states there is no IRB concern; official Vanderbilt guidance describes determinations if applicable | Researcher confirmation recorded; no separate approval presumed or independently adjudicated |
| Host and external network | Current ACCRE gateway; ACCRE documentation describes gateway Internet connectivity; current HTTPS HEAD to public NATVIEW page returned HTTP 200 | VERIFIED for public metadata access. No data body requested |
| Destination and quota | Existing project directory is writable under group PanFS `/data`; `accre_storage` reports group usage/quota/limit 24.0/25.5/25.9 TiB (last report 2026-12-13) | VERIFIED for technical capacity; use a dedicated owner-only child directory after external gates |
| Transfer utility | `curl` and `wget` installed. `aws` absent on PATH. `module spider aws` lists an extension through `r-bundle-bioconductor`; loading that bundle failed at site module `check_vm` error | Official downloader not currently executable. Exact-object HTTPS fallback not verified; no install or workaround attempted |
| Fresh hash-closed receipt | Cannot certify access/use, destination-specific plan, or fresh provider-object checks until external prerequisites are resolved | NOT ISSUED. No PASS was fabricated |

ACCRE references reviewed: [overview](https://help.accre.vanderbilt.edu/index.php?title=Overview), [cheat sheet](https://help.accre.vanderbilt.edu/index.php?title=ACCRE_Cheat_Sheet), and [/data storage](https://help.accre.vanderbilt.edu/index.php?title=%2Fdata). They describe gateway use, Internet connectivity, `wget`, PanFS `/data`, and `accre_storage`; no separate transfer-node designation was found. The current group-storage headroom is adequate for the existing ~129 MB allowlist and proposed ~259 MB staging margin. Internal hostname and absolute project destination are intentionally omitted from tracked records.

## Scope and data-access accounting

- Files transferred: **0**.
- Signal headers or archive members inspected: **0**.
- Checkpoints downloaded: **0**.
- Preprocessing, inference, alignment, or training: **none**.
- GPU-hours / Slurm jobs: **0 / 0**.
- Locked NeuroBOLT participants accessed: **no**.
- ICME/ICML experiment files or executable guards modified: **no**.

## Exact external action needed

The researcher should confirm active NITRC/INDI registration and noncommercial research use. Do not send credentials. The researcher has stated there is no IRB concern; no additional IRB document is being requested absent an applicable institutional requirement. Once NITRC access is confirmed, rerun the fresh private allowlist/provider-metadata receipt, create the owner-only destination under approved group PanFS storage, and transfer only the 17 allowlisted files. Stop if the official file metadata differ, no compliant HTTPS transfer route is established, or any receipt check fails.

## Source references

- [NATVIEW official dataset portal](https://fcon_1000.projects.nitrc.org/indi/retro/nat_view.html)
- [INDI registration/access statement](https://fcon_1000.projects.nitrc.org/index.html)
- [Vanderbilt HRPP/IRB guidance](https://www.vanderbilt.edu/researchintegrityandcompliance/irb/)
- [Getting started with Vanderbilt IRB submissions](https://www.vanderbilt.edu/researchintegrityandcompliance/irb/getting-started/)
