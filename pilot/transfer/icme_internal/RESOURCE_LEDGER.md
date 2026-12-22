# ICME-R2B-R4 — Resource Ledger

Status: public-safe resource accounting for ICME-R2B-R4 (Tasks E1–E7) only. Failed attempts, superseded runs and independent verification counted; private paths/identifiers/predictions excluded.

## 1. Caps vs measured use

| Resource | Authorized cap | Measured / conservative accounting | Status |
|---|---:|---|---|
| CPU | ≤16 cores, ≤64 CPU-hours cumulative | New private-root runs measured: E4 synthetic final ~18 CPU-s; E4 qualification final 24.2 CPU-s; E4 production attempt 2 437.3 CPU-s; E4 independent replay 416.5 CPU-s; E2 ~32 CPU-s (two runs); E3 ~1 CPU-s; E6 ~3 CPU-s; E7/final verification small; failed attempts: qualification attempt 1 thread-oversubscription ~4230 CPU-s (counted), failed qualification attempt 2 ~22 CPU-s, failed production attempt 1 ~436 CPU-s, other failed pre-analysis attempts small. **Total measured/counted < 2.0 CPU-hours** (conservative session bound <<64 CPU-hours); scripts pinned to 1 BLAS/OpenMP thread except failed attempt 1 | PASS |
| RAM | ≤64 GB | Max RSS E4 production 245588 KB (~0.23 GB); E4 qualification 341012 KB; E4 replay 273732 KB; E2 max ~<1 GB; all <64 GB | PASS |
| Incremental private storage | ≤10,000,000,000 B including temp | New private root current: 1027304126 B apparent (2333 files), including preserved failed-production records; max ~<1.2 GB <<10 GB | PASS |
| Public-safe Git artifacts | Public-safe only | `pilot/transfer/icme_internal/` current ~5025906 B (56 files); no private data/predictions/targets/identifiers in public files | PASS |
| GPU | 0 | 0 GPU-hours | PASS |
| Downloads | 0 | 0 external downloads/data/checkpoints | PASS |
| New feature extraction | 0 | 0; existing verified caches read only | PASS |
| Neural training / checkpoints / containers | 0 | 0 | PASS |
| Shared environment modification | 0 | 0; existing read-only stack only | PASS |

## 2. Event ledger (including failed/repeated attempts)

| Event | Status | Wall (s) | CPU (s) | Max RSS (KB) | Notes |
|---|---|---:|---:|---:|---|
| Task 0 freeze + failed pre-analysis iterations | completed after 3 preserved failed test/freeze attempts | small | small | small | Frozen manifest/config/master/progress/repair record; manifest SHA-256 17184cc7… unchanged |
| E4 synthetic tests final | PASS 49/0 | ~6.4 | ~17.8 | ~<500000 | synthetic fixtures; no real data |
| E4 qualification attempt 1 (failed) | killed: BLAS thread oversubscription | ~1344 | ~4230 | small | preserved privately/counted; no output |
| E4 qualification attempt 2 (failed) | failed check/tolerance/manifest arg bug | ~23.8 | ~22 | small | preserved privately/counted |
| E4 qualification final | PASS 178/0 | 24.4 | 24.2 | 341012 | historical P6-B1 parity + independent sklearn + independent inner selection |
| E4 production attempt 1 (failed serialization) | replay-detected object npz bug; preserved privately | 507.5 | 436.0 | 240784 | public metrics computed in memory unaffected; rerun required |
| E4 production attempt 2 (final) | complete 576 states/1152 arms | 475.2 | 437.3 | 245588 | private predictions stacked arrays; 1027294636 B |
| E4 independent replay | E4_INDEPENDENT_REPLAY_PASS | 420.5 | 416.5 | 273732 | complete 576-state replay; 16739 checks/0 failures |
| E1/E2/E3/E5/E6/E7 consolidations | verified | E1/E3/E6 ~seconds; E2 two runs ~58 s; E5/E7 small | ~<120 CPU-s total | ~<1 GB | public artifacts only for E1/E3/E5/E6/E7; E2 private predictions read; no new fitting except E4 |

## 3. Failed-attempt and preservation notes

- Failed pre-analysis/freeze, synthetic, qualification and production attempts are preserved privately under the task-local private root and counted in `ICME_R2B_R4_REPAIR_RECORD.md`; no methodology, allocation, threshold or tolerance was silently changed. Public allocation manifest SHA-256 remained `17184cc752cac0f672ed276eb2448e1511d8db7371a5ad29a942199331ec8264`.
- Existing private caches/artifacts were read only; no existing caches or historical artifacts were deleted/modified. No private predictions/targets/identifiers/paths were committed.

## 4. Storage/quota snapshot (read-only at ledger generation)

- `accre_storage`: Space				Files | 			Usage	Quota	Limit		Usage	Quota	Limit |  | Home (user):		53.8G	186.3G	232.8G		305459	3000000	3500000	 | Nobackup (user):	32.0K	186.3G	232.8G		1	3000000	3500000	 |  |  | Group storage volume usage (last reported at 2026-12-21 20:43:06): |  | 					Space | 				Usage	Quota	Limit	 |  | group-volume		24.3T	25.5T	25.9T	 |  | Notice: multiple-byte units are presented as IEC 80000-13 standard prefixes | (powers of 1024) rather than SI units (powers of 1000) for consistency with | common linux shell commands. Here 1T = 1TiB = 1024^4 bytes or approximately | 1.0995 Terabytes (SI).
- Group storage headroom remains tight/share; no quota exceeded; quota checked before writing. PanFS shared volume read-only snapshot available in session logs; incremental private usage well under 10 GB.

