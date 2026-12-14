# MM-2B native-inference proposal — blocked pending MM-2A review

**Proposal only; no data or weights acquired and no model inference run.** This task did not authorize MM-2B. A future authorization must separately cover checkpoint metadata/acquisition, isolated execution environment, and a bounded CPU/GPU forward test.

## Candidate independent pair

| Role | Candidate | Source revision | Proposed status |
|---|---|---|---|
| EEG | CBraMod; LaBraM as an alternative | CBraMod `b9e961003214326972c567eff390e75b0287e32a`; LaBraM `c431221e6cfd23dbfa9950e0180682fb322b0548` | Conditional; requires verified channel, unit, continuity and sampling contract from the selected run. |
| fMRI | Brain-JEPA | `b1dfa93eb331d1e70476446b06fc8a1ac3c92345` | Preferred conditional anchor; requires verified 450 Tian-S3/Schaefer extraction, coordinates/order, normalization, checkpoint identity/license and timing. |
| Alternative fMRI | BrainLM | `eded39c86c27e03f5ead1d6a14311e92d1305e5e` | Defer; AAL-424 extraction and physical-time sampling mismatch make it a poor drop-in substitute. |

The first technically minimal smoke, if MM-2A yields the expected products and MM-2B is separately approved, is one short valid CBraMod EEG input and one Brain-JEPA fMRI 450x160 context derived from the *same verified run interval*. This verifies source/checkpoint/input behavior only; it does not compute cross-modal similarity, select lag, train or establish a benchmark. If Brain-JEPA cannot be supplied with source-valid coordinates/normalization without substantial unreviewed conversion, stop and return to research review.

## Checkpoint and resource identity remain unresolved

No Brain-JEPA checkpoint SHA, exact file, file size, cryptographic hash, license, or direct provider integrity metadata was established in this task. Its official README points to an external download; this is not enough to authorize or pin a checkpoint. CBraMod/LaBraM checkpoint identity, terms, actual loaded state, compatible environment and current cache identity must also be revalidated before a future run. Do not use repository history/checkpoint labels as proof of exact model state.

No credible GPU-memory/runtime estimate can yet be given: selected data headers, exact checkpoint variants, model processor and native input/output path are unverified. The initial proposal should request one single-GPU test with a strict <=0.25 aggregate A6000 GPU-hour cap and no Slurm, but revise/approve that cap only after checkpoint sizes and model contracts are verified. GPU budget in the current MM-2R task is zero.

## Preflight sequence required after an MM-2A.2 approval

The actual NATVIEW transfer was not run. After written approval, policy amendment and a fresh receipt, use the owner-only allowlist and approved data-transfer host:

```bash
set -euo pipefail
test "$(hostname -f)" = "$APPROVED_TRANSFER_HOST"
test -r "$PRIVATE_SELECTED_CSV"
test -w "$APPROVED_DESTINATION"
aws --version
sha256sum "$PRIVATE_SELECTED_CSV"
bash "$PINNED_NATVIEW_DOWNLOADER" -i "$PRIVATE_SELECTED_CSV" -o "$APPROVED_DESTINATION"
python3 "$PRIVATE_VERIFY_SCRIPT" --manifest "$PRIVATE_ALLOWLIST" --root "$APPROVED_DESTINATION" --require-exact-files --verify-bytes --write-local-sha256
```

All paths and the selected CSV remain private. The dataset downloader must retain TLS verification. Stop if `aws` or the official tool is unavailable; do not install it on the gateway or substitute a recursive download. The verification script must be independently reviewed before use; the placeholder above is not an implemented utility.

After data inspection, separately approved MM-2B may then:

1. Verify source/checkpoint revisions, file identity, licenses, required dependencies and exact native preprocessing against official upstream code.
2. Create/use an isolated model-specific environment on an approved compute host, without credentials or unrelated sensitive mounts.
3. Run fail-closed checks for physical units, sample rate, channel/ROI order, coordinates, context, normalization, recording time and checkpoint-loaded tensor identity.
4. Execute one input per modality and verify finite output, expected output semantics/shape, nonzero variance, peak GPU memory and runtime.
5. Independently reproduce the preprocessing and outputs on the same authorized samples within predeclared tolerances.
6. Stop after the two single-input forward checks. No embedding similarity/retrieval, lag search, training, second participant, extra dataset or locked data.

## Main scientific limitation

The 600-second NATVIEW Inscapes run yields at most one nonoverlapping full 160-frame Brain-JEPA context at 2.1 seconds/TR. MM-2B can test one forward input but cannot qualify a multi-candidate full-context retrieval diagnostic. A later research decision must either find a scientifically valid longer-context/multiple-run evaluation with appropriate dependence handling or select a different qualified dataset/model. Do not manufacture context by concatenating separate runs or by shortening/padding the pretrained input without an approved model adaptation study.
