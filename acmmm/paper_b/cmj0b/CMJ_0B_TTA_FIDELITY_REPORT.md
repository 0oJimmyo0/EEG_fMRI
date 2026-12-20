# CMJ-0B Conventional TTA Fidelity and Timing Report

## Implementation scope

Only **Source-Only**, **BN-Adapt** (stateless target-block BN statistics, no optimizer), and **Tent-PU** (controlled pre-update Tent variant, BN1d affine only) are implemented in `acmmm/paper_b/cmj0b/tta.py` and `stream_engine.py`. No CM-JEPA-TTA, SIGReg adaptation, SAR, EATA, READ or ATTA code exists in CMJ-0B.

- **Geometry/architecture:** `CMJ0BModel` exact 727,173 parameters; separate EEG/EOG/EMG/ECG encoders; no stochastic/dropout layers; BN1d affine-only adaptation.
- **Labels:** adaptation/evaluation stream functions accept only signal blocks and model/optimizer state; no labels enter adaptation. Reset/reload of source model and optimizer occurs at every subject/regime boundary.
- **Block-online semantics:** fixed blocks of 16 completed epochs; final partial blocks retained; current-block BN statistics used for every block (no prior-block reuse); singleton partial blocks validated with `B×L>1` at every BN1d layer. 16 epochs correspond to 8 minutes observed data; no strict epoch-online causality claimed.

## Pinned Tent parity and BN1d compatibility

Pinned official reference: `DequanWang/tent` commit `e9e926a668d85244c66a6d5c006efbd2b82e83e8`, persistent private `tent.py` SHA-256 `d854e1f65f741aa1632dfb55420ca1bcf5405c978bef890e45caad04980514c8`. Synthetic deterministic CPU fixtures compare official Tent (BatchNorm2d) against BN1d-compatible production implementation using paired mathematically equivalent models/initial weights (`test_cmj0b_tta.py`, **4/4 pass**; private numeric receipt `.../paper-b/cmj0b/receipts/tta_parity_fixtures_v1.json`; production fixture `tta_production_fixture_v1.npz`):

| Check | Steps K=1 | Steps K=3 | Requirement |
|---|---:|---:|---|
| Official BN2d vs production BN1d output max abs diff | **0.0** | **0.0** | `<1e-6` |
| Paired model-state max abs diff after updates | **0.0** | **0.0** | `<1e-6` |
| Official episodic reset output max abs diff | **0.0** | **0.0** | `<1e-6` |
| Tent-PU scored logits vs first-forward logits | **0.0** | **0.0** | `<1e-6` |
| Tent-PU final params vs official final params | **0.0** | **0.0** | `<1e-6` |
| Tent-PU scored logits vs official returned logits | **0.0** | **0.0395235** | K=1 equal; K=3 differs as documented |
| Official returned logits vs first-forward logits | **0.0** | **0.0395235** | Official returns last-step pre-update forward for K>1 |

- **Tent-PU timing semantics:** for each block, score detached logits from the **first** forward before any current-block optimizer update; then perform K entropy-minimization updates on that block (first update reuses the scored forward's loss; subsequent updates recompute forward/loss at updated affine parameters). Updated BN1d affine parameters and Adam optimizer state carry across blocks within a subject; model/optimizer reset to source at every subject/regime boundary. For K=1 Tent-PU equals official Tent; for K=3 it intentionally differs from official final-forward return behavior and this difference is explicitly verified/documentation-required.
- **BN-Adapt semantics:** frozen source parameters, no optimizer; each block's BN1d layers use current-block batch statistics only (`track_running_stats=False`, no running stats); output/state invariance and singleton block `B×L>1` verified.
- **Official reset behavior:** official Tent (`episodic=True`) resets model+optimizer before each forward; production evaluation constructs fresh source model/optimizer per subject/regime for all methods, matching source reset semantics exactly.

## Adaptation workload profile (before full validation/dev execution)

One real validation subject (`SN008`), 20 blocks of 16 epochs on A6000:
- per-block active time: Source-Only `0.01326 s`, BN-Adapt `0.00656 s`, Tent-PU K=1 `0.03951 s`, Tent-PU K=3 `0.03166 s`;
- full validation set 18,242 epochs = 1,147 blocks; dev_test 18,287 epochs = 1,151 blocks;
- estimated validation tuning worst-case `≈0.408 GPU-hours`, dev evaluation worst-case `≈0.569 GPU-hours` (excluding HDF5 load/model-construction; conservative near `0.7 GPU-h` total), comfortably inside 6.0 GPU-hour cap. Profiling job receipt private `.../paper-b/cmj0b/receipts/profile_adaptation_v1.json`.

## Streams/corruption verification

`test_cmj0b_stream.py` passed **3/3**: deterministic per-subject shuffle permutation/blocks preserving original epoch identity; paired persistent dropout/noise operators with exact SHA-256 seed laws and clipping `[-20,20]`; engine prediction identity mapping and singleton-block finiteness for static/Tent-PU methods. Dev test scoring only after config/checkpoint freeze (`CMJ_0B_EVAL_CONFIG_FROZEN.json`).
