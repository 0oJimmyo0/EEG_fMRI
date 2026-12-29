# ICME-R16D Additive Claim Erratum

Corrects phrasing in `pilot/transfer/icme_r16cr/FINAL_R16CR_REPORT.md` (preserved unchanged):

1. **Exact temporal-shift counts (restricted `k=9..111` vs original `k=0`):**
   - `D = DeltaG_F1 - DeltaG_C1` increases in **`6/6`** corrected design-seed runs.
   - Signed `DeltaG_F1` increases in **`4/6`** runs (NOT 6/6).
   - Absolute `|DeltaG_F1|` increases in **`4/6`** runs.
   - `DeltaG_C1` decreases in **`6/6`** runs.
   - Original expected-loss preferred labels persist in **`6/6`** runs; individual-shift preference frequencies remain variable.
2. **Joint three-seed `delta_D = delta_F1 - delta_C1` (descriptive decomposition, not causal):**
   - `delta_D` = `+0.001402`, `delta_F1` = `+0.000154`, `delta_C1` = `-0.001248`.
   - The `~89.0%` signed `C1` contribution is strictly descriptive arithmetic.
3. **Seeded usefulness:** `0/360` beat zero at point estimate and `0/360` pass complete 4-criteria usefulness (historical: `1/90` beats zero at point estimate, `0/90` complete usefulness).
4. **Independent verification scope:** Prior `R16C-R` receipt covered `1,080` allocations, `24` `sklearn` cases, `16` summary cells, and sampled FFT parity. `ICME-R16D` upgrades this to **exhaustive `21,600/21,600` `F1/C1` penalty selection verification** and **`4,680/4,680` participant-level NMSE verification (`max_err = 0.00e+00`)**.
