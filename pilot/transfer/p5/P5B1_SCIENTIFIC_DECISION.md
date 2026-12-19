# P5-B1 — Scientific Decision

Status: **Technical and statistical execution PASS under frozen P5-A protocol/
SAP; frozen decision classification:
`INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED`.** One-shot bounded
internal confirmation on the five locked-test participants/eight scanned
participants held out from discovery training. STOP after P5-B1 and independent
verification; no external validation, rescue, alternate endpoint, additional
locked-test analysis or manuscript-driven model change was executed.

## 1. Primary result (unchanged frozen P5-A endpoint)

Primary condition: B1440 paired-supervision budget, N=3 vs N=9, band power vs
pretrained CBraMod, four discovery training universes, twelve BIBD draws,
full-support temporal placement, Arm A selected-alpha Ridge, participant-macro
ROI-macro common-reference NMSE interaction
`I_confirm = [NMSE_BP(9) − NMSE_PT(9)] − [NMSE_BP(3) − NMSE_PT(3)]` averaged
over four universes and twelve draws on five held-out participants.

| Quantity | Result |
|---|---:|
| Primary interaction `I_confirm` | **-0.02318298013940363** |
| Negative participant count | **5 / 5** |
| Effect-magnitude gate (`I < 0`, `abs(I) >= 0.01`) | **PASS** |
| Consistency gate (all 5 participants negative) | **PASS** |
| Exact sign-flip (32 patterns): one-sided count / p | **1 / 32 = 0.03125 (minimum attainable)** |
| Exact sign-flip: two-sided count / p | **2 / 32 = 0.0625 (minimum attainable)** |
| Participant-cluster bootstrap 95% interval (descriptive, seed 20261221, 10000 resamples) | **[-0.034082572213177544, -0.01190411904147699]** |
| Frozen classification | **INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED** |

Five anonymized participant interactions (anonymous index order):
`[-0.028733385306928705, -0.018228216118594265, -0.0039148364246377465,
-0.04115041988012158, -0.023888042966735856]`; sorted:
`[-0.04115041988012158, -0.028733385306928705, -0.023888042966735856,
-0.018228216118594265, -0.0039148364246377465]`.
These satisfy the frozen P5-A classification rule.

## 2. Supporting/control results (unchanged, cannot rescue/replace primary)

| Arm / budget | Interaction | Negative participants | One-sided / two-sided exact p | Frozen classification |
|---|---:|---:|---:|---|
| Primary Arm A, B1440 | **-0.02318298013940363** | 5/5 | 0.03125 / 0.0625 | INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED |
| Supporting Arm A, B720 | -0.050119370154905196 | 4/5 | 0.0625 / 0.125 | DIRECTIONAL_UNDERPOWERED_OR_DESCRIPTIVE |
| C-fixed rho=0.01, B1440 | -0.12887721719797268 | 5/5 | 0.03125 / 0.0625 | INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED |
| C-fixed rho=0.01, B720 | -0.08016929150074018 | 5/5 | 0.03125 / 0.0625 | INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED |

Absolute N3→N9 NMSE benefits in primary Arm A B1440: band power
`0.031631139728606025`, pretrained CBraMod `0.008448159589202397`. Primary
condition common-reference NMSE means: BP_N3 `0.9872375922415028`, BP_N9
`0.9556064525128967`, PT_N3 `0.9547137435883435`, PT_N9 `0.9462655839991412`.
All prespecified secondary metrics, bootstrap/descriptives, per-universe/draw
values, rankings/reversals and achieved alpha/df are reported in
[P5B1_RESULTS.md](P5B1_RESULTS.md) and [P5B1_RESULTS.json](P5B1_RESULTS.json).
Independent read-only verification reproduced all reported values with 0
errors; see
[P5B1_INDEPENDENT_VERIFICATION_REPORT.md](P5B1_INDEPENDENT_VERIFICATION_REPORT.md).

## 3. Interpretation and limitations

- This meets the **frozen bounded internal-confirmation classification** for
  the prespecified primary interaction: at fixed B1440, moving from more
  participants (N=9, fewer frames/participant) to fewer participants with more
  frames each (N=3) is associated with a larger relative NMSE disadvantage for
  conventional band-power Ridge than for frozen pretrained CBraMod Ridge; the
  interaction is negative in all five held-out participants and survives the
  frozen exact sign-flip gate. Both representations improve from N=3 to N=9 on
  average; pretrained CBraMod has lower average NMSE in both allocation
  regimes, with a smaller N=3 penalty.
- **Not an independent external cohort:** the five held-out participants/eight
  scans are from the same NeuroBOLT release/cohort as discovery and were
  exposed by this one-shot evaluation. These results do not establish external
  generalization, transportability or replication in another cohort.
- **Not adequate-power evidence:** n=5; exact one-sided sign-flip minimum
  attainable p=0.03125, two-sided minimum p=0.0625; participant-cluster
  bootstrap has at most 126 distinct multisets and is descriptive only; the
  exact sign-flip null assumes symmetric participant interaction distribution
  around zero (not guaranteed by design). No adequate-power claim is made.
- **Not causal pretraining-specific advantage:** the comparison is frozen
  representation-dependent prediction utility under the approved readout/
  allocation design; it does not isolate a causal pretraining mechanism or
  prove supervision-budget causality beyond the frozen conditional interaction.
- Supporting B720 Arm A is directional/underpowered (4/5 negative, exact
  p=0.0625 one-sided), while fixed-complexity controls are also negative under
  their frozen rule; controls are reported separately and cannot replace or
  rescue the primary condition. No post-outcome threshold, endpoint, feature,
  model or hypothesis changes were made.
- P4-S0 NO-GO and ACM MM project isolation remain preserved; no external
  dataset acquisition/validation or ACM MM modification occurred.

## 4. Stop

STOP after P5-B1 and independent verification. Do not launch external
validation, rescue experiments, additional locked-test analyses, or
manuscript-driven model changes; any future work requires separate explicit
authorization and must respect the recorded exposed status of this locked-test
partition.
