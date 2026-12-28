# A3-9D Versioned Erratum: Historical “All FUSE2 Secondary Epoch 2” Wording
**Date:** 2026-12-28  
**Status:** Versioned correction; historical files remain byte-identical and are superseded only for this wording.  
**Scope:** A3-9C/A3-9C-D historical secondary-selection statements.
## Correction
- Historical A3-9C/A3-9C-D text stated that FUSE2 secondary selection chose epoch 2 “for all” FUSE2 runs / “all q/design cells.” The exact saved A3-9C run metadata show: **59 of 70** FUSE2 E runs with secondary selection chose epoch 2; the primary design chose epoch 2 in **35/35** runs, while the sensitivity `xx_slot_sentence` design chose epoch 2 in **24/35** runs.
- Non-epoch-2 runs (`11/70`): seed 42 chose epoch 1 in `6` q cells (`0.1, 0.25, 0.5, 0.75, 0.9, 1.0`); seed 3407 chose epoch 3 in `5` q cells (`0.25, 0.5, 0.75, 0.9, 1.0`). All are sensitivity-design FUSE2 E runs. The 10 FUSE2 S speaker-control runs have no secondary selection and are excluded from the 70 denominator.
- This correction does not change any A3-9C or A3-9C-D numeric result, checkpoint hash, or replay parity: A3-9C-D checked secondary parity at each run’s saved `secondary.selected_epoch`, with exact `0.0` state/logit/history differences for all 10 E secondary comparisons. Historical A3-9C/A3-9C-D artifacts are preserved unchanged; this erratum is the versioned correction required for future citation.
## Non-epoch-2 detail
| Design | Target | q | Seed | Selected epoch | Selected source_select NLL |
|---|---|---:|---:|---:|---:|
| xx_slot_sentence | E | 0.1 | 42 | 1 | 0.667516 |
| xx_slot_sentence | E | 0.25 | 3407 | 3 | 0.655041 |
| xx_slot_sentence | E | 0.25 | 42 | 1 | 0.668366 |
| xx_slot_sentence | E | 0.5 | 3407 | 3 | 0.656845 |
| xx_slot_sentence | E | 0.5 | 42 | 1 | 0.667730 |
| xx_slot_sentence | E | 0.75 | 3407 | 3 | 0.655484 |
| xx_slot_sentence | E | 0.75 | 42 | 1 | 0.667373 |
| xx_slot_sentence | E | 0.9 | 3407 | 3 | 0.655750 |
| xx_slot_sentence | E | 0.9 | 42 | 1 | 0.667381 |
| xx_slot_sentence | E | 1.0 | 3407 | 3 | 0.656030 |
| xx_slot_sentence | E | 1.0 | 42 | 1 | 0.667093 |

## Preserved historical files (not modified)
- `acmmm/paper_a/A3_9C_SCIENTIFIC_REPORT.md` SHA-256 `0341703c26887b59bbafe8a3c1a29ea873da71757b5d390cecfbceb3cee0fa65`
- `acmmm/paper_a/A3_9C_CONTROLS_AND_DISCREPANCIES.md` SHA-256 `1a5da31ec8d3f9ad1014e4de08f6762d22fbd1faa07bf316140f0aa42bf91fa8`
- `acmmm/paper_a/A3_9C_FAILURE_LOG.md` SHA-256 `cbfc8302d578514ec0b4b8309bb52f0070c21a19d96af11c561eda6a38c5f9a3`
- `acmmm/paper_a/A3_9C_D_PREFLIGHT_REPORT.md` SHA-256 `9a0bd1ac0f01220b27abd654cd89f3ae38712cf2d2f1b46d2c5b7646539ce605`
- `acmmm/paper_a/A3_9C_D_FROZEN_PROTOCOL.json` SHA-256 `407a71fb4ee60bd4192ad32e5df06b7f36e2980d886dca4a4e8212d46fb91c87`
