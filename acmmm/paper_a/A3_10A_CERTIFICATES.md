# A3-10A Construction Certificates

**Status:** `A3_10A_CONSTRUCTION_VERIFIED`  
**Protocol:** `9f654fc86f607c81817180b3d7c6d17ea5fdb6a35f102f4706a1bac734636ab8`  
**Receipt:** `receipts/A3_10A_CONSTRUCTION_RECEIPT.json`

## 1. Block/support certificates
- All 1,700 training blocks valid; each block gives complementary 16-row agreement (q0, states 00/11) and conflict (q1, states 01/10) supports using identical 8 images and identical 8 feature indices, with each image 4 slots (2 slot1 + 2 slot2) per support; zero q0/q1 ordered-pair overlap; weights elementwise equal and shape-equal `1/(10*n_s*16)`; unique images 13,600; unique features 13,600; 15 fixed fit blocks excluded historically preserved.
- Slot color/texture/render marginal max differences: `[0,0,0]`; target marginals 0.5; state/orientation structure valid for all 1,700 blocks.

## 2. Nested balanced inventories
- 30 streams, 30 unique inventory hashes; nested S1⊂S10⊂S170. k10 exact 1/shape and 2/color/texture incidences; k170 exact 17/shape and 34/color/texture incidences; TV=0 all attributes all streams. k1 residual per stream TV shape/color/texture `0.9/0.8/0.8`; aggregate 30-stream shape counts `{'0': 3, '1': 3, '2': 3, '3': 3, '4': 3, '5': 3, '6': 3, '7': 3, '8': 3, '9': 3}`; aggregate color/texture counts reported in receipt.
- Historical A3-9F base170 shape-balance availability: `2/10` seed-direction pairs; historical files preserved.

## 3. Schedule certificates
- 170 updates/epoch × (160 background + 16 distinguishing rows) = 27,200 background + 2,720 distinguishing presentations; repeat per distinguishing row 170/17/1 for k=1/10/170. Background grouping fixed 170×10 blocks (162 full-shape, 5 missing shape 9, 3 missing shape 4). All 90 stream×k schedules verified for update counts, block repeats, state counts, row uniqueness, repeated exposure, column/slot balance and zero background/distinguishing ordered-row overlap. Train/eval separation and fixed-role isolation verified.

## 4. Per direction × alpha × k certificates
| dir | alpha | k | P00 | P01 | P10 | P11 | C prev | T prev | q | C:=T acc | C:=1-T acc | opt alt acc | opt alt NLL | ver C | ver T | bounds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| up | 0.01 | 1 | 0.4950 | 0.0050 | 0.0050 | 0.4950 | 0.5000 | 0.5000 | 0.0100 | 0.9900 | 0.0100 | 0.9900 | 0.056002 | ['0011'] | ['0101'] | ln2/ln2 |
| up | 0.01 | 10 | 0.4950 | 0.0050 | 0.0050 | 0.4950 | 0.5000 | 0.5000 | 0.0100 | 0.9900 | 0.0100 | 0.9900 | 0.056002 | ['0011'] | ['0101'] | ln2/ln2 |
| up | 0.01 | 170 | 0.4950 | 0.0050 | 0.0050 | 0.4950 | 0.5000 | 0.5000 | 0.0100 | 0.9900 | 0.0100 | 0.9900 | 0.056002 | ['0011'] | ['0101'] | ln2/ln2 |
| up | 0.10 | 1 | 0.4500 | 0.0500 | 0.0500 | 0.4500 | 0.5000 | 0.5000 | 0.1000 | 0.9000 | 0.1000 | 0.9000 | 0.325083 | ['0011'] | ['0101'] | ln2/ln2 |
| up | 0.10 | 10 | 0.4500 | 0.0500 | 0.0500 | 0.4500 | 0.5000 | 0.5000 | 0.1000 | 0.9000 | 0.1000 | 0.9000 | 0.325083 | ['0011'] | ['0101'] | ln2/ln2 |
| up | 0.10 | 170 | 0.4500 | 0.0500 | 0.0500 | 0.4500 | 0.5000 | 0.5000 | 0.1000 | 0.9000 | 0.1000 | 0.9000 | 0.325083 | ['0011'] | ['0101'] | ln2/ln2 |
| down | 0.01 | 1 | 0.0050 | 0.4950 | 0.4950 | 0.0050 | 0.5000 | 0.5000 | 0.9900 | 0.0100 | 0.9900 | 0.9900 | 0.056002 | ['0011'] | ['0101'] | ln2/ln2 |
| down | 0.01 | 10 | 0.0050 | 0.4950 | 0.4950 | 0.0050 | 0.5000 | 0.5000 | 0.9900 | 0.0100 | 0.9900 | 0.9900 | 0.056002 | ['0011'] | ['0101'] | ln2/ln2 |
| down | 0.01 | 170 | 0.0050 | 0.4950 | 0.4950 | 0.0050 | 0.5000 | 0.5000 | 0.9900 | 0.0100 | 0.9900 | 0.9900 | 0.056002 | ['0011'] | ['0101'] | ln2/ln2 |
| down | 0.10 | 1 | 0.0500 | 0.4500 | 0.4500 | 0.0500 | 0.5000 | 0.5000 | 0.9000 | 0.1000 | 0.9000 | 0.9000 | 0.325083 | ['0011'] | ['0101'] | ln2/ln2 |
| down | 0.10 | 10 | 0.0500 | 0.4500 | 0.4500 | 0.0500 | 0.5000 | 0.5000 | 0.9000 | 0.1000 | 0.9000 | 0.9000 | 0.325083 | ['0011'] | ['0101'] | ln2/ln2 |
| down | 0.10 | 170 | 0.0500 | 0.4500 | 0.4500 | 0.0500 | 0.5000 | 0.5000 | 0.9000 | 0.1000 | 0.9000 | 0.9000 | 0.325083 | ['0011'] | ['0101'] | ln2/ln2 |

- All 16 deterministic Boolean-rule risks per condition are in `A3_10A_BOOLEAN_RISKS.csv`; max across-k/stream difference 0; intended-rule version space singleton C `{0011}`, T `{0101}`, joint empty.
- Unimodal/additive bounds: structural balance all blocks `True`, max slot imbalance `0.000e+00`, max orientation weight difference `0.000e+00`; both bounds exact ln2 where valid.
- Fixed evaluation role and standardization byte-identical unchanged (hashes in receipt/item1); training/fit images disjoint from selection/calibration/evaluation.
