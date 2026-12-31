# A4-0 — VQA v2 Real-Data Corrective-Transfer Feasibility Audit (Metadata Only)

- **Status:** `A4_0_ACQUIRE_VERIFIED` / `A4_0_AUDIT_COMPLETE` / `A4_0_VERIFY_PASS`
- **Classification:** **Metadata-only feasibility audit** (ZERO GPU, training, images, models, val/test, or sealed access)
- **Date:** 2026-12-31
- **Branch / Pre-analysis freeze:** `codex/acmmm-audit` / `2351a5930a533831d3d6a8458d30206f2d2a9d14` (starting HEAD `26f69f4883e666f68bdc3ddc47065b26d63e2a83`)
- **Official source:** `https://cvmlp.s3.amazonaws.com/vqa/mscoco/vqa/` (`CC-BY-4.0`, CRC verified):
  - `v2_Questions_Train_mscoco.zip` (`7,239,401` B, SHA `05a64b6e2582...`)
  - `v2_Annotations_Train_mscoco.zip` (`21,708,861` B, SHA `fb101bcefe91...`)
  - `v2_Complementary_Pairs_Train_mscoco.zip` (`1,643,822` B, SHA `95b8142bd2e5...`)

## 1. Full Training Inventory & Consensus Eligibility

- **Questions / Annotations:** `443,757 / 443,757` (`0` duplicates, `0` missing joins, `0` image mismatches).
- **Complementary pairs:** `200,394` raw → **`51` duplicate pairs** → **`200,343` unique edges** (`0` bad joins, `0` same-image pairs, `100%` identical normalized question text!).
- **Answer types:** `other: 219,269`, `yes/no: 166,882`, `number: 57,606`.
- **Confidence counts (4.44M annotator responses):** `yes: 3,598,096`, `maybe: 728,421`, `no: 111,053`.
- **Pair-level modal-answer agreement (official VQA normalization):**
  - Disagreeing modal answer: **`179,428` (`89.6%`)**; same modal: `20,915` (`10.4%`); any tie: `28,857` (`14.4%`).
  - Eligibility (`≥5 / ≥7 / ≥9` of 10): **`140,835 / 98,323 / 58,272`** (disagreeing modal: **`123,375 / 88,184 / 53,866`**).

## 2. Relationship Support (`A4_0_RELATIONSHIP_SUPPORT.csv`)

| Group | Unique | Singleton | `≥ 5` | `≥ 20` | Top-1 Count |
|---|---:|---:|---:|---:|---:|
| `norm_question` | `120,222` | `103,765` | `4,118` | `708` | `641` |
| `question_type` | `65` | `0` | `65` | `65` | `20,611` |
| `ordered_ans_pair` | `50,478` | `41,578` | `2,462` | `560` | `41,024` |
| `unordered_ans_pair` | `46,231` | `37,634` | `2,421` | `528` | `59,520` |

## 3. Graph Topology & Outcome-Blind Split Feasibility (`A4_0_SPLIT_FEASIBILITY.csv`)

- **Image graph (`82,266` unique images, `200,343` unique edges):** **`19` connected components**; **largest component = `82,229` images (`99.955%`!)** (`1` size-3, `17` size-2). `3,822` question IDs reused `>1×` (max `15`).
- **Policy A (whole connected component):** **INFEASIBLE** — puts `200,316–200,327` pairs (`99.99%`) into a single random role on all 5 seeds (`0` crossing).
- **Policy B (image-hash `50/30/10/10`, discard crossing edges):** **FEASIBLE** across all 5 seeds:
  - Retained pairs: **`71,291–72,542` (`35.6–36.2%`)**; crossing discarded: `127,801–129,052`.
  - Role sizes (seed `42`): `bg = 50,689` (`35,367` imgs), `cand = 17,694` (`16,661` imgs), `probe = 2,080` (`2,691` imgs), `dev = 2,079` (`2,787` imgs).
  - **`0` image / question-ID overlap** across all role pairs.
  - **`cand_qt_in_bg = 1.000`** (`65/65` `question_type`s covered); exact normalized question overlap: `cand→bg = 21.5–22.1%`, `probe→cand = 21.6–23.7%`, `dev→cand = 21.7–24.2%`.

## 4. Local Assets & Estimates (Explicitly Labeled)

- Local COCO images found: **`0`**. Local VQA model caches found: **`0`**.
- *Estimates only (zero downloads):* full COCO `train2014` JPEGs ≈ `13.5 GiB` (`~82,783` images); FP16 frozen feature cache ≈ `1.2 GiB`.

## 5. Independent Verification (`a4_0_verify.py`, `12.32s` CPU)

- Zero production imports; directly reads the 3 original ZIP archives + private seed-42 manifest.
- Verified `443,757` questions, `443,757` annotations, `200,394` raw pairs (`51` duplicates → `200,343` unique edges), `Policy A` `cross=0`, `Policy B` `cross=127,801` (`72,542` retained).
- Single-entrypoint `validate_bundle`: clean pass + **`7 / 7` exact genuine corruption rejections** (`BROKEN_JOIN`, `SWAPPED_IDS`, `DUPLICATE_EDGE`, `ANSWER_CORRUPTION`, `IMAGE_LEAKAGE`, `CROSSING_EDGE`, `ALTERED_SUMMARY`).

## 6. Resources & Blockers

- **CPU:** `179.7s` audit + `12.32s` verify (`<0.1 / 10.0` core-h). **GPU:** `0`.
- **Private storage:** `42 MiB / 8.0 GiB` (`$ACMMM_DATA/paper_a-a4_0`).
- **Key constraint / blocker:** `Policy A` is structurally infeasible due to the single giant component (`99.955%` of images); future VQA v2 experiments would need `Policy B` (accepting `~64%` crossing-pair loss) or a subgraph partition, plus authorized COCO `train2014` image acquisition (`~13.5 GiB` est.).

**STOP after A4-0.**
