# A3-9B Feasibility Tables
**Status:** `A3_9B_FEASIBILITY_VERIFIED`  
**Spec SHA-256:** `b84e792aed69935397912f385fa6e4132f32cd08ec261b291227abfbf0da6391`
## Table 1. Inventory by frozen role
| Role | Rows | Unique video | Unique audio-source | Eligible both (video∩audio) | Video-only excluded | Speakers (video/both) | Cell count min/max | Eligible vocab | Provenance |
|---|---:|---:|---:|---:|---:|---|---|---|---|
| source_train | 2753 | 2753 | 2357 | 2357 | 396 | 43/43 | 1/14 | E: {'ANG': 378, 'DIS': 347, 'FEA': 357, 'HAP': 531, 'NEU': 407, 'SAD': 337}; I: {'HI': 140, 'LO': 123, 'MD': 149, 'XX': 1945} | {'parquet_recovered_original_audio': 2026, 'provider_selective_missing_audio': 331} |
| source_select | 628 | 628 | 536 | 536 | 92 | 10/10 | 3/14 | E: {'ANG': 92, 'DIS': 84, 'FEA': 84, 'HAP': 114, 'NEU': 87, 'SAD': 75}; I: {'HI': 37, 'LO': 29, 'MD': 35, 'XX': 435} | {'parquet_recovered_original_audio': 457, 'provider_selective_missing_audio': 79} |
| source_assess | 661 | 661 | 562 | 562 | 99 | 10/10 | 4/14 | E: {'ANG': 97, 'DIS': 81, 'FEA': 84, 'HAP': 123, 'NEU': 98, 'SAD': 79}; I: {'HI': 30, 'LO': 31, 'MD': 34, 'XX': 467} | {'parquet_recovered_original_audio': 476, 'provider_selective_missing_audio': 86} |
| development_assess | 878 | 878 | 752 | 752 | 126 | 14/14 | 3/14 | E: {'ANG': 121, 'DIS': 119, 'FEA': 122, 'HAP': 165, 'NEU': 127, 'SAD': 98}; I: {'HI': 48, 'LO': 36, 'MD': 44, 'XX': 624} | {'parquet_recovered_original_audio': 752} |

Sentence token counts per role (eligible recordings):

| Role | DFA | IEO | IOM | ITH | ITS | IWL | IWW | MTI | TAI | TIE | TSI | WSI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| source_train | 170 | 443 | 174 | 165 | 172 | 182 | 167 | 160 | 172 | 177 | 188 | 187 |
| source_select | 41 | 110 | 36 | 33 | 40 | 42 | 42 | 31 | 43 | 37 | 39 | 42 |
| source_assess | 42 | 105 | 42 | 44 | 43 | 44 | 44 | 41 | 36 | 37 | 46 | 38 |
| development_assess | 51 | 137 | 65 | 54 | 61 | 54 | 59 | 46 | 55 | 59 | 59 | 52 |

## Table 2. Block packing certificate summary
| Role | Pool | Clips eligible | Max blocks | Clips used/leftover | LP opt (floor) | MILP gap | Covered speakers | Distinct speaker pairs | Max pair mult | Speaker block mean/range | Block pairs sharing speaker |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|---:|
| source_train | all6 | 2357 | 273 | 2184/173 | 278.500 (278) | 0.000000 | 43/43 | 190 | 4 | 12.70 / 8–16 | 3265 |
| source_train | nonNEU | 1950 | 224 | 1792/158 | 230.250 (230) | 0.000000 | 43/43 | 166 | 4 | 10.42 / 6–14 | 2178 |
| source_select | all6 | 536 | 60 | 480/56 | 62.500 (62) | 0.000000 | 10/10 | 30 | 8 | 12.00 / 10–16 | 675 |
| source_select | nonNEU | 449 | 51 | 408/41 | 52.500 (52) | 0.000000 | 10/10 | 24 | 5 | 10.20 / 8–14 | 484 |
| source_assess | all6 | 562 | 65 | 520/42 | 66.250 (66) | 0.000000 | 10/10 | 29 | 5 | 13.00 / 11–16 | 788 |
| source_assess | nonNEU | 464 | 53 | 424/40 | 54.500 (54) | 0.000000 | 10/10 | 30 | 5 | 10.60 / 9–13 | 514 |
| development_assess | all6 | 752 | 87 | 696/56 | 89.250 (89) | 0.000000 | 14/14 | 45 | 6 | 12.43 / 9–15 | 1021 |
| development_assess | nonNEU | 625 | 72 | 576/49 | 74.500 (74) | 0.000000 | 14/14 | 43 | 5 | 10.29 / 6–13 | 693 |

Strict sentence block maxima by token (all 12 tokens; zero means infeasible without relaxation):

| Role | Token | Sentence clips / blocks |
|---|---|---:|
| source_train | DFA | 170 / 0 |
| source_train | IEO | 443 / 31 |
| source_train | IOM | 174 / 0 |
| source_train | ITH | 165 / 0 |
| source_train | ITS | 172 / 0 |
| source_train | IWL | 182 / 0 |
| source_train | IWW | 167 / 0 |
| source_train | MTI | 160 / 0 |
| source_train | TAI | 172 / 0 |
| source_train | TIE | 177 / 0 |
| source_train | TSI | 188 / 0 |
| source_train | WSI | 187 / 0 |
| source_select | DFA | 41 / 0 |
| source_select | IEO | 110 / 8 |
| source_select | IOM | 36 / 0 |
| source_select | ITH | 33 / 0 |
| source_select | ITS | 40 / 0 |
| source_select | IWL | 42 / 0 |
| source_select | IWW | 42 / 0 |
| source_select | MTI | 31 / 0 |
| source_select | TAI | 43 / 0 |
| source_select | TIE | 37 / 0 |
| source_select | TSI | 39 / 0 |
| source_select | WSI | 42 / 0 |
| source_assess | DFA | 42 / 0 |
| source_assess | IEO | 105 / 7 |
| source_assess | IOM | 42 / 0 |
| source_assess | ITH | 44 / 0 |
| source_assess | ITS | 43 / 0 |
| source_assess | IWL | 44 / 0 |
| source_assess | IWW | 44 / 0 |
| source_assess | MTI | 41 / 0 |
| source_assess | TAI | 36 / 0 |
| source_assess | TIE | 37 / 0 |
| source_assess | TSI | 46 / 0 |
| source_assess | WSI | 38 / 0 |
| development_assess | DFA | 51 / 0 |
| development_assess | IEO | 137 / 9 |
| development_assess | IOM | 65 / 0 |
| development_assess | ITH | 54 / 0 |
| development_assess | ITS | 61 / 0 |
| development_assess | IWL | 54 / 0 |
| development_assess | IWW | 59 / 0 |
| development_assess | MTI | 46 / 0 |
| development_assess | TAI | 55 / 0 |
| development_assess | TIE | 59 / 0 |
| development_assess | TSI | 59 / 0 |
| development_assess | WSI | 52 / 0 |

Strict intensity block maxima by token (all four tokens; zero means infeasible without relaxation):

| Role | Token | Intensity clips / blocks |
|---|---|---:|
| source_train | XX | 1945 / 221 |
| source_train | HI | 140 / 0 |
| source_train | LO | 123 / 0 |
| source_train | MD | 149 / 0 |
| source_select | XX | 435 / 49 |
| source_select | HI | 37 / 0 |
| source_select | LO | 29 / 0 |
| source_select | MD | 35 / 0 |
| source_assess | XX | 467 / 54 |
| source_assess | HI | 30 / 0 |
| source_assess | LO | 31 / 0 |
| source_assess | MD | 34 / 0 |
| development_assess | XX | 624 / 72 |
| development_assess | HI | 48 / 0 |
| development_assess | LO | 36 / 0 |
| development_assess | MD | 44 / 0 |

## Table 3. Exact q matched supports (identical recordings across q; B=20; N=160; weights 1/160)
| q | Type-B blocks | State counts 00/01/10/11 | E=1 weight | S=1 weight | Speaker fixed acc | Optimal acc | H_b(q) | Additive zero-loss | Additive grad max | Clip E-balance max | Clip S-balance max | Clip marginal max diff | Slot speaker diff | Slot emotion diff | ESS | Pair duplicates | Clip reuse min/max |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0.0 | 0 | 80/0/0/80 | 0.5000 | 0.5000 | 1.0000 | 1.0000 | 0.000000 | 0.693147 | 8.67e-19 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 160.00 | 0 | 2/2 |
| 0.1 | 2 | 72/8/8/72 | 0.5000 | 0.5000 | 0.9000 | 0.9000 | 0.325083 | 0.693147 | 8.67e-19 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 160.00 | 0 | 2/2 |
| 0.25 | 5 | 60/20/20/60 | 0.5000 | 0.5000 | 0.7500 | 0.7500 | 0.562335 | 0.693147 | 8.67e-19 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 160.00 | 0 | 2/2 |
| 0.5 | 10 | 40/40/40/40 | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.693147 | 0.693147 | 8.67e-19 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 160.00 | 0 | 2/2 |
| 1.0 | 20 | 0/80/80/0 | 0.5000 | 0.5000 | 0.0000 | 1.0000 | 0.000000 | 0.693147 | 8.67e-19 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 160.00 | 0 | 2/2 |

All four roles have identical state counts/weights and the same checks; per-role values are in the receipt. All recordings are 160 distinct (80 video-slot + 80 audio-slot); same-recording pairs=0; slot cell (speaker×emotion) weighted marginal difference=0. Max scalable exact equal-budget supports: source_train B=260/N=2080; source_select 60/480; source_assess 60/480; development_assess 80/640.

## Table 4. Weighted full-support and resampled constructions (B=20 full pool)
| q | Weighted rows | Positive-weight rows | Total weight | Weighted ESS | Formula ESS | Resampled draws | Expected resampled ESS | Expected unique recordings | Seed-42 realized ESS | Seed-42 distinct pairs | Seed-42 recordings used | Seed-42 clip count min/max |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0.0 | 320 | 160 | 1.0000 | 160.00 | 160.00 | 160 | 80.50 | 138.62 | 75.74 | 97 | 136 | 1–7 |
| 0.1 | 320 | 320 | 1.0000 | 195.12 | 195.12 | 160 | 88.52 | 138.62 | 84.21 | 108 | 135 | 1–7 |
| 0.25 | 320 | 320 | 1.0000 | 256.00 | 256.00 | 160 | 99.22 | 138.62 | 92.75 | 118 | 132 | 1–7 |
| 0.5 | 320 | 320 | 1.0000 | 320.00 | 320.00 | 160 | 107.56 | 138.62 | 101.59 | 123 | 128 | 1–7 |
| 1.0 | 320 | 160 | 1.0000 | 160.00 | 160.00 | 160 | 80.50 | 138.62 | 75.74 | 97 | 136 | 1–7 |

Weighted per-row weight is `p_state/(4B)`; total weight=1 and all recordings have equal clip marginal weight, but ESS differs by q. Resampled expected ESS uses state-stratified draws with replacement; no exact clip-marginal guarantee. Illustrative seed-42 draws have unbalanced clip counts and missing recordings.

## Table 5. Matched strict-intensity XX and strict-sentence IEO q feasibility by role
| Role | XX max blocks / distinct speaker pairs | XX 20-block q feasible | XX selected speakers | IEO max blocks / distinct pairs | IEO 20-block q feasible (max scalable B/N) |
|---|---:|---|---:|---|---|
| source_train | 221 / 188 | True | 40 | 31 / 31 | True (20/160) |
| source_select | 49 / 28 | True | 10 | 8 / 8 | False (0/0) |
| source_assess | 54 / 35 | True | 10 | 7 / 6 | False (0/0) |
| development_assess | 72 / 43 | True | 14 | 9 / 9 | False (0/0) |

Only intensity XX and sentence IEO have nonzero strict block feasibility; all other tokens are zero. For strict sentence IEO, only source_train reaches B=20; other roles have <20 blocks and are infeasible for exact equal-N q pairing with per-clip balance. Full q support certificate values for XX are in the receipt (`q_matched_intensity_xx[role].q[q]`).

## Table 6. Common balanced evaluation (development_assess, maximal all6 blocks)
- Blocks: 87 (all 87 maximal all6 development blocks); rows: 1392; state counts: {'00': 348, '01': 348, '10': 348, '11': 348}; E=1 fraction: 0.5000; S=1 fraction: 0.5000.
- Additive zero loss `0.693147`, gradient max `0.00e+00`, numeric min `0.693147` = ln2; clip E/S balance max diff `0.00e+00`/`0.00e+00`; same-recording pairs `0`; clip occurrence min/max video `4–4`, audio `4–4`.

## Table 7. Metadata predictability audit (source_train primary; LOBO Laplace; plus violations)
| q | Cue | In-sample acc | In-sample NLL | LOBO acc | LOBO NLL | Threshold flag |
|---:|---|---:|---:|---:|---:|---|
| 0.0 | same_speaker | 1.000 | 0.000 | 1.000 | 0.007 |  |
| 0.0 | same_sentence | 0.525 | 0.691 | 0.525 | 0.692 |  |
| 0.0 | same_intensity | 0.512 | 0.693 | 0.512 | 0.694 |  |
| 0.0 | same_sentence_and_intensity | 0.550 | 0.669 | 0.544 | 0.675 |  |
| 0.0 | video_speaker | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 0.0 | audio_speaker | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 0.0 | video_emotion | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 0.0 | audio_emotion | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 0.0 | video_clip | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 0.0 | audio_clip | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 0.0 | sentence_pair | 0.794 | 0.331 | 0.756 | 0.553 |  |
| 0.0 | intensity_pair | 0.600 | 0.603 | 0.594 | 0.648 |  |
| 0.0 | speaker_pair | 1.000 | 0.000 | 0.500 | 0.693 |  |
| 0.0 | block_id | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 0.1 | same_speaker | 0.900 | 0.325 | 0.900 | 0.389 |  |
| 0.1 | same_sentence | 0.525 | 0.691 | 0.525 | 0.692 |  |
| 0.1 | same_intensity | 0.512 | 0.693 | 0.512 | 0.694 |  |
| 0.1 | same_sentence_and_intensity | 0.550 | 0.669 | 0.544 | 0.675 |  |
| 0.1 | video_speaker | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 0.1 | audio_speaker | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 0.1 | video_emotion | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 0.1 | audio_emotion | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 0.1 | video_clip | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 0.1 | audio_clip | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 0.1 | sentence_pair | 0.787 | 0.334 | 0.738 | 0.563 |  |
| 0.1 | intensity_pair | 0.588 | 0.628 | 0.581 | 0.674 |  |
| 0.1 | speaker_pair | 1.000 | 0.000 | 0.500 | 0.693 |  |
| 0.1 | block_id | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 0.25 | same_speaker | 0.750 | 0.562 | 0.750 | 0.617 |  |
| 0.25 | same_sentence | 0.531 | 0.689 | 0.531 | 0.691 |  |
| 0.25 | same_intensity | 0.512 | 0.693 | 0.512 | 0.694 |  |
| 0.25 | same_sentence_and_intensity | 0.556 | 0.664 | 0.550 | 0.670 |  |
| 0.25 | video_speaker | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 0.25 | audio_speaker | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 0.25 | video_emotion | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 0.25 | audio_emotion | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 0.25 | video_clip | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 0.25 | audio_clip | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 0.25 | sentence_pair | 0.769 | 0.359 | 0.669 | 0.604 |  |
| 0.25 | intensity_pair | 0.575 | 0.649 | 0.544 | 0.707 |  |
| 0.25 | speaker_pair | 1.000 | 0.000 | 0.500 | 0.693 |  |
| 0.25 | block_id | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 0.5 | same_speaker | 0.500 | 0.693 | 0.000 | 0.746 |  |
| 0.5 | same_sentence | 0.519 | 0.692 | 0.519 | 0.693 |  |
| 0.5 | same_intensity | 0.519 | 0.692 | 0.519 | 0.694 |  |
| 0.5 | same_sentence_and_intensity | 0.531 | 0.690 | 0.519 | 0.712 |  |
| 0.5 | video_speaker | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 0.5 | audio_speaker | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 0.5 | video_emotion | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 0.5 | audio_emotion | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 0.5 | video_clip | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 0.5 | audio_clip | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 0.5 | sentence_pair | 0.738 | 0.408 | 0.625 | 0.667 | YES |
| 0.5 | intensity_pair | 0.562 | 0.656 | 0.512 | 0.712 |  |
| 0.5 | speaker_pair | 1.000 | 0.000 | 0.500 | 0.693 |  |
| 0.5 | block_id | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 1.0 | same_speaker | 1.000 | 0.000 | 1.000 | 0.007 |  |
| 1.0 | same_sentence | 0.525 | 0.691 | 0.525 | 0.693 |  |
| 1.0 | same_intensity | 0.525 | 0.692 | 0.525 | 0.693 |  |
| 1.0 | same_sentence_and_intensity | 0.537 | 0.690 | 0.537 | 0.703 |  |
| 1.0 | video_speaker | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 1.0 | audio_speaker | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 1.0 | video_emotion | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 1.0 | audio_emotion | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 1.0 | video_clip | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 1.0 | audio_clip | 0.500 | 0.693 | 0.500 | 0.693 |  |
| 1.0 | sentence_pair | 0.719 | 0.413 | 0.519 | 0.700 |  |
| 1.0 | intensity_pair | 0.550 | 0.674 | 0.487 | 0.723 |  |
| 1.0 | speaker_pair | 1.000 | 0.000 | 0.500 | 0.693 |  |
| 1.0 | block_id | 0.500 | 0.693 | 0.500 | 0.693 |  |

All-role/variant violations list:
- `primary` `source_train` q=`0.5` `sentence_pair`: LOBO acc `0.625`, NLL `0.6670`.
- `primary` `source_select` q=`0.5` `sentence_pair`: LOBO acc `0.594`, NLL `0.6582`.
- `intensity_XX` `source_select` q=`0.5` `same_sentence`: LOBO acc `0.537`, NLL `0.6702`.
- `intensity_XX` `source_select` q=`0.5` `same_sentence_and_intensity`: LOBO acc `0.537`, NLL `0.6702`.
- `primary` `development_assess` q=`0.5` `intensity_pair`: LOBO acc `0.606`, NLL `0.6296`.
