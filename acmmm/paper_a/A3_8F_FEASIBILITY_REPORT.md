# A3-8F Outcome-Blind Feasibility Report — Attribute-Controlled CoMM Rectangles

**Status:** `A3_8F_FEASIBILITY_VERIFIED`  
**Receipt:** `receipts/A3_8F_FEASIBILITY_RECEIPT.json`  
**Source pin:** official CoMM `f1fc87f889892ac6d61ee31659e0f1c46c249d58` (preserved)  
**Scope:** cached CoMM Trifeatures only; no training outcomes inspected for construction; no downloads, installs, new features, datasets, model weights, GPU or sealed access.

## 1. Historical exposure and corrected global dedupe

All cached CoMM Trifeatures PNGs and frozen ResNet18 ImageNet1K_V1 512-D pooled features from A2-S4 are historically exposed. A3-8F is **not** a pristine unseen benchmark.

- Cached source: 10 cached generation cohorts `[42,1042,...,9042]`, each 2,400 train / 200 test files = **26,000 PNG files**.
- **Content-level dedupe (SHA-256 of PNG file bytes), not filename-level:** **25,999 unique images** = **23,999 union-train** + **2,000 union-test**. One duplicate content file (`fivesquare_solid_ocean_1.png` seed 4042 vs `fivesquare_solid_ocean_2.png` seed 9042) had **0.0** feature difference and no attribute conflict.
- **Feature consistency:** `25,999` unique feature hashes for `25,999` unique content images; no feature hash shared across distinct content; all 26,000 filename attribute tokens matched the cached shape/texture/color arrays (`0` mismatches).
- **Content split isolation:** global train/test content overlap **0**, feature overlap **0**, per-seed content overlap **0**.
- **Correction to A3-8E filename-level counts:** A3-8E reported 3,000 train / 893 test unique filenames. The same filename across cached seeds can be a different rendered image with different feature values/attributes; those filename-level counts are superseded for content-level feasibility. No A3-8E file was overwritten.
- **Attribute-combination disclosure:** union-train covers 1,000 shape-texture-color combinations; union-test covers 893 combinations; all **893** test combinations overlap union-train, and **2,000/2,000** unique test images have an attribute combination present in union-train via other cached renders/seeds (20,789 union-train images share a test combination). This is an explicit historical/exposure and combination-held-out limitation, not a pristine combination generalization test.

## 2. Split and frozen construction

Within each `(shape,color)` stratum of union-train unique content images, hashes were sorted ascending and split `[0, floor(.6n))` fit, `[floor(.6n), floor(.8n))` selection, `[floor(.8n), n)` calibration; evaluation is all union-test images. No model outcome was used.

| Role | Unique images | Attribute combos | Combos overlapping evaluation | Rectangles (exact optimum) | Manifest rows |
|---|---:|---:|---:|---:|---:|
| fit | 14,354 | 1,000 | 893 | 3,573 | 57,168 |
| selection | 4,803 | 997 | 890 | 1,184 | 18,944 |
| calibration | 4,842 | 996 | 889 | 1,193 | 19,088 |
| evaluation | 2,000 | 893 | 893 | 484 | 7,744 |

Role image sets are pairwise content-disjoint; all union-train images are assigned and evaluation is the complete union-test set.

### Rectangle definition and constraints

For each same-shape `2×2` attribute rectangle: `A=(color1,texture1)`, `B=(color2,texture1)`, `C=(color1,texture2)`, `D=(color2,texture2)` with `color1<color2`, `texture1<texture2`, four distinct images, and all four cells sharing the ordered shape nuisance.

- `color_mismatch`: `AC=0, AD=1, BC=1, BD=0` (same color 0; different color 1).
- `texture_mismatch`: `AB=0, AD=1, CB=1, CD=0` (same texture 0; different texture 1).
- Each rectangle contributes 16 rows: 2 tasks × 4 pair positions × 2 slot orientations, with both orientations equally represented and every image balanced across labels/slots.
- Per-row shape-equal weight `1/(10 * n_rectangles_shape * 8)`; each task sums to weight 1 per role.
- **Certificates verified in all four manifests:** four distinct images/rectangle, disjoint rectangles, ordered axes/shape nuisance constant, exact label pattern `[0,1,1,0]` per orientation, additive 2×2 label contrast `y_off1+y_off2−y_diag1−y_diag2 = 2` (max error `0.0`), symmetric slot balance, and weights summing to 1 per task (max Float64 rounding `1e-13`).

## 3. Exact/certified packing bounds (MILP)

MILP objective: maximize disjoint rectangles subject to cell capacities per shape/role; all 40 solves returned `status=0`, `mip_rel_gap=0`, feasible integer solutions matching certified optima. Selected manifest counts equal the certified optima for every shape/role.

- Totals: **fit 3,573**, **selection 1,184**, **calibration 1,193**, **evaluation 484**.
- Evaluation optima per shape `[0..9]`: `48, 49, 49, 49, 53, 49, 43, 44, 46, 54` (total 484).
- Coverage criteria (prespecified outcome-blind): evaluation ≥300 total and ≥30/shape; fit ≥1,000 and ≥100/shape; selection/calibration ≥500 and ≥50/shape; all 10 shapes, ≥8 colors, ≥8 textures per role.
- Observed coverage: **all 10 shapes, all 10 colors, all 10 textures** in every role; minimum rectangles/shape fit **347**, selection **115**, calibration **115**, evaluation **43**.
- **Construction decision:** `attribute_controlled_rectangles`; the prespecified coverage was strongly met, so the A3-8E same-shape fallback was **not** used.

## 4. Cost and artifacts

- Feasibility run: elapsed `27.22 s`, process CPU `29.89 s`; cached feature payload 47,903,772 B; private unique-feature cache 60,111,194 B; origin mapping 3,917,273 B; manifests fit/selection/calibration/evaluation 28.49/9.57/9.67/3.91 MB.
- Private feature cache preserves only content-unique frozen features plus content metadata (`image_hash`, shape/texture/color, source seed); no new feature extraction occurred.
- Artifacts: `acmmm/paper_a/a3_8f_feasibility.py`, private stage `paper_a-a3_8f/coMM_content_unique_features_private_v1.npz` and `quartets/*_rectangles.json` (never committed), and public receipt `receipts/A3_8F_FEASIBILITY_RECEIPT.json`.
