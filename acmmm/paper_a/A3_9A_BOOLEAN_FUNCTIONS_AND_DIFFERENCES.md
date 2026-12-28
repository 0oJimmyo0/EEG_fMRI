# A3-9A Boolean Function Enumeration and A3-8F/G Differences

**Audit receipt:** `receipts/A3_9A_AUDIT_RECEIPT.json`; no training or new scoring.

## 1. All 16 Boolean functions of (color_diff, texture_diff)

State order `00,01,10,11`; truth table bits are function values at those states.

| Truth | Name | Compat color support | Compat texture support | Compat pooled support | Compat full color | Compat full texture | Compat both full | Acc color | Acc texture | Mean acc |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|---:|---:|---:|
| `0000` | FALSE | False | False | False | False | False | False | 0.500 | 0.500 | 0.500 |
| `0001` | AND(x,t) | True | True | True | False | False | False | 0.750 | 0.750 | 0.750 |
| `0010` | x AND NOT t | False | False | False | False | False | False | 0.750 | 0.250 | 0.500 |
| `0011` | x=color_diff | True | False | False | True | False | False | 1.000 | 0.500 | 0.750 |
| `0100` | NOT x AND t | False | False | False | False | False | False | 0.250 | 0.750 | 0.500 |
| `0101` | t=texture_diff | False | True | False | False | True | False | 0.500 | 1.000 | 0.750 |
| `0110` | XOR(x,t) | False | False | False | False | False | False | 0.500 | 0.500 | 0.500 |
| `0111` | OR(x,t) | False | False | False | False | False | False | 0.750 | 0.750 | 0.750 |
| `1000` | NOR(x,t) | False | False | False | False | False | False | 0.250 | 0.250 | 0.250 |
| `1001` | XNOR(x,t) | True | True | True | False | False | False | 0.500 | 0.500 | 0.500 |
| `1010` | NOT t | False | False | False | False | False | False | 0.500 | 0.000 | 0.250 |
| `1011` | x OR NOT t | True | False | False | False | False | False | 0.750 | 0.250 | 0.500 |
| `1100` | NOT x | False | False | False | False | False | False | 0.000 | 0.500 | 0.250 |
| `1101` | t OR NOT x | False | True | False | False | False | False | 0.250 | 0.750 | 0.500 |
| `1110` | NAND(x,t) | False | False | False | False | False | False | 0.250 | 0.250 | 0.250 |
| `1111` | TRUE | False | False | False | False | False | False | 0.500 | 0.500 | 0.500 |

### Exact compatibility sets

- **color_support** (4): `0001:AND(x,t)`, `0011:x=color_diff`, `1001:XNOR(x,t)`, `1011:x OR NOT t`
- **fully_crossed_both_joint** (0): 
- **fully_crossed_color** (1): `0011:x=color_diff`
- **fully_crossed_texture** (1): `0101:t=texture_diff`
- **pooled_support** (2): `0001:AND(x,t)`, `1001:XNOR(x,t)`
- **texture_support** (4): `0001:AND(x,t)`, `0101:t=texture_diff`, `1001:XNOR(x,t)`, `1101:t OR NOT x`

### AND/XNOR ambiguity and shared bounds

- AND truth `[0, 0, 0, 1]` and XNOR truth `[1, 0, 0, 1]` both fit A3-8F pooled support; they agree on states 01/10/11 and differ only on state 00 (absent from A3-8F). Pooled support compatible functions = 2: ['0001:AND(x,t)', '1001:XNOR(x,t)'].
- Full cross-target compatibility: color target only `color_diff` (0011), texture target only `texture_diff` (0101), same function for both = 0 functions.
- Max deterministic shared mean accuracy across the two fully crossed targets over all 16 functions = **0.75**, attained by ['0001:AND(x,t)', '0011:x=color_diff', '0101:t=texture_diff', '0111:OR(x,t)'].
- Shared probabilistic mean NLL lower bound = **0.346573590280** = ln2/2 (`0.346573590280`); shared mean utility ceiling = ln2/2.
- Historical A3-8F supports verified from manifests: 102944 rows, conjunction errors 0; observed color labels {'01': 0, '11': 1}, texture labels {'10': 0, '11': 1}; A3-8G block state counts {'00': 1368, '01': 1368, '10': 1368, '11': 1368}.
- Frozen A3-8F shared checkpoints on A3-8G blocks (from frozen receipt, no new scoring): {"ADD2": {"calibrated": {"mean_acc": {"ci95": [0.4997955378738533, 0.5023104939028923], "df": 9, "mean": 0.5010530158883728, "null": 0.75, "p_two": 7.024702300180003e-21, "sd": 0.0017578330537163715, "se": 0.0005558756196072844, "shape_means": [0.5007352941176471, 0.4992647058823529, 0.5018382352941176, 0.4988970588235294, 0.5019736842105262, 0.5034722222222222, 0.4988281249999999, 0.5, 0.5033333333333333, 0.5021875], "t": -447.84656014865976}, "mean_nll": {"ci95": [0.6931471828706204, 0.6931471830049369], "df": 9, "mean": 0.6931471829377787, "null": 0.34657359027997264, "p_two": 1.2644590631292393e-87, "sd": 9.388085096143277e-11, "se": 2.9687731771293594e-11, "shape_means": [0.6931471828800942, 0.6931471830030557, 0.6931471828564714, 0.6931471831477947, 0.6931471828063691, 0.6931471829168864, 0.693147182989663, 0.6931471829145639, 0.6931471829317752, 0.6931471829311125], "t": 11673966718.903181}}, "raw": {"mean_acc": {"ci95": [0.4997955378738533, 0.5023104939028923], "df": 9, "mean": 0.5010530158883728, "null": 0.75, "p_two": 7.024702300180003e-21, "sd": 0.0017578330537163715, "se": 0.0005558756196072844, "shape_means": [0.5007352941176471, 0.4992647058823529, 0.5018382352941176, 0.4988970588235294, 0.5019736842105262, 0.5034722222222222, 0.4988281249999999, 0.5, 0.5033333333333333, 0.5021875], "t": -447.84656014865976}, "mean_nll": {"ci95": [0.6931481105358349, 0.6931481660974183], "df": 9, "mean": 0.6931481383166266, "null": 0.34657359027997264, "p_two": 4.4843285853028936e-64, "sd": 3.8834868858510476e-08, "se": 1.2280663822683636e-08, "shape_means": [0.6931481109279839, 0.6931481611614346, 0.6931481053711751, 0.6931482283360673, 0.6931480909476547, 0.6931481288496425, 0.6931481612216492, 0.6931481226593055, 0.6931481352907747, 0.6931481384005783], "t": 28221157.50750342}}}, "FUSE2": {"calibrated": {"mean_acc": {"ci95": [0.7151196346939717, 0.735595879581914], "df": 9, "mean": 0.7253577571379428, "null": 0.75, "p_two": 0.00040841607744309083, "sd": 0.014311908305517968, "se": 0.004525822790891775, "shape_means": [0.724264705882353, 0.7386029411764706, 0.7172794117647059, 0.7441176470588236, 0.7098684210526314, 0.7392361111111112, 0.7296874999999999, 0.7275, 0.7258333333333333, 0.6971874999999998], "t": -5.444809485614358}, "mean_nll": {"ci95": [1.0099305820188422, 1.1759378471180573], "df": 9, "mean": 1.0929342145684497, "null": 0.34657359027997264, "p_two": 7.821038328295536e-09, "sd": 0.11603107743397023, "se": 0.03669224840547114, "shape_means": [1.0933747960404125, 0.9916834044342723, 1.152042805080443, 0.9939513701862779, 1.1472355971795252, 0.9498154395500034, 1.1170491991044973, 1.045326848723472, 1.0791764243660409, 1.359686261019553], "t": 20.34109809899761}}, "raw": {"mean_acc": {"ci95": [0.7151196346939717, 0.735595879581914], "df": 9, "mean": 0.7253577571379428, "null": 0.75, "p_two": 0.00040841607744309083, "sd": 0.014311908305517968, "se": 0.004525822790891775, "shape_means": [0.724264705882353, 0.7386029411764706, 0.7172794117647059, 0.7441176470588236, 0.7098684210526314, 0.7392361111111112, 0.7296874999999999, 0.7275, 0.7258333333333333, 0.6971874999999998], "t": -5.444809485614358}, "mean_nll": {"ci95": [2.8085651550669395, 3.2924508120882736], "df": 9, "mean": 3.0505079835776066, "null": 0.34657359027997264, "p_two": 1.1396471559995466e-09, "sd": 0.33821275295074676, "se": 0.10695226330401936, "shape_means": [3.022333881902225, 2.752837113159097, 3.2054933222928987, 2.7795186776913363, 3.198343562679283, 2.6407487332036075, 3.1687913690798526, 2.8920634027494936, 3.011950216022482, 3.832999556995792], "t": 25.28169399848519}}}}

## 2. Factual A3-8F vs A3-8G differences

| Dimension | A3-8F | A3-8G |
|---|---|---|
| Image inventory | Shared content cache 25,999 images; roles {'calibration': 4842, 'evaluation': 2000, 'fit': 14354, 'selection': 4803}; used images by role {'calibration': 4772, 'evaluation': 1936, 'fit': 14292, 'selection': 4736}; {'calibration': 1193, 'evaluation': 484, 'fit': 3573, 'selection': 1184} rectangles | Same 25,999-image cache; used images by role {'calibration': 4200, 'evaluation': 1368, 'fit': 13720, 'selection': 4160}; {'calibration': 525, 'evaluation': 171, 'fit': 1715, 'selection': 520} blocks |
| Role image overlap | A3-8F vs A3-8G within role: {'calibration': 4168, 'evaluation': 1337, 'fit': 13683, 'selection': 4118}, total 23306 | same |
| Standardization | fit unique images 14292 | fit unique images 13720; mu max diff 0.00568092, sd max diff 0.00648129 |
| Support / rows | 2 tasks x 4 pair positions x 2 slot orientations = 16 rows/rectangle; supports color states {01->0,11->1}, texture {10->0,11->1}; state00 absent; shared model trained on mixed rows; total rows 102944, eval rows 7744 | 16 cross-render pairs x 2 slot orientations = 32 identical rows/block shared by both targets; balanced states 00/01/10/11 8 rows each; color target y=color_diff, texture target y=texture_diff; total rows 93792, eval rows per target 5472 |
| Architecture | same A3-8B ArmModel; ADD2 74,244 params; FUSE2 82,370 params | same |
| Supervision / models | one binary y per row on task-specific supports; task rows mixed; no task ID input; 10 selected: 2 arms x5 seeds shared task-agnostic binary classifier; 20 candidates | separate target classifiers on identical rows; labels y_color_diff or y_texture_diff; no target metadata/task ID input; 20 selected: 4 classifiers (ADD2/FUSE2 x color/texture) x5 seeds; 40 candidates |
| Optimization | AdamW wd=1e-4; lr grid [0.001,0.003]; batch256; max_epochs100; patience20; seeds [42,1027,3407,67,666]; CPU 4 threads | same |
| Budget / selected | candidates 20, selected 10, summary {'epoch_max': 52, 'epoch_min': 5, 'lr_set': [0.001, 0.003], 'n': 10, 'temp_max': 20.085536011176238, 'temp_min': 1.8719406324254528}, training elapsed 617.7569591999054 | candidates 40, selected 20, summary {'epoch_max': 100, 'epoch_min': 9, 'lr_set': [0.001, 0.003], 'n': 20, 'temp_max': 20.08553601338191, 'temp_min': 1.417755711794939}, training elapsed 1582.0167350769043 |
| Evaluation / endpoints | 484 rectangles / 7,744 rows; 2 tasks x 8 rows/rect; primary raw U(FUSE2) per task vs 0, shape t df9, Bonferroni m=2, margin0.01; ADD2/FUSE2 only; verdict A3_8F_PRIMARY_SUPPORTED_BOTH_TASKS | 171 blocks / 5,472 rows per target; 32 identical rows/block; primary P1/P2 U(FUSE2) per target vs0 and P3 equal-task mean vs shared ceiling ln2/2; shape t df9, Bonferroni m=3, margin0.01; separate ADD2/FUSE2 per target; verdict A3_8G_TARGET_SPECIFIC_UTILITY_SUPPORTED |

## 3. Reusable artifacts for a matched factorial experiment (inventory only; experiment NOT executed)

| Path | Artifact | Bytes/files/hash |
|---|---|---|
| `private:paper_a-a3_8f/coMM_content_unique_features_private_v1.npz` | content-unique CoMM feature cache (25,999 x 512 + image hashes/attrs/source_seed) | 60111194 |
| `private:paper_a-a3_8f/content_hash_origin_private_v1.json` | origin mapping content hash -> cached seed/split/filename/attrs | 3917273 |
| `private:paper_a-a3_8f/quartets` | A3-8F fit/selection/calibration/evaluation rectangle manifests (4 files; 484 eval rects/7,744 rows) | 4 |
| `private:paper_a-a3_8g/blocks` | A3-8G fit/selection/calibration/evaluation fully-crossed block manifests (4 files; 171 eval blocks/5,472 rows) | 4 |
| `private:paper_a-a3_8f/standardization_fit_unique_private_v1.npz` | A3-8F fit-only standardization | 46bd985d876478c4141edf7d8a41748688e6cea88ce4fbac5a9c49cc32fbb85c |
| `private:paper_a-a3_8g/standardization_fit_unique_private_v1.npz` | A3-8G fit-only standardization | bbfda61884a65bdfb0920b51f5e5d2cff7087040cbaf8d25ef38efcda4e340c1 |
| `private:paper_a-a3_8f/selected` | A3-8F selected scores/metas (10 models: ADD2/FUSE2 x5 seeds) | 20 |
| `private:paper_a-a3_8g/selected` | A3-8G selected scores/metas (20 models: 4 classifiers x5 seeds) | 40 |
| `private:paper_a-a3_8f/models` | A3-8F selected checkpoints (10) | 10 |
| `private:paper_a-a3_8g/models` | A3-8G selected checkpoints (20) | 20 |
| `acmmm/paper_a/A3_8F_FROZEN_PROTOCOL.json` | A3-8F frozen protocol/endpoints/verdict rules | 0e3f818a5743958e3cb0e2ec3b7d768d043416570fbd5350f97990d8f725f4d2 |
| `acmmm/paper_a/A3_8G_FROZEN_PROTOCOL.json` | A3-8G frozen protocol/endpoints/verdict rules | 96dcd951fd09c530bb1aa7aa06878575968faab41da5146150c02021c9d0fd1e |
| `acmmm/paper_a/a3_8b_core.py` | shared ArmModel architecture implementation | 195cbe976ae8223e95983416d0ab0c83f653f80d887bdf67c54d69394388330d |
| `receipts/A3_8G_AUDIT_RECEIPT.json` | A3-8F conjunction/shared-model audit certificate | 7a66bec9689f808b27dadb639a421c7cc8c37b0cfe49baa95396e4d845416b44 |
