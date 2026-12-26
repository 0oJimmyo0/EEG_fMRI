# P6-C — Scientific Decision Report (Bounded Descriptive Pretraining Controls)

Created `2026-12-20T22:16:41Z`. Config SHA-256 `8b756135af0822361abe73dd50dd14c26ed57bc33cdfa0da1755c4820c8e77b8`; pre-access freeze SHA-256 `3e5f8d7d0ad1f2d21ef9b1fd90c765d230b95d5e69e37b074c68ad22d914c511`; independent replay `INDEPENDENT_REPLAY_PASS` (receipt SHA-256 `c8c33f978fbaf0291fde487a0076245460e570604dd418042fd5d49b48f7bff4`).

## Scope and decision frame

- Bounded P6-C scope: architecture-matched **fully random downstream** encoders for **F1 CBraMod** and **F2 LaBraM Base**, seeds `[11,23,47,89,137]`, on the existing 12-participant/15-training-scan NeuroBOLT discovery cohort; 192 P6-C allocations (4 outer folds ×12 draws × budgets B1440/B720 × N3/N9), Arms A (13-alpha nested selection) and C (fixed effective df ρ=0.01); 3,840 random outer fits / 5,760 inner partitions / 78,720 Ridge solves-or-equivalent; pretrained P6-B1 F1_ordered/F2_ordered reused read-only after identity/denominator/rescoring checks (16 condition groups, no refit).

- Definitions: participant condition value averages held scans then 12 draws; `G_a(b) = NMSE(B,N3) - NMSE(B,N9)`; `J = G_pretrained - mean_seed(G_random)` with the five seeds averaged within participant first; per-seed `G_random` and `J_seed = G_pretrained - G_random_seed` are reported descriptively. Seeds are repeated initialization controls, not participants; no seed selection, no n=60 inflation, no confirmatory p-value/FWER gate, no causal/external/generalization claim. All seeds and negative/contradictory findings are reported without post-hoc rescue.

## Primary pretraining-control contrasts (G, per-seed G_random, J)

| Arch | Budget | Arm | G_pretrained mean (SD) | G_pretrained range | seed G_random means | seed J_seed means | J mean (SD) | J sorted participant values | participant negative/12 | J fold means u0..u3 | J per-draw range | J leave-one-seed-out range |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F1 | B1440 | A | 0.0124805 (0.02871) | [-0.0608372, 0.0631608] | 0.015426, 0.013815, 0.012054, 0.012689, 0.013621 | -0.0029456, -0.0013349, 0.00042693, -0.00020842, -0.001141 | -0.00104061 (0.0247) | [-0.060855, -0.02268, -0.015733, -0.011986, -0.00081295, 0.0013074, 0.0017971, 0.0095626, 0.016043, 0.019599, 0.020118, 0.031152] | 5/12 | -0.013896, 0.007034, -0.0096169, 0.012316 | [-0.02748, 0.016415] | [-0.0014075, -0.00056436] |
| F1 | B1440 | C | 0.00230948 (0.004095) | [-0.00730399, 0.00636469] | 0.0056799, 0.0022509, 0.003242, 0.00264, 0.0017254 | -0.0033704, 5.8576e-05, -0.00093249, -0.00033049, 0.00058413 | -0.000798142 (0.003522) | [-0.0090914, -0.0030619, -0.0025004, -0.0017886, -0.0012487, -0.0011165, -0.00064542, 9.6492e-05, 0.00017269, 0.00097638, 0.0035471, 0.0050825] | 7/12 | 0.00014248, -0.0017965, -0.0017525, 0.00021401 | [-0.0065843, 0.0047517] | [-0.0011437, -0.00015507] |
| F1 | B720 | A | -0.00225432 (0.01633) | [-0.0391131, 0.0306559] | 0.0054207, 0.0015819, 4.362e-05, 0.0030971, -5.4439e-05 | -0.007675, -0.0038363, -0.0022979, -0.0053514, -0.0021999 | -0.0042721 (0.01419) | [-0.040193, -0.01911, -0.011942, -0.0087094, -0.0010953, -0.00077662, -0.00061307, 0.0011462, 0.0061387, 0.0066925, 0.0081552, 0.0090415] | 7/12 | -0.008153, 0.001583, -0.0099686, -0.00054983 | [-0.052934, 0.056195] | [-0.0047902, -0.0034214] |
| F1 | B720 | C | -0.00505959 (0.005056) | [-0.0124214, 0.00233586] | -0.0017494, -0.0024214, -0.0028085, -0.0022702, -0.0023482 | -0.0033101, -0.0026382, -0.0022511, -0.0027894, -0.0027114 | -0.00274004 (0.003465) | [-0.0084786, -0.0073702, -0.0055956, -0.0041916, -0.003615, -0.0026861, -0.0026266, -0.0023134, -0.001308, 0.00030326, 0.0021397, 0.0028616] | 9/12 | 0.00026991, -0.0035317, -0.0036006, -0.0040977 | [-0.005918, 0.0023495] | [-0.0028623, -0.0025975] |
| F2 | B1440 | A | 0.0181169 (0.01889) | [-0.00923652, 0.0582653] | 0.0089006, 0.012872, 0.022076, 0.013652, 0.018282 | 0.0092163, 0.005245, -0.0039589, 0.0044654, -0.00016558 | 0.00296045 (0.009807) | [-0.013297, -0.0089133, -0.0036317, -0.0024592, -0.00010581, 0.0015319, 0.0035609, 0.0077695, 0.0084528, 0.0085258, 0.010449, 0.023643] | 5/12 | -0.0026039, 0.0016404, 0.007181, 0.0056242 | [-0.0097785, 0.013152] | [0.0013965, 0.0046903] |
| F2 | B1440 | C | 0.00132128 (0.001945) | [-0.00374643, 0.00326361] | 0.00055229, 0.0025003, 0.0024822, 0.00093, 0.0024106 | 0.00076899, -0.001179, -0.0011609, 0.00039128, -0.0010893 | -0.000453791 (0.002436) | [-0.0063987, -0.0028852, -0.0016282, -0.00092949, -0.00065177, -0.00020912, 0.00019703, 0.00058181, 0.00065687, 0.0010959, 0.0015512, 0.003174] | 6/12 | 0.001054, -0.0014888, -0.0023103, 0.00092997 | [-0.0070248, 0.0036026] | [-0.00075949, -0.00027249] |
| F2 | B720 | A | 0.000708419 (0.0103) | [-0.0144987, 0.0139563] | 0.00034163, -0.0026032, 0.0052311, 0.0040348, 0.0014287 | 0.00036679, 0.0033116, -0.0045227, -0.0033264, -0.00072033 | -0.000978212 (0.0159) | [-0.029153, -0.02909, -0.0096066, -0.0056313, -0.0043231, -0.0026651, 0.0052593, 0.0066815, 0.009899, 0.010331, 0.017715, 0.018845] | 6/12 | -0.0011994, 0.0067698, -0.016115, 0.0066316 | [-0.016624, 0.026193] | [-0.0020507, -9.2092e-05] |
| F2 | B720 | C | -0.00394936 (0.003422) | [-0.0116682, 0.000472625] | -0.0031474, -0.0039746, -0.0027159, -0.0028092, -0.0031118 | -0.00080198, 2.525e-05, -0.0012335, -0.0011401, -0.00083755 | -0.000797583 (0.002939) | [-0.0056622, -0.005201, -0.0038559, -0.0035555, -0.00029105, 0.00055195, 0.00062659, 0.00069908, 0.0012025, 0.0013867, 0.0015144, 0.0030134] | 5/12 | -0.0015977, -0.0012412, -0.0022616, 0.0019101 | [-0.0067415, 0.002783] | [-0.0010033, -0.00068861] |

- Seed sensitivity (descriptive): seed J_seed mean SD/range across the five seeds: F1/B1440/A: SD `0.001282`, range `[-0.0029456, 0.00042693]`; F1/B1440/C: SD `0.001541`, range `[-0.0033704, 0.00058413]`; F1/B720/A: SD `0.002298`, range `[-0.007675, -0.0021999]`; F1/B720/C: SD `0.00038`, range `[-0.0033101, -0.0022511]`; F2/B1440/A: SD `0.005106`, range `[-0.0039589, 0.0092163]`; F2/B1440/C: SD `0.0009538`, range `[-0.001179, 0.00076899]`; F2/B720/A: SD `0.003097`, range `[-0.0045227, 0.0033116]`; F2/B720/C: SD `0.0004965`, range `[-0.0012335, 2.525e-05]`. No seed was excluded or selected.

## Absolute performance at N3/N9 (NMSE / Pearson r / evaluation-mean R²) and pretrained-minus-random differences

| Arch | Budget | Arm | N | Pretrained NMSE | Pretrained r | Pretrained R² | mean-seed random NMSE | mean-seed random r | mean-seed random R² | pre-minus-mean-random NMSE | pre-minus-mean-random r | pre-minus-mean-random R² |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F1 | B1440 | A | N3 | 0.970138 | 0.254401 | 0.0299869 | 0.980371 | 0.179835 | 0.0198818 | -0.0102329 | 0.0745665 | 0.0101052 |
| F1 | B1440 | A | N9 | 0.957658 | 0.266477 | 0.042012 | 0.96685 | 0.194342 | 0.0332508 | -0.00919233 | 0.0721356 | 0.00876115 |
| F1 | B1440 | C | N3 | 0.953292 | 0.254663 | 0.0467352 | 0.97333 | 0.180933 | 0.0270532 | -0.0200375 | 0.0737309 | 0.019682 |
| F1 | B1440 | C | N9 | 0.950983 | 0.268671 | 0.0490729 | 0.970222 | 0.196297 | 0.0301566 | -0.0192393 | 0.0723745 | 0.0189163 |
| F1 | B720 | A | N3 | 0.977553 | 0.238123 | 0.0226195 | 0.988705 | 0.163154 | 0.0116681 | -0.011152 | 0.0749691 | 0.0109514 |
| F1 | B720 | A | N9 | 0.979807 | 0.241598 | 0.0201791 | 0.986687 | 0.166305 | 0.0136747 | -0.00687988 | 0.0752931 | 0.00650438 |
| F1 | B720 | C | N3 | 0.969445 | 0.239059 | 0.0308612 | 0.984084 | 0.163377 | 0.0164535 | -0.0146389 | 0.0756823 | 0.0144077 |
| F1 | B720 | C | N9 | 0.974505 | 0.242961 | 0.0258567 | 0.986403 | 0.168231 | 0.0141168 | -0.0118989 | 0.0747294 | 0.0117399 |
| F2 | B1440 | A | N3 | 0.978157 | 0.216917 | 0.0221103 | 0.968171 | 0.209445 | 0.0318716 | 0.00998555 | 0.0074717 | -0.0097613 |
| F2 | B1440 | A | N9 | 0.96004 | 0.233361 | 0.0400408 | 0.953014 | 0.218884 | 0.0468178 | 0.0070251 | 0.0144768 | -0.00677705 |
| F2 | B1440 | C | N3 | 0.96847 | 0.218997 | 0.0318723 | 0.966012 | 0.212636 | 0.034298 | 0.00245854 | 0.00636074 | -0.00242569 |
| F2 | B1440 | C | N9 | 0.967149 | 0.234219 | 0.0332124 | 0.964237 | 0.226787 | 0.0360624 | 0.00291234 | 0.00743211 | -0.00284998 |
| F2 | B720 | A | N3 | 0.987753 | 0.19209 | 0.0126497 | 0.978039 | 0.197564 | 0.022097 | 0.00971408 | -0.00547452 | -0.00944728 |
| F2 | B720 | A | N9 | 0.987045 | 0.196781 | 0.0133749 | 0.976352 | 0.198918 | 0.0238012 | 0.0106923 | -0.00213737 | -0.0104263 |
| F2 | B720 | C | N3 | 0.982232 | 0.193716 | 0.0183012 | 0.978677 | 0.201539 | 0.021797 | 0.00355515 | -0.00782247 | -0.00349584 |
| F2 | B720 | C | N9 | 0.986181 | 0.197729 | 0.0143668 | 0.981828 | 0.206711 | 0.0186451 | 0.00435273 | -0.008982 | -0.00427828 |

- Full per-seed absolute metric means, seed ranges/SDs, all 13 metric summaries (including raw MSE, bias, prediction/target variance, budget-local NMSE, MSE decomposition terms B2/A2/U/S2/R) and sorted participant values are in `P6C_SCIENTIFIC_RESULTS.json` (`analysis_results.architectures.*.budgets.*.arms.*.absolute_metrics`); per-seed pretrained-minus-random differences and ranges/SDs are recorded there as well.

## Diagnostics: alpha boundaries, achieved df, prediction variance, constant/weak predictions

| Arch | Budget | Arm | N | Encoder | alpha boundary lower/1e3/1e4/1e5/interior | achieved df min..max (median) | df/n_fit range | constant/near-constant/weak roi fraction |
|---|---|---|---|---|---|---|---|---|
| F1 | B1440 | A | N3 | pretrained | 0/3/0/0/48 | 0.7717..43.42 (6.676) | [0.0005359, 0.03015] | constant/near/weak=0/0/0.0883 |
| F1 | B1440 | A | N3 | random_seed11 | 0/5/0/0/48 | 0.7746..41.16 (6.857) | [0.000538, 0.02858] | constant/near/weak=0/0/0.116 |
| F1 | B1440 | A | N3 | random_seed23 | 0/4/0/0/48 | 0.7836..41.17 (38.47) | [0.0005441, 0.02859] | constant/near/weak=0/0/0.175 |
| F1 | B1440 | A | N3 | random_seed47 | 0/7/0/1/47 | 0.007998..39.39 (6.709) | [5.554e-06, 0.02735] | constant/near/weak=0/0/0.145 |
| F1 | B1440 | A | N3 | random_seed89 | 0/3/0/0/48 | 0.7811..41.71 (7.012) | [0.0005424, 0.02897] | constant/near/weak=0/0/0.144 |
| F1 | B1440 | A | N3 | random_seed137 | 0/2/0/0/48 | 0.786..41.58 (7.037) | [0.0005458, 0.02888] | constant/near/weak=0/0/0.155 |
| F1 | B1440 | A | N9 | pretrained | 0/0/0/0/48 | 6.624..41.33 (38.72) | [0.0046, 0.0287] | constant/near/weak=0/0/0.0852 |
| F1 | B1440 | A | N9 | random_seed11 | 0/0/0/0/48 | 6.596..40.5 (39.34) | [0.004581, 0.02812] | constant/near/weak=0/0/0.096 |
| F1 | B1440 | A | N9 | random_seed23 | 0/0/0/0/48 | 6.898..40.93 (40.26) | [0.00479, 0.02842] | constant/near/weak=0/0/0.147 |
| F1 | B1440 | A | N9 | random_seed47 | 0/0/0/0/48 | 6.489..38.75 (37.3) | [0.004506, 0.02691] | constant/near/weak=0/0/0.136 |
| F1 | B1440 | A | N9 | random_seed89 | 0/0/0/0/48 | 6.863..41.44 (40.62) | [0.004766, 0.02878] | constant/near/weak=0/0/0.124 |
| F1 | B1440 | A | N9 | random_seed137 | 0/0/0/0/48 | 6.956..41.6 (40.6) | [0.00483, 0.02889] | constant/near/weak=0/0/0.137 |
| F1 | B1440 | C | N3 | pretrained | 0/0/0/0/48 | 14.4..14.4 (14.4) | [0.01, 0.01] | constant/near/weak=0/0/0.0873 |
| F1 | B1440 | C | N3 | random_seed11 | 0/0/0/0/48 | 14.4..14.4 (14.4) | [0.01, 0.01] | constant/near/weak=0/0/0.117 |
| F1 | B1440 | C | N3 | random_seed23 | 0/0/0/0/48 | 14.4..14.4 (14.4) | [0.01, 0.01] | constant/near/weak=0/0/0.176 |
| F1 | B1440 | C | N3 | random_seed47 | 0/0/0/0/48 | 14.4..14.4 (14.4) | [0.01, 0.01] | constant/near/weak=0/0/0.142 |
| F1 | B1440 | C | N3 | random_seed89 | 0/0/0/0/48 | 14.4..14.4 (14.4) | [0.01, 0.01] | constant/near/weak=0/0/0.138 |
| F1 | B1440 | C | N3 | random_seed137 | 0/0/0/0/48 | 14.4..14.4 (14.4) | [0.01, 0.01] | constant/near/weak=0/0/0.151 |
| F1 | B1440 | C | N9 | pretrained | 0/0/0/0/48 | 14.4..14.4 (14.4) | [0.01, 0.01] | constant/near/weak=0/0/0.0821 |
| F1 | B1440 | C | N9 | random_seed11 | 0/0/0/0/48 | 14.4..14.4 (14.4) | [0.01, 0.01] | constant/near/weak=0/0/0.0893 |
| F1 | B1440 | C | N9 | random_seed23 | 0/0/0/0/48 | 14.4..14.4 (14.4) | [0.01, 0.01] | constant/near/weak=0/0/0.147 |
| F1 | B1440 | C | N9 | random_seed47 | 0/0/0/0/48 | 14.4..14.4 (14.4) | [0.01, 0.01] | constant/near/weak=0/0/0.129 |
| F1 | B1440 | C | N9 | random_seed89 | 0/0/0/0/48 | 14.4..14.4 (14.4) | [0.01, 0.01] | constant/near/weak=0/0/0.116 |
| F1 | B1440 | C | N9 | random_seed137 | 0/0/0/0/48 | 14.4..14.4 (14.4) | [0.01, 0.01] | constant/near/weak=0/0/0.135 |
| F1 | B720 | A | N3 | pretrained | 0/3/0/0/48 | 0.7699..42.3 (6.586) | [0.001069, 0.05875] | constant/near/weak=0/0/0.112 |
| F1 | B720 | A | N3 | random_seed11 | 0/7/0/1/47 | 0.007999..39.46 (6.77) | [1.111e-05, 0.0548] | constant/near/weak=0/0/0.129 |
| F1 | B720 | A | N3 | random_seed23 | 0/7/0/1/47 | 0.007999..39.56 (6.86) | [1.111e-05, 0.05494] | constant/near/weak=0/0/0.198 |
| F1 | B720 | A | N3 | random_seed47 | 0/9/0/3/45 | 0.007998..38.05 (6.517) | [1.111e-05, 0.05284] | constant/near/weak=0/0/0.164 |
| F1 | B720 | A | N3 | random_seed89 | 0/1/0/2/46 | 0.007998..40.33 (6.927) | [1.111e-05, 0.05602] | constant/near/weak=0/0/0.167 |
| F1 | B720 | A | N3 | random_seed137 | 0/4/0/1/47 | 0.007999..40.21 (6.943) | [1.111e-05, 0.05585] | constant/near/weak=0/0/0.188 |
| F1 | B720 | A | N9 | pretrained | 0/0/0/0/48 | 6.437..40.48 (6.708) | [0.008941, 0.05622] | constant/near/weak=0/0/0.106 |
| F1 | B720 | A | N9 | random_seed11 | 0/1/0/0/48 | 0.7779..40 (6.7) | [0.00108, 0.05555] | constant/near/weak=0/0/0.125 |
| F1 | B720 | A | N9 | random_seed23 | 0/3/0/1/47 | 0.007998..40.41 (6.916) | [1.111e-05, 0.05612] | constant/near/weak=0/0/0.2 |
| F1 | B720 | A | N9 | random_seed47 | 0/5/0/0/48 | 0.7741..38.51 (6.605) | [0.001075, 0.05349] | constant/near/weak=0/0/0.169 |
| F1 | B720 | A | N9 | random_seed89 | 0/1/0/2/46 | 0.007998..40.71 (6.893) | [1.111e-05, 0.05654] | constant/near/weak=0/0/0.164 |
| F1 | B720 | A | N9 | random_seed137 | 0/3/1/1/47 | 0.007999..40.89 (6.954) | [1.111e-05, 0.0568] | constant/near/weak=0/0/0.186 |
| F1 | B720 | C | N3 | pretrained | 0/0/0/0/48 | 7.2..7.2 (7.2) | [0.01, 0.01] | constant/near/weak=0/0/0.111 |
| F1 | B720 | C | N3 | random_seed11 | 0/0/0/0/48 | 7.2..7.2 (7.2) | [0.01, 0.01] | constant/near/weak=0/0/0.126 |
| F1 | B720 | C | N3 | random_seed23 | 0/0/0/0/48 | 7.2..7.2 (7.2) | [0.01, 0.01] | constant/near/weak=0/0/0.197 |
| F1 | B720 | C | N3 | random_seed47 | 0/0/0/0/48 | 7.2..7.2 (7.2) | [0.01, 0.01] | constant/near/weak=0/0/0.161 |
| F1 | B720 | C | N3 | random_seed89 | 0/0/0/0/48 | 7.2..7.2 (7.2) | [0.01, 0.01] | constant/near/weak=0/0/0.162 |
| F1 | B720 | C | N3 | random_seed137 | 0/0/0/0/48 | 7.2..7.2 (7.2) | [0.01, 0.01] | constant/near/weak=0/0/0.184 |
| F1 | B720 | C | N9 | pretrained | 0/0/0/0/48 | 7.2..7.2 (7.2) | [0.01, 0.01] | constant/near/weak=0/0/0.104 |
| F1 | B720 | C | N9 | random_seed11 | 0/0/0/0/48 | 7.2..7.2 (7.2) | [0.01, 0.01] | constant/near/weak=0/0/0.121 |
| F1 | B720 | C | N9 | random_seed23 | 0/0/0/0/48 | 7.2..7.2 (7.2) | [0.01, 0.01] | constant/near/weak=0/0/0.197 |
| F1 | B720 | C | N9 | random_seed47 | 0/0/0/0/48 | 7.2..7.2 (7.2) | [0.01, 0.01] | constant/near/weak=0/0/0.164 |
| F1 | B720 | C | N9 | random_seed89 | 0/0/0/0/48 | 7.2..7.2 (7.2) | [0.01, 0.01] | constant/near/weak=0/0/0.16 |
| F1 | B720 | C | N9 | random_seed137 | 0/0/0/0/48 | 7.2..7.2 (7.2) | [0.01, 0.01] | constant/near/weak=0/0/0.182 |
| F2 | B1440 | A | N3 | pretrained | 0/3/0/0/48 | 0.7706..45.36 (6.965) | [0.0005352, 0.0315] | constant/near/weak=0/0/0.126 |
| F2 | B1440 | A | N3 | random_seed11 | 0/1/0/0/48 | 0.7962..59.3 (57.42) | [0.0005529, 0.04118] | constant/near/weak=0/0/0.128 |
| F2 | B1440 | A | N3 | random_seed23 | 0/1/0/0/48 | 0.7917..54.88 (28.15) | [0.0005498, 0.03811] | constant/near/weak=0/0/0.12 |
| F2 | B1440 | A | N3 | random_seed47 | 0/1/0/0/48 | 0.7903..55.91 (28.48) | [0.0005488, 0.03883] | constant/near/weak=0/0/0.109 |
| F2 | B1440 | A | N3 | random_seed89 | 0/0/0/0/48 | 7.323..53.83 (50.23) | [0.005085, 0.03738] | constant/near/weak=0/0/0.126 |
| F2 | B1440 | A | N3 | random_seed137 | 0/0/1/0/48 | 0.07994..54.28 (7.431) | [5.551e-05, 0.0377] | constant/near/weak=0/0/0.115 |
| F2 | B1440 | A | N9 | pretrained | 0/0/0/0/48 | 6.818..44.65 (43.36) | [0.004735, 0.03101] | constant/near/weak=0/0/0.109 |
| F2 | B1440 | A | N9 | random_seed11 | 0/0/0/0/48 | 57.48..59 (58.19) | [0.03991, 0.04097] | constant/near/weak=0/0/0.12 |
| F2 | B1440 | A | N9 | random_seed23 | 0/0/0/0/48 | 7.311..54.03 (52.45) | [0.005077, 0.03752] | constant/near/weak=0/0/0.114 |
| F2 | B1440 | A | N9 | random_seed47 | 0/0/0/0/48 | 50.85..54.17 (52.41) | [0.03531, 0.03761] | constant/near/weak=0/0/0.0956 |
| F2 | B1440 | A | N9 | random_seed89 | 0/0/0/0/48 | 7.418..52.87 (51.62) | [0.005151, 0.03672] | constant/near/weak=0/0/0.114 |
| F2 | B1440 | A | N9 | random_seed137 | 0/0/0/0/48 | 7.111..54.63 (51.88) | [0.004938, 0.03794] | constant/near/weak=0/0/0.0998 |
| F2 | B1440 | C | N3 | pretrained | 0/0/0/0/48 | 14.4..14.4 (14.4) | [0.01, 0.01] | constant/near/weak=0/0/0.121 |
| F2 | B1440 | C | N3 | random_seed11 | 0/0/0/0/48 | 14.4..14.4 (14.4) | [0.01, 0.01] | constant/near/weak=0/0/0.124 |
| F2 | B1440 | C | N3 | random_seed23 | 0/0/0/0/48 | 14.4..14.4 (14.4) | [0.01, 0.01] | constant/near/weak=0/0/0.12 |
| F2 | B1440 | C | N3 | random_seed47 | 0/0/0/0/48 | 14.4..14.4 (14.4) | [0.01, 0.01] | constant/near/weak=0/0/0.107 |
| F2 | B1440 | C | N3 | random_seed89 | 0/0/0/0/48 | 14.4..14.4 (14.4) | [0.01, 0.01] | constant/near/weak=0/0/0.121 |
| F2 | B1440 | C | N3 | random_seed137 | 0/0/0/0/48 | 14.4..14.4 (14.4) | [0.01, 0.01] | constant/near/weak=0/0/0.116 |
| F2 | B1440 | C | N9 | pretrained | 0/0/0/0/48 | 14.4..14.4 (14.4) | [0.01, 0.01] | constant/near/weak=0/0/0.108 |
| F2 | B1440 | C | N9 | random_seed11 | 0/0/0/0/48 | 14.4..14.4 (14.4) | [0.01, 0.01] | constant/near/weak=0/0/0.109 |
| F2 | B1440 | C | N9 | random_seed23 | 0/0/0/0/48 | 14.4..14.4 (14.4) | [0.01, 0.01] | constant/near/weak=0/0/0.108 |
| F2 | B1440 | C | N9 | random_seed47 | 0/0/0/0/48 | 14.4..14.4 (14.4) | [0.01, 0.01] | constant/near/weak=0/0/0.0852 |
| F2 | B1440 | C | N9 | random_seed89 | 0/0/0/0/48 | 14.4..14.4 (14.4) | [0.01, 0.01] | constant/near/weak=0/0/0.108 |
| F2 | B1440 | C | N9 | random_seed137 | 0/0/0/0/48 | 14.4..14.4 (14.4) | [0.01, 0.01] | constant/near/weak=0/0/0.101 |
| F2 | B720 | A | N3 | pretrained | 0/5/0/6/42 | 0.007998..43.83 (6.896) | [1.111e-05, 0.06088] | constant/near/weak=0/0/0.159 |
| F2 | B720 | A | N3 | random_seed11 | 0/4/0/1/47 | 0.007999..57.31 (7.623) | [1.111e-05, 0.0796] | constant/near/weak=0/0/0.148 |
| F2 | B720 | A | N3 | random_seed23 | 0/2/0/0/48 | 0.79..52.37 (7.383) | [0.001097, 0.07273] | constant/near/weak=0/0/0.129 |
| F2 | B720 | A | N3 | random_seed47 | 0/3/0/0/48 | 0.7889..52.87 (7.407) | [0.001096, 0.07343] | constant/near/weak=0/0/0.127 |
| F2 | B720 | A | N3 | random_seed89 | 0/2/0/0/48 | 0.7941..51.5 (7.45) | [0.001103, 0.07153] | constant/near/weak=0/0/0.145 |
| F2 | B720 | A | N3 | random_seed137 | 0/2/0/1/47 | 0.007999..54.77 (7.167) | [1.111e-05, 0.07607] | constant/near/weak=0/0/0.133 |
| F2 | B720 | A | N9 | pretrained | 0/3/0/4/44 | 0.007998..43.25 (6.852) | [1.111e-05, 0.06008] | constant/near/weak=0/0/0.142 |
| F2 | B720 | A | N9 | random_seed11 | 0/1/0/1/47 | 0.008..57.09 (55.23) | [1.111e-05, 0.07929] | constant/near/weak=0/0/0.153 |
| F2 | B720 | A | N9 | random_seed23 | 0/0/0/0/48 | 7.198..51.64 (7.366) | [0.009997, 0.07172] | constant/near/weak=0/0/0.13 |
| F2 | B720 | A | N9 | random_seed47 | 0/2/0/0/48 | 0.792..52.84 (49.5) | [0.0011, 0.07339] | constant/near/weak=0/0/0.13 |
| F2 | B720 | A | N9 | random_seed89 | 0/0/0/0/48 | 7.285..51.57 (7.468) | [0.01012, 0.07163] | constant/near/weak=0/0/0.142 |
| F2 | B720 | A | N9 | random_seed137 | 0/3/0/0/48 | 0.7799..52.8 (7.265) | [0.001083, 0.07333] | constant/near/weak=0/0/0.14 |
| F2 | B720 | C | N3 | pretrained | 0/0/0/0/48 | 7.2..7.2 (7.2) | [0.01, 0.01] | constant/near/weak=0/0/0.155 |
| F2 | B720 | C | N3 | random_seed11 | 0/0/0/0/48 | 7.2..7.2 (7.2) | [0.01, 0.01] | constant/near/weak=0/0/0.141 |
| F2 | B720 | C | N3 | random_seed23 | 0/0/0/0/48 | 7.2..7.2 (7.2) | [0.01, 0.01] | constant/near/weak=0/0/0.128 |
| F2 | B720 | C | N3 | random_seed47 | 0/0/0/0/48 | 7.2..7.2 (7.2) | [0.01, 0.01] | constant/near/weak=0/0/0.117 |
| F2 | B720 | C | N3 | random_seed89 | 0/0/0/0/48 | 7.2..7.2 (7.2) | [0.01, 0.01] | constant/near/weak=0/0/0.139 |
| F2 | B720 | C | N3 | random_seed137 | 0/0/0/0/48 | 7.2..7.2 (7.2) | [0.01, 0.01] | constant/near/weak=0/0/0.132 |
| F2 | B720 | C | N9 | pretrained | 0/0/0/0/48 | 7.2..7.2 (7.2) | [0.01, 0.01] | constant/near/weak=0/0/0.138 |
| F2 | B720 | C | N9 | random_seed11 | 0/0/0/0/48 | 7.2..7.2 (7.2) | [0.01, 0.01] | constant/near/weak=0/0/0.138 |
| F2 | B720 | C | N9 | random_seed23 | 0/0/0/0/48 | 7.2..7.2 (7.2) | [0.01, 0.01] | constant/near/weak=0/0/0.125 |
| F2 | B720 | C | N9 | random_seed47 | 0/0/0/0/48 | 7.2..7.2 (7.2) | [0.01, 0.01] | constant/near/weak=0/0/0.116 |
| F2 | B720 | C | N9 | random_seed89 | 0/0/0/0/48 | 7.2..7.2 (7.2) | [0.01, 0.01] | constant/near/weak=0/0/0.134 |
| F2 | B720 | C | N9 | random_seed137 | 0/0/0/0/48 | 7.2..7.2 (7.2) | [0.01, 0.01] | constant/near/weak=0/0/0.135 |

## All-seed / null / contradictory summary (automatic, descriptive)

- Across the 8 architecture × budget × arm cells, J mean was positive in 1 and negative in 7; participant values were mixed-sign in 8/8 cells; per-seed J_seed means were not uniformly same-sign across all five seeds in 6/8 cells; |J mean| < 0.01 in 8/8 cells. No seed or condition was dropped, and no cell is rescued or suppressed.

- Random-encoder alpha boundary hits (any lower/1e3/1e4/1e5 grid endpoint) occurred in 27/80 random condition groups; exact boundary/df/prediction-variance/constant-weak diagnostics are in `P6C_SCIENTIFIC_RESULTS.json` and summarized above (including per-hit counts, achieved df and df/n_fit ranges).

- Bounded decision: P6-C is technically complete and independently replayed; the descriptive contrasts above characterize whether and how fully random initialization of F1 CBraMod and F2 LaBraM Base reproduces the pretrained P6-B1 representation-allocation interaction on this discovery cohort, with all seeds and contradictory/null patterns retained. No confirmatory, causal, external-validity, four-architecture (F3/F4 blocked), M1/M2 pretraining-specific, or tokenizer-only claim is made. P6-D is **not authorized or executed** here; a bounded proposal is provided separately.

## Mandatory limitations and stop boundary

- F1/F2 only; discovery cohort only; fully random downstream encoding only (LaBraM released forward does not instantiate/load VQ-NSP tokenizer; tokenizer-only control deferred/not primary). Development CLOSED; former locked-test EXPOSED/unavailable; ACM MM isolated; F3/F4 blocked; UBM/Brain-OF limitations and P7-A1a `TECHNICAL_NO_GO` preserved. Seeds are repeated initialization controls; no seed selection/no n=60 inflation; no confirmatory/FWER/causal/external claim. **STOP after P6-C; P6-D/P7 NOT AUTHORIZED.**
