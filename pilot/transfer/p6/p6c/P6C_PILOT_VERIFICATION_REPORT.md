# P6-C — Representative Pre-Scaling Readout Qualification Report

Status: **PASS — decision `PILOT_VERIFICATION_PASS`**. Representative real-cache readout checks after independent cache verification PASS and before scaling the 3,840-fit random matrix. Created `2026-12-20T21:32:13Z`. Config SHA-256 `8b756135af0822361abe73dd50dd14c26ed57bc33cdfa0da1755c4820c8e77b8`; pre-access freeze SHA-256 `3e5f8d7d0ad1f2d21ef9b1fd90c765d230b95d5e69e37b074c68ad22d914c511`; cache verification receipt SHA-256 `449be2f634011d6efd9a1b10a217e4116dd5176635ef9202422aa837903e06fe`.

- Scope: four representative allocations (`u0-d00-B1440-N9, u1-d01-B1440-N3, u2-d02-B720-N9, u3-d03-B720-N3`) spanning B1440/B720 and N3/N9, all 10 random encoders, Arms A/C. Coverage: 40 inner-selection calls covering 120 inner fold partitions, 80 outer fit configurations (Arm A + Arm C), 80 prediction objects, 40 Arm C fixed-df checks, 16 sklearn spot-checks, 2 scan-metric parity checks. All selected alphas matched exactly (`40/40`).

- Worst production-vs-independent parity: scaler mean/scale max abs `0.000e+00`/`0.000e+00`; coefficients `0.000e+00`; intercepts `0.000e+00`; predictions abs/rel `0.000e+00`/`0.000e+00`; selection curves `0.000e+00`; achieved-df `0.000e+00`; Arm C target rel `3.701e-16`; alpha normalized rel `0.000e+00`; sklearn coefficient/intercept/prediction max abs `1.301e-18`/`0.000e+00`/`2.809e-08`; scan metric/diagnostic max abs `0.000e+00`/`0.000e+00`. All within frozen tolerances.

- Runtime wall `164.196` s, CPU `0.045610` allocated core-h, GPU 0; private storage `243,477,381` B; failures 0. Full random-matrix scaling remains contingent on this PASS and cache verification PASS; no methodology changes.
