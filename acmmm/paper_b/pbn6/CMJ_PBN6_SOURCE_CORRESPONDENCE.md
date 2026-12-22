# PB-N6 Official Reference Inspection and Source-to-Implementation Correspondence

**Scope:** descriptive reference inspection only; no competitor reproduction, no claims of exact equivalence, no methodology change. Existing frozen PB-N3C/N3D/N4/N5A/N5B implementations govern WEAR-specific behavior.

Pinned references inspected (public source only, no dataset/checkpoint acquisition):

- WEAR: `https://github.com/mariusbock/wear` @ `65cb6c4fda912dbce9b243e67d8a9bc73f4d87ba`
  - `README.md`: WEAR provides precomputed I3D, inertial and combined per-subject features, 22 participants / 18 activities, first split `wear_split_1.json`; training includes `sbj_1..sbj_17`, validation `sbj_0`.
  - Correspondence: PB-N3B/PB-N3C/PB-N4 frozen data access, retained-block convention, standardized caches, temporal GRU and candidate/reference rollouts govern PB-N6.
  - Deliberate differences: PB-N6 does not reproduce WEAR TAL/backbone training or use raw video; uses frozen PB-N3C temporal backbone checkpoints and cached standardized features; nominal window-end availability retained; upstream I3D receptive-field/optical-flow/normalization provenance remains `UNVERIFIED`.
- Optimal stopping: `https://github.com/HeKrRuTe/OptStopRandNN` @ `061321909cf48e14222508f7732b3b94a90df1ad`, `optimal_stopping/algorithms/backward_induction/backward_induction_pricer.py`
  - Observed semantics: backward recursion from terminal time; continuation value approximates discounted next-step value; `stop` chooses immediate exercise when immediate payoff exceeds continuation value (`immediate_exercise_values > continuation_values`); path/recurrent inputs supported; regression/neural least-squares variants inherit the same backward recursion.
  - Correspondence: PB-N6C C2/C3 use backward induction over decision times `t=K-2..0`, terminal forced acquisition at `K-1`, continuation action `J_{t+1}` and advantage target `D_t=L_{J_{t+1}}-L_t`, acquiring iff predicted advantage `>0`; C1 uses rolling remaining-loss regression with terminal relative loss 0.
  - Deliberate differences: finite K-row block horizon, CE loss targets, deterministic OOF participant folds with auxiliary policies, ridge/MLP recipes fixed by the protocol, no stock-option discounting/randomized-network or ITM filtering; zero predicted advantage waits (ties wait) for C2/C3; final forced acquisition is explicit.
- CAPE: `https://github.com/dzungdinhh/CAPE` @ `cd983aecee5e71fd7059796ee27d487fa88ddbf7`, `cape/deployment.py` and `cape/policy.py`
  - Observed semantics: deployment advances a current time/decision state, builds masked embeddings, selects a plan/action among available future changes, updates masks and next decision times deterministically; saved policy caches include time-specific centroids/plans and scaler arrays with identity hashes; tie/order resolution uses stable deterministic ordering.
  - Correspondence: PB-N6 decision-time-specific models/scalers, deterministic tie rules, saved private parameters with hashes, closed-loop action/mask progression and explicit arrival-time eligibility checks.
  - Deliberate differences: PB-N6 is single-read-per-K-block WEAR model allocation, not multi-modality plan clustering; uses exact ambiguous-specification tie rules frozen in the PB-N6 protocol (`earliest` for C1/oracle, `wait` on zero for C2/C3, `b` on zero predicted pair advantage); no CAPE plan-cache/cluster machinery.
- AdaMML: `https://github.com/IBM-Labs/AdaMML` @ `be50c02188e6b31ca3a25f285b1b538c137d3d5c`, `models/adamml.py`
  - Observed semantics: policy network/router produces per-segment/modality decisions; main network is evaluated with decisions masking modality content; randomized-policy mode samples decisions with a threshold (`rand > rng_threshold`); loss/optimizer/training loop outside this file.
  - Correspondence: PB-N6 evaluates deployable controllers on their own evolving closed-loop histories with one visual authorization per block, separate diagnostic counterfactual path, and label-free policy views.
  - Deliberate differences: PB-N6 is not end-to-end video/segment routing or training; frozen feature caches, single visual-read commitment, ridge/MLP fixed recipes, and no randomized-router training claims.

Inspection hygiene: source files fetched over HTTPS into transient shell output only; no external source files, datasets or checkpoints were stored or committed. Reference inspection bytes are recorded in the resource ledger as temporary reference source.
