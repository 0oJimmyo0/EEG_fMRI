# GT-0 Component-to-Source Mapping & Frozen Experimental Protocol

**Date:** 2026-12-17  
**Branch / Worktree:** `codex/acmmm-mm11`  
**Stage:** `GT-0` — Granularity-Aware Cross-Modal Transfer: Implementation Qualification (Synthetic Only)

---

## 1. Component-to-Source Mapping (Task A)

All upstream reference repositories were acquired read-only (`--depth 1`) outside the Git worktree under `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/gt0-refs` (`109 MB` total).

| Component | Upstream Repository | Pinned Commit SHA | File & Symbol | Input / Output Contract | License | Adaptation / Label |
|---|---|---|---|---|---|---|
| **Logit KD Loss** | `Gray-OREO/MST-Distill` | `053c9154f763e29e9ec33bb743cc6c82ca3bda9a` | `KD_methods/KD.py :: distillation_loss(args, student_outputs, teacher_outputs, T=4.0)` | `(B, C)` student logits, `(B, C)` teacher logits -> scalar KL loss $\times T^2$ | MIT License (`Copyright (c) 2025 Hui Li`) | **Direct reuse** via `SimpleNamespace(database="GT0", Tmodel="MLP")` adapter; verified to `0.0` numerical diff. |
| **CE + KD Training Objective** | `Gray-OREO/MST-Distill` | `053c9154f763e29e9ec33bb743cc6c82ca3bda9a` | `main-KD.py` (L125–127) | `loss = (1 - alpha) * CE(s, y) + alpha * distillation_loss(...)` | MIT License | **Direct reuse** of loss combination formula (`alpha in {0.25, 0.5, 0.75}` selected on `val`). |
| **Multimodal Latent Decomposition Concept** | `MeganTj/multimodal_alignment` | `f71239e7f69c0c8cbd606d6abfcaeb11f0d8022a` | `synthetic/generate_prob_data.py :: sample_data` | Shared latent $x_c$ + modality-specific $x_{u1}, x_{u2}$ | No root LICENSE file (attribution preserved) | **Adapted baseline**: extended to continuous Gaussian hierarchical `(task, event, instance)` latents + shared nuisance + pairing corruption. |
| **Unimodal / Mismatched Baseline Structure** | `GeWu-Lab/DMIL` | `a5d51ed1b70be693f12b9609230482ab6a1ff82d` | `trainer.py :: BaseTrainer` | Epoch train/val loop with accuracy tracking | Repository attribution preserved | **Adapted baseline**: lightweight CPU PyTorch loop for 2-layer MLPs. |
| **Benchmark Organization Reference** | `pliang279/MultiBench` | `49f9be224f342de005b7f001281f33df4301eb22` | `LICENSE` & dataset split conventions | Disjoint `train` / `valid` / `test` dict contract | MIT License (`Copyright (c) 2021 Paul Liang`) | Reference only; `0` dataset payloads downloaded. |

---

## 2. Frozen Synthetic Benchmark (Task B)

- **Tasks / Classes:** $C = 4$ balanced classes ($c \in \{0, 1, 2, 3\}$), orthogonal/separated task prototypes $\mu_c \in \mathbb{R}^{d_s}$ ($d_s = 8$).
- **Hierarchical Disjoint Partitions (event-disjoint, zero shared realizations across splits):**
  - `teacher_train`: `240` events $\times 4$ instances = `960` clean `(X_T, y)` samples.
  - `teacher_val`: `60` events $\times 4$ instances = `240` clean `(X_T, y)` samples.
  - `student_train`: `40` events $\times 4$ instances = `160` labeled `(X_S, X_T_obs, y, event_id, task_id)` samples (limited student label budget).
  - `student_val`: `60` events $\times 4$ instances = `240` `(X_S, y)` samples.
  - `student_test`: `100` events $\times 4$ instances = `400` `(X_S, y)` samples.
- **Generative Process per Event $e$ (assigned to class $c_e$) and Instance $t \in \{0,1,2,3\}$:**
  - Shared task-relevant event latent: $z^{\text{ev}}_e = \mu_{c_e} + \sigma_{\text{ev}} \eta_e$, $\eta_e \sim \mathcal{N}(0, I_{d_s})$.
  - Shared task-relevant instance latent: $z^{\text{inst}}_{e,t} = z^{\text{ev}}_e + \sigma_{\text{inst}} \xi_{e,t}$ (AR(1) within event, $\rho = 0.7$).
  - Modality-specific task-relevant info: $u^{(S)}_{e,t}, u^{(T)}_{e,t} \in \mathbb{R}^{d_u}$ ($d_u = 4$) drawn from class-conditioned modality-specific distributions.
  - Shared nuisance: $n_{e,t} \in \mathbb{R}^{d_n}$ ($d_n = 8$, event intercept + AR(1) $\rho = 0.7$, independent of $c_e$), projected into both $X_S$ and $X_T$.
  - Modality-specific irrelevant noise: $\epsilon^{(S)}_{e,t} \sim \mathcal{N}(0, \sigma_S^2 I)$, $\epsilon^{(T)}_{e,t} \sim \mathcal{N}(0, \sigma_T^2 I)$ with $\sigma_S = 1.6 > \sigma_T = 0.4$ (so the teacher has higher SNR on the shared task-relevant latent under the informative-teacher condition).
  - Feature dimensions: $X_S \in \mathbb{R}^{24}$, $X_T \in \mathbb{R}^{24}$ via fixed orthonormal/Gaussian projections per modality, standardized using `student_train` (or `teacher_train` for teacher) statistics only.
- **Controlled Pairing Corruption ($p \in \{0.00, 0.25, 0.50, 0.75, 1.00\}$):**
  - On `student_train`, each instance $i$ independently has its paired teacher observation `X_T_obs[i]` corrupted with exact probability $p$ (exact count $\lfloor p \cdot N_{\text{train}} \rceil$ randomly selected indices) by replacing `X_T_obs[i]` with a random instance from a **different** event (and different class when available), simulating instance-level synchronization/pairing failure.
  - **Event-level teacher:** Uses the event-mean teacher logits $\bar{L}_T(e)$ computed over event $e$'s uncorrupted event-level teacher observations (modeling coarse event-level alignment without instance-level synchronization).
  - **Task-level teacher:** Uses the class-mean teacher logits $\bar{L}_T(c)$ computed strictly on `teacher_train` for class $c = y_i$.
- **Teacher Conditions:**
  - `informative`: Teacher MLP trained on clean `(X_T, y)` in `teacher_train` (selected on `teacher_val`).
  - `uninformative`: Teacher MLP trained on **randomly permuted labels** in `teacher_train` (chance-level teacher).

---

## 3. Frozen Models, Methods, Seeds & Metrics (Task C)

- **Seeds:** `5` prespecified seeds `[0, 1, 2, 3, 4]`.
- **Matched Student Architecture & Budget:** 2-layer MLP (`24 -> 64 -> 4`, ReLU, `Adam(lr=3e-3, weight_decay=1e-4)`, `80` epochs, full-batch deterministic step, best checkpoint selected on `student_val` accuracy). KD weight $\alpha \in \{0.25, 0.50, 0.75\}$ (and label smoothing $\epsilon \in \{0.1, 0.2\}$ for Method 6) selected on `student_val` only.
- **Eight Compared Methods:**
  1. `unimodal`: Supervised CE on `(X_S, y)`.
  2. `exact_pair_kd`: `(1 - alpha) * CE + alpha * KD(S(X_S[i]), T(X_T_obs[i]))` (`MST-Distill`).
  3. `event_level_kd`: `(1 - alpha) * CE + alpha * KD(S(X_S[i]), T_event[event_id[i]])`.
  4. `task_level_kd`: `(1 - alpha) * CE + alpha * KD(S(X_S[i]), T_task[y[i]])`.
  5. `within_class_shuffled_kd`: `(1 - alpha) * CE + alpha * KD(S(X_S[i]), T(X_T_same_class[i]))` from `teacher_train`.
  6. `label_smoothing`: CE with label smoothing $\epsilon \in \{0.1, 0.2\}$ (zero teacher info).
  7. `random_teacher_kd`: Exact-pair KD using the `uninformative` (shuffled-label) teacher (reported both as a baseline row and across the full `uninformative` teacher sweep).
  8. `oracle_val_granularity`: Validation-selected best among `{unimodal, exact_pair_kd, event_level_kd, task_level_kd}` per `(seed, corruption, condition)`.
- **Metrics:** Test classification accuracy (mean ± SD across 5 seeds), transfer gain $\Delta \text{Acc} = \text{Acc} - \text{Acc}_{\text{unimodal}}$, negative-transfer count ($\Delta \text{Acc} < 0$ out of 5 seeds), and wall-clock CPU time.
