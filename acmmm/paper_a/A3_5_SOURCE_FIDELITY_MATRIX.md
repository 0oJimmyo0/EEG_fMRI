# A3-5 Source-Fidelity Matrix — MSCR

**Gate 1 status:** `A3_5_GATE1_FIDELITY_VERIFIED` (15/15 checks)  
**Receipt:** [A3_5_GATE1_FIDELITY_RECEIPT.json](receipts/A3_5_GATE1_FIDELITY_RECEIPT.json)  
**Probe / parity script:** [a3_5_gate1_fidelity.py](a3_5_gate1_fidelity.py) · **Core:** [a3_5_mscr_core.py](a3_5_mscr_core.py)  
**Reference transfer:** `12,087,889` apparent bytes (`10,030,921` official repo clone + `2,056,968` paper PDF/text; ≤ `30 MiB` cap). `0` datasets downloaded; `0` packages installed.

## 1. Official Reference Pins

| Item | Pin / identity |
|---|---|
| Paper | **MSCR: Jointly Balancing Utilization Across Modalities and Discovering Synergistic Information**, arXiv:`2610.24395v2`, NeurIPS 2026 (Chen, Wen, Duan, Wang, Dai, Bai, Liu, Tian, Qiu, Kang) |
| Official code | `https://github.com/chenxinyu991-collab/MSCR` |
| Pinned commit | **`bba18bae0090819062a30e8b9517f2a141ca41f5`** (`HEAD = refs/heads/main`) |
| Key file hashes (SHA-256) | `MSCR_bias_Infusion.py` `fcae30e7…c389fe`; `MSCR_Models.py` `67d9b702…e474c0`; `README.md` `c7602cda…012b38`; `configs/CREMA_D/release/res/MSCR.json` `7c98942e…14a9c3` |
| Related official refs (unchanged) | SynIB `3f3d3b86…`, CoMM `f1fc87f8…`, PID `a4d9eef8…` |
| Code license | **No root-level repository LICENSE file exists.** Only bundled third-party licenses under `datasets/` (MultiBench/FactorCL/RTFM/etc.). Paper Appendix E: MCR repo MIT, InterSHAP no stated license, Wav2Vec2 Apache-2.0, HuBERT CC-BY-NC-SA-4.0, ViViT MIT. No official source was copied into the public worktree; parity tests loaded the private read-only clone. |

## 2. Official Semantics vs Controlled-Benchmark Adaptation

| Component | Official paper / code | A3-5 implementation | Fidelity status |
|---|---|---|---|
| **Task loss** | `L_task = CE(joint) + CE(u1) + CE(u2)` (`multi_supervised_w = {combined:1,c:1,g:1}`, paper Eq. 5, Algorithm 1) | Applied **identically to all five arms** (matched supervision): joint + 2 auxiliary unimodal heads | EXACT semantics; architecture adapted |
| **Parent MCR losses** | `L_MCR` (MIPD + CEB) from prior work; main paper configs combine MCR + MSCR | **Excluded.** Paper Appendix D defines **MSCR-only** (`L_task + MSCR`) as a supported configuration; our benchmark has no MCR arm and compares against Vanilla CE. Including MCR would confound method attribution | OMITTED_PRIOR_WORK (documented) |
| **Anti-dominance** | `s_i = JSD(softmax(joint) ‖ softmax(shuf_i))` (per-sample natural-log JSD, eps `1e-8` clamp); `L_dom = logsumexp([τ s1, τ s2])/τ`, `τ=10` | Exact official implementation; verified JSD and loss parity `0.0` vs pinned class; per-perm average matches official repeated batch (`1.19e-7` float32) | EXACT_IMPLEMENTATION_PARITY |
| **Synergy** | `p_ref = 0.5(p1+p2)` detached; `L_syn = relu(m + CE(joint,y) − CE(p_ref,y))`, `m=0.05` | Exact official implementation; reference/gate detached; parity `0.0` | EXACT_IMPLEMENTATION_PARITY |
| **Proficiency gate** | `g = sigmoid(κ(min(CE(u1),CE(u2)) − τ))`, `κ=5`, detached. Paper Table 6 CREMA-D ResNet: `τ=1.5`; README explicitly warns released configs set `fsr_use_gate=false` | Paper's **gated formulation enabled**, `κ=5.0`, `τ=1.5` (ResNet row of paper Table 6) | DOCUMENTED_DISCREPANCY → paper method |
| **Loss weights** | Paper Table 6 CREMA-D ResNet: `λdom=0.02`, `λsyn=0.03`; released CREMA-D config: `λdom=0.02`, `λsyn=0.05`, `τ=1.2`, gate off | Paper Table 6 base values `λdom=0.02`, `λsyn=0.03`; protocol freezes a 4-point multiplier grid shared by all regularized arms | DOCUMENTED_DISCREPANCY → paper Table 6 base |
| **Batch-permutation operator** | `shuffle_ids("rand")` with `num_samples=6`; `sa=concat(z1[perm_k])`, `nv=normal`, `sv=concat(z2[perm_k])`; JSD/smoothmax computed on repeated batch | Six independent `randperm`s averaged per-sample; operator parity `1.19e-7`; permutation uses independent `torch.Generator` (`mask_gen`) so batch order/initialization stay identical across arms | EXACT_OPERATOR_PARITY + RNG isolation |
| **Gradient routing** | Paper Algorithm 1 lines 13–22 & code `_detach_feat_container`, `get_fsr_losses` `.detach()`: MSCR branch gradients update **only fusion network**; task loss trains encoders, heads, fusion | Verified: FSR-only grads encoders `0.0`, unimodal heads `0.0`, fusion `>0`; task grads all groups `>0`; detach-necessity check leak `0.023` without detach; gradient parity vs official `0.0`; finite-diff error `3.5e-10` | EXACT_IMPLEMENTATION_PARITY |
| **Activation interval** | Paper Appendix A: `[10,30]` for ResNet/Transformer; released CREMA-D config: `[3,12]` inclusive | **Adapted to benchmark schedule: `[1,20]` inclusive** (epochs 1-based) because early-stopped A3-4/A3-4R runs select epochs 1..~5 and train ≥20 epochs; ensures MSCR acts before checkpoint selection, then task-only late phase | ADAPTED_TO_SCHEDULE (documented) |
| **Fusion architecture** | Official CREMA-D ResNet uses linear sum of modality projections (equivalent to concatenated linear layer); paper Section 4.4 also validates Transformer fusion; MSCR is fusion-agnostic | Benchmark-protocol CONCAT fusion: `LayerNorm` per modality 64-d output, encoders `512→64→64 GELU`, trunk `128→64 GELU`, head `64→3`; auxiliary heads `q1,q2: 64→3`. Same architecture for all 5 arms | ADAPTED_ARCH (benchmark-matched) |
| **Training / optimizer** | Official: Adam lr `1e-5`/`1e-4`, wd `1e-5`/`1e-4`, batch `128/32`, 100 epochs, cosine schedule, early stop on steps | Prior protocol: AdamW lr grid `{1e-3, 3e-3}`, wd `1e-4`, batch `256`, max `100` epochs, patience `20`, early stop on joint val NLL | BENCHMARK_PROTOCOL (matched across arms) |
| **Inference** | Joint prediction `preds["combined"]`; MSCR/gate/unimodal reference are train-only | `forward_logits = cls_head(trunk(cat(z1,z2)))`; train/eval identical, deterministic; FSR ignored at inference | EXACT_IMPLEMENTATION_PARITY |

## 3. Parity Test Evidence (15/15)

- **Exact (`0.0`)**: per-sample JSD; primitive loss across 6 configs (gate on/off, gate-τ 1.2/1.5, dom-only, syn-only, zero weights); loss & gradient parity vs official class; zero-penalty parity vs Vanilla (loss, grads, AdamW step); activation endpoint semantics.
- **Floating-point exact**: permuted operator `1.19e-7`; finite-difference gradient `3.53e-10`.
- **Optimizer-step parity**: 3 AdamW steps, loss/param max diff `0.0` at each step vs official-class reference.
- **Component arms**: DOM-only and SYN-only match official weighted terms `0.0`; logits/gradient routing verified.
- **Inference**: eval/train joint-logit max diff `0.0`, deterministic, shape `[24,3]`.

## 4. Scope and Relevance

MSCR is a fusion-level regularizer targeting **modality dominance** (perturbation sensitivity) and **synergistic gain** beyond an additive unimodal reference, plus a proficiency gate. Our controlled benchmark distinguishes:
- `Task A` (LP-feasible additive map; higher BROJA synergy but zero additive excess risk) vs
- `Task B` (LP-infeasible embedded-XOR-like map; positive additive excess risk),
with a **generic intact logit-L2 control** and matched architecture/supervision. This directly tests whether MSCR produces **interaction-selective** gains (`D = G_B − G_A > 0`) or merely **generic regularization** (matched by L2) or **modality-balancing** gains (equal/stronger on Task A).

**Gate 1 disposition:** `A3_5_GATE1_FIDELITY_VERIFIED` — proceed to Gate 2 protocol freeze before any new training outcomes.
