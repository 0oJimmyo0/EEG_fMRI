#!/usr/bin/env python3
"""Build PB-P2A public report from verified aggregate/public governance JSONs."""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
PUBLIC = os.path.join(ROOT, "acmmm", "paper_b")
STAGE = os.path.join(PUBLIC, "pbp2a")


def load(p):
    return json.load(open(p, encoding="utf-8"))


def f4(x):
    return f"{float(x):.4f}"


def f5(x):
    return f"{float(x):.5f}"


def ci(z):
    return f"{z['mean_diff']:+.5f} [{z['ci95_low']:+.5f}, {z['ci95_high']:+.5f}]"


def ci4(z):
    return f"{z['mean_diff']:+.4f} [{z['ci95_low']:+.4f}, {z['ci95_high']:+.4f}]"


def main():
    R = load(os.path.join(PUBLIC, "PB_P2A_RESULTS.json"))
    A = R["aggregate"]
    M = R["methods"]
    Ms = [str(x) for x in R["m_order"]]
    P = R["comparison_order"]
    acc = load(os.path.join(PUBLIC, "CMJ_PBP2A_RESOURCE_ACCOUNTING.json"))
    res = acc["resources"]
    ver = load(os.path.join(STAGE, "CMJ_PBP2A_INDEPENDENT_VERIFICATION_RECEIPT.json"))
    err = load(os.path.join(STAGE, "CMJ_PBP2A_ERRATUM_V1.json"))
    if ver.get("status") != "VERIFIED":
        raise RuntimeError("independent verification not VERIFIED")

    L = []
    w = L.append
    w("# PB-P2A — WEAR Real-Data Feasibility Report")
    w("")
    w("**Status:** `PB_P2A_COMPLETE_VERIFIED` — CPU-only development-cohort feasibility completed under the frozen pre-scoring protocol; independent no-production-import verification VERIFIED "
      f"({ver['checks_passed']}/{ver['checks_total']} checks, failures={ver['checks_failed']}).")
    w("")
    w(f"- **Frozen protocol:** `acmmm/paper_b/pbp2a/CMJ_PBP2A_PROTOCOL_FROZEN.json` SHA-256 `{R['protocol_sha256']}`; freeze commit `{R['protocol_freeze_commit']}`; pre-PB-P2A base HEAD `{R['base_head']}`. No real retrieval scoring occurred before freeze; Gate0 receipt SHA-256 `{R['gate0_receipt_sha256']}`.")
    w("- **Authorized scope:** read-only WEAR development cache `sbj_1..sbj_17` only; no `sbj_0`, sealed/validation/test data, downloads, installations, external datasets, GPUs, backbone/JEPA training, PB-P1C/PB-P2B/PB-P3, or methodology redesign. Official pins retained: WEAR `65cb6c4fda912dbce9b243e67d8a9bc73f4d87ba`, Platonic `214d2d8e9025b4cea17d89783381f972a8bfdb9d`, DSA `9cb5d770f42d8a8d6b0905c5f8feb59a6d7bd451`, lfmap `9371aa3e92859c690869d48a1a5a75ae96c17f9e`; corrected PB-P1B-R SOBI convention reused.")
    w(f"- **PB-P1B-R byte reconciliation (additive):** historical accounting `10,619,154` B vs actual `10,619,140` B at `d9aa024...` (difference `-14` B; root cause builder measured before rewriting decision/progress records); historical PB-P1B-R artifacts preserved unchanged; reconciliation record `acmmm/paper_b/pbp2a/CMJ_PBP2A_PBP1BR_BYTE_RECONCILIATION.json`.")
    w("- **Interpretation limit:** processed WEAR feature feasibility only, not a causal/real-time/wearable-energy/support/deployment or confirmatory-significance claim. I3D internal receptive-field/optical-flow boundary support and upstream normalization fit remain `UNVERIFIED`; processed features are used as given.")
    w("")

    w("## 1. Protocol, data qualification, splits and selection coverage")
    w("")
    w("- 17 cyclic rotations of ascending `sbj_1..sbj_17`; seeds `[42,1027,3407,67,666]`; positions 1–5 IMU-only unpaired training, 6–10 video-only unpaired training, 11–13 paired anchors, 14–17 held-out evaluation; roles disjoint/no cross-role reuse; opposite modality never loaded for unpaired fitting.")
    w("- Sampling every second original row gives a 1 s grid `[j,j+1]` center `j+0.5`; no trajectory-boundary crossing or gap bridging. Gate0 verified 34/34 feature arrays (hashes/sizes/shapes/dtype/finite) against PB-N3B; 0 NaN/Inf and 0 zero feature rows; annotation SHA-256 `83aac59f8a86d863ccd4dc23867bed59c9f6d2f97cb030937bcd33537ad8f793`.")
    w("- Strict full-containment nonbackground eligibility: `29,258 / 51,717` sampled rows (fraction range `0.420–0.796`, 17–18 activity classes per participant).")
    w(f"- Anchors: 85 rotation×seed manifests; nested `m=[4,8,16,32,64,128]`; participant-balanced ±1, minimum separation ≥4 s, label-blind; high-pair diagnostic budget `2048` available for every rotation/seed (fallback not needed).")
    w(f"- Retrieval manifests: 680 (17 rotations×5 seeds×4 eval participants×2 protocols); every manifest {R['coverage_summary']['n_queries_min']} queries (total {R['coverage_summary']['n_queries_total']}); candidate-set infeasible count {R['coverage_summary']['candidate_set_infeasible_total']}; all 16 target positions populated; all candidates strict-eligible nonbackground, 16 unique, pairwise and true-match center separation ≥2 s. Same-activity min unique classes {R['coverage_summary']['same_activity_unique_classes_min']}; mixed-activity min unique classes {R['coverage_summary']['mixed_activity_unique_classes_min']}; target position randomized/shared across all directions/methods; labels used only for eligibility/candidate construction/activity balancing, never for fitting or scoring.")
    w("- Preprocessing fitted only on each rotation's unpaired modality pool: per-feature mean/std ddof=0, constant-drop threshold `1e-12` (no active dims dropped: inertial active dims 600, visual 2048), PCA d=16 with deterministic sign and rank guard (valid rank 600/2048; kept components 16/16), component standardization ddof=0. Component-scale ranges: inertial `%.4f–%.4f`, visual `%.4f–%.4f`; training feature-mean max abs ≤`%.2e`; static covariance max abs deviation from identity ≤`%.2e`." % (
        R["preprocessing_summary"]["inertial"]["component_scale_min"], R["preprocessing_summary"]["inertial"]["component_scale_max"],
        R["preprocessing_summary"]["visual"]["component_scale_min"], R["preprocessing_summary"]["visual"]["component_scale_max"],
        max(R["preprocessing_summary"]["inertial"]["train_feature_mean_max_abs_max"], R["preprocessing_summary"]["visual"]["train_feature_mean_max_abs_max"]),
        max(R["preprocessing_summary"]["inertial"]["static_cov_max_abs_dev_from_identity_max"], R["preprocessing_summary"]["visual"]["static_cov_max_abs_dev_from_identity_max"])))
    w("")

    w("## 2. Primary condition: IMU→video, same-activity, m=16")
    w("")
    w("Equal-participant aggregate: each participant mean first over its 4 eval rotations × 5 seeds = 20 units, then unweighted across 17 participants. Standard deviation is across participant means. Chance levels: R@1 `0.06250`, R@5 `0.31250`, MRR `H_16/16=0.21130`. Exact float64 tie-adjusted metrics: zero-norm query/candidate rates `0.0` and exact-tie rate `0.0` in every arm/m/direction/protocol cell.")
    w("")
    w("| Arm | Recall@1 mean±SD | Recall@5 mean±SD | MRR mean±SD |")
    w("|---|---:|---:|---:|")
    for arm in M:
        d = A[arm]["16"]["0"]["0"]
        w(f"| {arm} | {d['recall_at_1']['mean']:.5f}±{d['recall_at_1']['std']:.5f} | {d['recall_at_5']['mean']:.5f}±{d['recall_at_5']['std']:.5f} | {d['mrr']['mean']:.5f}±{d['mrr']['std']:.5f} |")
    w("")
    w("All 12 arms are near chance with small absolute spread (primary R@1 range `%.5f–%.5f`)." % (
        min(A[a]["16"]["0"]["0"]["recall_at_1"]["mean"] for a in M),
        max(A[a]["16"]["0"]["0"]["recall_at_1"]["mean"] for a in M)))
    w("")

    w("## 3. Primary paired G−X comparisons (m=16; 17 participant units; 10,000 paired bootstrap draws)")
    w("")
    w("| Comparison | R@1 mean diff [95% CI] (pos/neg/zero) | R@5 mean diff [95% CI] (pos/neg/zero) | MRR mean diff [95% CI] (pos/neg/zero) |")
    w("|---|---|---|---|")
    for q in P:
        cells = []
        for k in ("recall_at_1", "recall_at_5", "mrr"):
            z = R["paired_differences"][q]["16"]["0"]["0"][k]
            cells.append(f"{ci(z)} ({z['positive_count']}/{z['negative_count']}/{z['zero_count']})")
        w(f"| {q} | " + " | ".join(cells) + " |")
    w("")
    w("- Only `G−I` Recall@1 CI (`+0.00146 [0.00009, 0.00277]`) and MRR CI (`+0.00133 [0.00026, 0.00246]`) exclude zero in the primary cell, a very small numerical difference vs random-basis control with no multiplicity or confirmatory claim; all other primary paired intervals include zero. G vs B/A/D/E/F/H/L/GS shows no robust advantage at m=16.")
    w("")

    w("## 4. Secondary directions/protocols and paired-budget curves")
    w("")
    w("Secondary m=16 Recall@1 participant-mean values (all arms):")
    w("")
    w("| Arm | video→IMU same (d1p0) | IMU→video mixed (d0p1) | video→IMU mixed (d1p1) |")
    w("|---|---:|---:|---:|")
    for arm in M:
        w(f"| {arm} | {A[arm]['16']['1']['0']['recall_at_1']['mean']:.5f} | {A[arm]['16']['0']['1']['recall_at_1']['mean']:.5f} | {A[arm]['16']['1']['1']['recall_at_1']['mean']:.5f} |")
    w("")
    w("Primary paired-budget Recall@1 mean differences `G−X` across nested anchor budgets `m` (equal-participant mean diff [95% bootstrap CI]):")
    w("")
    w("| Comparison | " + " | ".join(f"m={m}" for m in Ms) + " |")
    w("|---|" + "---|" * len(Ms))
    for q in P:
        cells = [ci4(R["paired_differences"][q][m]["0"]["0"]["recall_at_1"]) for m in Ms]
        w(f"| {q} | " + " | ".join(cells) + " |")
    w("")
    w("Primary Recall@1 budget curves for every arm (descriptive means):")
    w("")
    w("| m | " + " | ".join(M) + " |")
    w("|---:|" + "---:|" * len(M))
    for m in Ms:
        w(f"| {m} | " + " | ".join(f"{A[a][m]['0']['0']['recall_at_1']['mean']:.5f}" for a in M) + " |")
    w("")
    w("Secondary paired Recall@1 differences `G−X` at m=16 (all four direction×protocol cells):")
    w("")
    w("| Comparison | d0p0 (primary) | d1p0 | d0p1 | d1p1 |")
    w("|---|---|---|---|---|")
    for q in P:
        cells = []
        for dk, pk in (("0", "0"), ("1", "0"), ("0", "1"), ("1", "1")):
            z = R["paired_differences"][q]["16"][dk][pk]["recall_at_1"]
            cells.append(f"{ci(z)}")
        w(f"| {q} | " + " | ".join(cells) + " |")
    w("")
    w("- In mixed-activity cells, all methods rise above same-activity chance due to activity-class structure; G exceeds B/A/H/GS/L by about `0.015–0.032` Recall@1 (CIs excluding zero; see table), but absolute R@1 remains `~0.095–0.099` vs high-pair mixed-activity ceiling `~0.156–0.169`. In video→IMU same-activity, G is slightly below I (`-0.00194 [-0.00310,-0.00079]`) and below I in video→IMU mixed (`-0.00323 [-0.00594,-0.00080]`). G−L mixed-activity differences are the largest positive G−X gaps (`+0.03210` d0p1, `+0.03048` d1p1), reflecting L's weak SOBI arm, not strong absolute retrieval.")
    w("")

    w("## 5. High-pair B diagnostic ceiling (budget 2048; never used for tuning)")
    w("")
    w("| Direction/protocol | Recall@1 mean±SD | Recall@5 mean | MRR mean |")
    w("|---|---:|---:|---:|")
    for dk, pk, label in (("0", "0", "IMU→video same"), ("1", "0", "video→IMU same"), ("0", "1", "IMU→video mixed"), ("1", "1", "video→IMU mixed")):
        z = R["high_pair_B"][dk][pk]
        w(f"| {label} (d{dk}p{pk}) | {z['recall_at_1']['mean']:.5f}±{z['recall_at_1']['std']:.5f} | {z['recall_at_5']['mean']:.5f} | {z['mrr']['mean']:.5f} |")
    w("")
    w("- Same-activity high-pair ceiling is only `0.0662` (IMU→video) / `0.0657` (video→IMU), only `+0.00233` over G at m=16; mixed-activity ceiling `0.1686/0.1564` is materially higher than the m=16 arms but still far from high retrieval. This diagnostic is a separate matched-ridge ceiling, not a primary arm or tuning set.")
    w("")

    w("## 6. Sensitivity grids at m=16 (descriptive only; no selection/tuning)")
    w("")
    w("| Grid | Value | d0p0 R@1 | d1p0 R@1 | d0p1 R@1 | d1p1 R@1 |")
    w("|---|---:|---:|---:|---:|---:|")
    for val in R["sensitivity"]["lambda_G"]:
        cells = [f"{R['sensitivity']['lambda_G'][val][d][p]['recall_at_1']['mean']:.5f}" for d, p in (("0", "0"), ("1", "0"), ("0", "1"), ("1", "1"))]
        w(f"| G lambda | {val} | " + " | ".join(cells) + " |")
    for val in R["sensitivity"]["gamma_B"]:
        cells = [f"{R['sensitivity']['gamma_B'][val][d][p]['recall_at_1']['mean']:.5f}" for d, p in (("0", "0"), ("1", "0"), ("0", "1"), ("1", "1"))]
        w(f"| B gamma | {val} | " + " | ".join(cells) + " |")
    w("")
    w("- Same-activity grids stay flat near chance. Mixed-activity G improves descriptively with stronger operator weight (`lambda` 1→10/100) and B with stronger ridge (`gamma` 0.1→1/10), while primary defaults remain λ=1, γ=0.001; no grid value was selected or substituted for frozen defaults.")
    w("")

    w("## 7. Operator spectra, K0 conditioning, SOBI convergence and reconstruction diagnostic")
    w("")
    w("### 7.1 Operator spectral radii (mean across rotations × seeds; G/E/SC have 17 fits, H/I/GS 85; D aliases G h=1, F aliases G h=2)")
    w("")
    w("| Modality | Family | h=1 radius | h=4 radius | h=8 radius | mean condition h=4 |")
    w("|---|---|---:|---:|---:|---:|")
    for mod in ("inertial", "visual"):
        for fam in ("E", "G", "H", "I", "GS", "SC"):
            od = R["operator_summary"][mod][fam]
            def rho(h):
                return f"{od[h]['spectral_radius_mean']:.4f}" if h in od else "—"
            cond4 = f"{od['4']['condition_number_mean']:.2f}" if "4" in od and od["4"]["condition_number_mean"] is not None else "—"
            w(f"| {mod} | {fam} | {rho('1')} | {rho('4')} | {rho('8')} | {cond4} |")
    w("")
    w("- Learned temporal operators G/E have spectral radii near 1 for h=1 and decay more slowly for G direct estimates; GS/H shuffles collapse spectral radius to ~0.03–0.67 (negative controls). SC static covariance equals identity after component standardization (`rho=1`, condition 1). E powered high horizons become ill-conditioned (inertial h=8 mean condition ~`1.20e9`; visual h=8 ~`5.31e3`); G direct operators are more moderate (inertial h=8 ~`167.7`, visual h=8 ~`6.87`).")
    w("- SOBI fits n=%d: Jacobi sweeps min/mean/max `%d/%.2f/%d`; zero fits hit 100-sweep limit; relative off-diagonal change max `%.2e`; orthogonality error max `%.2e`; whitening C0 condition range `%.6f–%.6f`." % (
        R["sobi_convergence_summary"]["n_fits"], R["sobi_convergence_summary"]["sweeps_min_mean_max"][0],
        R["sobi_convergence_summary"]["sweeps_min_mean_max"][1], R["sobi_convergence_summary"]["sweeps_min_mean_max"][2],
        R["sobi_convergence_summary"]["rel_change_max"], R["sobi_convergence_summary"]["orthogonality_error_max"],
        R["sobi_convergence_summary"]["C0_condition_min_max"][0], R["sobi_convergence_summary"]["C0_condition_min_max"][1]))
    w("")
    w("### 7.2 K0 identification conditioning at m=16, direction 0 (full per-m/direction summary in `PB_P2A_RESULTS.json`)")
    w("")
    w("| Arm | Rank range | Nullity range | Mean condition | Max condition | Mean smallest singular |")
    w("|---|---:|---:|---:|---:|---:|")
    for arm in M:
        z = R["alignment_conditioning_summary"][arm]["16"]["0"]
        w(f"| {arm} | {z['rank_min_max'][0]}–{z['rank_min_max'][1]} | {z['nullity_min_max'][0]}–{z['nullity_min_max'][1]} | {z['condition_number_mean']:.2f} | {z['condition_number_max']:.2f} | {z['smallest_singular_min_mean_max'][1]:.5f} |")
    w("")
    w("- All K0 matrices are full-rank 256×256 at m=16; anchor-only arms A/B/C/SC have very poor conditioning (mean condition ~`4.3e5`, max ~`1.8e7`), H/GS are also high (~`2.4e3`/`2.8e3`), while commutator-constrained arms G/I/E/D/F are better conditioned (G mean `96.2`; I `37.7`). Conditioning alone does not yield strong retrieval scores.")
    w("")
    w("### 7.3 Reconstruction diagnostic after scoring only (m=16; normalized MSE; mean-zero baseline exactly 1.0)")
    w("")
    w("| Arm | d0 mapping | d0 persistence 1 s | d0 mean-zero | d1 mapping | d1 persistence 1 s | d1 mean-zero |")
    w("|---|---:|---:|---:|---:|---:|---:|")
    for arm in M + ["HP_B"]:
        z = R["reconstruction_diagnostic"][arm]
        w(f"| {arm} | {z['0']['normalized_mse_mapping']['mean']:.4f} | {z['0']['normalized_mse_persistence_1s']['mean']:.4f} | {z['0']['normalized_mse_mean_zero']['mean']:.4f} | {z['1']['normalized_mse_mapping']['mean']:.4f} | {z['1']['normalized_mse_persistence_1s']['mean']:.4f} | {z['1']['normalized_mse_mean_zero']['mean']:.4f} |")
    w("")
    w("- **Negative reconstruction finding:** no main arm's mapping reconstruction beats 1 s persistence or (except high-pair B d0 slightly below 1.0) the mean-zero baseline; unregularized/low-anchor A/B/SC mappings have huge normalized MSE (`16–20`). I random-basis mappings have lower MSE (~`1.45–1.47`) than G (~`1.80–2.08`) yet chance-level retrieval. Retrieval cosine geometry and raw reconstruction MSE are decoupled; no claim of useful reconstructability.")
    w("")

    w("## 8. Runtime, memory, resources, failure preservation and erratum")
    w("")
    w(f"- Corrected 17-rotation scoring workers (v2): CPU sum `{R['rotation_runtime_summary']['rotation_cpu_s_sum']:.2f}` s, wall sum `{R['rotation_runtime_summary']['rotation_wall_s_sum']:.2f}` s; per-worker CPU mean/max `{R['rotation_runtime_summary']['rotation_cpu_s_mean_max'][0]:.2f}/{R['rotation_runtime_summary']['rotation_cpu_s_mean_max'][1]:.2f}` s; per-worker wall max `{R['rotation_runtime_summary']['rotation_wall_s_mean_max'][1]:.2f}` s; peak RSS max `{R['rotation_runtime_summary']['peak_rss_bytes_max']}` B (~`{R['rotation_runtime_summary']['peak_rss_bytes_max']/1e9:.2f}` GB).")
    w(f"- Resources (all PB-P2A attempts including failures): CPU `{res['cpu_core_hours_total']:.4f}` / `{res['cpu_cap_core_hours']:.1f}` core-h (Slurm `{res['cpu_core_hours_slurm']:.4f}` + local conservative `{res['cpu_core_hours_local_conservative']:.4f}`); GPU 0 h; new private storage `{res['new_private_storage_bytes']}` B / `{res['new_private_storage_cap_bytes']}` B; public additions (excluding final receipt) `{res['public_additions_bytes_excluding_final_receipt']}` B / `{res['public_additions_cap_bytes']}` B; downloads/installations/datasets/checkpoints/GPU runs/real-data accesses outside authorized read-only cache all 0.")
    w(f"- Failed attempt preserved/counted: independent verifier attempt 1 (job `{err['attempt1_failed_verifier_job']}`, `297` s, `11/12` checks, exit 1) failed replay because frozen preprocessing v1 contained the scale-sentinel mask defect. No tolerance relaxation; frozen v1 module remains unchanged and pinned; corrected `pbp2a_preprocess_v2.py` (SHA `{err['corrected_artifact_sha256']}`) implements the declared math exactly; all 17 rotations rescored in job `{err['corrected_rescoring_job']}`; attempt-1 private outputs/logs and public failed receipt `{os.path.basename(err['failed_verifier_receipt_public'])}` preserved. See `CMJ_PBP2A_ERRATUM_V1.json`.")
    w(f"- Manifest/accounting records: `CMJ_PBP2A_JOB_MANIFEST.json`, `CMJ_PBP2A_RESOURCE_LEDGER.json`, `CMJ_PBP2A_RESOURCE_ACCOUNTING.json`; all Slurm jobs/attempts/sacct records and private failure payloads are preserved under the authorized private root.")
    w("")

    w("## 9. Independent verification summary")
    w("")
    for c in ver["checks"]:
        w(f"- {'PASS' if c['passed'] else 'FAIL'} `{c['name']}`")
    w("")
    w(f"- No production imports; tolerances retained `atol={ver['tolerances']['atol']}`, `rtol={ver['tolerances']['rtol']}`; independent replay covers every rotation at seed 42/m=16 all methods, plus full aggregate/CSV/10,000-draw participant bootstrap and coverage/timing/memory/cap reconstruction. Verification receipt SHA-256 is bound in the final closeout receipt.")

    w("")
    w("## 10. Negative outcomes, limitations and stopped scope")
    w("")
    w("- Primary same-activity m=16 retrieval is near chance for every method (R@1 `0.0622–0.0639`, R@5 `~0.314–0.316`, MRR `~0.211–0.213`); raising m to 128 yields at most `~0.065–0.066` same-activity R@1. No method provides practically meaningful same-activity alignment at these budgets.")
    w("- G does not robustly beat B, A, D, E, F, H, L or GS in the primary cell; paired differences are tiny and CIs mostly include zero. The only primary CI excluding zero is a tiny G−I advantage for random-basis control (and G is worse than I in reverse-direction cells), not evidence for the proposed operator mechanism.")
    w("- Mixed-activity cells show modest above-chance retrieval (`~0.07–0.10` R@1 at m=16) with G higher than simple ridge/shuffle/SOBI controls, but absolute performance remains low and the high-pair mixed ceiling is still only `~0.16–0.17`; activity-label structure and class composition likely dominate.")
    w("- L corrected SOBI is consistently weakest (`0.0625` at m=128 primary; `0.0684/0.0665` mixed at m=128), and SC is numerically identical to B for retrieval because zero-lag covariance is identity after component standardization and its commutator is trivial.")
    w("- H/GS shuffled negative controls collapse temporal operator spectral radii to ~0.03–0.67 yet remain close to primary chance-level scores; I random conjugation can even score marginally above G in some reverse cells. These negative controls bound claims of temporal-dynamics identifiability.")
    w("- Mapping reconstruction is worse than persistence/mean-zero for all main methods; high-pair B d0 only mildly under 1.0 vs mean-zero but still far worse than persistence (`0.971` vs `0.514`). No shared-representation/reconstruction utility claim.")
    w("- I3D internal receptive field/optical-flow boundary support and upstream normalization fit remain `UNVERIFIED`; nominal window-end availability only; processed features used as given. Repeated development-cohort reuse and overlapping training pools across rotations induce dependence; participant bootstrap treats the 17 participant means as units rather than windows/seeds/rotations as independent.")
    w("- **STOP after verified PB-P2A closeout.** No PB-P1C, PB-P2B, PB-P3, `sbj_0`/sealed access, external data, downloads/installations, GPUs, backbone/JEPA training, methodology redesign or confirmatory claim.")
    w("")
    out = os.path.join(PUBLIC, "PB_P2A_REPORT.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"wrote {out} bytes={os.path.getsize(out)} lines={len(L)}")


if __name__ == "__main__":
    main()
