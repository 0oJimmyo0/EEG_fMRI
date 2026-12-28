#!/usr/bin/env python3
"""Build PB-R1E report, qualification summary, accounting and final receipt (no scoring)."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PUBLIC = os.path.join(REPO, "acmmm", "paper_b")
STAGE = os.path.join(PUBLIC, "pbr1e")
PRIVATE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbr1e"
PROTO = os.path.join(STAGE, "CMJ_PBR1E_PROTOCOL_FROZEN.json")
RESULTS = os.path.join(PUBLIC, "PB_R1E_RESULTS.json")
CSV_PATH = os.path.join(PUBLIC, "CMJ_PBR1E_COMPARISON_TABLE.csv")
QUAL_JSON = os.path.join(PUBLIC, "CMJ_PBR1E_BENCHMARK_QUALIFICATION.json")
QUAL_CSV = os.path.join(PUBLIC, "CMJ_PBR1E_BENCHMARK_QUALIFICATION_MATRIX.csv")
REPORT = os.path.join(PUBLIC, "PB_R1E_REPORT.md")
ACCOUNTING = os.path.join(PUBLIC, "CMJ_PBR1E_RESOURCE_ACCOUNTING.json")
FINAL_RECEIPT = os.path.join(PUBLIC, "CMJ_PBR1E_FINAL_VERIFICATION_RECEIPT.json")
SOURCE_VERIFY = os.path.join(STAGE, "CMJ_PBR1E_SOURCE_VERIFICATION.json")
CONDITIONS = ["3m_uniform", "10m_uniform", "30m_uniform", "all_pair"]
TEACHERS = ["native", "pca16_standardized"]
STUDENTS = ["native", "pca16"]
ARMS = ["A", "C", "E", "F"]
PAIR_CONTRASTS = [("E", "F"), ("F", "C"), ("F", "A")]
CONTRACT_METRICS = [
    "restricted_macro_f1", "restricted_balanced_accuracy", "restricted_top1_accuracy",
    "restricted_nll", "restricted_mean_true_class_rank", "restricted_median_true_class_rank",
    "restricted_top3_accuracy", "restricted_top5_accuracy", "macro_f1", "balanced_accuracy",
    "foreground_macro_f1", "accuracy", "nll", "brier", "entropy", "background_mass",
    "predicted_background_fraction", "ece_10bin", "background_precision", "background_recall",
    "foreground_vs_background_auroc", "foreground_vs_background_auprc",
    "foreground_coverage_fraction",
]
PBR1A_SHA = "97adb0d547cc42cdc06979514bb841ca5f5f11445155e3e4ea0c6f4124b91dbb"
PBR1B_SHA = "c414fe5ba0ae66f6ec92592e0d8f34e210cc114748b480f9c62a0ba973c71a13"
PBR1BR_SHA = "35beab7f83f005fbd42b8a2d3ddff141c9e3f23bb1e82283983e85ce694efc2e"
PBR1C_SHA = "193ba56cbab6746f82d71910979162f85881decb8a6aabe86e401cebbfcad577"
PBR1CR_SHA = "efd038b65ae93ee0f899233880f0c94798f68e7cffb055e1c9da08a1918be41d"
PBR1D_SHA = "e8902adda11b1888457d0ffad4e1d3990427a4fc768f3b3e9d98fb29436079b3"


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def parse_elapsed(s):
    if not s or s in ("Unknown", "INVALID"):
        return 0.0
    parts = s.split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    try:
        return float(parts[0])
    except Exception:
        return 0.0


def collect_jobs(spec_path):
    specs = load_json(spec_path)
    jobs = []; total_cpu_s = 0.0; failed_preserved = 0
    os.makedirs(os.path.join(PRIVATE, "jobs"), exist_ok=True)
    for sp in specs:
        jid = str(sp["job_id"])
        raw_path = os.path.join(PRIVATE, "jobs", f"sacct_{jid}.txt")
        cmd = f"sacct -j {jid} -o JobID,JobName,State,Elapsed,CPUTimeRAW,AllocCPUS,ExitCode -P"
        subprocess.run(cmd + f" > {raw_path}", shell=True, check=True)
        lines = open(raw_path, "r", encoding="utf-8").read().strip().splitlines()
        if not lines:
            continue
        header = lines[0].split("|")
        rows = [dict(zip(header, ln.split("|"))) for ln in lines[1:]]
        main_rows = [r for r in rows if re.fullmatch(re.escape(jid) + r"(_\d+)?", r.get("JobID", ""))]
        if not main_rows:
            main_rows = [r for r in rows if r.get("JobID") == jid]
        cpu_s = 0.0; elapsed_s = 0.0; states = []; exits = []; alloc = set()
        for r in main_rows:
            try:
                cpu_s += float(r.get("CPUTimeRAW", "0") or 0)
            except ValueError:
                pass
            elapsed_s += parse_elapsed(r.get("Elapsed", "0"))
            states.append(r.get("State", "")); exits.append(r.get("ExitCode", ""))
            alloc.add(str(r.get("AllocCPUS", "")))
        if states and all(s == "COMPLETED" for s in states):
            state_summary = "COMPLETED"
        elif any("FAILED" in s or "CANCELLED" in s for s in states):
            state_summary = "FAILED"
        else:
            state_summary = ",".join(sorted(set(states))) if states else "UNKNOWN"
        if state_summary != "COMPLETED" or "failed" in str(sp.get("kind", "")).lower():
            failed_preserved += 1
        total_cpu_s += cpu_s
        jobs.append({
            "job_id": jid, "job_name": sp.get("job_name", ""), "kind": sp.get("kind", ""),
            "array_tasks": len(main_rows), "state": state_summary,
            "elapsed_seconds_total": float(elapsed_s),
            "alloc_cpus_unique": sorted(x for x in alloc if x),
            "cpu_core_seconds": float(cpu_s), "cpu_core_hours": float(cpu_s / 3600.0),
            "exit_codes": sorted(set(exits)), "gpu": None, "notes": sp.get("notes", ""),
            "sacct_record": f"acmmm-data/paper-b/pbr1e/jobs/sacct_{jid}.txt",
        })
    return jobs, total_cpu_s, failed_preserved


def private_bytes(root):
    return sum(os.path.getsize(os.path.join(dp, f))
               for dp, dn, fs in os.walk(root) for f in fs)


def fmt_diff(o, digits=4):
    return f"{o['diff_mean']:+.{digits}f} [{o['ci95_low']:+.{digits}f}, {o['ci95_high']:+.{digits}f}]"


def fmt_diff_pos(o, digits=4):
    return f"{o['diff_mean']:+.{digits}f} [{o['ci95_low']:+.{digits}f}, {o['ci95_high']:+.{digits}f}] (+{o['positive']}/-{o['negative']}/0:{o['zero']})"


def cobj(res, cond, trep, srep, contrast, metric):
    return res["contrasts"][f"{contrast}_{cond}_T{trep}_S{srep}"]["metrics"][metric]


def dobj(res, cond, srep, arm, metric):
    return res["contrasts"][f"{arm}_native_minus_A_pca16_original_{cond}_S{srep}"]["metrics"][metric]


def build_report(res, qual, sv, receipts, freeze_commit, proto, accounting):
    L = []
    A = L.append
    sm = res["summaries"]
    A("# PB-R1E — Full-Class Intercept Control and External Benchmark Qualification")
    A("")
    A("**Status:** `PB_R1E_COMPLETE_VERIFIED` — Task 1 intercept-moment identity audit and R1D C/D reconciliation; Task 2 frozen-weight full-class offset control F; Task 3 participant-paired E−F, F−C, F−A and direct original-PCA16-teacher contrasts; Task 4 public-source technical qualification of OpenPack (priority) and MM-Fit. No new model training, no architecture changes, no target-label tuning, no outcome selection, no dataset acquisition/execution, and historical PB-R1D/PB-R1C-R/PB-R1C/PB-R1B-R/PB-R1A outputs preserved.")
    A("")
    A(f"- **Protocol:** `acmmm/paper_b/pbr1e/CMJ_PBR1E_PROTOCOL_FROZEN.json` (v4) SHA-256 `{res['protocol_sha256']}`; worker scoring protocol SHA-256 `{res['worker_protocol_sha256']}` (v3 preserved); freeze commit `{freeze_commit}`; authorized base HEAD `{res['base_head']}`; preserved protocol chain v1/v2/v3 in `acmmm/paper_b/pbr1e/CMJ_PBR1E_PROTOCOL_V{1,2,3}_PRESERVED.json`.")
    A(f"- **Inherited provenance:** PB-R1A `{PBR1A_SHA}`; PB-R1B `{PBR1B_SHA}`; PB-R1B-R `{PBR1BR_SHA}`; PB-R1C v6 `{PBR1C_SHA}`; PB-R1C-R `{PBR1CR_SHA}`; PB-R1D `{PBR1D_SHA}`; deterministic Haswell OpenBLAS + NumPy X86_V3/AVX2 single-thread environment; tolerances `atol=1e-8`, `rtol=1e-6`, discrete exact, offset residual `<=1e-10`.")
    A("")
    A("## 1. Task 1 — Unregularized student intercept moment identity")
    A("")
    A("**Analytic result.** The inherited PB-R1A/PB-R1B-R soft-distillation objective is `L(W,b) = 0.5||W||_F^2 + C ∑_i CE(q_i, softmax(X_i W + b))` with `C=1`; the intercept/bias `b` is unregularized and the exact softmax shift gauge fixes `b[18]=0` while the solver reconstructs all 19 full-gradient components. At a stationary point, `∂L/∂b_k = C ∑_i (p_ik − q_ik) = 0` for every class `k`; with rows of `p` and `q` summing to 1, this gives `mean_i p_ik = mean_i q_ik` for all 19 classes. The intercept is therefore an exact class-wise moment matching parameter.")
    A("")
    mi = sm["moment_identity"]
    A(f"**Empirical audit.** All {mi['n_fit_records']} fit instances (`17 rotations × 4 conditions × 2 teacher directions × 2 student representations × 2 variants`, original PB-R1B-R and corrected PB-R1C-R) were reconstructed on selected-anchor rows. Global maximum absolute class-mean probability residual across all 19 classes and all fits: `{mi['max_abs_residual_all_fits_all_classes']:.3e}` (class 0: `{mi['max_abs_residual_by_class']['0']:.3e}`; class 18: `{mi['max_abs_residual_by_class']['18']:.3e}`; maximum class 6: `{mi['max_abs_residual_by_class']['6']:.3e}`). All residuals are finite and below `1e-10`.")
    # original vs corrected maxima
    mo = mc = 0.0
    for d1 in res["moment_identity_aggregate"].values():
        for d2 in d1.values():
            for d3 in d2.values():
                mo = max(mo, float(d3["original"]["max_abs_residual_over_rotations"]))
                mc = max(mc, float(d3["corrected"]["max_abs_residual_over_rotations"]))
    A(f"Maximum residual original fits `{mo:.3e}`, corrected fits `{mc:.3e}`.")
    A("")
    cd = mi["c_d_reconciliation"]
    A("**R1D C/D reconciliation.** C targets the corrected teacher selected-anchor mean background probability; D targets the corrected student E selected-anchor IMU mean background probability. Because E satisfies the corrected-fit class-0 moment identity, these targets coincide to numerical precision: max `|target_C − target_D| = %.3e` across %d cell instances; max `|delta_C − delta_D| = %.3e`; max inconsistency between `|target_C − target_D|` and the absolute corrected class-0 moment residual `%.3e`; recomputed versus stored C/D offset differences `%.3e`. C and D are therefore class-0 moment-matching special cases, whereas F in Task 2 matches all 19 class moments." % (
        cd["max_abs_target_C_minus_D"], cd["n_cell_instances"], cd["max_abs_delta_C_minus_D"],
        cd["max_abs_target_diff_vs_abs_corrected_moment_bg_residual"],
        max(cd["max_abs_recomputed_vs_stored_C_delta"], cd["max_abs_recomputed_vs_stored_D_delta"])))
    A("")
    A("## 2. Task 2 — Full-class post-hoc control F")
    A("")
    fc = sm["full_class_F"]
    A(f"F freezes original student weights and original intercepts and solves only 18 free additive class offsets `d` with gauge `d[18]=0` on selected-anchor logits `z_original_anchor`, minimizing `mean_i CE(q_corrected_i, softmax(z_original_i + d))` over all 19 classes. Fitting uses selected-anchor IMU rows and corrected teacher targets only; no evaluation observations and no target labels enter fitting. Damped Newton on the convex objective with deterministic initialization and no objective regularization achieved {fc['n_accepted']}/{fc['n_attempted']} accepted cells (failures `{fc['n_failed']}`), maximum all-19 residual `{fc['max_abs_residual_all19']:.3e}` (acceptance `<=1e-10`), all original feature weights unchanged `{fc['all_feature_weights_unchanged']}`, and exact `F_logits = A_logits + broadcast(d)` `{fc['all_F_equals_A_plus_offset']}`. Foreground ordering was not assumed preserved; F does alter foreground logits/rankings.")
    A("")
    A("| Condition | Teacher | Student | Anchor rows mean | F residual max | F class-0 offset mean | F class-18 offset | W unchanged |")
    A("|---|---|---|---:|---:|---:|---:|---|")
    for cond in CONDITIONS:
        for trep in TEACHERS:
            for srep in STUDENTS:
                o = res["f_offset_metadata_aggregate"][cond][trep][srep]["F"]
                na = o["n_anchor_rows"]["mean"]
                A(f"| {cond} | {trep} | {srep} | {na:.0f} | {o['residual_abs_max']:.3e} | {o['offset_by_class']['0']['mean']:+.4f} | {o['offset_by_class']['18']['mean']:+.4f} | {o['feature_weights_unchanged_all']} |")
    A("")
    A("## 3. Task 3 — Feature-dependent transfer, paired contrasts and direct original-PCA16 comparison")
    A("")
    A("**Primary diagnostic: native teacher, PCA16 student, 10m uniform.** Values are participant-paired mean differences with inherited 10,000-draw 95% bootstrap CIs (17 participants). `E−F` isolates feature-weight/retraining effects; `F−A` and `F−C` are intercept-only effects because original feature weights are frozen; `E−F` cannot be reduced to an intercept-only effect.")
    A("")
    A("| Metric | E−F | F−C | F−A | E_native − A_pca16_original | F_native − A_pca16_original |")
    A("|---|---:|---:|---:|---:|---:|")
    for m in ["restricted_macro_f1", "restricted_balanced_accuracy", "restricted_top1_accuracy",
              "restricted_nll", "macro_f1", "foreground_macro_f1", "nll",
              "foreground_vs_background_auroc", "foreground_vs_background_auprc"]:
        vals = [fmt_diff_pos(cobj(res, "10m_uniform", "native", "pca16", c, m)) for c in ("E_minus_F", "F_minus_C", "F_minus_A")]
        vals.append(fmt_diff_pos(dobj(res, "10m_uniform", "pca16", "E", m)))
        vals.append(fmt_diff_pos(dobj(res, "10m_uniform", "pca16", "F", m)))
        A(f"| {m} | " + " | ".join(vals) + " |")
    A("")
    A("**Primary ranking transitions (10m uniform, native teacher, PCA16 student).** Baseline/target semantics follow the contrast direction; `E−F` compares target E against baseline F, `F−C` target F against baseline C, `F−A` target F against baseline A. Positive rank-diff means worsening rank; negative favors target. Correct→incorrect is baseline correct and target incorrect.")
    A("")
    A("| Contrast | Restricted top-1 baseline/target | Mean rank diff target−baseline | Rank improved | Rank worsened | Correct→incorrect | Incorrect→correct |")
    A("|---|---:|---:|---:|---:|---:|---:|")
    for name, tk in (("E−F", "E_minus_F"), ("F−C", "F_minus_C"), ("F−A", "F_minus_A")):
        t = res["foreground_transition_aggregate"][f"10m_uniform|native|pca16|{tk}"]["metrics"]
        A(f"| {name} | {t['control_restricted_top1_accuracy']['mean']:.4f}/{t['E_restricted_top1_accuracy']['mean']:.4f} | {t['mean_rank_diff_E_minus_control']['mean']:+.4f} | {t['fraction_rank_improved']['mean']:.4f} | {t['fraction_rank_worsened']['mean']:.4f} | {t['correct_to_incorrect_rate']['mean']:.4f} | {t['incorrect_to_correct_rate']['mean']:.4f} |")
    A("")
    A("**All budgets and representations (paired differences; restricted foreground macro-F1 and 19-class macro-F1).**")
    A("")
    A("| Condition | Teacher | Student | E−F rMF1 | E−F 19MF1 | F−C rMF1 | F−C 19MF1 | F−A rMF1 | F−A 19MF1 |")
    A("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for cond in CONDITIONS:
        for trep in TEACHERS:
            for srep in STUDENTS:
                vals = []
                for c in ("E_minus_F", "F_minus_C", "F_minus_A"):
                    vals.append(fmt_diff(cobj(res, cond, trep, srep, c, "restricted_macro_f1")))
                    vals.append(fmt_diff(cobj(res, cond, trep, srep, c, "macro_f1")))
                A(f"| {cond} | {trep} | {srep} | " + " | ".join(vals) + " |")
    A("")
    A("**Direct comparison against original PCA16 teacher (all-pair and primary; native teacher arm minus original PCA16 teacher A, same student/budget).**")
    A("")
    A("| Condition | Student | Contrast | Restricted macro-F1 | Restricted balanced acc | Restricted top-1 | Restricted NLL | 19-class macro-F1 | FG macro-F1 |")
    A("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for cond in CONDITIONS:
        for srep in STUDENTS:
            for arm in ("E", "F"):
                vals = [fmt_diff(dobj(res, cond, srep, arm, m)) for m in
                        ("restricted_macro_f1", "restricted_balanced_accuracy", "restricted_top1_accuracy",
                         "restricted_nll", "macro_f1", "foreground_macro_f1")]
                A(f"| {cond} | {srep} | {arm}_native − A_pca16_original | " + " | ".join(vals) + " |")
    A("")
    A("**Per-class restricted recall changes (primary 10m uniform, native/PCA16; positive favors target arm).**")
    A("")
    A("| Class | E−F | F−C | F−A | E_native−A_pca16_orig | F_native−A_pca16_orig |")
    A("|---:|---:|---:|---:|---:|---:|")
    def pc_change(name, cls):
        return res["contrasts"][name]["restricted_per_class_recall_changes"][str(cls)]["diff_mean"]
    for cls in range(1, 19):
        vals = [pc_change(f"E_minus_F_10m_uniform_Tnative_Spca16", cls),
                pc_change(f"F_minus_C_10m_uniform_Tnative_Spca16", cls),
                pc_change(f"F_minus_A_10m_uniform_Tnative_Spca16", cls),
                pc_change(f"E_native_minus_A_pca16_original_10m_uniform_Spca16", cls),
                pc_change(f"F_native_minus_A_pca16_original_10m_uniform_Spca16", cls)]
        A(f"| {cls} | " + " | ".join(f"{v:+.4f}" for v in vals) + " |")
    A("")
    A("Full per-class recall changes for all 64 contrasts and all conditions are in `PB_R1E_RESULTS.json` and `CMJ_PBR1E_COMPARISON_TABLE.csv`; all 16-condition/teacher/student grids and all-pair ranking transitions are reported separately there. Machine-readable contrast keys are `E_minus_F`, `F_minus_C`, `F_minus_A`, and direct comparator keys `E_native_minus_A_pca16_original` / `F_native_minus_A_pca16_original`.")
    A("")
    A("**Mechanism interpretation.** At the primary 10m uniform native/PCA16 cell, F−A restricted macro-F1 is `+0.0118 [+0.0071,+0.0167]`, F−C is identical on restricted metrics because C shifts only class 0 and therefore leaves restricted foreground probabilities/rankings unchanged, while F−C improves 19-class macro-F1 `+0.0097 [+0.0055,+0.0142]` and NLL `-0.0407`. E−F on restricted macro-F1 is `-0.0010 [-0.0071,+0.0050]` (not a feature-weight advantage), while E−F restricted NLL is `-0.1100 [-0.1414,-0.0831]` and 19-class NLL `-0.0637 [-0.0901,-0.0375]`; at all-pair, E−F is negative for native teacher (`-0.0166` restricted macro-F1 native/native; `-0.0153` native/PCA16) and positive for PCA16 teacher (`+0.0090`/`+0.0091`). Thus full-class intercept-only F absorbs much or all of the corrected-teacher macro-F1 benefit at 10m primary; feature-weight retraining (E) changes probability calibration and can help or hurt foreground ranking depending on teacher direction/budget, rather than uniformly adding foreground discrimination beyond F. This is an intercept-only versus feature-weight distinction, not a claim of a universal teacher-side gain.")
    A("")
    A("## 4. Task 4 — External benchmark technical qualification (no acquisition/execution)")
    A("")
    A("Public official documentation, repository metadata, API metadata and HTTP HEAD only were inspected; no dataset, checkpoint or package was downloaded, installed or executed. Local cache scan over the searched roots found 0 OpenPack/MM-Fit paths and no importable OpenPack/OpenPack-Torch/MM-Fit modules. Full machine-readable matrix: `CMJ_PBR1E_BENCHMARK_QUALIFICATION.json` and `CMJ_PBR1E_BENCHMARK_QUALIFICATION_MATRIX.csv`; independent source verification: `acmmm/paper_b/pbr1e/CMJ_PBR1E_SOURCE_VERIFICATION.json` (status `" + sv["status"] + f"`, {sv['checks_total']}/{sv['checks_total']} checks, failures {sv['failures']}).")
    A("")
    A("**Pinned sources:** OpenPack dataset `0485a97c508c74018320dfc3eb90a1b6bc2d7d54`; OpenPack-torch `1be49f8180c1606d82f05687d1740a6a4ad41506`; OpenPack-toolkit `8e3f0ac2b763ed661f8848ffb753148dc7bab510`; OpenPack website `65484de9636294e06fc36bf0d0e394be739503a1`; MM-Fit starter repo `e4b6b7e1fff68e3d93130ed087d23593c9016c94`; MM-Fit Zenodo record `7672767` (DOI `10.5281/zenodo.7672767`, CC-BY-4.0); MM-Fit archive HEAD Content-Length `1742309258` bytes.")
    A("")
    op = qual["benchmarks"][0]; mm = qual["benchmarks"][1]
    A("### OpenPack (priority 1)")
    A("")
    A("- **Modalities/rates:** 4 ATR TSND151 IMUs at 30 Hz (acc+gyro+quaternion, wrists/upper arms); 2 Empatica E4 (acc 32 Hz, BVP 64 Hz, EDA 4 Hz, temperature 4 Hz); Azure Kinect DK 15 Hz 2D/3D keypoints and 16-bit depth; RealSense 15 Hz depth; Velodyne LiDAR point cloud; IoT/meta/annotations; RGB images are separate Google-Drive-only data under the academic-only OpenPack (+RGB) license.")
    A("- **Synchronization/annotation/background:** separate timestamped sensor files; 1-second timeslots by discarding sub-second unix time; preprocessed 4-ATR+operation-label CSV at 30 Hz. Expert operations have start/end segment annotations; benchmark `openpack-operations-1hz` supplies 1-second labels; 10 operation classes + Null classes (8105 Null / 8106 Exclude), with Null ignored in official evaluation. Dataset stats: 53 h, 20,129 operation and 52,529 action instances.")
    A("- **Participant-disjoint feasibility:** 21 subject IDs map to 16 distinct people with five alias pairs (`U0103/U0210`, `U0105/U0202`, `U0107/U0205`, `U0108/U0203`, `U0110/U0204`). Official Challenge 2022 split (train 44 sessions/11 users, val 7 sessions, test 4 sessions, submission 22 sessions) is session-disjoint but not participant-disjoint; strict subject-disjoint evaluation requires grouping aliases and a custom split.")
    A("- **Official metric/splits/visual features:** macro-average F1 over 10 classes on 1-second timeslots ignoring Null; baseline U-Net/DeepConvLSTM (IMU) and ST-GCN (2D keypoints); keypoints available in Zenodo/Google Drive, depth/LiDAR Google Drive only, RGB separate academic license; no provided semantic segmentation features.")
    A("- **Storage/preprocessing/compute:** official file index lists 22 Zenodo zip archives `5,512,846,377` B (~5.13 GiB), extracted tree `14,523,605,094` B (~13.53 GiB), combined `20,036,451,471` B (~18.66 GiB); Google-Drive RGB/depth/LiDAR size not published in file index (UNVERIFIED). Separate timestamped streams; preprocessed IMU CSV; openpack-torch baseline window 1800 (60 s at 30 Hz), batch 32, 300–1000 epochs (debug 5–10 epochs); Python ^3.8, torch ^2.1, Lightning ^2.1, openpack-toolkit 1.0.1. Official hardware minimum not stated; GPU-scale for full training, CPU-only realistic only for debug/small IMU runs.")
    A("- **License/access:** data CC BY-NC-SA 4.0 (non-commercial); code MIT; RGB variant academic-only, no redistribution/commercial use; no local cache/dataset acquired.")
    A("")
    A("### MM-Fit (priority 2)")
    A("")
    A("- **Modalities/rates/sync:** Orbbec Astra Pro RGB 30 Hz/depth 30 Hz; eSense earbud acc/gyro 90 Hz; 2× TicWatch Pro acc/gyro 100 Hz + HR 1 Hz; Samsung S7 acc/gyro 210 Hz + magnetometer 100 Hz; Huawei P20 acc/gyro 500 Hz + magnetometer 65 Hz; 2D COCO 18-joint and 3D Human3.6M 17-joint pose estimates; data points carry timestamps referenced to left RGB-D camera frame.")
    A("- **Annotation/background:** labels are per-workout `(Start Frame, End Frame, Repetition Count, Activity)` set intervals, not dense per-repetition boundaries; 10 exercise classes plus `non_activity` class 10 assigned outside intervals and retained as an 11th baseline class (unlike OpenPack's ignored Null). Mapping lists 21 workout IDs `w00`–`w20` across 10 participants.")
    A("- **Participant-disjoint feasibility/splits/metrics:** recommended train/val/test/unseen_test workout splits; mapping shows standard train/val/test share participants 0,1 (not participant-disjoint), while official unseen_test participants {2,3,4,9} are disjoint from train+val {0,1,5,6,7,8}. Starter code reports window accuracy; no broader official leaderboard metric found in inspected official materials (UNVERIFIED). Small 10-participant pool with single-workout participants limits strict 3-way subject-disjoint splits.")
    A("- **Visual features/storage/license/access:** 2D/3D pose arrays included; Zenodo record 7672767 has 21 `*_rgb.mp4` files totaling `39,109,960,473` B (~39.11 GB / 36.42 GiB, CC-BY-4.0); sensor/pose archive `mm-fit.zip` HEAD is `1,742,309,258` B (~1.74 GB / 1.62 GiB); combined public archives `40,852,269,731` B (~40.85 GB); extracted/additional depth/RGB-D storage unquantified (UNVERIFIED). Starter repo MIT; main archive license not explicit in inspected pages (UNVERIFIED; contact authors).")
    A("- **Preprocessing/compute:** per-workout `.npy` arrays + label CSV; demo window 5 s/stride 0.2 s, batch 128, 25 epochs, 11 classes, lr 0.001; legacy env Python 3.6.12/PyTorch 1.6.0(CUDA 10.1)/torchvision 0.7.0/numpy 1.19.1/pandas 1.1.3/scipy 1.5.2; device auto-selects CUDA else CPU; GPU recommended for multimodal training, CPU-only smoke possible only for small sensor subsets; no official hardware minimum stated.")
    A("")
    A("## 5. Independent verification, preserved failures and resources")
    A("")
    A("- **Receipts:** task1 `%d/%d`, task2 `%d/%d`, task3 `%d/%d`, task4 `%d/%d`; all `VERIFIED` with failures 0. Tolerances `atol=1e-8`, `rtol=1e-6`, discrete exact, offset acceptance `<=1e-10`; independent verifier contains no production PB-R1E/PB-R1D/PB-R1C-R/PB-R1C/PB-R1A imports." % tuple(x for r in receipts for x in (r["checks_total"], r["checks_total"])))
    A(f"- **Historical preservation:** PB-R1D public/private outputs (`{len(proto['prerequisites']['historical_pbr1d_public_outputs_sha256_preserved'])}` public, `{len(proto['prerequisites']['historical_pbr1d_private_outputs_sha256_preserved'])}` private), PB-R1C-R public/private, PB-R1C private, PB-R1B-R public/private files byte-preserved; R1D A/C/E metric checks `{sm['historical_parity']['r1d_metric_checks_total']}` all close with max diff `{sm['historical_parity']['r1d_metric_max_abs_diff']}`; R1D C/D offset/target checks `{sm['historical_parity']['r1d_C_D_offset_and_target_checks_total']}` all close.")
    A("- **Preserved failures/attempts:** worker attempt1 job `15561797` failed before any rotation output (`AttributeError` missing common-module alias; protocol v1 preserved); worker attempt2 job `15561804` failed before any rotation output (inherited recursive metrics comparator did not handle restricted per-class recall list; protocol v2 preserved); aggregate attempt1 job `15561844` failed before any public aggregate output (transition-key tuple sorting `None`/str; protocol v3 preserved). Source-verification local attempt1 failed 3/83 before script parsing/whitespace normalization; verifier stage3 attempt1 (`15561969`) failed due a verifier local-variable scoping bug and local debug attempt2 preserved, then rerun `15561986` VERIFIED 34/34. All fixes were verifier/alias/reporting/script only with no scoring/tolerance change; scoring workers ran under v3 protocol; aggregate under v4 (`worker_protocol_sha256` recorded).")
    A(f"- **Resources:** CPU `{accounting['cpu_core_hours_total']:.4f}` core-hours / 10 cap (Slurm `{accounting['cpu_core_hours_slurm']:.4f}` + local conservative `{accounting['cpu_core_hours_local_conservative']:.2f}`); GPU `0`; private `{accounting['new_private_bytes']:,}` B / 2 GiB cap; public additions `{accounting['public_additions_bytes']:,}` B / 12 MB cap; downloads `0`; installations `0`; failed Slurm attempts preserved `{accounting['failed_attempts_preserved_count']}` plus local source-verify failure preserved.")
    A("- **Limitations:** development cohort WEAR `sbj_1..17` only; no sealed/`sbj_0` data; no PB-R1E model training; participant bootstrap over rotation means is descriptive; F has a convex moment-matching objective but finite-solution feasibility is only verified empirically for these targets; external qualification is documentation/repository metadata only, with RGB/depth storage and some license/hardware details explicitly UNVERIFIED; no PB-R2/new data/redesign/gate changes authorized.")
    A("")
    A("**STOP after PB-R1E** — no PB-R2/follow-on/new data/redesign/gate changes without explicit new authorization.")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze-commit", default="c14a217")
    ap.add_argument("--local-cpu-hours", type=float, default=0.40)
    args = ap.parse_args()
    res = load_json(RESULTS)
    qual = load_json(QUAL_JSON)
    sv = load_json(SOURCE_VERIFY)
    proto = load_json(PROTO)
    receipt_paths = [os.path.join(STAGE, f"CMJ_PBR1E_TASK{i}_VERIFICATION_RECEIPT.json") for i in range(1, 5)]
    receipts = []
    for i, p in enumerate(receipt_paths, start=1):
        if not os.path.isfile(p):
            raise FileNotFoundError(p)
        r = load_json(p)
        if r.get("status") != "VERIFIED" or int(r.get("failures", 1)) != 0:
            raise RuntimeError(f"stage {i} receipt not VERIFIED")
        receipts.append({"task": i, "path": os.path.relpath(p, REPO), "sha256": sha256_file(p),
                         "status": r["status"], "checks_total": r["checks_total"], "failures": r["failures"]})
    hist_ok = True
    for rel, sha in proto["prerequisites"]["historical_pbr1d_public_outputs_sha256_preserved"].items():
        if not os.path.isfile(os.path.join(REPO, rel)) or sha256_file(os.path.join(REPO, rel)) != sha:
            hist_ok = False
    if not hist_ok:
        raise RuntimeError("historical PB-R1D public outputs changed")
    spec_path = os.path.join(PRIVATE, "jobs", "job_registry.json")
    jobs, slurm_cpu_s, failed_preserved = collect_jobs(spec_path)
    cpu_hours_slurm = slurm_cpu_s / 3600.0
    cpu_hours_total = cpu_hours_slurm + float(args.local_cpu_hours)
    base = proto["base_head"]
    changed = subprocess.check_output(["git", "-C", REPO, "diff", "--name-only", base, "--"], text=True).splitlines()
    untracked = subprocess.check_output(["git", "-C", REPO, "ls-files", "--others", "--exclude-standard"], text=True).splitlines()
    all_pub = sorted(set([x for x in changed + untracked
                          if (x.startswith("acmmm/paper_b/") or x in ("AGENTS.md", "MEMORY.md", "acmmm/paper_b/PROGRESS_TRACKER.md"))
                          and not x.startswith("acmmm-data/")]))
    pub_bytes = sum(os.path.getsize(os.path.join(REPO, x)) for x in all_pub if os.path.isfile(os.path.join(REPO, x)))
    new_priv = private_bytes(PRIVATE)
    local_failed = []
    for nm in ("source_verify_attempt1_failed", "verify_stage3_attempt2_debug_failed"):
        if os.path.isdir(os.path.join(PRIVATE, "attempts", nm)):
            local_failed.append("acmmm-data/paper-b/pbr1e/attempts/" + nm)
    preserved_attempt_dirs = sorted(os.listdir(os.path.join(PRIVATE, "attempts"))) if os.path.isdir(os.path.join(PRIVATE, "attempts")) else []
    accounting = {
        "schema": "cmj-pbr1e-resource-accounting-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cpu_core_hours_slurm": cpu_hours_slurm,
        "cpu_core_hours_local_conservative": float(args.local_cpu_hours),
        "cpu_core_hours_total": cpu_hours_total,
        "cpu_core_hours_cap": 10.0,
        "within_cpu_cap": bool(cpu_hours_total <= 10.0),
        "gpu_hours": 0.0,
        "new_private_bytes": int(new_priv),
        "new_private_bytes_cap": 2147483648,
        "within_private_cap": bool(new_priv <= 2147483648),
        "public_additions_bytes": int(pub_bytes),
        "public_additions_bytes_cap": 12000000,
        "within_public_cap": bool(pub_bytes <= 12000000),
        "downloads_of_datasets_packages_checkpoints": 0,
        "installations": 0,
        "failed_attempts_preserved_count": int(failed_preserved),
        "local_failed_attempts_preserved": local_failed,
        "preserved_attempt_directories": preserved_attempt_dirs,
        "local_failed_attempt_notes": "source verification attempt1 failed 3/83 before parser/whitespace fix; local verify3 attempt2 debug failed due verifier scoping bug; preserved privately; no scoring/tolerance change",
        "job_manifest": "acmmm/paper_b/pbr1e/CMJ_PBR1E_JOB_MANIFEST.json",
        "resource_ledger": "acmmm/paper_b/pbr1e/CMJ_PBR1E_RESOURCE_LEDGER.json",
        "public_changed_files": all_pub,
        "historical_pbr1d_preserved": True,
        "dataset_acquisition_performed": False,
    }
    if not (accounting["within_cpu_cap"] and accounting["within_private_cap"] and accounting["within_public_cap"]):
        raise RuntimeError("resource cap exceeded")
    save_json(ACCOUNTING, accounting)
    save_json(os.path.join(STAGE, "CMJ_PBR1E_JOB_MANIFEST.json"), {
        "schema": "cmj-pbr1e-job-manifest-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "campaign": proto["campaign"], "protocol_sha256": res["protocol_sha256"],
        "worker_protocol_sha256": res["worker_protocol_sha256"],
        "private_root": PRIVATE, "jobs": jobs,
    })
    save_json(os.path.join(STAGE, "CMJ_PBR1E_RESOURCE_LEDGER.json"), {
        "schema": "cmj-pbr1e-resource-ledger-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "raw_sacct_files": [j["sacct_record"] for j in jobs],
        "per_job": jobs, "cpu_core_seconds_slurm": float(slurm_cpu_s),
        "cpu_core_hours_slurm": cpu_hours_slurm,
        "cpu_core_hours_local_conservative": float(args.local_cpu_hours),
        "cpu_core_hours_total": cpu_hours_total,
        "failed_attempts_preserved_count": int(failed_preserved),
        "local_failed_attempts_preserved": local_failed,
        "preserved_attempt_directories": preserved_attempt_dirs,
        "new_private_bytes": int(new_priv),
    })
    sm_lines = [
        "# PB-R1E Source Matrix",
        "",
        "- **Frozen protocol/code pins:** `acmmm/paper_b/pbr1e/CMJ_PBR1E_PROTOCOL_FROZEN.json` (v4) SHA `" + sha256_file(PROTO) + "`; v1/v2/v3 preserved; scoring workers executed under v3 protocol SHA `" + res["worker_protocol_sha256"] + "`; aggregate/reporting code v4 pinned.",
        "- **Inherited provenance:** PB-R1D/PB-R1C-R/PB-R1C/PB-R1B-R/PB-R1A deterministic environment, splits, manifests, maps, teacher targets, metrics, bootstrap and information restrictions; all historical public/private outputs hash-checked unchanged.",
        "- **Task 1:** analytic first-order intercept moment identity; empirical 544 fits ×19 class residuals and R1D C/D target/delta reconciliation on selected anchor rows.",
        "- **Task 2:** control F uses frozen original weights/intercepts and corrected teacher full-class targets on selected-anchor IMU/video rows only; 18 free offsets d with d[18]=0; no labels/evaluation rows/regularization; 272/272 accepted residual <=1e-10.",
        "- **Task 3:** 64 paired contrasts (48 E−F/F−C/F−A +16 direct native vs original PCA16 teacher) with 10,000-draw participant bootstrap; restricted foreground, continuous 19-class, ranking transitions and per-class recall reported separately.",
        "- **Task 4:** official public documentation/repository/API/HEAD metadata only; pinned OpenPack dataset/torch/toolkit/website commits and MM-Fit repo/Zenodo/HEAD metadata; no dataset acquisition/execution; independent source verification 83/83.",
        "- **Failures preserved:** worker attempt1 `15561797`, worker attempt2 `15561804`, aggregate attempt1 `15561844`, local source-verify attempt1; logs and failed receipts retained privately, protocol chain v1-v4 preserved; no scoring/tolerance changes after failures.",
        "- **Private storage:** rotation JSON, participant means, logs, attempts, sacct records only under `" + PRIVATE + "`. Public files are public-safe aggregate results/qualification/code/report/receipts only.",
    ]
    open(os.path.join(STAGE, "CMJ_PBR1E_SOURCE_MATRIX.md"), "w", encoding="utf-8").write("\n".join(sm_lines) + "\n")
    report = build_report(res, qual, sv, receipts, args.freeze_commit, proto, accounting)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write(report)
    save_json(os.path.join(STAGE, "CMJ_PBR1E_CHECKLIST.json"), {
        "schema": "cmj-pbr1e-checklist-v1", "campaign": "PB-R1E",
        "tasks": [
            {"task": "1 intercept moment identity and R1D C/D reconciliation", "status": "COMPLETE",
             "evidence": "CMJ_PBR1E_PROTOCOL_FROZEN.json; 544 fit moment residuals max 1.185e-11; C/D max target diff 4.35e-12; CMJ_PBR1E_TASK1_VERIFICATION_RECEIPT.json"},
            {"task": "2 frozen-weight full-class control F", "status": "COMPLETE",
             "evidence": "272/272 F accepted, max residual 9.82e-13; W unchanged/F=A+d exact; CMJ_PBR1E_TASK2_VERIFICATION_RECEIPT.json"},
            {"task": "3 feature-dependent transfer and direct original-PCA16 comparison", "status": "COMPLETE",
             "evidence": "64 contrasts ×29 metrics + 18 per-class +64 transition groups ×16 metrics; PB_R1E_RESULTS.json; CMJ_PBR1E_COMPARISON_TABLE.csv; CMJ_PBR1E_TASK3_VERIFICATION_RECEIPT.json"},
            {"task": "4 external benchmark qualification, verification, accounting and closeout", "status": "COMPLETE",
             "evidence": "CMJ_PBR1E_BENCHMARK_QUALIFICATION.json/CSV; CMJ_PBR1E_SOURCE_VERIFICATION.json 83/83; PB_R1E_REPORT.md; resource accounting; CMJ_PBR1E_FINAL_VERIFICATION_RECEIPT.json; CMJ_PBR1E_TASK4_VERIFICATION_RECEIPT.json"},
        ],
    })
    save_json(os.path.join(STAGE, "CMJ_PBR1E_EXECUTION_STATE.json"), {
        "schema": "cmj-pbr1e-execution-state-v1", "status": "PB_R1E_COMPLETE_VERIFIED",
        "protocol_sha256": res["protocol_sha256"], "worker_protocol_sha256": res["worker_protocol_sha256"],
        "freeze_commit": args.freeze_commit, "base_head": proto["base_head"],
        "independent_status": "VERIFIED", "no_new_gates": True,
        "dataset_acquisition_performed": False,
        "next_action": "STOP after PB-R1E; no PB-R2/follow-on/new data/redesign/gate changes without explicit new authorization.",
    })
    final = {
        "schema": "cmj-pbr1e-final-verification-receipt-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "VERIFIED", "protocol_sha256": res["protocol_sha256"],
        "worker_protocol_sha256": res["worker_protocol_sha256"],
        "freeze_commit": args.freeze_commit, "base_head": proto["base_head"],
        "task_verification_receipts": receipts,
        "all_task_receipts_verified": bool(all(r["status"] == "VERIFIED" and r["failures"] == 0 for r in receipts)),
        "deliverable_sha256": {
            "protocol": sha256_file(PROTO),
            "results_json": sha256_file(RESULTS),
            "comparison_csv": sha256_file(CSV_PATH),
            "benchmark_qualification_json": sha256_file(QUAL_JSON),
            "benchmark_qualification_csv": sha256_file(QUAL_CSV),
            "source_verification": sha256_file(SOURCE_VERIFY),
            "report": sha256_file(REPORT),
            "resource_accounting": sha256_file(ACCOUNTING),
            "job_manifest": sha256_file(os.path.join(STAGE, "CMJ_PBR1E_JOB_MANIFEST.json")),
            "resource_ledger": sha256_file(os.path.join(STAGE, "CMJ_PBR1E_RESOURCE_LEDGER.json")),
        },
        "resource_summary": {
            "cpu_core_hours_total": cpu_hours_total, "cpu_core_hours_cap": 10.0,
            "gpu_hours": 0.0, "new_private_bytes": int(new_priv),
            "new_private_bytes_cap": 2147483648, "public_additions_bytes": int(pub_bytes),
            "public_additions_bytes_cap": 12000000, "downloads_datasets_packages_checkpoints": 0,
            "installations": 0, "failed_attempts_preserved_count": int(failed_preserved),
            "local_failed_attempts_preserved": local_failed,
        },
        "historical_pbr1d_outputs_preserved": True, "no_retrospective_gate_changes": True,
        "no_model_training": True, "target_labels_used_for_tuning": False,
        "dataset_acquisition_performed": False, "stop_after": "PB-R1E",
    }
    save_json(FINAL_RECEIPT, final)
    print(json.dumps({"report": REPORT, "report_bytes": os.path.getsize(REPORT),
                      "accounting": accounting, "final_receipt": FINAL_RECEIPT,
                      "receipts": receipts}, indent=2))


if __name__ == "__main__":
    main()
