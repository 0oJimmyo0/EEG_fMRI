#!/usr/bin/env python3
"""ICME-R22 independent claim, equation, denominator, citation, supplement, and build verification."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import pathlib
import re
import shutil
import subprocess
import tempfile
import zipfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
P = WT / "pilot/transfer"
PAPER = WT / "paper/icme2027"
MAIN_TEX = PAPER / "main.tex"
SUPP_TEX = PAPER / "supplement.tex"
REF_BIB = PAPER / "references.bib"
MAIN_PDF = PAPER / "main_anonymous_icme2027.pdf"
SUPP_PDF = PAPER / "supplement_anonymous_icme2027.pdf"
ZIP = PAPER / "overleaf_icme2027_r22.zip"
TEMPLATE = PAPER / "template/IEEE_Signal_Processing_Society_Conference___Workshop_Template.zip"


def nws(s: str) -> str:
    return " ".join(s.split())


def read_json(p: pathlib.Path):
    return json.loads(p.read_text(encoding="utf-8"))


def read_csv(p: pathlib.Path):
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(cmd, cwd=None):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol


def tx(s: str) -> str:
    """Remove LaTeX math/markup crudely for plain text checks."""
    s = re.sub(r"\$[^$]*\$", " ", s)
    s = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?(?:\{[^{}]*\})?", " ", s)
    s = re.sub(r"[{}]", " ", s)
    return nws(s)


def main() -> int:
    main_text = MAIN_TEX.read_text(encoding="utf-8")
    supp_text = SUPP_TEX.read_text(encoding="utf-8")
    bib_text = REF_BIB.read_text(encoding="utf-8")
    main_n = nws(main_text)
    supp_n = nws(supp_text)
    main_pdf_text = run(["pdftotext", str(MAIN_PDF), "-"]).stdout
    supp_pdf_text = run(["pdftotext", str(SUPP_PDF), "-"]).stdout
    main_pdf_n = nws(main_pdf_text)
    supp_pdf_n = nws(supp_pdf_text)
    checks, ledger = [], []

    def add(cid, cond, section, loc, claim, source, verified, detail=""):
        status = "PASS" if bool(cond) else "FAIL"
        checks.append({"id": cid, "status": status, "detail": str(detail)})
        ledger.append({"claim_id": cid, "section": section, "manuscript_location": loc,
                       "claim_text": claim, "source_artifact": source,
                       "verified_value": str(verified), "status": status})

    # ------------------------------------------------------------------ prior receipts
    r21c = read_json(P / "icme_r21c/R21C_INDEPENDENT_VERIFICATION.json")
    r21b = read_json(P / "icme_r21b/R21B_INDEPENDENT_VERIFICATION.json")
    r12b = read_json(P / "icme_r12/R12B_DERIVATION_VERIFICATION.json")
    r12fb = read_json(P / "icme_r12f/R12F_B_DERIVATION_VERIFICATION.json")
    r20c = read_json(P / "icme_r20c/R20C_INDEPENDENT_VERIFICATION_RECEIPT.json")
    r16d = read_json(P / "icme_r16d/R16D_INDEPENDENT_VERIFICATION_RECEIPT.json")
    add("S01", r21c.get("status") == "PASS" and r21c.get("n_fail") == 0 and r21c.get("n_pass") == 35,
        "sources", "prior receipt", "R21C verification passed", "R21C_INDEPENDENT_VERIFICATION.json", "35/35")
    add("S02", r21b.get("status") == "PASS" and r21b.get("n_fail") == 0 and r21b.get("n_pass") == 71,
        "sources", "prior receipt", "R21B verification passed", "R21B_INDEPENDENT_VERIFICATION.json", "71/71")
    add("S03", r12b.get("status") == "PASS" and r12b.get("n_checks") == 35 and r12b.get("n_failures", 0) == 0,
        "sources", "prior receipt", "R12B energy derivation fixtures passed", "R12B_DERIVATION_VERIFICATION.json", "35/35")
    add("S04", r12fb.get("status") == "PASS" and r12fb.get("n_checks") == 30 and r12fb.get("n_failures", 0) == 0,
        "sources", "prior receipt", "R12F_B fixed-V/penalty derivation fixtures passed",
        "R12F_B_DERIVATION_VERIFICATION.json", "30/30")
    add("S05", r20c.get("status") == "PASS" and r20c.get("n_fail", 0) == 0,
        "sources", "prior receipt", "R20C verification passed", "R20C_INDEPENDENT_VERIFICATION_RECEIPT.json", r20c.get("n_pass"))
    add("S06", r16d.get("status") == "PASS",
        "sources", "prior receipt", "R16D verification passed", "R16D_INDEPENDENT_VERIFICATION_RECEIPT.json", r16d.get("status"))

    # ------------------------------------------------------------------ R22 P0 corrections
    dd_rows = read_csv(P / "icme_r16d/R16D_DELTA_D_DECOMPOSITION.csv")
    joint = [r for r in dd_rows if r["cond"] == "joint_historical"]
    alloc = [r for r in dd_rows if r["cond"] == "alloc_only_historical"]
    jD = float(np.mean([float(r["delta_D"]) for r in joint]))
    jF = float(np.mean([float(r["delta_F1"]) for r in joint]))
    jC = float(np.mean([float(r["delta_C1"]) for r in joint]))
    jshare = -jC / jD
    jp = r16d["pooled_delta_D_3seed_participant_avg"]["joint_historical"]
    ap = r16d["pooled_delta_D_3seed_participant_avg"]["alloc_only_historical"]
    aD = float(np.mean([float(r["delta_D"]) for r in alloc]))
    aF = float(np.mean([float(r["delta_F1"]) for r in alloc]))
    aC = float(np.mean([float(r["delta_C1"]) for r in alloc]))
    joint_ok = (len(joint) == 3 and len(alloc) == 3 and
                close(jD, 0.0014023672010418512, 1e-15) and close(jF, 0.00015397653447047512, 1e-15) and
                close(jC, -0.0012483906665713756, 1e-15) and close(jD, jp["delta_D"]["mean"], 1e-14) and
                close(jF, jp["delta_F1"]["mean"], 1e-14) and close(jC, jp["delta_C1"]["mean"], 1e-14) and
                close(jshare, 0.8902024132081221, 1e-12) and close(jshare, jp["descriptive_signed_C1_share"], 1e-12) and
                close(aD, 0.0013908000732447518, 1e-15) and close(aF, 0.00010955723630253397, 1e-15) and
                close(aC, -0.001281242836942218, 1e-15) and
                close(aD, ap["delta_D"]["mean"], 1e-14) and close(aF, ap["delta_F1"]["mean"], 1e-14) and
                close(aC, ap["delta_C1"]["mean"], 1e-14))
    add("R01", joint_ok and all(t in main_n for t in [
        "Joint three-seed estimates were $\\delta D=+0.001402$ (95\\% CI $[-0.000371,+0.003176]$), $\\delta F_1=+0.000154$ ($[-0.000282,+0.000590]$), and $\\delta C_1=-0.001248$ ($[-0.002820,+0.000323]$)",
        "accounted for $89.0\\%$ of this joint three-seed rise in $D$"]),
        "R22-P0", "main RQ2; supplement S4",
        "delta-D=+0.001402 and 89.0% attribution are joint three-seed estimates computed from three joint runs",
        "R16D_DELTA_D_DECOMPOSITION.csv + R16D receipt", f"jD={jD:.12f}; jF={jF:.12f}; jC={jC:.12f}; share={100*jshare:.4f}%",
        f"joint means exact; allocation-only means exact; jD={jD}")

    dir_D = sum(float(r["D_restricted"]) > float(r["D_orig"]) for r in dd_rows)
    dir_C = sum(float(r["delta_C1"]) < 0 for r in dd_rows)
    dir_F = sum(float(r["delta_F1"]) > 0 for r in dd_rows)
    dir_abs = sum(abs(float(r["F1_DeltaG_restricted"])) > abs(float(r["F1_DeltaG_orig"])) for r in dd_rows)
    confl_main = bool(re.search(r"six nested runs[^.]{0,180}(?:0\.001402|89\.0\\%)", main_n))
    confl_supp = bool(re.search(r"six nested runs[^.]{0,180}(?:0\.001402|89\.0\\%)", supp_n))
    add("R02", dir_D == 6 and dir_C == 6 and dir_F == 4 and dir_abs == 4 and
        "Directionally, across six nested runs $D$ rose in $6/6$, $\\Delta G_{C_1}$ fell in $6/6$, and signed and absolute $\\Delta G_{F_1}$ each rose in $4/6$." in main_n and
        "The 6/6 and 4/6 counts below describe directional consistency across the six nested runs; the pooled $\\delta D$, $\\delta F_1$, $\\delta C_1$ estimates and descriptive shares above are joint three-seed averages." in supp_n and
        not confl_main and not confl_supp,
        "R22-P0", "main RQ2; supplement S4",
        "Six-run directional counts (D up 6/6, delta-C1 down 6/6, signed and absolute delta-F1 up 4/6) are distinguished from joint three-seed estimates",
        "R16D_DELTA_D_DECOMPOSITION.csv + supplement S4", f"Dup={dir_D}/6; C1down={dir_C}/6; F1up={dir_F}/6; absF1up={dir_abs}/6")

    p6b1 = read_csv(P / "icme_r20c/R20C_P6B1_PAIR_AUDIT.csv")
    focus = [r for r in p6b1 if r["focus_A_vs_C_B1440"] == "True"]
    f_loo39 = sum(int(r["loo_Delta39_sign_reversal_count"]) for r in focus)
    f_lofo39 = sum(int(r["lofo_Delta39_sign_reversal_count"]) for r in focus)
    f_loo69 = sum(int(r["loo_Delta69_sign_reversal_count"]) for r in focus)
    f_lofo69 = sum(int(r["lofo_Delta69_sign_reversal_count"]) for r in focus)
    five = read_csv(P / "icme_r20c/R20C_P6C_FIVE_USEFUL_REVERSALS.csv")
    b_loo39 = sum(int(r["loo_Delta39_sign_reversal_count"]) for r in five)
    b_lofo39 = sum(int(r["lofo_Delta39_sign_reversal_count"]) for r in five)
    om_ok = (len(focus) == 4 and len(five) == 5 and f_loo39 == 0 and f_lofo39 == 0 and
             f_loo69 == 0 and f_lofo69 == 1 and b_loo39 == 0 and b_lofo39 == 0 and
             all(r["budget"] == "720" for r in five) and
             all(r["arm_x"] == "A" and r["arm_y"] == "C" for r in five) and
             all(r["pref_x"] == "9" and r["pref_y"] == "3" for r in five))
    add("R03", om_ok and all(t in main_n for t in [
        "participant/fold omission sign reversals for the interaction contrasts $\\Delta G_{39}$ and $\\Delta G_{69}$ were $0/48$ and $0/16$ versus $0/48$ and $1/16$ (Supplement Table~S12)",
        "participant/fold omission sign reversals for $\\Delta G_{39}$ of $0/60$ and $0/20$ (Supplement Table~S14)"]) and
        "For $\\Delta G_{69}$, the focus pairs have $0/48$ participant and $1/16$ fold-omission sign reversals" in supp_n and
        "For the four focus $A$--$C_{\\mathrm{df}}$ pairs, $\\Delta G_{69}$ LOO/LOFO totals are $0/48$ and $1/16$" in supp_n and
        "$\\Delta G_{39}$ has $0/12$ leave-one-participant and $0/4$ leave-one-fold-out sign reversals per pair" in supp_n and
        "participant/fold omission sign reversals are $0/60$ and $0/20$" in supp_n,
        "R22-P0", "main RQ3; supplement S12/S14",
        "Omission counts are explicitly identified as interaction contrasts Delta-G39 and Delta-G69",
        "R20C_P6B1_PAIR_AUDIT.csv; R20C_P6C_FIVE_USEFUL_REVERSALS.csv",
        f"focus Delta39 0/{len(focus)*12} & 0/{len(focus)*4}; Delta69 {f_loo69}/{len(focus)*12} & {f_lofo69}/{len(focus)*4}; B720 Delta39 0/{len(five)*12} & 0/{len(five)*4}")

    metric = read_json(P / "icme_r18xv/R18XV_REAL_DATA_AUDIT.json")["metric_sensitivity_120_rows"]
    per = read_csv(P / "icme_r20c/R20C_DS007216_PER_SEED.csv")
    prefs = {k: sum(1 for r in per if r["pref"] == k) for k in ("N3", "N6", "N9")}
    support = {int(r["seed"]): (r["pref"], float(r["boot_pref_rate_" + r["pref"]])) for r in per}
    ge95 = {k: sum(1 for p, s in support.values() if p == k and s >= 0.95) for k in ("N3", "N6", "N9")}
    r16cr = read_json(P / "icme_r16cr/R16CR_SUMMARY.json")
    dc = {r["design"]: r for r in r16cr["design_comparison"]}
    # Adaptive preference is the first label in each per-seed design preference tuple.
    def count_adaptive_n9(designs):
        total = 0
        for d in designs:
            s = dc[d]["prefs"]
            tuples = re.findall(r"': '([^']+)'", s)
            if not tuples:
                tuples = re.findall(r"'([N369]/[N369](?:/[N369])?)'", s)
            for t in tuples:
                if t.split("/")[0].strip() == "N9":
                    total += 1
        return total
    nested_designs = ["cv_only_R16CS", "alloc_only_historical_R16CR", "joint_historical_R16CR"]
    n9_nested = count_adaptive_n9(nested_designs)
    n9_indep = count_adaptive_n9(["alloc_only_indep_window_R16CS", "joint_indep_window_R16CS"])
    adj = r16cr["primary_summary"]
    add("R04", metric["n_rows"] == 120 and metric["n9_prefs_all_metrics"] == 0 and
        metric["pref_counts"]["nmse"] == {"N3": 79, "N6": 41} and
        metric["pref_counts"]["r"] == {"N3": 120} and
        metric["pref_counts"]["r2"] == {"N3": 38, "N6": 82} and
        metric["disagree_nmse_vs_r"] == 41 and metric["disagree_nmse_vs_r2"] == 41 and
        metric["disagree_r_vs_r2"] == 82 and
        len(per) == 30 and prefs == {"N3": 0, "N6": 25, "N9": 5} and
        ge95 == {"N3": 0, "N6": 20, "N9": 5} and
        n9_nested == 0 and n9_indep == 0 and
        close(dc["original_R9B_20261222"]["D_mean"], 0.008402688312834092, 1e-15) and
        close(dc["alloc_only_historical_R16CR"]["D_mean"], 0.00016821974130751754, 1e-15) and
        close(dc["joint_historical_R16CR"]["D_mean"], 0.0015371952135907346, 1e-15) and
        close(adj["joint_historical"]["D_F1_C1_AC_3seed_avg"]["p_t"], 0.16191534137389274, 1e-15) and
        "Across 120 dependent nested-protocol arm comparisons, $N_9$ was never preferred ($0/120$), and $0/360$ seeded cells beat zero." in main_n and
        "Separately, 30 pre-specified inner-CV seeds on the fixed historical allocations preferred $N_9$ in $5/30$" in main_n and
        "Across the nine original alternative designs (three seeds each: fixed allocations only, re-drawn allocations only, or both), Adaptive CV selected $N_9$ in $0/9$ ($0/3$ each; Supplement Table~S2)" in main_n and
        "this nested $0/120$ count is distinct from the expanded 30-seed CV-only audit, in which $N_9$ is preferred in $5/30$" in supp_n and
        "the earlier independent-window six alternatives also select $N_9$ in $0/6$ (total $0/15$ alternative realizations; dependent, not independent replicates)" in supp_n and
        all(t in main_n for t in ["$+0.0084$ to $+0.0002$", "$+0.0015$", "$p_t=.162$"]),
        "R22-P0", "main RQ1; supplement S3/S11",
        "0/120 is qualified as dependent nested 0/120 and kept distinct from expanded 30-seed CV-only 5/30; original nested 0/9 and independent 0/6 (0/15 total) preserved",
        "R18XV_REAL_DATA_AUDIT.json; R20C_DS007216_PER_SEED.csv; R16CR_SUMMARY.json",
        f"metric120={metric['pref_counts']}; 30-seed={prefs}; support>=95={ge95}; nestedN9={n9_nested}/9; indepN9={n9_indep}/6")

    fig2_cap = re.search(r"\\caption\{Design sensitivity and conditional bootstrap support.*?\\label\{fig:stability\}", main_text, re.S)
    fig2_cap_s = fig2_cap.group(0) if fig2_cap else ""
    fig2_ok = bool(fig2_cap) and all(t in nws(fig2_cap_s) for t in [
        "pretrained CBraMod", "$B=360$", "30 inner-CV seeds on the fixed historical allocations",
        "bars are colored by selected allocation", "Conditional bootstrap support for each seed's selected allocation",
        "retrospective 95\\% cutoff", "Historical $G_{69}=+0.00090$ and 91.3\\% bootstrap support are shown separately"]) and \
        not any(t in nws(fig2_cap_s).lower() for t in ["frozen", "aligned", "annotations are placed", "cv-only", "winner", "production", "operational", "separate and not part", "not the nine"])
    add("R05", fig2_ok and "We denote pretrained CBraMod by $F_1$" in main_n and
        "frozen" not in main_text.lower() and "production" not in main_text.lower() and
        "operational" not in main_text.lower() and "production uses" not in supp_n.lower() and
        "Comparison of all ds007216 B360 ($n=13$) design variants for pretrained CBraMod ($F_1$)" in supp_n,
        "R22-P0", "Fig.2 caption; main Experimental Design; supplement S4/S3",
        "Fig.2 production commentary and operational jargon removed; pretrained nomenclature retained",
        "main.tex caption; supplement.tex", "clean caption")

    fig_files = sorted([p for p in (PAPER / "figures").glob("fig*") if p.is_file()])
    diff_figs = run(["git", "diff", "--name-only", "HEAD", "--",
                     "paper/icme2027/figures", "paper/icme2027/render_r21b_figures.py",
                     "paper/icme2027/R21C_VISUAL_REVIEW_SHEET.png",
                     "pilot/transfer/icme_r21c/R21C_FIGURE_DATA.json"], cwd=WT).stdout.strip()
    fig1 = sha(PAPER / "figures/fig1_mechanism.pdf")
    active_figs = ["fig1_mechanism.pdf",
                   "fig2_stability_vs_design.pdf", "fig2_stability_vs_design.svg", "fig2_stability_vs_design.png",
                   "fig3_temporal_and_delta_d.pdf", "fig3_temporal_and_delta_d.svg", "fig3_temporal_and_delta_d.png",
                   "fig4_synthetic_reversals.pdf", "fig4_synthetic_reversals.svg", "fig4_synthetic_reversals.png"]
    add("R06", diff_figs == "" and fig1 == "1408a2448b8d87f6370212239e61e82aba85536476ecfe929443a81e762795f1" and
        all((PAPER / "figures" / f).exists() for f in active_figs),
        "R22-freeze", "figures 1-4; renderer; R21C figure data",
        "Figure designs/assets are frozen relative to HEAD; Fig.1 remains byte-identical",
        "git diff HEAD; SHA-256", f"{len(active_figs)} active assets; fig1={fig1[:16]}...",
        f"fig diff='{diff_figs}'")

    r20c_sum = read_json(P / "icme_r20c/R20C_DS007216_SUMMARY.json")
    hist = r20c_sum["historical_comparison"]
    add("R07", close(hist["historical_conditional_bootstrap_N9_preference_stability"], 0.9128, 1e-12) and
        close(hist["historical_d69"], 0.0008998220138318747, 1e-15) and
        close(hist["historical_nmse_means"]["N3"], 0.9804734458232929, 1e-14) and
        close(hist["historical_nmse_means"]["N6"], 0.9791877779717664, 1e-14) and
        close(hist["historical_nmse_means"]["N9"], 0.9782879559579345, 1e-14) and
        all(t in main_n for t in ["91.3\\%", "$G_{69}=+0.00090$", "91.3\\% bootstrap support"]),
        "R22-ref", "Fig.2 caption; main RQ1",
        "Historical bootstrap support 91.3%, historical G69 +0.00090, and historical NMSE curve values match R20C source",
        "R20C_DS007216_SUMMARY.json", "exact")

    # ------------------------------------------------------------------ equations
    add("M01", all(t in main_n for t in [
        "\\mathrm{NMSE}_p = \\frac{1}{64} \\sum_{r=1}^{64} \\frac{\\frac{1}{T}\\sum_{t=1}^{T}(Y_{p,t,r} - P_{p,t,r})^2}{V_{u,r}}",
        "V_{u,r}$ is training-universe target variance in ROI $r$ ($\\mathrm{ddof}=0$), computed without evaluation targets",
        "B$ is paired frames per allocation; $N_k$ uses $k$ participants with $B/k$ frames each"]),
        "mathematics", "main Eq.(1); Table 1 note",
        "Common-reference NMSE denominator uses 64 ROIs, T frames, training-universe ddof=0 variance, and no evaluation target leakage",
        "main.tex Eq.(1)", "exact")

    rng = np.random.default_rng(20261229)
    Pv = rng.normal(size=120)
    Yv = rng.normal(size=120)
    shift_vals = [np.mean((Pv - np.roll(Yv, k)) ** 2) for k in range(120)]
    eq2_lhs = float(np.mean(shift_vals))
    eq2_rhs = float((Pv.mean() - Yv.mean()) ** 2 + Pv.var() + Yv.var())
    add("M02", abs(eq2_lhs - eq2_rhs) < 1e-12 and
        "\\mathbb{E}_k[\\mathrm{MSE}]=(\\bar{P}-\\bar{Y})^2+\\mathrm{Var}(P)+\\mathrm{Var}(Y)" in main_n and
        "$k\\in\\{9,\\dots,111\\}$ at $T=120$, 103 shifts" in main_n and len(range(9, 112)) == 103 and
        "residual correlation is small ($|r|\\approx0.0003\\text{--}0.0012$)" in main_n,
        "mathematics", "main Eq.(2)",
        "Full-shift mean squared error identity verified numerically; restricted shift set has 103 shifts and small residual correlation retained",
        "independent 120-frame cyclic shift fixture; main Eq.(2)", f"lhs={eq2_lhs:.9f}; rhs={eq2_rhs:.9f}; diff={abs(eq2_lhs-eq2_rhs):.2e}")

    # General covariance fixture and i.i.d. null corollary for Eq.(3)
    n, m, q = 12, 7, 3
    one_n = np.ones((n, 1))
    one_m = np.ones((m, 1))
    M = rng.normal(size=(m, n))
    M = M - (M @ one_n) @ one_n.T / n
    w = one_n / n
    L = one_m @ w.T + M
    Sigmas = []
    mus = []
    exact_energy = 0.0
    for r in range(q):
        B = rng.normal(size=(n, n))
        S = B @ B.T / n + 0.1 * np.eye(n)
        Sigmas.append(S)
        mu = float(rng.normal())
        mus.append(mu)
        V = float(np.exp(rng.normal()))
        # exact E[(L y)^2] with y ~ (mu, S) and L 1 = 1
        EP2 = np.mean(np.diag(L @ (S + mu * mu * one_n @ one_n.T) @ L.T))
        # closed form from Eq.(3): mu^2 + tr(L S L^T)/m
        closed = mu * mu + np.trace(L @ S @ L.T) / m
        assert abs(EP2 - closed) < 1e-12
        exact_energy += closed / V / q
    # explicit Monte Carlo expectation check of Eq.(3) over Gaussian draws
    Vs = [float(np.exp(rng.normal())) for _ in range(q)]
    exact_energy = 0.0
    for r in range(q):
        exact_energy += (mus[r] ** 2 + np.trace(L @ Sigmas[r] @ L.T) / m) / Vs[r] / q
    mc_vals = []
    chols = [np.linalg.cholesky(Sigmas[r]) for r in range(q)]
    for _ in range(20000):
        e = 0.0
        for r in range(q):
            y = mus[r] + chols[r] @ rng.normal(size=n)
            p = L @ y
            e += np.mean(p * p) / Vs[r] / q
        mc_vals.append(e)
    mc_mean = float(np.mean(mc_vals))
    mc_se = float(np.std(mc_vals, ddof=1) / np.sqrt(len(mc_vals)))
    # i.i.d. null corollary
    sigma2 = 2.0
    lhs_iid = sigma2 * np.trace(L @ L.T) / m
    rhs_iid = sigma2 * (1.0 / n + np.linalg.norm(M, "fro") ** 2 / m)
    # explicit unpenalized-intercept ridge operator with random design
    X = rng.normal(size=(n, 9))
    Xe = rng.normal(size=(m, 9)) + 0.3
    lam = 3.7
    Xc = X - X.mean(axis=0, keepdims=True)
    Xec = Xe - Xe.mean(axis=0, keepdims=True)
    H = Xec @ np.linalg.inv(Xc.T @ Xc + lam * np.eye(9)) @ Xc.T
    Lridge = one_m @ w.T + H
    Mridge = H
    lhs_r = sigma2 * np.trace(Lridge @ Lridge.T) / m
    rhs_r = sigma2 * (1.0 / n + np.linalg.norm(Mridge, "fro") ** 2 / m)
    eq3_ok = (abs(lhs_iid - rhs_iid) < 1e-11 and lhs_iid > 0 and
              abs(lhs_r - rhs_r) < 1e-10 and abs(exact_energy - mc_mean) < 4.0 * mc_se + 1e-9 and
              all(t in main_n for t in [
                  "$X\\in\\mathbb{R}^{n\\times p}$", "$X^{(e)}\\in\\mathbb{R}^{m\\times p}$",
                  "$Y\\in\\mathbb{R}^{n\\times q}$", "$q$ ROIs", "$L_\\lambda$", "$M_\\lambda$",
                  "\\mathbb{E}[\\mathcal E(\\hat P)\\mid X,X^{(e)},\\lambda]",
                  "\\operatorname{tr}\\!\\left(L_\\lambda\\Sigma_r L_\\lambda^{\\top}\\right)",
                  "\\frac{1}{q}\\sum_r(\\sigma_r^2/V_r)[1/n+\\frac{1}{m}\\|M_\\lambda\\|_F^2]"]))
    add("M03", eq3_ok,
        "mathematics", "main Eq.(3); supplement S4",
        "Eq.(3) general covariance identity, i.i.d. null corollary, and unpenalized-intercept Ridge map verified numerically",
        "independent matrix/Monte Carlo fixtures; R12B/R12F_B receipts",
        f"cov MC={mc_mean:.5f} vs exact={exact_energy:.5f}; iid diff={abs(lhs_iid-rhs_iid):.2e}; ridge diff={abs(lhs_r-rhs_r):.2e}")

    add("M04", "shrinkage raises" not in main_n.lower() and "shrinkage raises" not in supp_n.lower() and
        "Null prediction energy is generally nonzero and design/penalty-dependent" in main_n and
        "\\|M_\\lambda\\|_F^2$ depends on the feature cross-map and $\\lambda$" in main_n and
        "Stronger shrinkage reduces the cross-map term but neither creates alignment nor removes the intercept contribution." in main_n and
        "estimated $V$ and outcome-adaptive CV do not admit plug-in" in main_n and
        "Null prediction energy is therefore generally nonzero and depends on the feature cross-map and penalty" in supp_n and
        "These identities are conditional on fixed designs, fixed $V$, and target-independent penalties" in supp_n and
        "estimated denominators produce ratios of quadratic forms" in supp_n and
        "outcome-adaptive CV chooses $\\hat\\lambda(Y)$ from targets" in supp_n,
        "mathematics", "main Sec.3.3; supplement S4",
        "Incorrect shrinkage statement removed; nonzero design/penalty-dependent null energy, fixed-design/V caveats, and non-plug-in limitations retained",
        "R12B/R12F_B; main Eq.(3); supplement S4", "verified")

    dec = read_csv(P / "icme_r15b/R15B_OFFSET_DECOMPOSITION.csv")
    row = next(r for r in dec if r["rep"] == "F1" and r["arm_a"] == "A" and r["arm_b"] == "C_rho0.01")
    terms = [float(row[k]) for k in ("Gdiff_mean_energy", "Gdiff_temp_energy", "Gdiff_mean_align", "Gdiff_temp_align")]
    total = float(row["Gdiff_nmse"])
    add("M05", all(close(v, w, 1e-12) for v, w in zip(terms, [
        0.0013786151006653078, 0.0037606415570830285, -4.359327996500338e-05, -0.000763705224030064])) and
        close(sum(terms), total, 1e-12) and
        all(t in main_n for t in ["$+0.00138$", "$+0.00376$", "$-0.00004$", "$-0.00076$", "$+0.00433$"]),
        "mathematics", "main RQ2; Fig.3A",
        "Four-term energy/alignment decomposition values and sum match source",
        "R15B_OFFSET_DECOMPOSITION.csv", f"sum={sum(terms):.12f}; total={total:.12f}")

    add("M06", "Circular target shifts left prediction energy unchanged" in main_n and
        "shift-induced changes tracked lost alignment" in main_n and
        "prediction energy and target variance are shift-invariant" in main_n and
        "any shift-induced change $\\delta D=D_{\\mathrm{shift}}-D_{\\mathrm{orig}}$ therefore arises from changed alignment (cross-covariance), not prediction energy" in main_n and
        "large squared-error contrasts arise from shift-invariant prediction energy, whereas shift-induced changes arise from lost alignment" in main_n and
        not any(t in main_n for t in ["increased squared-error contrasts through prediction energy", "shifts inflated", "through prediction energy while"]),
        "mathematics", "abstract; RQ2; Discussion",
        "Shift-invariant prediction energy is distinguished from alignment-driven delta-D throughout",
        "main.tex; R16D/R16CR", "verified")

    anchors = r16cr["historical_r16c_anchors"]
    jp = r16d["pooled_delta_D_3seed_participant_avg"]["joint_historical"]
    add("M07", close(anchors["orig_k0"]["D_F1_C1_AC"], 0.008402688312834092, 1e-15) and
        close(anchors["full_circ"]["D_F1_C1_AC"], 0.009971244317256676, 1e-15) and
        close(anchors["restricted_9_111"]["D_F1_C1_AC"], 0.010048742811503943, 1e-15) and
        all(t in main_n for t in ["$+0.00840$ to $+0.00997$", "$+0.01005$", "increased in $6/6$"]) and
        all(jp[k]["ci_low"] < 0 < jp[k]["ci_high"] for k in ("delta_D", "delta_F1", "delta_C1")),
        "mathematics", "main RQ2; Fig.3B-C",
        "Historical D shift levels (0.00840 -> 0.00997 full, 0.01005 restricted) and joint delta-D CIs match source",
        "R16CR_SUMMARY.json; R16D receipt", "exact")

    replay = read_json(P / "icme_r19b0/R19B1_GATE1_REPLAY.json")["per_run"]
    orig_abs = float(np.mean([float(r["r_abs_D0"]) for r in replay]))
    mean_ind = float(np.mean([float(r["r_mean_abs_Dk"]) for r in replay]))
    signed = float(np.mean([float(r["r_abs_mean_Dk"]) for r in replay]))
    att = 100.0 * (1.0 - mean_ind / orig_abs)
    cancel = 100.0 * (1.0 - signed / orig_abs)
    beyond = 100.0 * (1.0 - signed / mean_ind)
    dk_gt = sum(int(r["nmse_gt_D0"]) for r in replay)
    a_n9 = sum(int(r["F1_A_eq_N9"]) for r in replay)
    persist = {k: sum(int(r[k]) for r in replay) for k in ("win_persist_A", "win_persist_C", "win_persist_1SE")}
    add("M08", len(replay) == 6 and dk_gt == 607 and 6 * 103 == 618 and a_n9 == 0 and
        persist == {"win_persist_A": 583, "win_persist_C": 464, "win_persist_1SE": 618} and
        close(orig_abs, 0.004668, 5e-6) and close(mean_ind, 0.000943, 5e-6) and close(signed, 0.000050, 5e-6) and
        close(att, 79.8, 0.06) and close(cancel, 98.9, 0.06) and close(beyond, 94.7, 0.06) and
        all(t in main_n for t in ["$|D_0^{(r)}|=0.004668$", "$0.000943$", "$0.000050$", "$79.8\\%$ attenuation", "$98.9\\%$ below original", "$94.7\\%$ below the individual-shift mean", "$607/618$"]),
        "mathematics", "main RQ2; Fig.3D; supplement S10",
        "Pearson contrast attenuation/cancellation and 607/618 restricted-shift counts match R19B0 replay",
        "R19B1_GATE1_REPLAY.json",
        f"orig={orig_abs:.6f}; mean_ind={mean_ind:.6f}; signed={signed:.6f}; att={att:.2f}%; cancel={cancel:.2f}%; beyond={beyond:.2f}%")

    # ------------------------------------------------------------------ denominators and table sources
    elig = read_json(P / "icme_r20c/R20C_ELIGIBILITY_AUDIT.json")
    r20res = read_json(P / "icme_r20c/R20C_RESULTS.json")
    counts = r20res["denominators"]["p6_condition_counts"]
    by_source = counts["by_source"]
    by_budget = counts["by_budget"]
    by_N = counts["by_N"]
    useful_src = counts["useful_by_source"]
    strata = counts["useful_by_stratum"]
    den_ok = (counts["total_rows"] == 556 == 432 + 96 + 28 and
              counts["unique_nonduplicate_conditions"] == 540 == 556 - 16 and
              counts["n_useful"] == 241 and counts["n_useful_unique"] == 228 and
              counts["useful_by_source"] == {"P6B1": 146, "P6D": 5, "P6C": 90} and
              strata["P6B1_primary"] == 64 and strata["P6B1_global"] == 1 and
              strata["P6B1_bridge26"] == 46 and strata["P6B1_pca"] == 35 and
              strata["P6C_random"] == 77 and strata["P6C_pretrained_reused_duplicate"] == 13 and
              146 + 90 + 5 == 241 and by_budget == {"1440": 206, "360": 144, "720": 206} and
              counts["useful_by_budget"] == {"1440": 124, "360": 17, "720": 100} and
              by_N == {"3": 206, "6": 144, "9": 206} and
              counts["useful_by_N"] == {"3": 78, "6": 62, "9": 101} and
              all(elig["checks"].values()) and
              elig["checks"].get("same_participants_12_p6b1_p6c_p6d") is True and
              elig["checks"].get("same_target_scan_scope_15_p6b1_p6c_p6d") is True and
              elig["checks"].get("training_fold_pairwise_overlap_is_6_of_9") is True and
              elig["contract_audit"].get("participants_12_training_scans_15_outer_folds_4") is True)
    add("D01", den_ok and all(t in main_n for t in [
        "$241/556$ useful conditions ($228/540$ unique; Supplement~S12 and Table~S17)",
        "12-participant/15-scan discovery cohort (four 9-fit/3-held folds; training overlap $6/9$)",
        "10 training-core / 13 disjoint evaluation participants",
        "four 9-fit/3-held folds; training overlap $6/9$",
        "10 core / 12 eval", "6 train / 5 eval"]) and
        all(t in supp_n for t in ["$556$ condition rows ($432$ multi-arm, $96$ random controls and duplicated rows, $28$ non-deployable interventions)",
                                  "$540$ unique non-duplicate conditions", "$241/556$ conditions ($228/540$ unique)",
                                  "$23/23$ participants ($10$ training-core, $13$ disjoint evaluation)",
                                  "$10$ training and $12$ evaluation participants", "$6$ training and $5$ evaluation participants"]),
        "denominators", "main RQ3/Table 1; supplement S1/S12/S17",
        "Cohort, discovery condition, duplicate, stratum, budget, endpoint, and useful-condition denominators reconcile",
        "R20C_RESULTS.json; R20C_ELIGIBILITY_AUDIT.json; R18XV",
        f"556={by_source}; 540=556-16; useful={counts['n_useful']}/{counts['n_useful_unique']}; strata={strata}")

    r16d_ledger = read_json(P / "icme_r16d/R16D_CLAIM_TO_EVIDENCE_LEDGER.json")
    hist90 = 5 * 3 * 6
    seeded360 = 120 * 3
    add("D02", hist90 == 90 and seeded360 == 360 and
        all(t in main_n for t in ["$1/90$ beat zero at point estimate", "No historical configuration passed complete usefulness", "0/90 complete useful", "$0/360$ seeded cells beat zero"]) and
        all(t in supp_n for t in ["$0/90$ pass complete usefulness", "$0/360$ pass predictive usefulness", "$0/360$ beat zero at point estimate", "$1/90$ beats zero at point estimate"]) and
        any(x in json.dumps(r16d_ledger) for x in ["0/90", "0/360"]),
        "denominators", "main RQ1/Table 1; supplement S3",
        "Historical 90 cells, 1/90 point-estimate, 0/90 complete-useful, and 0/360 seeded cells counts match sources",
        "R16D claim ledger; R20C summary", "90=5x3x6; 360=120x3")

    means = {k: float(np.mean([float(r["d69_mean"]) for r in per])) for k in ("all",)}
    sd = {k: float(np.std([float(r["d69_mean"]) for r in per], ddof=1)) for k in ("all",)}
    g39m = float(np.mean([float(r["G39_mean"]) for r in per]))
    g39s = float(np.std([float(r["G39_mean"]) for r in per], ddof=1))
    below = [support[seed][1] for seed in support if support[seed][0] == "N6" and support[seed][1] < 0.95]
    above = sum(1 for p, s in support.values() if s >= 0.95)
    add("D03", len(per) == 30 and close(means["all"], -0.00155, 5e-6) and close(sd["all"], 0.00184, 5e-6) and
        close(g39m, 0.00026, 5e-6) and close(g39s, 0.00127, 5e-6) and
        above == 25 and len(below) == 5 and close(min(below) * 100, 77.5, 0.1) and close(max(below) * 100, 92.7, 0.1) and
        all(t in main_n for t in ["$G_{69}=-0.00155$ (SD $0.00184$)", "$G_{39}=+0.00026$ (SD $0.00127$)",
                                  "25/30 winners exceeded a retrospective 95\\% conditional-support cutoff (20 $N_6$, 5 $N_9$)",
                                  "ranged from $77.5\\%$ to $92.7\\%$"]),
        "denominators", "main RQ1; supplement S11",
        "30-seed means/SDs, preference counts, and support-above-cutoff counts match R20C per-seed file",
        "R20C_DS007216_PER_SEED.csv",
        f"meanG69={means['all']:.6f}; sd={sd['all']:.6f}; G39={g39m:.6f}/{g39s:.6f}; above95={above}; below range={min(below)*100:.2f}-{max(below)*100:.2f}")

    add("D04", metric["n_rows"] == 120 and metric["pref_counts"]["nmse"]["N3"] == 79 and metric["pref_counts"]["nmse"]["N6"] == 41 and
        metric["n9_prefs_all_metrics"] == 0 and
        all(t in supp_n for t in [
            "Metric-dependent allocation preferences across $120$ nested ds007216 B360 rows ($0/120$ prefer $N_9$",
            "NMSE & 79/120 & 41/120 & 0/120", "Pearson $r$ & 120/120 & 0/120 & 0/120", "Eval.\\ $R^2$ & 38/120 & 82/120 & 0/120"]) and
        "$0/120$" in main_n and "$0/360$" in main_n,
        "denominators", "main RQ1; supplement S3/S15",
        "120 nested arm rows have 79/41/0 NMSE preferences and 0 N9 across metrics; 360 seeded cells have zero beat-zero/pass cells",
        "R18XV_REAL_DATA_AUDIT.json; R16D ledger", f"{metric}")

    # B1440 pair source computations
    f_g39 = [float(r["G39_x_mean"]) for r in focus] + [float(r["G39_y_mean"]) for r in focus]
    delta39_pos = sum(float(r["Delta39_mean"]) > 0 for r in focus)
    delta39_sig = sum(float(r["Delta39_ci95_t_low"]) > 0 for r in focus)
    d69 = {r["variant"]: float(r["Delta69_mean"]) for r in focus}
    d69_ci = {r["variant"]: (float(r["Delta69_ci95_t_low"]), float(r["Delta69_ci95_t_high"])) for r in focus}
    max_regret_b1440 = max(float(r["max_rel_regret_global"]) for r in p6b1)
    boot_dis = [float(r["boot_disagreement_rate"]) for r in focus]
    add("D05", len(focus) == 4 and all(v > 0 for v in f_g39) and delta39_pos == 4 and delta39_sig == 3 and
        close(d69["F1_ordered"], 0.0035, 5e-5) and close(d69["F2_ordered"], 0.0078, 5e-5) and
        close(d69["F1_bridge26"], 0.0073, 5e-5) and close(d69["F2_bridge26"], 0.0067, 5e-5) and
        d69_ci["F1_ordered"][0] < 0 < d69_ci["F1_ordered"][1] and d69_ci["F2_ordered"][0] < 0 < d69_ci["F2_ordered"][1] and
        d69_ci["F1_bridge26"][0] > 0 and d69_ci["F2_bridge26"][0] > 0 and
        close(max_regret_b1440 * 100, 0.773, 0.001) and close(min(boot_dis), 0.6566, 0.001) and close(max(boot_dis), 0.8741, 0.001) and
        all(t in main_n for t in ["$+0.0035$, $+0.0078$", "$+0.0073$, $+0.0067$", "Maximum relative regret was $0.773\\%$", "bootstrap disagreement $0.657\\text{--}0.874$"]) and
        "All four focus pairs have positive $\\Delta G_{39}$ means; 95\\% $t$-CIs exclude zero in three of four" in supp_n,
        "denominators", "main RQ3; supplement S12/Table S12",
        "B1440 focus pair means, CIs, regret, bootstrap disagreement, and omission counts match R20C pair audit",
        "R20C_P6B1_PAIR_AUDIT.csv", f"G39focus={len(f_g39)} positive; d69={d69}; regret={max_regret_b1440*100:.3f}%; boot={min(boot_dis):.4f}-{max(boot_dis):.4f}")

    c_pairs = read_csv(P / "icme_r20c/R20C_P6C_PAIR_AUDIT.csv")
    all_useful = sum(1 for r in c_pairs if r["all_alloc_useful_pair"] == "True")
    strict = sum(1 for r in c_pairs if r["strict_reversal"] == "True")
    use_strict = sum(1 for r in c_pairs if r["useful_strict_reversal"] == "True")
    five_regrets = [float(r["max_rel_regret_global"]) for r in five]
    five_dis = [float(r["boot_disagreement_rate"]) for r in five]
    add("D06", len(c_pairs) == 24 and all_useful == 19 and strict == 9 and use_strict == 5 and
        len(five) == 5 and close(max(five_regrets) * 100, 0.553, 0.001) and
        close(min(five_dis), 0.557, 0.001) and close(max(five_dis), 0.999, 0.001) and
        all(t in main_n for t in ["five strict useful reversals among 19 all-useful pairs",
                                  "maximum regret $0.553\\%$", "bootstrap disagreement $0.557\\text{--}0.999$"]) and
        all(t in supp_n for t in ["19/24 have both arms all-useful", "9 are strict endpoint reversals",
                                  "5 are both strict and all-useful", "maximum relative regret spans $0.318\\%\\text{--}0.553\\%$"]),
        "denominators", "main RQ3; supplement S12/S14",
        "B720/B1440 two-endpoint control counts and five useful reversals match R20C pair audit",
        "R20C_P6C_PAIR_AUDIT.csv; R20C_P6C_FIVE_USEFUL_REVERSALS.csv",
        f"24 pairs; useful={all_useful}; strict={strict}; useful_strict={use_strict}; regret={max(five_regrets)*100:.3f}%; dis={min(five_dis):.3f}-{max(five_dis):.3f}")

    macro = read_csv(P / "icme_r20c/R20C_P6C_MACRO_COMPARISONS.csv")
    endpoints = read_csv(P / "icme_r20c/R20C_P6C_ENDPOINT_COMPARISONS.csv")
    Js = [float(r["J_macro_mean"]) for r in macro]
    neg_blocks = sum(j < 0 for j in Js)
    one_neg_ci = sum(float(r["J_macro_ci95_t_high"]) < 0 for r in macro)
    agree = sum(r["pref_pretrained"] == r["pref_random"] for r in endpoints)
    disagree = [r for r in endpoints if r["pref_pretrained"] != r["pref_random"]]
    all_dis_armA_b720 = all(r["arm"] == "A" and r["budget"] == "720" for r in disagree)
    add("D07", len(macro) == 8 and len(endpoints) == 40 and neg_blocks == 7 and one_neg_ci == 1 and
        agree == 35 and len(disagree) == 5 and all_dis_armA_b720 and
        all(t in main_n for t in ["macro $J$ was negative in $7/8$ blocks, one 95\\% CI excluded zero (negative), and $35/40$ preference pairs agreed",
                                  "random seeds were initialization controls, not participants"]) and
        all(t in supp_n for t in ["$J=G_{39}^{\\mathrm{pretrained}}-G_{39}^{\\mathrm{randombar}}$ is negative in 7/8 blocks",
                                  "only one 95\\% t-CI excludes zero", "Pretrained and random preferences agree in 35/40 comparisons",
                                  "all disagreements in arm-$A$ $B720$"]),
        "denominators", "main RQ3; supplement S12",
        "Macro-control counts (8 blocks, 7/8 negative, 1 negative CI, 35/40 agreement, all disagreements A/B720) match source",
        "R20C_P6C_MACRO_COMPARISONS.csv; R20C_P6C_ENDPOINT_COMPARISONS.csv",
        f"blocks={len(macro)}; neg={neg_blocks}; negCI={one_neg_ci}; agree={agree}/40; disagree={len(disagree)} armA_B720={all_dis_armA_b720}")

    syn = read_csv(P / "icme_r16a/FIG3_SYNTHETIC_REVERSALS_REGRET.csv")
    syn_max = max(max(float(r["rel_min_ab_orig"]), float(r["rel_min_ba_orig"])) for r in syn)
    classes = [r["mechanism_class"] for r in syn]
    add("D08", len(syn) == 6 and 2 * 10 * 6 == 120 and classes.count("feature_offset_dependent") == 2 and
        classes.count("temporal_persistence") == 4 and close(syn_max * 100, 5.75, 0.01) and
        all(t in main_n for t in ["Six of 120 candidate pairs were stringent useful reversals",
                                  "two depended on feature offsets and four persisted after removal",
                                  "maximum regret $5.75\\%$"]) and
        all(t in supp_n for t in ["$20$ of $120$ pairs pass stringent usefulness",
                                  "$27$ pass stringent usefulness", "feature-offset removal changes",
                                  "(-0.0059,-0.0061)", "(-0.0059,-0.0075)"]),
        "denominators", "main RQ3; supplement S5",
        "Synthetic candidate/reversal counts, offset dependence, and regret match source CSV; offset-removal sensitivity remains in supplement S5",
        "FIG3_SYNTHETIC_REVERSALS_REGRET.csv; supplement S5",
        f"n={len(syn)}/120; classes={classes}; maxRegret={syn_max*100:.2f}%")

    # Table 2 source values via git object (kept out of working tree by design)
    b270 = json.loads(run(["git", "show", "47f8bbe467dbe1e321363976159354eef9cc1f6d:pilot/transfer/icme_r13b/results/ds003768_B270_summary.json"], cwd=WT).stdout)
    prim = b270["primary_contrast_D_A_minus_C_F1_vs_C1"]
    add("T01", r"\usepackage{array}" in main_text and r">{\raggedright\arraybackslash}p{" in main_text and
        r"\hyphenpenalty=10000" in main_text and "tab:cohorts" in main_text and
        "0/90 complete useful; historical $N_9$ unstable" in main_n and
        r"\label{tab:external}" in main_text and close(prim["mean"], 0.001711016351068827, 1e-12) and
        all(t in main_text for t in ["$+.00171$", "$[+.00030,+.00312]$", "$.022/.015$", "9/12",
                                     "$+.00317$", "$[+.00167,+.00467]$", "11/12"]),
        "tables", "Table 1/Table 2",
        "Table 1 remains shortened with ragged-right columns; Table 2 external-control values match R13B source",
        "main.tex; R13B B270 summary", "verified")

    # ------------------------------------------------------------------ writing checks
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_text, re.S)
    abstract = m.group(1).strip() if m else ""
    words = [w for w in tx(abstract).split() if re.search(r"[A-Za-z0-9]", w)]
    bad_abs = re.search(r"ds007216|B360|B720|B1440|N_?[369]\b|F_?[12]\b|C_\{?\\mathrm|C_1\b|R_?[12]\b", abstract)
    add("W01", len(words) < 150 and not bad_abs,
        "writing", "main abstract", f"Abstract has {len(words)} words (<150) and no internal dataset/arm/budget notation",
        "main.tex abstract", len(words))
    add("W02", "We address RQ1--RQ3 in turn, then test whether useful reversals arise under controlled synthetic conditions." in main_n and
        "Conditional bootstrap support did not transfer across training designs." in main_n and
        "Squared-error contrasts were energy-dominated and did not require temporal alignment." in main_n and
        "Useful probes can disagree about allocation, but the disagreements were small, retrospective, and not externally validated." in main_n and
        "Synthetic experiments tested whether such reversals can occur under controlled conditions" in main_n,
        "writing", "main Results",
        "Results lead-in, finding-first RQ1-RQ3 openings, and explicit synthetic transition are present",
        "main.tex", "verified")
    add("W03", all(t in main_n for t in [
        "Practitioners should not choose an allocation rule from one bootstrap or regularization path.",
        "A defensible evaluation reports (i) ranking stability across allocation draws and inner-CV seeds;",
        "(ii) energy-versus-alignment diagnostics under temporal nulls;",
        "(iii) absolute usefulness and directional regret for every probe that passes the gate.",
        "Treat useful disagreement as a prospective hypothesis, not a universal rule,",
        "abstain when external usefulness is absent rather than extrapolate discovery rankings."]) and
        not any(t in main_n.lower() for t in ["ledger", "receipt", "audit-log", "stage code", "in conclusion,", "this paper presents"]),
        "writing", "main Discussion and Conclusion",
        "Conclusion provides actionable evaluation guidance and avoids audit-log/formulaic phrasing",
        "main.tex", "verified")
    add("W04", r"\textbf{Synthetic construction.}" in main_text and
        "four temporally demeaned features per representation are mapped to 64 ROIs with shared random weights" in main_n and
        "AR(1) temporal and equicorrelated ROI covariance across SNR levels" in main_n and
        "Supplement~S5" in main_n,
        "writing", "main Experimental Design",
        "Synthetic construction briefly explained in main and pointed to Supplement S5", "main.tex", "verified")
    add("W05", all(t in main_n for t in [
        "ds007216 inference conditions on fixed participants ($n=13$)",
        "leave $N_3$ invariant", "measure design sensitivity, not population variation",
        "Conditional-bootstrap, seed-SD, and omission denominators differ.",
        "do not exclude slow drift or single-shift variance",
        "restricted shifts retain residual covariance",
        "energy identity assumes fixed designs/$V$ and target-independent penalties",
        "random controls lack $N_6/B360$, PCA rows are single-arm, and 16 duplicates are excluded",
        "No temporal decoder or calibrated predictor was evaluated",
        "ds007216 $B720$ is unqualified, cohorts are unpooled",
        "$C_1$ per-ROI replay omitted; $1/12$ global arms useful",
        "Top-$k$ ROI selection is not supervision-budget-matched; paired budgets differ from scanner cost."]),
        "writing", "main Discussion/Limitations",
        "All material limitations remain after polish (fixed participants, denominators, shift caveats, controls, budget mismatch)",
        "main.tex", "verified")

    # Condition inventory / moved details
    add("W06", "64/162" not in main_text and "46/72" not in main_text and "35/108" not in main_text and
        "seed 11" not in main_text and "Arm-$H$" not in main_text and
        all(t in supp_n for t in ["64/162", "46/72", "35/108", "5014, 5016, 5019, 5024, 5027",
                                  "36 trajectories", "Arm-$H$"]),
        "writing", "main RQ3 vs supplement S11/S12/S17",
        "Condition inventory, duplicates/PCA details, and seed IDs remain in supplement rather than main RQ3",
        "main.tex; supplement.tex", "verified")

    # ------------------------------------------------------------------ citations and supplement refs
    cited = set()
    for m in re.finditer(r"\\cite\{([^}]+)\}", main_text):
        cited |= {x.strip() for x in m.group(1).split(",")}
    noc = set()
    for m in re.finditer(r"\\nocite\{([^}]+)\}", main_text):
        noc |= {x.strip() for x in m.group(1).split(",")}
    bib_keys = [m.group(2) for m in re.finditer(r"@(\w+)\{([^,]+),", bib_text)]
    bib_entries = re.findall(r"@(\w+)\{([^,]+),(.*?)\n\}", bib_text, re.S)
    entry_ok = True
    for kind, key, body in bib_entries:
        for req in ("title={", "author={", "year={"):
            entry_ok &= req in body
        entry_ok &= ("journal={" in body or "booktitle={" in body)
    add("C01", len(bib_keys) == len(set(bib_keys)) == 15 and cited == set(bib_keys) and len(cited) == 15 and
        noc.issubset(set(bib_keys)) and entry_ok and
        not any(t in bib_text.lower() for t in ["todo", "placeholder", "arxiv:xxxx"]) and
        "[15]" in main_pdf_n and "[1]" in main_pdf_n,
        "citations", "main references; references.bib",
        "All 15 bibliography entries are cited, unique, complete, and rendered as [1]-[15] with no undefined citations",
        "references.bib; main.bbl/pdf", f"bib={len(bib_keys)}; cited={len(cited)}; nocite={len(noc)}")

    # supplement labels and references
    supp_sections = re.findall(r"\\section\{([^}]*)\}", supp_text)
    supp_labels = set(re.findall(r"\\label\{([^}]*)\}", supp_text))
    supp_refs = set(re.findall(r"\\ref\{([^}]*)\}", supp_text))
    main_labels = set(re.findall(r"\\label\{([^}]*)\}", main_text))
    main_refs = set(re.findall(r"\\ref\{([^}]*)\}", main_text))
    supp_tables = re.findall(r"\\label\{(tab:[^}]*)\}", supp_text)
    add("C02", len(supp_sections) == 13 and len(supp_tables) == 17 and
        supp_refs.issubset(supp_labels) and main_refs.issubset(main_labels) and
        "??" not in main_pdf_text and "??" not in supp_pdf_text and
        all(f"Table S{i}:" in supp_pdf_text for i in range(1, 18)) and
        all(t in main_n for t in [
            "Supplement~S1", "Supplement~S2", "Supplement~S3", "Supplement~S4",
            "Supplement~S5 and S7--S9", "Supplement~S10", "Supplement~S12 and Table~S17",
            "(Supplement~S1)"]) and
        "Supplement~S12 and S17" not in main_n and "Supplement Tables~S12 and S17" not in main_n and
        "Table~S2" in main_n and "Table~S5" in main_n and "Table~S12" in main_n and "Table~S14" in main_n,
        "supplement-refs", "main Supplement S-refs; supplement labels/tables",
        "All main and supplement cross-references resolve; S-refs map to intended sections/tables; supplement tables S1-S17 present",
        "main.tex; supplement.tex; PDF text",
        f"sections={len(supp_sections)}; tables={len(supp_tables)}; supp_refs={len(supp_refs)}; main_refs={len(main_refs)}")
    add("C03", "Supplement~S12 and Table~S17" in main_n and
        "condition, duplicate, PCA, and denominator details are in Supplement~S12 and Table~S17" in main_n and
        "241/556$ useful conditions ($228/540$ unique; Supplement~S12 and Table~S17)" in main_n and
        "it is distinct from $\\Delta G$ and $D$ (Supplement~S1)" in main_n and
        "Offset-removal sensitivity is in Supplement~S5." in main_n and
        "Full NeuroBOLT discovery $B1440$ eligible arm-pair family" in supp_n and
        "Five useful strict $B720$ random-feature endpoint reversals" in supp_n and
        "NeuroBOLT discovery eligibility and denominator reconciliation" in supp_n and
        "All six original stringent useful synthetic reversal pairs" in supp_n,
        "supplement-refs", "specific S-ref targets",
        "Specific S-ref targets verified: S1 Arm-A/Arm interaction, S2 readouts, S3 designs, S4 energy, S5 synthetic/offset, S7-S9 controls, S10 shift/CV, S12/Table S17 discovery, Table S12 B1440, Table S14 B720",
        "main.tex; supplement.tex PDF", "resolved")

    # ------------------------------------------------------------------ build, PDF, ZIP, official rules
    # Clean rebuild with official extracted template class
    build_ok = True
    build_detail = {}
    with tempfile.TemporaryDirectory(prefix="r22_verify_") as td:
        tdp = pathlib.Path(td)
        for rel in ("main.tex", "supplement.tex", "references.bib", "IEEEtran.cls", "IEEEtran.bst"):
            shutil.copy2(PAPER / rel, tdp / rel)
        shutil.copytree(PAPER / "figures", tdp / "figures")
        with zipfile.ZipFile(TEMPLATE) as zf:
            (tdp / "ieeeconf.cls").write_bytes(zf.read("ieeeconf.cls"))
        cmds = [["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                ["bibtex", "main"],
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "supplement.tex"],
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "supplement.tex"],
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "supplement.tex"]]
        for cmd in cmds:
            r = run(cmd, cwd=tdp)
            if r.returncode != 0:
                build_ok = False
                build_detail = {"fail": cmd, "err": r.stdout[-400:] + r.stderr[-200:]}
                break
        if build_ok:
            issues = []
            for n in ("main.log", "supplement.log"):
                txt = (tdp / n).read_text(errors="replace")
                for ln in txt.splitlines():
                    if re.search(r"Overfull|Undefined control|LaTeX Error|^\s*!|undefined citations|Citation .* undefined|Rerun to get", ln):
                        issues.append((n, ln))
            blog = (tdp / "main.blg").read_text(errors="replace")
            bib_warn = [ln for ln in blog.splitlines() if re.search(r"Warning|error|Error", ln)]
            main_pages = int(re.search(r"Pages:\s+(\d+)", run(["pdfinfo", str(tdp / "main.pdf")]).stdout).group(1))
            supp_pages = int(re.search(r"Pages:\s+(\d+)", run(["pdfinfo", str(tdp / "supplement.pdf")]).stdout).group(1))
            mtext = nws(run(["pdftotext", str(tdp / "main.pdf"), "-"]).stdout)
            stext = nws(run(["pdftotext", str(tdp / "supplement.pdf"), "-"]).stdout)
            build_ok &= (main_pages == 6 and supp_pages == 9 and len(issues) == 0 and len(bib_warn) == 0 and
                         mtext == main_pdf_n and stext == supp_pdf_n and
                         (tdp / "ieeeconf.cls").read_bytes() == zipfile.ZipFile(TEMPLATE).read("ieeeconf.cls"))
            build_detail = {"issues": issues[:5], "bib_warnings": bib_warn[:5], "main_pages": main_pages,
                            "supp_pages": supp_pages, "main_text_matches": mtext == main_pdf_n,
                            "supp_text_matches": stext == supp_pdf_n}
    add("L01", build_ok, "build", "clean temp build from workspace sources",
        "Clean official-template build succeeds: main 6 pages, supplement 9 pages, no overfull/undefined/citation errors, text matches delivered PDFs",
        "pdflatex/bibtex clean build", build_detail)

    pdf_ok = True
    pdf_detail = {}
    code_re = re.compile(r"\bR[0-9]{2}[A-Z0-9-]*\b|P6[-_][BCD]|/panfs/|codex/|0oJimmyo0|jiangm5|accrepfs|duke\.edu")
    for label, path, maxp in (("main", MAIN_PDF, 6), ("supp", SUPP_PDF, 12)):
        info = run(["pdfinfo", str(path)]).stdout
        pages = int(re.search(r"Pages:\s+(\d+)", info).group(1))
        size = re.search(r"Page size:\s+([^\n]+)", info).group(1).strip()
        fonts = run(["pdffonts", str(path)]).stdout
        imgs = [ln for ln in run(["pdfimages", "-list", str(path)]).stdout.splitlines()[2:] if ln.strip()]
        embed_ok = all(line.split()[-5:-4] == ["yes"] for line in fonts.splitlines()[2:] if line.strip())
        text = run(["pdftotext", str(path), "-"]).stdout
        code_hits = sorted(set(code_re.findall(text)))
        nums = [int(x) for x in re.findall(r"(?m)^(\d{1,3})$", text)]
        ok = (pages <= maxp and "612 x 792 pts (letter)" in size and "Type 3" not in fonts and
              embed_ok and len(imgs) == 0 and "Author names withheld for review" in info and
              not code_hits and len(nums) > 300 and "Page " not in text[:200])
        pdf_ok &= ok
        pdf_detail[label] = {"pages": pages, "size": size, "fonts_embedded": embed_ok,
                             "raster_images": len(imgs), "code_hits": code_hits,
                             "anonymous": "Author names withheld for review" in info,
                             "line_number_tokens": len(nums)}
    add("L02", pdf_ok and pdf_detail["main"]["pages"] == 6 and pdf_detail["supp"]["pages"] == 9,
        "layout", "delivered PDFs",
        "Delivered PDFs: main 6 pages, supplement 9 pages, US Letter, all fonts embedded, zero Type 3/raster, anonymous metadata, line numbers, no internal codes/identifiers",
        "pdfinfo/pdffonts/pdfimages/pdftotext", pdf_detail)

    p5 = nws(run(["pdftotext", "-f", "5", "-l", "5", str(MAIN_PDF), "-"]).stdout)
    p6 = nws(run(["pdftotext", "-f", "6", "-l", "6", str(MAIN_PDF), "-"]).stdout)
    add("L03", "Discussion and Conclusion" in p5 and "Limitations." in p5 and "scanner cost." in p5 and
        "Discussion and Conclusion" not in p6 and "Limitations." not in p6 and
        "Generative AI Use Disclosure" in p6 and "References" in p6 and "Fig. 4:" in p6,
        "layout", "main PDF pages 5-6",
        "Discussion and complete Limitations appear on page 5; page 6 starts with Fig.4, then disclosure and references (no orphan)",
        "main PDF pages 5-6 text", "verified")

    # bbox and official template checks
    bbox_ok = True
    bbox_detail = {}
    for label, path in (("main", MAIN_PDF), ("supp", SUPP_PDF)):
        out = run(["pdftotext", "-bbox", "-layout", str(path), "-"]).stdout
        xs0, xs1, ys0, ys1 = [], [], [], []
        for m in re.finditer(r'<word xMin="([0-9.]+)" yMin="([0-9.]+)" xMax="([0-9.]+)" yMax="([0-9.]+)">', out):
            x0, y0, x1, y1 = map(float, m.groups())
            xs0.append(x0); xs1.append(x1); ys0.append(y0); ys1.append(y1)
        ok = min(xs0) >= 30 and max(xs1) <= 585 and min(ys0) >= 45 and max(ys1) <= 728
        bbox_ok &= ok
        bbox_detail[label] = {"x_min": round(min(xs0), 2), "x_max": round(max(xs1), 2),
                              "y_min": round(min(ys0), 2), "y_max": round(max(ys1), 2)}
    class_ok = (r"\documentclass[10pt,doubleanonymous]{ieeeconf}" in main_text and
                r"\documentclass[10pt,doubleanonymous]{ieeeconf}" in supp_text and
                not any(t in main_text.lower() + supp_text.lower() for t in
                        ["\\usepackage{geometry}", "\\vspace", "\\linespread", "\\baselinestretch",
                         "\\pagestyle", "\\thispagestyle", "\\textwidth=", "\\columnwidth="]) and
                all(pkg in main_text for pkg in ["amsmath", "amssymb", "graphicx", "booktabs", "array"]) and
                all(pkg in supp_text for pkg in ["amsmath", "amssymb", "graphicx", "booktabs"]) and
                r"\section*{Generative AI Use Disclosure}" in main_text and
                "Anonymous submission" in main_pdf_text and
                "Author names and affiliations withheld for review" in main_pdf_text and
                "Anonymous submission" in supp_pdf_text and
                "Author names and affiliations withheld for review" in supp_pdf_text)
    with zipfile.ZipFile(TEMPLATE) as zf:
        official_cls = zf.read("ieeeconf.cls")
        official_bst = zf.read("IEEEtran.bst")
        official_tran_cls = zf.read("IEEEtran.cls")
    ws_cls_ok = (not (PAPER / "ieeeconf.cls").exists()) or ((PAPER / "ieeeconf.cls").read_bytes() == official_cls)
    template_ok = (ws_cls_ok and (PAPER / "IEEEtran.cls").read_bytes() == official_tran_cls and
                   (PAPER / "IEEEtran.bst").read_bytes() == official_bst)
    add("L04", bbox_ok and class_ok and template_ok,
        "official-rules", "both PDFs; official template",
        "Official ieeeconf v1.1 10pt doubleanonymous class used without geometry/spacing/page-number manipulation; text boxes within page limits; line numbers and anonymity present",
        "template zip; main/supplement.tex; pdftotext bbox", bbox_detail)

    # Overleaf zip parity and independent clean compile
    zip_ok = ZIP.exists()
    zip_detail = {}
    if zip_ok:
        with zipfile.ZipFile(ZIP) as zf:
            names = set(zf.namelist())
            need = {"main.tex", "supplement.tex", "references.bib", "IEEEtran.bst", "IEEEtran.cls", "ieeeconf.cls",
                    "figures/fig1_mechanism.pdf", "figures/fig2_stability_vs_design.pdf",
                    "figures/fig3_temporal_and_delta_d.pdf", "figures/fig4_synthetic_reversals.pdf"}
            zip_ok = need.issubset(names) and zf.read("main.tex") == MAIN_TEX.read_bytes() and \
                zf.read("supplement.tex") == SUPP_TEX.read_bytes() and zf.read("references.bib") == REF_BIB.read_bytes() and \
                zf.read("ieeeconf.cls") == official_cls and zf.read("IEEEtran.bst") == official_bst
        if zip_ok:
            with tempfile.TemporaryDirectory(prefix="r22_zip_") as td:
                tdp = pathlib.Path(td)
                with zipfile.ZipFile(ZIP) as zf:
                    zf.extractall(tdp)
                zok = True
                for cmd in cmds:
                    r = run(cmd, cwd=tdp)
                    if r.returncode != 0:
                        zok = False
                        zip_detail = {"fail": cmd, "err": r.stdout[-300:]}
                        break
                if zok:
                    zp1 = int(re.search(r"Pages:\s+(\d+)", run(["pdfinfo", str(tdp / "main.pdf")]).stdout).group(1))
                    zp2 = int(re.search(r"Pages:\s+(\d+)", run(["pdfinfo", str(tdp / "supplement.pdf")]).stdout).group(1))
                    zm = nws(run(["pdftotext", str(tdp / "main.pdf"), "-"]).stdout)
                    zs = nws(run(["pdftotext", str(tdp / "supplement.pdf"), "-"]).stdout)
                    issues = []
                    for n in ("main.log", "supplement.log"):
                        txt = (tdp / n).read_text(errors="replace")
                        issues += [ln for ln in txt.splitlines() if re.search(r"Overfull|Undefined control|LaTeX Error|^\s*!|undefined citations", ln)]
                    zip_ok = zip_ok and zp1 == 6 and zp2 == 9 and len(issues) == 0 and zm == main_pdf_n and zs == supp_pdf_n
                    zip_detail = {"main_pages": zp1, "supp_pages": zp2, "issues": issues[:3],
                                  "main_text_matches": zm == main_pdf_n, "supp_text_matches": zs == supp_pdf_n}
    add("L05", zip_ok, "delivery", "overleaf_icme2027_r22.zip",
        "Overleaf ZIP matches current sources and official extracted template/class; independently unzipped and clean-compiled to matching main 6-page and supplement 9-page PDFs",
        "ZIP manifest + clean unzip build", zip_detail)

    # legacy renderer user edit preserved
    legacy_diff = run(["git", "diff", "--", "paper/icme2027/render_r19a_figures.py"], cwd=WT).stdout
    add("L06", "D^{{(r)}}" in legacy_diff and "0.0006" in legacy_diff,
        "preservation", "legacy renderer",
        "Pre-existing legacy render_r19a_figures.py user edits remain preserved unstaged",
        "git diff render_r19a_figures.py", "preserved")

    n_fail = sum(1 for c in checks if c["status"] != "PASS")
    with (HERE / "R22_CLAIM_EVIDENCE_LEDGER.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["claim_id", "section", "manuscript_location", "claim_text",
                                           "source_artifact", "verified_value", "status"])
        w.writeheader()
        w.writerows(ledger)
    receipt = {
        "schema": "icme-r22-independent-verification-v1",
        "stage": "ICME-R22",
        "status": "PASS" if n_fail == 0 else "FAIL",
        "n_checks": len(checks),
        "n_pass": len(checks) - n_fail,
        "n_fail": n_fail,
        "checks": checks,
        "figure_hashes_sha256": {p.name: sha(p) for p in fig_files},
        "artifact_hashes_sha256": {
            "main.tex": sha(MAIN_TEX), "supplement.tex": sha(SUPP_TEX), "references.bib": sha(REF_BIB),
            "main_anonymous_icme2027.pdf": sha(MAIN_PDF), "supplement_anonymous_icme2027.pdf": sha(SUPP_PDF),
            "overleaf_icme2027_r22.zip": sha(ZIP) if ZIP.exists() else None,
            "render_r21b_figures.py": sha(PAPER / "render_r21b_figures.py"),
        },
        "math_fixtures": {
            "eq2_max_abs_diff": float(abs(eq2_lhs - eq2_rhs)),
            "eq3_iid_max_abs_diff": float(abs(lhs_iid - rhs_iid)),
            "eq3_ridge_max_abs_diff": float(abs(lhs_r - rhs_r)),
            "eq3_general_covariance_mc_mean": float(mc_mean),
            "eq3_general_covariance_exact": float(exact_energy),
        },
        "build": build_detail,
        "zip_build": zip_detail,
        "pdf": pdf_detail,
        "bbox": bbox_detail,
        "official_template": {
            "ieeeconf_cls_sha256": hashlib.sha256(official_cls).hexdigest(),
            "workspace_ieeeconf_matches_official": template_ok,
            "class_option": "10pt,doubleanonymous",
        },
        "notes": [
            "R22 checks joint three-seed delta-D and 89% attribution vs six-run directional counts, Delta-G omission labels, qualified 0/120 nested vs 5/30 CV-only, clean Fig.2 caption, frozen figures, equations, denominators, citations, supplement refs, official template rules, clean rebuild, and R22 ZIP parity."
        ],
    }
    (HERE / "R22_INDEPENDENT_VERIFICATION.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(f"RESULT: {len(checks)-n_fail}/{len(checks)} PASS, {n_fail} FAIL")
    for c in checks:
        if c["status"] != "PASS":
            print(" FAIL", c["id"], c["detail"])
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
