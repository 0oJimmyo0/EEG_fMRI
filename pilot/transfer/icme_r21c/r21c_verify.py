#!/usr/bin/env python3
"""ICME-R21C independent manuscript, math, figure, and build verification."""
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
MAIN_PDF = PAPER / "main_anonymous_icme2027.pdf"
SUPP_PDF = PAPER / "supplement_anonymous_icme2027.pdf"
ZIP = PAPER / "overleaf_icme2027_r21c.zip"
FIGDATA = HERE / "R21C_FIGURE_DATA.json"
RENDERER = PAPER / "render_r21b_figures.py"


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


def main() -> int:
    main_text = MAIN_TEX.read_text(encoding="utf-8")
    supp_text = SUPP_TEX.read_text(encoding="utf-8")
    main_n = nws(main_text)
    supp_n = nws(supp_text)
    renderer = RENDERER.read_text(encoding="utf-8")
    main_pdf_text = run(["pdftotext", str(MAIN_PDF), "-"]).stdout
    supp_pdf_text = run(["pdftotext", str(SUPP_PDF), "-"]).stdout
    main_pdf_n = nws(main_pdf_text)
    checks, ledger = [], []

    def add(cid, cond, section, loc, claim, source, verified, detail=""):
        status = "PASS" if bool(cond) else "FAIL"
        checks.append({"id": cid, "status": status, "cond": bool(cond), "detail": str(detail)})
        ledger.append({"claim_id": cid, "section": section, "manuscript_location": loc,
                       "claim_text": claim, "source_artifact": source,
                       "verified_value": str(verified), "status": status})

    # prior receipts
    r21b = read_json(P / "icme_r21b/R21B_INDEPENDENT_VERIFICATION.json")
    r20c = read_json(P / "icme_r20c/R20C_INDEPENDENT_VERIFICATION_RECEIPT.json")
    r12b = read_json(P / "icme_r12/R12B_DERIVATION_VERIFICATION.json")
    r12fb = read_json(P / "icme_r12f/R12F_B_DERIVATION_VERIFICATION.json")
    add("S01", r21b.get("status") == "PASS" and r21b.get("n_fail") == 0 and r21b.get("n_pass") == 71,
        "sources", "prior receipt", "R21B verification passed", "R21B_INDEPENDENT_VERIFICATION.json", "71/71")
    add("S02", r20c.get("status") == "PASS" and r20c.get("n_fail") == 0,
        "sources", "prior receipt", "R20C verification passed", "R20C_INDEPENDENT_VERIFICATION_RECEIPT.json", r20c.get("n_pass"))
    add("S03", r12b.get("status") == "PASS" and r12b.get("n_checks") == 35 and r12b.get("n_failures", 0) == 0,
        "sources", "prior receipt", "R12B energy derivation fixtures passed", "R12B_DERIVATION_VERIFICATION.json", "35/35")
    add("S04", r12fb.get("status") == "PASS" and r12fb.get("n_checks") == 30 and r12fb.get("n_failures", 0) == 0,
        "sources", "prior receipt", "R12F_B paired energy/alignment fixtures passed", "R12F_B_DERIVATION_VERIFICATION.json", "30/30")

    # P0.1 Eq3 and null energy
    eq_defs = all(t in main_n for t in [
        r"$X\in\mathbb{R}^{n\times p}$", r"$X^{(e)}\in\mathbb{R}^{m\times p}$",
        r"$Y\in\mathbb{R}^{n\times q}$", r"$q$ ROIs", r"$L_\lambda$", r"$M_\lambda$",
        r"$V_r$", r"$\mu_r$", r"$\Sigma_r$"])
    eq_formula = (r"\mathbb{E}[\mathcal E(\hat P)\mid X,X^{(e)},\lambda]" in main_n and
                  r"\operatorname{tr}\!\left(L_\lambda\Sigma_r L_\lambda^{\top}\right)" in main_n)
    add("M01", eq_defs and eq_formula,
        "mathematics", "main 3.3 Eq.(3); supplement S4",
        "Eq.(3) defines m, q, L_lambda, M_lambda, mu, Sigma and matches R12B Prop. 1",
        "R12B_ANALYTICAL_DERIVATIONS.md", "definitions and formula present")
    add("M02", "shrinkage raises" not in main_n.lower() and "shrinkage raises" not in supp_n.lower() and
        "Null prediction energy is generally nonzero and design/penalty-dependent" in main_n and
        "Null prediction energy is therefore generally nonzero and depends on the feature cross-map and penalty" in supp_n,
        "mathematics", "main 3.3; supplement S4",
        "Incorrect 'shrinkage raises null energy' statement removed; nonzero design/penalty-dependent null energy explained",
        "R12B/R12F_B", "verified")
    add("M03", "Stronger shrinkage reduces the cross-map term but neither creates alignment nor removes the intercept contribution" in main_n and
        "fixed designs/$V$ and target-independent $\\lambda$" in main_n and
        "estimated $V$ and outcome-adaptive CV do not admit plug-in" in main_n and
        "These identities are conditional on fixed designs, fixed $V$, and target-independent penalties" in supp_n and
        "estimated denominators produce ratios of quadratic forms" in supp_n,
        "mathematics", "main 3.3; supplement S4",
        "Fixed-design/V, target-independent-penalty assumptions and non-plug-in caveats retained",
        "R12B/R12F_B", "verified")
    # independent numeric check of the i.i.d. corollary in Eq.(3)
    n, m = 12, 7
    rng = np.random.default_rng(20261229)
    A = rng.normal(size=(m, n))
    M = A - (A @ np.ones((n, 1))) @ np.ones((1, n)) / n
    w = np.ones((n, 1)) / n
    one_m = np.ones((m, 1))
    L = one_m @ w.T + M
    sigma2 = 2.0
    lhs = sigma2 * np.trace(L @ L.T) / m
    rhs = sigma2 * (1.0 / n + np.linalg.norm(M, "fro") ** 2 / m)
    add("M04", abs(lhs - rhs) < 1e-11 and lhs > 0 and np.allclose(L @ np.ones(n), 1.0) and
        np.allclose(M @ np.ones(n), 0.0),
        "mathematics", "independent numeric fixture of Eq.(3) i.i.d. corollary",
        "Independent matrix check: tr(L Sigma L^T)/m equals sigma^2[1/n+||M||_F^2/m] and is nonzero",
        "derived from R12B Eq.(3); deterministic fixture", f"maxdiff={abs(lhs-rhs):.2e}; energy={lhs:.6f}")

    # P0.2 shift-invariant energy vs alignment-driven delta-D
    add("M05", "Circular shifts left prediction energy unchanged" in main_n and
        "shift-induced changes tracked lost alignment" in main_n and
        "prediction energy and target variance are shift-invariant" in main_n and
        "reflects changed alignment, not prediction energy" in main_n and
        "shift-invariant prediction energy" in main_n and
        "shift-induced changes arise from lost alignment" in main_n and
        not any(t in main_n for t in ["increased squared-error contrasts through prediction energy",
                                      "shifts inflated", "through prediction energy while"]),
        "mechanism", "abstract; RQ2; Discussion",
        "Abstract, RQ2 and Discussion distinguish shift-invariant prediction energy from alignment-driven delta-D",
        "R16D/R21C revision", "verified")
    dec = read_csv(P / "icme_r15b/R15B_OFFSET_DECOMPOSITION.csv")
    row = next(r for r in dec if r["rep"] == "F1" and r["arm_a"] == "A" and r["arm_b"] == "C_rho0.01")
    add("M06", close(row["Gdiff_nmse"], 0.0043319581537534495, 1e-12) and
        close(row["Gdiff_mean_energy"], 0.0013786151006653078, 1e-12) and
        close(row["Gdiff_temp_energy"], 0.0037606415570830285, 1e-12) and
        close(row["Gdiff_mean_align"], -4.359327996500338e-05, 1e-12) and
        close(row["Gdiff_temp_align"], -0.000763705224030064, 1e-12) and
        all(t in main_n for t in ["+0.00138", "+0.00376", "-0.00004", "-0.00076", "+0.00433"]),
        "mechanism", "main RQ2; Fig.3", "Four-term energy/alignment decomposition matches source",
        "R15B_OFFSET_DECOMPOSITION.csv", "exact")
    r16d = read_json(P / "icme_r16d/R16D_INDEPENDENT_VERIFICATION_RECEIPT.json")
    jp = r16d["pooled_delta_D_3seed_participant_avg"]["joint_historical"]
    add("M07", close(jp["delta_D"]["mean"], 0.0014023672010418512, 1e-12) and
        close(jp["delta_F1"]["mean"], 0.00015397653447047512, 1e-12) and
        close(jp["delta_C1"]["mean"], -0.0012483906665713756, 1e-12) and
        all(jp[k]["ci_low"] < 0 < jp[k]["ci_high"] for k in ("delta_D", "delta_F1", "delta_C1")) and
        all(t in main_n for t in ["+0.001402", "+0.000154", "-0.001248", "[-0.000371,+0.003176]",
                                  "[-0.000282,+0.000590]", "[-0.002820,+0.000323]"]),
        "mechanism", "main RQ2; Fig.3C; supplement S4",
        "delta-D, delta-F1, delta-C1 means/CIs match source and all CIs cross zero",
        "R16D_INDEPENDENT_VERIFICATION_RECEIPT.json", "exact")

    # P0.3 0/9 original vs 5/30 expanded; useful disagreement definition; figure refs
    per = read_csv(P / "icme_r20c/R20C_DS007216_PER_SEED.csv")
    prefs = {k: sum(1 for r in per if r["pref"] == k) for k in ("N3", "N6", "N9")}
    support = {int(r["seed"]): (r["pref"], float(r["boot_pref_rate_" + r["pref"]])) for r in per}
    ge95 = {k: sum(1 for p, s in support.values() if p == k and s >= 0.95) for k in ("N3", "N6", "N9")}
    add("C01", len(per) == 30 and prefs == {"N3": 0, "N6": 25, "N9": 5} and
        ge95 == {"N3": 0, "N6": 20, "N9": 5} and sum(ge95.values()) == 25 and
        "a separate 30-design cross-validation audit preferred a balanced design in 25 and nine participants in 5" in main_n and
        "25/30 winners above a retrospective 95\\% cutoff" in main_n and
        "$N_3/N_6/N_9=0/25/5$" in main_n and "$5/30$" in main_n,
        "design sensitivity", "abstract; main RQ1", "30 CV-only seeds: 0/25/5 preferences, 25/30 >=95% retrospective support",
        "R20C_DS007216_PER_SEED.csv", prefs)
    add("C02", "none of nine original alternative designs did" in main_n and
        "nine original nested alternative designs" in main_n and
        "$0/9$" in main_n and "preferred $N_9$ in $5/30$" in main_n and
        "no alternative design did" not in main_n and
        "not the nine original nested alternative designs" in main_n,
        "design sensitivity", "abstract; RQ1; Fig.2 caption",
        "0/9 is qualified as the original nine designs; expanded CV-only N9 remains 5/30",
        "R16CS/R16CR/R20C", "qualified")
    add("C03", "distinct preferred allocations with both readouts passing the gate at every available allocation" in main_n and
        "all three allocations" in main_n and "useful disagreement" in main_n.lower(),
        "definition", "main 3.2", "Useful disagreement defined as distinct preferences AND both readouts passing all available allocation gates",
        "R21C revision", "present")
    add("C04", "30 predeclared CV-only seeds on fixed historical allocations (not the nine original nested alternative designs)" in main_n and
        "Separately, 30 predeclared CV-only seeds on fixed historical allocations preferred $N_9$ in $5/30$" in main_n and
        "six dependent nested runs: three allocation-only and three joint seeds" in main_n and
        "Historical $D$ is separate" in main_n,
        "figures", "Fig.2 caption; Fig.3 caption; RQ1/RQ2",
        "Fig.2B-C and Fig.3B captions/text reference the actual allocation designs",
        "R21C revision", "verified")

    # figures data independent recomputation
    fdata = read_json(FIGDATA)
    curves = [r for r in read_csv(P / "icme_r16a/FIG1_F1_ALLOC_CURVES.csv") if r["mode"] == "orig"]
    ok2 = True
    for arm in ("A", "C_rho0.01", "CV_1SE"):
        sub = {r["allocation"]: r for r in curves if r["arm"] == arm}
        for k in ("N3", "N6", "N9"):
            ok2 &= close(fdata["fig2"]["historical_curves"][arm][k]["nmse"], sub[k]["nmse_mean"], 1e-12)
    exp_seeds = sorted([(int(r["seed"]), r["pref"], float(r["d69_mean"]),
                         float(r["boot_pref_rate_" + r["pref"]])) for r in per], key=lambda x: x[2])
    got_seeds = [(s["seed"], s["pref"], s["d69"], s["support"]) for s in fdata["fig2"]["seeds_sorted_by_d69"]]
    ok2 &= len(got_seeds) == 30 and all(a[0] == b[0] and a[1] == b[1] and close(a[2], b[2], 1e-12)
                                         and close(a[3], b[3], 1e-12) for a, b in zip(exp_seeds, got_seeds))
    dd = read_csv(P / "icme_r16d/R16D_DELTA_D_DECOMPOSITION.csv")
    f3 = fdata["fig3"]
    ok3 = all(close(f3["D_runs"][i]["D_orig"], dd[i]["D_orig"], 1e-12) and
              close(f3["D_runs"][i]["D_restricted"], dd[i]["D_restricted"], 1e-12) for i in range(len(dd)))
    replay = read_json(P / "icme_r19b0/R19B1_GATE1_REPLAY.json")["per_run"]
    orig_abs = np.mean([float(r["r_abs_D0"]) for r in replay])
    mean_ind = np.mean([float(r["r_mean_abs_Dk"]) for r in replay])
    signed = np.mean([float(r["r_abs_mean_Dk"]) for r in replay])
    ok3 &= close(f3["pearson"]["original_abs_D_r"], orig_abs, 1e-12) and \
        close(f3["pearson"]["mean_individual_abs_D_r"], mean_ind, 1e-12) and \
        close(f3["pearson"]["signed_average_abs_D_r"], signed, 1e-12)
    pairs = read_csv(P / "icme_r20c/R20C_P6B1_PAIR_AUDIT.csv")
    focus = {r["variant"]: r for r in pairs if r["focus_A_vs_C_B1440"] == "True"}
    f4 = fdata["fig4"]
    ok4 = len(f4["real_g69"]) == 4 and all(
        d["variant"] == v and close(d["G69_x"], focus[v]["G69_x_mean"], 1e-12) and
        close(d["G69_y"], focus[v]["G69_y_mean"], 1e-12) for d, v in zip(
            f4["real_g69"], ["F1_ordered", "F2_ordered", "F1_bridge26", "F2_bridge26"]))
    syn = read_csv(P / "icme_r16a/FIG3_SYNTHETIC_REVERSALS_REGRET.csv")
    ok4 &= len(f4["synthetic"]) == 6 and all(
        close(f4["synthetic"][i]["ga_orig"], syn[i]["ga_orig"], 1e-12) and
        close(f4["synthetic"][i]["gb_orig"], syn[i]["gb_orig"], 1e-12) for i in range(6))
    add("F01", ok2 and ok3 and ok4 and
        fdata["fig2"]["seed_preferences"] == prefs and fdata["fig2"]["support_ge_95_by_pref"] == ge95 and
        abs(fdata["fig4"]["max_synthetic_regret_pct"] - 5.75) < 0.005,
        "figures", "Figs. 2-4; R21C_FIGURE_DATA.json",
        "Independent recomputation of plotted Fig.2-4 values matches source artifacts",
        "FIG1_F1_ALLOC_CURVES; R20C per-seed; R16D; R19B1; R20C P6B1; synthetic CSV", "exact")
    # visual polish assertions in renderer/caption
    add("F02", "ax.set_ylim(0.0, 1.0)" in renderer and "clip_on=False" in renderer and
        "0--1 probability axis" in main_n and "Annotations are placed outside the plotting area" in main_n and
        all(0 <= s["support"] <= 1 for s in fdata["fig2"]["seeds_sorted_by_d69"]),
        "figures", "Fig.2C; renderer; caption",
        "Fig.2C uses 0-1 probability axis and annotations outside plot area; sorted seed alignment retained",
        "renderer/main caption/figure data", "verified")
    add("F03", all(t in main_n for t in ["CBraMod", "LaBraM"]) and
        all(t in renderer for t in ["← favors N6", "favors N9 →", "Probe a", "Probe b", "CBraMod-planted"]) and
        "Arrows indicate $N_6$/$N_9$ preference directions" in main_n and
        "CBraMod and LaBraM on ordered 19-channel primary and separate historical 26-channel bridge" in main_n and
        "Offset-rem." not in renderer and
        "Offset-removal sensitivity is in Supplement~S5" in main_n and
        "feature-offset removal changes" in supp_n and "(-0.0059,-0.0061)" in supp_n,
        "figures", "Fig.4; renderer; supplement S5",
        "Fig.4 uses encoder names, N6/N9 direction labels, simplified legends, and offset-removal sensitivity moved to supplement",
        "renderer/main caption/supplement S5", "verified")
    add("F04", "A. Energy decomposition" in renderer and "B. Interaction under shifts" in renderer and
        "C. Shift-induced change" in renderer and "D. Correlation collapse" in renderer and
        "energy terms dominate" in main_n and "six dependent nested runs: three allocation-only and three joint seeds" in main_n,
        "figures", "Fig.3; renderer; caption", "Fig.3 design retained with simplified labels/caption",
        "renderer/main caption", "verified")
    fig1 = sha(PAPER / "figures/fig1_mechanism.pdf")
    add("F05", fig1 == "1408a2448b8d87f6370212239e61e82aba85536476ecfe929443a81e762795f1",
        "figures", "figures/fig1_mechanism.pdf", "Figure 1 preserved byte-identically", "sha256", fig1)
    fig_ok = True
    for stem in ("fig2_stability_vs_design", "fig3_temporal_and_delta_d", "fig4_synthetic_reversals"):
        for ext in ("pdf", "svg", "png"):
            fig_ok &= (PAPER / "figures" / f"{stem}.{ext}").exists()
        pdf = PAPER / "figures" / f"{stem}.pdf"
        info = run(["pdfinfo", str(pdf)]).stdout
        fonts = run(["pdffonts", str(pdf)]).stdout
        imgs = [ln for ln in run(["pdfimages", "-list", str(pdf)]).stdout.splitlines()[2:] if ln.strip()]
        fig_ok &= "Pages:           1" in info and "Type 3" not in fonts and " yes " in fonts and len(imgs) == 0
    add("F06", fig_ok, "figures", "figures/fig2-4.{pdf,svg,png}",
        "Figures 2-4 are vector PDF/SVG with embedded fonts, no Type 3/raster, and PNG previews",
        "pdfinfo/pdffonts/pdfimages", "verified")

    # tables and corrections retained/moved
    add("T01", r"\usepackage{array}" in main_text and r">{\raggedright\arraybackslash}p{" in main_text and
        r"\hyphenpenalty=10000" in main_text and "tab:cohorts" in main_text and
        "12 participants / 15 scans; four 9-fit, 3-held folds" in main_n and
        "0/90 complete useful; historical $N_9$ unstable" in main_n,
        "tables", "Table 1", "Table 1 shortened with ragged-right columns and no hyphenation penalty",
        "main Table 1", "verified")
    # Table 2 retained and values from R13B
    r13b_b270 = json.loads(run(["git", "show", "47f8bbe467dbe1e321363976159354eef9cc1f6d:pilot/transfer/icme_r13b/results/ds003768_B270_summary.json"], cwd=WT).stdout)
    prim = r13b_b270["primary_contrast_D_A_minus_C_F1_vs_C1"]
    add("T02", "tab:external" in main_text and close(prim["mean"], 0.001711016351068827, 1e-12) and
        all(t in main_text for t in ["$+.00171$", "$[+.00030,+.00312]$", "$.022/.015$", "9/12",
                                     "$+.00317$", "$[+.00167,+.00467]$", "11/12"]),
        "tables", "Table 2", "Table 2 retained and external-control values match R13B source",
        "R13B_B270 summary", "verified")
    add("T03", "64/162" in supp_n and "46/72" in supp_n and "35/108" in supp_n and "1/90" in supp_n and
        "5014, 5016, 5019, 5024, 5027" in supp_n and "36 trajectories" in supp_n and "8" in supp_n and
        "64/162" not in main_text and "35/108" not in main_text and "seed 11" not in main_text and "Arm-$H$" not in main_text,
        "tables", "main RQ3 vs supplement S11/S12/S17",
        "Condition inventory, duplicates, PCA and seed IDs moved to supplement and absent from simplified main RQ3",
        "main/supplement", "verified")

    # academic writing checks
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_text, re.S)
    abstract = m.group(1).strip() if m else ""
    detex = re.sub(r"\$[^$]*\$", "X", abstract)
    detex = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?(?:\{[^{}]*\})?", " ", detex)
    detex = re.sub(r"[{}]", " ", detex)
    words = [w for w in detex.split() if re.search(r"[A-Za-z0-9]", w)]
    bad_abs = re.search(r"ds007216|B1440|B720|B360|N_?[369]\b|F_?[12]\b|C_\{?\\mathrm|C_1\b|R_?[12]\b", abstract)
    add("W01", len(words) < 150 and not bad_abs,
        "writing", "main abstract", f"Abstract under 150 words ({len(words)}) without internal dataset/arm/budget notation",
        "main.tex", len(words))
    add("W02", "Conditional bootstrap support did not transfer across training designs." in main_n and
        "Squared-error contrasts were energy-dominated and did not require temporal alignment." in main_n and
        "Useful probes can disagree about allocation, but the disagreements were small, retrospective, and not externally validated." in main_n,
        "writing", "RQ1-RQ3 subsection openings", "Each results subsection leads with its scientific finding",
        "main.tex", "verified")
    add("W03", r"\textbf{Synthetic construction.}" in main_text and
        "four temporally demeaned features per representation" in main_n and
        "mapped to 64 ROIs with shared random weights" in main_n and
        "AR(1) temporal and equicorrelated ROI covariance" in main_n and
        "Supplement~S5" in main_n,
        "writing", "main 4 synthetic construction", "Synthetic construction briefly explained in main and pointed to Supplement S5",
        "main.tex", "verified")
    add("W04", "For practitioners, avoid choosing an allocation from a single bootstrap or penalty." in main_n and
        "Report (i) ranking stability across allocation draws and inner-CV seeds" in main_n and
        "energy-versus-alignment diagnostics under temporal nulls" in main_n and
        "absolute usefulness and directional regret for every probe passing the gate" in main_n and
        "abstain rather than extrapolate discovery rankings" in main_n,
        "writing", "main Discussion/Conclusion", "Conclusion gives actionable evaluation guidance",
        "main.tex", "verified")
    add("W05", not any(t in main_n.lower() for t in ["ledger", "receipt", "audit-log", "stage code"]) and
        "the audit yields" not in main_n.lower() and
        all(t in main_n for t in ["fixed participants", "slow drift", "residual covariance",
                                  "fixed-reference energy identity", "16 duplicates are excluded",
                                  "No temporal decoder or calibrated predictor was evaluated",
                                  "Top-$k$ ROI selection is not supervision-budget-matched",
                                  "paired budgets differ from scanner cost"]),
        "writing", "main Discussion/Limitations", "Audit-log language removed and all material limitations retained",
        "main.tex", "verified")

    # PDF/layout/build/zip
    pdf_detail = {}
    pdf_ok = True
    code_re = re.compile(r"\bR[0-9]{2}[A-Z0-9-]*\b|P6[-_][BCD]|/panfs/|codex/")
    for label, path, maxp in (("main", MAIN_PDF, 6), ("supp", SUPP_PDF, 20)):
        info = run(["pdfinfo", str(path)]).stdout
        pages = int(re.search(r"Pages:\s+(\d+)", info).group(1))
        size = re.search(r"Page size:\s+([^\n]+)", info).group(1).strip()
        fonts = run(["pdffonts", str(path)]).stdout
        imgs = [ln for ln in run(["pdfimages", "-list", str(path)]).stdout.splitlines()[2:] if ln.strip()]
        embed_ok = all(line.split()[-5:-4] == ["yes"] for line in fonts.splitlines()[2:] if line.strip())
        text = run(["pdftotext", str(path), "-"]).stdout
        ok = (pages <= maxp and "612 x 792 pts (letter)" in size and "Type 3" not in fonts and
              embed_ok and len(imgs) == 0 and "Author names withheld for review" in info and
              not code_re.search(text))
        pdf_ok &= ok
        pdf_detail[label] = {"pages": pages, "size": size, "fonts_embedded": embed_ok,
                             "raster_images": len(imgs), "anonymous": "Author names withheld for review" in info}
    add("L01", pdf_ok and pdf_detail["main"]["pages"] == 6 and pdf_detail["supp"]["pages"] == 9,
        "layout", "final PDFs", "Main 6 pages, supplement 9 pages, letter, embedded fonts, zero Type3/raster, anonymous, no internal codes",
        "PDF metadata/pdfimages/text", pdf_detail)
    # orphan check
    p5 = nws(run(["pdftotext", "-f", "5", "-l", "5", str(MAIN_PDF), "-"]).stdout)
    p6 = nws(run(["pdftotext", "-f", "6", "-l", "6", str(MAIN_PDF), "-"]).stdout)
    add("L02", "6. Discussion and Conclusion" in p5 and "Limitations." in p5 and "scanner cost." in p5 and
        "Discussion and Conclusion" not in p6 and "Limitations." not in p6 and
        "Generative AI Use Disclosure" in p6 and "References" in p6,
        "layout", "main pages 5-6", "No orphaned conclusion/limitations on page 6; Discussion/Limitations complete on page 5",
        "main PDF text pages 5-6", "verified")
    caps = re.findall(r"Table S(\d+):", supp_pdf_text)
    add("L03", sorted(set(int(x) for x in caps)) == list(range(1, 18)) and
        all(f"Table S{i}:" in supp_pdf_text for i in range(1, 18)),
        "layout", "supplement tables", "Supplement tables S1-S17 present sequentially", "supplement PDF text", "S1-S17")
    # build clean
    build_ok = True
    build_detail = {}
    with tempfile.TemporaryDirectory(prefix="r21c_verify_") as td:
        tdp = pathlib.Path(td)
        for rel in ("main.tex", "supplement.tex", "references.bib", "IEEEtran.cls", "IEEEtran.bst"):
            shutil.copy2(PAPER / rel, tdp / rel)
        shutil.copytree(PAPER / "figures", tdp / "figures")
        with zipfile.ZipFile(PAPER / "template/IEEE_Signal_Processing_Society_Conference___Workshop_Template.zip") as zf:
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
                build_detail = {"fail": cmd, "err": r.stdout[-300:]}
                break
        if build_ok:
            issues = []
            for n in ("main.log", "supplement.log"):
                txt = (tdp / n).read_text(errors="replace")
                for ln in txt.splitlines():
                    if re.search(r"Overfull|Undefined control|LaTeX Error|^\s*!|undefined citations|Citation .* undefined", ln):
                        issues.append((n, ln))
            build_ok = len(issues) == 0
            build_detail = {
                "issues": issues[:5],
                "main_pages": int(re.search(r"Pages:\s+(\d+)", run(["pdfinfo", str(tdp / "main.pdf")]).stdout).group(1)),
                "supp_pages": int(re.search(r"Pages:\s+(\d+)", run(["pdfinfo", str(tdp / "supplement.pdf")]).stdout).group(1)),
                "main_text_matches": nws(run(["pdftotext", str(tdp / "main.pdf"), "-"]).stdout) == main_pdf_n,
                "supp_text_matches": nws(run(["pdftotext", str(tdp / "supplement.pdf"), "-"]).stdout) == nws(supp_pdf_text),
            }
            build_ok &= build_detail["main_pages"] == 6 and build_detail["supp_pages"] == 9 and \
                build_detail["main_text_matches"] and build_detail["supp_text_matches"]
    add("L04", build_ok, "build", "clean temp build from workspace sources",
        "Clean official-template build succeeds: main 6 pages, supplement 9 pages, no overfull/undefined errors, matching PDF text",
        "clean build", build_detail)
    # zip
    zip_ok = ZIP.exists()
    if zip_ok:
        with zipfile.ZipFile(ZIP) as zf:
            names = set(zf.namelist())
            need = {"main.tex", "supplement.tex", "references.bib", "IEEEtran.bst", "IEEEtran.cls", "ieeeconf.cls",
                    "figures/fig1_mechanism.pdf", "figures/fig2_stability_vs_design.pdf",
                    "figures/fig3_temporal_and_delta_d.pdf", "figures/fig4_synthetic_reversals.pdf"}
            zip_ok = need.issubset(names) and zf.read("main.tex") == MAIN_TEX.read_bytes() and \
                zf.read("supplement.tex") == SUPP_TEX.read_bytes()
    add("L05", zip_ok, "delivery", "overleaf_icme2027_r21c.zip",
        "Overleaf-ready ZIP matches current sources and contains official extracted template plus four vector figures",
        "ZIP manifest", "verified")
    # legacy user edit preserved
    legacy_diff = run(["git", "diff", "--", "paper/icme2027/render_r19a_figures.py"], cwd=WT).stdout
    add("L06", "D^{{(r)}}" in legacy_diff and "0.0006" in legacy_diff,
        "preservation", "legacy renderer", "Pre-existing user edits to render_r19a_figures.py preserved untouched",
        "git diff render_r19a_figures.py", "preserved")

    n_fail = sum(1 for c in checks if c["status"] != "PASS")
    with (HERE / "R21C_CLAIM_EVIDENCE_LEDGER.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["claim_id", "section", "manuscript_location", "claim_text",
                                           "source_artifact", "verified_value", "status"])
        w.writeheader()
        w.writerows(ledger)
    receipt = {
        "schema": "icme-r21c-independent-verification-v1",
        "stage": "ICME-R21C",
        "status": "PASS" if n_fail == 0 else "FAIL",
        "n_checks": len(checks),
        "n_pass": len(checks) - n_fail,
        "n_fail": n_fail,
        "checks": checks,
        "figure_hashes_sha256": {
            "fig1_mechanism.pdf": fig1,
            "fig2_stability_vs_design.pdf": sha(PAPER / "figures/fig2_stability_vs_design.pdf"),
            "fig3_temporal_and_delta_d.pdf": sha(PAPER / "figures/fig3_temporal_and_delta_d.pdf"),
            "fig4_synthetic_reversals.pdf": sha(PAPER / "figures/fig4_synthetic_reversals.pdf"),
            "render_r21b_figures.py": sha(RENDERER),
            "R21C_FIGURE_DATA.json": sha(FIGDATA),
        },
        "math_fixture": {"eq3_iid_lhs": float(lhs), "eq3_iid_rhs": float(rhs),
                         "max_abs_diff": float(abs(lhs - rhs))},
        "build": build_detail,
        "pdf": pdf_detail,
        "notes": ["R21C checks Eq.(3), energy/alignment distinction, original 0/9 vs expanded 5/30, useful-disagreement definition, figure polish, moved inventories, Table1/2, page layout, and clean build."],
    }
    (HERE / "R21C_INDEPENDENT_VERIFICATION.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(f"RESULT: {len(checks)-n_fail}/{len(checks)} PASS, {n_fail} FAIL")
    for c in checks:
        if c["status"] != "PASS":
            print(" FAIL", c["id"], c["detail"])
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
