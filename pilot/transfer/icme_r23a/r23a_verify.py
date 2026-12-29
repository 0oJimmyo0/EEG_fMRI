#!/usr/bin/env python3
"""ICME-R23A clarity rewrite, claim/evidence, cross-reference, template, and build verification."""
from __future__ import annotations

import csv
import hashlib
import json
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
ZIP = PAPER / "overleaf_icme2027_r23a.zip"
TEMPLATE = PAPER / "template/IEEE_Signal_Processing_Society_Conference___Workshop_Template.zip"
HEAD = "d990de67de873add20e4d2ebece8ab0ee43ecb92"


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


def git_show(path: str, commit: str = HEAD) -> str:
    return run(["git", "show", f"{commit}:{path}"], cwd=WT).stdout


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
    old_main = git_show("paper/icme2027/main.tex")
    checks, ledger = [], []

    def add(cid, cond, section, loc, claim, source, verified, detail=""):
        status = "PASS" if bool(cond) else "FAIL"
        checks.append({"id": cid, "status": status, "detail": str(detail)})
        ledger.append({"claim_id": cid, "section": section, "manuscript_location": loc,
                       "claim_text": claim, "source_artifact": source,
                       "verified_value": str(verified), "status": status})

    # prior receipts ---------------------------------------------------------
    r22 = read_json(P / "icme_r22/R22_INDEPENDENT_VERIFICATION.json")
    r21c = read_json(P / "icme_r21c/R21C_INDEPENDENT_VERIFICATION.json")
    r21b = read_json(P / "icme_r21b/R21B_INDEPENDENT_VERIFICATION.json")
    r12b = read_json(P / "icme_r12/R12B_DERIVATION_VERIFICATION.json")
    r12fb = read_json(P / "icme_r12f/R12F_B_DERIVATION_VERIFICATION.json")
    r20c = read_json(P / "icme_r20c/R20C_INDEPENDENT_VERIFICATION_RECEIPT.json")
    r16d = read_json(P / "icme_r16d/R16D_INDEPENDENT_VERIFICATION_RECEIPT.json")
    add("S01", r22.get("status") == "PASS" and r22.get("n_fail") == 0 and r22.get("n_pass") == 45,
        "sources", "prior receipt", "R22 verification passed (45/45)", "R22_INDEPENDENT_VERIFICATION.json", "45/45")
    add("S02", r21c.get("status") == "PASS" and r21c.get("n_pass") == 35 and r21c.get("n_fail") == 0 and
        r21b.get("status") == "PASS" and r21b.get("n_pass") == 71 and r21b.get("n_fail") == 0,
        "sources", "prior receipts", "R21C and R21B verification passed", "R21C/R21B receipts", "35/35; 71/71")
    add("S03", r12b.get("status") == "PASS" and r12b.get("n_checks") == 35 and r12b.get("n_failures", 0) == 0 and
        r12fb.get("status") == "PASS" and r12fb.get("n_checks") == 30 and r12fb.get("n_failures", 0) == 0,
        "sources", "prior receipts", "R12B and R12F_B analytical fixtures passed", "R12B/R12F_B receipts", "35/35; 30/30")
    add("S04", r20c.get("status") == "PASS" and r20c.get("n_fail", 0) == 0 and r16d.get("status") == "PASS",
        "sources", "prior receipts", "R20C and R16D verification passed", "R20C/R16D receipts", "PASS")

    # clarity / first-use / structure ---------------------------------------
    def abs_words(txt):
        m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", txt, re.S)
        a = m.group(1) if m else ""
        d = re.sub(r"\$[^$]*\$", "X", a)
        d = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?(?:\{[^{}]*\})?", " ", d)
        d = re.sub(r"[{}]", " ", d)
        return len([w for w in d.split() if re.search(r"[A-Za-z0-9]", w)]), a
    aw, abs_raw = abs_words(main_text)
    old_aw, _ = abs_words(old_main)
    title_old = re.search(r"\\title\{(.*?)\}", old_main).group(1)
    title_new = re.search(r"\\title\{(.*?)\}", main_text).group(1)
    bad_abs = re.search(r"ds007216|B360|B720|B1440|N_?[369]\b|F_?[12]\b|C_?[12]\b|R_?[12]\b", abs_raw)
    add("C01", title_new == title_old and 100 <= aw <= 150 and not bad_abs and
        "We ask whether linear probes can reliably guide this allocation." in main_n and
        "Can linear probes reliably guide paired-data allocation?" in main_n and
        "Linear probes on a fixed evaluation design can look precise without reliably guiding paired-data allocation." in main_n,
        "clarity", "title; abstract; intro; conclusion",
        "Title preserved; abstract rewritten at 142 words (100-150), accessible, no internal notation; central question appears in abstract, introduction, and conclusion",
        "main.tex; R22 main comparison", f"abstract_words={aw} (R22 {old_aw})")

    intro = main_text.split(r"\section{Introduction}", 1)[1].split(r"\section{Related Work}", 1)[0]
    intro_n = nws(intro)
    intro_ok = all(t in intro_n for t in [
        "Consider 360 paired observations, each pairing one electroencephalography (EEG) window with its functional magnetic resonance imaging (fMRI) target from the same participant and time.",
        "with $B=360$, $N_3$ records 3 participants for 120 observations each, $N_6$ records 6 for 60, and $N_9$ records 9 for 40",
        "$N_k$ denotes $k$ participants receiving $B/k$ observations",
        "frozen linear probes---Ridge regressions fit on fixed pretrained or hand-crafted features",
        "Broader coverage may improve generalization, while longer within-participant series may improve noise averaging and temporal alignment",
        "RQ1 tests whether conditional bootstrap stability survives alternative allocation designs and inner-CV variation; RQ2 tests whether squared-error contrasts reflect temporal correspondence or prediction energy that persists without alignment; RQ3 tests whether two probes passing an absolute usefulness gate can prefer different allocations",
        "four non-pooled EEG--fMRI cohorts and a controlled synthetic benchmark"])
    add("C02", intro_ok and 3 * 120 == 6 * 60 == 9 * 40 == 360,
        "clarity", "Introduction",
        "Introduction opens with the 360-observation allocation example; defines paired observation, EEG/fMRI, B, N_k, frozen linear probes, and the participant-duration tradeoff; states the research gap and chains RQ1->RQ2->RQ3",
        "main.tex Introduction", "verified; B arithmetic 360")

    # definitions and conceptual order
    pos_ridge = main_text.find("Ridge regression")
    pos_g39 = main_text.find("$G_{39}(m,a)")
    pos_d = main_text.find("$D=\\Delta G_{\\mathrm{CBraMod}}")
    defs_ok = (0 < pos_ridge < pos_g39 and pos_ridge < pos_d and
        all(t in main_n for t in [
            "normalized mean squared error (NMSE)",
            "64-region-of-interest (ROI) fMRI target",
            "$\\mathrm{NMSE}=1$ means average squared error equals that reference variance",
            "The zero predictor $P\\equiv0$ need not have $\\mathrm{NMSE}=1$",
            "on historical ds007216 it is $0.9734$" if "on historical ds007216 it is $0.9734$" in main_n else "here $0.9734$",
            "Temporal Pearson $r_{p,r}$ correlates $P$ and $Y$ over $T$ frames",
            "Evaluation $R^2_{p,r}=1-\\sum_t(Y-P)^2/\\sum_t(Y-\\bar Y_{p,r})^2$",
            "Usefulness requires lower $95\\%$ participant confidence bounds above zero for gains over (i) zero and (ii) the allocation-specific training-mean baseline, plus positive mean $r$ and $R^2$",
            "paired-$t$ ($p_t$) or sign-flip ($p_{\\mathrm{sf}}$)",
            "allocation strategy (the rule mapping $B$ observations into participant-specific blocks)",
            "realized training draw (one partition from that strategy for a seed)",
            "inner-CV variation (folds, penalty paths, or re-drawn windows within training; design sensitivity rather than population variation)",
            "evaluation bootstrap (resampling held-out participants with design and fitted probe fixed; sampling variability on one design)",
            "matched-df} (effective degrees of freedom equal to $1\\%$ of training observations)",
            "Positive gains mean the larger allocation has lower NMSE",
            "Preferred allocation $N^*$ minimizes NMSE (or maximizes $r$ or $R^2$; ties choose smaller $k$)",
            "Preference disagreement means $N_a^*\\neq N_b^*$",
            "strict reversal requires $G_{39}(a)G_{39}(b)<0$ with distinct optima",
            "useful disagreement requires distinct preferred allocations and both readouts passing the gate at every available allocation",
            "Positive $\\Delta G$ means Adaptive CV gives a larger $N_9$-over-$N_3$ gain",
            "positive $D$ means that gap is larger for CBraMod than band-power",
            "Directional relative regret",
            "fractional penalty to readout $b$ from using $a$'s preferred allocation",
            "first-order autoregressive (AR(1))",
            "signal-to-noise ratio (SNR)",
            "principal-component (PCA)"]) and
        "Directional relative regret" in main_n and
        "\\frac{\\mathrm{NMSE}(b,N_a^*)-\\mathrm{NMSE}(b,N_b^*)}{\\mathrm{NMSE}(b,N_b^*)}" in main_n)
    add("C03", defs_ok,
        "clarity", "Evaluation Framework",
        "Representations and Ridge regularization appear before G39/G69, Delta-G, and D; NMSE, zero-vs-one reference, r, R^2, usefulness, variation sources, matched-df, reversal, useful disagreement, signs, regret, and abbreviations are defined in plain language at first use",
        "main.tex Sec.3", "verified")

    # Results finding-first, emphasis, transitions
    rq1_open = "High conditional support did not identify a stable allocation:"
    rq2_open = "Squared-error allocation contrasts were dominated by prediction energy and did not require temporal alignment."
    rq3_open = "Useful probes can disagree about allocation, but the disagreements found were small in regret, retrospective, and not externally confirmed."
    res_ok = (rq1_open in main_n and rq2_open in main_n and rq3_open in main_n and
        "those high-support winners split 20 for $N_6$ and 5 for $N_9$" in main_n and
        "91.3\\% of resamples" in main_n and "$0/9$" in main_n and
        "$1/90$ beat zero at point estimate; $0/90$ complete-useful" in main_n and
        "whether these contrasts require temporal alignment is tested next" in main_n and
        "We next ask whether useful probes can disagree about allocation." in main_n and
        "Maximum relative regret was $0.773\\%$" in main_n and
        "leave-one-participant/fold sensitivity was descriptive" in main_n and
        "no confirmatory, pretraining-specific, or external-validation claim" in main_n and
        "This establishes existence, not prevalence" in main_n and
        "five strict useful reversals among 19 all-useful pairs" in main_n and
        "macro $J$ negative in $7/8$ blocks; $35/40$ preference pairs agreed" in main_n)
    add("C04", res_ok,
        "clarity", "Results RQ1-RQ3",
        "Each results subsection leads with its finding; RQ1 emphasizes 20 N6 vs 5 N9 high-support winners while separating 91.3%, 0/9, and failed usefulness; RQ2 separates persistent energy from shift-induced alignment with external controls; RQ3 prioritizes N9/N6 disagreement, CIs, 0.773% regret, retrospective scope, and concise random/synthetic qualifications; transitions are explicit",
        "main.tex Results", "verified")

    # moved detail checks
    main_no_deriv = all(t not in main_text for t in [r"\operatorname{tr}", r"L_\lambda", r"M_\lambda", r"\mathcal E", r"\sigma_r^2"])
    supp_deriv = all(t in supp_text for t in [r"\operatorname{tr}\!\left(L_\lambda\Sigma_r L_\lambda^{\top}\right)",
                                             r"\|M_\lambda\|_F^2", r"estimated denominators produce ratios of quadratic forms",
                                             r"outcome-adaptive CV chooses $\hat\lambda(Y)$ from targets"]) and "AG}(2,3)" in supp_text
    moved_seeds = all(t not in main_text for t in ["20261222", "5001", "42,1024,3407", "AG(2,3)", "affine-plane"]) and \
        all(t in supp_text for t in ["20261222", "5001", "42,1024,3407", "AG}(2,3)"])
    moved_omit = all(t not in main_text for t in ["$0/48$", "$0/16$", "$1/16$", "$0/60$", "$0/20$"]) and \
        all(t in supp_text for t in ["$0/48$", "$0/16$", "$1/16$", "$0/60$", "$0/20$"])
    moved_dup = all(t not in main_text for t in ["eight trajectories", "duplicated pretrained-reused", "ranks $\\{64,128\\}$", "36 trajectories"]) and \
        all(t in supp_text for t in ["eight trajectories", "duplicated pretrained-reused", "36 trajectories"])
    moved_controls = all(t not in main_text for t in ["per-ROI replication", "top-$k$ subset results", "offset-removal changes $(G_a,G_b)$"]) and \
        all(t in supp_text for t in ["Per-ROI Regularization", "Top-\\texorpdfstring{$k$}{k} Predictable ROI Subset Diagnostics",
                                     "feature-offset removal changes"])
    add("C05", main_no_deriv and supp_deriv and moved_seeds and moved_omit and moved_dup and moved_controls and
        all(t in main_n for t in ["Null-target prediction energy is nonzero", "fixed designs, fixed reference variances, and a target-independent penalty",
                                  "unpenalized-intercept baseline term plus a penalty-dependent centered cross-map term",
                                  "Stronger shrinkage reduces the cross-map term but neither creates alignment nor removes the intercept contribution",
                                  "the identity fails plug-in when $V$ is estimated or CV is outcome-adaptive (Supplement~S4)"]),
        "clarity", "main Sec.3.4 and supplement S2/S4/S5/S7-S12",
        "Full fixed-reference null-energy derivation moved to Supplement S4 while main retains assumptions and takeaway; exact seeds, AG(2,3) mechanics, duplicate accounting, omission counts, and secondary control details are in the supplement",
        "main.tex; supplement.tex", "verified")

    # equations and signs ----------------------------------------------------
    r16a_curves = read_csv(P / "icme_r16a/FIG1_F1_ALLOC_CURVES.csv")
    z = float(next(r for r in r16a_curves if r["mode"] == "orig")["zero_nmse"])
    rng = np.random.default_rng(2301)
    Pv = rng.normal(size=120)
    Yv = rng.normal(size=120)
    eq_shift_lhs = float(np.mean([np.mean((Pv - np.roll(Yv, k)) ** 2) for k in range(120)]))
    eq_shift_rhs = float((Pv.mean() - Yv.mean()) ** 2 + Pv.var() + Yv.var())
    # regret formula sign/nonnegativity fixture: b prefers N_b*, a prefers different allocation
    nmse_b = {3: 1.03, 6: 0.98, 9: 1.01}
    Na, Nb = 3, 6
    reg = (nmse_b[Na] - nmse_b[Nb]) / nmse_b[Nb]
    add("M01", all(t in main_n for t in [
        "\\mathrm{NMSE}_p = \\frac{1}{64} \\sum_{r=1}^{64} \\frac{\\frac{1}{T}\\sum_{t=1}^{T}(Y_{p,t,r} - P_{p,t,r})^2}{V_{u,r}}",
        "denominator $n$, not $n-1$", "computed without evaluation targets",
        "The zero predictor $P\\equiv0$ need not have $\\mathrm{NMSE}=1$"]) and close(z, 0.9733608064056306, 1e-12) and
        "0.9734" in main_n,
        "mathematics", "Eq.(1); Sec.3.2",
        "Common-reference NMSE formula and ddof/leakage scope verified; zero-predictor NMSE 0.9734 matches source and differs from 1 as explained",
        "FIG1_F1_ALLOC_CURVES.csv; main Eq.(1)", f"zero_nmse={z:.10f}")
    add("M02", "Directional relative regret" in main_n and
        "\\frac{\\mathrm{NMSE}(b,N_a^*)-\\mathrm{NMSE}(b,N_b^*)}{\\mathrm{NMSE}(b,N_b^*)}" in main_n and
        "fractional penalty to readout $b$ from using $a$'s preferred allocation; it is zero when preferences agree" in main_n and
        reg > 0 and close(reg, (1.03 - 0.98) / 0.98, 1e-15),
        "mathematics", "Eq.(2); Sec.3.3",
        "Directional relative regret formula, sign, zero-at-agreement property, and plain-language interpretation verified",
        "main Eq.(2); sign fixture", f"regret_fixture={reg:.6f}")
    add("M03", abs(eq_shift_lhs - eq_shift_rhs) < 1e-12 and
        "\\mathbb{E}_k[\\mathrm{MSE}]=(\\bar{P}-\\bar{Y})^2+\\mathrm{Var}(P)+\\mathrm{Var}(Y)" in main_n and
        "$k\\in\\{9,\\dots,111\\}$ at $T=120$, 103 shifts" in main_n and len(range(9, 112)) == 103 and
        "residual correlation $|r|\\approx0.0003\\text{--}0.0012$" in main_n and
        "arises from changed alignment, not prediction energy" in main_n and
        "\\delta D=\\delta\\Delta G_{\\mathrm{CBraMod}}-\\delta\\Delta G_{\\mathrm{bandpower}}" in main_n and
        "shift-induced change" in main_n,
        "mathematics", "Eq.(3); Sec.3.4",
        "Full-shift MSE identity verified numerically; 103 restricted shifts and small residual correlation retained; shift-induced delta-D decomposed into alignment-driven terms",
        "main Eq.(3); independent cyclic-shift fixture", f"lhs={eq_shift_lhs:.9f}; rhs={eq_shift_rhs:.9f}")
    add("M04", "shrinkage raises" not in main_n.lower() and "shrinkage raises" not in supp_n.lower() and
        main_no_deriv and supp_deriv and
        "Null-target prediction energy is nonzero" in main_n and
        "fixed designs, fixed reference variances, and a target-independent penalty" in main_n and
        "unpenalized-intercept baseline term plus a penalty-dependent centered cross-map term" in main_n and
        "the identity fails plug-in when $V$ is estimated or CV is outcome-adaptive (Supplement~S4)" in main_n and
        "Null prediction energy is therefore generally nonzero and depends on the feature cross-map and penalty" in supp_n,
        "mathematics", "main Sec.3.4; supplement S4",
        "Conditional null-energy derivation and assumptions live in S4; main retains the scientific takeaway and no incorrect shrinkage claim",
        "main.tex; supplement.tex S4", "verified")

    # source claim checks ----------------------------------------------------
    r15b = read_csv(P / "icme_r15b/R15B_OFFSET_DECOMPOSITION.csv")
    row = next(r for r in r15b if r["rep"] == "F1" and r["arm_a"] == "A" and r["arm_b"] == "C_rho0.01")
    dec = [float(row[k]) for k in ("Gdiff_mean_energy", "Gdiff_temp_energy", "Gdiff_mean_align", "Gdiff_temp_align")]
    total = float(row["Gdiff_nmse"])
    dd_rows = read_csv(P / "icme_r16d/R16D_DELTA_D_DECOMPOSITION.csv")
    joint = [r for r in dd_rows if r["cond"] == "joint_historical"]
    jD = float(np.mean([float(r["delta_D"]) for r in joint]))
    jF = float(np.mean([float(r["delta_F1"]) for r in joint]))
    jC = float(np.mean([float(r["delta_C1"]) for r in joint]))
    share = -jC / jD
    jp = r16d["pooled_delta_D_3seed_participant_avg"]["joint_historical"]
    dir_D = sum(float(r["D_restricted"]) > float(r["D_orig"]) for r in dd_rows)
    dir_C = sum(float(r["delta_C1"]) < 0 for r in dd_rows)
    dir_F = sum(float(r["delta_F1"]) > 0 for r in dd_rows)
    dir_abs = sum(abs(float(r["F1_DeltaG_restricted"])) > abs(float(r["F1_DeltaG_orig"])) for r in dd_rows)
    r16cr = read_json(P / "icme_r16cr/R16CR_SUMMARY.json")
    anchors = r16cr["historical_r16c_anchors"]
    replay = read_json(P / "icme_r19b0/R19B1_GATE1_REPLAY.json")["per_run"]
    orig_abs = float(np.mean([float(r["r_abs_D0"]) for r in replay]))
    mean_ind = float(np.mean([float(r["r_mean_abs_Dk"]) for r in replay]))
    signed = float(np.mean([float(r["r_abs_mean_Dk"]) for r in replay]))
    att = 100 * (1 - mean_ind / orig_abs)
    cancel = 100 * (1 - signed / orig_abs)
    beyond = 100 * (1 - signed / mean_ind)
    add("M05", all(close(dec[i], v, 1e-12) for i, v in enumerate([0.0013786151006653078, 0.0037606415570830285,
        -4.359327996500338e-05, -0.000763705224030064])) and close(sum(dec), total, 1e-12) and
        all(t in main_n for t in ["$\\Delta G=+0.00433$", "positive prediction-energy terms and small negative alignment terms", "Fig.~\\ref{fig:temporal}A"]) and
        all(t in main_n for t in ["$+0.00138$", "$+0.00376$", "$-0.00004$", "$-0.00076$"]) and
        close(anchors["orig_k0"]["D_F1_C1_AC"], 0.008402688312834092, 1e-15) and
        close(anchors["full_circ"]["D_F1_C1_AC"], 0.009971244317256676, 1e-15) and
        close(anchors["restricted_9_111"]["D_F1_C1_AC"], 0.010048742811503943, 1e-15) and
        all(t in main_n for t in ["$+0.00840$ to $+0.00997$", "$+0.01005$", "$D$ rose in $6/6$"]) and
        dir_D == 6 and dir_C == 6 and dir_F == 4 and dir_abs == 4 and
        close(jD, 0.0014023672010418512, 1e-15) and close(jF, 0.00015397653447047512, 1e-15) and
        close(jC, -0.0012483906665713756, 1e-15) and close(share, 0.8902024132081221, 1e-12) and
        all(t in main_n for t in ["$\\delta D=+0.001402$ (95\\% CI $[-0.000371,+0.003176]$)",
            "$\\delta\\Delta G_{\\mathrm{CBraMod}}=+0.000154$ ($[-0.000282,+0.000590]$)",
            "$\\delta\\Delta G_{\\mathrm{bandpower}}=-0.001248$ ($[-0.002820,+0.000323]$)",
            "CIs crossing zero", "descriptively, band-power changes accounted for $89.0\\%$", "not causal evidence of stronger CBraMod alignment"]) and
        close(orig_abs, 0.004668, 5e-6) and close(mean_ind, 0.000943, 5e-6) and close(signed, 0.000050, 5e-6) and
        close(att, 79.8, 0.06) and close(cancel, 98.9, 0.06) and close(beyond, 94.7, 0.06) and
        all(t in main_n for t in ["$0.004668$", "$0.000943$", "$0.000050$", "$79.8\\%$ attenuation",
            "$98.9\\%$ below original", "$94.7\\%$ below the individual-shift mean", "|r|\\approx0.0003\\text{--}0.0012"]),
        "claims", "RQ2; Fig.3; Table 2",
        "RQ2 energy/alignment decomposition, shift persistence, joint three-seed delta estimates/CIs, 89.0% descriptive share, directional counts, and Pearson attenuation/cancellation match R15B/R16D/R16CR/R19B0 sources",
        "R15B; R16D; R16CR; R19B0", f"share={100*share:.3f}%; dir={dir_D},{dir_C},{dir_F},{dir_abs}")

    r20s = read_json(P / "icme_r20c/R20C_DS007216_SUMMARY.json")
    per = read_csv(P / "icme_r20c/R20C_DS007216_PER_SEED.csv")
    prefs = {k: sum(1 for r in per if r["pref"] == k) for k in ("N3", "N6", "N9")}
    support = {int(r["seed"]): (r["pref"], float(r["boot_pref_rate_" + r["pref"]])) for r in per}
    ge95 = {k: sum(1 for p, s in support.values() if p == k and s >= 0.95) for k in ("N3", "N6", "N9")}
    below = [support[s][1] for s in support if support[s][0] == "N6" and support[s][1] < 0.95]
    n3_range = max(float(r["nmse_N3"]) for r in per) - min(float(r["nmse_N3"]) for r in per)
    dc = {r["design"]: r for r in r16cr["design_comparison"]}
    def count_n9(designs):
        tot = 0
        for d in designs:
            ss = dc[d]["prefs"]
            tup = re.findall(r"': '([^']+)'", ss) or re.findall(r"'([N369]/[N369](?:/[N369])?)'", ss)
            tot += sum(1 for t in tup if t.split("/")[0].strip() == "N9")
        return tot
    n9_nested = count_n9(["cv_only_R16CS", "alloc_only_historical_R16CR", "joint_historical_R16CR"])
    add("M06", close(r20s["historical_comparison"]["historical_conditional_bootstrap_N9_preference_stability"], 0.9128, 1e-12) and
        "91.3\\% of resamples" in main_n and "Adaptive CV chose $N_9$, matched-df $N_3$, and CV-1SE $N_6$" in main_n and
        "$1/90$ beat zero at point estimate; $0/90$ complete-useful" in main_n and
        "opposite sign to expectation ($+0.004487$), so directional replication failed (Supplement~S1)" in main_n and
        n9_nested == 0 and "$0/9$" in main_n and
        close(dc["original_R9B_20261222"]["D_mean"], 0.008402688312834092, 1e-15) and
        close(dc["alloc_only_historical_R16CR"]["D_mean"], 0.00016821974130751754, 1e-15) and
        close(dc["joint_historical_R16CR"]["D_mean"], 0.0015371952135907346, 1e-15) and
        close(r16cr["primary_summary"]["joint_historical"]["D_F1_C1_AC_3seed_avg"]["p_t"], 0.16191534137389274, 1e-15) and
        all(t in main_n for t in ["$+0.0084$ to $+0.0002$ or $+0.0015$", "$p_t=.162$"]) and
        len(per) == 30 and prefs == {"N3": 0, "N6": 25, "N9": 5} and
        ge95 == {"N3": 0, "N6": 20, "N9": 5} and sum(ge95.values()) == 25 and
        len(below) == 5 and close(min(below) * 100, 77.5, 0.1) and close(max(below) * 100, 92.7, 0.1) and
        n3_range == 0.0 and
        all(t in main_n for t in ["$N_3/N_6/N_9=0/25/5$", "split 20 for $N_6$ and 5 for $N_9$",
            "support $77.5\\%$--$92.7\\%$", "$N_3$ was invariant across seeds (ranges $0.0$)", "retrospective 95\\%"]),
        "claims", "RQ1; Fig.2; supplement S3/S11",
        "RQ1 historical 91.3%, readout disagreement, failed usefulness, 0/9, D reductions, and 30-seed conflict (20 N6/5 N9 above retrospective 95%; five below 77.5-92.7%; N3 invariant) match R20C/R16CR/R16D sources",
        "R20C summary/per-seed; R16CR; R16D ledger", f"prefs={prefs}; ge95={ge95}; n9_nested={n9_nested}; below={min(below)*100:.2f}-{max(below)*100:.2f}")

    # external controls and Table 2
    def r13b(name):
        return json.loads(git_show(f"pilot/transfer/icme_r13b/results/{name}", "47f8bbe467dbe1e321363976159354eef9cc1f6d"))
    b270 = r13b("ds003768_B270_summary.json")
    b180 = r13b("ds003768_B180_summary.json")
    ds725 = r13b("ds002725_B360_summary.json")
    prim = b270["primary_contrast_D_A_minus_C_F1_vs_C1"]
    ctrl = b270["controls_summary"]
    ctrl_means = {k: v["D_A_minus_C_F1_vs_C1"]["mean"] for k, v in ctrl.items()}
    exceed = sum(v > prim["mean"] for v in ctrl_means.values())
    table2_rows = {
        "Primary ($B=270$)": (prim["mean"], prim["t_ci95_low"], prim["t_ci95_high"], prim["t_p_two_sided"], prim["signflip_p_two_sided"], prim["n_eval"]),
        "$B=180$ sensitivity": (b180["primary_contrast_D_A_minus_C_F1_vs_C1"]["mean"], b180["primary_contrast_D_A_minus_C_F1_vs_C1"]["t_ci95_low"], b180["primary_contrast_D_A_minus_C_F1_vs_C1"]["t_ci95_high"], b180["primary_contrast_D_A_minus_C_F1_vs_C1"]["t_p_two_sided"], b180["primary_contrast_D_A_minus_C_F1_vs_C1"]["signflip_p_two_sided"], b180["primary_contrast_D_A_minus_C_F1_vs_C1"]["n_eval"]),
    }
    t2_ok = (close(table2_rows["Primary ($B=270$)"][0], 0.001711016351068827, 1e-12) and
             close(table2_rows["$B=180$ sensitivity"][0], -0.0006068296914655038, 1e-12) and
             exceed == 4 and ds725.get("min_attainable_exact_signflip_p") == 0.0625 and
             all(t in main_n for t in ["$+.00171$", "$[+.00030,+.00312]$", "$.022/.015$", "9/12",
                                      "$-.00061$", "$[-.00261,+.00139]$", "$.518/.608$", "6/12",
                                      "$+.00317$", "$[+.00167,+.00467]$", "$.0007/.0010$", "11/12"]) and
             all(t in main_n for t in ["reproduced positive $D=+0.001711$", "unanimous $N_3$ preference",
                                      "negative CBraMod $R^2$", "failed the zero-baseline/CI gate",
                                      "Four of five negative controls exceeded the primary analysis",
                                      "overlapping $B=180$ sensitivity was null ($D=-0.000607$)",
                                      "minimum $p_{\\mathrm{sf}}=0.0625$ and no useful disagreement"]))
    add("M07", t2_ok,
        "claims", "RQ2 external controls; Table 2",
        "ds003768 B270/B180, four-of-five negative-control exceedance, ds002725 B360 minimum p_sf, and all Table 2 entries match R13B source JSONs",
        "R13B B270/B180 and ds002725 summaries (git object 47f8bbe)", f"exceed={exceed}/5; min_p={ds725.get('min_attainable_exact_signflip_p')}")

    # RQ3 pair evidence
    p6b1 = read_csv(P / "icme_r20c/R20C_P6B1_PAIR_AUDIT.csv")
    focus = [r for r in p6b1 if r["focus_A_vs_C_B1440"] == "True"]
    d69 = {r["variant"]: float(r["Delta69_mean"]) for r in focus}
    d69ci = {r["variant"]: (float(r["Delta69_ci95_t_low"]), float(r["Delta69_ci95_t_high"])) for r in focus}
    g39all = [float(r["G39_x_mean"]) for r in focus] + [float(r["G39_y_mean"]) for r in focus]
    npos_g39 = sum(float(r["G39_x_mean"]) > 0 and float(r["G39_y_mean"]) > 0 for r in focus)
    d39sig = sum(float(r["Delta39_ci95_t_low"]) > 0 for r in focus)
    maxreg = max(float(r["max_rel_regret_global"]) for r in p6b1)
    focus_boot = [float(r["boot_disagreement_rate"]) for r in focus]
    five = read_csv(P / "icme_r20c/R20C_P6C_FIVE_USEFUL_REVERSALS.csv")
    cpairs = read_csv(P / "icme_r20c/R20C_P6C_PAIR_AUDIT.csv")
    macro = read_csv(P / "icme_r20c/R20C_P6C_MACRO_COMPARISONS.csv")
    endpoints = read_csv(P / "icme_r20c/R20C_P6C_ENDPOINT_COMPARISONS.csv")
    allus = sum(r["all_alloc_useful_pair"] == "True" for r in cpairs)
    strict = sum(r["strict_reversal"] == "True" for r in cpairs)
    use_strict = sum(r["useful_strict_reversal"] == "True" for r in cpairs)
    five_reg = [float(r["max_rel_regret_global"]) for r in five]
    Js = [float(r["J_macro_mean"]) for r in macro]
    neg_blocks = sum(j < 0 for j in Js)
    disagree = [r for r in endpoints if r["pref_pretrained"] != r["pref_random"]]
    agree = len(endpoints) - len(disagree)
    add("M08", len(focus) == 4 and len(p6b1) == 8 and
        close(d69["F1_ordered"], 0.003468327895474299, 5e-5) and close(d69["F2_ordered"], 0.007818565519770523, 5e-5) and
        close(d69["F1_bridge26"], 0.007289903270272273, 5e-5) and close(d69["F2_bridge26"], 0.006708960297971707, 5e-5) and
        d69ci["F1_ordered"][0] < 0 < d69ci["F1_ordered"][1] and d69ci["F2_ordered"][0] < 0 < d69ci["F2_ordered"][1] and
        d69ci["F1_bridge26"][0] > 0 and d69ci["F2_bridge26"][0] > 0 and
        npos_g39 == 4 and len(g39all) == 8 and d39sig == 3 and close(maxreg * 100, 0.773, 0.001) and
        close(min(focus_boot), 0.6566, 0.001) and close(max(focus_boot), 0.8741, 0.001) and
        all(t in main_n for t in ["$241/556$ useful conditions ($228/540$ unique", "Four focus comparisons at $B=1440$ were discovery-only",
            "Both probes passed the gate at all three allocations in every focus pair", "Adaptive CV preferred $N_9$ and matched-df preferred $N_6$",
            "Ordered $G_{69}$ interactions ($+0.0035$, $+0.0078$) had CIs crossing zero",
            "bridge26 interactions ($+0.0073$, $+0.0067$) had positive CIs",
            "all four focus means positive, with three CIs excluding zero", "Maximum relative regret was $0.773\\%$",
            "leave-one-participant/fold sensitivity was descriptive", "no confirmatory, pretraining-specific, or external-validation claim"]) and
        len(cpairs) == 24 and allus == 19 and strict == 9 and use_strict == 5 and len(five) == 5 and
        close(max(five_reg) * 100, 0.553, 0.001) and all(r["budget"] == "720" and r["arm_x"] == "A" and r["arm_y"] == "C" for r in five) and
        all(t in main_n for t in ["five strict useful reversals among 19 all-useful pairs",
            "all Adaptive CV versus matched-df with $N_9$ versus $N_3$ preferences", "maximum regret $0.553\\%$",
            "not comparable to three-allocation evidence"]) and
        len(macro) == 8 and len(endpoints) == 40 and neg_blocks == 7 and agree == 35 and
        all(r["arm"] == "A" and r["budget"] == "720" for r in disagree) and
        all(t in main_n for t in ["macro $J$ negative in $7/8$ blocks; $35/40$ preference pairs agreed",
                                  "random seeds were initialization controls, not participants"]),
        "claims", "RQ3; Fig.4; supplement S12/S14",
        "RQ3 discovery denominators, useful N9/N6 disagreement, primary G69/G39 CIs, 0.773% regret, two-endpoint 5/19 reversals, 0.553% regret, macro-control 7/8 and 35/40 counts match R20C sources",
        "R20C pair/macro/endpoint CSVs", f"d69={d69}; maxreg={maxreg*100:.3f}%; macroJneg={neg_blocks}/8; agree={agree}/40")

    syn = read_csv(P / "icme_r16a/FIG3_SYNTHETIC_REVERSALS_REGRET.csv")
    syn_max = max(max(float(r["rel_min_ab_orig"]), float(r["rel_min_ba_orig"])) for r in syn)
    classes = [r["mechanism_class"] for r in syn]
    add("M09", len(syn) == 6 and 2 * 10 * 6 == 120 and
        classes.count("feature_offset_dependent") == 2 and classes.count("temporal_persistence") == 4 and
        close(syn_max * 100, 5.75, 0.01) and
        all(r["rep"] == "F1" for r in syn) and
        all(t in main_n for t in ["Six of 120 candidate pairs were stringent useful reversals across three teacher--SNR settings",
            "all CBraMod-based with shared mappings and correlated residuals",
            "two depended on feature offsets and four persisted after removal", "maximum regret $5.75\\%$",
            "establishes existence, not prevalence", "Supplement~S5 and S7--S9"]),
        "claims", "RQ3 synthetic; Fig.4B-C; supplement S5",
        "Synthetic 120-candidate/6-reversal counts, 3 settings, CBraMod/shared/correlated scope, 2 offset-dependent/4 persistent, 5.75% regret, and existence-only qualification match R16A source and supplement controls",
        "FIG3_SYNTHETIC_REVERSALS_REGRET.csv; supplement S5/S7-S9", f"maxRegret={syn_max*100:.2f}%")

    # supplement historical G sentence
    r12e = read_csv(P / "icme_r12/R12E_REAL_G_ALL_REPS.csv")
    g_ad = float(next(r for r in r12e if r["representation"] == "F1" and r["arm"] == "A_tuned_ridge")["G_nmse_mean"])
    g_md = float(next(r for r in r12e if r["representation"] == "F1" and r["arm"] == "fixed_df_0.01")["G_nmse_mean"])
    r16a_pair = read_csv(P / "icme_r16a/R16A_F1_EXCESS_AND_PAIRWISE_CONTRASTS.csv")
    g_se = float(next(r for r in r16a_pair if r["readout"] == "CV_1SE" and r["objective"] == "absolute" and r["contrast"] == "N3-N9")["mean"])
    add("M10", close(g_ad, 0.00219, 5e-6) and close(g_md, -0.00215, 5e-6) and close(g_se, -0.00172, 5e-6) and
        all(t in supp_n for t in ["Adaptive CV chose $N_9$ ($G_{39}=+0.00219$)", "matched-df chose $N_3$ ($G_{39}=-0.00215$)",
                                  "CV-1SE chose $N_6$ ($G_{39}=-0.00172$)"]),
        "claims", "supplement S3",
        "Supplement preserves historical readout-specific endpoint gaps moved out of main (Adaptive +0.00219, matched-df -0.00215, CV-1SE -0.00172)",
        "R12E; R16A pairwise", f"values={g_ad:.6f},{g_md:.6f},{g_se:.6f}")

    # citations and cross-references ----------------------------------------
    cited, noc = set(), set()
    for m in re.finditer(r"\\cite\{([^}]+)\}", main_text):
        cited |= {x.strip() for x in m.group(1).split(",")}
    for m in re.finditer(r"\\nocite\{([^}]+)\}", main_text):
        noc |= {x.strip() for x in m.group(1).split(",")}
    bib_keys = [m.group(1) for m in re.finditer(r"@\w+\{([^,]+),", bib_text)]
    bib_ok = len(bib_keys) == len(set(bib_keys)) == 15 and (cited | noc) == set(bib_keys)
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", bib_text, re.S):
        body = m.group(3)
        bib_ok &= all(req in body for req in ("title={", "author={", "year={")) and ("journal={" in body or "booktitle={" in body)
    add("R01", bib_ok and len(cited) == 15 and "[15]" in main_pdf_n and "[1]" in main_pdf_n and
        "[1]-[15]" not in main_n,
        "citations", "main references",
        "All 15 bibliography entries are cited, unique, complete, and rendered as [1]-[15] with no uncited or undefined entries",
        "references.bib; main.pdf", f"cited={len(cited)}; nocite={len(noc)}")

    supp_sections = re.findall(r"\\section\{([^}]*)\}", supp_text)
    supp_labels = set(re.findall(r"\\label\{([^}]*)\}", supp_text))
    supp_refs = set(re.findall(r"\\ref\{([^}]*)\}", supp_text))
    main_labels = set(re.findall(r"\\label\{([^}]*)\}", main_text))
    main_refs = set(re.findall(r"\\ref\{([^}]*)\}", main_text))
    supp_tables = re.findall(r"\\label\{(tab:[^}]*)\}", supp_text)
    refs_ok = (len(supp_sections) == 13 and len(supp_tables) == 17 and
        supp_refs.issubset(supp_labels) and main_refs.issubset(main_labels) and
        "??" not in main_pdf_text and "??" not in supp_pdf_text and
        all(f"Table S{i}:" in supp_pdf_text for i in range(1, 18)) and
        all(t in main_n for t in ["Supplement~S1", "Supplement~S2", "Supplement~S2--S3", "Supplement~S4",
            "Supplement~S5 and S7--S9", "Supplement~S10--S11", "Supplement~S12", "Supplement Table~S2",
            "Supplement Table~S5", "Supplement Table~S12", "Supplement Table~S14", "Table~S17",
            "(Supplement~S5 and S7--S9)"]) and
        "Supplement~S12 and S17" not in main_n and "Supplement Tables~S12 and S17" not in main_n and
        "Supplement~S12 and Table~S17" in main_n and
        "Table S12" in supp_pdf_text and "Table S14" in supp_pdf_text and "Table S17" in supp_pdf_text)
    add("R02", refs_ok,
        "supplement-refs", "main S-refs; supplement labels/tables",
        "All main and supplement cross-references resolve; S1-S17 tables and S1-S13 sections present; main S-refs map to intended supplement sections and tables, including new sensitivity and historical-gap pointers",
        "main.tex; supplement.tex; PDF text", f"sections={len(supp_sections)}; tables={len(supp_tables)}; refs={len(supp_refs)}")

    # build, template, layout, preservation --------------------------------
    fig_files = sorted(PAPER.glob("figures/fig*"))
    diff_figs = run(["git", "diff", "--name-only", HEAD, "--", "paper/icme2027/figures",
                     "paper/icme2027/render_r21b_figures.py", "paper/icme2027/R21C_VISUAL_REVIEW_SHEET.png",
                     "pilot/transfer/icme_r21c/R21C_FIGURE_DATA.json"], cwd=WT).stdout.strip()
    fig1 = sha(PAPER / "figures/fig1_mechanism.pdf")
    add("L01", diff_figs == "" and title_new == title_old and
        fig1 == "1408a2448b8d87f6370212239e61e82aba85536476ecfe929443a81e762795f1",
        "preservation", "title; figure assets; renderer",
        "Title and all figure assets/renderer are unchanged from R22/HEAD; Fig.1 remains byte-identical",
        "git diff HEAD; SHA-256", f"fig1={fig1[:16]}...; diff='{diff_figs}'")

    # clean workspace build with official template class
    build_ok, build_detail = True, {}
    with tempfile.TemporaryDirectory(prefix="r23a_verify_") as td:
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
                build_detail = {"fail": cmd, "err": r.stdout[-400:]}
                break
        if build_ok:
            issues = []
            for n in ("main.log", "supplement.log"):
                txt = (tdp / n).read_text(errors="replace")
                for ln in txt.splitlines():
                    if re.search(r"Overfull|Undefined control|LaTeX Error|^\s*!|undefined citations|Citation .* undefined|Rerun to get", ln):
                        issues.append((n, ln))
            mp = int(re.search(r"Pages:\s+(\d+)", run(["pdfinfo", str(tdp / "main.pdf")]).stdout).group(1))
            sp = int(re.search(r"Pages:\s+(\d+)", run(["pdfinfo", str(tdp / "supplement.pdf")]).stdout).group(1))
            mt = nws(run(["pdftotext", str(tdp / "main.pdf"), "-"]).stdout)
            st = nws(run(["pdftotext", str(tdp / "supplement.pdf"), "-"]).stdout)
            blog = (tdp / "main.blg").read_text(errors="replace")
            bib_warn = [ln for ln in blog.splitlines() if re.search(r"Warning|error|Error", ln)]
            build_ok = (mp == 6 and sp == 9 and not issues and not bib_warn and mt == main_pdf_n and st == supp_pdf_n)
            build_detail = {"main_pages": mp, "supp_pages": sp, "issues": issues[:5],
                            "bib_warnings": bib_warn[:5], "main_text_matches": mt == main_pdf_n,
                            "supp_text_matches": st == supp_pdf_n}
    add("L02", build_ok, "build", "clean build from workspace sources",
        "Clean official-template build yields main 6 pages and supplement 9 pages with zero warnings/overfull/undefined citations and text matching delivered PDFs",
        "pdflatex/bibtex clean build", build_detail)

    # delivered PDFs and official rules
    pdf_ok, pdf_detail = True, {}
    code_re = re.compile(r"\bR[0-9]{2}[A-Z0-9-]*\b|P6[-_][BCD]|/panfs/|codex/|0oJimmyo0|jiangm5|accrepfs")
    for label, path, maxp in (("main", MAIN_PDF, 6), ("supp", SUPP_PDF, 9)):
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
              not code_hits and len(nums) > 300 and "Anonymous submission" in text and
              "Author names and affiliations withheld for review" in text)
        pdf_ok &= ok
        pdf_detail[label] = {"pages": pages, "size": size, "fonts_embedded": embed_ok,
                             "raster_images": len(imgs), "line_numbers": len(nums),
                             "code_hits": code_hits}
    class_ok = (r"\documentclass[10pt,doubleanonymous]{ieeeconf}" in main_text and
        r"\documentclass[10pt,doubleanonymous]{ieeeconf}" in supp_text and
        not any(t in main_text.lower() + supp_text.lower() for t in
                ["\\usepackage{geometry}", "\\vspace", "\\linespread", "\\baselinestretch",
                 "\\pagestyle", "\\thispagestyle", "\\resizebox"]) and
        all(pkg in main_text for pkg in ["amsmath", "amssymb", "graphicx", "booktabs", "array"]) and
        r"\section*{Generative AI Use Disclosure}" in main_text)
    with zipfile.ZipFile(TEMPLATE) as zf:
        official_cls = zf.read("ieeeconf.cls")
        official_bst = zf.read("IEEEtran.bst")
        official_tran = zf.read("IEEEtran.cls")
    template_ok = ((not (PAPER / "ieeeconf.cls").exists() or (PAPER / "ieeeconf.cls").read_bytes() == official_cls) and
                   (PAPER / "IEEEtran.cls").read_bytes() == official_tran and
                   (PAPER / "IEEEtran.bst").read_bytes() == official_bst)
    p5 = nws(run(["pdftotext", "-f", "5", "-l", "5", str(MAIN_PDF), "-"]).stdout)
    p6 = nws(run(["pdftotext", "-f", "6", "-l", "6", str(MAIN_PDF), "-"]).stdout)
    layout_ok = ("Discussion and Conclusion" in p5 and "Limitations." in p5 and "scanner cost." in p5 and
                 "Discussion and Conclusion" not in p6 and "Limitations." not in p6 and
                 "scanner cost." not in p6 and "Fig. 4:" in p6 and
                 "Generative AI Use Disclosure" in p6 and "References" in p6)
    add("L03", pdf_ok and class_ok and template_ok and layout_ok and
        pdf_detail["main"]["pages"] == 6 and pdf_detail["supp"]["pages"] == 9,
        "official-rules", "delivered PDFs; pages 5-6; template",
        "PDFs are US Letter, 6/9 pages, embedded fonts, zero Type3/raster, anonymous with line numbers; official template unmodified; Discussion/Limitations complete on page 5 and page 6 holds Fig.4/disclosure/references",
        "pdfinfo/pdffonts/pdfimages/pdftotext; template zip", pdf_detail)

    # ZIP parity and independent rebuild
    zip_ok, zip_detail = ZIP.exists(), {}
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
            with tempfile.TemporaryDirectory(prefix="r23a_zip_") as td:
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
                    zip_ok = zip_ok and zp1 == 6 and zp2 == 9 and not issues and zm == main_pdf_n and zs == supp_pdf_n
                    zip_detail = {"main_pages": zp1, "supp_pages": zp2, "issues": issues[:3],
                                  "main_text_matches": zm == main_pdf_n, "supp_text_matches": zs == supp_pdf_n}
    add("L04", zip_ok, "delivery", "overleaf_icme2027_r23a.zip",
        "Overleaf ZIP matches current sources and official extracted template; independently unzipped and clean-compiled to matching main 6-page and supplement 9-page PDFs",
        "ZIP manifest + clean unzip build", zip_detail)

    legacy_diff = run(["git", "diff", "--", "paper/icme2027/render_r19a_figures.py"], cwd=WT).stdout
    add("L05", "D^{{(r)}}" in legacy_diff and "0.0006" in legacy_diff,
        "preservation", "legacy renderer", "Pre-existing legacy render_r19a_figures.py user edits remain preserved unstaged",
        "git diff render_r19a_figures.py", "preserved")

    # clarity before/after metrics for audit
    def metric(txt):
        words = len(txt.split())
        abs_w, _ = abs_words(txt)
        internal = len(re.findall(r"\b(?:F_?[12]|C_?[12]|R_?[12]|A-C_\{?\\mathrm\{df\}\}?|C_\{\\mathrm\{df\}\}|Arm-[AH]|P6[-_][BCD])\b", txt))
        seeds = len(re.findall(r"20261222|5001|42,1024,3407", txt))
        ag = txt.count("AG(2,3)") + txt.count("AG}(2,3)")
        omit = len(re.findall(r"\$0/(?:48|16|60|20)\$|\$1/16\$", txt))
        eqs = len(re.findall(r"\\begin\{equation\}", txt))
        return {"words": words, "abstract_words": abs_w, "internal_identifiers": internal,
                "seed_tokens": seeds, "ag23": ag, "omission_count_tokens": omit, "equations": eqs}
    mb, ma = metric(old_main), metric(main_text)
    assert isinstance(mb, dict) and isinstance(ma, dict)
    n_fail = sum(c["status"] != "PASS" for c in checks)
    with (HERE / "R23A_CLAIM_EVIDENCE_LEDGER.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["claim_id", "section", "manuscript_location", "claim_text",
                                           "source_artifact", "verified_value", "status"])
        w.writeheader()
        w.writerows(ledger)
    receipt = {
        "schema": "icme-r23a-independent-verification-v1",
        "stage": "ICME-R23A",
        "status": "PASS" if n_fail == 0 else "FAIL",
        "n_checks": len(checks), "n_pass": len(checks) - n_fail, "n_fail": n_fail,
        "checks": checks,
        "clarity_metrics": {"before_R22": mb, "after_R23A": ma},
        "math_fixtures": {"eq_shift_abs_diff": abs(eq_shift_lhs - eq_shift_rhs),
                          "regret_fixture": reg, "zero_nmse": z,
                          "joint_share": share, "directional_counts": [dir_D, dir_C, dir_F, dir_abs]},
        "build": build_detail, "zip_build": zip_detail, "pdf": pdf_detail,
        "artifact_hashes_sha256": {
            "main.tex": sha(MAIN_TEX), "supplement.tex": sha(SUPP_TEX), "references.bib": sha(REF_BIB),
            "main_anonymous_icme2027.pdf": sha(MAIN_PDF), "supplement_anonymous_icme2027.pdf": sha(SUPP_PDF),
            "overleaf_icme2027_r23a.zip": sha(ZIP) if ZIP.exists() else None,
            "fig1_mechanism.pdf": fig1,
        },
        "notes": ["R23A verifies the central-question narrative, first-use definitions, simplified framework, moved derivation/details, RQ1-RQ3 claim values against R22/frozen source evidence, supplement historical gaps, title/figure freeze, official template, clean 6/9 builds, and R23A ZIP parity."],
    }
    (HERE / "R23A_INDEPENDENT_VERIFICATION.json").write_text(json.dumps(receipt, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(f"RESULT: {len(checks)-n_fail}/{len(checks)} PASS, {n_fail} FAIL")
    for c in checks:
        if c["status"] != "PASS":
            print(" FAIL", c["id"], c["detail"])
    print("CLARITY", mb, "->", ma)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
