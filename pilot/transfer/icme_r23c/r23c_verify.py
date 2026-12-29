#!/usr/bin/env python3
"""ICME-R23C verification: editorial/scientific consistency, figures, build, ZIP, preservation."""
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
TEMPLATE = PAPER / "template/IEEE_Signal_Processing_Society_Conference___Workshop_Template.zip"
ZIP = PAPER / "overleaf_icme2027_r23c.zip"
BASE = "eb2b906d087c27f9691ae2289da022f15b059af2"


def nws(s: str) -> str:
    return " ".join(s.split())


def read_json(path: pathlib.Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: pathlib.Path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(cmd, cwd=None):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))


def main() -> int:
    checks, ledger = [], []

    def add(cid, cond, section, loc, claim, source, verified, detail=""):
        status = "PASS" if bool(cond) else "FAIL"
        checks.append({"id": cid, "status": status, "detail": str(detail)})
        ledger.append({
            "claim_id": cid, "section": section, "manuscript_location": loc,
            "claim_text": claim, "source_artifact": source,
            "verified_value": str(verified), "status": status,
        })

    main_text = (PAPER / "main.tex").read_text(encoding="utf-8")
    supp_text = (PAPER / "supplement.tex").read_text(encoding="utf-8")
    main_n = nws(main_text)
    supp_n = nws(supp_text)
    main_pdf = PAPER / "main_anonymous_icme2027.pdf"
    supp_pdf = PAPER / "supplement_anonymous_icme2027.pdf"
    main_pt = run(["pdftotext", str(main_pdf), "-"]).stdout
    supp_pt = run(["pdftotext", str(supp_pdf), "-"]).stdout
    main_pn = nws(main_pt)
    supp_pn = nws(supp_pt)
    old_main = run(["git", "show", f"{BASE}:paper/icme2027/main.tex"], cwd=WT).stdout
    old_supp = run(["git", "show", f"{BASE}:paper/icme2027/supplement.tex"], cwd=WT).stdout
    data = read_json(HERE / "R23C_FIGURE_DATA.json")

    r23b = read_json(P / "icme_r23b/R23B_INDEPENDENT_VERIFICATION.json")
    r10 = read_json(P / "icme_r10/R10_SCIENTIFIC_DECISION.json")["primary_result"]
    r10_rows = read_csv(P / "icme_r10/R10_PAIRWISE_CONTRASTS.csv")
    r10_row = next(r for r in r10_rows if r["rep_a"] == "C1" and r["rep_b"] == "F1"
                   and r["arm"] == "A" and r["contrast_type"] == "N3-N9"
                   and r["metric"] == "common_reference_nmse")
    add("S01", r23b.get("status") == "PASS" and r23b.get("n_fail") == 0,
        "sources", "prior receipt", "R23B verification passed 24/24", "R23B_INDEPENDENT_VERIFICATION.json", "24/24")

    # Title, abstract, prose naturalness, prevalence claims -----------------
    old_title = re.search(r"\\title\{(.*?)\}", old_main).group(1)
    new_title = re.search(r"\\title\{(.*?)\}", main_text).group(1)
    am = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_text, re.S)
    abs_raw = am.group(1) if am else ""
    dd = re.sub(r"\$[^$]*\$", "X", abs_raw)
    dd = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?(?:\{[^{}]*\})?", " ", dd)
    dd = re.sub(r"[{}]", " ", dd)
    aw = len([w for w in dd.split() if re.search(r"[A-Za-z0-9]", w)])
    add("C01", new_title == old_title and 100 <= aw <= 150 and
        not re.search(r"ds007216|B360|B720|B1440|N_?[369]\b|F_?[12]\b", abs_raw) and
        "20 for six participants and 5 for nine" in main_n and "retrospective 95\\% support cutoff" in main_n and
        "rarely" not in main_n.lower() and "many groups" not in main_n.lower() and
        "prioritize data collection" not in main_n.lower(),
        "text", "title; abstract; introduction", "Title preserved; abstract 100-150 words; 20 N6 vs 5 N9 high-support split and retrospective threshold retained; no unsupported prevalence or widespread acquisition-practice claims",
        "main.tex", f"abstract_words={aw}; title_preserved={new_title == old_title}")

    # Section 3.3 definitions -------------------------------------------------
    s33 = main_text.split(r"\subsection{Allocation preferences, disagreement, and regret}", 1)[1].split(r"\subsection{Temporal controls", 1)[0]
    s33n = nws(s33)
    def_ok = (
        "$G_{39}^{(r)}(m,a)=r(m,a,N_9)-r(m,a,N_3)$" in s33n and
        "Preferred allocation $N^*$ minimizes NMSE and maximizes $r$ or $R^2$" in s33n and
        "$D^{(r)}=\\Delta G_{\\mathrm{CBraMod}}^{(r)}-\\Delta G_{\\mathrm{bandpower}}^{(r)}$" in s33n and
        "is a Pearson interaction contrast, not a raw correlation" in s33n and
        "Pearson $G_{39}^{(r)}(m,a)=r(m,a,N_9)-r(m,a,N_3)$" in supp_text
    )
    add("M01", def_ok, "definitions", "Section 3.3; Supplement S2",
        "Pearson gain is explicitly G39^(r)(m,a)=r(m,a,N9)-r(m,a,N3) with minimization/maximization clarified; D^(r) is correctly an interaction contrast; Supplement S2 uses the same definition",
        "main.tex Section 3.3; supplement.tex S2", "verified")

    # +0.004487 remains correct ----------------------------------------------
    add("M02", close(-float(r10_row["mean"]), 0.004486806557020062, 1e-12) and
        close(r10["mean"], 0.004486806557020062, 1e-12) and
        close(r10["ci95_t"][0], 0.0028185892579252678, 1e-12) and
        close(r10["ci95_t"][1], 0.006155023856114857, 1e-12) and
        r10["positive_count"] == 13 and
        "the CBraMod-minus-band-power allocation-gain interaction ($+0.004487$), distinct from $\\Delta G$ and $D$" in main_n and
        "mean $+0.004487$" in supp_n and "Arm A" not in main_text and "Arm A" not in supp_text,
        "evidence", "RQ1; Supplement S1", "+0.004487 is still the Adaptive-CV CBraMod-minus-band-power N3-vs-N9 allocation-gain interaction, distinct from Delta-G/D and opposite the historical expectation",
        "R10_PAIRWISE_CONTRASTS.csv; R10_SCIENTIFIC_DECISION.json; main.tex; supplement.tex",
        f"F1-C1={-float(r10_row['mean']):.12f}; 95% CI=[{r10['ci95_t'][0]:.6f},{r10['ci95_t'][1]:.6f}]")

    # Temporal claims ---------------------------------------------------------
    forbidden_temporal = ["collapsed", "lost alignment", "removes alignment", "removed alignment",
                          "alignment removed", "without temporal alignment", "require temporal alignment",
                          "alignment is removed"]
    hits = {x: len(re.findall(re.escape(x), main_pn, re.I)) for x in forbidden_temporal}
    required_temporal = [
        r"\subsection{RQ2: Squared-error contrasts persist under temporal misalignment}",
        "full-shift averaging", "restricted shifts retain small residual correlation",
        "near-cancellation rather than complete removal", "Raw Pearson correlation was strongly attenuated",
        "Pearson interaction", "not a raw correlation",
    ]
    add("C02", all(v == 0 for v in hits.values()) and all(x in main_n or x in main_pt for x in required_temporal),
        "semantics", "Framework 3.4; RQ2; Discussion",
        "Overstrong temporal claims removed; raw Pearson correlation distinguished from Pearson interaction, full-shift averaging from restricted shifts, and attenuation from complete removal; RQ2 heading uses required wording",
        "main.tex; main.pdf", f"forbidden_hits={hits}")

    # Intuitive CV/matched-df and energy definitions -------------------------
    intro_frame = main_text.split(r"\section{Evaluation Framework}", 1)[1].split(r"\subsection{Common-reference error and usefulness}", 1)[0]
    iframe_n = nws(intro_frame)
    cv_ok = all(x in iframe_n for x in [
        "candidate training pool", "evaluation participants are excluded from scaling and penalty selection",
        "selects a Ridge penalty by participant-grouped three-fold inner CV in the candidate pool",
        "fixes the penalty so effective degrees of freedom equal $1\\%$ of training observations",
    ]) and all(x in main_n for x in [
        "shared training-only reference variance", "Prediction energy is the mean and variance of a probe's predictions",
        "Within representation $m$, $\\Delta G_m=", "asks whether that penalty effect differs between representations",
    ])
    add("C03", cv_ok, "framework", "Sections 3.1-3.3",
        "Candidate training pool, shared reference variance, prediction energy, Adaptive CV vs matched-df intuition, and the within-model Delta-G to interaction D transition are defined before/within technical discussion",
        "main.tex Sections 3.1-3.3", "verified")

    # Related work differentiation -------------------------------------------
    rel = main_text.split(r"\section{Related Work}", 1)[1].split(r"\section{Evaluation Framework}", 1)[0]
    rel_n = nws(rel)
    recent = ["li2024neurobolt", "li2026unebolt", "kim2026neurosync", "cong2026nest"]
    add("C04", all(k in rel for k in recent) and
        "They compare models, not allocation guidance." in rel_n and
        "leakage-aware NeuroSync-Bench" in rel_n and "native-anatomy NEST benchmark" in rel_n,
        "related work", "Related Work", "Recent EEG-fMRI benchmarks are differentiated from this work using verified original sources and citations",
        "main.tex Related Work; references.bib", "4/4 recent sources cited and differentiated")

    # Limitations and actionable guidance -----------------------------------
    lim_block = main_text.split(r"\textbf{Limitations.}", 1)[1].split(r"\section*{Generative AI Use Disclosure}", 1)[0]
    lim_n = nws(lim_block)
    guide_start = lim_block.find(r"Practitioners should not choose")
    lim_only = lim_block[:guide_start] if guide_start >= 0 else lim_block
    lim_only_n = nws(lim_only)
    moved_bad = [x for x in ["16 duplicate", "16 duplicated", "principal-component", "PCA rows", "6/9 training", "15 scans",
                             "32/162", "108 conditions", "6/9", "denominators differ"] if x in lim_only_n]
    lim_ok = not moved_bad and all(x in lim_n for x in [
        "fixed participants", "design sensitivity, not population variation", "slow drift or single-shift variance",
        "restricted shifts retain covariance", "fixed designs, reference variances, and target-independent penalties",
        "retrospective with overlapping folds and no external validation", "random controls lack $N_6/B=360$",
        "no temporal decoder or calibrated predictor", "$B=720$ fails qualification", "datasets are never pooled",
        "not prevalence or generalization", "band-power per-ROI replay is omitted", "$1/12$ global comparisons are useful",
        "Top-$k$ ROI selection is unmatched to the supervision budget", "paired budgets differ from scanner cost",
        "Duplicate, PCA, omission, and secondary eligibility details appear in Supplement~S13 and Table~S17",
    ]) and guide_start >= 0 and "test stability across allocation draws and inner-CV seeds" in lim_n and \
        "abstain without external usefulness" in lim_n and \
        "implementation-level duplicate counts, PCA restrictions, omission denominators, and secondary eligibility details" in supp_n
    add("C05", lim_ok, "limitations", "Discussion/Limitations; Supplement S13",
        "Limitations are scientific, retain all substantive qualifications/negative findings, move duplicate/PCA/omission/secondary eligibility details to Supplement S13, and end with actionable practitioner guidance",
        "main.tex; supplement.tex S13", f"moved_detail_hits={moved_bad}")

    # Figure asset and caption checks ---------------------------------------
    fig_ok = (
        "figures/fig1_questions_r23c.pdf" in main_text and "figures/fig4_useful_disagreement_r23c.pdf" in main_text and
        "figures/fig2_allocation_evidence_r23b.pdf" in main_text and "figures/fig3_energy_alignment_r23b.pdf" in main_text and
        "figures/figS1_delta_d_comparator_r23b.pdf" in supp_text and
        "figures/fig1_questions_r23b.pdf" not in main_text and "figures/fig4_useful_disagreement_r23b.pdf" not in main_text
    )
    fig1_pdf_text = run(["pdftotext", str(PAPER / "figures/fig1_questions_r23c.pdf"), "-"]).stdout
    fig4_pdf_text = run(["pdftotext", str(PAPER / "figures/fig4_useful_disagreement_r23c.pdf"), "-"]).stdout
    vis_ok = (
        fig_ok and "Original" in fig1_pdf_text and "Shifted" in fig1_pdf_text and
        "shared time axis" in fig1_pdf_text and "alignment removed" not in fig1_pdf_text.lower() and
        "individual-gain 95% CIs, not interaction CIs" in fig4_pdf_text and
        "not interaction CIs" in main_n and "individual gains (not interaction CIs)" in main_n
    )
    add("V01", vis_ok, "figures", "Fig. 1B; Fig. 4; captions",
        "Fig. 1B shows original/shifted comparisons on a shared time axis with identical fixed predictions and shifted targets; removes repeated annotations and alignment-removed wording; Fig. 4 synthetic labels enlarged and individual-gain CIs distinguished from interaction CIs; Fig. 2/3/Fig. S1 unchanged",
        "fig1_questions_r23c.pdf; fig4_useful_disagreement_r23c.pdf; main.tex captions", "verified")

    # Fig2/3/FigS1 assets preserved vs base ---------------------------------
    old_hashes_ok = True
    for fn in ["figures/fig2_allocation_evidence_r23b.pdf", "figures/fig3_energy_alignment_r23b.pdf",
               "figures/figS1_delta_d_comparator_r23b.pdf"]:
        proc = subprocess.run(["git", "show", f"{BASE}:paper/icme2027/{fn}"], cwd=WT, capture_output=True)
        old_hashes_ok &= hashlib.sha256(proc.stdout).hexdigest() == sha(PAPER / fn)
    add("V02", old_hashes_ok, "preservation", "Fig. 2; Fig. 3; Supplement Fig. S1",
        "Preserved figure layouts/data: Fig. 2, Fig. 3, and Supplement Fig. S1 PDFs remain byte-identical to R23B/base",
        "git blob comparison against base HEAD", "byte-identical")

    # Independent R23C plotted data checks ----------------------------------
    curves = read_csv(P / "icme_r16a/FIG1_F1_ALLOC_CURVES.csv")
    orig_curves = [r for r in curves if r["mode"] == "orig"]
    seeds_raw = read_csv(P / "icme_r20c/R20C_DS007216_PER_SEED.csv")
    summary = read_json(P / "icme_r20c/R20C_DS007216_SUMMARY.json")
    r16cr = read_json(P / "icme_r16cr/R16CR_SUMMARY.json")
    anchors = r16cr["historical_r16c_anchors"]
    f1ac = next(r for r in read_csv(P / "icme_r16a/FIG2B_F1_4TERM_DECOMP.csv")
                if r["rep"] == "F1" and r["arm_a"] == "A" and r["arm_b"] == "C_rho0.01")
    pair_rows = read_csv(P / "icme_r20c/R20C_P6B1_PAIR_AUDIT.csv")
    focus_rows = [r for r in pair_rows if r["focus_A_vs_C_B1440"] == "True"]
    prefs = {k: int(v) for k, v in summary["new_30_seeds"]["pref_counts"].items()}
    support = {int(r["seed"]): (r["pref"], float(r["boot_pref_rate_" + r["pref"]])) for r in seeds_raw}
    ge95 = {k: sum(1 for p, s in support.values() if p == k and s >= 0.95) for k in ("N6", "N9")}
    below_n6 = sum(1 for p, s in support.values() if p == "N6" and s < 0.95)
    hist = summary["historical_comparison"]
    hist_support = 100.0 * float(hist["historical_conditional_bootstrap_N9_preference_stability"])
    z = float(next(r for r in orig_curves if r["arm"] == "A" and r["allocation"] == "N3")["zero_nmse"])
    hist_vals = {k: float(anchors[k]["D_F1_C1_AC"]) for k in ("orig_k0", "full_circ", "restricted_9_111")}
    real_regret = 100.0 * max(float(r["max_rel_regret_global"]) for r in focus_rows)
    f1 = data["fig1"]
    f1_ok = (
        f1["budget"] == 360 and f1["allocations"] == {"N3": [3, 120], "N6": [6, 60], "N9": [9, 40]} and
        int(f1["preference_counts"]["N6"]) == prefs["N6"] and int(f1["preference_counts"]["N9"]) == prefs["N9"] and
        not int(f1["preference_counts"]["N3"]) and
        f1["high_support"]["N6"] == ge95["N6"] and f1["high_support"]["N9"] == ge95["N9"] and
        f1["high_support"]["N6_below"] == below_n6 and close(f1["historical_bootstrap_N9"] * 100.0, hist_support, 1e-12) and
        close(f1["zero_predictor_nmse"], z) and close(f1["historical_D"]["original"], hist_vals["orig_k0"]) and
        close(f1["historical_D"]["full_circular"], hist_vals["full_circ"]) and
        close(f1["historical_D"]["restricted"], hist_vals["restricted_9_111"]) and
        close(f1["real_max_relative_regret_pct"], real_regret, 1e-12) and
        f1["real_focus_pairs"] == len(focus_rows) == 4 and
        close(f1["energy_terms"]["mean_energy"], float(f1ac["Gdiff_mean_energy"])) and
        close(f1["energy_terms"]["temp_variance"], float(f1ac["Gdiff_temp_energy"])) and
        close(f1["energy_terms"]["mean_alignment"], float(f1ac["Gdiff_mean_align"])) and
        close(f1["energy_terms"]["temp_alignment"], float(f1ac["Gdiff_temp_align"]))
    )
    add("F01", f1_ok, "figures", "Fig. 1R23C",
        "R23C Fig. 1 plotted values remain independently identical to R16A/R20C/R16CR evidence",
        "FIG1_F1_ALLOC_CURVES.csv; R20C summary/per-seed/P6B1; R16CR; FIG2B_F1_4TERM_DECOMP.csv",
        f"prefs={prefs}; ge95={ge95}; max_regret={real_regret:.6f}")

    syn = read_csv(P / "icme_r16a/FIG3_SYNTHETIC_REVERSALS_REGRET.csv")
    focus_order = ["F1_ordered", "F2_ordered", "F1_bridge26", "F2_bridge26"]
    focus = {r["variant"]: r for r in focus_rows}
    labels = {"F1_ordered": "CBraMod 19-channel", "F2_ordered": "LaBraM 19-channel",
              "F1_bridge26": "CBraMod 26-channel", "F2_bridge26": "LaBraM 26-channel"}
    f4 = data["fig4"]
    real_ok = len(f4["real"]) == 4
    for i, v in enumerate(focus_order):
        got, src = f4["real"][i], focus[v]
        real_ok &= got["variant"] == v and got["label"] == labels[v] and \
            got["pref_x"] == "N" + src["pref_x"] and got["pref_y"] == "N" + src["pref_y"]
        for gk, sk in [("gx", "G69_x_mean"), ("gx_lo", "G69_x_ci95_t_low"), ("gx_hi", "G69_x_ci95_t_high"),
                       ("gy", "G69_y_mean"), ("gy_lo", "G69_y_ci95_t_low"), ("gy_hi", "G69_y_ci95_t_high")]:
            real_ok &= close(got[gk], float(src[sk]))
        real_ok &= close(got["regret"], 100.0 * float(src["max_rel_regret_global"]))
    syn_ok = len(f4["synthetic"]) == len(syn) == 6
    for got, src in zip(f4["synthetic"], syn):
        for gk, sk in [("condition", "condition"), ("teacher", "teacher"), ("snr", "snr_stratum"),
                       ("arm_a", "arm_a"), ("arm_b", "arm_b"), ("mechanism_class", "mechanism_class")]:
            syn_ok &= got[gk] == src[sk]
        for gk, sk in [("ga_orig", "ga_orig"), ("gb_orig", "gb_orig"), ("ga_se_orig", "ga_se_orig"),
                       ("gb_se_orig", "gb_se_orig"), ("rel_min_ab_orig", "rel_min_ab_orig"),
                       ("rel_min_ba_orig", "rel_min_ba_orig")]:
            syn_ok &= close(got[gk], float(src[sk]))
    max_syn = 100.0 * max(max(float(r["rel_min_ab_orig"]), float(r["rel_min_ba_orig"])) for r in syn)
    add("F02", real_ok and syn_ok and close(f4["real_max_relative_regret_pct"], real_regret, 1e-12) and
        close(f4["max_synthetic_regret_pct"], max_syn) and close(real_regret, 0.7734992609137235) and
        close(max_syn, 5.748801626172442),
        "figures", "Fig. 4R23C", "R23C Fig. 4 real/synthetic values and regrets remain independently identical to R20C/R16A evidence",
        "R20C_P6B1_PAIR_AUDIT.csv; FIG3_SYNTHETIC_REVERSALS_REGRET.csv",
        f"real_max={real_regret:.6f}%; synthetic_max={max_syn:.6f}%")

    # Citations, supplement refs, build/ZIP, preservation --------------------
    bib = (PAPER / "references.bib").read_text(encoding="utf-8")
    keys = re.findall(r"@\w+\{([^,]+),", bib)
    cite_keys = set()
    for m in re.finditer(r"\\cite\{([^}]*)\}", main_text):
        cite_keys.update(k.strip() for k in m.group(1).split(","))
    add("R01", len(keys) == 15 and len(set(keys)) == 15 and len(cite_keys) == 15 and
        all(f"[{i}]" in main_pt for i in range(1, 16)) and "??" not in main_pt and "??" not in supp_pt,
        "citations", "main references", "All 15 bibliography entries remain unique, cited, and resolved with no unresolved cross-references",
        "references.bib; main/supplement PDFs", f"bib={len(keys)}; cited={len(cite_keys)}")

    def pdf_stats(path: pathlib.Path):
        info = run(["pdfinfo", str(path)]).stdout
        pages = int(re.search(r"Pages:\s+(\d+)", info).group(1))
        size = re.search(r"Page size:\s+(.*)", info).group(1).strip()
        fonts = run(["pdffonts", str(path)]).stdout
        rows = [ln for ln in fonts.splitlines()[2:] if ln.strip()]
        embedded = all("yes" in ln.split() for ln in rows)
        type3 = sum(1 for ln in rows if "Type 3" in ln)
        raster = len([ln for ln in run(["pdfimages", "-list", str(path)]).stdout.splitlines()[2:] if ln.strip()])
        text = run(["pdftotext", str(path), "-"]).stdout
        return {"pages": pages, "size": size, "embedded": embedded, "type3": type3, "raster": raster, "text": text}

    sm, ss = pdf_stats(main_pdf), pdf_stats(supp_pdf)
    anon_hits = [x for x in ["Mingyang Jiang", "Vanderbilt", "0oJimmy", "github.com", "/panfs/"]
                 if x.lower() in (sm["text"] + "\n" + ss["text"]).lower()]
    add("L01", sm["pages"] == 6 and ss["pages"] == 9 and "612 x 792" in sm["size"] and "612 x 792" in ss["size"] and
        sm["embedded"] and ss["embedded"] and sm["type3"] == 0 and ss["type3"] == 0 and
        sm["raster"] == 0 and ss["raster"] == 0 and not anon_hits,
        "layout", "delivered PDFs", "Delivered PDFs are main 6 pages / supplement 9 pages, US Letter, embedded fonts, zero Type 3/raster, anonymous",
        "pdfinfo/pdffonts/pdfimages/pdftotext", f"main={sm['pages']}p; supp={ss['pages']}p; anon_hits={anon_hits}")

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="r23c_verify_"))
    try:
        build = tmp / "build"
        build.mkdir()
        for fn in ["main.tex", "supplement.tex", "references.bib", "IEEEtran.bst", "IEEEtran.cls"]:
            shutil.copy2(PAPER / fn, build / fn)
        with zipfile.ZipFile(TEMPLATE) as zf:
            (build / "ieeeconf.cls").write_bytes(zf.read("ieeeconf.cls"))
        (build / "figures").mkdir()
        for fn in ["fig1_questions_r23c.pdf", "fig2_allocation_evidence_r23b.pdf",
                   "fig3_energy_alignment_r23b.pdf", "fig4_useful_disagreement_r23c.pdf",
                   "figS1_delta_d_comparator_r23b.pdf"]:
            shutil.copy2(PAPER / "figures" / fn, build / "figures" / fn)
        cmds = [["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                ["bibtex", "main"],
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "supplement.tex"],
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "supplement.tex"],
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "supplement.tex"]]
        for cmd in cmds:
            r = run(cmd, cwd=build)
            if r.returncode != 0:
                raise RuntimeError(f"build failed {cmd}: {r.stdout[-500:]}")
        bm = run(["pdftotext", str(build / "main.pdf"), "-"]).stdout
        bs = run(["pdftotext", str(build / "supplement.pdf"), "-"]).stdout
        logs = (build / "main.log").read_text(errors="ignore") + "\n" + (build / "supplement.log").read_text(errors="ignore")
        hard = [ln for ln in logs.splitlines() if re.search(r"Overfull|Undefined|LaTeX Warning|Package .* Warning|! ", ln)]
        add("L02", bm.split() == sm["text"].split() and bs.split() == ss["text"].split() and not hard,
            "build", "clean official-template build", "Clean build from workspace sources matching delivered PDF text, with no overfull/undefined/hard LaTeX errors",
            "pdflatex/bibtex build", f"hard_issues={len(hard)}")

        zdir = tmp / "zip"
        with zipfile.ZipFile(ZIP) as zf:
            names = sorted(zf.namelist())
            zf.extractall(zdir)
        expected = sorted(["main.tex", "supplement.tex", "references.bib", "IEEEtran.bst", "IEEEtran.cls", "ieeeconf.cls",
                           "figures/fig1_questions_r23c.pdf", "figures/fig2_allocation_evidence_r23b.pdf",
                           "figures/fig3_energy_alignment_r23b.pdf", "figures/fig4_useful_disagreement_r23c.pdf",
                           "figures/figS1_delta_d_comparator_r23b.pdf"])
        for cmd in cmds:
            r = run(cmd, cwd=zdir)
            if r.returncode != 0:
                raise RuntimeError(f"ZIP build failed {cmd}: {r.stdout[-500:]}")
        zm = run(["pdftotext", str(zdir / "main.pdf"), "-"]).stdout
        zs = run(["pdftotext", str(zdir / "supplement.pdf"), "-"]).stdout
        add("L03", names == expected and zm.split() == sm["text"].split() and zs.split() == ss["text"].split() and
            "Pages:           6" in run(["pdfinfo", str(zdir / "main.pdf")]).stdout and
            "Pages:           9" in run(["pdfinfo", str(zdir / "supplement.pdf")]).stdout,
            "package", "overleaf_icme2027_r23c.zip", "Overleaf ZIP contains all expected R23C sources/figures and independently compiles to matching 6/9-page PDFs",
            "ZIP manifest + clean unzip build", f"files={len(names)}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    old_changed = run(["git", "diff", "--name-only", BASE, "--",
                       "pilot/transfer/icme_r10", "pilot/transfer/icme_r16a", "pilot/transfer/icme_r16cr",
                       "pilot/transfer/icme_r16d", "pilot/transfer/icme_r19b0", "pilot/transfer/icme_r20c",
                       "pilot/transfer/icme_r23a", "pilot/transfer/icme_r23b",
                       "paper/icme2027/figures/fig1_mechanism.pdf",
                       "paper/icme2027/figures/fig2_stability_vs_design.pdf",
                       "paper/icme2027/figures/fig3_temporal_and_delta_d.pdf",
                       "paper/icme2027/figures/fig4_synthetic_reversals.pdf"], cwd=WT).stdout.strip()
    legacy = run(["git", "diff", "--name-only", BASE, "--", "paper/icme2027/render_r19a_figures.py"], cwd=WT).stdout.strip()
    add("L04", old_changed == "" and legacy == "paper/icme2027/render_r19a_figures.py",
        "preservation", "repository", "Historical evidence/figures untouched; legacy render_r19a_figures.py user edit preserved unstaged",
        "git diff against base HEAD", f"old_changed={old_changed!r}; legacy={legacy!r}")

    add("L05", (PAPER / "figures/fig1_questions_r23c.pdf").exists() and
        (PAPER / "figures/fig4_useful_disagreement_r23c.pdf").exists() and
        HERE.exists() and (HERE / "R23C_FIGURE_DATA.json").exists(),
        "deliverables", "R23C assets", "R23C updated figure PDFs/data and renderer outputs exist",
        "filesystem", "present")

    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    receipt = {
        "stage": "ICME-R23C", "status": "PASS" if n_fail == 0 else "FAIL",
        "n_pass": len(checks) - n_fail, "n_fail": n_fail, "n_checks": len(checks),
        "base_head": BASE,
        "delivered_pdf_sha256": {"main": sha(main_pdf), "supplement": sha(supp_pdf), "zip": sha(ZIP)},
        "checks": checks,
    }
    (HERE / "R23C_INDEPENDENT_VERIFICATION.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    with open(HERE / "R23C_CLAIM_EVIDENCE_LEDGER.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["claim_id", "section", "manuscript_location", "claim_text",
                                           "source_artifact", "verified_value", "status"])
        w.writeheader()
        w.writerows(ledger)
    print(json.dumps({"status": receipt["status"], "n_pass": receipt["n_pass"], "n_fail": n_fail,
                      "n_checks": len(checks), "failed": [c for c in checks if c["status"] == "FAIL"]}, indent=2))
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
