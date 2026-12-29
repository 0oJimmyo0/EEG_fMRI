#!/usr/bin/env python3
"""P6-A0 static/public-safe consistency verifier (standard library only).

Checks deliverable presence, JSON schemas, key arithmetic, source/revision
metadata presence, known public P5-B1/P4-B0 numbers, protocol-consistency
keywords, overlap labels, and public-safety patterns.  It is a documentation
consistency checker, not an independent runtime/source truth oracle: it does
not fetch URLs, access private artifacts, run models or score data.
"""
from __future__ import annotations

import itertools
import json
import math
import re
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
P5 = REPO / "pilot/transfer/p5"
P4 = REPO / "pilot/transfer/p4"
REQUIRED_DOCS = [
    "P6A0_EXTERNAL_FEEDBACK_AUDIT.md",
    "P6A0_LITERATURE_REVIEW.md",
    "P6A0_MODEL_SOURCE_MATRIX.md",
    "P6A0_PRETRAINING_OVERLAP_AUDIT.md",
    "P6A0_HARMONIZATION_SPEC.md",
    "P6A0_CONVENTIONAL_BASELINE_SPEC.md",
    "P6A0_RANDOM_CONTROL_SPEC.md",
    "P6A0_READOUT_PROTOCOL_PROPOSAL.md",
    "P6A0_MECHANISTIC_ANALYSIS_PLAN.md",
    "P6A0_RESOURCE_PLAN.md",
    "P6A0_NEXT_STAGE_PROPOSAL.md",
    "P6A0_VERIFICATION_REPORT.md",
]
REQUIRED_JSON = ["P6A0_SOURCE_MANIFEST.json", "P6A0_MODEL_QUALIFICATION_MATRIX.json"]
CHANNELS = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz",
    "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2",
]
MODEL_FIELDS = [
    "id", "name", "category", "qualification_decision", "publication_status",
    "canonical_source", "source_revision", "checkpoint", "native_channels",
    "sampling_hz", "input_units_scaling", "filtering_normalization",
    "native_context", "positional_encoding", "frozen_api_pooling", "eeg_only",
    "cross_modal_dependence", "python_torch_cuda", "estimated_gpu_memory",
    "random_control_feasibility", "pretraining_datasets", "overlap",
    "harmonization_19ch", "blockers",
]
FAILS: list[str] = []
CHECKS = 0


def check(cond: bool, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    if not cond:
        FAILS.append(msg)


def text(name: str) -> str:
    return (HERE / name).read_text(encoding="utf-8")


def main() -> int:
    # 1. Deliverable presence/non-empty and public-safe regex scan.
    for name in REQUIRED_DOCS + REQUIRED_JSON:
        p = HERE / name
        check(p.is_file(), f"missing required deliverable: {name}")
        if p.is_file():
            check(p.stat().st_size > 200, f"deliverable too small/empty: {name}")
    pattern = re.compile(
        "sub" + r"\d+-scan\d+|sub-" + r"\d+|participant_" + r"\d+|" + "/pan" + "fs/|" + "/ho" + "me/|"
        + "BEGIN (?:RSA|OPENSSH|EC|DSA) " + "PRIVATE KEY|" + "sk-[A-Za-z0-9]{12,}|" + "hf_[A-Za-z0-9]{12,}"
    )
    for p in sorted(HERE.iterdir()):
        if p.is_file() and p.suffix in {".md", ".json", ".py"} and p.name != "p6a0_verify.py":
            content = p.read_text(encoding="utf-8")
            check(not pattern.search(content), f"public-safety pattern hit: {p.name}")
            check(p.stat().st_size < 2_000_000, f"unexpectedly large public text file: {p.name}")
            check("TODO" not in content and "TBD" not in content, f"placeholder marker in {p.name}")

    # 2. JSON parse and schema basics.
    manifest = json.loads(text("P6A0_SOURCE_MANIFEST.json"))
    matrix = json.loads(text("P6A0_MODEL_QUALIFICATION_MATRIX.json"))
    check(manifest.get("schema") == "eeg-fmri.p6a0.source-manifest.v1", "manifest schema")
    check(manifest.get("created_utc") == "2026-12-19", "manifest date")
    check(manifest["starting_state"]["starting_commit"] == "c225517189b3901b3d6e78391f6ccfcc714c32ad", "manifest starting commit")
    check(matrix.get("schema") == "eeg-fmri.p6a0.model-qualification-matrix.v1", "matrix schema")
    check(matrix.get("starting_commit") == "c225517189b3901b3d6e78391f6ccfcc714c32ad", "matrix starting commit")
    check(matrix.get("proposed_seeds") == [11, 23, 47, 89, 137], "random seeds")
    check(matrix.get("harmonized_channels") == CHANNELS, "harmonized channel order")
    hs = matrix.get("historical_support", {})
    check(hs.get("frames_inclusive") == [33, 533] and hs.get("count") == 501 and hs.get("frames_per_scan") == 567, "historical support constants")
    check(hs.get("historical_channels") == 26 and hs.get("fs_hz") == 200, "historical channel/fs constants")

    # 3. Source manifest URLs/model/literature coverage.
    sources = manifest.get("sources", [])
    source_ids = {s.get("id") for s in sources}
    check(source_ids >= {"CBraMod", "LaBraM", "EEGPT", "REVE", "BrainOF", "UBM"}, "model source coverage")
    for s in sources + manifest.get("literature", []) + manifest.get("target_cohorts", []):
        for key in ("url", "paper_url", "repo_url", "checkpoint_url", "positions_url", "dataset_url", "description_source"):
            if key in s and s[key] is not None:
                check(str(s[key]).startswith(("http://", "https://")), f"non-http URL in source {s.get('id')}")
    lit_ids = {x.get("id") for x in manifest.get("literature", [])}
    required_lit = {
        "scaling_laws_images_2025", "neurosync_bench_2026", "REVE", "EEGPT",
        "BrainOF", "UBM", "MARBLE_2026", "UniEFS_2026", "NVCode_2026", "NEST_2026", "MEL_2026",
        "Ooi_2025", "Bomatter_Gouk_2025", "Dani_Liebe_2026", "STEEGFormer_2026",
        "EEGFMCompass_2026", "EEGFMBench_2026", "BrainPEC_2026", "Antonello_2023",
        "BandedRidge_2022", "LPFT_2022", "RestTuning_2026", "SATTC_2026", "Duala_2026",
    }
    # Model source ids are in 'sources', but literature/specific works also need source manifest presence.
    all_manifest_ids = source_ids | lit_ids
    missing_lit = required_lit - all_manifest_ids
    check(not missing_lit, f"missing required literature ids in manifest: {sorted(missing_lit)}")
    for model_source_id in ("CBraMod", "LaBraM", "EEGPT", "REVE", "BrainOF", "UBM"):
        s = next(x for x in sources if x["id"] == model_source_id)
        check(bool(s.get("publication_status")) and bool(s.get("repo_url")) and bool(s.get("repo_revision")), f"source metadata incomplete: {model_source_id}")
    checksum_expect = {
        "CBraMod": "0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178",
        "REVE": "8ecc650619598748286c2457f81f5c6bd12e8bb59db44f7b02af1955c44de8fe",
        "BrainOF": "2d04b79581b8285f22813ea85389af72cee4085dbd42734f684152245a5f067a",
        "UBM": "43ff00ec3aa96ea2756def8be94512de01d24df99c53ed02903253e7ef3aad83",
    }
    for sid, expected in checksum_expect.items():
        s = next(x for x in sources if x["id"] == sid)
        got = s.get("checkpoint_sha256") or s.get("checkpoint_sha256_lfs_oid")
        check(got == expected, f"manifest checksum mismatch: {sid}")
    eegpt = next(x for x in sources if x["id"] == "EEGPT")
    check(eegpt.get("checkpoint_sha256") is None and "unverified" in eegpt.get("notes", "").lower(), "EEGPT unresolved checksum must remain explicitly unverified")
    check("UNVERIFIED" in eegpt.get("checkpoint_license", ""), "EEGPT license unverified flag")

    # 4. Model qualification matrix fields, overlap and cache arithmetic.
    models = matrix.get("models", [])
    model_ids = [m.get("id") for m in models]
    check(model_ids == ["C1", "C2", "F1", "F2", "F3", "F4", "M1", "M2"], f"model row ids mismatch: {model_ids}")
    frames = 15 * 501
    check(frames == 7515 and 15 * 567 == 8505, "frame arithmetic")
    for m in models:
        for field in MODEL_FIELDS:
            check(field in m, f"matrix missing field {field} in {m.get('id')}")
        overlap = m.get("overlap", {})
        for cohort in ("NeuroBOLT", "ds003768", "ds007216"):
            check(overlap.get(cohort) in {"CONFIRMED_OVERLAP", "NO_DOCUMENTED_OVERLAP", "UNKNOWN_INSUFFICIENT_DISCLOSURE"}, f"bad overlap label {m.get('id')}/{cohort}")
        check(not str(m.get("qualification_decision", "")).lower().startswith("runtime_qualified"), f"must not claim runtime qualification: {m.get('id')}")
    by_id = {m["id"]: m for m in models}
    check(by_id["C1"]["estimated_feature_cache_bytes_support_7515"]["19ch"] == 380 * frames * 4, "C1 cache arithmetic")
    check(by_id["C2"]["estimated_feature_cache_bytes_support_7515"]["19ch_band_plus_cov"] == 1140 * frames * 4, "C2 cache arithmetic")
    check(by_id["F1"]["estimated_feature_cache_bytes_support_7515"]["19ch_800d"] == 800 * frames * 4, "F1 cache arithmetic")
    check(by_id["F2"]["estimated_feature_cache_bytes_support_7515"]["19ch_800d"] == 800 * frames * 4, "F2 cache arithmetic")
    check(by_id["F3"]["estimated_feature_cache_bytes_support_7515"]["19ch_2048d"] == 2048 * frames * 4, "F3 cache arithmetic")
    check(by_id["F4"]["estimated_feature_cache_bytes_support_7515"]["19ch_512d"] == 512 * frames * 4, "F4 cache arithmetic")
    check(by_id["M1"]["estimated_feature_cache_bytes_support_7515"]["19ch_768d"] == 768 * frames * 4, "M1 cache arithmetic")
    check(by_id["M2"]["estimated_feature_cache_bytes_support_7515"]["19ch_256d"] == 256 * frames * 4, "M2 cache arithmetic")
    check(by_id["F3"]["checkpoint"]["bytes"] is None and by_id["F3"]["checkpoint"]["sha256"] is None, "EEGPT official checkpoint unresolved fields")
    check(by_id["F1"]["sampling_hz"] == 200 and by_id["F2"]["sampling_hz"] == 200 and by_id["F3"]["sampling_hz"] == 256, "sampling constants")
    check(by_id["F4"]["sampling_hz"] == 200 and by_id["M1"]["sampling_hz"] == 200 and by_id["M2"]["sampling_hz"] == 200, "sampling constants 2")
    check(by_id["M1"]["overlap"]["NeuroBOLT"] == "UNKNOWN_INSUFFICIENT_DISCLOSURE", "UBM overlap must be unknown")
    for mid in ("F1", "F2", "F3", "F4", "M2"):
        for cohort in ("NeuroBOLT", "ds003768", "ds007216"):
            check(by_id[mid]["overlap"][cohort] == "NO_DOCUMENTED_OVERLAP", f"overlap expectation mismatch {mid}/{cohort}")
    check("fully random architecture-matched feasible" in by_id["F1"]["random_control_feasibility"].lower(), "CBraMod random feasibility")
    check("fully random architecture-matched feasible" in by_id["F2"]["random_control_feasibility"].lower(), "LaBraM random feasibility")
    check("fully random architecture-matched feasible" in by_id["F3"]["random_control_feasibility"].lower(), "EEGPT random feasibility")
    check("fully random architecture-matched feasible" in by_id["F4"]["random_control_feasibility"].lower(), "REVE random feasibility")
    check("valueerror" not in json.dumps(matrix).lower(), "stray error text")

    # 5. Public P5-B1 and P4-B0 exact-value consistency (read-only public results).
    p5 = json.loads((P5 / "P5B1_RESULTS.json").read_text())
    primary = p5["primary"]
    vals = [float(v) for v in primary["participant_interactions_by_anonymous_index"]]
    check(abs(primary["interaction"] - (-0.02318298013940363)) < 1e-15, "public P5 primary interaction")
    check(abs(sum(vals) / len(vals) - primary["interaction"]) < 1e-15, "participant mean recomputation")
    check(all(v < 0 for v in vals) and primary["negative_participant_count"] == 5, "five of five negative")
    fvals = [Fraction(str(v)) for v in vals]
    obs = sum(fvals, Fraction(0))
    one = two = 0
    for signs in itertools.product((-1, 1), repeat=5):
        s = sum((sg * v for sg, v in zip(signs, fvals)), Fraction(0))
        one += int(s <= obs)
        two += int(abs(s) >= abs(obs))
    check((one, two) == (1, 2) and primary["exact_sign_flip"]["one_sided_p"] == 0.03125, "exact sign-flip recomputation")
    check(primary["exact_sign_flip"]["two_sided_p"] == 0.0625, "two-sided sign-flip")
    check(primary["representation_ranking"]["N3"]["aggregate_ranking"] == "pretrained_cbramod", "N3 ranking")
    check(primary["representation_ranking"]["N9"]["aggregate_ranking"] == "pretrained_cbramod", "N9 ranking absence of aggregate reversal")
    check(primary["ranking_reversal_counts"]["participant_level_strict_reversals"] == 1, "participant reversal count")
    check(primary["ranking_reversal_counts"]["universe_draw_unit_strict_reversals"] == 20, "universe/draw reversal count")
    expected_u = [(-0.04181548063282059, 0), (-0.0014162343697039503, 1), (-0.049812568936588475, 2), (0.00031236338149853715, 3)]
    for expected, key in expected_u:
        check(abs(primary["per_universe_interaction"][str(key)] - expected) < 1e-12, f"per-universe interaction {key}")
    metrics = primary["condition_secondary_metrics"]
    check(metrics["BP_N3"]["pearson_r"] > metrics["PT_N3"]["pearson_r"] and metrics["BP_N3"]["normalized_mse"] > metrics["PT_N3"]["normalized_mse"], "N3 r vs NMSE observation")
    check(metrics["BP_N9"]["pearson_r"] > metrics["PT_N9"]["pearson_r"] and metrics["BP_N9"]["normalized_mse"] > metrics["PT_N9"]["normalized_mse"], "N9 r vs NMSE observation")
    c1440 = p5["controls"]["C_fixed_complexity_B1440"]["interaction"]
    c720 = p5["controls"]["C_fixed_complexity_B720"]["interaction"]
    a720 = p5["controls"]["A_selected_alpha_B720"]["interaction"]
    check(abs(c1440 / primary["interaction"] - 5.5591307253428885) < 1e-12, "C/A B1440 ratio")
    check(abs(c720 / a720 - 1.5995670187585944) < 1e-12, "C/A B720 ratio")
    p4 = json.loads((P4 / "P4B_BRIDGE_RESULTS.json").read_text())
    check(abs(p4["interactions"]["C_fixed_complexity"]["interaction"] - (-0.005155327536705047)) < 1e-15, "P4 C-fixed B360 value")
    check(abs(p4["interactions"]["A_selected_alpha"]["interaction"] - (-0.03874953708458547)) < 1e-15, "P4 A B360 value")
    audit = text("P6A0_EXTERNAL_FEEDBACK_AUDIT.md")
    for token in ("-0.02318298013940363", "0.03125", "0.0625", "-0.041815480632820874", "-0.0014162343697038818", "-0.0498125689365885", "0.00031236338149850387", "-0.12887721719797268", "-0.08016929150074018", "-0.005155327536705047", "16/48", "22/48", "0/384", "0/1,152", "lowest normalized alpha (stronger regularization)"):
        check(token in audit, f"audit missing expected token: {token}")
    check("weaker" in audit.lower() and "correction ledger" in audit.lower(), "audit corrected wording/ledger")

    # 6. Protocol/document consistency keyword and arithmetic checks.
    lit = text("P6A0_LITERATURE_REVIEW.md")
    for phrase in ("Scaling laws for decoding images from brain activity", "NeuroSync-Bench", "EEGPT", "REVE", "Brain-OF", "Universal Brain Model", "MARBLE", "UniEFS", "NVCode", "NEST", "MEL", "participant diversity", "Fixed-budget supervision allocation", "Ridge effective degrees of freedom", "Temporally correlated supervision", "Leakage-aware simultaneous EEG–fMRI benchmarks", "preprints", "universal novelty"):
        check(phrase.lower() in lit.lower(), f"literature review missing phrase: {phrase}")
    model_doc = text("P6A0_MODEL_SOURCE_MATRIX.md")
    for phrase in ("log-Euclidean", "Riemannian tangent-space", "UNVERIFIED", "source-level feasible", "runtime qualification", "19 channels", "3D positions", "HP", "publication status"):
        if phrase == "HP":
            continue
        check(phrase.lower() in model_doc.lower(), f"model matrix missing phrase: {phrase}")
    overlap = text("P6A0_PRETRAINING_OVERLAP_AUDIT.md")
    for phrase in ("CONFIRMED_OVERLAP", "NO_DOCUMENTED_OVERLAP", "UNKNOWN_INSUFFICIENT_DISCLOSURE", "ds003768", "ds007216", "NeuroBOLT", "not a proof", "does not prove"):
        check(phrase.lower() in overlap.lower(), f"overlap audit missing phrase: {phrase}")
    harm = text("P6A0_HARMONIZATION_SPEC.md")
    for ch in CHANNELS:
        check(ch in harm, f"harmonization missing channel {ch}")
    for phrase in ("two contiguous non-overlapping 8-s subwindows", "256 Hz", "17 patches", "501", "33–533", "plain ", "Track A", "Track B", "EXPOSED", "do not", "16-s pre-trigger", "3201", "no hidden"):
        if phrase == "plain ":
            continue
        check(phrase.lower() in harm.lower(), f"harmonization missing phrase: {phrase}")
    conv = text("P6A0_CONVENTIONAL_BASELINE_SPEC.md")
    for phrase in ("LedoitWolf", "assume_centered=False", "log-Euclidean", "Riemannian affine-invariant tangent space", "sqrt(2)", "√2", "1924", "1140", "1404", "351", "fold-local", "training-only", "no fitted reference covariance", "zero-variance"):
        check(phrase.lower() in conv.lower(), f"conventional spec missing phrase: {phrase}")
    rand = text("P6A0_RANDOM_CONTROL_SPEC.md")
    for phrase in ("11, 23, 47, 89, 137", "fully random", "partially pretrained", "VQ-NSP", "cls_query_token", "chan_embed", "summary_token", "participant-level seed aggregation", "no pooling seeds as biological replicates", "240.5 MB", "625.3 MB", "1–2 A6000 GPU-hours", "3–8 A6000 GPU-hours"):
        check(phrase.lower() in rand.lower(), f"random spec missing phrase: {phrase}")
    readout = text("P6A0_READOUT_PROTOCOL_PROPOSAL.md")
    for phrase in ("np.logspace(-7, 5, 13)", "1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000, 10000, 100000", "lowest normalized alpha on exact tie", "weaker L2 penalty", "boundary-hit reporting", "training-only standardization", "PCA", "fold-local", "do not fit PCA on all discovery participants", "no retrospective", "P5-B1"):
        check(phrase.lower() in readout.lower(), f"readout proposal missing phrase: {phrase}")
    # arithmetic for grids/dims
    hist = [10.0 ** e for e in range(-7, 4)]
    ext = [10.0 ** e for e in range(-7, 6)]
    check(len(hist) == 11 and len(ext) == 13 and all(x in ext for x in hist), "alpha grid arithmetic")
    check(19 * 4 * 5 == 380 and 4 * 19 * 20 // 2 == 760 and 380 + 760 == 1140, "19ch feature dims")
    check(26 * 4 * 5 == 520 and 4 * 26 * 27 // 2 == 1404 and 520 + 1404 == 1924, "26ch feature dims")
    mech = text("P6A0_MECHANISTIC_ANALYSIS_PLAN.md")
    for phrase in ("B_{sr}² + A_{sr}² + U_{sr}", "(σ_p - ρ σ_y)²", "σ_y² (1 - ρ²)", "(σ_p - σ_y)²", "2 σ_p σ_y (1 - ρ)", "common-reference", "ROI macro", "participation ratio", "effective rank", "condition number", "cross-participant covariance", "autocorrelation", "effective sample size", "training universe", "Training-only global standardization", "Evaluation-participant EEG-only calibration", "Full-record evaluation-participant normalization", "transductive", "CKA", "no causal", "70%", "zero-variance", "null"):
        check(phrase.lower() in mech.lower(), f"mechanistic plan missing phrase: {phrase}")
    check("U²" not in mech, "mechanistic U must not be squared notation")
    res = text("P6A0_RESOURCE_PLAN.md")
    for phrase in ("24.2 TiB", "25.5 TiB", "49.0 GiB", "186.3 GiB", "Python 3.11.5", "Python >=3.12", "Python 3.14", "nvidia_rtx_a6000=120", "130,386,368", "521,567,528", "69,189,632", "276,773,456", "204,450,919", "19,775,842", "96,612,769", "Minimum model package", "Preferred expanded model package", "Two-architecture random controls", "Four-architecture random controls", "19-channel harmonization bridge", "No shared environment", "no GPU", "not a guarantee"):
        check(phrase.lower() in res.lower(), f"resource plan missing phrase: {phrase}")
    nxt = text("P6A0_NEXT_STAGE_PROPOSAL.md")
    for phrase in ("P6-A1", "P6-B0", "P6-B1", "P6-C", "P6-D", "P7", "Essential", "Conditional", "Optional", "Excluded", "Technical failure versus negative scientific finding", "fMRI foundation-model latent prediction and privileged teacher training", "deferred", "not authorized", "STOP", "2.0 GB", "6 allocated A6000 GPU-hours", "3 prespecified metadata-selected training-role scans", "12 allocated CPU-core-hours", "30 GB"):
        check(phrase.lower() in nxt.lower(), f"next-stage proposal missing phrase: {phrase}")

    print(f"P6-A0 static verification: checks={CHECKS}, failures={len(FAILS)}")
    for f in FAILS:
        print("FAIL:", f)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
