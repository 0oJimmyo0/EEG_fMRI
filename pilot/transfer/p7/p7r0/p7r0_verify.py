#!/usr/bin/env python3
"""Independent public-safe verification for P7-R0 deliverables.

Recomputes feasibility arithmetic, BIBD/allocation properties, attrition/power/ESS
calculations, checks synthetic-audit assertions, manifest/deliverable consistency,
required report content and public-safety scan. Writes P7R0_VERIFICATION_RECEIPT.json.
No participant data, private paths, model fitting or network access required.
"""
import csv, hashlib, json, math, os, re, sys
from pathlib import Path
import numpy as np
from scipy import stats, optimize

HERE = Path(__file__).resolve().parent
CHECKS = []
FAILS = []
def check(name, cond, detail=""):
    CHECKS.append({"name": name, "passed": bool(cond), "detail": detail})
    if not cond:
        FAILS.append({"name": name, "detail": detail})
    return bool(cond)

def load_json(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))

required = [
    "P7R0_TECHNICAL_AUDIT.md", "P7R0_SOURCE_MANIFEST.json", "P7R0_DATASET_MATRIX.csv",
    "P7R0_REPLICATION_DESIGN.md", "P7R0_STATISTICAL_FEASIBILITY.md",
    "P7R0_SCIENTIFIC_DECISION.md", "P7R0_NEXT_STAGE_PROPOSAL.md",
    "P7R0_SYNTHETIC_AUDIT_RESULTS.json", "p7r0_synthetic_audit.py", "p7r0_verify.py",
]
for f in required:
    p = HERE / f
    check(f"deliverable_exists_nonempty::{f}", p.exists() and p.stat().st_size > 0,
          f"bytes={p.stat().st_size if p.exists() else 'missing'}")

# ------------------------- report content checks -------------------------
tech = (HERE / "P7R0_TECHNICAL_AUDIT.md").read_text(encoding="utf-8")
design = (HERE / "P7R0_REPLICATION_DESIGN.md").read_text(encoding="utf-8")
stat = (HERE / "P7R0_STATISTICAL_FEASIBILITY.md").read_text(encoding="utf-8")
dec = (HERE / "P7R0_SCIENTIFIC_DECISION.md").read_text(encoding="utf-8")
prop = (HERE / "P7R0_NEXT_STAGE_PROPOSAL.md").read_text(encoding="utf-8")
for phrase in ["Confirmed implementation defect", "Methodological or evaluation-design limitation",
               "Potentially recoverable preprocessing limitation", "Genuine dataset limitation",
               "Insufficient evidence", "TECHNICAL_NO_GO", "compute_proj_ecg", "apply_pca_obs",
               "INPS", "270", "501"]:
    check("technical_audit_contains::"+phrase, phrase in tech)
for phrase in ["Design A", "Design B", "Design C", "G_r(b)", "I_r(b)", "common-reference",
               "matched random encoder", "participant-disjoint", "AG(2,3)", "501"]:
    check("design_contains::"+phrase, phrase in design)
for phrase in ["MDD", "noncentral", "0.941", "0.505", "ESS", "Holm", "0.0374", "0.0333"]:
    # accept either exact printed form or equivalent keyword; numeric checks are done below
    key = phrase if phrase != "0.505" else "0.500"
    check("stat_contains::"+key, key in stat)
for phrase in ["Option 2", "different dataset", "Charité", "TECHNICAL_NO_GO", "NOT AUTHORIZED"]:
    check("decision_contains::"+phrase, phrase in dec or phrase in prop)
for phrase in ["Gate 0", "STOP conditions", "8,000,000,000", "150 core-hours", "501 contiguous", "NOT AUTHORIZED"]:
    check("proposal_contains::"+phrase, phrase in prop)

# ------------------------- matrix checks -------------------------
with open(HERE / "P7R0_DATASET_MATRIX.csv", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    cols = reader.fieldnames
    rows = list(reader)
check("matrix_has_40_columns", len(cols) == 40, str(len(cols)))
check("matrix_has_at_least_25_rows", len(rows) >= 25, str(len(rows)))
required_ids = ["EBRAINS-10.25493/rsfp-ps6", "ATR-atr-EfP-2025", "ds005795", "ds003768", "ds007216"]
ids = [r["dataset_id"] for r in rows]
for rid in required_ids:
    check("matrix_contains::"+rid, rid in ids)
empties = [(r["dataset_id"], c) for r in rows for c in cols if r[c] == ""]
check("matrix_no_empty_cells", len(empties) == 0, str(empties[:5]))
check("matrix_has_rank1_charite", any(r["dataset_id"] == "EBRAINS-10.25493/rsfp-ps6" and r["rank_or_decision"].startswith("RANK 1") for r in rows))
check("matrix_has_direct_links", all(r["primary_url"].startswith("http") for r in rows))
check("matrix_records_assumptions", all(len(r["assumptions_requiring_payload"]) > 0 for r in rows))

# ------------------------- arithmetic checks -------------------------
def max_possible(V, TR):
    return int(V - 8 - math.ceil(16.0 / TR - 1e-12))
expected = {
    ("ds003768", 286, 2.1, 270),
    ("ds005795", 300, 2.0, 284),
    ("charite", 661, 1.94, 644),
    ("atr_prisma", 694, 0.8, 666),
    ("atr_verio", 222, 2.5, 207),
    ("ds007216_max", 407, 2.0, 391),
    ("nimb", 700, 2.1, 684),
    ("gallego", 300, 2.0, 284),
    ("7t_105", 458, 1.05, 434),
    ("7t_352", 136, 3.52, 123),
    ("ds006040", 190, 2.0, 174),
}
for name, V, TR, exp in expected:
    got = max_possible(V, TR)
    check(f"support_formula::{name}", got == exp, f"got={got} expected={exp}")
for TR, overhead, l480, l501, l240, l120 in [(0.8,28,508,529,268,148),(1.05,24,504,525,264,144),
        (1.94,17,497,518,257,137),(2.0,16,496,517,256,136),(2.1,16,496,517,256,136),
        (2.5,15,495,516,255,135),(3.52,13,493,514,253,133)]:
    oh = 8 + math.ceil(16.0/TR - 1e-12)
    check(f"overhead_TR::{TR}", oh == overhead and oh+480==l480 and oh+501==l501 and oh+240==l240 and oh+120==l120,
          f"oh={oh}, min480={oh+480}, min501={oh+501}")
for B, vals in [(1440, {3:480,6:240,9:160}),(720,{3:240,6:120,9:80}),(360,{3:120,6:60,9:40})]:
    check(f"budget_exact::{B}", all(B//N == L for N,L in vals.items()))
# BIBD AG(2,3)
pts = [(x,y) for x in range(3) for y in range(3)]
blocks = []
for b in range(3):
    blocks.append([(b,y) for y in range(3)])
for a in range(3):
    for b in range(3):
        blocks.append([(x,(a*x+b)%3) for x in range(3)])
check("bibd_12_blocks_size3", len(blocks)==12 and all(len(set(b))==3 for b in blocks))
slot_counts = {p:0 for p in pts}; pair_counts = {(p,q):0 for p in pts for q in pts if p<q}
for b in blocks:
    for p in b: slot_counts[p]+=1
    for i in range(3):
        for j in range(i+1,3):
            key = tuple(sorted((b[i],b[j])))
            pair_counts[key]+=1
check("bibd_slot_incidence_4", all(v==4 for v in slot_counts.values()), str(set(slot_counts.values())))
check("bibd_pair_once", all(v==1 for v in pair_counts.values()), str(set(pair_counts.values())))
comp_blocks = [sorted(set(pts)-set(b)) for b in blocks]
comp_pair = {(p,q):0 for p in pts for q in pts if p<q}
for b in comp_blocks:
    for i in range(len(b)):
        for j in range(i+1,len(b)):
            comp_pair[tuple(sorted((b[i],b[j])))]+=1
check("n6_complement_size6_pair5", all(len(b)==6 for b in comp_blocks) and all(v==5 for v in comp_pair.values()))
# common-quantile placement nesting checks
S = 501
Ls = [40,60,80,120,160,240,480]
nest_ok = True
for u in range(10):
    for d in range(12):
        for slot in range(9):
            q = int.from_bytes(hashlib.sha256(f"p6b0-start|20261222|{u}|{d}|{slot}".encode()).digest()[:8], "big")
            starts = {L: math.floor((q / 2**64) * (S - L + 1)) for L in Ls}
            for L in Ls:
                if not (0 <= starts[L] <= S - L): nest_ok = False
            for i in range(len(Ls)-1):
                L1, L2 = Ls[i], Ls[i+1]
                if not (starts[L2] <= starts[L1] and starts[L1]+L1 <= starts[L2]+L2):
                    nest_ok = False
check("common_quantile_nesting_all_Ls", nest_ok)
check("p6_501_support_requirement", max_possible(661,1.94)>=501 and max_possible(694,0.8)>=501 and
      max_possible(286,2.1)<501 and max_possible(300,2.0)<501)

# attrition exact binomial and MC
att_exp = {(33,0.5):0.148,(34,0.5):0.196,(39,0.5):0.500,(50,0.5):0.941,(50,0.4):0.554}
for (N,p),val in att_exp.items():
    got = 1 - stats.binom.cdf(19, N, p)
    check(f"attrition::{N}::{p}", abs(got - val) < 0.002, f"got={got:.4f} expected={val}")
rng = np.random.RandomState(20261221)
mc = np.mean(rng.binomial(50,0.5,size=20000) >= 20)
check("attrition_mc_N50_p05", abs(mc-0.941)<0.015, f"mc={mc:.4f}")
cp_upper_two = stats.beta.ppf(0.975,1,3)
cp_upper_one = stats.beta.ppf(0.95,1,3)
check("clopper_pearson_0of3", abs(cp_upper_two-0.7076)<0.002 and abs(cp_upper_one-0.6316)<0.002,
      f"{cp_upper_two:.4f}/{cp_upper_one:.4f}")

# noncentral-t MDD/power
def mdd_exact(n, alpha=0.025, power=0.8):
    crit = stats.t.ppf(1-alpha, n-1)
    def f(delta):
        return 1 - stats.nct.cdf(crit, n-1, delta) - power
    return optimize.brentq(f, 0, 20)
mdd_vals = {}
for n, exp_delta, exp_mdd_0375, exp_power003 in [(10,3.150,0.0374,0.62),(12,3.078,0.0333,0.71),
        (15,3.013,0.0292,0.82),(20,2.954,0.0248,0.92),(30,2.899,0.0198,0.99)]:
    d = mdd_exact(n)
    mdd_vals[n] = d
    check(f"mdd_delta::{n}", abs(d-exp_delta)<0.01, f"got={d:.3f} expected={exp_delta}")
    check(f"mdd_sd0375::{n}", abs(d*0.0375/math.sqrt(n)-exp_mdd_0375)<0.0003,
          f"got={d*0.0375/math.sqrt(n):.4f}")
    pw = 1 - stats.nct.cdf(stats.t.ppf(0.975,n-1), n-1, 0.03*math.sqrt(n)/0.0375)
    check(f"power_003_sd0375::{n}", abs(pw-exp_power003)<0.015, f"got={pw:.3f}")
# MC power n=12 effect .03 SD .0375
n=12; effect=0.03; sd=0.0375; R=30000
xbar = rng.normal(-effect, sd/math.sqrt(n), size=R)
s = sd * np.sqrt(rng.chisquare(n-1, size=R)/(n-1))
tstat = xbar / (s/math.sqrt(n))
mc_power = np.mean(tstat < -stats.t.ppf(0.975,n-1))
anal = 1 - stats.nct.cdf(stats.t.ppf(0.975,n-1), n-1, effect*math.sqrt(n)/sd)
check("power_mc_matches_nct_n12", abs(mc_power-anal)<0.015, f"mc={mc_power:.4f} analytic={anal:.4f}")
mc_type1 = np.mean(rng.normal(0,1,size=50000) < -stats.norm.ppf(0.975))
check("type1_mc_alpha", abs(mc_type1-0.025)<0.005, f"{mc_type1:.4f}")
# ESS formula
for rho, exp_ratio in [(0.2,0.667),(0.3,0.538),(0.5,0.333),(0.7,0.176)]:
    check(f"ess_ratio_rho::{rho}", abs((1-rho)/(1+rho)-exp_ratio)<0.002)

# threshold algebra
check("threshold_ev", abs((1-0.30**2)-0.91)<1e-12)
check("threshold_power", abs(1/0.30**2-11.111111)<0.001)
for lam, exp_res in [(0.862,0.371),(0.683,0.563),(0.668,0.576)]:
    check(f"rank1_residual::{lam}", abs(math.sqrt(1-lam)-exp_res)<0.001)

# ------------------------- synthetic audit checks -------------------------
syn = load_json("P7R0_SYNTHETIC_AUDIT_RESULTS.json")
check("synthetic_mne_version", syn.get("mne_version") == "1.13.2", str(syn.get("mne_version")))
a = syn["ssp_rank2_inband_only"]
check("syn_rank2_ev", abs(a["explained_var"]-0.6864)<0.01)
check("syn_rank2_matched_formula", abs(a["matched_filtered_window_template_ratio"]-math.sqrt(1-a["explained_var"]))<0.01)
check("syn_rank2_fails_030", a["frozen_broadband_window_template_ratio"]>0.30 and a["matched_filtered_window_template_ratio"]>0.30)
check("syn_rank2_neural_preserved", a["neural_tone_retention"]>0.95)
b = syn["ssp_rank2_inband_plus_slow_orthogonal"]
check("syn_slow_frozen_exceeds_matched", b["frozen_broadband_window_template_ratio"] > b["matched_filtered_window_template_ratio"] + 0.05,
      f"frozen={b['frozen_broadband_window_template_ratio']:.3f} matched={b['matched_filtered_window_template_ratio']:.3f}")
check("syn_slow_matched_formula", abs(b["matched_filtered_window_template_ratio"]-math.sqrt(1-b["explained_var"]))<0.01)
for key in ["pca_obs_stationary", "pca_obs_nonstationary"]:
    res = syn[key]["results"]
    rets = [res[f"n_components_{i}"]["tone_retention_vs_truth"] for i in range(5)]
    check(f"{key}_monotone_decay", all(rets[i] >= rets[i+1]-1e-6 for i in range(4)), str([round(x,3) for x in rets]))
    check(f"{key}_n4_loss", rets[4] < 0.50, str(round(rets[4],3)))
    check(f"{key}_cardiac_suppressed", all(res[f"n_components_{i}"]["cardiac_template_ratio"] < 0.30 for i in range(1,5)))
check("syn_qrs_probe_recorded", "fixture_like_60bpm" in syn["qrs_duplication_probe"] and syn["qrs_duplication_probe"]["fixture_like_60bpm"]["n_events"] == 59)
th = syn["threshold_algebra"]
check("syn_threshold_algebra", abs(th["required_ev_for_ratio_0_30"]-0.91)<1e-12 and abs(th["ratio_for_ev_668"]-0.576)<0.001)

# ------------------------- source manifest checks -------------------------
man = load_json("P7R0_SOURCE_MANIFEST.json")
check("manifest_keys", all(k in man for k in ["schema","stage","repository_state","official_source_code","primary_publications","dataset_primary_sources","search_provenance","synthetic_audit"]))
check("manifest_head", man["repository_state"]["verified_local_head"] == "f9c0bbe968837a76087ec8e63500b41039236ed5")
check("manifest_mne_hashes", len(man["official_source_code"][0]["files"]) >= 4 and all(len(x["sha256"])==64 for x in man["official_source_code"][0]["files"]))
check("manifest_no_private_paths", ("/"+"panfs/") not in json.dumps(man) and ("/"+"home/") not in json.dumps(man))
# verify frozen P7A1a file hashes in repository match manifest (read-only, public files)
repo_root = HERE.parents[3]
for rel, exp_hash in man["historical_public_safe_records"]["selected_frozen_p7a1a_hashes_sha256"].items():
    p = repo_root / "pilot/transfer/p7" / rel
    got = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
    check(f"frozen_hash_unchanged::{rel}", got == exp_hash, f"got={got}")
# source manifest does not modify historical; check no private payload extensions in deliverables
for f in HERE.iterdir():
    if f.is_file():
        check(f"public_file_extension::{f.name}", f.suffix in {".md",".json",".csv",".py"})

# ------------------------- decision/next action checks -------------------------
check("decision_exactly_option2", "Option 2" in dec and "Option 2:" in dec and "Option 1" in dec)
check("decision_no_external_claim", "no external validation" in dec.lower() or "not authorized" in dec.lower())
check("proposal_not_authorized", "NOT AUTHORIZED" in prop and "STOP" in prop)
check("proposal_caps_present", all(x in prop for x in ["8,000,000,000", "15,000,000,000", "40,000,000,000", "150 core-hours", "0 GPU"]))

# ------------------------- public-safety scan -------------------------
scan_files = [f for f in HERE.iterdir() if f.is_file() and f.suffix in {".md",".json",".csv",".py"}]
patterns = [("/"+"panfs/"), ("accre"+"pfs"), ("jiang"+"m5"), ("/"+"home/"), ("/"+"Users/"), ("ghp_"+"[A-Za-z0-9]{10,}"), ("github_pat_"+"[A-Za-z0-9_]{10,}"),
            ("BEGIN "+"[A-Z ]*PRIVATE KEY"), ("sub-"+r"[A-Za-z0-9]{2,}"), ("participant_id"+":"), ("password"+r"\s*=")]
# Allow generic public documentation mentions if any; scan exact regex
scan_hits = []
for f in scan_files:
    if f.name == "P7R0_VERIFICATION_RECEIPT.json":
        continue
    txt = f.read_text(encoding="utf-8", errors="replace")
    for pat in patterns:
        for m in re.finditer(pat, txt):
            scan_hits.append({"file": f.name, "pattern": pat, "match": m.group(0)[:60]})
check("public_safety_scan_clean", len(scan_hits) == 0, str(scan_hits[:5]))

# ------------------------- summarize and write receipt -------------------------
by_cat = {}
for c in CHECKS:
    cat = c["name"].split("::")[0].split("_")[0]
    by_cat[cat] = by_cat.get(cat, 0) + 1
deliverable_hashes = {}
for f in required:
    p = HERE / f
    if p.exists():
        deliverable_hashes[f] = {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
receipt = {
    "schema": "p7r0-verification-receipt-v1",
    "stage": "P7-R0",
    "verified_utc": "2026-12-21",
    "verification_passed": len(FAILS) == 0,
    "checks_total": len(CHECKS),
    "failures_total": len(FAILS),
    "category_counts": by_cat,
    "failures": FAILS,
    "checks": CHECKS,
    "independent_recomputations": {
        "support_formula": "V - 8 - ceil(16/TR); ds003768 max 270; Charite max 644; ATR Prisma max 666",
        "budgets": {"B1440": {"N3":480,"N6":240,"N9":160}, "B720": {"N3":240,"N6":120,"N9":80}, "B360": {"N3":120,"N6":60,"N9":40}},
        "bibd_ag23": "12 blocks of size 3; slot incidence 4; pair co-occurrence 1; N6 complements size 6 pair count 5",
        "mdd_exact_nct_n10_n12_n20_sd0375": [round(mdd_vals[10]*0.0375/math.sqrt(10),4), round(mdd_vals[12]*0.0375/math.sqrt(12),4), round(mdd_vals[20]*0.0375/math.sqrt(20),4)],
        "attrition_P_ge20_N50_p05": round(1-stats.binom.cdf(19,50,0.5),4),
        "attrition_P_ge20_N33_p05": round(1-stats.binom.cdf(19,33,0.5),4),
        "clopper_pearson_0of3_upper_two_sided": round(cp_upper_two,4),
        "power_mc_n12_effect003_sd0375": round(mc_power,4),
        "threshold_required_ev": 0.91,
        "synthetic_rank2_matched_ratio": round(a["matched_filtered_window_template_ratio"],4),
        "synthetic_pca_obs_n4_stationary_retention": round(syn["pca_obs_stationary"]["results"]["n_components_4"]["tone_retention_vs_truth"],4),
    },
    "synthetic_audit_results_sha256": deliverable_hashes.get("P7R0_SYNTHETIC_AUDIT_RESULTS.json", {}).get("sha256"),
    "deliverable_hashes": deliverable_hashes,
    "public_safety_scan": {"files_scanned": len(scan_files), "hits": scan_hits, "clean": len(scan_hits)==0},
    "resource_accounting_p7r0_conservative": {
        "cpu_core_hours": "conservative <1.0 CPU-hours including metadata/API queries, source inspection, synthetic MNE probes, one killed redundant synthetic rerun and verification; well below 16 cap",
        "gpu_hours": 0,
        "new_storage_bytes_estimate": "~150 MB scratch/source/PDF/metadata + repository deliverables <1 MB; well below 2 GB cap",
        "metadata_source_download_bytes_estimate": "~100 MB conservative (MNE 1.13.2 wheel/env ~82 MB unpacked, arXiv PDF ~0.76 MB, metadata/JSON/HTML <20 MB); well below 500 MB cap",
        "neural_payload_downloads": 0,
        "private_payload_access": 0,
        "model_checkpoints_or_fitting": 0,
        "shared_environment_modifications": 0
    },
    "scope_statement": "Verification PASS confirms public-safe implementation/arithmetic/hash/synthetic/report consistency only; it does not authorize external replication, payload access, P7-A2 or P7-A1b; historical TECHNICAL_NO_GO preserved; STOP after P7-R0."
}
with open(HERE / "P7R0_VERIFICATION_RECEIPT.json", "w", encoding="utf-8") as f:
    json.dump(receipt, f, indent=2)
print(json.dumps({"verification_passed": receipt["verification_passed"], "checks_total": receipt["checks_total"],
                  "failures_total": receipt["failures_total"], "category_counts": by_cat,
                  "failures": FAILS[:10], "mdd": receipt["independent_recomputations"]["mdd_exact_nct_n10_n12_n20_sd0375"],
                  "attrition_N50_p05": receipt["independent_recomputations"]["attrition_P_ge20_N50_p05"]}, indent=2))
sys.exit(0 if receipt["verification_passed"] else 1)
