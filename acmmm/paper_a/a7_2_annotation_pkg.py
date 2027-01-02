"""A7-2 Step 4 — Private Offline Human Annotation Package Builder.

Builds a deterministic, outcome-blind stratified sample of 400 unique pair records
(or all eligible if < 400) across (predicate, metadata_status, caution_present),
recording exact inclusion probabilities pi_i and blinded IDs ANN_0001..ANN_XXXX.

Creates a self-contained private offline HTML interface under:
  $ACMMM_DATA/paper_a-a7_2/annotation_package/
with relative local symlinks to train_images/, original & swapped questions,
two independent annotator panes, uncertain/skip options, adjudication tab,
JSON export/import, and in-browser Cohen's kappa agreement calculation.

NEVER fabricates human judgments. NEVER transmits private data.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import math
import os
import random

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R_DIR = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PROTO_PATH = os.path.join(P, "A7_2_FROZEN_PROTOCOL.json")
PAIR_AUDIT = os.path.join(DATA, "paper_a-a7_2", "a7_2_pair_semantic_audit_private.json")
TRAIN_IMAGES = os.path.join(DATA, "paper_a-a5_1c0", "train_images")
PKG_DIR = os.path.join(DATA, "paper_a-a7_2", "annotation_package")
IMG_LINK_DIR = os.path.join(PKG_DIR, "images")

SEED = 20270102
TARGET_N = 400


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stratified_sample(records: list[dict], target_n: int, seed: int) -> tuple[list[dict], list[dict]]:
    """Outcome-blind proportional stratified sampling with min 1 per non-empty stratum."""
    strata = collections.defaultdict(list)
    for rec in records:
        key = (rec["predicate"], rec["status"], bool(rec["caution_present"]))
        strata[key].append(rec)
    total_elig = len(records)
    if total_elig <= target_n:
        sample = []
        summary = []
        for k in sorted(strata):
            grp = sorted(strata[k], key=lambda x: x["pair_key"])
            for r in grp:
                sample.append({**r, "pi_i": 1.0, "stratum_n": len(grp), "stratum_k": len(grp)})
            summary.append({
                "predicate": k[0], "metadata_status": k[1], "caution_present": str(k[2]),
                "eligible_N": len(grp), "sampled_n": len(grp), "pi_i": 1.0,
            })
        return sample, summary

    rng = random.Random(seed)
    keys = sorted(strata)
    alloc = {k: 1 for k in keys}  # minimum 1 per non-empty stratum
    remaining = target_n - len(keys)
    # Proportional allocation of remaining quota using Hamilton largest-remainder method
    weights = {k: max(len(strata[k]) - 1, 0) for k in keys}
    w_tot = sum(weights.values())
    raw = {k: (remaining * weights[k] / w_tot) if w_tot > 0 else 0.0 for k in keys}
    for k in keys:
        add = min(int(math.floor(raw[k])), len(strata[k]) - alloc[k])
        alloc[k] += add
    leftover = target_n - sum(alloc.values())
    rems = sorted(keys, key=lambda k: (-(raw[k] - math.floor(raw[k])), k))
    for k in rems:
        if leftover <= 0:
            break
        if alloc[k] < len(strata[k]):
            alloc[k] += 1
            leftover -= 1

    sample = []
    summary = []
    for k in keys:
        grp = sorted(strata[k], key=lambda x: x["pair_key"])
        k_n = alloc[k]
        picked = rng.sample(grp, k_n)
        pi_i = k_n / len(grp)
        for r in picked:
            sample.append({**r, "pi_i": round(pi_i, 6), "stratum_n": len(grp), "stratum_k": k_n})
        summary.append({
            "predicate": k[0], "metadata_status": k[1], "caution_present": str(k[2]),
            "eligible_N": len(grp), "sampled_n": k_n, "pi_i": round(pi_i, 6),
        })
    # Shuffle presentation order deterministically so annotators see randomized blinded order
    rng.shuffle(sample)
    return sample, summary


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>A7-2 Private Offline Pair Semantic Audit Annotation</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 16px; background: #f8f9fb; color: #1f2328; }
  .bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; background: #fff; padding: 10px 14px; border: 1px solid #d0d7de; border-radius: 6px; margin-bottom: 12px; }
  button, select { padding: 6px 10px; border: 1px solid #d0d7de; border-radius: 4px; background: #fff; cursor: pointer; }
  button.active { background: #0969da; color: #fff; border-color: #0969da; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .card { background: #fff; border: 1px solid #d0d7de; border-radius: 6px; padding: 12px; }
  img { max-width: 100%; max-height: 280px; display: block; margin: 6px auto; border: 1px solid #eee; border-radius: 4px; }
  .qbox { background: #f6f8fa; padding: 8px; border-radius: 4px; margin: 6px 0; font-size: 14px; }
  .tag { display: inline-block; background: #eaeef2; padding: 2px 6px; border-radius: 4px; font-size: 12px; margin-right: 4px; }
  .labels { display: flex; gap: 8px; margin: 8px 0; flex-wrap: wrap; }
  .labels button.sel { background: #1a7f37; color: #fff; border-color: #1a7f37; }
  textarea { width: 100%; min-height: 54px; }
  .hidden { display: none; }
  .mono { font-family: ui-monospace, monospace; font-size: 12px; }
</style>
</head>
<body>
<h2>A7-2 Private Offline Semantic Validity Annotation (Blinded, Local Only)</h2>
<p style="font-size:13px;color:#57606a;">
  <strong>Instructions:</strong> For each blinded pair, inspect both images and both questions under <em>Original</em> and <em>Swapped</em> pairings.
  Label whether the pair is semantically <b>Supported</b> (answers unambiguously match the images and the two questions form a valid minimal relation pair),
  <b>Uncertain</b> (ambiguous phrasing, negation/quantifier confusion, occlusion, or edge case), <b>Contradicted</b> (wrong ground-truth answer, missing object, or broken relation direction),
  or <b>Skip</b>. Do <em>not</em> view the other annotator's labels during independent annotation.
  All state stays in your browser and is saved only via JSON export.
</p>

<div class="bar">
  <button id="tabA" class="active" onclick="setMode('A')">Annotator A</button>
  <button id="tabB" onclick="setMode('B')">Annotator B</button>
  <button id="tabAdj" onclick="setMode('ADJ')">Adjudication & Agreement</button>
  <span class="mono" id="prog"></span>
  <button onclick="prevItem()">&larr; Prev</button>
  <button onclick="nextItem()">Next &rarr;</button>
  <button onclick="exportJSON()">Export JSON</button>
  <label style="font-size:12px;">Import JSON <input type="file" accept=".json" onchange="importJSON(event)"></label>
</div>

<div id="annotPane">
  <div class="card" style="margin-bottom:12px;">
    <div><strong id="itemId" class="mono"></strong> <span id="itemProgress" class="mono" style="margin-left:10px;"></span></div>
    <div class="grid" style="margin-top:8px;">
      <div>
        <h4>Image 1</h4>
        <img id="imgYes" src="" alt="Image 1">
        <div class="qbox"><strong>Original Q1 (target=YES):</strong> <span id="origQ1"></span></div>
        <div class="qbox"><strong>Swapped Q2 (target=YES):</strong> <span id="swapQ1"></span></div>
      </div>
      <div>
        <h4>Image 2</h4>
        <img id="imgNo" src="" alt="Image 2">
        <div class="qbox"><strong>Original Q2 (target=NO):</strong> <span id="origQ2"></span></div>
        <div class="qbox"><strong>Swapped Q1 (target=NO):</strong> <span id="swapQ2"></span></div>
      </div>
    </div>
    <div style="margin-top:10px;">
      <strong>Label (<span id="curModeLabel"></span>):</strong>
      <div class="labels" id="labelBtns">
        <button data-lbl="supported" onclick="setLabel('supported')">Supported</button>
        <button data-lbl="uncertain" onclick="setLabel('uncertain')">Uncertain</button>
        <button data-lbl="contradicted" onclick="setLabel('contradicted')">Contradicted</button>
        <button data-lbl="skip" onclick="setLabel('skip')">Skip</button>
      </div>
      <textarea id="notes" placeholder="Optional note (ambiguity, occlusion, negation, etc.)" onchange="setNote(this.value)"></textarea>
    </div>
  </div>
</div>

<div id="adjPane" class="hidden">
  <div class="card">
    <h3>Inter-Annotator Agreement (In-Browser Cohen's &kappa;)</h3>
    <div id="kappaSummary" class="mono"></div>
    <h3>Disagreements Requiring Adjudication</h3>
    <div id="disagreeList"></div>
  </div>
</div>

<script>
const ITEMS = __ITEMS_JSON__;
let mode = 'A';
let idx = 0;
let state = { A: {}, B: {}, ADJ: {} };

function setMode(m) {
  mode = m;
  document.getElementById('tabA').className = m === 'A' ? 'active' : '';
  document.getElementById('tabB').className = m === 'B' ? 'active' : '';
  document.getElementById('tabAdj').className = m === 'ADJ' ? 'active' : '';
  document.getElementById('annotPane').className = m === 'ADJ' ? 'hidden' : '';
  document.getElementById('adjPane').className = m === 'ADJ' ? '' : 'hidden';
  if (m === 'ADJ') renderAdj(); else renderItem();
}

function renderItem() {
  const it = ITEMS[idx];
  document.getElementById('itemId').textContent = it.blinded_id;
  document.getElementById('itemProgress').textContent = `${idx + 1} / ${ITEMS.length}`;
  document.getElementById('imgYes').src = it.img_yes_rel;
  document.getElementById('imgNo').src = it.img_no_rel;
  document.getElementById('origQ1').textContent = it.q_yes;
  document.getElementById('origQ2').textContent = it.q_no;
  document.getElementById('swapQ1').textContent = it.q_no;
  document.getElementById('swapQ2').textContent = it.q_yes;
  document.getElementById('curModeLabel').textContent = 'Annotator ' + mode;
  const rec = state[mode][it.blinded_id] || {};
  document.querySelectorAll('#labelBtns button').forEach(b => {
    b.className = b.getAttribute('data-lbl') === rec.label ? 'sel' : '';
  });
  document.getElementById('notes').value = rec.note || '';
  const doneA = Object.keys(state.A).length, doneB = Object.keys(state.B).length;
  document.getElementById('prog').textContent = `A:${doneA}/${ITEMS.length} B:${doneB}/${ITEMS.length}`;
}

function setLabel(lbl) {
  const id = ITEMS[idx].blinded_id;
  state[mode][id] = { ...(state[mode][id] || {}), label: lbl };
  renderItem();
}
function setNote(txt) {
  const id = ITEMS[idx].blinded_id;
  state[mode][id] = { ...(state[mode][id] || {}), note: txt };
}
function prevItem() { idx = (idx - 1 + ITEMS.length) % ITEMS.length; renderItem(); }
function nextItem() { idx = (idx + 1) % ITEMS.length; renderItem(); }

function exportJSON() {
  const blob = new Blob([JSON.stringify({ schema: 'a7_2_human_annotation_export_v1', state }, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'a7_2_annotations_export.json';
  a.click();
}
function importJSON(ev) {
  const f = ev.target.files[0];
  if (!f) return;
  const rd = new FileReader();
  rd.onload = () => {
    try {
      const data = JSON.parse(rd.result);
      if (data.state) {
        state = { A: data.state.A || {}, B: data.state.B || {}, ADJ: data.state.ADJ || {} };
        if (mode === 'ADJ') renderAdj(); else renderItem();
      }
    } catch (e) { alert('Invalid JSON: ' + e); }
  };
  rd.readAsText(f);
}

function computeKappa() {
  const labels = ['supported', 'uncertain', 'contradicted'];
  const pairs = [];
  for (const it of ITEMS) {
    const a = state.A[it.blinded_id]?.label;
    const b = state.B[it.blinded_id]?.label;
    if (labels.includes(a) && labels.includes(b)) pairs.push([a, b]);
  }
  const n = pairs.length;
  if (n === 0) return { n: 0, po: null, pe: null, kappa: null };
  let agree = 0;
  const ca = { supported: 0, uncertain: 0, contradicted: 0 };
  const cb = { supported: 0, uncertain: 0, contradicted: 0 };
  for (const [a, b] of pairs) { if (a === b) agree++; ca[a]++; cb[b]++; }
  const po = agree / n;
  let pe = 0;
  for (const l of labels) pe += (ca[l] / n) * (cb[l] / n);
  const kappa = pe < 1 ? (po - pe) / (1 - pe) : 1.0;
  return { n, po, pe, kappa };
}

function renderAdj() {
  const k = computeKappa();
  document.getElementById('kappaSummary').textContent = k.n === 0
    ? 'No jointly labeled non-skip items yet.'
    : `n=${k.n} | observed_agreement=${k.po.toFixed(4)} | chance_agreement=${k.pe.toFixed(4)} | Cohen_kappa=${k.kappa.toFixed(4)}`;
  const dis = document.getElementById('disagreeList');
  dis.innerHTML = '';
  for (const it of ITEMS) {
    const a = state.A[it.blinded_id]?.label;
    const b = state.B[it.blinded_id]?.label;
    if (a && b && a !== b) {
      const div = document.createElement('div');
      div.className = 'qbox';
      const cur = state.ADJ[it.blinded_id]?.label || '';
      div.innerHTML = `<strong class="mono">${it.blinded_id}</strong> A=<b>${a}</b> vs B=<b>${b}</b> | ` +
        ['supported','uncertain','contradicted','skip'].map(l =>
          `<button class="${cur===l?'sel':''}" onclick="state.ADJ['${it.blinded_id}']={label:'${l}'};renderAdj();">${l}</button>`
        ).join(' ');
      dis.appendChild(div);
    }
  }
}

renderItem();
</script>
</body>
</html>
"""


def main() -> None:
    os.makedirs(IMG_LINK_DIR, exist_ok=True)
    os.makedirs(R_DIR, exist_ok=True)
    audit = json.load(open(PAIR_AUDIT))
    records = list(audit.values())

    sample, strat_summary = stratified_sample(records, TARGET_N, SEED)
    blinded_items = []
    private_key_map = []
    n_missing_imgs = 0
    for i, rec in enumerate(sample, start=1):
        bid = f"ANN_{i:04d}"
        src_y = os.path.join(TRAIN_IMAGES, f"{rec['img_yes']}.jpg")
        src_n = os.path.join(TRAIN_IMAGES, f"{rec['img_no']}.jpg")
        dst_y = os.path.join(IMG_LINK_DIR, f"{bid}_img1.jpg")
        dst_n = os.path.join(IMG_LINK_DIR, f"{bid}_img2.jpg")
        for src, dst in ((src_y, dst_y), (src_n, dst_n)):
            if os.path.lexists(dst):
                os.unlink(dst)
            if os.path.exists(src):
                os.symlink(src, dst)
            else:
                n_missing_imgs += 1
        # NOTE: No model outcomes, no metadata_status, no predicate hints exposed to annotators!
        blinded_items.append({
            "blinded_id": bid,
            "img_yes_rel": f"images/{bid}_img1.jpg",
            "img_no_rel": f"images/{bid}_img2.jpg",
            "q_yes": rec["q_yes"],
            "q_no": rec["q_no"],
        })
        private_key_map.append({
            "blinded_id": bid,
            "pair_key": rec["pair_key"],
            "predicate": rec["predicate"],
            "comp": rec["comp"],
            "metadata_status": rec["status"],
            "caution_present": rec["caution_present"],
            "pi_i": rec["pi_i"],
            "stratum_n": rec["stratum_n"],
            "stratum_k": rec["stratum_k"],
        })

    # Write private key map (contains pair_key -> blinded_id mapping, kept private)
    key_path = os.path.join(PKG_DIR, "annotation_key_map_private.json")
    with open(key_path, "w") as f:
        json.dump({
            "schema_version": "a7_2_annotation_key_map_v1",
            "sampling_seed": SEED,
            "target_sample_size": TARGET_N,
            "actual_sample_size": len(sample),
            "outcome_blind": True,
            "no_fabricated_judgments": True,
            "items": private_key_map,
        }, f, indent=2)

    # Write private offline HTML
    html_path = os.path.join(PKG_DIR, "annotate_offline.html")
    html = HTML_TEMPLATE.replace("__ITEMS_JSON__", json.dumps(blinded_items))
    with open(html_path, "w") as f:
        f.write(html)

    # Write public-safe sampling strata table (zero images, zero question strings)
    csv_path = os.path.join(P, "A7_2_ANNOTATION_SAMPLING.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["predicate", "metadata_status", "caution_present", "eligible_N", "sampled_n", "pi_i"])
        w.writeheader()
        w.writerows(strat_summary)

    receipt = {
        "schema_version": "paper_a_a7_2_annotation_pkg_receipt_v1",
        "stage": "A7-2",
        "status": "A7_2_ANNOTATION_PACKAGE_READY",
        "sampling_seed": SEED,
        "eligible_unique_pairs": len(records),
        "sampled_unique_pairs": len(sample),
        "n_strata": len(strat_summary),
        "n_missing_images": n_missing_imgs,
        "outcome_blind": True,
        "no_fabricated_judgments": True,
        "html_sha256": sha256_file(html_path),
        "key_map_sha256": sha256_file(key_path),
        "script_sha256": sha256_file(__file__),
    }
    with open(os.path.join(R_DIR, "A7_2_ANNOTATION_PKG_RECEIPT.json"), "w") as f:
        json.dump(receipt, f, indent=2)
    print(f"ANNOTATION PKG DONE: {len(sample)}/{len(records)} pairs across {len(strat_summary)} strata | missing_imgs={n_missing_imgs}", flush=True)


if __name__ == "__main__":
    main()
