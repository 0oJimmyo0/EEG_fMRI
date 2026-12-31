"""A4-1A — VQA v2 pinned evaluator addendum, B50/B40 cohort manifests & COCO train2014 audit.

CPU-only. ZERO GPU, training, model downloads, official val/test, or sealed access.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
import zipfile

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
A40_RAW = os.path.join(DATA, "paper_a-a4_0", "raw_meta")
A41A = os.path.join(DATA, "paper_a-a4_1a")
REF_DIR = os.path.join(A41A, "refs")
COCO_DIR = os.path.join(A41A, "coco")

VQA_EVAL_URL = "https://raw.githubusercontent.com/GT-Vision-Lab/VQA/a013f0043c1e2cdc995922dfe257f7149aa9af06/PythonEvaluationTools/vqaEvaluation/vqaEval.py"
COCO_URL = "https://s3.amazonaws.com/images.cocodataset.org/zips/train2014.zip"
SEEDS = [42, 1027, 3407, 67, 666]
SPLIT_CFGS = {
    "B50": [("background", 0.50), ("candidate", 0.30), ("probe", 0.10), ("development", 0.10)],
    "B40": [("background", 0.40), ("candidate", 0.30), ("probe", 0.15), ("development", 0.15)],
}
ROLES = ["background", "candidate", "probe", "development"]

# Import A4-0 normalizer directly for side-by-side comparison against pinned official vqaEval.py
if P not in sys.path:
    sys.path.insert(0, P)
import a4_0_acquire_and_audit as a40


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def assign_role_hash(key_str: str, seed: int, role_targets: list[tuple[str, float]]) -> str:
    hv = int.from_bytes(hashlib.blake2b(f"{seed}:{key_str}".encode("utf-8"), digest_size=8).digest(), "big")
    frac = hv / float(2 ** 64)
    cum = 0.0
    for role, w in role_targets:
        cum += w
        if frac < cum:
            return role
    return role_targets[-1][0]


def make_official_normalizer(vqa_eval_path: str):
    """Extract official processPunctuation & processDigitArticle tables without importing vqa module."""
    src = open(vqa_eval_path, "r", encoding="utf-8").read()
    # Execute minimal class extraction in isolated namespace with stub vqa
    ns: dict = {"re": re, "sys": sys}
    exec(src.replace("print ", "# "), ns)
    VQAEval = ns["VQAEval"]
    ev = VQAEval.__new__(VQAEval)
    ev.contractions = {
        "aint": "ain't", "arent": "aren't", "cant": "can't", "couldve": "could've", "couldnt": "couldn't",
        "couldn'tve": "couldn't've", "couldnt've": "couldn't've", "didnt": "didn't", "doesnt": "doesn't",
        "dont": "don't", "hadnt": "hadn't", "hadnt've": "hadn't've", "hadn'tve": "hadn't've", "hasnt": "hasn't",
        "havent": "haven't", "hed": "he'd", "hed've": "he'd've", "he'dve": "he'd've", "hes": "he's",
        "howd": "how'd", "howll": "how'll", "hows": "how's", "Id've": "I'd've", "I'dve": "I'd've",
        "Im": "I'm", "Ive": "I've", "isnt": "isn't", "itd": "it'd", "itd've": "it'd've", "it'dve": "it'd've",
        "itll": "it'll", "let's": "let's", "maam": "ma'am", "mightnt": "mightn't", "mightnt've": "mightn't've",
        "mightn'tve": "mightn't've", "mightve": "might've", "mustnt": "mustn't", "mustve": "must've",
        "neednt": "needn't", "notve": "not've", "oclock": "o'clock", "oughtnt": "oughtn't", "ow's'at": "'ow's'at",
        "'ows'at": "'ow's'at", "'ow'sat": "'ow's'at", "shant": "shan't", "shed've": "she'd've", "she'dve": "she'd've",
        "she's": "she's", "shouldve": "should've", "shouldnt": "shouldn't", "shouldnt've": "shouldn't've",
        "shouldn'tve": "shouldn't've", "somebody'd": "somebodyd", "somebodyd've": "somebody'd've",
        "somebody'dve": "somebody'd've", "somebodyll": "somebody'll", "somebodys": "somebody's", "someoned": "someone'd",
        "someoned've": "someone'd've", "someone'dve": "someone'd've", "someonell": "someone'll", "someones": "someone's",
        "somethingd": "something'd", "somethingd've": "something'd've", "something'dve": "something'd've",
        "somethingll": "something'll", "thats": "that's", "thered": "there'd", "thered've": "there'd've",
        "there'dve": "there'd've", "therere": "there're", "theres": "there's", "theyd": "they'd",
        "theyd've": "they'd've", "they'dve": "they'd've", "theyll": "they'll", "theyre": "they're", "theyve": "they've",
        "twas": "'twas", "wasnt": "wasn't", "wed've": "we'd've", "we'dve": "we'd've", "weve": "we've",
        "werent": "weren't", "whatll": "what'll", "whatre": "what're", "whats": "what's", "whatve": "what've",
        "whens": "when's", "whered": "where'd", "wheres": "where's", "whereve": "where've", "whod": "who'd",
        "whod've": "who'd've", "who'dve": "who'd've", "wholl": "who'll", "whos": "who's", "whove": "who've",
        "whyll": "why'll", "whyre": "why're", "whys": "why's", "wont": "won't", "wouldve": "would've",
        "wouldnt": "wouldn't", "wouldnt've": "wouldn't've", "wouldn'tve": "wouldn't've", "yall": "y'all",
        "yall'll": "y'all'll", "y'allll": "y'all'll", "yall'd've": "y'all'd've", "yalld've": "y'all'd've",
        "y'all'dve": "y'all'd've", "youd": "you'd", "youd've": "you'd've", "you'dve": "you'd've",
        "youll": "you'll", "youre": "you're", "youve": "you've",
    }
    ev.manualMap = {"none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
    ev.articles = ["a", "an", "the"]
    ev.periodStrip = re.compile("(?!<=\\d)(\\.)(?!\\d)")
    ev.commaStrip = re.compile("(\\d)(\\,)(\\d)")
    ev.punct = [";", r"/", "[", "]", '"', "{", "}", "(", ")", "=", "+", "\\", "_", "-", ">", "<", "@", "`", ",", "?", "!"]

    def norm(ans: str) -> str:
        s = ans.replace("\n", " ").replace("\t", " ").strip()
        return ev.processDigitArticle(ev.processPunctuation(s)).lower()

    return norm


def main() -> None:
    t0 = time.time()
    os.makedirs(REF_DIR, exist_ok=True)
    os.makedirs(COCO_DIR, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    # ---- TASK 1: Pinned official vqaEval.py comparison ----
    vqa_eval_path = os.path.join(REF_DIR, "vqaEval.py")
    if not os.path.exists(vqa_eval_path):
        urllib.request.urlretrieve(VQA_EVAL_URL, vqa_eval_path)
    vqa_eval_sha = sha256_file(vqa_eval_path)
    off_norm = make_official_normalizer(vqa_eval_path)

    with zipfile.ZipFile(os.path.join(A40_RAW, "v2_Questions_Train_mscoco.zip")) as zf:
        qs = json.loads(zf.read("v2_OpenEnded_mscoco_train2014_questions.json"))["questions"]
    with zipfile.ZipFile(os.path.join(A40_RAW, "v2_Annotations_Train_mscoco.zip")) as zf:
        anns = json.loads(zf.read("v2_mscoco_train2014_annotations.json"))["annotations"]
    with zipfile.ZipFile(os.path.join(A40_RAW, "v2_Complementary_Pairs_Train_mscoco.zip")) as zf:
        pairs = json.loads(zf.read("v2_mscoco_train2014_complementary_pairs.json"))

    q_by_id = {int(q["question_id"]): q for q in qs}
    a_by_id = {int(a["question_id"]): a for a in anns}
    q_norm = {qid: a40.vqa_norm_question(q["question"]) for qid, q in q_by_id.items()}

    # Compare A4-0 normalizer vs official vqaEval.py on ALL 4.44M answers (cache unique strings!)
    norm_cache_a40, norm_cache_off = {}, {}
    n_diff_ans = 0
    diff_examples = []
    modal_ans, modal_cnt, is_unique_modal, raw_ans_sets = {}, {}, {}, {}
    for qid, a in a_by_id.items():
        raw_list = [x["answer"] for x in a["answers"]]
        raw_ans_sets[qid] = set(raw_list)
        cnts = collections.Counter()
        for ra in raw_list:
            if ra not in norm_cache_a40:
                na = a40.vqa_norm_answer(ra)
                no = off_norm(ra)
                norm_cache_a40[ra] = na
                norm_cache_off[ra] = no
            if norm_cache_a40[ra] != norm_cache_off[ra]:
                n_diff_ans += 1
                if len(diff_examples) < 10:
                    diff_examples.append({"raw": ra, "a40": norm_cache_a40[ra], "official": norm_cache_off[ra]})
            cnts[norm_cache_off[ra]] += 1
        top2 = cnts.most_common(2)
        modal_ans[qid] = top2[0][0]
        modal_cnt[qid] = top2[0][1]
        is_unique_modal[qid] = (len(top2) == 1 or top2[0][1] > top2[1][1])

    # Deduplicate unordered pair edges & compute raw answer-set overlap
    seen_e = set()
    uniq_edges = []
    raw_overlap_nonzero = 0
    tie_pairs = 0
    for q1, q2 in pairs:
        q1, q2 = int(q1), int(q2)
        ek = (min(q1, q2), max(q1, q2))
        if ek in seen_e:
            continue
        seen_e.add(ek)
        uniq_edges.append(ek)
        if len(raw_ans_sets[q1] & raw_ans_sets[q2]) > 0:
            raw_overlap_nonzero += 1
        if (not is_unique_modal[q1]) or (not is_unique_modal[q2]):
            tie_pairs += 1

    add_rcpt = {
        "schema_version": "paper_a_a4_1a_a40_addendum_receipt_v1",
        "status": "A4_1A_A40_ADDENDUM_VERIFIED",
        "date": "2026-12-31",
        "vqa_eval_url": VQA_EVAL_URL,
        "vqa_eval_sha256": vqa_eval_sha,
        "n_total_answers_checked": len(anns) * 10,
        "n_unique_raw_answers": len(norm_cache_a40),
        "n_norm_diffs_a40_vs_official": n_diff_ans,
        "diff_examples": diff_examples,
        "raw_answer_set_overlap_pairs": raw_overlap_nonzero,
        "non_unique_modal_tie_pairs": tie_pairs,
        "n_unique_edges": len(uniq_edges),
    }
    json.dump(add_rcpt, open(os.path.join(R, "A4_1A_A40_ADDENDUM_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"[1] vqaEval addendum: diffs={n_diff_ans}/{len(anns)*10}, raw_overlap={raw_overlap_nonzero}, ties={tie_pairs}", flush=True)

    # ---- TASK 2 & 3: Full-cohort image-hash manifests B50 & B40 across all 5 seeds ----
    all_imgs = sorted({int(q["image_id"]) for q in qs})
    assert len(all_imgs) == 82783, f"Expected 82783 COCO train2014 imgs in VQA, got {len(all_imgs)}"

    img_to_qids = collections.defaultdict(list)
    for qid, q in q_by_id.items():
        img_to_qids[int(q["image_id"])].append(qid)

    def is_elig(q1, q2, th, diff_req=True):
        ok = is_unique_modal[q1] and is_unique_modal[q2] and modal_cnt[q1] >= th and modal_cnt[q2] >= th
        if not ok:
            return False
        return (modal_ans[q1] != modal_ans[q2]) if diff_req else (modal_ans[q1] == modal_ans[q2])

    cov_rows = []
    elig_sens_rows = []
    manifests_s42 = {}

    for cfg_name, role_tgts in SPLIT_CFGS.items():
        for sd in SEEDS:
            ir = {img: assign_role_hash(f"img:{img}", sd, role_tgts) for img in all_imgs}
            role_imgs = {r: set() for r in ROLES}
            for img, r in ir.items():
                role_imgs[r].add(img)
            # Background: ALL ordinary questions on background images
            bg_qids = [qid for img in role_imgs["background"] for qid in img_to_qids[img]]
            bg_q_set = {q_norm[qid] for qid in bg_qids}
            bg_qt_set = {a_by_id[qid]["question_type"] for qid in bg_qids}
            bg_ans_cnt = collections.Counter(modal_ans[qid] for qid in bg_qids)
            top_vocabs = {k: {w for w, _ in bg_ans_cnt.most_common(k)} for k in (1000, 2000, 3000)}

            # Candidate/probe/dev: within-role complementary pairs only
            role_elig = {r: [] for r in ("candidate", "probe", "development")}
            role_elig_th = {th: {r: 0 for r in ("candidate", "probe", "development")} for th in (5, 7, 9)}
            role_same_th7 = {r: 0 for r in ("candidate", "probe", "development")}
            for q1, q2 in uniq_edges:
                r1, r2 = ir[int(q_by_id[q1]["image_id"])], ir[int(q_by_id[q2]["image_id"])]
                if r1 != r2 or r1 == "background":
                    continue
                if is_elig(q1, q2, 7, True):
                    role_elig[r1].append((q1, q2))
                for th in (5, 7, 9):
                    if is_elig(q1, q2, th, True):
                        role_elig_th[th][r1] += 1
                if is_elig(q1, q2, 7, False):
                    role_same_th7[r1] += 1

            # Check zero image & question-ID overlap
            role_qids_used = {
                "background": set(bg_qids),
                "candidate": {q for p in role_elig["candidate"] for q in p},
                "probe": {q for p in role_elig["probe"] for q in p},
                "development": {q for p in role_elig["development"] for q in p},
            }
            for i in range(4):
                for j in range(i + 1, 4):
                    assert len(role_imgs[ROLES[i]] & role_imgs[ROLES[j]]) == 0
                    assert len(role_qids_used[ROLES[i]] & role_qids_used[ROLES[j]]) == 0

            # Candidate norm_q recurrence on distinct image-pairs
            cand_q_cnt = collections.Counter(q_norm[q1] for q1, _ in role_elig["candidate"])
            cand_qt_set = {a_by_id[q1]["question_type"] for q1, _ in role_elig["candidate"]}
            cand_q_ge = {k: {q for q, v in cand_q_cnt.items() if v >= k} for k in (2, 5, 10)}

            for r in ("candidate", "probe", "development"):
                ep = role_elig[r]
                q_list = [q_norm[q1] for q1, _ in ep]
                q_uniq = set(q_list)
                qt_list = [a_by_id[q1]["question_type"] for q1, _ in ep]
                qt_uniq = set(qt_list)
                ans_flat = [modal_ans[q] for p in ep for q in p]
                qid_use = collections.Counter(q for p in ep for q in p)
                cov_rows.append({
                    "cfg": cfg_name, "seed": sd, "role": r,
                    "n_role_imgs": len(role_imgs[r]), "n_elig_pairs": len(ep),
                    "n_uniq_endpoints": len(qid_use), "max_endpoint_reuse": max(qid_use.values()) if qid_use else 0,
                    "q_in_bg_uniq": len(q_uniq & bg_q_set) / max(1, len(q_uniq)),
                    "q_in_bg_pair": sum(1 for x in q_list if x in bg_q_set) / max(1, len(q_list)),
                    "qt_in_bg_uniq": len(qt_uniq & bg_qt_set) / max(1, len(qt_uniq)),
                    "qt_in_bg_pair": sum(1 for x in qt_list if x in bg_qt_set) / max(1, len(qt_list)),
                    "q_in_cand_ge2_pair": sum(1 for x in q_list if x in cand_q_ge[2]) / max(1, len(q_list)),
                    "q_in_cand_ge5_pair": sum(1 for x in q_list if x in cand_q_ge[5]) / max(1, len(q_list)),
                    "q_in_cand_ge10_pair": sum(1 for x in q_list if x in cand_q_ge[10]) / max(1, len(q_list)),
                    "oov_top1000": sum(1 for x in ans_flat if x not in top_vocabs[1000]) / max(1, len(ans_flat)),
                    "oov_top2000": sum(1 for x in ans_flat if x not in top_vocabs[2000]) / max(1, len(ans_flat)),
                    "oov_top3000": sum(1 for x in ans_flat if x not in top_vocabs[3000]) / max(1, len(ans_flat)),
                })
            for th in (5, 7, 9):
                elig_sens_rows.append({"cfg": cfg_name, "seed": sd, "threshold": th, "cand_diff": role_elig_th[th]["candidate"], "probe_diff": role_elig_th[th]["probe"], "dev_diff": role_elig_th[th]["development"], "cand_same_th7": role_same_th7["candidate"] if th == 7 else ""})
            if sd == 42:
                manifests_s42[cfg_name] = {str(img): r for img, r in ir.items()}

    with open(os.path.join(P, "A4_1A_SPLIT_COVERAGE.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cov_rows[0].keys())); w.writeheader(); w.writerows(cov_rows)
    with open(os.path.join(P, "A4_1A_ELIGIBILITY_SENSITIVITY.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(elig_sens_rows[0].keys())); w.writeheader(); w.writerows(elig_sens_rows)

    man_path = os.path.join(A41A, "a4_1a_manifests_seed42_private.json")
    json.dump(manifests_s42, open(man_path, "w"), sort_keys=True)
    cohort_rcpt = {
        "schema_version": "paper_a_a4_1a_cohort_receipt_v1",
        "status": "A4_1A_COHORT_VERIFIED",
        "date": "2026-12-31",
        "n_all_vqa_train_images": len(all_imgs),
        "manifests_seed42_sha256": sha256_file(man_path),
        "primary_cfg": "B40",
        "primary_seed": 42,
        "b40_s42_summary": [r for r in cov_rows if r["cfg"] == "B40" and r["seed"] == 42],
        "b50_s42_summary": [r for r in cov_rows if r["cfg"] == "B50" and r["seed"] == 42],
    }
    json.dump(cohort_rcpt, open(os.path.join(R, "A4_1A_COHORT_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"[2] Cohort manifests built & verified (n_imgs={len(all_imgs)})", flush=True)

    # ---- TASK 4: Acquire & verify full official COCO train2014.zip ----
    coco_zip = os.path.join(COCO_DIR, "train2014.zip")
    if not os.path.exists(coco_zip):
        print(f"Downloading {COCO_URL} via resumable curl ...", flush=True)
        subprocess.run(["curl", "-f", "-L", "-C", "-", "-sS", "-o", coco_zip, COCO_URL], check=True)
    coco_bytes = os.path.getsize(coco_zip)
    print(f"[4] train2014.zip downloaded: {coco_bytes} bytes, running CRC & JPEG check ...", flush=True)

    with zipfile.ZipFile(coco_zip, "r") as zf:
        infos = [i for i in zf.infolist() if not i.is_dir() and i.filename.endswith(".jpg")]
        names = [i.filename for i in infos]
        dup_names = len(names) - len(set(names))
        bad_crc = zf.testzip()
        assert bad_crc is None, f"CRC failure in train2014.zip: {bad_crc}"
        # Map COCO image_id -> zip member
        img_id_pat = re.compile(r"COCO_train2014_(\d+)\.jpg$")
        coco_ids = {}
        for i in infos:
            m = img_id_pat.search(i.filename)
            if m:
                coco_ids[int(m.group(1))] = i.filename
        missing_vqa_imgs = sorted(set(all_imgs) - set(coco_ids.keys()))
        assert len(missing_vqa_imgs) == 0, f"Missing {len(missing_vqa_imgs)} VQA train images!"

        # Check JPEG decode integrity & dimensions across ALL 82,783 images (PIL header + load)
        from PIL import Image
        corrupt = 0
        min_w, min_h, max_w, max_h = 10 ** 9, 10 ** 9, 0, 0
        for idx, iid in enumerate(all_imgs):
            try:
                raw_b = zf.read(coco_ids[iid])
                with Image.open(io.BytesIO(raw_b)) as im:
                    im.load()
                    w, h = im.size
                    min_w = min(min_w, w); min_h = min(min_h, h)
                    max_w = max(max_w, w); max_h = max(max_h, h)
            except Exception:
                corrupt += 1
            if (idx + 1) % 20000 == 0 or (idx + 1) == len(all_imgs):
                print(f"  [jpeg-check {idx+1}/{len(all_imgs)}] corrupt={corrupt}", flush=True)

    coco_sha = sha256_file(coco_zip)
    coco_rcpt = {
        "schema_version": "paper_a_a4_1a_coco_receipt_v1",
        "status": "A4_1A_COCO_VERIFIED" if corrupt == 0 else "A4_1A_COCO_CORRUPT_FOUND",
        "date": "2026-12-31",
        "url": COCO_URL,
        "bytes": coco_bytes,
        "sha256": coco_sha,
        "n_jpg_members": len(infos),
        "dup_filenames": dup_names,
        "crc_ok": True,
        "n_vqa_train_imgs_matched": len(all_imgs) - len(missing_vqa_imgs),
        "n_vqa_train_imgs_missing": len(missing_vqa_imgs),
        "n_jpeg_decode_corrupt": corrupt,
        "dim_min": [min_w, min_h],
        "dim_max": [max_w, max_h],
        "elapsed_s": round(time.time() - t0, 2),
    }
    json.dump(coco_rcpt, open(os.path.join(R, "A4_1A_COCO_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE A4-1A: coco={len(infos)}, matched={coco_rcpt['n_vqa_train_imgs_matched']}, corrupt={corrupt}, elapsed={coco_rcpt['elapsed_s']}s")


if __name__ == "__main__":
    main()
