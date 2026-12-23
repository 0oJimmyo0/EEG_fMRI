#!/usr/bin/env python3
"""ICME-R11G selective acquirer for ds002725_screen_02..19 (frozen R11C order).

Modes:
  --mode eeg  : full ClassicalMusic EDF + 5 metadata sidecars + 16KB BOLD gzip header
  --mode fmri : full ClassicalMusic BOLD + T1w + T1w.json (only for EEG-eligible candidates)
Never touches Pilot B or ds002725_screen_01. Public stdout is alias/bytes only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time
import urllib.parse
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from r11g_common import PRIV, PRIV_R11B, check_freeze, md5_file, sha256_file, utc  # noqa: E402

BASE = "https://s3.amazonaws.com/openneuro.org/"
MAX_COMBINED_PAYLOAD = 25_000_000_000


def download_url(url: str, dest: pathlib.Path, byte_range: str | None = None, tries: int = 4) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for k in range(tries):
        try:
            headers = {"User-Agent": "icme-r11g-acquire/1.0"}
            if byte_range is not None:
                headers["Range"] = byte_range
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=180) as r, open(dest, "wb") as f:
                for blk in iter(lambda: r.read(1 << 20), b""):
                    f.write(blk)
            return
        except Exception as e:
            last = e
            time.sleep(2.0 * (k + 1))
    raise RuntimeError(f"download failed after {tries} tries: {last!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", required=True)
    ap.add_argument("--mode", required=True, choices=["eeg", "fmri"])
    args = ap.parse_args()
    alias = args.alias
    cfg, _ = check_freeze()
    if alias not in cfg["datasets"]["ds002725"]["unattempted_aliases"]:
        raise SystemExit(f"alias {alias} not in R11G allowed unattempted ds002725 aliases")

    order = json.loads((PRIV_R11B / "outputs/r11c_order_private.json").read_text())
    inv = json.loads((PRIV_R11B / "metadata/ds002725/ds002725_inventory.json").read_text())
    sub = order["participant_by_public_alias"][alias]
    prefix = f"ds002725/{sub}/"
    sub_items = [x for x in inv if x["key"].startswith(prefix)]

    eeg_suffixes = ("_task-classicalMusic_eeg.edf", "_task-classicalMusic_channels.tsv",
                    "_task-classicalMusic_eeg.json", "_task-classicalMusic_events.tsv",
                    "_task-classicalMusic_events.json")
    eeg_meta = [x for x in sub_items if "/eeg/" in x["key"] and x["key"].endswith(eeg_suffixes)]
    bold_json = [x for x in sub_items if "/func/" in x["key"] and x["key"].endswith("_task-classicalMusic_bold.json")]
    bold_full = [x for x in sub_items if "/func/" in x["key"] and x["key"].endswith("_task-classicalMusic_bold.nii.gz")]
    t1_items = [x for x in sub_items if "/anat/" in x["key"] and x["key"].endswith(("_T1w.nii.gz", "_T1w.json"))]
    assert len(eeg_meta) == 5 and len(bold_json) == 1 and len(bold_full) == 1 and len(t1_items) in (1, 2), (
        len(eeg_meta), len(bold_json), len(bold_full), len(t1_items)
    )

    root = PRIV / "payload/ds002725" / alias / sub
    root.mkdir(parents=True, exist_ok=True)
    receipt_dir = PRIV / "receipts/ds002725"
    receipt_dir.mkdir(parents=True, exist_ok=True)
    rpath = receipt_dir / f"{alias}_{args.mode}_acquisition_private.json"
    if rpath.exists():
        old = json.loads(rpath.read_text())
        if old.get("verified_all") and all((root / o["rel"]).exists() and (root / o["rel"]).stat().st_size == o["size"] for o in old["objects"]):
            print(json.dumps({"alias": alias, "mode": args.mode, "status": "CACHED_VERIFIED", "bytes": old["total_bytes"]}))
            return

    t0 = time.time()
    recs = []
    total = 0

    def fetch_one(item):
        nonlocal total
        rel = item["key"].split(prefix, 1)[1]
        dest = root / rel
        sz = int(item["size"])
        etag = item.get("etag", "").strip('"')
        if not (dest.exists() and dest.stat().st_size == sz):
            url = BASE + urllib.parse.quote(item["key"], safe="/")
            download_url(url, dest)
        got_sz = dest.stat().st_size
        if got_sz != sz:
            raise RuntimeError(f"size mismatch {rel}: {got_sz} != {sz}")
        got_md5 = md5_file(dest)
        simple_ok = ("-" not in etag) and (got_md5 == etag)
        rec = {
            "rel": rel, "size": got_sz, "md5": got_md5, "sha256": sha256_file(dest),
            "etag_simple_md5_verified": bool(simple_ok), "multipart_etag": ("-" in etag),
        }
        recs.append(rec)
        total += got_sz

    if args.mode == "eeg":
        for it in eeg_meta + bold_json:
            fetch_one(it)
        hx = bold_full[0]
        relh = hx["key"].split(prefix, 1)[1] + ".head16384"
        desth = root / relh
        if not (desth.exists() and desth.stat().st_size == 16384):
            url = BASE + urllib.parse.quote(hx["key"], safe="/")
            download_url(url, desth, byte_range="bytes=0-16383")
        hsz = desth.stat().st_size
        if hsz != 16384:
            raise RuntimeError(f"header size mismatch {relh}: {hsz}")
        recs.append({"rel": relh, "size": hsz, "md5": md5_file(desth), "sha256": sha256_file(desth), "partial_header_16k": True})
        total += hsz
    else:
        # Gate: require EEG screening receipt showing signal-integrity pass & B180 support pass
        met_p = PRIV / "outputs/eeg" / alias / "eeg_stage_metrics_private.json"
        if not met_p.exists():
            raise SystemExit(f"REFUSING fmri acquisition for {alias}: EEG screen metrics missing")
        met = json.loads(met_p.read_text())
        if not (met.get("signal_integrity_pass") and met.get("support", {}).get("B180", {}).get("N3_60")):
            raise SystemExit(f"REFUSING fmri acquisition for {alias}: did not pass EEG signal integrity + B180")
        for it in bold_full + t1_items:
            fetch_one(it)

    receipt = {
        "schema": "icme-r11g-ds002725-acq-private-v1",
        "alias": alias, "mode": args.mode, "created_utc": utc(),
        "dataset": "ds002725", "version": "1.0.0",
        "snapshot_commit": cfg["datasets"]["ds002725"]["snapshot_commit"],
        "objects_count": len(recs), "total_bytes": total,
        "elapsed_seconds": round(time.time() - t0, 2),
        "verified_all": True, "objects": recs,
    }
    rpath.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"alias": alias, "mode": args.mode, "status": "ACQUIRED_VERIFIED",
                      "objects": len(recs), "bytes": total, "elapsed_s": receipt["elapsed_seconds"]}))


if __name__ == "__main__":
    main()
