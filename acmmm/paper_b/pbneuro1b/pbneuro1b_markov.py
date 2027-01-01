#!/usr/bin/env python3
"""PB-NEURO-1B Task 3 first-order Markov filtering with source-only transition estimates."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import pbneuro1b_common as B  # noqa: E402
import pbneuro1a_common as A  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "PB_NEURO1B_PROTOCOL_FROZEN.json"))
    args = ap.parse_args()
    t0 = time.time()
    B.verify_protocol_1b(Path(args.protocol))
    ids = A.split_subject_ids()
    off_s = A.load_offsets_and_counts("source_train", ids["source_train"])[2]
    lab_s = A.load_concat_labels("source_train", ids["source_train"]).astype(np.int64)
    on_s = A.load_onsets_concat("source_train", ids["source_train"])
    params = B.fit_markov_source(lab_s, off_s, on_s, alpha=B.MARKOV_SMOOTH_ALPHA)
    markov_dir = B.PRIVATE_OUT / "markov"
    markov_dir.mkdir(parents=True, exist_ok=True)
    np.savez(markov_dir / "markov_params.npz", T=params["T"], prior=params["prior"],
             counts_trans=params["counts_trans"], alpha=np.asarray([params["alpha"]]))
    out_root = B.PRIVATE_OUT / "runs"
    records = []
    split_info = {}
    for split in ("validation", "dev_test"):
        split_info[split] = {
            "disc_any": np.any(A.load_discontinuity_concat(split, ids[split]) > 0, axis=1).astype(bool),
            "offsets": A.load_offsets_and_counts(split, ids[split])[2],
        }
    for ck in B.CHECKPOINT_SEEDS:
        for ps in B.PROBE_SEEDS:
            val_out = {}
            dev_out = {}
            for split in ("validation", "dev_test"):
                c_path = A.PRIVATE_OUT / "runs" / f"ckpt_{ck}" / f"probe_seed_{ps}" / "C" / "predictions.npz"
                key = "val_probs" if split == "validation" else "dev_probs"
                q = np.load(c_path)[key].astype(np.float32)
                filtered = B.apply_markov_filter(q, params["T"], params["prior"],
                                                 split_info[split]["offsets"], split_info[split]["disc_any"])
                if split == "validation":
                    val_out = filtered
                else:
                    dev_out = filtered
            run_dir = out_root / f"ckpt_{ck}" / f"probe_seed_{ps}" / "Markov"
            run_dir.mkdir(parents=True, exist_ok=True)
            np.savez(run_dir / "predictions.npz", val_probs=val_out, dev_probs=dev_out)
            meta = {
                "arm": "Markov", "checkpoint_seed": int(ck), "probe_seed": int(ps),
                "emission_arm": "C", "emission_param_count": 2565,
                "transition_prior_param_count": 30, "param_count": 2595,
                "smooth_alpha": float(B.MARKOV_SMOOTH_ALPHA),
                "reset_rule": "subject start and any modality discontinuity epoch; reset posterior equals emission",
                "filter_rule": "prior_t=T@posterior_{t-1}; posterior_t ∝ prior_t*(q_t/source_prior); no double count",
                "elapsed_s": 0.0,
            }
            (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
            records.append({"arm": "Markov", "checkpoint_seed": ck, "probe_seed": ps,
                            "param_count": 2595, "pred_sha256": B.sha256_file(run_dir / "predictions.npz")})
    rec = {
        "schema": "pbneuro1b-markov-receipt-v1", "generated_utc": B.utcnow(),
        "elapsed_s": float(time.time() - t0), "smooth_alpha": float(B.MARKOV_SMOOTH_ALPHA),
        "transition_matrix": params["T"].tolist(), "source_prior": params["prior"].tolist(),
        "source_transition_counts": params["counts_trans"].astype(int).tolist(),
        "param_count": {"emission_C": 2565, "transition": 25, "prior": 5, "total": 2595},
        "records": records,
    }
    (B.PRIVATE_OUT / "receipts" / "markov_receipt.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps({"status": "MARKOV_COMPLETE", "elapsed_s": rec["elapsed_s"]}, indent=2))


if __name__ == "__main__":
    main()
