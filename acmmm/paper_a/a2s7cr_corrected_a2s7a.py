"""Recompute A2-S7A mechanism summaries with corrected A2-S6B D4 cases only."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from acmmm.paper_a import a2s7cr_common as r


def main() -> None:
    stage = r.stage()
    hist = r.SOURCE_A2S6B_STAGE
    corr = stage / "a2s6b_v2"
    virt_src = stage / "a2s7a_v2" / "virtual_source_a2s6b"
    virt_rec = stage / "a2s7a_v2" / "virtual_receipts"
    (virt_src / "models_v1").mkdir(parents=True, exist_ok=True)
    (virt_src / "experiments_v1").mkdir(parents=True, exist_ok=True)
    if virt_rec.exists():
        shutil.rmtree(virt_rec)
    virt_rec.mkdir(parents=True, exist_ok=True)
    def link(src: Path, dst: Path):
        if dst.is_symlink() or dst.exists():
            if dst.is_symlink() or dst.is_file():
                dst.unlink()
            else:
                shutil.rmtree(dst)
        dst.symlink_to(src)
    link(hist / "models_v1/supervised", virt_src / "models_v1/supervised")
    link(hist / "models_v1/d4", virt_src / "models_v1/d4")
    link(corr / "projection_cases_v2", virt_src / "experiments_v1/projection_cases")
    link(corr / "projection_meta_v2", virt_src / "experiments_v1/projection_meta")
    link(corr / "statistical_results_v2_private.json",
         virt_src / "experiments_v1/statistical_results_private_v1.json")
    for p in sorted(r.PUBLIC_RECEIPT_DIR.glob("*.json")):
        if p.name == "A2S7A_MECHANISM_RESULTS_RECEIPT.json":
            continue
        link(p, virt_rec / p.name)
    corr_pub = r.PUBLIC_RECEIPT_DIR / "A2S7CR_CORRECTED_A2S6B_STATISTICAL_RESULTS_RECEIPT.json"
    link(corr_pub, virt_rec / "A2S6B_STATISTICAL_RESULTS_RECEIPT.json")
    os.environ["A2S7A_STAGE"] = str(stage / "a2s7a_v2")
    from acmmm.paper_a import a2s7a_common as c7a
    c7a.SOURCE_A2S6B_STAGE = virt_src
    c7a.PUBLIC_RECEIPT_DIR = virt_rec
    from acmmm.paper_a import a2s7a_mechanism as mech
    mech.main()
    src = virt_rec / "A2S7A_MECHANISM_RESULTS_RECEIPT.json"
    if not src.is_file():
        raise RuntimeError("A2-S7A corrected mechanism receipt missing")
    out = r.PUBLIC_RECEIPT_DIR / "A2S7CR_CORRECTED_A2S7A_MECHANISM_RESULTS_RECEIPT.json"
    data = r.read_json(src)
    data["schema_version"] = "paper_a_a2s7cr_corrected_a2s7a_mechanism_results_receipt_v2"
    data["correction_version"] = "a2s7cr_d4_v2"
    data["historical_receipt_sha256"] = r.sha_file(r.PUBLIC_RECEIPT_DIR / "A2S7A_MECHANISM_RESULTS_RECEIPT.json")
    data["note"] = "Full A2-S7A mechanism recomputation with corrected A2-S6B D4 cases; D1-D3/FULL and A2-S6A unchanged."
    r.write_json(out, data)
    print(json.dumps({"status": data.get("status"), "out": str(out), "sha256": r.sha_file(out)}))


if __name__ == "__main__":
    main()
