"""A3-11D1 Step 1 — Fit-only energy-matched geometry controls (CMD8_NORM, GLOBAL8).

For each modality separately on the 4,800 unique B600 fitting recordings:
  Z = CMD8(X)
  c = ||Z_fit||_F / ||X_fit||_F
  CMD8_NORM = Z / c
  GLOBAL8   = c * X
Zero dev data in scalar estimation; no samplewise normalization or additional standardization.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import numpy as np

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B5A = os.path.join(DATA, "paper_a-a3_11b5a")
C2C = os.path.join(DATA, "paper_a-a3_11c2c")
D0 = os.path.join(DATA, "paper_a-a3_11d0")
D1 = os.path.join(DATA, "paper_a-a3_11d1")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    os.makedirs(D1, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    man = json.load(open(os.path.join(B5A, "nested_inventories_20fit_v2.json")))
    fb5 = np.load(os.path.join(B5A, "features", "b5a_all_features_private.npz"), allow_pickle=False)
    pre = np.load(os.path.join(C2C, "b600_preprocessing_private.npz"), allow_pickle=False)
    sub = np.load(os.path.join(D0, "d0_subspaces_private.npz"), allow_pickle=False)

    spks_arr = np.array([str(x) for x in fb5["spks"]])
    codes_arr = np.array([str(x) for x in fb5["codes"]])
    b600_recs = {(b["spk"], rc["code"]) for b in man["inventories"]["B600"] for cl in b["cells"].values() for rc in cl}
    dev_recs = {(b["spk"], rc["code"]) for b in man["dev_blocks"] for cl in b["cells"].values() for rc in cl}
    fit_mask = np.array([(s, c) in b600_recs for s, c in zip(spks_arr, codes_arr)])
    dev_mask = np.array([(s, c) in dev_recs for s, c in zip(spks_arr, codes_arr)])
    assert int(fit_mask.sum()) == 4800 and int(dev_mask.sum()) == 144 and int((fit_mask & dev_mask).sum()) == 0

    A_raw, V_raw = fb5["audio_4bin"].astype(np.float32), fb5["video_mean"].astype(np.float32)
    A_base = (((A_raw - pre["a_mu"]) / pre["a_sd"]).astype(np.float64) @ pre["pca_vt128"].T).astype(np.float64)
    V_base = ((V_raw - pre["v_mu"]) / pre["v_sd"]).astype(np.float64)

    geo_rows = []
    scalars = {}
    for mod, X, U in (("audio", A_base, sub["U_a_cmd"]), ("video", V_base, sub["U_v_cmd"])):
        Z = X + 7.0 * ((X @ U) @ U.T)
        norm_X_fit = float(np.linalg.norm(X[fit_mask], ord="fro"))
        norm_Z_fit = float(np.linalg.norm(Z[fit_mask], ord="fro"))
        c = norm_Z_fit / norm_X_fit
        Z_norm = Z / c
        G8 = c * X
        scalars[f"c_{mod[0]}"] = np.array(c, dtype=np.float64)

        # Invertibility check: CMD8_NORM^-1(Z_norm) = (c * Z_norm) + (1/8 - 1) * ((c*Z_norm) U) U^T
        Z_rec = c * Z_norm
        X_rec_from_zn = Z_rec + (1.0 / 8.0 - 1.0) * ((Z_rec @ U) @ U.T)
        X_rec_from_g8 = G8 / c
        inv_zn_err = float(np.max(np.abs(X_rec_from_zn[fit_mask] - X[fit_mask])))
        inv_g8_err = float(np.max(np.abs(X_rec_from_g8[fit_mask] - X[fit_mask])))

        for nm, arr in (("BASE", X), ("CMD8", Z), ("CMD8_NORM", Z_norm), ("GLOBAL8", G8)):
            geo_rows.append({
                "modality": mod, "arm": nm, "dim": X.shape[1], "c_scalar": c,
                "fro_fit": float(np.linalg.norm(arr[fit_mask], ord="fro")),
                "fro_dev": float(np.linalg.norm(arr[dev_mask], ord="fro")),
                "cmd_energy_frac_fit": float(np.sum((arr[fit_mask] @ U) ** 2) / np.sum(arr[fit_mask] ** 2)),
                "cmd_energy_frac_dev": float(np.sum((arr[dev_mask] @ U) ** 2) / np.sum(arr[dev_mask] ** 2)),
                "inv_err_fit": inv_zn_err if nm == "CMD8_NORM" else (inv_g8_err if nm == "GLOBAL8" else 0.0),
            })

        assert abs(float(np.linalg.norm(Z_norm[fit_mask], ord="fro")) - norm_X_fit) <= 1e-12 * norm_X_fit
        assert abs(float(np.linalg.norm(G8[fit_mask], ord="fro")) - norm_Z_fit) <= 1e-12 * norm_Z_fit

    out_npz = os.path.join(D1, "d1_energy_controls_private.npz")
    np.savez_compressed(out_npz, c_a=scalars["c_a"], c_v=scalars["c_v"], fit_mask=fit_mask, dev_mask=dev_mask)
    ec_sha = sha256_file(out_npz)

    with open(os.path.join(P, "A3_11D1_GEOMETRY_TABLE.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(geo_rows[0].keys())); w.writeheader(); w.writerows(geo_rows)

    rcpt = {
        "schema_version": "paper_a_a3_11d1_geometry_receipt_v1",
        "status": "A3_11D1_ENERGY_CONTROLS_VERIFIED",
        "date": "2026-12-30",
        "c_audio": float(scalars["c_a"]),
        "c_video": float(scalars["c_v"]),
        "energy_controls_sha256": ec_sha,
        "d0_subspaces_sha256": sha256_file(os.path.join(D0, "d0_subspaces_private.npz")),
        "n_fit_unique_recordings": int(fit_mask.sum()),
        "n_dev_unique_recordings": int(dev_mask.sum()),
        "fit_dev_overlap": 0,
        "geometry_rows": geo_rows,
    }
    json.dump(rcpt, open(os.path.join(R, "A3_11D1_GEOMETRY_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE D1 energy controls: c_a={float(scalars['c_a']):.6f}, c_v={float(scalars['c_v']):.6f}, sha={ec_sha[:12]}...")


if __name__ == "__main__":
    main()
