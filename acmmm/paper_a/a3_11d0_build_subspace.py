"""A3-11D0 Step 1 — Fit-only invertible attribute subspace construction (ZERO dev data in basis).

Computes speaker-centered, equally-weighted 4-class-mean orthonormal bases U (rank <= 3) via float64 SVD
on strictly the 4,800 unique B600 fitting recordings, separately for audio (PCA128) and video (std768),
and for command and color attributes, plus deterministic RAND4 (seed 202701) matching command rank.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import numpy as np

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B5A = os.path.join(DATA, "paper_a-a3_11b5a")
C2C = os.path.join(DATA, "paper_a-a3_11c2c")
D0 = os.path.join(DATA, "paper_a-a3_11d0")

CMD_CLASSES = ["bin", "lay", "place", "set"]
COL_CLASSES = ["blue", "green", "red", "white"]
RAND_SEED = 202701


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fit_subspace(X_fit: np.ndarray, spk_fit: np.ndarray, lbl_fit: np.ndarray, classes: list[str]) -> tuple[np.ndarray, np.ndarray, int]:
    """Speaker-center within fitting speakers, compute 4 equally-weighted class means, subtract grand mean, float64 SVD."""
    Xf = np.asarray(X_fit, dtype=np.float64)
    Xc = Xf.copy()
    for sp in sorted(set(spk_fit.tolist())):
        m = (spk_fit == sp)
        Xc[m] -= Xf[m].mean(axis=0, keepdims=True)
    means = np.stack([Xc[lbl_fit == cl].mean(axis=0) for cl in classes], axis=0)
    means -= means.mean(axis=0, keepdims=True)
    _, svals, Vt = np.linalg.svd(means, full_matrices=False)
    rank = int(np.sum(svals > 1e-10 * svals[0]))
    assert 1 <= rank <= 3, f"Invalid rank={rank}, svals={svals}"
    U = Vt[:rank].T  # (d, rank), orthonormal columns
    return U, svals, rank


def apply_gain(X: np.ndarray, U: np.ndarray, gamma: float) -> np.ndarray:
    if gamma == 1.0 or U is None:
        return np.asarray(X, dtype=np.float32)
    Xd = np.asarray(X, dtype=np.float64)
    proj = (Xd @ U) @ U.T
    return (Xd + (gamma - 1.0) * proj).astype(np.float32)


def principal_angles_deg(U1: np.ndarray, U2: np.ndarray) -> list[float]:
    sv = np.linalg.svd(U1.T @ U2, compute_uv=False)
    sv = np.clip(sv, -1.0, 1.0)
    return [float(math.degrees(math.acos(float(x)))) for x in sv]


def main() -> None:
    os.makedirs(D0, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    man = json.load(open(os.path.join(B5A, "nested_inventories_20fit_v2.json")))
    fb5 = np.load(os.path.join(B5A, "features", "b5a_all_features_private.npz"), allow_pickle=False)
    pre = np.load(os.path.join(C2C, "b600_preprocessing_private.npz"), allow_pickle=False)

    spks_arr = np.array([str(x) for x in fb5["spks"]])
    codes_arr = np.array([str(x) for x in fb5["codes"]])
    raw_media = {(r["spk"], r["code"]): r for r in man["recordings"].values()}

    b600 = man["inventories"]["B600"]
    b600_recs = {(b["spk"], rc["code"]) for b in b600 for cl in b["cells"].values() for rc in cl}
    dev_recs = {(b["spk"], rc["code"]) for b in man["dev_blocks"] for cl in b["cells"].values() for rc in cl}
    assert len(b600_recs) == 4800, f"Expected 4800 unique B600 recs, got {len(b600_recs)}"
    assert len(b600_recs & dev_recs) == 0, "Fit/dev overlap!"

    fit_mask = np.array([(s, c) in b600_recs for s, c in zip(spks_arr, codes_arr)])
    dev_mask = np.array([(s, c) in dev_recs for s, c in zip(spks_arr, codes_arr)])
    assert int(fit_mask.sum()) == 4800 and int(dev_mask.sum()) == 144

    # Preprocessed B600 features (NO further standardization/whitening/normalization!)
    A_raw = fb5["audio_4bin"].astype(np.float32)
    V_raw = fb5["video_mean"].astype(np.float32)
    A_f = (((A_raw - pre["a_mu"]) / pre["a_sd"]).astype(np.float64) @ pre["pca_vt128"].T).astype(np.float64)
    V_f = ((V_raw - pre["v_mu"]) / pre["v_sd"]).astype(np.float64)

    cmd_fit = np.array([raw_media[(s, c)]["cmd"] for s, c in zip(spks_arr[fit_mask], codes_arr[fit_mask])])
    col_fit = np.array([raw_media[(s, c)]["col"] for s, c in zip(spks_arr[fit_mask], codes_arr[fit_mask])])
    spk_fit = spks_arr[fit_mask]

    # Fit bases strictly on fit_mask (4,800 unique fitting recordings)
    U_a_cmd, sv_a_cmd, rk_a_cmd = fit_subspace(A_f[fit_mask], spk_fit, cmd_fit, CMD_CLASSES)
    U_a_col, sv_a_col, rk_a_col = fit_subspace(A_f[fit_mask], spk_fit, col_fit, COL_CLASSES)
    U_v_cmd, sv_v_cmd, rk_v_cmd = fit_subspace(V_f[fit_mask], spk_fit, cmd_fit, CMD_CLASSES)
    U_v_col, sv_v_col, rk_v_col = fit_subspace(V_f[fit_mask], spk_fit, col_fit, COL_CLASSES)

    # Deterministic RAND4 matching command rank per modality (independent RNG seed 202701)
    rng = np.random.default_rng(RAND_SEED)
    U_a_rand, _ = np.linalg.qr(rng.standard_normal((A_f.shape[1], rk_a_cmd)))
    U_v_rand, _ = np.linalg.qr(rng.standard_normal((V_f.shape[1], rk_v_cmd)))

    save_dict = {
        "U_a_cmd": U_a_cmd, "U_a_col": U_a_col, "U_a_rand": U_a_rand,
        "U_v_cmd": U_v_cmd, "U_v_col": U_v_col, "U_v_rand": U_v_rand,
        "sv_a_cmd": sv_a_cmd, "sv_a_col": sv_a_col,
        "sv_v_cmd": sv_v_cmd, "sv_v_col": sv_v_col,
        "fit_mask": fit_mask, "dev_mask": dev_mask,
    }
    out_npz = os.path.join(D0, "d0_subspaces_private.npz")
    np.savez_compressed(out_npz, **save_dict)
    sub_sha = sha256_file(out_npz)

    geo_rows = []
    for mod, X_all, U_cmd, U_col, U_rnd, sv_cmd, sv_col in (
        ("audio", A_f, U_a_cmd, U_a_col, U_a_rand, sv_a_cmd, sv_a_col),
        ("video", V_f, U_v_cmd, U_v_col, U_v_rand, sv_v_cmd, sv_v_col),
    ):
        for name, U, sv in (("cmd", U_cmd, sv_cmd), ("col", U_col, sv_col), ("rand", U_rnd, None)):
            P_mat = U @ U.T
            sym_err = float(np.max(np.abs(P_mat - P_mat.T)))
            idem_err = float(np.max(np.abs(P_mat @ P_mat - P_mat)))
            orth_err = float(np.max(np.abs(U.T @ U - np.eye(U.shape[1]))))
            # Check inverse recovery at gamma=4 (and 8 for cmd)
            g_test = 8.0 if name == "cmd" else 4.0
            Xf = X_all[fit_mask]
            Xd = X_all[dev_mask]
            X_tr = Xf + (g_test - 1.0) * (Xf @ U) @ U.T
            X_inv = X_tr + (1.0 / g_test - 1.0) * (X_tr @ U) @ U.T
            inv_err = float(np.max(np.abs(X_inv - Xf)))
            ef_fit = float(np.sum((Xf @ U) ** 2) / np.sum(Xf ** 2))
            ef_dev = float(np.sum((Xd @ U) ** 2) / np.sum(Xd ** 2))
            geo_rows.append({
                "modality": mod, "basis": name, "dim": X_all.shape[1], "rank": U.shape[1],
                "orth_err": orth_err, "sym_err": sym_err, "idem_err": idem_err,
                "inv_recovery_err_float64": inv_err,
                "energy_frac_fit": ef_fit, "energy_frac_dev": ef_dev,
                "sv_0": float(sv[0]) if sv is not None else "",
                "sv_1": float(sv[1]) if sv is not None else "",
                "sv_2": float(sv[2]) if sv is not None else "",
            })

    pa_a = principal_angles_deg(U_a_cmd, U_a_col)
    pa_v = principal_angles_deg(U_v_cmd, U_v_col)
    pa_ar = principal_angles_deg(U_a_cmd, U_a_rand)
    pa_vr = principal_angles_deg(U_v_cmd, U_v_rand)

    with open(os.path.join(P, "A3_11D0_GEOMETRY_TABLE.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(geo_rows[0].keys()))
        w.writeheader()
        w.writerows(geo_rows)

    rcpt = {
        "schema_version": "paper_a_a3_11d0_geometry_receipt_v1",
        "status": "A3_11D0_SUBSPACES_VERIFIED",
        "date": "2026-12-30",
        "subspaces_sha256": sub_sha,
        "n_fit_unique_recordings": int(fit_mask.sum()),
        "n_dev_unique_recordings": int(dev_mask.sum()),
        "fit_dev_overlap": 0,
        "rand_seed": RAND_SEED,
        "privileged_annotation_use": "Fit-only cmd/col word labels on 4,800 B600 recordings; zero dev data in basis estimation.",
        "further_normalization_applied": False,
        "principal_angles_deg": {
            "audio_cmd_vs_col": pa_a,
            "video_cmd_vs_col": pa_v,
            "audio_cmd_vs_rand": pa_ar,
            "video_cmd_vs_rand": pa_vr,
        },
        "geometry_rows": geo_rows,
    }
    json.dump(rcpt, open(os.path.join(R, "A3_11D0_GEOMETRY_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE subspaces: sha={sub_sha[:12]}..., pa_a={[round(x,2) for x in pa_a]}, pa_v={[round(x,2) for x in pa_v]}")


if __name__ == "__main__":
    main()
