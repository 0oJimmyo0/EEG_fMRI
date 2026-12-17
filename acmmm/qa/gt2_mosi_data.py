"""GT-2: Official MultiBench CMU-MOSI loader (train/valid only; test sealed) & Task C controls."""

from __future__ import annotations

import copy
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score

from acmmm.qa.gt1_benchmark import require_official_kd


MOSI_RAW_PATH = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/gt2-mosi/mosi_raw.pkl"
)
GT2_SEEDS = (0, 1, 2, 3, 4)
GT2_CORRUPTION_RATES = (0.0, 0.50, 1.0)
GT2_CONDITIONS = (
    "within_segment_mismatch",
    "cross_segment_mismatch",
    "corrupted_segment_membership",
)


@dataclass
class MOSISplit:
    name: str
    x_text: np.ndarray        # (N_inst, 300)
    x_audio: np.ndarray       # (N_inst, 74)
    y_inst: np.ndarray        # (N_inst,)
    seg_id: np.ndarray        # (N_inst,) integer segment index
    video_id: np.ndarray      # (N_inst,) string video id
    orig_time_idx: np.ndarray # (N_inst,) 0..49
    seg_y: np.ndarray         # (N_seg,)
    seg_video_id: np.ndarray  # (N_seg,)
    seg_len: np.ndarray       # (N_seg,)


def _extract_valid_instances(raw_split: dict[str, Any], video_filter: set[str], name: str, seg_offset: int = 0) -> MOSISplit:
    """Extract word-aligned valid temporal instances for selected videos only."""
    text_all = np.asarray(raw_split["text"], dtype=np.float32)
    audio_all = np.asarray(raw_split["audio"], dtype=np.float32)
    audio_all = np.where(np.isfinite(audio_all), audio_all, 0.0)
    labels_all = np.asarray(raw_split["labels"], dtype=np.float32).reshape(-1)
    ids_all = [str(x) for x in raw_split["id"]]

    x_t_list, x_a_list, y_i_list, seg_i_list, vid_i_list, t_idx_list = [], [], [], [], [], []
    seg_y_list, seg_v_list, seg_l_list = [], [], []

    seg_counter = seg_offset
    for s_idx, raw_id in enumerate(ids_all):
        vid = raw_id.split("[")[0]
        if vid not in video_filter:
            continue
        t_seq = text_all[s_idx]
        a_seq = audio_all[s_idx]
        valid_t = np.where(np.abs(t_seq).sum(axis=1) > 0.0)[0]
        if len(valid_t) == 0:
            continue
        # Official MultiBench _get_class: > 0 -> 1, <= 0 -> 0
        y_bin = int(1 if labels_all[s_idx] > 0.0 else 0)
        for t in valid_t:
            x_t_list.append(t_seq[t])
            x_a_list.append(a_seq[t])
            y_i_list.append(y_bin)
            seg_i_list.append(seg_counter)
            vid_i_list.append(vid)
            t_idx_list.append(int(t))
        seg_y_list.append(y_bin)
        seg_v_list.append(vid)
        seg_l_list.append(len(valid_t))
        seg_counter += 1

    return MOSISplit(
        name=name,
        x_text=np.stack(x_t_list, axis=0).astype(np.float32),
        x_audio=np.stack(x_a_list, axis=0).astype(np.float32),
        y_inst=np.asarray(y_i_list, dtype=np.int64),
        seg_id=np.asarray(seg_i_list, dtype=np.int64),
        video_id=np.asarray(vid_i_list),
        orig_time_idx=np.asarray(t_idx_list, dtype=np.int64),
        seg_y=np.asarray(seg_y_list, dtype=np.int64),
        seg_video_id=np.asarray(seg_v_list),
        seg_len=np.asarray(seg_l_list, dtype=np.int64),
    )


def load_mosi_dev_splits(path: Path = MOSI_RAW_PATH) -> dict[str, MOSISplit]:
    """Load official train/valid ONLY (test sealed) and split train by video ID."""
    with open(path, "rb") as f:
        raw = pickle.load(f)
    # Never access raw["test"]
    train_raw = raw["train"]
    valid_raw = raw["valid"]

    train_vids = sorted({str(x).split("[")[0] for x in train_raw["id"]})
    valid_vids = sorted({str(x).split("[")[0] for x in valid_raw["id"]})

    t_vids = {v for i, v in enumerate(train_vids) if (i % 10) in (0, 1, 2, 3, 4)}
    s_vids = {v for i, v in enumerate(train_vids) if (i % 10) in (5, 6, 7)}
    d_vids = {v for i, v in enumerate(train_vids) if (i % 10) in (8, 9)}

    assert len(t_vids & s_vids) == 0 and len(t_vids & d_vids) == 0 and len(s_vids & d_vids) == 0
    assert len(set(train_vids) & set(valid_vids)) == 0

    sp_t = _extract_valid_instances(train_raw, t_vids, "teacher_train", seg_offset=0)
    off1 = int(sp_t.seg_id.max()) + 1
    sp_s = _extract_valid_instances(train_raw, s_vids, "student_train", seg_offset=off1)
    off2 = int(sp_s.seg_id.max()) + 1
    sp_d = _extract_valid_instances(train_raw, d_vids, "dev_val", seg_offset=off2)
    off3 = int(sp_d.seg_id.max()) + 1
    sp_v = _extract_valid_instances(valid_raw, set(valid_vids), "valid", seg_offset=off3)
    return {"teacher_train": sp_t, "student_train": sp_s, "dev_val": sp_d, "valid": sp_v}


class MOSIMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 64, n_classes: int = 2) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)))


def aggregate_segment_probs(probs_inst: np.ndarray, seg_id: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate instance probabilities to opinion-segment level in sorted seg_id order."""
    uniq = np.unique(seg_id)
    seg_probs = np.stack([probs_inst[seg_id == s].mean(axis=0) for s in uniq], axis=0)
    return uniq, seg_probs


def segment_metrics(probs_inst: np.ndarray, seg_id: np.ndarray, seg_y: np.ndarray) -> dict[str, float]:
    """Compute segment-level balanced accuracy and macro-F1."""
    _, seg_probs = aggregate_segment_probs(probs_inst, seg_id)
    preds = seg_probs.argmax(axis=1)
    return {
        "bacc": float(balanced_accuracy_score(seg_y, preds)),
        "macro_f1": float(f1_score(seg_y, preds, average="macro")),
    }


def _std_fit_apply(tr: np.ndarray, *others: np.ndarray) -> tuple[np.ndarray, ...]:
    mean = tr.mean(axis=0, keepdims=True)
    std = np.maximum(tr.std(axis=0, keepdims=True), 1e-6)
    return tuple(((a - mean) / std).astype(np.float32) for a in (tr, *others))


def _train_mlp_seg_select(
    x_tr: np.ndarray,
    y_tr_inst: np.ndarray,
    x_val: np.ndarray,
    seg_id_val: np.ndarray,
    seg_y_val: np.ndarray,
    *,
    seed: int = 0,
    epochs: int = 60,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> MOSIMLP:
    torch.manual_seed(seed)
    model = MOSIMLP(in_dim=x_tr.shape[1], hidden_dim=64, n_classes=2)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    xt = torch.from_numpy(x_tr)
    yt = torch.from_numpy(y_tr_inst)
    xv = torch.from_numpy(x_val)

    best_bacc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(xt), yt)
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            probs_v = F.softmax(model(xv), dim=1).numpy()
        bacc = segment_metrics(probs_v, seg_id_val, seg_y_val)["bacc"]
        if bacc > best_bacc:
            best_bacc = bacc
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    return model


def run_task_c_positive_controls(splits: dict[str, MOSISplit]) -> dict[str, Any]:
    """Run Task C positive controls BEFORE any cross-modal transfer."""
    t_sp, s_sp, d_sp, v_sp = splits["teacher_train"], splits["student_train"], splits["dev_val"], splits["valid"]

    xt_tr, xt_d, xt_v = _std_fit_apply(t_sp.x_text, d_sp.x_text, v_sp.x_text)
    xa_tr, xa_d, xa_v = _std_fit_apply(s_sp.x_audio, d_sp.x_audio, v_sp.x_audio)

    # 1. Teacher-only (text) linear & MLP
    t_lr = LogisticRegression(C=0.1, max_iter=1000).fit(xt_tr, t_sp.y_inst)
    t_lr_v = segment_metrics(t_lr.predict_proba(xt_v), v_sp.seg_id, v_sp.seg_y)
    t_mlp = _train_mlp_seg_select(xt_tr, t_sp.y_inst, xt_d, d_sp.seg_id, d_sp.seg_y, seed=0)
    with torch.no_grad():
        t_mlp_d = segment_metrics(F.softmax(t_mlp(torch.from_numpy(xt_d)), dim=1).numpy(), d_sp.seg_id, d_sp.seg_y)
        t_mlp_v = segment_metrics(F.softmax(t_mlp(torch.from_numpy(xt_v)), dim=1).numpy(), v_sp.seg_id, v_sp.seg_y)

    # 2. Student-only (audio) instance & segment-pooled linear & MLP
    a_lr = LogisticRegression(C=0.1, max_iter=1000).fit(xa_tr, s_sp.y_inst)
    a_lr_v = segment_metrics(a_lr.predict_proba(xa_v), v_sp.seg_id, v_sp.seg_y)
    a_mlp = _train_mlp_seg_select(xa_tr, s_sp.y_inst, xa_d, d_sp.seg_id, d_sp.seg_y, seed=0)
    with torch.no_grad():
        a_mlp_v = segment_metrics(F.softmax(a_mlp(torch.from_numpy(xa_v)), dim=1).numpy(), v_sp.seg_id, v_sp.seg_y)

    # Segment-level student readout (mean-pooled audio per segment)
    _, seg_xa_tr = aggregate_segment_probs(xa_tr, s_sp.seg_id)
    _, seg_xa_v = aggregate_segment_probs(xa_v, v_sp.seg_id)
    a_seg_lr = LogisticRegression(C=0.1, max_iter=1000).fit(seg_xa_tr, s_sp.seg_y)
    a_seg_v = {
        "bacc": float(balanced_accuracy_score(v_sp.seg_y, a_seg_lr.predict(seg_xa_v))),
        "macro_f1": float(f1_score(v_sp.seg_y, a_seg_lr.predict(seg_xa_v), average="macro")),
    }

    # 3. Label-shuffled & identity-only (segment length) controls
    rng = np.random.default_rng(12345)
    y_shuf = t_sp.y_inst.copy()
    rng.shuffle(y_shuf)
    shuf_lr = LogisticRegression(C=0.1, max_iter=1000).fit(xt_tr, y_shuf)
    shuf_v = segment_metrics(shuf_lr.predict_proba(xt_v), v_sp.seg_id, v_sp.seg_y)

    len_tr = s_sp.seg_len.reshape(-1, 1).astype(np.float32)
    len_v = v_sp.seg_len.reshape(-1, 1).astype(np.float32)
    id_lr = LogisticRegression(max_iter=500).fit(len_tr, s_sp.seg_y)
    id_v = {
        "bacc": float(balanced_accuracy_score(v_sp.seg_y, id_lr.predict(len_v))),
        "macro_f1": float(f1_score(v_sp.seg_y, id_lr.predict(len_v), average="macro")),
    }

    pass_teacher = max(t_lr_v["bacc"], t_mlp_v["bacc"]) >= 0.65
    pass_student = max(a_lr_v["bacc"], a_mlp_v["bacc"], a_seg_v["bacc"]) >= 0.55

    return {
        "splits": {k: {"n_inst": len(v.y_inst), "n_seg": len(v.seg_y), "n_vid": len(np.unique(v.seg_video_id))} for k, v in splits.items()},
        "teacher_lr_valid": t_lr_v,
        "teacher_mlp_dev_val": t_mlp_d,
        "teacher_mlp_valid": t_mlp_v,
        "student_inst_lr_valid": a_lr_v,
        "student_inst_mlp_valid": a_mlp_v,
        "student_seg_lr_valid": a_seg_v,
        "label_shuffled_valid": shuf_v,
        "identity_len_valid": id_v,
        "pass_teacher_gate": pass_teacher,
        "pass_student_gate": pass_student,
        "pass_positive_controls": pass_teacher and pass_student,
    }


if __name__ == "__main__":
    import json
    sp = load_mosi_dev_splits()
    res = run_task_c_positive_controls(sp)
    print(json.dumps(res, indent=2))
