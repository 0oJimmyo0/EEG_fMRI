#!/usr/bin/env python3
"""PB-R1D reporting-only CSV writer from completed PB_R1D_RESULTS.json.

The frozen production aggregator wrote the full results JSON and private
participant means, then failed in its CSV iteration due to treating a nested
cell_aggregate key as flat. This reporting-only script emits the same intended
CSV from the verified results JSON without changing any estimate or output JSON.
"""
from __future__ import annotations

import csv
import json
import os
import sys

import pbr1d_common as C


def main():
    res = C.load_json(os.path.join(C.PUBLIC_ROOT, "PB_R1D_RESULTS.json"))
    csv_path = os.path.join(C.PUBLIC_ROOT, "CMJ_PBR1D_COMPARISON_TABLE.csv")
    cols = ["record_type", "category", "condition_key", "teacher_representation",
            "student_representation", "arm", "control_arm", "metric", "class_id", "field",
            "mean", "std", "sem", "median", "min", "max", "n_participants", "diff_mean",
            "ci95_low", "ci95_high", "positive", "negative", "zero", "comparison_index", "notes"]
    rows = []

    def row(**kw):
        r = {c: "" for c in cols}
        r.update(kw)
        return r

    cell_agg = res["cell_aggregate"]
    for cond in C.CONDITIONS:
        for trep in C.TEACHERS:
            for srep in C.STUDENTS:
                for arm in C.ARMS:
                    obj = cell_agg[cond][trep][srep][arm]
                    for metric in C.CELL_SCALAR_METRICS:
                        st = obj["metrics"][metric]
                        rows.append(row(
                            record_type="cell_metric",
                            category="continuous_19class" if metric in C.CONTINUOUS_METRICS else "restricted_foreground",
                            condition_key=cond, teacher_representation=trep, student_representation=srep,
                            arm=arm, metric=metric, mean=st["mean"], std=st["std"], sem=st["sem"],
                            median=st["median"], min=st["min"], max=st["max"],
                            n_participants=st["n_participants"]))
                    for cls, st in obj["restricted_per_class_recall"].items():
                        rows.append(row(
                            record_type="cell_per_class_recall", category="restricted_foreground",
                            condition_key=cond, teacher_representation=trep, student_representation=srep,
                            arm=arm, metric="restricted_per_class_recall", class_id=cls,
                            mean=st["mean"], std=st["std"], n_participants=17))
    for name, obj in res["contrasts"].items():
        for metric in C.CONTRAST_METRICS:
            st = obj["metrics"][metric]
            rows.append(row(
                record_type="contrast", category="posthoc_control_contrast",
                condition_key=obj["condition_key"], teacher_representation=obj["teacher_representation"],
                student_representation=obj["student_representation"], arm="E",
                control_arm=obj["control_arm"], metric=metric, mean=st.get("a_mean", ""),
                diff_mean=st["diff_mean"], ci95_low=st["ci95_low"], ci95_high=st["ci95_high"],
                positive=st["positive"], negative=st["negative"], zero=st["zero"],
                n_participants=17, comparison_index=obj["comparison_index"], notes=name))
        for cls, st in obj["restricted_per_class_recall_changes"].items():
            rows.append(row(
                record_type="contrast_per_class_recall", category="restricted_foreground",
                condition_key=obj["condition_key"], teacher_representation=obj["teacher_representation"],
                student_representation=obj["student_representation"], arm="E",
                control_arm=obj["control_arm"], metric="restricted_per_class_recall", class_id=cls,
                diff_mean=st["diff_mean"], ci95_low=st["ci95_low"], ci95_high=st["ci95_high"],
                positive=st["positive"], negative=st["negative"], zero=st["zero"],
                n_participants=17, comparison_index=obj["comparison_index"], notes=name))
    for name, obj in res["foreground_transition_aggregate"].items():
        for metric in C.TRANSITION_METRICS:
            st = obj["metrics"][metric]
            rows.append(row(
                record_type="foreground_transition", category="foreground_transition_or_ranking",
                condition_key=obj["condition_key"], teacher_representation=obj["teacher_representation"],
                student_representation=obj["student_representation"], arm="E",
                control_arm=obj["control_arm"], metric=metric, mean=st["mean"], std=st["std"],
                sem=st["sem"], median=st["median"], min=st["min"], max=st["max"],
                ci95_low=st["ci95_low"], ci95_high=st["ci95_high"], n_participants=17,
                comparison_index=obj["comparison_index"], notes=name))
    offset_agg = res["offset_metadata_aggregate"]
    for cond, d1 in offset_agg.items():
        for trep, d2 in d1.items():
            for srep, d3 in d2.items():
                for arm, obj in d3.items():
                    for field in ("offset_delta", "target_q", "residual_abs_max", "residual_abs_mean",
                                  "foreground_max_abs_diff_max", "foreground_pairwise_max_abs_diff_max",
                                  "foreground_only_argmax_disagreements_max"):
                        if field not in obj:
                            continue
                        val = obj[field]
                        if isinstance(val, dict):
                            rows.append(row(
                                record_type="offset_metadata", category="control_offset",
                                condition_key=cond, teacher_representation=trep, student_representation=srep,
                                arm=arm, metric=field, mean=val.get("mean", ""), std=val.get("std", ""),
                                min=val.get("min", ""), max=val.get("max", ""), n_participants=17))
                        else:
                            rows.append(row(
                                record_type="offset_metadata", category="control_offset",
                                condition_key=cond, teacher_representation=trep, student_representation=srep,
                                arm=arm, metric=field, max=val, n_participants=17))
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(json.dumps({"csv": csv_path, "csv_bytes": os.path.getsize(csv_path), "csv_rows": len(rows)}))


if __name__ == "__main__":
    main()
