"""Validate completed output files and summarize fixed and learned arms."""
import argparse
import json
from statistics import mean

from audit import STAGE
from c0 import SEEDS, save
from gates import c0_gate


def load(name):
    return json.loads((STAGE / name).read_text())


def table(rows):
    for label, results in rows.items():
        primary = [r["roi_r"] for r in results]
        metrics = {key: mean(run["average"][key] for run in primary)
                   for key in primary[0]["average"]}
        metrics["rank"] = mean([run["effective_rank"] for run in primary])
        score = lambda key: metrics[key]
        print(f"| {label} | {results[0]['dimension']} / {score('rank'):.1f} | "
              f"{score('roi_r'):.3f} | {score('r2_eval'):.3f} | {score('r2_train'):.3f} | "
              f"{score('rmse'):.3f} | {score('sd_ratio'):.3f} | {score('bias'):+.3f} | "
              f"{score('retrieval_auc'):.3f} | {score('recall_at_1'):.3f} | "
              f"{mean(r['r2_eval']['average']['roi_r'] for r in results):.3f} / "
              f"{mean(r['r2_eval']['average']['r2_eval'] for r in results):.3f} |")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixed-only", action="store_true")
    args = p.parse_args()
    winner, margins = c0_gate()
    rows, reverse, budgets = {}, {}, []
    for seed in SEEDS:
        fixed = load(f"c0-fixed-{seed}.json")
        topo = load(f"c0-b5-{seed}.json")
        if any(fixed[k] != topo[k] for k in ("fit", "dev")):
            raise ValueError("C0 participant draws differ")
        methods = fixed["methods"] | topo["methods"]
        if not args.fixed_only:
            paired = load(f"paired-{seed}.json")
            if any(fixed[k] != paired[k] for k in ("fit", "dev")):
                raise ValueError("Stage C participant draws differ")
            budgets.append(paired["budget"])
            methods.update(paired["forward"])
            for name, result in paired["reverse"].items():
                reverse.setdefault(name, []).append(result)
        for name, result in methods.items():
            rows.setdefault(name, []).append(result)
    table(rows)
    print("C0 reference and smallest per-draw timing margin", winner, min(margins))
    if args.fixed_only:
        return
    for name, results in reverse.items():
        primary = [r["roi_r"]["average"] for r in results]
        print(name, "reverse AUROC and R@1", *(round(mean(r[key] for r in primary), 4)
              for key in ("retrieval_auc", "recall_at_1")))
    print("Paired minutes", [(b["calibration_recording_minutes"], b["selection_recording_minutes"]) for b in budgets])
    focused = [(f"lejepa_phase_{layer}", other) for layer in ("adapter", "projector")
               for other in (f"lejepa_generic_{layer}", "average_phase", "average_phase_PCA128",
                             "external_PCA128", winner, "B2_fusion")]
    comparisons = dict.fromkeys(focused + [(name, winner) for name in rows if name != winner])
    differences = {}
    for view, other in comparisons:
        paired = []
        for left, right in zip(rows[view], rows[other]):
            left, right = (row["roi_r"]["per_participant"] for row in (left, right))
            if set(left) != set(right):
                raise ValueError("Paired participant metrics differ")
            paired.append({s: left[s]["roi_r"] - right[s]["roi_r"] for s in left})
        by_person = {s: mean(row[s] for row in paired) for s in paired[0]}
        differences[f"{view}/{other}"] = {"per_draw": paired, "by_participant": by_person}
        if (view, other) in focused:
            print(view, other, "delta", round(mean(by_person.values()), 4),
                  "positive", sum(v > 0 for v in by_person.values()), "of", len(by_person))
    save(STAGE / "paired-differences.json", differences)


if __name__ == "__main__":
    main()
