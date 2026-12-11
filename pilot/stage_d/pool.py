"""Compare preprocessing and matched-dimensional pooling from frozen tokens."""
from c0 import draws, save
from readouts import Session, reduce_features, score_path
from tokens import PREPROCESS, RUN


POOLS = ("global", "temporal", "regions", "regions_time", "channels")
CONTROL_MODES = ("pca", "random")


def main():
    session = Session()
    sources = {mode: {s: session.pool(s, mode) for s in session.scans} for mode in PREPROCESS}
    for seed, fit in draws(session.split):
        rows = {}
        use = fit + list(session.dev)

        def assess(name, feature, timing=False):
            rows[name] = score_path(fit, session.dev, feature, session.targets, shifts=timing)
            print(seed, name, rows[name]["roi_r"]["average"]["roi_r"], flush=True)

        for mode in PREPROCESS:
            for label in ("band", *POOLS):
                vals = {s: sources[mode][s][label] for s in use}
                assess(f"{mode}.{label}", vals, timing=True)
                if mode == "release":
                    for kind in CONTROL_MODES:
                        assess(f"{mode}.{label}.{kind}128", reduce_features(vals, fit, kind))
        save(RUN / f"pool-{seed}.json", {"methods": rows, "fit": fit, "dev": session.dev})


if __name__ == "__main__":
    main()
