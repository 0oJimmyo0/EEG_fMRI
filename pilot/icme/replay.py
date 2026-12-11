"""Verify audited Stage D inputs and replay historical development selection."""
import subprocess

import numpy as np

from c0 import draws, save
from config import HISTORICAL, REPLAY_TOLERANCE, RUN
from evaluate import group
from readouts import Session, score_path


def main():
    session = Session()
    features = {mode: {s: session.pool(s, mode) for s in session.scans}
                for mode in ("release", "upstream", "common")}
    splits = list(draws(session.split))
    development = {group(s) for s in session.dev}
    if len(development) != 5 or any(len({group(s) for s in fit}) != 4
                                   or development.intersection(map(group, fit)) for _, fit in splits):
        raise ValueError("Calibration/development membership mismatch")
    expected = dict(HISTORICAL, **{"common.fusion": .27555382247})
    results = {}
    for name, reference in expected.items():
        mode, feature = name.split(".")
        if feature == "fusion":
            rows = {s: np.c_[m["band"], m["regions_time"]] for s, m in features[mode].items()}
            weights = [.5, 1., 2.]
        else:
            rows = {s: m[feature] for s, m in features[mode].items()}
            weights = [None]
        draw_scores = []
        for _, fit in splits:
            choices = [score_path(fit, session.dev, rows, session.targets,
                                  np.r_[np.ones(520), np.full(4000, w)] if w else 1.)
                       for w in weights]
            draw_scores.append(max(c["roi_r"]["average"]["roi_r"] for c in choices))
        result = float(np.mean(draw_scores))
        if abs(result - reference) > REPLAY_TOLERANCE:
            raise ValueError(f"Replay mismatch for {name}: {result:.8f} versus {reference:.8f}")
        results[name] = {"historical": reference, "replayed": result}
        print(name, result, flush=True)
    save(RUN / "replay.json", {"tolerance": REPLAY_TOLERANCE, "results": results,
                              "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                              "authorized_scans": len(session.scans), "development_participants": len(development)})


if __name__ == "__main__":
    main()
