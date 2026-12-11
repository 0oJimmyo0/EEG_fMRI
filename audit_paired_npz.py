"""Summarize local paired EEG-fMRI exports without printing participant IDs."""

import argparse
from collections import Counter
from pathlib import Path
import re

import numpy as np


COHORTS = ("nih_ecr_npz", "nih_ect_npz", "eegfmri_vu_pat_npz")
EXPORTS = (
    "yuyang/preprocessedsets",
    "lichang/preprocessedsets_index_1024",
    "lichang/preprocessedsets_eegband_matlab",
)
INDEX_KEYS = (
    "eeg_index_linear_raw",
    "eeg_index_linear_smoothed",
    "eeg_index_binary",
)


def participants(scan_ids):
    return {re.split(r"-mr_|-scan", scan_id, maxsplit=1)[0] for scan_id in scan_ids}


def inspect(files, check_values):
    schemas = {}
    binary_labels = Counter()
    nonfinite_runs = Counter()
    nonfinite_elements = Counter()
    scan_name_matches = 0
    for path in files:
        with np.load(path, allow_pickle=False) as archive:
            scan_name_matches += str(archive["scan_name"].item()).strip() == path.stem
            for key in archive.files:
                # The column-name arrays have object dtype in some exports.
                if key == "scan_name" or key.endswith("_columns"):
                    continue
                array = archive[key]
                schemas.setdefault(key, Counter())[array.shape] += 1
                if key == "eeg_index_binary":
                    values, counts = np.unique(array, return_counts=True)
                    binary_labels.update(dict(zip(values.tolist(), counts.tolist())))
                if check_values:
                    bad = array.size - np.count_nonzero(np.isfinite(array))
                    if bad:
                        nonfinite_runs[key] += 1
                        nonfinite_elements[key] += bad

    print(f"  scan_name agrees with filename for {scan_name_matches}/{len(files)} files")
    for key, shapes in schemas.items():
        print(f"  {key}: {dict(shapes)}")
    if binary_labels:
        print(f"  binary values: {dict(sorted(binary_labels.items()))}")
    if check_values:
        print(f"  runs with nonfinite values: {dict(nonfinite_runs)}")
        print(f"  nonfinite elements: {dict(nonfinite_elements)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/data/neurogroup"))
    parser.add_argument("--check-values", action="store_true")
    args = parser.parse_args()

    all_ids = {cohort: [] for cohort in COHORTS}
    for export in EXPORTS:
        ids = {}
        for cohort in COHORTS:
            folder = args.root / export / cohort
            files = sorted(
                file for file in folder.glob("*.npz")
                if file.is_file() and not file.is_symlink()
            )
            ids[cohort] = {file.stem for file in files}
            all_ids[cohort].append(ids[cohort])
            size = sum(file.stat().st_size for file in files) / (1024 ** 2)
            count = len(participants(ids[cohort]))
            print(f"{export}/{cohort}: {len(files)} files, {count} participants, {size:.2f} MiB")
            inspect(files, args.check_values)
        ecr, ect = (participants(ids[cohort]) for cohort in COHORTS[:2])
        print(f"  NIH: {len(ecr | ect)} participants total, {len(ecr & ect)} in both conditions")

    for cohort, versions in all_ids.items():
        print(f"{cohort}: {len(set.intersection(*versions))} scan IDs in all exports")


if __name__ == "__main__":
    main()
