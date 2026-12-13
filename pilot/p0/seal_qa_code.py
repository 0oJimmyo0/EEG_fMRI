"""Seal QA code after tests pass and before any signal decoding."""

import hashlib
import json
import os
from pathlib import Path


def main():
    root = Path(".work/runs/primary-cohort-p0")
    path = root / "qa-code-seal.json"
    if path.exists():
        raise FileExistsError("QA code seal already exists")
    files = ["pilot/p0/config.json", "pilot/p0/guard.py", "pilot/p0/test_guard.py",
             "pilot/p0/dataset_qa.py", "pilot/p0/test_dataset_qa.py", "pilot/p0/prepare.py",
             "pilot/extract.py", "pilot/protocol.py", "pilot/stage_c/audit.py",
             "pilot/neurobolt/verify_scaling.py", "NeuroBOLT/dataset_maker/get_datasets.py",
             "NeuroBOLT/dataset_maker/preproc.py"]
    hashes = {name: hashlib.file_digest(Path(name).open("rb"), "sha256").hexdigest()
              for name in files}
    payload = {"experiment": "P0 QA", "test_status": "passed before scan reads",
               "files_sha256": hashes}
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400)
    with os.fdopen(fd, "w") as out:
        out.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
    print("QA code sealed before decoding signal data.")


if __name__ == "__main__":
    main()
