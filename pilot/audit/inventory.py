"""Build a complete, hashed inventory of tracked executable/configuration files."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from core import ROOT, sha256

EXTENSIONS = {".py", ".sh", ".sbatch", ".yaml", ".yml", ".json", ".toml", ".ini", ".cfg", ".ipynb", ".txt"}
CLONES = ("NeuroBOLT", "UnEBOLT", "CBraMod", "LaBraM", "marble")


def classify(path: str) -> str:
    if path.startswith("pilot/p0/") or path.startswith("pilot/audit/"):
        return "active_f0"
    if path.startswith("pilot/"):
        return "experiment_or_support"
    return "project_source_or_config"


def main() -> None:
    tracked = set(filter(None, subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")))
    ignored = {".git", ".work", ".venv", "venv", "__pycache__", "node_modules", "CBraMod", "LaBraM", "NeuroBOLT", "UnEBOLT", "marble"}
    candidates = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        rel = path.relative_to(ROOT)
        if any(part in ignored for part in rel.parts):
            continue
        candidates.append(rel.as_posix())
    paths = sorted(set(candidates))
    rows = [{"path": rel, "sha256": sha256(ROOT / rel), "git_state": "tracked" if rel in tracked else "untracked_or_ignored",
             "classification": classify(rel), "audit_status": "INVENTORIED_NOT_YET_REVIEWED"}
            for rel in paths]
    clone_rows = []
    for clone in CLONES:
        root = ROOT / clone
        if not root.is_dir():
            continue
        head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True)
        files = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True)
        if head.returncode:
            clone_rows.append({"path": clone, "status": "NOT_A_GIT_CHECKOUT"})
            continue
        for rel in files.stdout.decode(errors="replace").split("\0"):
            if rel and Path(rel).suffix.lower() in EXTENSIONS:
                path = root / rel
                clone_rows.append({"path": f"{clone}/{rel}", "sha256": sha256(path),
                                   "revision": head.stdout.strip(), "classification": "upstream_dependency",
                                   "audit_status": "INVENTORIED_NOT_YET_REVIEWED"})
    result = {"schema": "eegfmri-script-inventory-v1", "tracked_file_count": len(rows),
              "upstream_file_count": len(clone_rows), "tracked": rows, "upstream": clone_rows}
    out = ROOT / ".work/audit/script-inventory-private.json"
    out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    out.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    out.chmod(0o600)
    print(f"Inventoried {len(rows)} tracked project files and {len(clone_rows)} upstream files; see private registry.")


if __name__ == "__main__":
    main()
