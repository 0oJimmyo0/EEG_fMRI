"""Hash-closed audit receipts and launch gate (standard library only)."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "eegfmri-audit-receipt-v1"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def hash_inputs(paths: list[str]) -> dict[str, str]:
    result = {}
    for relative in sorted(set(paths)):
        path = (ROOT / relative).resolve()
        if ROOT not in path.parents and path != ROOT:
            raise ValueError(f"Audit input escapes repository: {relative}")
        if not path.is_file():
            raise FileNotFoundError(f"Audit input missing: {relative}")
        result[relative] = sha256(path)
    return result


def write_receipt(scope: str, inputs: list[str], command: list[str], log_path: Path,
                  return_code: int, evidence: dict | None = None) -> Path:
    log_path = log_path.resolve()
    hashes = hash_inputs(inputs)
    receipt = {
        "schema": SCHEMA, "scope": scope, "created_unix": time.time(),
        "inputs_sha256": hashes, "input_closure_sha256": canonical_hash(hashes),
        "command": command, "command_return_code": int(return_code),
        "log_sha256": sha256(log_path), "evidence": evidence or {},
        "status": "PASS" if return_code == 0 else "FAIL",
    }
    out = ROOT / ".work/audit" / f"{scope}-receipt.json"
    out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = out.with_suffix(".partial")
    tmp.write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    tmp.replace(out)
    out.chmod(0o600)
    return out


def require_receipt(scope: str, inputs: list[str], receipt_path: Path | None = None) -> dict:
    path = receipt_path or (ROOT / ".work/audit" / f"{scope}-receipt.json")
    if not path.is_file():
        raise RuntimeError(f"Audit gate blocked {scope}: receipt missing")
    receipt = json.loads(path.read_text())
    if receipt.get("schema") != SCHEMA or receipt.get("scope") != scope:
        raise RuntimeError(f"Audit gate blocked {scope}: receipt schema/scope mismatch")
    if receipt.get("status") != "PASS" or receipt.get("command_return_code") != 0:
        raise RuntimeError(f"Audit gate blocked {scope}: checks did not pass")
    current = hash_inputs(inputs)
    if receipt.get("inputs_sha256") != current or receipt.get("input_closure_sha256") != canonical_hash(current):
        raise RuntimeError(f"Audit gate blocked {scope}: stale code/config/dependency inputs")
    log_candidates = list((ROOT / ".work/audit").glob(f"{scope}-*.log"))
    if not any(sha256(candidate) == receipt.get("log_sha256") for candidate in log_candidates):
        raise RuntimeError(f"Audit gate blocked {scope}: evidence log missing or changed")
    return receipt


def run_check(scope: str, inputs: list[str], command: list[str], log_name: str,
              evidence: dict | None = None) -> tuple[int, Path]:
    log = ROOT / ".work/audit" / log_name
    log.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with log.open("wb") as stream:
        result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    receipt = write_receipt(scope, inputs, command, log, result.returncode, evidence)
    return result.returncode, receipt


def gate_cli(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("scope")
    parser.add_argument("inputs", nargs="+")
    args = parser.parse_args(argv)
    try:
        receipt = require_receipt(args.scope, args.inputs)
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(f"Audit gate PASS: {args.scope} receipt {receipt['input_closure_sha256']}")
    return 0
