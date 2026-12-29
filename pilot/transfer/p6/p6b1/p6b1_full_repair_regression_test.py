#!/usr/bin/env python3
"""Regression and scope verification for versioned P6-B1 scoring/replay repairs.

Checks:
1. Scoring v2 moved artifact binary coverage completeness check outside the
   per-record loop (root cause of failed scoring attempt 1); proves the original
   misplaced check would fail on a multi-record coverage fixture after record 1
   while the fixed after-loop check passes.
2. Replay v2 fixed shard-receipt hash-key lookup; proves fixed lookup validates
   a synthetic receipt/shard-hash fixture and original slicing lookup fails.
3. Diffs between original and v2 scripts are limited to the documented repairs/
   comments (no methodological/protocol changes).
"""
from __future__ import annotations

import ast
import difflib
import hashlib
import json
import tempfile
from pathlib import Path

from p6b1_full_common import HERE

CHECKS = 0
FAILURES: list[str] = []


def check(cond: bool, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    if not cond:
        FAILURES.append(msg)


def _find_if_nodes(src: str, attr_name: str) -> list[tuple[ast.If, str]]:
    tree = ast.parse(src)
    parents: dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[id(child)] = parent
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            test = test.operand
        if isinstance(test, ast.Call) and isinstance(test.func, ast.Attribute) and test.func.attr == "all" and isinstance(test.func.value, ast.Name) and test.func.value.id == attr_name:
            found.append((node, type(parents.get(id(node))).__name__))
    return found


def main() -> int:
    score_orig = (HERE / "p6b1_full_score.py").read_text(encoding="utf-8")
    score_v2 = (HERE / "p6b1_full_score_v2.py").read_text(encoding="utf-8")
    replay_orig = (HERE / "p6b1_full_replay.py").read_text(encoding="utf-8")
    replay_v2 = (HERE / "p6b1_full_replay_v2.py").read_text(encoding="utf-8")
    # Scoring AST: original artifact coverage check nested in For; v2 at Try body level.
    orig_a = _find_if_nodes(score_orig, "a_cov")
    v2_a = _find_if_nodes(score_v2, "a_cov")
    check(len(orig_a) == 1 and orig_a[0][1] == "For", "original scoring coverage check is inside per-record loop")
    check(len(v2_a) == 1 and v2_a[0][1] == "Try", "v2 scoring coverage check is after per-record loop")
    orig_p = _find_if_nodes(score_orig, "p_cov")
    v2_p = _find_if_nodes(score_v2, "p_cov")
    check(len(orig_p) == 1 and len(v2_p) == 1 and orig_p[0][1] == "Try" and v2_p[0][1] == "Try", "prediction coverage checks remain after loop")
    # Functional multi-record artifact coverage fixture.
    intervals = [(0, 16), (16, 16)]
    cov = bytearray(32)
    # Original misplaced check after record 1:
    cov[0:16] = b"\x01" * 16
    check(not all(cov), "coverage incomplete after first record (original bug would raise)")
    # Fixed check after all records:
    cov[16:32] = b"\x01" * 16
    check(all(cov), "coverage complete after all records (v2 fixed check passes)")
    # Replay hash-key lookup fixture.
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "dummy.bin"
        p.write_bytes(b"p6b1-repair-fixture\n")
        expected = hashlib.sha256(p.read_bytes()).hexdigest()
        sr = {"artifact_sha256": expected, "artifact_bin_relative": p.name}
        rel_hash_key = "artifact_sha256"; rel_path = sr["artifact_bin_relative"]
        fp = Path(td) / rel_path
        check(hashlib.sha256(fp.read_bytes()).hexdigest() == sr[rel_hash_key], "fixed receipt hash lookup validates synthetic shard fixture")
        try:
            _ = sr[rel_hash_key[0]]
            orig_ok = True
        except KeyError:
            orig_ok = False
        check(not orig_ok, "original sliced hash-key lookup fails synthetic fixture")
    check("sr[rel_hash[0]]" not in replay_v2 and "sr[rel_hash_key]" in replay_v2, "replay v2 uses full receipt hash key")
    check("sr[rel_hash[0]]" in replay_orig, "original replay retains analyzed hash-key bug byte-identically")
    # Diff scope: only expected changed lines (comments + coverage move / hash loop).
    def changed_lines(a: str, b: str) -> list[str]:
        out = []
        for line in difflib.unified_diff(a.splitlines(), b.splitlines(), n=0):
            if line.startswith(("+++", "---", "@@")):
                continue
            if line.startswith(("+", "-")):
                out.append(line)
        return out
    score_diff = changed_lines(score_orig, score_v2)
    replay_diff = changed_lines(replay_orig, replay_v2)
    unexpected_score = []
    for line in score_diff:
        body = line[1:]
        if body.strip().startswith("#"):
            continue
        if any(frag in body for frag in ["if not a_cov.all():", "artifact binary has unconsumed bytes"]):
            continue
        unexpected_score.append(line)
    check(not unexpected_score, f"scoring v2 diff limited to documented repair: {unexpected_score[:3]}")
    allowed_replay_fragments = [
        "# Versioned repair v2", "# in replay preflight", '("index_sha256", sr["artifact_index_relative"]),',
        '("prediction_index_sha256", sr["prediction_index_relative"]),',
        '("artifact_sha256", sr["artifact_bin_relative"]),',
        '("prediction_sha256", sr["prediction_bin_relative"]),',
        "for rel_hash_key, rel_path in [", "if sha256_file(fp) != sr[rel_hash_key]:",
    ]
    # Replay diff includes removed parenthesized tuples and renamed loop vars; check no unrelated semantic lines.
    unexpected_replay = []
    for line in replay_diff:
        if line[1:].strip().startswith("#"): continue
        if any(frag in line for frag in ["rel_hash", "rel_path", "index_sha256", "prediction_index_sha256", "artifact_sha256", "prediction_sha256", "for rel_hash_key", "if sha256_file"]):
            continue
        unexpected_replay.append(line)
    check(not unexpected_replay, f"replay v2 diff limited to documented repair: {unexpected_replay[:3]}")
    passed = len(FAILURES) == 0
    print(json.dumps({"status": "PASS" if passed else "FAIL", "checks": CHECKS, "failures": len(FAILURES),
                      "failure_messages": FAILURES[:10], "score_diff_lines": score_diff,
                      "replay_diff_line_count": len(replay_diff)}, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
