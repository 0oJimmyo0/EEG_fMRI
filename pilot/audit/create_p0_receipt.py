"""Create the correction-v2 receipt only by executing the configured audit checks."""
import sys
from core import run_check
from p0_contract import INPUTS, SCOPE


def main():
    command = [sys.executable, "pilot/audit/execute_f0_audit.py"]
    code, receipt = run_check(SCOPE, INPUTS, command, "p0-correction-v2-checks.log",
                             evidence={"type": "executed static/syntax/regression test suite",
                                       "data_access": "no signal reads in this check runner"})
    print(f"Audit receipt: {receipt}; command exit={code}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
