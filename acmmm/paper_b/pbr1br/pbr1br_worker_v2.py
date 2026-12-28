#!/usr/bin/env python3
"""PB-R1B-R worker v2 wrapper: same worker logic with gauge-fixed solver v2."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbr1br_common_v2 as B2  # noqa: E402
import pbr1br_solver_v2 as S2  # noqa: E402
import pbr1br_worker as W  # noqa: E402

W.B = B2
W.S = S2

if __name__ == "__main__":
    W.main()
