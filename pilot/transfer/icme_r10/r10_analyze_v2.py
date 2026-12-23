#!/usr/bin/env python3
"""ICME-R10 v2 analysis runner: frozen r10_analyze.py with corrected bootstrap.

Repair 005 only substitutes r10_stats_v2 (x[boot_idx].mean) for the bootstrap
helper; all frozen extraction/readout/metric/classification code remains unchanged.
"""
from __future__ import annotations
import r10_analyze as analysis
import r10_stats_v2 as stats_v2

analysis.st = stats_v2

if __name__ == "__main__":
    raise SystemExit(analysis.main())
