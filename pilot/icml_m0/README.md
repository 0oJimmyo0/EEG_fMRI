# ICML M0 synthetic study artifacts

Run the prespecified CPU-only study with:

```bash
python -m unittest pilot.icml_m0.test_synthetic -v
python pilot/icml_m0/run_synthetic.py --output pilot/icml_m0/results_v3_verified
```

The final output directory contains the copied config, raw method-by-seed CSV, aggregate CSV, paired GCPRA comparison CSV, equal-budget group-count comparison CSV, and run metadata with Python/library versions, source hashes, scope checks, row counts and runtime. Only `results_v3_verified/` is accepted; it compares 4 vs 8 calibration groups at equal total pair counts and evaluates both on identical held-out environments. Earlier output directories are retained for transparency and have status markers. The final simulation used no real data or accelerator.

`test_synthetic.py` is an eleven-test mathematical and implementation check. The numerical implementation uses NumPy's documented [`Generator`](https://numpy.org/doc/stable/reference/random/generator.html), [`linalg.svd`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html) and [`linalg.lstsq`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html), plus SciPy's documented [`minimize(method="SLSQP")`](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html). The script checks the optimizer's documented success flag and stops on failure. External papers and implementations reviewed for novelty are listed in `../ICML_NOVELTY_AUDIT.md`.
