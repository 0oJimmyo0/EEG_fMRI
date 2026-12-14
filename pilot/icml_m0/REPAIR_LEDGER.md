# M0 repair ledger

The accepted output is `results_v3_verified/`. Earlier output folders remain preserved and are not accepted as final evidence.

| Attempt | Observed failure | Root cause | Minimal correction | Evidence / status |
|---|---|---|---|---|
| Runner v1 | Pearson calculations emitted invalid-divide warnings and some values were NaN | Pearson correlation is undefined when either vector is constant; the aggregate did not encode this case | Emit undefined as `None`/blank, aggregate only defined group correlations, and record defined-group counts | Regression test passes. `results_v1/` is retained and invalid. |
| Runner v2 | Group-robust ridge performed much worse than ridge and failed a matched-objective check | Robust loss was averaged but its ridge penalty was not scaled by total N, changing effective regularization | Scale alpha by N in the mean-risk objective, preserving alpha and lambda | The test first failed (objective 1.1446 vs 0.6860 for pooled ridge), then passed after correction. `results_v1_repair_v2/` is retained and invalid. |
| Configuration refactor | Smoke test raised `KeyError: shared_dimensions` | Test fixture did not include newly explicit DGP fields | Add the missing fixture fields and rerun the suite | The affected tests passed; this intermediate run is superseded. |
| Equal-budget pairing v2 | Four- and eight-group arms were compared on different held-out environments | A shared RNG stream generated training groups before test groups, so changing training-group count changed test arrays | Add a regression test for held-out identity; key RNG streams by split/group, use separate transform and observation streams, and fix held-out size at 128/group | Test fails on the old construction and passes on runner v9. `results_v2_verified/` is retained and marked invalid. The full v3 run uses identical held-out arrays across paired arms. |
| Literature citation review | The cited DOI did not identify the Super Learner paper | DOI `10.2202/1557-4679.1043` identifies a different article | Replace it with the verified publisher DOI `10.2202/1544-6115.1309` for van der Laan, Polley & Hubbard (2007) | Publisher metadata verified; both novelty and theory references corrected. |

The completed runner-v9 test suite contains 11 checks and passes. No scientific hypothesis, split, scenario, metric, or seed was changed during implementation repairs. Output hashes and row counts for the accepted run are recorded in `results_v3_verified/run_metadata.json`.
