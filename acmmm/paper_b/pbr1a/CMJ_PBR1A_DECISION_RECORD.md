# PB-R1A Decision Record

1. **Authorization/scope:** PB-R1A only; read-only WEAR development cache `sbj_1..17`; CPU Slurm <=50 core-h; private <=5 GiB; no sbj_0/sealed/downloads/installations/GPU/JEPA/new methodology/synthetic campaigns/historical changes.
2. **Protocol/audit:** audit outcome-blind passed; protocol v2 frozen before scoring at `d191deeab75e42b0c555873383ecd80a173cf793`; protocol v1 and failed pre-scoring attempt preserved (manifest key lookup only; no score produced).
3. **Data/manifests:** 1 s nonoverlapping continuous midpoint labels incl. background; 17 rotations×5 seeds; 85 nested label-blind feature-blind manifests; equal 10 s blocks per anchor for budgets; post-hoc coverage/redundancy.
4. **Methods:** label-free transfer LightAlign-style ridge primary + direct teacher-logit ridge, Procrustes, standard soft-label distillation, historical predictive alignment, shuffled controls; privileged supervised IMU/video/fusion and matched-duration labeled IMU kept separate; matched-alpha ridge/logit equivalence passes.
5. **Results/gates:** G1=False, G2=False (diff +0.42pp), G3=False (diff -5.53pp), G4=False (diff -0.24pp); uniform reported separately; no post-hoc threshold changes.
6. **Verification:** independent no-production-import verifier `VERIFIED` 35 checks failures 0; tolerances atol=1e-8/rtol=1e-6; discrete exact; prediction reconstruction all fits from private maps; primary replay all rotations.
7. **Resources/failures:** CPU 26.2353/50 core-h incl. preserved failures; GPU 0; private 266635579/5GiB; public 4178034/12MB; failures preserved with no tolerance relaxation.
8. **Stop:** verified PB-R1A closeout final; no PB-R1B/R2 or dataset acquisition.
