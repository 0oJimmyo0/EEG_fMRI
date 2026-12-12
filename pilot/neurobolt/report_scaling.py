"""Write public aggregate scaling results from completed private artifacts."""
import argparse
import json
from pathlib import Path
import subprocess

p = argparse.ArgumentParser()
p.add_argument('--gpu-jobs', required=True, help='Comma-separated complete A6000 allocation IDs')
args = p.parse_args()
ids = args.gpu_jobs.split(',')
if not all(x.isdigit() for x in ids) or len(ids) != len(set(ids)):
    raise ValueError('Invalid GPU allocation IDs')
root = Path('.work/runs/neurobolt-scaling-12')
result = json.loads((root / 'native-complete.json').read_text())
manifest = json.loads((root / 'calibration-manifest.json').read_text())
verified = json.loads((root / 'scan-verification.json').read_text())
output = subprocess.check_output(['sacct', '-n', '-P', '-j', args.gpu_jobs,
                                  '--format=JobIDRaw,ElapsedRaw,State'], text=True)
allocations = {}
for line in output.splitlines():
    fields = line.split('|')
    if fields[0] in ids and fields[1].isdigit():
        allocations[fields[0]] = (int(fields[1]), fields[2])
if set(allocations) != set(ids) or any(x[1] in ('RUNNING', 'PENDING') for x in allocations.values()):
    raise ValueError('GPU accounting is incomplete')
seconds = sum(x[0] for x in allocations.values())
if seconds > 10800:
    raise ValueError('GPU budget exceeded')
fit_minutes = sum(verified[s]['frames'] for s in manifest['draw']) * 2.1 / 60
dev_minutes = sum(verified[s]['frames'] for s in manifest['split']['dev']) * 2.1 / 60
refit_epoch = result['selected_epoch_zero_based'] + 1
lines = ['# NeuroBOLT 12-participant scaling diagnostic\n',
         '**Status: completed authorized diagnostic; exact paper replication remains blocked.** Five development participants remained evaluation-only and five test participants/eight scans remained locked.\n',
         'The published inter-subject Thalamus result is scan-macro Pearson r = 0.453 ± 0.106 and MSE = 0.208 on a different split. '
         'The earlier four-participant bridge has participant-macro r = 0.277, author scan-macro r = 0.299, and scan-macro MSE = 0.246. '
         'These published and bridge figures are not directly equivalent.\n',
         f'The approved diagnostic uses 12 calibration participants, 15 scans and {fit_minutes:.2f} aligned recording minutes; '
         f'the unchanged development cohort has five participants, six scans and {dev_minutes:.2f} minutes. '
         'The original model, native EEG and Thalamus transformations, optimizer, 30-epoch schedule and engine are retained. '
         'Four seed-42 participant-grouped folds each hold out three participants; calibration-only MSE selects the epoch, '
         f'and all 12 participants are refitted for {refit_epoch} epochs using the original 30-epoch schedule. '
         f'The model seed is 12345; folds have 97, 97, 97 and 106 optimizer steps per epoch (11,910 across the four full folds), and refitting has 132 per epoch ({132 * refit_epoch} total). '
         'Run-specific native BOLD normalization uses evaluation-run target statistics and is retrospective.\n',
         '[Aggregate calibration training and validation curves](neurobolt/scaling-12-curves.png). '
         '[Source revision, paper recipe and deviations](BASELINE_NEUROBOLT_REPORT.md); '
         '[scaling plan](NEUROBOLT_SCALING_PLAN.md); [storage and environments](STORAGE_AND_ENVIRONMENTS.md). '
         'Commands and job settings are in `pilot/neurobolt/*scaling*`; private manifests, per-scan results and checkpoints remain under `.work`.\n',
         '| Model and calibration selection | Participant r | Evaluation R² | Calibration-mean R² | Participant MSE | RMSE | Prediction variance | Bias | Author scan r | Author scan MSE |\n'
         '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
model = result['neurobolt']; m = model['common']; a = model['author']
lines.append(f"| NeuroBOLT, MSE | {m['roi_r']:.3f} | {m['r2_eval']:.3f} | {m['r2_train']:.3f} | {m['mse']:.3f} | {m['rmse']:.3f} | {m['prediction_variance']:.3f} | {m['bias']:.3f} | {a['corr']:.3f} | {a['mse']:.3f} |")
for key, label in [('band_power', 'Band power + ridge'), ('frozen_labram', 'Frozen LaBraM + ridge')]:
    for objective, desc in [('mse', 'MSE'), ('roi_r', 'Pearson')]:
        entry = result[key][objective]; m = entry['average']; a = entry['author']
        lines.append(f"| {label}, {desc} | {m['roi_r']:.3f} | {m['r2_eval']:.3f} | {m['r2_train']:.3f} | {m['mse']:.3f} | {m['rmse']:.3f} | {m['prediction_variance']:.3f} | {m['bias']:.3f} | {a['corr']:.3f} | {a['mse']:.3f} |")
lines += [f"\nParticipant-macro target variance is {result['neurobolt']['common']['target_variance']:.3f}. The increase in NeuroBOLT participant r from 0.277 to {result['neurobolt']['common']['roi_r']:.3f} is consistent with a contribution from calibration data scarcity, but this single matched-cohort comparison cannot isolate causality. The 12-person author scan-macro correlation remains below the published 0.453 on a different split.\n", '\nThe first seven metric columns average scan metrics within participant, then across participants; author columns average complete scans. '
          'R² uses either each evaluation scan mean or the pooled calibration mean. RMSE is averaged after taking each scan root. '
          'Ridge features use the existing provenance-checked upstream EEG caches, and regularization selection is calibration-only. '
          'MSE-selected ridge gives matched-objective sensitivity; Pearson-selected ridge preserves the previous selection objective. CBraMod is omitted because the existing cache provides release and common EEG modes, not the native upstream mode; no new extraction was introduced.\n',
          '| Calibration participants | Band power r, MSE / Pearson selected | Frozen LaBraM r, MSE / Pearson selected |\n| ---: | ---: | ---: |']
for suffix, n in [('_four_participant', 4), ('', 12)]:
    b = result['band_power' + suffix]; l = result['frozen_labram' + suffix]
    lines.append(f"| {n} | {b['mse']['average']['roi_r']:.3f} / {b['roi_r']['average']['roi_r']:.3f} | {l['mse']['average']['roi_r']:.3f} / {l['roi_r']['average']['roi_r']:.3f} |")
lines.append('\nPaired NeuroBOLT participant correlation changes (12 minus 4), anonymized and calculated on the same development scans:\n')
lines.append('| Development participant | Δ Pearson r |\n| --- | ---: |')
paired = result['paired_vs_four']['per_participant']
for i, value in enumerate(paired.values(), 1):
    lines.append(f"| {i} | {value['delta_r']:+.3f} |")
delta = result['paired_vs_four']['average']['delta_r']
lines.append(f'\nMean paired participant difference: {delta:+.3f}. One seed, one initial four-person subset and one development cohort cannot establish a learning curve or significance; the comparison changes both the calibration sample size and grouped validation fold composition.\n')
lines.append('The four folds used `sbatch -A neurogroup_acc -p batch_gpu --time=<limit> pilot/neurobolt/train_scaling.sbatch native <fold>` with limits 45, 35, 35 and 38 minutes for folds 0–3. The selected refit used the same command with `--time=00:38:00` and `native refit`; scoring used `sbatch -A neurogroup_acc -p batch_gpu --time=00:10:00 pilot/neurobolt/evaluate_scaling.sbatch native`. Dependency and private-log arguments were also supplied. Measured allocations were 26:17, 25:23, 25:53, 26:34, 7:57 and 0:50 respectively; no other GPU jobs were used for this diagnostic.\n')
lines.append(f'A6000 allocation: {seconds / 3600:.3f} aggregate GPU-hours ({seconds} seconds), including all listed attempts; cap 3 hours. Four folds completed the full schedule; refit truncation was fixed by calibration-only selection. Source scan verification covered 21 permitted scans and 11,907 frames; maximum EEG preprocessing difference was 0.0006001 µV. Boundary annotations remain an interpretation limitation. No locked scans were read.\n')
lines.append('## Decision\n')
lines.append('An eight-participant point is not necessary to compare the two completed budgets, but it could help characterize the trend after review and separate authorization. One intermediate subset would still leave seed and subset variation unresolved. No such run was launched.\n')
Path('pilot/BASELINE_NEUROBOLT_SCALING_REPORT.md').write_text('\n'.join(lines))
print('Wrote aggregate report:', seconds, 'GPU seconds')
