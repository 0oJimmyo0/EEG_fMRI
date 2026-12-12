"""Append only completed, participant-aggregate bridge results to the report."""
import json
from pathlib import Path
import subprocess

root = Path('.work/runs/neurobolt-replication')
report = Path('pilot/BASELINE_NEUROBOLT_REPORT.md')
results = {mode: json.loads((root / f'{mode}-complete.json').read_text()) for mode in ('native', 'release')}
ids = ['15286619', '15286621', '15286685', '15286713', '15286824', '15286825', '15286826',
       '15286850', '15286851', '15286852', '15286853', '15286854', '15286855', '15286857', '15286858']
output = subprocess.check_output(['sacct', '-n', '-P', '-j', ','.join(ids),
                                  '--format=JobIDRaw,ElapsedRaw,State'], text=True)
allocations = {}
for line in output.splitlines():
    fields = line.split('|')
    if fields[0] in ids and fields[1].isdigit():
        allocations[fields[0]] = (int(fields[1]), fields[2])
if set(allocations) != set(ids):
    raise ValueError('GPU accounting is not yet complete')
seconds = sum(x[0] for x in allocations.values())
if seconds > 7200:
    raise ValueError('Recorded GPU allocation exceeded the authorized cap')
lines = ['\n## Completed authorized bridge\n',
         'The native and release-direct arms use the same historical four calibration participants and five development participants, '
         'four calibration scans and six development scans, with 79.38 and 119.07 target minutes respectively. '
         'Development data were used only after grouped calibration selection and refit. '
         'The normalized native-target arm is retrospective because each evaluation run supplies its own BOLD normalization statistics.\n']
for mode in ('native', 'release'):
    result = results[mode]
    lines.append(f"### {mode.capitalize()} BOLD targets\n")
    lines.append(f"Selected epoch: {result['selected_epoch_zero_based'] + 1} of 30, using participant-grouped calibration validation. "
                 f"[Aggregate training and validation curves](neurobolt/{mode}-curves.png).\n")
    lines.append('| Model | Pearson r | Evaluation R² | Calibration-mean R² | RMSE | Prediction variance | Bias | Author scan-macro r | Author scan-macro MSE |\n'
                 '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for key, label in [('neurobolt', 'Official NeuroBOLT'), ('band_power', 'Four-bin band power + ridge'),
                       ('frozen_labram', 'Frozen LaBraM + ridge')]:
        entry = result[key]
        if key == 'neurobolt':
            m = entry['common']; var = m['prediction_variance']; mse = entry['author']['mse']; author_r = entry['author']['corr']
        else:
            e = entry['roi_r']; m = e['average']; var = e['variance']['prediction_variance']; mse = e['author']['mse']; author_r = e['author']['corr']
        lines.append(f"| {label} | {m['roi_r']:.3f} | {m['r2_eval']:.3f} | {m['r2_train']:.3f} | "
                     f"{m['rmse']:.3f} | {var:.3f} | {m['bias']:.3f} | {author_r:.3f} | {mse:.3f} |")
    lines.append('')
    lines.append(f"Participant-macro target variance: {result['neurobolt']['common']['target_variance']:.3f}.\n")
lines.append(f'Aggregate A6000 allocation including failed attempts and preflight: {seconds / 3600:.3f} GPU-hours '
             f'({seconds} seconds). Native folds, refit and scoring used 2,033 seconds; release-direct folds, refit and scoring used 1,849 seconds; preflight and the failed launch used 157 seconds. Exact Slurm accounting is retained privately. All model and per-scan outputs remain under `.work`.\n')
lines.append('Pearson r, R², RMSE, prediction variance and signed bias are calculated per scan, averaged within participant, '
             'then across participants; the author columns average complete scan correlations and MSE values. The two R² denominators '
             'use the evaluation scan mean and the pooled calibration mean respectively. Ridge regularization is selected '
             'within calibration by participant-macro Pearson r; NeuroBOLT epoch selection uses participant-macro MSE. '
             'Results here reproduce the training recipe on an authorized smaller split and do not verify the paper split.\n')
s = report.read_text()
for marker in ('\n## Native-target bridge (completed)\n', '\n## Completed authorized bridge\n'):
    if marker in s:
        s = s[:s.index(marker)]
s += '\n'.join(lines)
s = s.replace('**Status: partial; full replication and authorized bridge incomplete.**',
              '**Status: partial.** Both authorized bridge target arms completed; exact paper-split replication remains blocked.')
s = s.replace('**Status: partial; the native-target bridge is complete and release-direct cross-validation is running.**', '**Status: partial.**')
s = s.replace('3. **Paper recipe on the authorized split:** not run. Both paper-native and release-direct target arms, training curves and checkpoint selection remain outstanding.',
              '3. **Paper recipe on the authorized split:** both target arms were run with calibration-only grouped selection. Results and curves appear below.')
s = s.replace('## Remaining gates', '## Original execution gates')
s = s.replace('checkpoint provenance and load-key completeness remain to be verified.',
              'generic checkpoint backbone mapping was verified; task-trained checkpoint provenance remains unverified and those weights were not used.')
s = s.replace('Native development scoring is complete; release-direct fits are running.',
              'Both completed arms and matched controls are reported below.')
report.write_text(s)
print(f'Wrote aggregate report; {seconds / 3600:.3f} A6000 GPU-hours')
