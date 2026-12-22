#!/usr/bin/env python3
"""Build consolidated public-safe PB-N3B..PB-N5 campaign report from frozen result JSONs."""
from __future__ import annotations
import json, os, time
HERE=os.path.dirname(os.path.abspath(__file__))
PB=os.path.abspath(os.path.join(HERE,'..'))
ROOT=os.path.abspath(os.path.join(PB,'..','..','..'))
def load(rel): return json.load(open(os.path.join(PB,rel),encoding='utf-8'))
def fmt(x,n=4):
 if x is None: return 'NA'
 if isinstance(x,float): return f'{x:.{n}f}'
 return str(x)
def table(headers, rows):
 out=['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']
 for r in rows: out.append('| '+' | '.join(str(x) for x in r)+' |')
 return '\n'.join(out)
def main():
 c=load('pbn3c/CMJ_PBN3C_RESULTS.json'); d3=load('pbn3d/CMJ_PBN3D_RESULTS.json'); d4=load('pbn4/CMJ_PBN4_RESULTS.json'); d5=load('pbn5/CMJ_PBN5_RESULTS.json')
 lines=[]
 lines.append('# ACM MM 2027 Paper B — Consolidated Campaign Report: PB-N3B through PB-N5\n')
 lines.append(f'**Generated (UTC):** {time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}  ')
 lines.append('**Scope:** WEAR development-only offline-precomputed feature allocation campaign; executor-only; development participants `sbj_1..sbj_17`; no test partitions, `sbj_0` feature access, raw video, combined-feature substitution, external checkpoints, hyperparameter search or TTA.  ')
 lines.append('**Overall campaign status:** `VERIFIED` for PB-N3B, PB-N3C, PB-N3D, PB-N4 and PB-N5; unresolved upstream I3D provenance remains explicitly flagged (`UNVERIFIED`).  ')
 lines.append('**Stop state:** campaign stops after PB-N5; no scientific recommendations or subsequent-stage planning.\n')
 lines.append('## 1. Stage closeout and verification\n')
 lines.append(table(['Stage','Status','Verification and receipts','Commit / artifacts'],[
  ['PB-N3B','VERIFIED','Data verification VERIFIED; unit tests 7/7; independent replay 7/7 VERIFIED','commit `9e83e2c`; `acmmm/paper_b/pbn3b/`'],
  ['PB-N3C','VERIFIED','Unit tests 8/8; independent replay 7/7 VERIFIED; 12 final checkpoints; GPU 0.143 h','commit `111acc5`; `acmmm/paper_b/pbn3c/`'],
  ['PB-N3D','VERIFIED','Unit tests 5/5; independent replay 7/7 VERIFIED; frozen reference policy params','commits `607376d`,`20d7ddb`; `acmmm/paper_b/pbn3d/`'],
  ['PB-N4','VERIFIED after aggregate schema repair (no retraining)','Unit tests 5/5; schema regression tests 3/3; independent replay 10/10 VERIFIED','commit `ca44ccf`; `acmmm/paper_b/pbn4/`; failed aggregate preserved'],
  ['PB-N5','VERIFIED','Unit tests 3/3; independent replay checks recorded in PB-N5 receipt',f'`acmmm/paper_b/pbn5/`; verification receipt `CMJ_PBN5_VERIFICATION_RECEIPT.json`'],
 ]))
 lines.append('\n- **Provenance limitations preserved:** I3D internal receptive field, optical-flow support and upstream normalization fit remain unverified. Adapter uses nominal window-end availability and separately evaluates delayed visual delivery by 1 and 2 rows. No strict physical sensing, end-to-end physical causality or energy-saving claim is made.\n')
 lines.append('- **Split isolation:** G0={1,5,9,13,17}, G1={2,6,10,14}, G2={3,7,11,15}, G3={4,8,12,16}; rotation k uses Gk evaluation, G(k+1 mod 4) policy fitting, remaining two groups backbone training. Shared-training dependence across rotations is explicitly flagged; no confirmatory significance claim.\n')
 lines.append('## 2. Methods and budgets\n')
 lines.append('### PB-N3B data wrappers\n')
 lines.append('Reused PB-N3A `sbj_1`/`sbj_2` read-only and acquired `sbj_3..sbj_17` individual inertial (600-d) and I3D (2048-d) files (60-frame/30-stride, 60fps nominal 1.0 s window / 0.5 s step). New wrappers enforce current-row-only visual authorization, no retrospective acquisition, midpoint `0.5*t+0.5` activity labels on half-open annotation intervals, implicit null class 0 (19 classes), and conflicting-overlap rejection; labels are isolated from policy/model inputs.\n')
 lines.append('### PB-N3C temporal backbone\n')
 lines.append('PyTorch float32: separate Linear(in,128)+ReLU+LayerNorm inertial/visual projections; unobserved visual embedding exactly zero without reading masked payload; GRU input `[inertial_emb(128), visual_emb(128), mask, age/10]` (258); single-layer unidirectional GRU hidden 128; Linear(128,19) classifier. Standardization fitted on backbone-training participants only (coordinate mean/std, std floor 1e-6). Chronological non-overlapping 128-row chunks, zero state at participant start, detached state carried between chunks, AdamW lr=1e-3 wd=1e-4, clip norm 1.0, CE, 20 epochs, final checkpoint. One of 6 masking regimes per participant/epoch (inertial-only, full visual, random-offset block K=2,3,5,10). Seeds 2027/2028/2029.\n')
 lines.append('### PB-N3D baselines\n')
 lines.append('K={2,3,5,10}; complete K-row blocks from row 0; incomplete final blocks dropped for all arms per budget. Fixed periodic offsets 0..K-1; optimized periodic offset minimizing policy-fit participant-mean CE; uniform random offset 10 deterministic replicates (PCG64 SeedSequence([2042,rotation,seed,K])); sequential signal-change heuristic (policy-fit 75th percentile standardized inertial difference norm); sequential entropy heuristic (policy-fit 75th percentile entropy from separate inertial-only rollout). Thresholds/offsets fitted on policy-fit only; evaluations on Gk.\n')
 lines.append('### PB-N4 exchange-value learning\n')
 lines.append('Policy-fit-only examples at complete block starts under reference optimized periodic histories. Inputs: frozen preceding GRU state (128), current standardized inertial (600), previous-to-current standardized inertial difference norm (1), pre-acquisition age (1), candidate normalized offset j/(K-1) (1), plus candidate one-hot where applicable; no current/future visual payload, future inertial row, label, future state or episode ID. Targets `Delta_j = CE_ref_block - CE_cand_block`. Policies: A timing-only OLS (`age/10` + one-hot); B Ridge utility regression (policy-fit standardized 731 continuous + one-hot + feature-by-offset interactions, alpha=1, fit_intercept=True); C MLP utility (128/64 ReLU, scalar, MSE, AdamW lr1e-3 wd1e-4, batch256, 20 epochs); D MLP oracle-action imitation (128/64 ReLU, K-way CE; block-level 730 features); E label-informed block oracle diagnostic only (own realized history). Closed-loop rollout is primary; optimistic reference-history evaluation reported separately. Deployment tie rule: utility max with reference offset then lowest index; imitation max class probability.\n')
 lines.append('### PB-N5 ablations\n')
 lines.append('A1 Ridge without current inertial features/change norm (130 continuous); A2 Ridge without GRU history (603 continuous); A3 within-participant permuted utility vectors preserving K-vector structure (PCG64 SeedSequence([2043,rotation,seed,K,participant])); A4 MLP utility vs imitation; A5 visual delivery delay 1/2 rows for optimized periodic and Ridge B (current-row acquisition, charge at acquisition, delivery later if before retained end-of-stream, otherwise discarded but charged); A6 Ridge refit pooling reference-history and first-pass deployed-policy-history examples on policy-fit only, evaluation without evaluation fitting.\n')
 lines.append('### Metrics/statistics\n')
 lines.append('Primary: participant-mean 19-class Macro-F1 (fixed labels 0..18, zero_division=0). Secondary: foreground Macro-F1 (classes 1..18), natural-log CE, accuracy, per-class recall, visual read counts/rates, throughput/evaluation rows/sec, controller overhead. Seeds averaged within participant first; 10 random replicates averaged within participant first. Paired participant bootstrap 10,000 draws, PCG64 seed 2041, percentile 2.5/97.5; raw anonymous sorted deltas, positive/negative/zero counts, Cohen dz. No empirical gate; all comparisons completed.\n')
 lines.append('## 3. Full-visual and inertial-only PB-N3C baselines\n')
 rows=[]
 for r in c['per_rotation_schedule_seed_average']:
  rows.append([r['rotation'],r['evaluation_group'],r['schedule'],fmt(r['participant_mean_macro_f1_19_mean_over_seeds']),fmt(r['participant_mean_foreground_macro_f1_18_mean_over_seeds']),fmt(r['participant_mean_ce_mean_over_seeds']),fmt(r['participant_mean_accuracy_mean_over_seeds']),fmt(r['participant_mean_visual_reads_per_1000_rows_mean_over_seeds'],2)])
 lines.append(table(['Rot','Eval group','Schedule','Macro-F1-19','FG-Macro-F1-18','CE','Accuracy','Visual reads/1000'],rows))
 lines.append('\n## 4. PB-N3D baseline summary (selected prespecified arms)\n')
 rows=[]
 for k in range(4):
  for K in [2,3,5,10]:
   for arm in ('optimized_periodic_offset','uniform_random_offset','entropy_heuristic','signal_change_heuristic'):
    item=[x for x in d3['per_rotation_K_arm_seed_average'] if x['rotation']==k and x['K']==K and x['arm']==arm]
    if not item: continue
    it=item[0]
    rows.append([k,K,arm,fmt(it['participant_mean_macro_f1_19_mean_seed']),fmt(it['participant_mean_foreground_macro_f1_18_mean_seed']),fmt(it['participant_mean_ce_mean_seed']),fmt(it['participant_mean_accuracy_mean_seed']),fmt(it['participant_mean_visual_count_mean_seed'],1),fmt(it['mean_controller_decision_steps'],1)])
 lines.append(table(['Rot','K','Arm','Macro-F1-19','FG-Macro-F1-18','CE','Accuracy','Visual count','Controller steps'],rows))
 lines.append('\nFull fixed-offset and replicate-level baseline results are in `acmmm/paper_b/pbn3d/CMJ_PBN3D_RESULTS.json` and `CMJ_PBN3D_RESULTS_TABLE.csv`.\n')
 lines.append('## 5. PB-N4 learned policy summary (closed-loop and optimistic reference history)\n')
 rows=[]
 for K in [2,3,5,10]:
  for pol in d4['policies']:
   for mode in d4['modes']:
    rr=[r for r in d4['per_seed_rows'] if r['K']==K and r['policy']==pol and r['mode']==mode]
    def avg(k): return sum(x[k] for x in rr)/len(rr)
    rows.append([K,pol,mode,fmt(avg('participant_mean_macro_f1_19')),fmt(avg('participant_mean_foreground_macro_f1_18')),fmt(avg('participant_mean_ce')),fmt(avg('participant_mean_accuracy')),fmt(avg('participant_mean_visual_count'),1)])
 lines.append(table(['K','Policy','Mode','Macro-F1-19','FG-Macro-F1-18','CE','Accuracy','Visual count'],rows))
 lines.append('\nPer-rotation and per-seed PB-N4 results are in `acmmm/paper_b/pbn4/CMJ_PBN4_RESULTS.json` and `CMJ_PBN4_RESULTS_TABLE.csv`.\n')
 lines.append('## 6. PB-N5 ablations and delayed availability summary\n')
 rows=[]
 for K in [2,3,5,10]:
  for arm,mode in sorted(set((r['arm'],r['mode']) for r in d5['per_rotation_K_arm_summary'] if r['K']==K and (r['category'] in ('learned','ablation_delayed') or r['arm'].startswith('A')))):
   rr=[r for r in d5['per_rotation_K_arm_summary'] if r['K']==K and r['arm']==arm and r['mode']==mode]
   if not rr: continue
   def avg(k): return sum(x[k] for x in rr)/len(rr)
   recall = rr[0]['mean_per_class_recall_19'] if False else None
   rows.append([K,arm,mode,fmt(avg('participant_mean_macro_f1_19')),fmt(avg('participant_mean_foreground_macro_f1_18')),fmt(avg('participant_mean_ce')),fmt(avg('participant_mean_accuracy')),fmt(avg('participant_mean_visual_count'),1),fmt(avg('mean_deliveries') if 'mean_deliveries' in rr[0] else 0.0,1),fmt(avg('mean_discarded_end_of_stream') if 'mean_discarded_end_of_stream' in rr[0] else 0.0,1)])
 lines.append(table(['K','Arm','Mode','Macro-F1-19','FG-Macro-F1-18','CE','Accuracy','Visual count','Deliveries','Discarded'],rows))
 lines.append('\n## 7. PB-N5 paired comparisons (frozen bootstrap)\n')
 lines.append('All paired comparisons (rotation/K-specific; raw participant-level deltas anonymous and sorted in public JSON/CSV; participant IDs only private):\n')
 rows=[]
 for c_ in d5['paired_comparisons']:
  rows.append([c_['rotation'],c_['K'],c_['comparison_type'],c_['learned_policy'],c_['baseline'],c_['mode'],fmt(c_['mean_delta'],6),f"[{c_['bootstrap_ci_low']:.6f}, {c_['bootstrap_ci_high']:.6f}]",f"{c_['positive_count']}/{c_['negative_count']}/{c_['zero_count']}",fmt(c_['cohen_dz'],3)])
 lines.append(table(['Rot','K','Comparison','Learned','Baseline','Mode','Mean delta','95% bootstrap CI','Pos/Neg/Zero','Cohen dz'],rows))
 lines.append('\nPost-hoc best baseline per rotation/K is diagnostic only and recorded in `CMJ_PBN5_RESULTS.json`; A4 MLP-vs-imitation and delayed-vs-no-delay comparisons are included in the table above. Complete arm summary with aggregate confusion matrices, per-class recall and controller overhead is in `CMJ_PBN5_RESULTS.json` / `CMJ_PBN5_RESULTS_TABLE.csv` and `CMJ_PBN5_PAIRED_COMPARISONS.csv`.\n')
 lines.append('## 8. Resource accounting and limitations\n')
 try:
  camp=load('pbn5/CMJ_CAMPAIGN_RESOURCE_ACCOUNTING.json')
  lines.append(f"- Cumulative actual/conservative: GPU **{camp['actual']['gpu_hours_total']:.4f} h** (cap 60), CPU conservative **{camp['actual']['cpu_core_hours_total_conservative']:.4f} core-h** (cap 120), dataset transfer **{camp['actual']['dataset_transfer_bytes']} B** (cap 8 GB), private storage **{camp['actual']['private_storage_bytes']} B** (cap 30 GB), public additions **{camp['actual']['public_additions_bytes']} B** (cap 30 MB), temporary reference material **{camp['actual']['temporary_reference_bytes']} B** (cap 500 MB).\n")
 except Exception: lines.append('- Cumulative resource accounting is in `acmmm/paper_b/pbn5/CMJ_CAMPAIGN_RESOURCE_ACCOUNTING.json`.\n')
 lines.append('**Limitations:** development-only WEAR participants; I3D internal receptive field/optical-flow support and upstream normalization fit unverified (flagged); nominal window-end availability and delayed availability are software feature-access semantics, not physical sensor/camera capture; no energy-saving claim; groups rotate roles across rotations and are not independent; shared-training dependence flagged; diagnostic oracle uses labels and is not deployable; no confirmatory significance claim; no scientific recommendations.\n')
 lines.append('## 9. Artifact index\n')
 lines.append('- `acmmm/paper_b/pbn3b/`: acquisition manifest, campaign frozen spec, data wrappers, data verification, tests/replay receipts.\n- `acmmm/paper_b/pbn3c/`: backbone code, checkpoint metadata/normalization cache receipts, results/tests/replay/profile/resource/verification receipts.\n- `acmmm/paper_b/pbn3d/`: baseline code, frozen reference policy params, results/tests/replay/resource/verification receipts.\n- `acmmm/paper_b/pbn4/`: policy core/runner, aggregate/results, failed aggregate preserved, repair record, tests/schema tests/replay/resource/verification receipts.\n- `acmmm/paper_b/pbn5/`: ablation/delay code, tests/replay/aggregate, results/CSVs, verification/resource receipts, this consolidated report.\n- Private artifacts only under authorized `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/` subdirectories (features, checkpoints, weights, logits, per-participant records); not committed.\n')
 with open(os.path.join(PB,'PB_N3B_PB_N5_CONSOLIDATED_FINAL_REPORT.md'),'w',encoding='utf-8') as f:
  f.write('\n'.join(lines)+'\n')
 print('wrote consolidated report bytes',os.path.getsize(os.path.join(PB,'PB_N3B_PB_N5_CONSOLIDATED_FINAL_REPORT.md')))
if __name__=='__main__': main()
