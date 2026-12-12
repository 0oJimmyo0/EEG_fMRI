"""A6000 preflight using the official model, optimizer and training engine."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch

sys.argv = ['preflight', '--guard_manifest', '.work/runs/neurobolt-replication/calibration-manifest.json',
            '--train_test_mode', 'full_test', '--dataset', 'VU', '--batch_size', '8',
            '--dataset_root', '.work/runs/neurobolt-replication/calibration-view',
            '--split_index_sheet', '.work/runs/neurobolt-replication/fold-0.xlsx',
            '--labels_roi', 'Thalamus', '--opt_betas', '0.9', '0.99']
import main as upstream
from engine import train_one_epoch, evaluate
from optim_factory import create_optimizer, LayerDecayValueAssigner
from dataset_maker import get_datasets
from utils import NativeScalerWithGradNormCount, get_input_chans


def run():
    if torch.cuda.device_count() != 1 or 'A6000' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Expected exactly one A6000')
    args, _ = upstream.get_args()
    source = Path(os.environ['LABRAM_CHECKPOINT'])
    with source.open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == '7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c'
    train, test, validation = get_datasets.prepare_full_dataloader(args)
    assert test is None and validation
    # Adjacent samples are deliberately used only for a memorization diagnostic.
    small = torch.utils.data.Subset(train, list(range(16)))
    loader = torch.utils.data.DataLoader(small, batch_size=8, shuffle=False, drop_last=True)
    model = upstream.get_models(args)
    with torch.serialization.safe_globals([argparse.Namespace, (np._core.multiarray.scalar, 'numpy.core.multiarray.scalar'),
                                           np.dtype, np.dtypes.Float64DType, np.dtypes.Float32DType]):
        ckpt = torch.load(source, map_location='cpu', weights_only=True)
    state = {k[8:]: v for k, v in ckpt['model'].items() if k.startswith('student.')}
    for key in ('head.weight', 'head.bias'):
        if key in state and state[key].shape != model.state_dict()[key].shape:
            del state[key]
    state = {k: v for k, v in state.items() if 'relative_position_index' not in k}
    report = model.load_state_dict(state, strict=False)
    assert all(k.startswith(('fc_norm.', 'head.', 'mss_module.')) for k in report.missing_keys)
    assert set(report.unexpected_keys) <= {'mask_token', 'lm_head.weight', 'lm_head.bias', 'norm.weight', 'norm.bias'}
    model.cuda()
    channels = ['FP1', 'FP2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 'F7', 'F8', 'T7', 'T8',
                'P7', 'P8', 'FPZ', 'FZ', 'CZ', 'PZ', 'POZ', 'OZ', 'FT9', 'FT10', 'TP9', 'TP10']
    monitored = model.blocks[0].attn.qkv.weight
    before = monitored.detach().clone()
    initial = evaluate(loader, model, torch.device('cuda'), ch_names=channels, metrics=['mse', 'corr'])['mse']
    samples, target = next(iter(loader))
    samples = samples.float().cuda().reshape(8, 26, 16, 200) / 100
    out = model(samples, input_chans=get_input_chans(channels))
    loss = torch.nn.functional.mse_loss(out.float(), target.float().cuda().unsqueeze(-1))
    loss.backward()
    if monitored.grad is None or not torch.isfinite(monitored.grad).all() or not monitored.grad.abs().sum() > 0:
        raise ValueError('Backbone gradient missing or non-finite')
    if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
        raise ValueError('Non-finite gradients')
    model.zero_grad(set_to_none=True)
    depth = model.get_num_layers()
    assigner = LayerDecayValueAssigner([.65 ** (depth + 1 - i) for i in range(depth + 2)])
    optimizer = create_optimizer(args, model, skip_list=model.no_weight_decay(),
                                 get_num_layer=assigner.get_layer_id, get_layer_scale=assigner.get_scale)
    scaler = NativeScalerWithGradNormCount()
    start = time.monotonic()
    for epoch in range(200):
        train_one_epoch(model, torch.nn.MSELoss(), loader, optimizer, torch.device('cuda'), epoch, scaler,
                        max_norm=None, start_steps=epoch * len(loader),
                        lr_schedule_values=np.full(200 * len(loader), 3e-4),
                        wd_schedule_values=np.full(200 * len(loader), .05),
                        num_training_steps_per_epoch=len(loader), update_freq=1, ch_names=channels)
    final = evaluate(loader, model, torch.device('cuda'), ch_names=channels, metrics=['mse', 'corr'])['mse']
    changed = not torch.equal(before, monitored)
    result = {'gpu': torch.cuda.get_device_name(), 'cuda_compiled': torch.version.cuda,
              'initial_mse': float(initial), 'final_mse': float(final), 'backbone_updated': changed,
              'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
              'seconds': time.monotonic() - start, 'missing_keys': list(report.missing_keys),
              'unexpected_keys': list(report.unexpected_keys)}
    Path('.work/runs/neurobolt-replication/preflight.json').write_text(json.dumps(result, indent=2) + '\n')
    if not changed or final >= initial * .5:
        raise ValueError('Tiny subset did not overfit sufficiently')
    Path('.work/runs/neurobolt-replication/preflight-passed').write_text('passed\n')
    print('Preflight passed', flush=True)


if __name__ == '__main__':
    run()
