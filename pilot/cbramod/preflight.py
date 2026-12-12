"""One A6000, one authorized calibration scan, no development or test reads."""
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from extract import digest, read_run
from extract_frozen import preprocess, epochs
from cbramod_guard import check_rows, checked_cache, check_samples
from model import Regressor, pool
from unebolt_guard import verify_scan


def fingerprint(module):
    h = hashlib.sha256()
    for name, value in module.state_dict().items():
        h.update(name.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    started = time.monotonic()
    root = Path('.work/runs/cbramod-pilot')
    if not (root/'replay.json').is_file():
        raise ValueError('Historical replay has not passed')
    manifest = json.loads((root/'manifest.json').read_text())
    old = Path('.work/runs/unebolt-pilot')
    split = json.loads((old/'manifest.json').read_text())['split']
    allowed = manifest['roles']['calibration']
    scan = allowed[0]
    check_rows(manifest, [scan], 'train')
    verify_scan(scan, old/'calibration-view', set(allowed))
    if torch.cuda.device_count() != 1 or 'A6000' not in torch.cuda.get_device_name():
        raise ValueError('Expected one A6000')
    ckpt = Path(os.environ['CBRAMOD_CHECKPOINT'])
    if digest(ckpt) != manifest['checkpoint_sha256']:
        raise ValueError('Checkpoint digest mismatch')
    release = json.loads(Path('.work/data/neurobolt-release.json').read_text())
    if release['sha'] != manifest['release']:
        raise ValueError('Release revision mismatch')
    sources = {f['rfilename']: f for f in release['siblings']}
    eeg, ends, bold, frames, qc = read_run(scan, Path(os.environ['NEUROBOLT_DATA']), sources, manifest['channels'], split)
    if qc['channels'] != manifest['channels'] or qc['roi_columns'] != manifest['roi_order']:
        raise ValueError('Source channel or ROI mismatch')
    path = Path('.work/runs/neurobolt-round2/context')/f'{scan}.npz'
    with checked_cache(path, manifest['context_hashes'][scan]) as z:
        check_samples(frames, ends, z['frames'], z['trigger_samples'], qc['roi_columns'], manifest['roi_order'])
        if not np.array_equal(bold, z['bold']):
            raise ValueError('Source target mismatch')
    cache_meta = manifest['features']['runs'][scan]
    if cache_meta['source'] != manifest['context_hashes'][scan]:
        raise ValueError('Feature source mismatch')
    feature_path = old/'cbramod-upstream'/f'{scan}.npz'
    with checked_cache(feature_path, cache_meta['sha256']) as z:
        check_samples(frames, ends, z['frames'], z['triggers'], qc['roi_columns'], manifest['roi_order'])
        saved = z['features'][:16].copy()
    eeg = preprocess(eeg, 'upstream')
    wave = epochs(eeg, ends[:16], 'upstream')
    full_x = torch.from_numpy(wave.reshape(16, 26, 16, 200)).cuda()/100
    x, y = full_x[:8], torch.from_numpy(bold[:8]).cuda()
    torch.manual_seed(12345); torch.cuda.manual_seed_all(12345)
    frozen = Regressor(ckpt, frozen=True).cuda().train()
    initial = fingerprint(frozen.backbone)
    with torch.inference_mode(), torch.autocast('cuda'):
        rep8 = pool(frozen.backbone(x)).float().cpu().numpy()
        rep = pool(frozen.backbone(full_x)).float().cpu().numpy()
    np.savez(root/'cache-diagnostic.npz', batch8=rep8, batch16=rep, historical=saved)
    print('cache comparison max abs batch8:', float(np.max(np.abs(rep8-saved[:8]))),
          'batch16:', float(np.max(np.abs(rep-saved))), flush=True)
    difference = float(np.max(np.abs(rep-saved)))
    if not np.allclose(rep, saved, atol=2e-4, rtol=2e-4):
        raise ValueError(f'Official/cache mismatch; max absolute difference {difference}')
    loss = torch.nn.functional.mse_loss(frozen(x), y)
    loss.backward()
    torch.optim.AdamW(frozen.head.parameters(), lr=.0005, weight_decay=.05).step()
    if any(p.grad is not None for p in frozen.backbone.parameters()) or fingerprint(frozen.backbone) != initial:
        raise ValueError('Frozen encoder changed')
    torch.manual_seed(12345)
    full = Regressor(ckpt).cuda().train()
    torch.manual_seed(12345)
    random_model = Regressor(None).cuda()
    if not all(torch.equal(a, b) for a, b in zip(full.head.parameters(), random_model.head.parameters())):
        raise ValueError('Head initialization differs')
    if fingerprint(full.backbone) == fingerprint(random_model.backbone):
        raise ValueError('Random backbone unexpectedly equals pretrained backbone')
    del random_model
    before = fingerprint(full.backbone)
    opt = torch.optim.AdamW(full.parameters(), lr=1e-4, weight_decay=.05)
    losses = []
    for step in range(40):
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pred = full(x); loss = torch.nn.functional.mse_loss(pred.float(), y)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite loss')
        loss.backward()
        grads = [p.grad for p in full.backbone.parameters() if p.requires_grad and p.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads):
            raise ValueError('Missing or nonfinite backbone gradients')
        torch.nn.utils.clip_grad_norm_(full.parameters(), 1.)
        opt.step(); losses.append(float(loss.detach()))
    if fingerprint(full.backbone) == before or min(losses[-5:]) >= .7*losses[0]:
        raise ValueError('No backbone update or insufficient tiny-subset fit')
    result = {'cache_max_abs_difference': difference, 'cache_tolerance_atol_rtol': 2e-4,
              'initial_loss': losses[0], 'final_min_loss': min(losses[-5:]),
              'total_parameters': sum(p.numel() for p in full.parameters()),
              'trainable_full': sum(p.numel() for p in full.parameters() if p.requires_grad),
              'trainable_frozen': sum(p.numel() for p in frozen.parameters() if p.requires_grad),
              'peak_gpu_bytes': torch.cuda.max_memory_allocated(), 'seconds': time.monotonic()-started}
    (root/'preflight.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
