"""Verify the randomly initialized official model fits eight calibration samples."""
import json
import os
from pathlib import Path
import numpy as np
import torch
from cbramod_guard import check_rows, checked_cache, check_samples
from extract import read_run
from extract_frozen import preprocess, epochs
from model import Regressor
from unebolt_guard import verify_scan


def main():
    root = Path('.work/runs/cbramod-pilot')
    manifest = json.loads((root/'manifest.json').read_text())
    fit = manifest['roles']['calibration']; scan = fit[0]
    check_rows(manifest, [scan], 'train')
    prior = Path('.work/runs/unebolt-pilot')
    verify_scan(scan, prior/'calibration-view', set(fit))
    if torch.cuda.device_count() != 1 or 'A6000' not in torch.cuda.get_device_name():
        raise ValueError('Expected one A6000')
    split = json.loads((prior/'manifest.json').read_text())['split']
    release = json.loads(Path('.work/data/neurobolt-release.json').read_text())
    eeg, ends, bold, frames, qc = read_run(scan, Path(os.environ['NEUROBOLT_DATA']),
                                            {x['rfilename']: x for x in release['siblings']}, manifest['channels'], split)
    with checked_cache(Path('.work/runs/neurobolt-round2/context')/f'{scan}.npz', manifest['context_hashes'][scan]) as z:
        check_samples(frames, ends, z['frames'], z['trigger_samples'], qc['roi_columns'], manifest['roi_order'])
        if qc['channels'] != manifest['channels'] or not np.array_equal(bold, z['bold']):
            raise ValueError('Source mismatch')
    signal = preprocess(eeg, 'upstream')
    x = torch.from_numpy(epochs(signal, ends[:8], 'upstream').reshape(8, 26, 16, 200)).cuda()/100
    y = torch.from_numpy(bold[:8]).cuda()
    torch.manual_seed(12345); torch.cuda.manual_seed_all(12345)
    model = Regressor(None).cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.05)
    initial_weight = model.backbone.patch_embedding.proj_in[0].weight.detach().clone()
    losses = []
    for _ in range(80):
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = torch.nn.functional.mse_loss(model(x).float(), y)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite loss')
        loss.backward()
        grads = [p.grad for p in model.backbone.parameters() if p.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads):
            raise ValueError('Invalid gradients')
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step(); losses.append(float(loss.detach()))
    if torch.equal(initial_weight, model.backbone.patch_embedding.proj_in[0].weight) or min(losses[-10:]) >= .7*losses[0]:
        raise ValueError('Random backbone did not update or overfit')
    result = {'initial_loss': losses[0], 'minimum_last_10_loss': min(losses[-10:]), 'steps': 80}
    (root/'random-overfit.json').write_text(json.dumps(result)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
