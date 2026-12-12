"""Second implementation: sklearn and scipy replay of saved predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error, r2_score
from cbramod_guard import checked_cache


def main():
    p = argparse.ArgumentParser()
    p.add_argument('arm', choices=('random-ridge', 'frozen', 'pretrained', 'random'))
    a = p.parse_args()
    root = Path('.work/runs/cbramod-pilot')
    hashes = json.loads((root/'verification-manifest.json').read_text())
    for path, expected in hashes.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError('Verification code or manifest changed')
    manifest = json.loads((root/'manifest.json').read_text())
    fit, dev = manifest['roles']['calibration'], manifest['roles']['development']
    arrays = {}
    for scan in fit+dev:
        with checked_cache(Path('.work/runs/neurobolt-round2/context')/f'{scan}.npz', manifest['context_hashes'][scan]) as z:
            arrays[scan] = z['bold'].astype(np.float64)
    train_mean = np.concatenate([arrays[s] for s in fit]).mean(axis=0)
    stem = 'random' if a.arm == 'random-ridge' else a.arm+'-supervised'
    previous = json.loads((root/f'{stem}-score.json').read_text())['participant_average']
    groups = {}
    with np.load(root/f'{stem}-predictions.npz', allow_pickle=False) as z:
        if set(z.files) != set(dev):
            raise ValueError('Unexpected prediction membership')
        for scan in dev:
            p_, y = z[scan].astype(np.float64), arrays[scan]
            r = np.mean([pearsonr(p_[:, k], y[:, k]).statistic for k in range(64)])
            mse = mean_squared_error(y, p_)
            r2_eval = r2_score(y, p_, multioutput='uniform_average')
            residual = ((p_-y)**2).sum(0)
            r2_train = np.mean(1-residual/((y-train_mean)**2).sum(0))
            edge = np.triu_indices(64, k=1)
            pred_edges, true_edges = np.corrcoef(p_.T)[edge], np.corrcoef(y.T)[edge]
            row = {'roi_r': r, 'mse': mse, 'rmse': np.sqrt(mse), 'r2_eval': r2_eval, 'r2_train': r2_train,
                   'edge_r': pearsonr(pred_edges, true_edges).statistic, 'edge_mse': mean_squared_error(pred_edges, true_edges),
                   'bias': np.mean(p_-y), 'prediction_variance': np.var(p_)}
            person = re.fullmatch(r'(sub\d+)-scan\d+', scan).group(1)
            groups.setdefault(person, []).append(row)
    out = {k: float(np.mean([np.mean([x[k] for x in rows]) for rows in groups.values()])) for k in next(iter(groups.values()))[0]}
    for key, value in out.items():
        if not np.isclose(value, previous[key], rtol=1e-7, atol=1e-7):
            raise ValueError(f'Independent metric mismatch: {key}')
    (root/f'{stem}-independent.json').write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
