"""Compare a checkout's default model on deterministic synthetic input only.

Invoke separately for each checkout to avoid Python module-name collisions.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


def state_hash(state):
    h = hashlib.sha256()
    for name, tensor in state.items():
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root')
    p.add_argument('checkpoint')
    p.add_argument('output')
    args = p.parse_args()
    sys.path.insert(0, str(Path(args.root).resolve()))
    from models.cbramod import CBraMod

    torch.set_num_threads(1)
    torch.manual_seed(12345)
    m = CBraMod().eval()
    initial = state_hash(m.state_dict())
    result = m.load_state_dict(torch.load(args.checkpoint, map_location='cpu', weights_only=True), strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    loaded = state_hash(m.state_dict())
    m.proj_out = torch.nn.Identity()
    torch.manual_seed(23456)
    x = torch.randn(1, 3, 4, 200, requires_grad=True)
    y = m(x)
    y.square().mean().backward()
    assert torch.isfinite(y).all() and torch.isfinite(x.grad).all()
    np.savez(args.output, output=y.detach().numpy(), gradient=x.grad.numpy())
    print(json.dumps({'initial': initial, 'loaded': loaded, 'output_shape': list(y.shape),
                      'parameters': sum(p.numel() for p in m.parameters())}))


if __name__ == '__main__':
    main()
