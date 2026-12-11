"""Use only the pinned reference LeJEPA loss definitions."""
import ast
import copy
from pathlib import Path
import subprocess

import torch
from torch import nn
from torch.distributed.nn import all_reduce

from extract import digest

REVISION = "e10d4279c607b8068f7fcf08946e61117e1880a6"
SOURCE_SHA = "54099fe163ae8d3d994af71192c25972f1eee16b80e32e5417f08b1817d66a86"
ROOT = Path(".work/upstream/stable-pretraining")
LAMBD = .02
N_SLICES = 256


def reference():
    revision = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()
    path = ROOT / "stable_pretraining/methods/lejepa.py"
    if revision != REVISION or digest(path) != SOURCE_SHA:
        raise ValueError("stable-pretraining LeJEPA reference changed")
    module = ast.parse(path.read_text(), filename=str(path))
    nodes = {node.name: node for node in module.body if isinstance(node, ast.ClassDef)}
    loss = copy.deepcopy(next(item for item in nodes["LeJEPA"].body
                              if isinstance(item, ast.FunctionDef) and item.name == "_compute_loss"))
    loss.decorator_list = []
    definitions = ast.Module(body=[nodes["EppsPulley"], nodes["SlicedEppsPulley"], loss], type_ignores=[])
    namespace = {"torch": torch, "nn": nn, "all_reduce": all_reduce}
    exec(compile(definitions, str(path), "exec"), namespace)
    return namespace["SlicedEppsPulley"], namespace["_compute_loss"]


def test_reference():
    sigreg, loss = reference()
    values = torch.randn(2, 19, 7, generator=torch.Generator().manual_seed(29), requires_grad=True)
    total, invariance, regularizer = loss(values, 2, sigreg(num_slices=N_SLICES), LAMBD)
    expected_invariance = (values[0] - values[1]).square().mean() / 4
    directions = torch.randn(7, N_SLICES, generator=torch.Generator().manual_seed(0))
    directions = directions / directions.norm(dim=0)
    integration = torch.linspace(0, 3, 17)
    projected = values.flatten(0, 1) @ directions
    cf = torch.exp(1j * projected[..., None] * integration).mean(dim=0)
    phi = torch.exp(-integration.square() / 2)
    expected_sigreg = torch.trapezoid((cf - phi).abs().square() * 2 * phi, integration).mean() * len(projected)
    for observed, expected in ((invariance, expected_invariance), (regularizer, expected_sigreg),
                               (total, expected_invariance + LAMBD * expected_sigreg)):
        torch.testing.assert_close(observed, expected)
    actual_grad = torch.autograd.grad(total, values)[0]
    expected_grad = torch.autograd.grad(expected_invariance + LAMBD * expected_sigreg, values)[0]
    torch.testing.assert_close(actual_grad, expected_grad)


if __name__ == "__main__":
    test_reference()
    print("LeJEPA reference invariance, SIGReg and gradients match the independent calculation")
