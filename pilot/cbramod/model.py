"""Official CBraMod with the approved four-bin linear BOLD readout."""
import torch
from torch import nn
from models.cbramod import CBraMod


def pool(tokens):
    if tokens.ndim != 4 or tuple(tokens.shape[1:]) != (26, 16, 200):
        raise ValueError('Expected channel, time and embedding axes')
    return tokens.mean(1).reshape(len(tokens), 4, 4, 200).mean(2).flatten(1)


class Regressor(nn.Module):
    def __init__(self, checkpoint=None, frozen=False, head_seed=12345):
        super().__init__()
        self.backbone = CBraMod()
        if checkpoint is not None:
            result = self.backbone.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
            if result.missing_keys or result.unexpected_keys:
                raise ValueError('Incomplete checkpoint')
        self.backbone.proj_out = nn.Identity()
        self.frozen = frozen
        if frozen:
            self.backbone.requires_grad_(False)
            self.backbone.eval()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(head_seed)
            self.head = nn.Linear(800, 64)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.backbone.eval()
        return self

    def forward(self, x):
        if x.ndim == 2:
            if not self.frozen or x.shape[1] != 800:
                raise ValueError('Cached features require a frozen encoder')
            return self.head(x)
        if self.frozen:
            with torch.no_grad():
                tokens = self.backbone(x)
        else:
            tokens = self.backbone(x)
        return self.head(pool(tokens))
