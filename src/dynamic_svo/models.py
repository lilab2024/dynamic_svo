# Controller architectures (D060). Each maps (B, HISTORY_STEPS, N_FEATURES) to (B,) accelerations in m/s2.
import torch
from torch import nn

from . import constants as C


class LSTMPolicy(nn.Module):
    def __init__(self, hidden=64, layers=2):
        super().__init__()
        self.lstm = nn.LSTM(C.N_FEATURES, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, hist):
        out, _ = self.lstm(hist)
        return C.FEATURE_SCALE['accel'] * self.head(out[:, -1]).squeeze(-1)


ARCHITECTURES = {'lstm': LSTMPolicy}


def build(arch):
    if arch not in ARCHITECTURES:
        raise ValueError('architecture not implemented yet: ' + str(arch))
    return ARCHITECTURES[arch]()


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
