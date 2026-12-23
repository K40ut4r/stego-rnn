"""LSTM / GRU detectors and the MLP control (plan section 7).

All three pool over the same 256 block steps: the RNNs average their outputs
over time (not the last step); the MLP averages the block features first.
If the MLP matches the RNN, the sequence order adds nothing. The reverse does not hold: an
RNN can win because it processes each block before averaging. Only the shuffled-block runs
test order.
"""
import torch.nn as nn


class StegoRNN(nn.Module):
    def __init__(self, n_features, kind="lstm", hidden=64, layers=2, dropout=0.2,
                 bidirectional=True):
        super().__init__()
        cls = {"lstm": nn.LSTM, "gru": nn.GRU}[kind]
        self.rnn = cls(n_features, hidden, layers, batch_first=True,
                       bidirectional=bidirectional, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden * (2 if bidirectional else 1), 1)

    def forward(self, x):  # x: (B, T, F)
        out, _ = self.rnn(x)
        return self.head(out.mean(dim=1)).squeeze(1)


class MeanMLP(nn.Module):
    """Control: average block features over the image, then classify."""

    def __init__(self, n_features, hidden=64, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_features, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):  # x: (B, T, F)
        return self.net(x.mean(dim=1)).squeeze(1)


def build_model(kind, n_features, **kw):
    if kind == "mlp":
        return MeanMLP(n_features, hidden=kw.get("hidden", 64), dropout=kw.get("dropout", 0.2))
    return StegoRNN(n_features, kind=kind, **kw)


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
