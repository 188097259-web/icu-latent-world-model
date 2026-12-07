import torch
import torch.nn as nn


class WorldModel(nn.Module):
    def __init__(self, d_in, d_static, n_targets, arch="gru", hidden=128, layers=2, heads=4, dropout=0.1, max_len=168):
        super().__init__()
        self.arch = arch
        self.inp = nn.Sequential(nn.Linear(d_in + d_static, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        if arch == "gru":
            self.core = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        elif arch == "transformer":
            self.pos = nn.Embedding(max_len, hidden)
            layer = nn.TransformerEncoderLayer(hidden, heads, hidden * 4, dropout=dropout, batch_first=True, norm_first=True)
            self.core = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        else:
            raise ValueError(arch)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, n_targets))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)

    def forward(self, X, S, P):
        B, T, _ = X.shape
        h = self.inp(torch.cat([X, S[:, None, :].expand(B, T, -1)], -1))
        if self.arch == "gru":
            h, _ = self.core(h)
        else:
            h = h + self.pos(torch.arange(T, device=X.device))[None]
            mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=X.device), 1)
            h = self.core(h, mask=mask)
        return P + self.head(h)


def masked_mse(pred, Y, YM):
    se = ((pred - Y) ** 2 * YM).sum((0, 1))
    n = YM.sum((0, 1))
    ok = n > 0
    return (se[ok] / n[ok]).mean()
