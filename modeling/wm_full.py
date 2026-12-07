import torch
import torch.nn as nn
import torch.nn.functional as F

import os
HORIZONS = tuple(int(x) for x in os.environ.get("WM_HZ", "1,6,12,24,48").split(","))


def mlp(i, h, o, zero_last=False):
    m = nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))
    if zero_last:
        nn.init.zeros_(m[-1].weight); nn.init.zeros_(m[-1].bias)
    return m


class Heads(nn.Module):
    def __init__(self, d, hidden, K):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.aux = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.mean = nn.Linear(hidden, K); nn.init.zeros_(self.mean.weight); nn.init.zeros_(self.mean.bias)
        self.logstd = nn.Linear(hidden, K); self.meas = nn.Linear(hidden, K); self.term = nn.Linear(hidden, 3)

    def forward(self, f, P):
        g = self.body(f); a = self.aux(f.detach())
        return {"mean": P + self.mean(g), "logstd": self.logstd(a).clamp(-5, 2), "meas": self.meas(a), "term": self.term(g)}


class LatentWM(nn.Module):
    def __init__(self, d_obs, d_act, d_static, K, hidden=256, stoch=32, deterministic=False):
        super().__init__()
        self.H, self.Z, self.det = hidden, stoch, deterministic
        self.enc = mlp(d_obs + d_static, hidden, hidden)
        self.act = mlp(d_act + d_static, hidden, hidden)
        self.init = mlp(d_static, hidden, hidden)
        self.cell = nn.GRUCell(hidden + stoch, hidden)
        self.prior = mlp(hidden, hidden, 2 * stoch)
        self.post = mlp(2 * hidden, hidden, 2 * stoch)
        self.heads = Heads(hidden + stoch, hidden, K)
        self.d24 = mlp(hidden + stoch, hidden, 1)

    def _stats(self, o):
        m, r = o.chunk(2, -1)
        return m, F.softplus(r) + 0.1

    def _draw(self, m, s, sample):
        return m if (self.det or not sample) else m + s * torch.randn_like(s)

    def filter(self, X, S, d_obs, sample=True):
        B, T, _ = X.shape
        Se = S[:, None, :].expand(B, T, -1)
        E = self.enc(torch.cat([X[..., :d_obs], Se], -1)); A = self.act(torch.cat([X[..., d_obs:], Se], -1))
        h = torch.tanh(self.init(S)); hs, zs, pri, pos = [], [], [], []
        for t in range(T):
            pm, ps = self._stats(self.prior(h)); qm, qs = self._stats(self.post(torch.cat([h, E[:, t]], -1)))
            z = self._draw(qm, qs, sample)
            hs.append(h); zs.append(z); pri.append((pm, ps)); pos.append((qm, qs))
            h = self.cell(torch.cat([z, A[:, t]], -1), h)
        st = lambda xs: torch.stack(xs, 1)
        return {"h": st(hs), "z": st(zs), "A": A, "pm": st([p[0] for p in pri]), "ps": st([p[1] for p in pri]),
                "qm": st([p[0] for p in pos]), "qs": st([p[1] for p in pos])}

    def decode(self, h, z, P):
        return self.heads(torch.cat([h, z], -1), P)

    def rollout(self, f, P, kmax, sample=True, starts=None):
        B, T, H = f["h"].shape
        idx = torch.arange(T, device=P.device) if starts is None else starts
        h, z = f["h"][:, idx], f["z"][:, idx]
        for k in range(1, kmax + 1):
            n = int((idx + k < T).sum())
            if n <= 0:
                return
            idx = idx[:n]
            inp = torch.cat([z[:, :n], f["A"][:, idx + k - 1]], -1)
            h = self.cell(inp.reshape(B * n, -1), h[:, :n].reshape(B * n, H)).view(B, n, H)
            pm, ps = self._stats(self.prior(h)); z = self._draw(pm, ps, sample)
            yield k, self.decode(h, z, P[:, idx]), idx


class DirectModel(nn.Module):
    def __init__(self, d_in, d_act, d_static, K, arch="gru", hidden=256, layers=2, future_act=False, horizons=HORIZONS, max_len=168):
        super().__init__()
        self.arch, self.fa, self.hz = arch, future_act, horizons
        self.inp = mlp(d_in + d_static, hidden, hidden)
        if arch == "gru":
            self.core = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True, dropout=0.1)
        else:
            self.pos = nn.Embedding(max_len, hidden)
            self.core = nn.TransformerEncoder(nn.TransformerEncoderLayer(hidden, 4, hidden * 4, dropout=0.1, batch_first=True, norm_first=True), layers, enable_nested_tensor=False)
        self.heads = nn.ModuleList([Heads(hidden + (d_act if future_act else 0), hidden, K) for _ in horizons])
        self.d24 = mlp(hidden, hidden, 1)

    def encode(self, X, S):
        B, T, _ = X.shape
        h = self.inp(torch.cat([X, S[:, None, :].expand(B, T, -1)], -1))
        if self.arch == "gru":
            return self.core(h)[0]
        h = h + self.pos(torch.arange(T, device=X.device))[None]
        return self.core(h, mask=torch.triu(torch.ones(T, T, dtype=torch.bool, device=X.device), 1))

    def predict(self, h, X, P, d_obs):
        T = h.shape[1]
        if self.fa:
            C = F.pad(torch.cumsum(X[..., d_obs:], 1), (0, 0, 1, 0))
        for head, k in zip(self.heads, self.hz):
            n = T - k
            if n <= 0:
                continue
            f = h[:, :n]
            if self.fa:
                f = torch.cat([f, (C[:, k:k + n] - C[:, :n]) / k], -1)
            yield k, head(f, P[:, :n]), torch.arange(n, device=h.device)


W_NLL = float(os.environ.get("WM_W_NLL", "1"))


def gauss_nll_sums(out, y, m):
    mse = (y - out["mean"]) ** 2
    nll = 0.5 * ((y - out["mean"].detach()) / out["logstd"].exp()) ** 2 + out["logstd"]
    return ((mse + W_NLL * nll) * m).sum((0, 1)), m.sum((0, 1))
