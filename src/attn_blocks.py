"""Kernelised / higher-order attention variants wrapped in the SAME block as the softmax head
(d0_order_k_gap.ClassicalAttnHead): token embedding + learned positions, attention mixing,
residual + LayerNorm, 2-layer GELU FFN with residual + LayerNorm, mean-pool, linear head.
Only the mixing operator differs. Scoring maps are copied from d0_order_k_gap (PerformerAttn,
PolyAttn, HOTAttn); multi-head is not used there either."""
import torch, torch.nn as nn


class PerformerMix(nn.Module):
    def __init__(self, d, n_feat=32):
        super().__init__()
        self.Wq, self.Wk, self.Wv = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.register_buffer("omega", torch.randn(d, n_feat))

    def _phi(self, z):
        return torch.exp(z @ self.omega - 0.5 * (z * z).sum(-1, keepdim=True)) / (self.omega.shape[1] ** 0.5)

    def forward(self, h):
        qf, kf, v = self._phi(self.Wq(h)), self._phi(self.Wk(h)), self.Wv(h)
        z = 1.0 / (qf @ kf.sum(1, keepdim=True).transpose(1, 2) + 1e-6)
        return (qf @ (kf.transpose(1, 2) @ v)) * z


class PolyMix(nn.Module):
    def __init__(self, d, degree=3):
        super().__init__()
        self.Wq, self.Wk, self.Wv = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.c = nn.Parameter(torch.ones(1)); self.degree = degree

    def forward(self, h):
        s = (self.Wq(h) @ self.Wk(h).transpose(1, 2)) / (h.shape[-1] ** 0.5) + self.c
        s = torch.sign(s) * (s.abs() ** self.degree)
        return torch.softmax(s, -1) @ self.Wv(h)


class HOTMix(nn.Module):
    def __init__(self, d, order=3):
        super().__init__()
        self.maps = nn.ModuleList([nn.Linear(d, 2 * d) for _ in range(max(1, order - 1))])
        self.Wv = nn.Linear(d, d)

    def forward(self, h):
        A = torch.ones(h.shape[0], h.shape[1], h.shape[1], device=h.device)
        for m in self.maps:
            q, k = m(h).chunk(2, -1)
            A = A * torch.softmax((q @ k.transpose(1, 2)) / (q.shape[-1] ** 0.5), -1)
        A = A / (A.sum(-1, keepdim=True) + 1e-6)
        return A @ self.Wv(h)


class AttnBlock(nn.Module):
    def __init__(self, n, mix="performer", d_model=16):
        super().__init__()
        d = d_model
        self.tok = nn.Linear(1, d); self.pos = nn.Parameter(torch.randn(n, d) * 0.02)
        self.mix = {"performer": PerformerMix, "poly": PolyMix, "hot": HOTMix}[mix](d)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.head = nn.Linear(d, 2)

    def forward(self, x):
        h = self.tok(x.unsqueeze(-1)) + self.pos
        h = self.ln1(h + self.mix(h))
        h = self.ln2(h + self.ff(h))
        return self.head(h.mean(1))
