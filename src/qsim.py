"""Batched GPU statevector simulator + models for the ICLR27 #10086 rebuttal.

Wire convention matches PennyLane: wire 0 is the most significant bit.
QHA forward is checked against the PennyLane TorchLayer in check_equiv.py.
"""
import math, os, sys
import numpy as np
import torch
import torch.nn as nn

CDT = torch.complex64


def zmat(n, device):
    idx = torch.arange(1 << n, device=device)
    bits = torch.stack([(idx >> (n - 1 - w)) & 1 for w in range(n)], dim=1)  # (2^n, n)
    return (1 - 2 * bits).float()                                             # +1 for |0>, -1 for |1>


def pairs_for(n, entangler):
    if entangler == "all":
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    if entangler == "ring":
        return [(i, (i + 1) % n) for i in range(n)] if n > 2 else [(0, 1)]
    if entangler == "butterfly":
        p, d = [], 1
        while d < n:
            p += [(i, i + d) for i in range(n) if i + d < n]
            d *= 2
        return p
    return []


def apply_1q(psi, U, w, n):
    """psi: (B, 2^n) complex; U: (2,2) or (B,2,2) complex; acts on wire w."""
    B = psi.shape[0]
    v = psi.view(B, 1 << w, 2, 1 << (n - 1 - w))
    if U.dim() == 2:
        v = torch.einsum("ij,bajc->baic", U, v)
    else:
        v = torch.einsum("bij,bajc->baic", U, v)
    return v.reshape(B, -1)


def ry_mat(th):
    """th: scalar tensor or (B,) -> (2,2) or (B,2,2) complex"""
    c, s = torch.cos(th / 2), torch.sin(th / 2)
    m = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)
    return m.to(CDT)


def rx_mat(th):
    c, s = torch.cos(th / 2).to(CDT), torch.sin(th / 2).to(CDT)
    mi = -1j * s
    return torch.stack([torch.stack([c, mi], -1), torch.stack([mi, c], -1)], -2)


def rz_diag_all(phi, Z):
    """product of RZ(phi_w) on every wire. phi: (B,n) or (n,) real. Z: (2^n,n). returns phase (.,2^n)"""
    # RZ(phi) = diag(e^{-i phi/2}, e^{+i phi/2}) = exp(-i phi z /2) with z=+1 for |0>
    ang = -0.5 * (phi @ Z.T)
    return torch.polar(torch.ones_like(ang), ang)


H_MAT = torch.tensor([[1, 1], [1, -1]], dtype=CDT) / math.sqrt(2)


class QHASim(nn.Module):
    """Exact re-implementation of d0_order_k_gap.QuantumAttnHead.
    per layer: H on every wire, RZ(enc_w*x), IsingZZ(zz_w) over `pairs`, RY(rot_w); readout <Z_w> -> Linear.
    train_zz=False freezes the couplings (fixed-mixer control); zz_fixed sets their value.
    phase_bias=True adds a trainable phase to every encoding rotation, RZ(enc_w*x + bias_w)."""

    def __init__(self, n, n_layers=3, entangler="all", train_zz=True, zz_fixed=None, seed_init=None,
                 phase_bias=False):
        super().__init__()
        self.n, self.L = n, n_layers
        self.pairs = pairs_for(n, entangler)
        P = max(1, len(self.pairs))
        g = torch.Generator().manual_seed(seed_init) if seed_init is not None else None
        u = lambda *s: torch.rand(*s, generator=g) * 2 * math.pi   # TorchLayer default init U[0,2pi)
        self.enc_w = nn.Parameter(u(n_layers, n))
        zz = u(n_layers, P) if zz_fixed is None else torch.full((n_layers, P), float(zz_fixed))
        if train_zz:
            self.zz_w = nn.Parameter(zz)
        else:
            self.register_buffer("zz_w", zz)
        self.rot_w = nn.Parameter(u(n_layers, n))
        self.bias_w = nn.Parameter(u(n_layers, n)) if phase_bias else None
        self.head = nn.Linear(n, 2)
        self.register_buffer("Z", zmat(n, "cpu"))
        if self.pairs:
            pi = torch.tensor([p[0] for p in self.pairs]); pj = torch.tensor([p[1] for p in self.pairs])
            self.register_buffer("ZZ", self.Z[:, pi] * self.Z[:, pj])     # (2^n, P)
        else:
            self.ZZ = None

    def expvals(self, x):
        n, B = self.n, x.shape[0]
        Z = self.Z
        psi = torch.zeros(B, 1 << n, dtype=CDT, device=x.device); psi[:, 0] = 1
        Hm = H_MAT.to(x.device)
        for L in range(self.L):
            for w in range(n):
                psi = apply_1q(psi, Hm, w, n)
            phi = self.enc_w[L][None, :] * x
            if self.bias_w is not None:
                phi = phi + self.bias_w[L][None, :]
            psi = psi * rz_diag_all(phi, Z)
            if self.ZZ is not None:
                ang = -0.5 * (self.ZZ @ self.zz_w[L])                       # IsingZZ = exp(-i th/2 ZZ)
                psi = psi * torch.polar(torch.ones_like(ang), ang)[None, :]
            for w in range(n):
                psi = apply_1q(psi, ry_mat(self.rot_w[L, w]), w, n)
        prob = psi.real ** 2 + psi.imag ** 2
        return prob @ Z                                                     # (B,n)

    def forward(self, x):
        return self.head(self.expvals(x))


class GenericVQC(nn.Module):
    """Standard hardware-efficient data re-uploading VQC (Perez-Salinas-style / Schuld et al.):
    per layer: RX(enc_w*x) per wire, trainable RY,RZ per wire, fixed CNOT entangler
    (ring or all-to-all ladder). Readout <Z_w> -> Linear. No trainable two-qubit parameters.
    rz="train" is the generic circuit; rz="none" removes the RZ layer, which leaves only real trainable
    and entangling gates; rz="T" replaces it by a fixed T gate (RZ(pi/4)) on every wire."""

    def __init__(self, n, n_layers=3, cnot="ring", seed_init=None, rz="train"):
        super().__init__()
        self.n, self.L = n, n_layers
        g = torch.Generator().manual_seed(seed_init) if seed_init is not None else None
        u = lambda *s: torch.rand(*s, generator=g) * 2 * math.pi
        self.enc_w = nn.Parameter(u(n_layers, n))
        self.ry = nn.Parameter(u(n_layers, n))
        rz0 = u(n_layers, n)
        if rz == "train":
            self.rz = nn.Parameter(rz0)
        elif rz in ("none", "T"):
            self.register_buffer("rz", torch.full((n_layers, n), 0.0 if rz == "none" else math.pi / 4))
        else:
            raise ValueError(rz)
        self.head = nn.Linear(n, 2)
        self.register_buffer("Z", zmat(n, "cpu"))
        if cnot == "ring":
            cn = [(i, (i + 1) % n) for i in range(n)]
        elif cnot == "all":
            cn = [(i, j) for i in range(n) for j in range(i + 1, n)]
        else:
            raise ValueError(cnot)
        # compose the fixed CNOT layer into one permutation of basis indices
        idx = torch.arange(1 << n)
        perm = idx.clone()
        for (c, t) in cn:   # apply sequentially: new_state[j] = old_state[f^{-1}(j)]; CNOT is an involution
            cb = (perm >> (n - 1 - c)) & 1
            perm = perm ^ (cb << (n - 1 - t))
        # perm[i] = image of basis state i after the full CNOT layer
        inv = torch.empty_like(perm); inv[perm] = idx
        self.register_buffer("inv", inv)

    def forward(self, x):
        n, B = self.n, x.shape[0]
        psi = torch.zeros(B, 1 << n, dtype=CDT, device=x.device); psi[:, 0] = 1
        for L in range(self.L):
            th = self.enc_w[L][None, :] * x                                  # (B,n)
            for w in range(n):
                psi = apply_1q(psi, rx_mat(th[:, w]), w, n)
                psi = apply_1q(psi, ry_mat(self.ry[L, w]), w, n)
            psi = psi * rz_diag_all(self.rz[L], self.Z)[None, :]
            psi = psi[:, self.inv]
        prob = psi.real ** 2 + psi.imag ** 2
        return self.head(prob @ self.Z)


class MLPMixer(nn.Module):
    """Input-independent learned token mixer (MLP-Mixer): token-mixing MLP shared over channels,
    channel MLP, mean pool, linear head."""

    def __init__(self, n, d=8, h_tok=8, h_ch=16, blocks=1):
        super().__init__()
        self.emb = nn.Linear(1, d)
        self.blocks = nn.ModuleList()
        for _ in range(blocks):
            self.blocks.append(nn.ModuleDict(dict(
                ln1=nn.LayerNorm(d), tok=nn.Sequential(nn.Linear(n, h_tok), nn.GELU(), nn.Linear(h_tok, n)),
                ln2=nn.LayerNorm(d), ch=nn.Sequential(nn.Linear(d, h_ch), nn.GELU(), nn.Linear(h_ch, d)))))
        self.head = nn.Linear(d, 2)

    def forward(self, x):
        h = self.emb(x.unsqueeze(-1))                      # (B,n,d)
        for b in self.blocks:
            h = h + b["tok"](b["ln1"](h).transpose(1, 2)).transpose(1, 2)
            h = h + b["ch"](b["ln2"](h))
        return self.head(h.mean(1))


class FNetMixer(nn.Module):
    """Fixed (parameter-free) token mixer: real part of 2D DFT over (tokens, channels) as in FNet,
    plus learned position embedding and channel MLP."""

    def __init__(self, n, d=8, h_ch=16, blocks=2):
        super().__init__()
        self.emb = nn.Linear(1, d); self.pos = nn.Parameter(torch.randn(n, d) * 0.02)
        self.blocks = nn.ModuleList()
        for _ in range(blocks):
            self.blocks.append(nn.ModuleDict(dict(
                ln1=nn.LayerNorm(d), ln2=nn.LayerNorm(d),
                ch=nn.Sequential(nn.Linear(d, h_ch), nn.GELU(), nn.Linear(h_ch, d)))))
        self.head = nn.Linear(d, 2)

    def forward(self, x):
        h = self.emb(x.unsqueeze(-1)) + self.pos
        for b in self.blocks:
            h = b["ln1"](h + torch.fft.fft2(h).real)
            h = b["ln2"](h + b["ch"](h))
        return self.head(h.mean(1))


class HOFMClean(nn.Module):
    """Blondel et al. (2016) HOFM, counting only factors actually used.
    degrees: which ANOVA degrees t>=2 to include (e.g. [2..6] or [6] only).
    init_scale controls N(0, s^2) init of the factors (matters a lot for high degree)."""

    def __init__(self, n, rank=8, degrees=(2, 3, 4, 5, 6), init_scale=0.1, linear=True):
        super().__init__()
        self.degrees = list(degrees)
        self.V = nn.ParameterDict({str(t): nn.Parameter(torch.randn(n, rank) * init_scale) for t in self.degrees})
        self.beta = nn.Parameter(torch.ones(len(self.degrees)))
        self.b0 = nn.Parameter(torch.zeros(1))
        self.w = nn.Parameter(torch.zeros(n)) if linear else None
        self.tmax = max(self.degrees)

    @staticmethod
    def anova(z, t):
        # elementary symmetric polynomial e_t(z_1..z_n) per rank column, via the standard DP (stable)
        B, n, r = z.shape
        e = [torch.ones(B, r, device=z.device)] + [torch.zeros(B, r, device=z.device) for _ in range(t)]
        for i in range(n):
            zi = z[:, i, :]
            for tt in range(t, 0, -1):
                e[tt] = e[tt] + zi * e[tt - 1]
        return e[t]

    def forward(self, x):
        s = self.b0 + (x @ self.w if self.w is not None else 0)
        # one shared DP over all degree-specific factor sets: V (D,n,r) -> z (B,D,n,r)
        V = torch.stack([self.V[str(t)] for t in self.degrees], 0)
        z = x[:, None, :, None] * V[None]
        B, D, n, r = z.shape
        e = [torch.ones(B, D, r, device=x.device)] + [torch.zeros(B, D, r, device=x.device)] * self.tmax
        for i in range(n):
            zi = z[:, :, i, :]
            for tt in range(self.tmax, 0, -1):
                e[tt] = e[tt] + zi * e[tt - 1]
        E = torch.stack(e, 1)                                    # (B, tmax+1, D, r)
        deg = torch.tensor(self.degrees, device=x.device)
        sel = E[:, deg, torch.arange(D, device=x.device), :]     # (B, D, r): e_{t_d} of factor set d
        s = s + (sel.sum(-1) * self.beta[None]).sum(-1)
        return torch.stack([-s, s], -1)


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
