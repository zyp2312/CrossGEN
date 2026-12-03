"""Parent provenance and sparse residual relations for CrossGEN."""
from __future__ import annotations
import math
import torch
from torch import Tensor
import torch.nn.functional as F

def build_provenance(n_real: int, parents: Tensor, lam: Tensor | float) -> Tensor:
    """Return [real+virtual,real] parent weights, with real-node identity rows."""
    if n_real < 1 or parents.ndim != 2 or parents.shape[1] != 2:
        raise ValueError('expected n_real >= 1 and parents [M,2]')
    if parents.dtype not in (torch.int32, torch.int64):
        raise TypeError('parent indices must be integer')
    if parents.numel() and ((parents < 0).any() or (parents >= n_real).any()):
        raise ValueError('parent index out of range')
    m = parents.shape[0]
    lam = torch.as_tensor(lam, dtype=torch.float64, device=parents.device)
    if lam.ndim == 0:
        lam = lam.expand(m)
    if lam.shape != (m,) or not torch.isfinite(lam).all() or ((lam < 0) | (lam > 1)).any():
        raise ValueError('lam must be finite in [0,1] with shape [M]')
    p = torch.zeros((n_real + m, n_real), dtype=torch.float64, device=parents.device)
    p[:n_real] = torch.eye(n_real, dtype=p.dtype, device=p.device)
    if m:
        rows = torch.arange(m, device=p.device) + n_real
        p[rows, parents[:, 0]] += lam
        p[rows, parents[:, 1]] += 1.0 - lam
    return p

def provenance_mass(p: Tensor | None, n_nodes: int, alpha: float, *, dtype: torch.dtype, device: torch.device) -> Tensor:
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError('alpha must be finite and nonnegative')
    if p is None:
        return torch.full((n_nodes,), 1.0 / n_nodes, dtype=dtype, device=device)
    if p.ndim != 2 or p.shape[0] != n_nodes or p.shape[1] < 1:
        raise ValueError('P must have shape [n+M,n]')
    n_real = p.shape[1]
    p64 = p.to(device=device, dtype=torch.float64)
    if not torch.isfinite(p64).all() or (p64 < 0).any():
        raise ValueError('P must be finite and nonnegative')
    if not torch.allclose(p64.sum(-1), torch.ones(n_nodes, device=device, dtype=p64.dtype), rtol=0.0, atol=1e-12):
        raise ValueError('every P row must sum to one')
    if not torch.allclose(p64[:n_real], torch.eye(n_real, device=device, dtype=p64.dtype), rtol=0.0, atol=1e-12):
        raise ValueError('the first n rows of P must be real-node identities')
    m = n_nodes - n_real
    if not m:
        return torch.full((n_nodes,), 1.0 / n_real, dtype=dtype, device=device)
    if alpha <= 0:
        raise ValueError('alpha must be positive when virtual nodes are present')
    virtual_p = p64[n_real:]
    # Downweight repeatedly sampled parents before distributing virtual mass.
    coverage = virtual_p.sum(0)
    inverse_coverage = torch.where(coverage > 0, coverage.reciprocal(), torch.zeros_like(coverage))
    virtual_score = (virtual_p * inverse_coverage[None, :]).sum(-1)
    if not torch.isfinite(virtual_score).all() or (virtual_score <= 0).any():
        raise ValueError('every virtual node must have positive real-source provenance')
    real_mu = torch.full((n_real,), 1.0 / (1.0 + alpha) / n_real, dtype=p64.dtype, device=device)
    virtual_mu = alpha / (1.0 + alpha) * virtual_score / virtual_score.sum()
    mu = torch.cat((real_mu, virtual_mu))
    if not torch.isfinite(mu).all() or (mu < 0).any():
        raise FloatingPointError('invalid provenance mass')
    return mu.to(dtype=dtype)

def sparse_relation(history, fc, provenance=None, k=4, virtual_budget=1 / 3):
    """Select up to k real and k virtual neighbors separately for each node.

    Empty real neighborhoods fall back to self/parent weights. Virtual mass is
    at most virtual_budget; the remaining row mass always goes to real nodes.
    """
    b, n, _, _ = history.shape
    real = n if provenance is None else provenance.shape[1]
    centered = (history - history.mean(-1, keepdim=True)).reshape(b, n, -1)
    raw = F.normalize(centered, dim=-1, eps=1e-08)
    encoded = F.normalize(F.linear(centered, fc.weight, None), dim=-1, eps=1e-08)
    score = (0.5 * (raw @ raw.transpose(-1, -2) + encoded @ encoded.transpose(-1, -2))).clamp(0, 1)
    score = score.masked_fill(torch.eye(n, dtype=torch.bool, device=history.device)[None], 0)

    def select(weights):
        if weights.shape[-1] == 0:
            return (weights, weights.sum(-1, keepdim=True))
        values, indices = weights.topk(min(k, weights.shape[-1]), dim=-1)
        sparse = torch.zeros_like(weights).scatter(-1, indices, values)
        total = sparse.sum(-1, keepdim=True)
        return (sparse / total.clamp_min(1e-08), total)
    qr, real_sum = select(score[..., :real])
    fallback = torch.eye(n, device=history.device, dtype=history.dtype) if provenance is None else provenance.to(history)
    qr = torch.where(real_sum > 1e-08, qr, fallback[None])
    if real == n:
        return qr
    mu = provenance_mass(provenance, n, 0.5, dtype=history.dtype, device=history.device)
    qv, virtual_sum = select(score[..., real:] * mu[None, None, real:])
    beta = virtual_budget * (virtual_sum > 1e-08).to(history.dtype)
    return torch.cat(((1 - beta) * qr, beta * qv), dim=-1)
