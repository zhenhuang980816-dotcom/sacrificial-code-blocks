# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Coded modulation (the code of TokTurbo; this paper uses QPSK on AWGN): parity puncturing for code rates above 1/2, QPSK and
Gray-labelled 16QAM over AWGN or Rayleigh fast fading, and exact bit LLRs. Convention: unit average energy per real
dimension, so that Es/N0 = 1 / sigma2 per complex symbol, sigma2 being the noise variance per real dimension. QPSK
carries one bit per real dimension, 16QAM two (Gray PAM-4 per dimension). With fading every complex symbol (two
consecutive real dimensions) is scaled by an independent Rayleigh amplitude |h| with E|h|^2 = 1, which the receiver
knows (coherent detection, ideal interleaving). LLR convention: L = log P(bit=0) / P(bit=1)."""
import math

import torch

_PAM4 = [-3.0, -1.0, 1.0, 3.0]          # levels before normalization by sqrt(5)
_B0 = [0, 0, 1, 1]                       # Gray labels of the four levels: 00, 01, 11, 10
_B1 = [0, 1, 1, 0]
BITS_PER_DIM = {"qpsk": 1, "16qam": 2}


def tx_mask(K, M, rate, device="cpu"):
    """Mask over the N = K + M bits of the IRA codeword: every information bit plus an evenly spread subset of
    parity bits, so that K / (number of sent bits) = rate (rate 1/2 sends everything)."""
    keep = max(0, min(M, int(round(K / rate)) - K))
    keep -= keep % 2  # an even number of sent bits fits 16QAM
    m = torch.zeros(K + M, dtype=torch.bool, device=device)
    m[:K] = True
    if keep:
        m[K + torch.floor(torch.arange(keep, device=device) * (M / keep)).long()] = True
    return m


def modulate(bits, mod):
    """bits (B, n) {0,1} -> real channel inputs (B, n / bits per dimension)."""
    if mod == "qpsk":
        return 1.0 - 2.0 * bits.float()
    b = bits.view(bits.shape[0], -1, 2).float()
    return (2 * b[..., 0] - 1) * (3 - 2 * b[..., 1]) / math.sqrt(5.0)


def llr(y, sigma2, mod, amp=None):
    """Exact bit LLRs (B, n) from real channel outputs y (B, n / bits per dimension), with the fading amplitude amp
    of every real dimension (None for AWGN)."""
    if mod == "qpsk":
        return 2 * y / sigma2 if amp is None else 2 * amp * y / sigma2
    lv = torch.tensor(_PAM4, device=y.device, dtype=y.dtype) / math.sqrt(5.0)
    d = -(y[..., None] - (lv if amp is None else amp[..., None] * lv)) ** 2 / (2 * sigma2)  # (B, m, 4)
    b0 = torch.tensor(_B0, device=y.device) == 0
    b1 = torch.tensor(_B1, device=y.device) == 0
    l0 = d[..., b0].logsumexp(-1) - d[..., ~b0].logsumexp(-1)
    l1 = d[..., b1].logsumexp(-1) - d[..., ~b1].logsumexp(-1)
    return torch.stack([l0, l1], -1).reshape(y.shape[0], -1)


def channel_llrs(code_bits, mask, mod, snr_db, gen, fading="awgn"):
    """Send the masked code bits over AWGN or Rayleigh fast fading; returns LLRs over all N code bits (0 for
    punctured bits) and the number of complex channel uses. The AWGN path draws the same noise as before."""
    sigma2 = 10 ** (-snr_db / 10)
    tx = code_bits[:, mask]
    x = modulate(tx, mod)
    amp = None
    if fading == "rayleigh":
        g = torch.randn((x.shape[0], x.shape[1] // 2, 2), generator=gen, device=x.device)
        amp = (g.pow(2).sum(-1) / 2).sqrt().repeat_interleave(2, dim=1)   # |h| of every complex symbol
    elif fading != "awgn":
        raise ValueError(fading)
    y = (x if amp is None else amp * x) + torch.randn(x.shape, generator=gen, device=x.device) * sigma2 ** 0.5
    L = torch.zeros(code_bits.shape, device=code_bits.device)
    L[:, mask] = llr(y, sigma2, mod, amp)
    return L, x.shape[1] / 2
