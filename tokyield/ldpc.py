# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Irregular repeat-accumulate (IRA) LDPC code with linear-time encoding and a batched sum-product decoder (the code
of TokTurbo). It codes every code block (K = 184 = 12 tokens of 14 bits plus a 16-bit CRC, rate 1/2) and the long
codewords of LC.

Tanner graph: K information bits and M parity bits (M = K by default, rate 1/2). Every information bit joins `dv`
distinct random checks; check j also joins parity bits j and j-1 (dual diagonal), so p_j = p_{j-1} xor (xor of the
information bits of check j). With M = K every check receives exactly dv information edges; with M != K (the long
codewords of LC) the dv K information edges are spread over the M checks as evenly as possible. Below rate 1/(dv + 1) the information degree is
raised to ceil(M / K), so that every check has an information edge. When 100 random graphs all repeat a check on some
information bit (likely for dv = 4), the last one is repaired by swapping edges between information bits, which
keeps every node degree. LLR convention: L = log P(bit=0) / P(bit=1).
"""
import numpy as np
import torch


class IRACode:
    def __init__(self, K, dv=3, seed=0, device="cpu", M=None):
        M = K if M is None else M
        if M > dv * K:  # low rate: every check needs an information edge
            dv = -(-M // K)
        self.K, self.M, self.N, self.dv = K, M, K + M, dv
        rng = np.random.default_rng(seed)
        for _ in range(100):  # configuration model, reshuffled until no information bit hits a check twice
            sockets = rng.permutation(dv * K)
            chk = sockets // dv if M == K else sockets % M
            info = np.repeat(np.arange(K), dv)
            pairs = chk.reshape(K, dv)
            if all(len(set(r)) == dv for r in pairs):
                break
        else:
            pairs = self._repair(pairs.copy(), rng)
            chk = pairs.reshape(-1)
        par_chk = np.concatenate([np.arange(self.M), np.arange(1, self.M)])
        par_var = np.concatenate([np.arange(self.M), np.arange(self.M - 1)]) + K
        self.var = torch.as_tensor(np.concatenate([info, par_var]), device=device)
        self.chk = torch.as_tensor(np.concatenate([chk, par_chk]), device=device)
        self.info_chk = torch.as_tensor(pairs, device=device)  # (K, dv) checks of each information bit
        self.E = len(self.var)
        self.device = device

    @staticmethod
    def _repair(pairs, rng, rounds=100_000):
        """Swap single edges between information bits until no information bit joins a check twice."""
        K, dv = pairs.shape
        for _ in range(rounds):
            bad = [i for i in range(K) if len(set(pairs[i])) < dv]
            if not bad:
                return pairs
            for i in bad:
                a = int(rng.integers(dv))
                j, b = int(rng.integers(K)), int(rng.integers(dv))
                if pairs[j, b] in pairs[i] or pairs[i, a] in pairs[j]:
                    continue
                pairs[i, a], pairs[j, b] = pairs[j, b], pairs[i, a]
        raise RuntimeError("could not build the IRA graph")

    def encode(self, u):
        """u (B, K) {0,1} int64 -> codeword (B, N) = [u, p]."""
        B = u.shape[0]
        a = torch.zeros(B, self.M, dtype=torch.int64, device=u.device)
        a.scatter_add_(1, self.info_chk.view(1, -1).expand(B, -1), u.repeat_interleave(self.dv, dim=1))
        p = torch.cumsum(a % 2, dim=1) % 2  # accumulator: p_j = xor_{i<=j} a_i
        return torch.cat([u, p], dim=1)

    def syndrome_weight(self, hard):
        """hard (B, N) {0,1} -> (B,) number of unsatisfied parity checks."""
        B = hard.shape[0]
        s = torch.zeros(B, self.M, dtype=torch.int64, device=hard.device)
        s.scatter_add_(1, self.chk.view(1, -1).expand(B, -1), hard[:, self.var])
        return (s % 2).sum(1)

    def syndrome_ok(self, hard):
        """hard (B, N) {0,1} -> (B,) bool, all parity checks satisfied."""
        return self.syndrome_weight(hard) == 0

    @torch.no_grad()
    def decode(self, llr_in, iters=50):
        """Flooding sum-product (tanh rule in the log domain). llr_in (B, N) float -> a posteriori LLRs (B, N)."""
        B = llr_in.shape[0]
        dt = torch.float64
        L = llr_in.to(dt)
        var = self.var.view(1, -1).expand(B, -1)
        chk = self.chk.view(1, -1).expand(B, -1)
        v2c = L[:, self.var]
        app = L
        for _ in range(iters):
            t = torch.tanh((v2c / 2).clamp(-19, 19))
            la = torch.log(t.abs().clamp_min(1e-300))
            neg = (t < 0).to(dt)
            s_la = torch.zeros(B, self.M, dtype=dt, device=L.device).scatter_add_(1, chk, la)
            s_neg = torch.zeros(B, self.M, dtype=dt, device=L.device).scatter_add_(1, chk, neg)
            mag = torch.exp((s_la.gather(1, chk) - la).clamp(max=0)).clamp(max=1 - 1e-15)
            sign = 1 - 2 * ((s_neg.gather(1, chk) - neg) % 2)
            c2v = sign * 2 * torch.atanh(mag)
            tot = torch.zeros(B, self.N, dtype=dt, device=L.device).scatter_add_(1, var, c2v)
            app = L + tot
            v2c = app[:, self.var] - c2v
            if self.syndrome_ok((app < 0).long()).all():
                break
        return app.float()
