"""The Mamba-gated plastic layer (AGENT.md decision 7, the premise test agreed 11-26), installed in P1.5's frozen denoiser.

**The layer** (per stream, H heads of a dk x dv fast-weight matrix S):
- **Read.** At every drawn periphery cell, q = normalise(theta_Q h), the cell's final hidden state h, per head (Titans and
  Gated DeltaNet L2-normalise queries and keys). r = S^T q, and h <- h + W_o r just before the output head.
- **Write**, after each real frame t: S <- alpha_t S - sum_c eta_{t,c} q_{t,c} e_{t,c}^T. Here e = d(world's loss on the
  frame) / d r, through the head only: one gradient step on the world's own loss, with surprise as a gradient (Titans,
  Behrouz et al. 2024) and adaptation at the head (ANIL, Raghu et al. 2020). The error is divided by a running RMS, so
  eta is a step size in units of typical surprise. The frame's cells are summed, each at its own rate (Titans 3.2,
  Eq. 16). TTT's rate has the same form, eta_base sigma(theta_lr x), but TTT's code also averages its mini-batch and
  divides by the head width. This layer does neither.
- **Gates**, the modulator in Backpropamine's sense (Miconi et al. 2019):
  - eta_{t,c} = sigmoid(w [LN(h_{t,c}); LN(b_t)] + c), per head (TTT's learned eta(x) = eta_base sigma(theta_lr x));
  - alpha_t = sigmoid(w' LN(b_t) + c') per head: the data-dependent forgetting of Titans (1 - alpha_t) and Gated
    DeltaNet.
  - b_t is the belief: the denoiser's memory tokens from Mamba, pooled.
- **Starting state:** S_0 is learned. TTT: learning W_0 "significantly improves training stability". It is reset at each
  episode's start (Backpropamine: the Hebbian trace "is initialized to zero at the beginning of each episode").
- **Engineering choices (not from a source):**
  - W_o starts small and random, not zero. With S_0 = 0 and W_o = 0 the write's error, which passes through W_o, would be
    zero and the layer could never start.
  - alpha starts near 1 (bias 4.6, about 0.99), so writes accumulate at the start.

**Modes of the patched head** (den._pl["mode"]):
- "train": the chunk form. The writes run frame by frame inside the head call, with the outer loop's graph kept
  (create_graph), so training differentiates through them (TTT 2.2: "gradients of gradients"). The trajectory is kept
  for the bootstrap rows' target calls.
- "traj": later calls in the same loss (the bootstrap targets, no gradient) read the kept trajectory.
- "fixed": every call reads a given S at the window's last frame (readings: the draws).
- "capture": keep the last frame's hidden state and conditioning (readings: the write pass).
- "off".
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

N_PERIPHERY = 81


class Plastic(nn.Module):
    def __init__(self, W, H=4, dk=32, dv=32):
        super().__init__()
        self.W, self.H, self.dk, self.dv = W, H, dk, dv
        self.q = nn.Linear(W, H * dk, bias=False)
        self.out = nn.Linear(H * dv, W, bias=False)
        with torch.no_grad():
            self.out.weight.mul_(0.1)                                    # small, not zero (see above)
        self.S0 = nn.Parameter(torch.zeros(H, dk, dv))
        self.ln_h, self.ln_b = nn.LayerNorm(W), nn.LayerNorm(W)
        self.eta = nn.Linear(2 * W, H)
        self.alpha = nn.Linear(W, H)
        with torch.no_grad():
            self.eta.weight.zero_(); self.eta.bias.zero_()               # eta starts at 0.5 everywhere
            self.alpha.weight.zero_(); self.alpha.bias.fill_(4.6)        # alpha starts at about 0.99
        self.register_buffer("err_rms", torch.ones(()))                 # the running RMS of the write's error
        self.register_buffer("rms_set", torch.zeros((), dtype=torch.bool))   # seeded by its first measurement
        self.ema = 0.99

    def query(self, h):
        """h [..., W] -> q [..., H, dk], unit per head."""
        return F.normalize(self.q(h.float()).unflatten(-1, (self.H, self.dk)), dim=-1)

    def read(self, S, q):
        """S [B, H, dk, dv], q [B, C, H, dk] -> the residual [B, C, W] and r [B, C, H, dv]."""
        r = torch.einsum("bhkv,bchk->bchv", S, q)
        return self.out(r.flatten(-2)), r

    def gates(self, h, b):
        """h [B, C, W] cells, b [B, W] belief -> eta [B, C, H], alpha [B, H]."""
        lb = self.ln_b(b.float())
        eta = torch.sigmoid(self.eta(torch.cat([self.ln_h(h.float()), lb[:, None].expand(-1, h.shape[1], -1)], -1)))
        return eta, torch.sigmoid(self.alpha(lb))

    def write(self, S, q, e, eta, alpha):
        """S <- alpha S - sum_c eta q e^T, e the error [B, C, H, dv] already normalised."""
        return alpha[..., None, None] * S - torch.einsum("bch,bchk,bchv->bhkv", eta, q, e)


def install(den, pl):
    """Patch den.head and den.embed. den._pl holds the mode and its context."""
    head = type(den).head.__get__(den)
    embed = den.embed
    den.plastic = pl
    den._pl = {"mode": "off"}

    def embed_(x, memory, fix):
        if isinstance(memory, tuple):
            den._pl["belief"] = memory[0].float().mean(-2)               # [B, T, W] the memory tokens, pooled
        else:
            den._pl["belief"] = memory.float().mean(-2)
        return embed(x, memory, fix)
    den.embed = embed_

    def frame_c(c, j):
        return tuple(z[:, j:j + 1] for z in c)

    def add(h, res):
        """h [B, 1, n, W] + res [B, C, W] at the periphery cells."""
        return torch.cat([h[:, :, :N_PERIPHERY] + res[:, None].to(h.dtype), h[:, :, N_PERIPHERY:]], 2)

    def head_(h, c):
        ctx = den._pl
        mode = ctx["mode"]
        if mode == "off":
            return head(h, c)
        if mode == "capture":
            ctx["h"], ctx["c"] = h[:, -1].detach(), tuple(z[:, -1:].detach() for z in c)
            ctx["b"] = ctx["belief"][:, -1]
            return head(h, c)
        if mode == "fixed":                                              # the window's last frame reads the given S
            with torch.autocast(device_type=h.device.type, enabled=False):
                res, _ = pl.read(ctx["S"].float(), pl.query(h[:, -1, :N_PERIPHERY]))
            h = torch.cat([h[:, :-1], add(h[:, -1:], res)], 1)
            return head(h, c)
        if mode == "traj":                                               # the bootstrap targets: the kept trajectory, these rows
            rows, St, on = ctx["rows"], ctx["S_traj"][ctx["rows"]].float(), ctx["on"][ctx["rows"]]
            with torch.autocast(device_type=h.device.type, enabled=False):
                q = pl.query(h[:, :, :N_PERIPHERY])                      # [b, T, C, H, dk]
                r = torch.einsum("bthkv,btchk->btchv", St, q)
                res = pl.out(r.flatten(-2)) * on[..., None, None]         # zero on the prefix and invalid frames
            h = torch.cat([h[:, :, :N_PERIPHERY] + res.to(h.dtype), h[:, :, N_PERIPHERY:]], 2)
            return head(h, c)
        assert mode == "train"
        P, x0p, wp, on = ctx["P"], ctx["x0p"], ctx["wp"], ctx["on"]          # on [B, T]: valid trained frames
        S, ep_cur = ctx["S"], ctx["ep"]
        episode = ctx["episode"]
        B, T = h.shape[:2]
        outs, traj, stats = [], [], {"eta": [], "alpha": [], "err": []}
        for j in range(T):
            hj = h[:, j:j + 1]
            if j < P:
                outs.append(head(hj, frame_c(c, j))); traj.append(S.detach()); continue
            new = (episode[:, j] != ep_cur) & (on[:, j] > 0)                 # an episode starts: S back to S_0
            S = torch.where(new[:, None, None, None], pl.S0[None].expand_as(S), S)
            ep_cur = torch.where(new, episode[:, j], ep_cur)
            traj.append(S.detach())
            with torch.autocast(device_type=h.device.type, enabled=False):
                q = pl.query(hj[:, 0, :N_PERIPHERY])
                res, r = pl.read(S, q)
            res = res * on[:, j][:, None, None]
            oj = head(add(hj, res), frame_c(c, j))
            outs.append(oj)
            # the write: one gradient step on the world's own loss on this frame (the observed frame's flow error)
            with torch.enable_grad(), torch.autocast(device_type=h.device.type, enabled=False):
                lj = (wp[:, j][:, None, None] * (oj[0][:, 0].float() - x0p[:, j].float()) ** 2).sum()
                e, = torch.autograd.grad(lj, r, create_graph=ctx["create_graph"], retain_graph=True)
                with torch.no_grad():
                    m = on[:, j]
                    if m.any() and ctx.get("update_rms", False):
                        rms = e[m > 0].pow(2).mean().sqrt()
                        if bool(pl.rms_set):
                            pl.err_rms.mul_(pl.ema).add_((1 - pl.ema) * rms)
                        else:
                            pl.err_rms.copy_(rms); pl.rms_set.fill_(True)
                eta, alpha = pl.gates(hj[:, 0, :N_PERIPHERY], ctx["belief"][:, j])
                eta = eta * on[:, j][:, None, None]
                alpha = torch.where(on[:, j][:, None] > 0, alpha, torch.ones_like(alpha))
                # its value now, not the buffer: the buffer is updated in place while earlier writes' graphs are kept
                S = pl.write(S, q, e / float(pl.err_rms), eta, alpha)
            if on[:, j].any():
                stats["eta"].append(float(eta[on[:, j] > 0].mean())); stats["alpha"].append(float(alpha[on[:, j] > 0].mean()))
                stats["err"].append(float(e.detach().pow(2).mean().sqrt()))
        ctx.update({"S_end": S.detach(), "ep_end": ep_cur, "S_traj": torch.stack(traj, 1), "mode": "traj", "stats": stats})
        return tuple(torch.cat(z, 1) for z in zip(*outs))
    den.head = head_
