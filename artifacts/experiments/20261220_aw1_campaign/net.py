"""Read-only policy streams. One candidate-independent prior and a causal observation update."""

import time, math, json, subprocess, os, shutil
from pathlib import Path
import torch, numpy as np
from torch import nn
import torch.nn.functional as F
from saccade import model as M, gaze_rollout as GR, chooser as C

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
CK = P.parent / "saccade_ap1/p1_world1/ckpt_10.pt"
OLD = P / "20261217_active_recollection/run"
RUN = ROOT / "run"
DEV = torch.device("cuda")


def save(k, d):
    f = ROOT / (k + ".json")
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1, allow_nan=False) + "\n")
    tmp.replace(f)


def tensor(x):
    return torch.as_tensor(x, device=DEV)


def gen(seed):
    return torch.Generator(device=DEV).manual_seed(int(seed))


def guard():
    for i in range(60):
        g = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], text=True
        )
        other = [
            line
            for line in g.splitlines()
            if not line.startswith(f"{os.getpid()},")
            and line.split(",")[-1].strip().isdigit()
            and int(line.split(",")[-1]) >= 350
        ]
        mem = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
        if mem > 6000000 and not other and shutil.disk_usage(ROOT).free > 6500000000:
            return
        if not i:
            print("waiting on resources", other, mem, flush=True)
        time.sleep(15)
    raise RuntimeError("insufficient available resources")


def setup():
    guard()
    torch.cuda.set_per_process_memory_fraction(0.745)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False


def cast():
    return torch.autocast("cuda", torch.bfloat16, cache_enabled=False)


def ckpt():
    return torch.load(CK, map_location="cpu", weights_only=False, mmap=True)


def world():
    ck = ckpt()
    assert ck["state"]["update"] == 15625 and ck["fixation_controller"]["served_version"] == 3521
    m = M.M0(ck["cfg"])
    m.load_state_dict(ck["model"])
    return m.to(DEV), ck


def count(module):
    return sum(p.numel() for p in module.parameters())


def grad(net):
    return float(
        torch.stack([p.grad.float().square().sum() for p in net.parameters() if p.grad is not None]).sum().sqrt()
    )


class Stream(nn.Module):
    """Eight private AP1 blocks, 4 x 64 channels. A policy may attend to itself and to detached world K/V."""

    def __init__(self):
        super().__init__()
        self.start = nn.Parameter(torch.randn(256) * 0.02)
        self.layers = nn.ModuleList([M.Block(256, 4, 172, (i + 1) % 4 == 0) for i in range(8)])
        self.norm = nn.RMSNorm(256, eps=1.0e-5)
        for blk in self.layers:
            # Preserve the residual path but allow attention and MLP learning immediately.
            with torch.no_grad():
                blk.mod.bias.view(6, -1)[[2, 5]] = 0.10

    def step(self, i, state, cond, kv):
        blk = self.layers[i]
        k, v, mask = kv[:3]
        shift, scale, gate, s2, c2, g2 = blk.mod(cond).chunk(6, -1)
        h = blk.n1(state) * (1 + scale) + shift
        a = blk.attn
        q, own, val = [p.unsqueeze(-2) for p in a.qkv(h).view(len(state), 3, 4, 64).unbind(1)]
        q = a.qn(q)
        if len(kv) > 3:
            q = M.rope(q, kv[3])
        own = a.kn(own)
        if len(kv) > 3:
            own = M.rope(own, kv[3])
        # The world K are already in the query's temporal reference. The policy has no cell phase.
        ks = torch.cat([k.detach(), own], -2)
        vs = torch.cat([v.detach(), val], -2)
        legal = None if mask is None else F.pad(mask, (0, 1), value=True)
        ans = F.scaled_dot_product_attention(q, ks, vs, attn_mask=legal).flatten(1)
        x = state + gate * a.out(ans)
        return x + g2 * blk.mlp(blk.n2(x) * (1 + c2) + s2)

    def forward(self, table, cond, extra=None):
        h = self.start.expand(len(cond), -1)
        if extra is not None:
            h = h + extra
        c = F.silu(cond.detach())
        for i, kv in enumerate(table):
            h = self.step(i, h, c, kv)
        return self.norm(h)


class DotEye(nn.Module):
    def __init__(self, late=False):
        super().__init__()
        self.late = late
        self.stream = Stream()
        self.key = nn.Sequential(nn.Linear(512, 128), nn.GELU(), nn.Linear(128, 128))
        self.query = nn.Linear(256, 128)
        nn.init.normal_(self.query.weight, std=0.002)
        nn.init.zeros_(self.query.bias)

    def forward(self, x, tape, cond):
        if self.late:
            tape = [tape[-1]] * 8
        h = self.stream(tape, cond)
        q = self.query(h).float().view(len(x), 1, 2, 64)
        k = self.key(x.detach()).float().view(len(x), x.shape[1], 2, 64)
        return (q * k).sum(-1) / 8


class Endpoint(GR.LookHead):
    def __init__(self):
        super().__init__(512)

    def forward(self, x, tape=None, cond=None):
        return super().forward(x.float()).float()


def make_eye(kind):
    return Endpoint() if kind == "endpoint" else DotEye(kind == "late")


class Motor(nn.Module):
    def __init__(self, kind):
        super().__init__()
        assert kind in ("post", "prior", "revise")
        self.kind = kind
        self.stream = Stream()
        self.belief = nn.Linear(256, 256)
        self.policy = nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 8 * 17))
        if kind == "revise":
            self.correction = nn.Linear(256, 256, bias=False)
            nn.init.zeros_(self.correction.weight)

    def hidden(self, kv, c, belief):
        return self.stream(kv, c, self.belief(belief.detach().float()))

    def before(self, kv, c, prior):
        return self.hidden(kv, c, prior)

    def after(self, kv, c, corrected, prior_h=None):
        if self.kind == "prior":
            return prior_h
        h = self.hidden(kv, c, corrected)
        if self.kind == "post":
            return h
        return prior_h + self.correction(h)

    def logits(self, h):
        return self.policy(h).float().reshape(*h.shape[:-1], 8, 17)

    def forward(self, pre, post, cp, cg, bp, bc):
        p = None if self.kind == "post" else self.before(pre, cp, bp)
        h = self.after(post, cg, bc, p)
        return p, self.logits(h)


def labels(split, eps):
    src = P.parent / "eda/s0" / f"s0_{split}_labels.npz"
    lab = np.load(src)
    rev = {(i, j): k for k, (i, j) in enumerate(zip(lab["ep_shard"], lab["ep_slot"]))}
    order = np.array([rev[e.shard, e.slot] for e in eps])
    assert (lab["ep_T"][order] == [e.T for e in eps]).all()
    off = np.r_[0, lab["ep_T"].cumsum()[:-1]][order]
    return off, lab["t_exogenous"].astype(bool), lab["t_action"]


def targets(chunk, info, P):
    off, exo, act = info
    e, t = chunk["episode"][:, P:], chunk["ts"][:, P:]
    # 'episode' is a stream UID. Use the source episode index stamped during gather.
    i = chunk["source"][:, P:]
    ok = chunk["valid"][:, P:] & ~chunk["terminated"][:, P:]
    # Also exclude a final truncation with no following command.
    ok &= t < chunk["length"][:, P:]
    j = (off[i] + t).clip(0, len(act) - 1)
    y = chunk["action"][:, P:]
    assert np.array_equal(y[ok], act[j[ok]])
    use = ok & ~exo[j]
    mask = np.stack(
        [
            F.pad(torch.tensor(use[:, k:] & (e[:, k:] == e[:, : e.shape[1] - k])), (0, k)).numpy()
            for k in range(8)
        ],
        2,
    )
    truth = F.pad(tensor(y).long(), (0, 7)).unfold(1, 8, 1)
    return truth, tensor(mask)


def masked(logits, y, mask, den=None):
    denom = mask.sum((0, 1)) if den is None else den
    ce = F.cross_entropy(logits.reshape(-1, 17), y.reshape(-1), reduction="none").view_as(y)
    return ((ce * mask).sum((0, 1)) / denom.clamp_min(1)).sum()
