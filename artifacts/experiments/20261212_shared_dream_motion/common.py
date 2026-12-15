import hashlib
from importlib import import_module
from pathlib import Path

import torch
from torch import nn

from saccade import model as M

P = import_module("artifacts.experiments.20261211_orthogonal_place.evaluate")
OFF = import_module("artifacts.experiments.20261211_orthogonal_place.panels").OFF
DREAM = import_module("artifacts.experiments.20261211_orthogonal_place.dreams")
CAM = import_module("artifacts.experiments.20261212_location_diagnosis.dream_camera")
HERE = Path(__file__).resolve().parent
OUT = HERE / "run"
ORIG = P.OUT


def seedof(*values):
    return int(hashlib.sha256(repr(values).encode()).hexdigest()[:8], 16)


class Cue(nn.Module):
    def __init__(self, den, kind):
        super().__init__()
        self.kind = kind
        self.active = False
        self.bootstrap = None
        self.loc = den.place.location
        self.null = den.place.null
        self.maps = {}
        if kind == "global":
            self.net = nn.Sequential(nn.Linear(2, 64), nn.GELU(), nn.Linear(64, den.W))
            final = self.net[-1]
            original = den.cond

            def condition(code, action):
                y = original(code, action)
                return y + self.signal(len(y)).to(y.dtype) if self.active else y

            den.cond = condition
        elif kind in ("centered", "visual"):
            self.net = nn.Identity()
            final = None

            def replace_expected(module, inputs, base):
                if not self.active:
                    return base
                f = self.select(self.features, len(base))
                if self.kind == "visual":
                    reference = self.select(self.ref_bank, len(base))
                    mask = self.ref_support
                    n = mask.sum(-2).clamp_min(1.0)
                    diff = base.float()[:, :, None] - reference
                    diff = diff - (diff * mask).sum(-2, keepdim=True) / n.unsqueeze(-2)
                    error = (diff.square() * mask).sum(-2) / n
                    previous_lp = self.select(self.previous_lp, len(base))
                    lp = self.prior_strength * previous_lp - (error * self.precision).sum(-1)
                    q = lp.softmax(-1)[:, :, :, None, None] * mask
                    average = (q * reference).sum(2) / q.sum(2).clamp_min(torch.finfo(torch.float32).tiny)
                else:
                    average = self.select(self.expected, len(base))
                delta = (f[..., :-1].float() - average) * f[..., -1:]
                return (base.float() + delta).to(base.dtype)

            den.out[0].register_forward_hook(replace_expected)
        elif kind in ("innovation", "stationary", "rigid"):
            width = den.inp[0].in_features
            self.net = nn.Sequential(nn.Linear(den.W + 2 * width, 128), nn.SiLU(), nn.Linear(128, width))
            final = self.net[-1]

            def read_output(module, inputs, base):
                if not self.active:
                    return base
                features = self.select(self.features, len(base))
                prior, available = features[..., :-1], features[..., -1:]
                if self.kind == "rigid":
                    estimate = prior
                else:
                    evidence = torch.cat((inputs[0], base, prior.to(base.dtype)), -1)
                    estimate = prior + self.net(evidence)
                return torch.where(available.bool(), estimate.to(base.dtype), base)

            den.out[0].register_forward_hook(read_output)
        else:
            self.net = nn.Linear(den.inp[0].in_features + 1, den.W, bias=False)
            final = self.net

            def add(module, inputs, out):
                return out + self.signal(len(out)).to(out.dtype) if self.active else out

            den.record_read.register_forward_hook(add)
        if final is not None:
            nn.init.zeros_(final.weight)
            if final.bias is not None:
                nn.init.zeros_(final.bias)
        self.net.to(den.pos.device)

    @torch.no_grad()
    def relation(self, d):
        # A row maps a target cell to its best source in the previous view.
        # Only the calibrated world cells participate. A missing match contributes zero.
        key = tuple(d)
        if key not in self.maps:
            cells = self.loc.world.nonzero().flatten()
            delta = self.loc.W.new_tensor(key)[None]
            a = self.loc.sightings(self.loc.phase(delta))[0]
            b = self.loc.sightings(self.loc.phase(torch.zeros_like(delta)))[0]
            with torch.autocast(delta.device.type, enabled=False):
                score, index = (a.float() @ b.float().T / self.loc.W.shape[0]).max(-1)
            src = torch.zeros(M.N, device=delta.device, dtype=torch.long)
            ok = torch.zeros(M.N, device=delta.device, dtype=torch.bool)
            src[cells] = cells[index]
            ok[cells] = score > self.null
            self.maps[key] = (src, ok)
        return self.maps[key]

    def prepare(self, delta, previous, valid=None, bootstrap=None, force_identity=False):
        self.bootstrap = bootstrap
        valid = torch.ones_like(delta[..., 0], dtype=torch.bool) if valid is None else valid
        if self.kind == "global":
            self.features = delta.float()
            self.ok = valid[..., None]
        else:
            d = torch.zeros_like(delta) if self.kind in ("identity", "stationary") or force_identity else delta
            unique, inv = torch.unique(d.reshape(-1, 2), dim=0, return_inverse=True)
            maps = [self.relation(k) for k in unique.cpu().tolist()]
            ids = torch.stack([p[0] for p in maps])[inv].reshape(*d.shape[:-1], M.N)
            hit = torch.stack([p[1] for p in maps])[inv].reshape_as(ids) & valid[..., None]
            aligned = previous.gather(-2, ids[..., None].expand(*ids.shape, previous.shape[-1]))
            self.features = torch.cat((aligned, torch.ones_like(aligned[..., :1])), -1) * hit[..., None]
            self.ok = None
        self.active = True

    def expected_reference(self, previous, probs, atoms, lp=None):
        if self.kind == "visual":
            maps = [self.relation(key) for key in atoms]
            self.ref_bank = torch.stack([previous[:, :, idx].float() for idx, _ in maps], 2)
            self.ref_support = torch.stack([ok for _, ok in maps])[None, None, :, :, None].float()
            self.previous_lp = lp
            return
        total = torch.zeros_like(previous, dtype=torch.float32)
        mass = torch.zeros_like(previous[..., :1], dtype=torch.float32)
        for j, key in enumerate(atoms):
            source, valid = self.relation(key)
            weight = probs[..., j, None, None] * valid[None, None, :, None]
            total += weight * previous[:, :, source].float()
            mass += weight
        self.expected = total / mass.clamp_min(torch.finfo(torch.float32).tiny)

    def select(self, x, n):
        if n == len(x):
            return x
        if self.bootstrap is None or n != int(self.bootstrap.sum()):
            raise ValueError("unmatched teacher batch")
        return x[self.bootstrap]

    def signal(self, n):
        x = self.features
        ok = self.ok
        if n != len(x):
            if self.bootstrap is None or n != int(self.bootstrap.sum()):
                raise ValueError("unmatched teacher batch")
            x = x[self.bootstrap]
            ok = None if ok is None else ok[self.bootstrap]
        out = self.net(x)
        return out if ok is None else out * ok


def load_world(writer, seed, kind, slow=None):
    cfg, m, ref = P.model_for(writer, seed, slow)
    cue = None if kind == "none" else Cue(m.denoiser, kind)
    if cue is not None and kind not in ("rigid", "centered", "visual"):
        cue.net.load_state_dict(
            torch.load(OUT / f"cue_{slow or writer}_{seed}_{kind}.pt", map_location="cuda", weights_only=True)
        )
    return cfg, m, ref, cue
