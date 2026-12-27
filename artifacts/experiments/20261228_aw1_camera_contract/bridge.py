"""Use the current split actor on a maze context, consuming a single, causal ledger version.
This is a forward/derivative test. There is no learner, advisor, launcher, or policy service.
"""

from pathlib import Path
import sys, importlib.util
import torch
from torch.nn import functional as F
import copy

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[2]
K = HOME.parent / "20261228_ap16_candidate"
sys.path.insert(0, str(K))
import arm as arm
from arm import TR as TR, M
from saccade import motor as maze

# Deliberately use the canonical decision computation, resolving its imports
# against the verified AP1.6 model. Neither package is edited.
file = ROOT / "saccade/motor.py"
desc = importlib.util.spec_from_file_location("controller_reference", file)
current = importlib.util.module_from_spec(desc)
desc.loader.exec_module(current)
assert current.M is maze.M is M
assert maze.SP is M.SP and M.G == 9


def original_config(cfg):
    m = copy.deepcopy(cfg)
    m["motor"].update(m["memory"]["asking"]["motor"], layers_before_look=4)
    return m


class CameraDecision(current.Motor):
    def __init__(self, cfg, fields):
        super().__init__(original_config(cfg), sum(fields.moments.values()))
        assert len(self.layers) == 8 and self.half == 4 and self.T == 8 and len(self.asks) == 4
        self.samples = 0

    def remember(self, fields, store, seen, every=False, draw=None, entries=None):
        """The 4+4 motor's lookup with the staged view-relative XYZ transform.
        Use only estimates and observed features. No current or future visits.
        """
        B, S0 = seen.row.shape
        assert store.t == int(seen.row[:, 0].min()) and int(seen.row[:, -1].max()) + 1 == store.t + S0
        assert S0 <= 64, "AW1 publishes separately for each 64-step interval"
        dev = seen.row.device
        entries = entries or self.entries
        half = lambda x: x.to(torch.bfloat16)
        lane = torch.arange(B, device=dev).repeat_interleave(S0)
        now = seen.row.flatten()
        start = seen.start.flatten()
        stop = max(int(now.max()), 1)
        N = len(store.slots)
        with torch.no_grad(), torch.autocast(dev.type, enabled=False):
            codes, there = store.split(fields, slice(0, stop))
            at = store.at[:, :stop].long()
            look = half(fields.standard("look", store.look[:, :stop]))
            fine = half(fields.standard("sharp", store.sharp[:, :stop]) * (at >= 0)[..., None])
            sharp = look.new_zeros(*look.shape[:3], fine.shape[-1]).scatter_add_(
                2, at.clamp(min=0)[..., None].expand_as(fine), fine
            )
            # Only the prior eye and axes of this frame. No coordinates
            # estimated from its current sharp observation enter this question.
            me, axes = [z.flatten(0, 1) for z in maze.here(seen.pos, store)]
            spot, real, stood, ahead = maze.places(store, stop)
            encoded = fields.whole(codes, there)
            n = (now - start).clamp(min=0) * N
            if every:
                r = torch.arange(max(int(n.max()), 1), device=dev).expand(len(n), -1)
            else:
                r = (torch.rand(len(n), entries, device=dev, generator=draw) * n[:, None]).long()
            row, cell, ok = start[:, None] + r // N, r % N, r < n[:, None]
            row = torch.where(ok, row, 0)
            i = lane[:, None] * stop + row
            j = i * N + cell
            world = store.world[lane, now]
            ok = ok & (store.world[:, :stop].flatten()[i] == world[:, None]) & real.flatten()[j]
            assert (row[ok] < now[:, None].expand_as(row)[ok]).all()
            self.samples = int(ok.sum())
            assert not (ok & (world[:, None] < 0)).any()

            def turn(x):
                return torch.einsum("fex,fax->fea", x, axes)

            a = turn(spot.reshape(-1, 3)[j] - me[:, None])
            b = turn(stood.reshape(-1, 3)[i] - me[:, None])
            face = turn(ahead.reshape(-1, 3)[i])
            age = (now[:, None] - row).clamp(min=1).float().log()[..., None]
            wa, wb = half(self.waves(a)), half(self.waves(b))
            tail = half(torch.cat([-age, torch.where(ok, 0.0, -1e4)[..., None], torch.zeros_like(age)], -1))
            k = torch.cat(
                [
                    half(store.key[:, :stop].flatten(0, 2)[j]),
                    half(store.kin[:, :stop].flatten(0, 1)[i]),
                    wa,
                    wb,
                    half(face),
                    tail,
                ],
                -1,
            )
            self.drawn = lane, row, cell, ok
        whole = self.whole(encoded)
        v = torch.cat(
            [
                look.flatten(0, 2)[j],
                sharp.flatten(0, 2)[j],
                current.Take.apply(whole.flatten(0, 1), i),
                wa,
                half(a / 10),
                half((a.norm(dim=-1, keepdim=True) + 0.05).log()),
                half(b / 10),
                half(face),
                half(age / 8),
                torch.ones_like(tail[..., :1]),
            ],
            -1,
        )
        k, v = (F.pad(z, (0, current.WIDTH - z.shape[-1], 1, 0)) for z in (k, v))
        k[:, 0, self.asks["0"].question.D + 2] = 1
        return k, v, ((n.clamp(min=1) if every else torch.full_like(n, entries)) / self.entries).log()


def sealed(store):
    # Snapshot before publication changes the map. A clone() on PlaceStore
    # would discard the newly written rows, so keep those rows too.
    x = copy.copy(store)
    for k in (*store.ROWS, "key", "kin", "value"):
        setattr(x, k, getattr(store, k).detach().clone())
    return x


def observe(model, cfg, note, store):
    if len(note) != 1:
        raise ValueError("Expected one watched window")
    past = maze.look_on(model, cfg, note[0], store, torch.Generator().manual_seed(368))
    assert len(past.layers) == 8 and not any(past.there[k].any() for k in model.denoiser.place.fields.NEXT)
    return past
