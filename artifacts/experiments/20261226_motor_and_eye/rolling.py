"""A frozen motor can form its history one step at a time.

Three observations matter. The latest stored row has just received its
outcome, so make it ready here. Even the oldest item must still be compared
from the present viewpoint. Motor keys are rounded from the raw standard
representation to bfloat16, not via the denoiser's float16 cache.
"""

from context import torch, MO, F


class Rolling:
    def __init__(self, f, store):
        b, n, S = store.look.shape[:3]
        device = store.look.device
        tab = lambda *s: torch.empty((b, n, *s), dtype=torch.bfloat16, device=device)
        self.look = tab(S, 16)
        self.sharp = tab(S, 64)
        self.key = tab(S, 64)
        self.mom = tab(128)
        self.val = tab(96)
        self.place = store
        self.stop = 0

    @torch.no_grad()
    def bank(self, mo, f, store, seen, gen):
        assert self.place is store and not f.watching and not mo.training and seen.row.shape[1] == 1
        b = len(store.world)
        stop = store.t
        n = stop - 8
        assert n >= 0 and self.stop < stop
        s = slice(self.stop, stop)
        now = store.at[:, s].long()
        # The BF16 moment GEMM is sensitive to shape. Recompute the
        # per-step 96-wide value on the original shape. The per-cell table
        # accounts for 81 times as many rows and can be reused separately.
        raw, ok = store.split(f, slice(0, stop))
        self.key[:, s] = f.thing(store.look[:, s], store.sharp[:, s], now).bfloat16()
        self.mom[:, :stop] = f.moment(raw, ok).bfloat16()
        self.val[:, :stop] = mo.whole(f.whole(raw, ok)).bfloat16()
        with torch.autocast("cuda", enabled=False):
            self.look[:, s] = f.standard("look", store.look[:, s]).bfloat16()
            sharp = (f.standard("sharp", store.sharp[:, s]) * (now >= 0)[..., None]).bfloat16()
            self.sharp[:, s].zero_().scatter_add_(2, now.clamp(min=0)[..., None].expand_as(sharp), sharp)
            self.stop = stop
            rows = torch.arange(b, device=now.device)[:, None]
            S = self.key.shape[2]
            r = (torch.rand((b, mo.entries), device=now.device, generator=gen) * (n * S)).long()
            i = r // S + 8 if n else torch.zeros_like(r)
            j = r % S
            pt = store.point[rows, i, j]
            valid = (r < n * S) & (pt[..., 3] < MO.FAR) & (store.world[rows, i] >= 0)
            me, axes = (z.flatten(0, 1) for z in MO.here(seen.pos, store))
            mat = lambda x: torch.einsum("fex,fax->fea", x, axes)
            a = mat(pt[..., :3] - me[:, None])
            y = mat(store.eye[rows, i] - me[:, None])
            face = mat(store.ahead[rows, i])
            age = (stop - i).float().log()[..., None]
            wa, wb = mo.waves(a).bfloat16(), mo.waves(y).bfloat16()
            tail = torch.cat([-age, torch.where(valid, 0.0, -1.0e4)[..., None], torch.zeros_like(age)], -1)
            k = torch.cat([self.key[rows, i, j], self.mom[rows, i], wa, wb, face.bfloat16(), tail.bfloat16()], -1)
            body = torch.cat(
                [a / 10, (a.norm(dim=-1, keepdim=True) + 0.05).log(), y / 10, face, age / 8, torch.ones_like(age)], -1
            )
            v = torch.cat([self.look[rows, i, j], self.sharp[rows, i, j], self.val[rows, i], wa, body.bfloat16()], -1)
            k, v = (F.pad(z, (0, 256 - z.shape[-1], 1, 0)) for z in [k, v])
            k[:, 0, mo.D + 2] = 1.0
            return k, v, age.new_zeros(b)
