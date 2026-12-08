"""Test whether the physical head's input retains actor evidence lost in its 16 output channels."""
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from saccade import data as D

from .one_step import roots
from .play import load_reader
from .sampling_stability import AUDIT, FULL_READER, OUT, REFIT, STOP
from .final_checkpoint import P4


def labels(images):
    positions = []
    for rgb in images:
        actor = REFIT.P.PIXELS.sprites(rgb)
        positions.append([actor[k][:2] if actor[k] is not None else (np.nan, np.nan)
                          for k in ("pacman", *REFIT.GHOST.NAMES)])
    return torch.tensor(positions).float()


@torch.inference_mode()
def collect(model, cfg, episodes, examples):
    packs, truth, latent, within = [], [], [], []
    for i in range(0, len(examples), 8):
        group = examples[i:i+8]
        snaps = [P4.warm_short(model, cfg, episodes, j, t, 48) for j, t in group]
        actions = [int(D.episode_fields(episodes[j])["actions_taken"][t-1]) for j, t in group]
        frames = [D.frames_of(episodes[j], t, t)[0] for j, t in group]
        capture = []
        hook = model.denoiser.out[0].register_forward_pre_hook(lambda _, a: capture.append(a[0].detach()))
        try:
            z = P4.PANEL.FIRST.coarse(model, cfg, snaps, actions, 271831+i, False)
        finally:
            hook.remove()
        assert capture[-1].shape[:3] == (len(group), 1, 81)
        packs.append(capture[-1][:, 0].float())
        truth.append(labels(frames))
        latent.append(z)
        within.extend(episodes[j].key for j, _ in group)
    return torch.cat(packs), torch.cat(latent), torch.cat(truth), within


class ActorHead(nn.Module):
    def __init__(self, z):
        super().__init__()
        self.register_buffer("mean", z.mean((0, 1)))
        self.register_buffer("std", z.std((0, 1)).clamp_min(1e-4))
        self.context = nn.Sequential(nn.Linear(z.shape[-1], 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.actors = nn.Linear(64, 15)
        self.absent = nn.Linear(64, 5)

    def forward(self, z):
        h = self.context(((z - self.mean) / self.std).clamp(-8, 8))
        p = self.actors(h).reshape(-1, 81, 5, 3).transpose(1, 2)
        values = torch.cat((p[..., 0], self.absent(h.amax(1)).unsqueeze(-1)), dim=-1)
        return values, p[..., 1:].sigmoid()


def train(z, xy):
    torch.manual_seed(201907)
    net = ActorHead(z)
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    cell = (xy.nan_to_num() / 32).floor().long().clamp(0, 8)
    lookup = cell[..., 1] * 9 + cell[..., 0]
    exists = xy[..., 0].isfinite()
    target = lookup.masked_fill(~exists, 81)
    offsets = (xy.nan_to_num() / 32 - cell).clamp(0, 1)
    for _ in range(400):
        idx = torch.randint(len(z), (32,))
        values, uv = net(z[idx])
        pos = uv.gather(-2, lookup[idx, :, None, None].expand(-1, -1, 1, 2)).squeeze(-2)
        error = F.smooth_l1_loss(pos, offsets[idx], reduction="none").sum(-1)*exists[idx]
        loss = F.cross_entropy(values.flatten(0, 1), target[idx].flatten()) + error.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.eval()


@torch.inference_mode()
def detect(net, z):
    values, offset = net(z)
    local = values[..., :81]
    score, cell = local.max(-1)
    uv = offset.gather(-2, cell[..., None, None].expand(-1, -1, 1, 2)).squeeze(-2)
    return 32*(torch.stack((cell % 9, cell // 9), -1) + uv), score - values[..., -1]


def raw(reader, z):
    r = REFIT.P.decode(reader, z)
    return torch.tensor([[a if a is not None else (np.nan,np.nan) for a in row[:5]] for row in r])


def counts(x, y):
    ok, visible = x[..., 0].isfinite(), y[..., 0].isfinite()
    d = x-y
    d[..., 0] = (d[..., 0]+112) % 224 - 112
    a = {"present": visible, "missing": visible & ~ok, "false": ~visible & ok, "within8": d.norm(dim=-1) <= 8}
    return {k: v.sum(0).tolist() for k, v in a.items()}


def threshold(src, score, truth):
    """Offer recovery only on a spatially meaningful candidate at the matched false-positive budget."""
    bound = (truth[..., 0].isnan() & src[..., 0].isfinite()).sum(0)
    limit = []
    for i in range(5):
        sample = score[:, i][truth[:, i, 0].isnan()].sort(descending=True).values
        less = int(bound[i])
        limit.append(float(torch.nextafter(sample[less], torch.tensor(torch.inf))) if less < len(sample) else -torch.inf)
    return torch.tensor(limit)


@torch.inference_mode()
def fallback_limit(src, score, truth):
    """Choose a recovery threshold that adds zero false sightings on calibration."""
    negative = src[..., 0].isnan() & truth[..., 0].isnan()
    maxima = score.masked_fill(~negative, -torch.inf).amax(0)
    return torch.nextafter(maxima, torch.full_like(maxima, torch.inf))


def main():
    torch.set_num_threads(2)
    model, cfg = AUDIT.V4.load(STOP, torch.device("cpu"))
    eps = D.load_split(cfg)
    reader = load_reader(FULL_READER)
    pool = roots(eps["train"], set(), 48)
    fit = [v for rows in pool.values() for v in rows[:32]]
    excluded = {eps["train"][i].key for i, _ in fit}
    cal = [v for rows in roots(eps["train"], excluded, 16).values() for v in rows]
    test = [v for rows in roots(eps["dev"], set(), 18).values() for v in rows]
    gathered = []
    for tag, group, split in (("train", fit, "train"), ("cal", cal, "train"), ("dev", test, "dev")):
        dest = OUT / f"hidden-{tag}.pt"
        if dest.exists() and tag != "cal":
            item = torch.load(dest, map_location="cpu", weights_only=True)
        else:
            item = collect(model, cfg, eps[split], group)
            torch.save(item, dest)
        print(tag, len(group), flush=True)
        gathered.append(item)
    train_z, cal_z, test_z = gathered
    result = {"raw": counts(raw(reader, test_z[1]), test_z[2]), "train":len(fit), "cal":len(cal), "test":len(test)}
    for name, inputs in (("periphery", 1), ("preprojection", 0)):
        net = train(train_z[inputs], train_z[2])
        cal_raw = raw(reader, cal_z[1])
        cal_score = detect(net, cal_z[inputs])[1]
        limit = threshold(cal_raw, cal_score, cal_z[2])
        pred, score = detect(net, test_z[inputs])
        result[name] = counts(pred.masked_fill((score < limit)[..., None], torch.nan), test_z[2])
        safe = fallback_limit(cal_raw, cal_score, cal_z[2])
        test_raw = raw(reader, test_z[1])
        recover = test_raw[..., 0].isnan() & (score >= safe)
        result[name + "_only_missing"] = counts(torch.where(recover[..., None], pred, test_raw), test_z[2])
        if name == "preprojection":
            torch.save(dict(actor=net.state_dict(), cut=safe, reader=reader.bundle_sha256,
                            fit=len(fit), calibration=len(cal)), OUT / "hidden-reader.pt")
    (OUT / "hidden-evidence.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
