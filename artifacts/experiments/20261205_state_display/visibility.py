"""Separate presence confidence from location on the native v2 archives."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from artifacts.pacman_display.readers import ARCHIVE, StateHeads, Visibility, actor_peaks, tracker_class

from .fit import positions


HERE = Path(__file__).resolve().parent


def data(split):
    with np.load(ARCHIVE / f"tokens_{split}.npz") as source:
        p, xy, frightened, offsets = (source[k] for k in ("P", "pos", "scared", "offsets"))
    target = torch.from_numpy(np.stack((np.isfinite(xy[:, 0]), frightened), -1))
    return torch.from_numpy(p), torch.from_numpy(xy), target, np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))


def fit(p, target, fit_rows):
    rng = np.random.default_rng(1205)
    m = Visibility()
    opt = torch.optim.AdamW(m.parameters(), lr=.001)
    for _ in range(900):
        take = rng.choice(fit_rows, 256)
        loss = F.binary_cross_entropy_with_logits(m(p[take].float()), target[take].float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return m.eval()


@torch.inference_mode()
def predictions(m, p):
    return torch.cat([m(x.float()).sigmoid() for x in p.split(512)])


def select(pr, target, existing):
    thresholds = []
    for d in range(pr.shape[1]):
        true, before = target[:, d], existing[:, d]
        candidates = torch.linspace(0, .995, 101)
        keep = (pr[:, d, None] >= candidates) & before[:, None]
        hit = (true[:, None] & keep).sum(0)
        false = (~true[:, None] & keep).sum(0)
        # Lose at most 0.5 points of factual presence recall on the calibration split.
        good = hit >= (true & before).sum() - .005 * true.sum()
        thresholds.append(candidates[torch.where(good, false, len(pr) + 1).argmin()])
    return torch.stack(thresholds)


@torch.inference_mode()
def initial_display(saved, p, player, state):
    xy, conf = positions(player, p)
    found = xy[:, 0].isfinite() & (conf >= saved["player_threshold"])
    actor_shown = []
    for batch in p.split(256):
        logit = state(batch.float())[0]
        actor_shown.append(actor_peaks(logit, saved["actor_thresholds"])[:, -1].flatten(1).any(1))
    return xy, torch.stack((found, torch.cat(actor_shown)), -1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=HERE / "run" / "refined.pt")
    ap.add_argument("--terrain", type=Path, help="the schematic's refitted structure layer (unused by the remake display)")
    ap.add_argument("--out", type=Path, default=HERE / "run" / "display.pt")
    args = ap.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(1205)
    saved = torch.load(args.base, map_location="cpu", weights_only=True)
    terrain = args.terrain and torch.load(args.terrain, map_location="cpu", weights_only=True)
    assert not terrain or terrain["world_sha256"] == saved["world_sha256"]
    player, state = tracker_class()().eval(), StateHeads().eval()
    player.load_state_dict(saved["player"])
    state.load_state_dict(saved["heads"])
    p, _, y, episodes = data("train")
    model = fit(p, y, np.flatnonzero(episodes % 5 != 0))
    cal = episodes % 5 == 0
    _, shown = initial_display(saved, p[cal], player, state)
    threshold = select(predictions(model, p[cal]), y[cal], shown)
    p, truth, y, _ = data("dev")
    xy, shown = initial_display(saved, p, player, state)
    covered = shown & (predictions(model, p) >= threshold)
    stats = {}
    for name, mask in (("original", shown), ("with_presence", covered)):
        stats[name] = dict(false_present=((mask & ~y).sum(0) / (~y).sum(0)).tolist(),
                           recall=((mask & y).sum(0) / y.sum(0)).tolist(),
                           player_within_8px=float((((xy - truth).norm(dim=-1) <= 8) & mask[:, 0]).sum() / y[:, 0].sum()))
    before, after = (stats[k] for k in ("original", "with_presence"))
    count = y.sum(0).tolist()
    total = len(y)
    def mistakes(summary, i):
        return ((1 - summary["recall"][i]) * count[i] + summary["false_present"][i] * (total - count[i]))

    use = [after["false_present"][i] < before["false_present"][i] and
           after["recall"][i] >= before["recall"][i] - .01 and
           mistakes(after, i) < mistakes(before, i) for i in range(2)]
    if terrain:
        saved["heads"]["field.weight"][:1].copy_(terrain["weight"])
        saved["heads"]["field.bias"][:1].copy_(terrain["bias"])
    saved.update(visibility=model.state_dict(), visibility_thresholds=torch.where(torch.tensor(use), threshold, 0.))
    stats.update(frames=len(p), factual_present=count, selected=use, thresholds=threshold.tolist())
    tmp = args.out.with_suffix(".tmp")
    torch.save(saved, tmp)
    tmp.replace(args.out)
    args.out.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
