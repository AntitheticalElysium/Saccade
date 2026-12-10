"""Ground-truth entity coverage of the already acquired Craftax gaze traces."""
import argparse
import json
from pathlib import Path

import numpy as np

from saccade import chooser as C, data as D

HERE = Path(__file__).resolve().parent
LABELS = HERE.parents[1] / "eda/s0/s0_dev_labels.npz"
KINDS = ("zombies", "skeletons", "arrows", "cows")
WINDOWS = C.WIN.numpy()


class Facts:
    def __init__(self):
        with np.load(LABELS) as z:
            starts = np.r_[0, np.cumsum(z["ep_T"] + 1)]
            self.episode = {(int(shard), int(slot)): (int(starts[i]), int(t))
                            for i, (shard, slot, t) in enumerate(zip(z["ep_shard"], z["ep_slot"], z["ep_T"]))}
            self.player = z["s_pos"]
            self.light = z["s_light"]
            self.body = z["s_body"]
            self.mob = {kind: (z[f"s_{kind}_p"], z[f"s_{kind}_m"]) for kind in KINDS}

    def indices(self, episode, times):
        offset, length = self.episode[episode.shard, episode.slot]
        assert episode.T == length and np.all((times >= 0) & (times <= length))
        return offset + times

    def screen(self, ids, kind):
        pos, valid = self.mob[kind]
        xy = pos[ids] - self.player[ids, None]
        visible = valid[ids] & (abs(xy[..., 0]) <= 3) & (abs(xy[..., 1]) <= 4)
        cells = (xy[..., 0]+3)*9 + xy[..., 1]+4
        return cells, visible, abs(xy).sum(-1)

    def coverage(self, ids, kinds, radius=None):
        hit = np.zeros((len(ids), len(WINDOWS)), bool)
        target = np.zeros(len(ids), bool)
        for kind in kinds:
            cells, visible, distance = self.screen(ids, kind)
            if radius is not None:
                visible &= distance <= radius
            target |= visible.any(-1)
            hit |= ((cells[..., None, None] == WINDOWS).any(-1) & visible[..., None]).any(1)
        return target, hit


def report(path, split):
    rows = json.loads(path.read_text())
    observed = {}
    for r in rows:
        root = r["root"]
        if root["split"] != "dev":
            continue
        ep = split[root["episode"]]
        assert root["key"] == ep.key
        # The same observation may occur on overlapping target tapes.
        # Keep its first paired acquisition, and average that pair of draws.
        trace = np.array([r["looks"][a] for a in ("0.0", "0.8", "served_0.8")])
        for j in range(trace.shape[-1]):
            t = root["tick"] - trace.shape[-1] + j
            observed.setdefault((root["episode"], t), trace[:, :, j])
    keys = list(observed)
    looks = np.stack(list(observed.values()))
    episodes, at = np.asarray(keys).T
    u, code = np.unique(episodes, return_inverse=True)
    facts = Facts()
    ids = np.array([facts.indices(split[i], t) for i, t in keys])
    night = facts.light[ids] < .5
    shuffle = np.empty((len(keys), 49))
    for e in range(len(u)):
        for light in (False, True):
            mask = (code == e) & (night == light)
            if mask.any():
                count = np.bincount(looks[mask, 1].ravel(), minlength=49)
                shuffle[mask] = count / count.sum()
    names = ("sampled_uniform", "candidate", "served", "uniform_exact", "within_episode_light_shuffle")
    results = {}
    rng = np.random.default_rng(42301)

    def selection(mask, hits):
        n = int(mask.sum())
        if not n:
            return None
        actual = np.take_along_axis(hits[:, None, :], looks, axis=-1).mean(-1)
        values = np.column_stack((actual, hits.mean(-1), (hits * shuffle).sum(-1)))
        e = code[mask]
        counts = np.bincount(e, minlength=len(u))
        totals = np.stack([np.bincount(e, weights=x[mask], minlength=len(u)) for x in values.T], -1)
        totals = totals[counts > 0]
        counts = counts[counts > 0]
        sampled = rng.integers(len(counts), size=(6000, len(counts)))
        boot = totals[sampled].sum(1) / counts[sampled].sum(1)[:, None]
        def interval(x):
            return np.quantile(x, [.025, .975]).tolist()
        point = values[mask].mean(0)
        return dict(frames=n, episodes=len(counts), shares=dict(zip(names, point.tolist())),
                    candidate_minus_uniform=[float(point[1]-point[3]), *interval(boot[:, 1]-boot[:, 3])],
                    candidate_minus_shuffle=[float(point[1]-point[4]), *interval(boot[:, 1]-boot[:, 4])],
                    served_minus_uniform=[float(point[2]-point[3]), *interval(boot[:, 2]-boot[:, 3])])

    def groups(name, kinds, radius=None):
        present, hits = facts.coverage(ids, kinds, radius)
        results[name] = {band: selection(mask & present, hits)
                         for band, mask in (("all", np.ones(len(ids), bool)), ("day", ~night), ("night", night))}
        return present

    hostile = groups("hostile", KINDS[:2])
    groups("near_hostile", KINDS[:2], 2)
    near_zombie = groups("near_zombie", ("zombies",), 2)
    for kind in KINDS:
        groups(kind, (kind,))
    prior, _ = facts.coverage(ids - 1, ("zombies",))
    zombie, hit = facts.coverage(ids, ("zombies",))
    results["first_zombie_sighting"] = {label: selection(zombie & ~prior & mask, hit)
                                        for label, mask in (("all", np.ones(len(ids), bool)), ("night", night))}
    hud = np.broadcast_to(np.arange(49) // 7 >= 5, (len(ids), 49))
    results["hud"] = {label: selection(mask, hud) for label, mask in
                      (("no_hostile", ~hostile), ("near_zombie", near_zombie), ("near_zombie_night", near_zombie & night))}
    frequencies = np.bincount(looks[:, 1].ravel(), minlength=49) / looks[:, 1].size
    return dict(unique_frames=len(keys), episodes=len(u), frequencies=frequencies.tolist(), groups=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    cfg = {"data": {"corpus": "artifacts/craftax_support_v2", "monitor_fraction": .05}}
    output = report(args.directory / "paired_rows.json", D.load_split(cfg)["dev"])
    (args.directory / "mob_coverage.json").write_text(json.dumps(output, indent=2) + "\n")
