"""Keep the original uncorrected memory including every computed annotation.
Change the answer at the instant it is requested. In a separate control redistribute
an identical amount of probability mass evenly within a camera or a pair of cameras.
"""

import numpy as np, torch, sys, hashlib, json, gc, time
from pathlib import Path
from unittest.mock import patch
import admission as A
from admission import W, WX, M, S, HOME, HERE, forecast
from world import TR

DIR = HERE / "episode"
DIR.mkdir(exist_ok=True)
ARMS = ("file", "off", "move", "trust", "both", "equal", "pair")


def fingerprint(store):
    h = hashlib.sha256()
    for key in (*store.ROWS, "value", "key", "kin"):
        a = getattr(store, key)
        h.update(key.encode())
        if a is not None:
            h.update(memoryview(a.detach().cpu().contiguous().view(torch.uint8).numpy()))
    h.update(str(store.t).encode())
    return h.hexdigest()


def weight(lookup, mode, trace, errors):
    def assign(store, lane, row, pos, world, life, stop):
        ix = lookup.corrected_original(store, lane, row, pos, world, life, stop)
        src, target, segments, features = ix
        value = {"file": 1.0, "off": 0.0, "move": 1.0}.get(mode)
        p = A.confidence(trace, store, pos, ix, lookup.blank, lookup.census, value)
        if mode in ("equal", "pair") and p.numel():
            slots = len(store.slots)
            counts = segments[:, 1].view(len(row), slots).sum(1)
            ask = torch.repeat_interleave(torch.arange(len(row)), counts, output_size=len(src))
            group = ask if mode == "equal" else ask * store.world.size(1) + src.long() // slots
            n = torch.bincount(group)
            mass = torch.bincount(group, weights=p.double())
            mean = (mass / n.clamp_min(1))[group].float()
            # For each represented group including incomplete, nearly empty and many-row cases.
            check = torch.bincount(group, weights=mean.double())
            assert ((mass - check).abs() / n.clamp_min(1)).max() < 1.0e-6
            errors.append(float((p - mean).abs().max()))
            p = mean
        return src, target, segments, (features, p)

    return assign


def posterior(net, cfg, dataset):
    d, c, vis, record, embed = dataset
    camera = WX.Checked("guarded", d, embed.size(1))
    with camera.install(net):
        before, after, s = TR.live(net, cfg, c, vis, embed, record, None)
    return camera.xyz, (
        -net.outcome.reward_logp(net.outcome.features(before, None), c["reward"])[0, 1:]
    ).numpy()


def old(net, cfg, dataset):
    d, c, vis, record, embed = dataset
    base = W.Shift("bare", d, embed.size(1))
    with base.install(net):
        pre, after, st = TR.live(net, cfg, c, vis, embed, record, torch.Generator().manual_seed(1))
    w = dict(c=c, P=vis, record=record, before=pre, after=after)
    y = net.outcome.reward_logp(net.outcome.features(pre, None), c["reward"])[0, 1:]
    z = net.outcome.reward_logp(net.outcome.features(pre, embed), c["reward"])[0, 1:]
    return w, st, -y.numpy(), -z.numpy()


def once(net, cfg, rgb, fit, g, j):
    t, kinds = W.panel_pairs(g, j)
    length = 1001
    data = W.collect(net, g, j, "poor", length)
    seq = A.prefix(fit, g, j, data)
    start = time.monotonic()
    with S.active():
        shift, check = posterior(net, cfg, data)
        w, st, prior, react = old(net, cfg, data)
        snapshot = fingerprint(st)
        print("history", g, j, round(time.monotonic() - start, 1), W.resident(), flush=True)
        outputs = []
        differences = []
        for arm in ARMS:
            lookup = W.Shift("bare", data[0], length)
            lookup.at = length
            if arm in ("move", "both", "equal", "pair"):
                lookup.xyz = shift
            lookup.census = dict(near=[0, 0.0], older=[0, 0.0])
            lookup.corrected_original = lookup.corrected
            updates = []
            lookup.corrected = weight(lookup, arm, seq, updates)
            with patch.object(M.AS.Recall, "apply", staticmethod(A.forward)), lookup.install(net):
                raw = W.score(net, cfg, rgb, w, st, t)
            assert np.isfinite(raw).all()
            assert fingerprint(st) == snapshot, arm
            if arm in ("equal", "pair"):
                assert len(updates) and max(updates) > 0.0
                differences.append(max(updates))
            outputs.append(raw)
    parent = lambda k: np.load(HERE / f"frame-{g}-{j}-poor-{k}.npz")
    with parent("bare") as first, parent("guarded") as other, np.load(HERE / f"off-{g}-{j}-poor.npz") as none:
        assert all(
            np.array_equal(a["t"], t) and np.array_equal(a["kind"], kinds) for a in (first, other, none)
        )
        delta = np.array(
            [
                abs(y - z).max()
                for y, z in (
                    (first["prior"], prior),
                    (first["react"], react),
                    (other["prior"], check),
                    (first["scores"], outputs[0]),
                    (none["scores"], outputs[1]),
                )
            ]
        )
        assert delta.max() < 0.00001, delta
        return dict(
            arm=ARMS,
            g=g,
            j=j,
            t=t,
            kind=kinds,
            scores=np.stack(outputs),
            fingerprint=snapshot,
            gap=delta,
            redistribute=differences,
        )


@torch.no_grad()
def run():
    net, cfg, meta = W.network(2)
    rgb = W.rgb()
    fit = A.model()
    source = A.provenance(meta) + ":" + W.N.sha(Path(__file__))
    tick = time.monotonic()
    for g, j in forecast.ORDER[:24]:
        dest = DIR / f"{g}-{j}.npz"
        if dest.exists():
            assert np.load(dest)["source"] == source
            continue
        out = once(net, cfg, rgb, fit, g, j)
        with dest.with_suffix(".part").open("wb") as temp:
            np.savez(temp, source=source, **out)
        dest.with_suffix(".part").replace(dest)
        print(
            "saved",
            g,
            j,
            "delta",
            out["gap"].max(),
            "sec",
            round(time.monotonic() - tick, 2),
            "MiB",
            W.resident(),
            flush=True,
        )
        W.D.shard.cache_clear()
        gc.collect()


if __name__ == "__main__":
    run()
