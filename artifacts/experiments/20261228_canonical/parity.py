"""Is canonical Saccade the agent that the last AP1 trained (Codex, 20261227_ap1_shared)? The very next update of that run, from its final state, computed twice: by its own package with the speed options it ran with, and
by saccade/ with Mamba asking once, as that agent did. Compared: every loss, the gradient of every weight, what is filed and written in the memory, the state carried on, and the eye's lessons.

    python parity.py package|canonical OUT.pt STEPS       # STEPS: 64, or 256 (what Mamba may ask is renewed three times inside the chunk)
    python parity.py compare PACKAGE.pt CANONICAL.pt
"""
import re, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CKPT = ROOT / "artifacts/saccade_ap1_shared_craftax/p1_world1/ckpt_10.pt"
name = lambda k: re.sub(r"recollection\.(question|read)\.", r"recollection.\1.0.", k)                # the one round's weights, in the package's names -> in the rounds'


def run(which, out, steps):
    steps = int(steps)
    if which == "package":
        sys.path.insert(0, str(HERE.parent / "20261227_ap1_shared"))
        from base import FAST, TR, M, D, configuration, install, torch
        cfg, options = configuration(FAST + "+refresh"), install(FAST + "+refresh")
    else:
        import contextlib
        sys.path.insert(0, str(ROOT))
        import torch
        from saccade import data as D, model as M, train as TR
        cfg, options = TR.load_cfg(), contextlib.nullcontext()
        cfg["memory"]["asking"]["mamba"]["layers"] = [3]
    dev, P, n = torch.device("cuda"), cfg["data"]["context_prefix"], cfg["data"]["streams"]
    TR.pin_kernels()
    ck = torch.load(CKPT, weights_only=False, map_location="cpu", mmap=True) if which == "package" else load(torch, M, CKPT)
    eps = D.load_split(cfg)["train"]
    streams = D.Streams(eps, n, P, seed=1, sensor=cfg["memory"]["sensor"], corpora=cfg["data"]["corpora"])
    streams.load_state(ck["streams"])
    torch.manual_seed(1)
    model = M.M0(cfg).to(dev)
    model.denoiser.checkpoint = True
    model.load_state_dict(ck["model"] if which == "package" else {name(k): v for k, v in ck["model"].items()})
    model.train()
    capacity = 3000
    place = model.denoiser.place.store(n, capacity, dev, blank=P)
    model.belief.recollection.room = capacity
    place.load(ck["place"])
    move = lambda z: z.to(dev) if torch.is_tensor(z) else type(z)(*(move(q) for q in vars(z).values())) if hasattr(z, "__dataclass_fields__") else type(z)(move(q) for q in z)
    carry, cache, record = move(ck["carry"]), move(ck["cache"]), move(ck["record"])
    fields, st, got = model.denoiser.place.fields, ck["state"], {}
    with options, tempfile.TemporaryDirectory() as tmp:
        eye = TR.Controller(model, cfg, Path(tmp), dev, 1)
        eye.load_state(dict(ck["fixation_controller"], trace_rows=0, log_bytes=0))
        for k in ("mean", "std", "scale"):
            setattr(eye, k, getattr(eye, k).to(dev))
        chunk = streams.next(steps)
        place.room(steps, P)
        fields.join(st["frames"])
        with torch.no_grad(), TR.autocast(dev, cfg):
            now = {k: torch.as_tensor(chunk[k][:, P - 1:P + 1], device=dev) for k in ("reward", "terminated", "first", "valid", "prev_action")}
            model.denoiser.place.settle(place, now, 1, model.outcome.surprise(cache[:, -1], now["reward"][:, 1], now["terminated"][:, 1]))
            past = model.belief.recollection.past(place, capacity)
        eye.settings["label_interval"] = 1                               # (a lesson for the eye in this very update)
        eye.prepare(*((chunk, streams, (*carry[:-1], past), cache, record, st["frames"], st["update"]) if which == "package" else (chunk, streams, carry, cache, record, st["frames"], st["update"], place)))
        del past
        fields.watching = True
        rows = list(range(n // (cfg["data"]["accumulate_at_64"] if steps == 64 else cfg["data"]["accumulate_at_256"])))
        import numpy as np
        boot = np.zeros(len(rows), bool)
        boot[-1] = True
        torch.manual_seed(11)
        t0 = place.t
        terms, after, cached, recorded = TR.p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows], cfg, boot, st["update"], record[rows], place.lanes(slice(0, len(rows))),
                                                      gaze_credit=eye.capture(np.array(rows)))
        (model.harmoniser(TR.groups(terms)) + terms["noise"] + terms["movement"]).backward()
        fields.publish()
        credit = eye.pending[0]
        credit.snap = {k: v for k, v in credit.snap.items() if k[0] in rows}
        scored = credit.score(model, cfg)
        new = slice(t0, t0 + steps)
        cpu = lambda z: z.detach().float().cpu().clone()
        got["loss"] = {k: cpu(v) for k, v in terms.items()}
        got["gradient"] = {(name(k) if which == "package" else k): cpu(p.grad) for k, p in model.named_parameters() if p.grad is not None}
        got["filed"] = {k: cpu(getattr(place, k)[:len(rows), new]) for k in ("look", "sharp", "at", "codes", "there", "pos", "world", "life")}
        got["key"] = {k: cpu(getattr(place, k)[:len(rows), new]) for k in ("key", "kin") if getattr(place, k) is not None}
        got["written"] = {"value": cpu(place.value[:, :len(rows), new]), "quality": cpu(place.quality[:len(rows), new])}
        got["carried"] = {"cache": cpu(cached), "record": cpu(recorded), **{f"mamba {i} {k}": cpu(getattr(c, k)) for i, c in enumerate(after[:-1]) for k in c.__dataclass_fields__}}
        got["spread of codes"] = {k: cpu(v) for k, v in fields.state_dict().items() if k.startswith(("mean", "var"))}
        got["eye"] = {"features": cpu(scored[0]), "credit": cpu(scored[1]), "looks": torch.as_tensor(chunk["fixation"]).float()}
        got["peak"] = torch.cuda.max_memory_allocated() / 2 ** 30
    torch.save(got, out)
    print(which, steps, {k: round(float(v), 5) for k, v in got["loss"].items()}, f"peak {got['peak']:.2f} GiB")


def load(torch, M, path):
    """The package's checkpoint, whose classes canonical Saccade still has under the same names."""
    return torch.load(path, weights_only=False, map_location="cpu", mmap=True)


def compare(a, b):
    import torch
    a, b = (torch.load(p, weights_only=False) for p in (a, b))
    for part in a:
        if part == "peak":
            print(f"peak memory: {a[part]:.2f} and {b[part]:.2f} GiB")
            continue
        assert a[part].keys() == b[part].keys(), (part, a[part].keys() ^ b[part].keys())
        gap = {k: float((x - b[part][k]).norm() / x.norm().clamp(min=1e-12)) if x.norm() > 0 else float(b[part][k].norm()) for k, x in a[part].items()}
        same, worst = sum(torch.equal(x, b[part][k]) for k, x in a[part].items()), sorted(gap, key=gap.get)[-3:][::-1]
        whole = (sum(float((x - b[part][k]).square().sum()) for k, x in a[part].items()) / max(sum(float(x.square().sum()) for x in a[part].values()), 1e-30)) ** .5
        print(f"{part:16s}{same:4d} of {len(gap):3d} identical to the last bit; relative difference of all of it together {whole:.1e}; largest: " + ", ".join(f"{k} {gap[k]:.1e}" for k in worst))


if __name__ == "__main__":
    compare(*sys.argv[2:]) if sys.argv[1] == "compare" else run(*sys.argv[1:])
