"""Paired, small CPU diagnostic of the first imagined write under the exact true-camera intervention.
Two specified small walks. No attempt to replace the 48-maze panel or use model outcomes to select examples.
"""

import sys, types, json, time
import numpy as np
from unittest.mock import patch
from pathlib import Path
from boundary_read import ROOT, C, torch
from freeze_check import read, PIN, SOURCE
from terminal import S, N


def module(name):
    mod = types.ModuleType(name)
    mod.__file__ = str(SOURCE / (name + ".py"))
    sys.modules[name] = mod
    exec(compile(read(name + ".py"), mod.__file__, "exec"), mod.__dict__)
    return mod


@torch.no_grad()
def run():
    model, cfg, m = C.final_snapshot(10)
    D = module("dream")
    R = module("reading")
    assert not torch.cuda.is_available() and N.M is D.M
    rec = R.Recorded([N.episode(2, 0), N.episode(2, 2)], "cpu")
    assert all(len(z) == 9 for z in rec.layout)
    start = time.monotonic()
    seed = 10
    life = D.Life(model, cfg, 2, 1001, seed)
    for t in range(500):
        life.see(*rec.senses(t))
        if t < 499:
            life.act(rec.commands[:, t])
        if t % 100 == 99:
            print("history", t, round(time.monotonic() - start, 1), flush=True)
    row = life.memory.t
    fact = life.memory.codes[:, :row].clone()
    bits = life.memory.there[:, :row].clone()
    a, b = [life.fork(250, 1000 * seed + 499, ("memory",)) for _ in range(2)]
    func = model.denoiser.place.settle

    def hold(st, c, t, surprise):
        if st.t != b.closed:
            func(st, c, t, surprise)

    metrics = []
    for t in range(500, 750):
        for z in (a, b):
            z.act(rec.commands[:, t - 1])
        pose = (*rec.camera(t), rec.motion(t))
        orig = a.dream(rec.asked[:, 499], camera=pose)
        with patch.object(model.denoiser.place, "settle", hold):
            fix = b.dream(rec.asked[:, 499], camera=pose)
        assert torch.equal(a.dice.get_state(), b.dice.get_state())
        assert torch.equal(fact, b.memory.codes[:, :row]) and torch.equal(bits, b.memory.there[:, :row])
        own = rec.frame(t)[..., :3].float() / 255.0
        sample = lambda q: ((q - own) ** 2).mean((1, 2, 3)).numpy()
        peak = lambda k: (orig[k] - fix[k]).abs().flatten(1).max(1).values.numpy()
        metrics.append(
            np.stack([sample(orig["expected"]), sample(fix["expected"]), peak("expected"), peak("drawn")])
        )
        if t % 50 == 49:
            print("dream", t, round(time.monotonic() - start, 1), flush=True)
    assert torch.equal(fact, life.memory.codes[:, :row]) and torch.equal(bits, life.memory.there[:, :row])
    v = np.stack(metrics)
    assert np.all(v[:4, 2:] == 0.0)
    out = dict(
        version=PIN,
        model=m["model"],
        locations=["2-0", "2-2"],
        duration=len(metrics),
        start=499,
        recorded_unchanged=True,
        first_output_change=[int(q[0] + 1) if len(q) else None for q in map(np.flatnonzero, v[:, 2].T)],
        changed_last=(a.memory.codes[:, row - 1] != fact[:, row - 1]).sum(-1).tolist(),
        expected_max=v[:, 2].max(0).tolist(),
        drawn_max=v[:, 3].max(0).tolist(),
        db=(-10 * np.log10(v[:, :2].mean(0))).tolist(),
        db_last50=(-10 * np.log10(v[-50:, :2].mean(0))).tolist(),
    )
    print(out, flush=True)
    (ROOT / "boundary_effect.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    with S.active():
        run()
