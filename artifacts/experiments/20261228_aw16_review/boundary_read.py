"""Narrow correctness check of a new source-ablation control in a pinned, isolated CPU copy.
Do the rows predating the first imagined step actually stay frozen as claimed?
"""

from pathlib import Path
import sys, subprocess, types, json
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "20261228_geometry_belief"))
import terminal_final as C
from terminal import N, torch


def load(name):
    path = ROOT.parent / "20261228_maze_dreams" / f"{name}.py"
    src = subprocess.check_output(
        ["git", "show", "89248de2:" + str(path.relative_to(ROOT.parents[2]))], cwd=ROOT.parents[2]
    )
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(src, str(path), "exec"), module.__dict__)
    return module


@torch.no_grad()
def main():
    net, cfg, info = C.final_snapshot(10)
    d = load("dream")
    r = load("reading")
    assert not torch.cuda.is_available() and d.M is N.M
    batch = r.Recorded([N.episode(2, 0), N.episode(2, 1)], "cpu")
    agent = d.Life(net, cfg, 2, 36, 1)
    for i in range(12):
        agent.see(*batch.senses(i))
        if i < 11:
            agent.act(batch.commands[:, i])
    z = agent.fork(16, 1, d.SOURCES)
    keep = agent.fork(16, 1, d.SOURCES)
    jump = agent.fork(16, 1)
    jump.act(batch.commands[:, 11])
    last = z.closed - 1
    snapshot = agent.memory.codes[:, : last + 1].clone()
    known = agent.memory.there[:, : last + 1].clone()
    report = []
    originally = net.denoiser.place.settle

    def shield(h, c, at, surprise):
        if h.t > last + 1:
            originally(h, c, at, surprise)

    for t in range(12, 24):
        place = (*batch.camera(t), batch.motion(t))
        for u in (z, keep):
            u.act(batch.commands[:, t - 1])
            u.dice.manual_seed(t)
        a = z.dream(batch.asked[:, 11], camera=place)["expected"]
        with patch.object(net.denoiser.place, "settle", shield):
            b = keep.dream(batch.asked[:, 11], camera=place)["expected"]
        jump.command = z.command
        jump.memory.t = z.memory.t - 1
        jump.dice.manual_seed(t)
        comp = jump.imagine(batch.places[:, t])
        diff = lambda x, y: float(abs(x - y).max())
        affected = torch.nonzero((z.memory.codes[:, : last + 1] != snapshot).any(-1), as_tuple=False)
        assert all(int(row[1]) == last for row in affected)
        assert torch.equal(snapshot, agent.memory.codes[:, : last + 1]) and torch.equal(
            snapshot, keep.memory.codes[:, : last + 1]
        )
        assert torch.equal(known, agent.memory.there[:, : last + 1]) and torch.equal(
            known, keep.memory.there[:, : last + 1]
        )
        assert (z.memory.world[:, last + 1 : z.memory.t] < 0).all()
        delta = z.memory.there[:, : last + 1] != known
        names = list(net.denoiser.place.fields.moments)
        report.append(
            dict(
                offset=t - 11,
                changed_rows=affected.tolist(),
                changed_known=delta.sum().item(),
                features=[names[q] for q in torch.nonzero(delta.any(1).any(0), as_tuple=True)[0].tolist()],
                old_vs_shield=diff(a, b),
                old_vs_jump=diff(a, comp),
                shield_vs_jump=diff(b, comp),
            )
        )
    print(report[0], flush=True)
    for q in report:
        print(q["offset"], q["old_vs_shield"], q["old_vs_jump"], q["shield_vs_jump"])
    (ROOT / "boundary_read.json").write_text(
        json.dumps(
            dict(source="89248de2", model=info["model"], last=last, real_unchanged=True, steps=report),
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
