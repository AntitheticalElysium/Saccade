"""Plumbing only. Construct a known winner in paired choices. No learned evidence."""

from pathlib import Path
import json, tempfile
import numpy as np
import compare_eyes as c
import path_scores as h
import motor_scores as m


def test():
    rng = np.random.default_rng(7)
    z = rng.standard_normal

    def fixture(n, g):
        return dict(
            id=np.stack((np.arange(n), np.arange(n), np.arange(n) % 3), axis=1),
            features=z((n, 49, 512)),
            belief=z((n, 256)),
            goal=z((n, g, 3)),
            target=z((n, g, 49, 2)),
            logits=z((n, g, 6)),
            plan=z((n, g, 8, 256)),
            actions=rng.integers(6, size=(n, g)),
            score=z((n, g, 49)),
            cover=z((n, g, 49)),
            gt_pixels=rng.integers(100, size=(n, g)),
        )

    fit, test = fixture(8, 1), fixture(15, 2)
    y, check = c.compute(fit, test, [713], 1)
    out = c.analyze(test, y)
    assert out["command"]["redraw"]["arms"]["image"]["swap"]["allocation_command"][0] == 0
    assert out["command"]["redraw"]["arms"]["belief"]["swap"]["allocation_command"][0] == 0
    print("no cue, no change")
    names = [f"maze_{l}_{k}" for l in (1, 2) for k in ("parallel", "early", "late")]
    with tempfile.TemporaryDirectory(dir=m.D.parent) as td:
        d = Path(td)
        p = d / "run" / "s"
        p.mkdir(parents=True)
        h.D = d
        (p / "models.json").write_text(json.dumps([[v] for v in names]))
        n = 332
        event = np.arange(n) % 3
        v = np.stack([event] * 4, 1)
        yy = np.zeros((n, len(names), 2, 2, 98, 6), "f")
        ids = np.array([[2, 3]] * n)
        for j, name in enumerate(names):
            for a in (0, 1):
                for b in (0, 1):
                    hit = 0 if "parallel" in name else a if "early" in name else b
                    yy[:, j, a, b, :, 2 + hit] = 1.0
        np.savez(p / "0.npz", events=v, index=0, best=ids, y=yy, accuracy=np.ones((n, len(names), 2)))
        h.read("s")
        r = json.loads((d / "s.json").read_text())["redraw"]
        assert r["old_channel"]["early"]["value"][0] == 1 and r["new_channel"]["late"]["value"][0] == 1
        assert r["both"]["parallel"]["value"][0] == 0
        print("early and late instruction effects have the right sign")
        u = d / "eval"
        u.mkdir()
        m.R = d
        inp = np.array([[[0, t, goal, 0, 1, 70, 0, goal, 1] for t in range(200, 206)] for goal in (2, 3)])
        output = np.stack([yy[:6, :, j, j, :2] for j in (0, 1)])
        np.savez(u / "map_0.npz", names=names, inputs=inp, pred=output, norms=np.ones((*output.shape[:3], 5)))
        # redirect the report while preserving its source paths
        m.D = d
        m.summarize("eval", "result")
        r = json.loads((d / "result.json").read_text())
        for k in ("both", "switch", "directed"):
            assert r["pairs"]["scores"][k]["early"]["val"][0] == 1
            assert r["pairs"]["scores"][k]["parallel"]["val"][0] == 0
        print("paired results and contrasts agree")


if __name__ == "__main__":
    test()
