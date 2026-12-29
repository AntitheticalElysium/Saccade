"""Transfer the two-date correction to terminal perception, without changing the real stream."""

from pathlib import Path
import torch, numpy as np, sys, time, gc, json
from unittest.mock import patch
import terminal as T, terminal_final as L
import relation as K
from variants import replacement
from terminal import W, N, A, S, HOME

ARMS = ("trust", "both", "center", "linked")
OUT = N.OUT / "relative"
OUT.mkdir(exist_ok=True)


class Geometry(T.Queries):
    def __init__(self, pack, fit, g, j):
        with patch.object(T, "ARMS", ARMS):
            super().__init__(pack, fit, g, j)
        self.net, _ = K.restore("persistent-linked", W.TAPE)
        assert self.net.link and self.net.separate
        self.cal = K.temperature("persistent-linked", W.TAPE)
        self.p = K.CE.params(self.net, pack[0], "correct", 0, W.W.TIMES[::8])
        self.h = K.online(self.net, self.p, (torch.empty(0), None))

    def deltas(self, t):
        base = self.shifts(t)
        if t < 130:
            assert torch.count_nonzero(base) == 0
            return dict(both=base, center=base, linked=base)
        field = self.states[t]
        tmp = self.codes[: t + 1] @ field.mT
        evidence = T.T.features(self.stats[(t - 130) // 8].expand(t + 1, -1), tmp, field[None])
        calibrated = tmp * T.T.readout(evidence, self.info)["selected"][:, None]
        # Keep the reference arithmetic for the ordinary rows.
        assert torch.allclose(calibrated[:-1], base, rtol=0.0, atol=1.0e-5)
        center = calibrated - calibrated[-1]
        slots = np.arange(t + 1)
        rel = K.read(self.net, self.cal, self.p, self.h, slots * 0, slots, np.full_like(slots, t))
        assert center[-1].abs().max() == 0 and rel[-1].abs().max() == 0
        return dict(both=base, center=base - calibrated[-1], linked=rel[:-1])


Geometry.score = replacement(
    T.Queries.score,
    [
        ("shift = self.shifts(t)", "alternatives = self.deltas(t)"),
        ('if name in ("both", "move"):', 'if name != "trust":'),
        (" :2] = shift", " :2] = alternatives[name]"),
    ],
    ARMS=ARMS,
)


@torch.no_grad()
def run(mode):
    with patch.object(N, "network", L.final_snapshot), patch.object(T, "names", L.names):
        parts, info = T.build(10)
    model = K.path("persistent-linked", W.TAPE)
    signature = json.dumps(
        dict(
            source=info,
            code=N.sha(Path(__file__)),
            linked=N.sha(model),
            net=K.temperature("persistent-linked", W.TAPE)["best"],
        ),
        sort_keys=True,
    )
    fit = A.model()
    tick = time.monotonic()
    for g, j in T.PILOT:
        dst = OUT / f"{g}-{j}-{mode}.npz"
        if dst.exists():
            assert str(np.load(dst)["header"]) == signature
            continue
        original = T.FOLDER / dst.name
        assert original.exists(), original
        times, kinds = W.panel_pairs(g, j)
        given = T.sensors(g, j, mode, 1001)
        q = Geometry(given, fit, g, j)
        with S.active():
            out = T.play_book(given[1], parts, times, g * 24 + j + 419, q)
        with np.load(original) as first:
            assert json.loads(str(first["provenance"])) == info
            for k in ("fix", "variation"):
                assert np.array_equal(out[k], first[k]), k
            assert np.array_equal(times, first["times"]) and np.array_equal(kinds, first["kind"])
            assert np.array_equal(out["errors"][:, :2], first["errors"][:, 3:5]), float(
                np.max(abs(out["errors"][:, :2] - first["errors"][:, 3:5]))
            )
        assert np.isfinite(out["errors"]).all()
        with dst.with_suffix(".part").open("wb") as f:
            np.savez(f, header=signature, labels=ARMS, times=times, kind=kinds, mode=mode, g=g, j=j, **out)
        dst.with_suffix(".part").replace(dst)
        print(
            "matched",
            g,
            j,
            mode,
            len(out["fix"]),
            round(time.monotonic() - tick, 1),
            W.resident(),
            flush=True,
        )
        N.D.shard.cache_clear()
        gc.collect()


if __name__ == "__main__":
    assert len(sys.argv) == 2 and sys.argv[1] in T.MOODS
    run(sys.argv[1])
