"""Full world with read calibration, in two possible homes, retaining real episode chronology."""

from pathlib import Path
import time, json, gc, sys, copy
import numpy as np
import torch
from unittest.mock import patch
import segments as F
import world as W
from forecast import ORDER, history
import trust, attribution
from walk_data import TIMES
from native import OUT

HOME = Path(__file__).parent
assert Path(F.__file__).resolve().parent == HOME.resolve()
TAGS = ("poor-guarded", "clean-guarded", "poor-tiny")


class Checked(W.Shift):
    def __init__(self, mode, data, span):
        super().__init__("time", data, span)
        self.separate = mode == "tiny"
        assert mode in ("tiny", "guarded")
        self.stat = trust.selected()[str(W.TAPE)]
        self.calibrated = self.stat["candidates"][self.stat["best"]]["coefficients"]
        self.archive = torch.zeros(span, 2, 24)
        if self.separate:
            q = json.loads((HOME / "attribution.json").read_text())["fade"]
            self.factor = q
            self.extra = torch.zeros(2, 24)
        # Streaming statistics, no second world.
        self.total = 0.0
        self.summary = torch.zeros(7)
        self.tick = 0

    def prior(self, t):
        if t >= 130:
            code = self.archive[t]
            proposed = self.keys[0, :t] @ code.mT
            inp = trust.features((self.summary / self.total).expand(t, -1), proposed, code[None])
            w = (inp @ torch.tensor(self.calibrated)).sigmoid()
            self.xyz[t + self.blank, self.blank : t + self.blank, :2] = proposed * w[:, None]

    def record(self, t, n):
        f = trust.trace(
            self.archive[None, t : t + 1],
            self.signal[:, n : n + 1],
            self.a[:, n : n + 1],
            self.b[:, n : n + 1],
        )[0, 0]
        self.total = trust.RHO * self.total + 1.0
        self.summary = trust.RHO * self.summary + f

    def recurrent(self, original, x, state, seq_idx=None, backend=None):
        assert x.ndim == 3 and len(x) == 1 and x.shape[1] % 2 == 0
        assert seq_idx is None or int(seq_idx.min()) == int(seq_idx.max())
        out = []
        for u in range(0, x.size(1), 2):
            t = self.at
            if self.separate:
                self.archive[t] = self.extra
            else:
                current = self.P.population(state.ssm, self.uv)
                self.archive[t] = ((current * self.gain).sum(1) * 0.5)[0]
            self.prior(t)
            if t >= 129 and (t - 129) % 8 == 0:
                n = (t - 129) // 8
                self.record(t, n)
                key = self.keys[0, self.ids[0, n]]
                w = self.a[0, n, :, None] * self.signal[0, n]
                a = self.b[0, n, :, None]
                if self.separate:
                    self.extra = self.extra + (w - a * (key @ self.extra.mT)).mT @ key
                else:
                    delta = w / 0.5 - a * (key @ current.mT)
                    add = (self.uv[0] @ delta.mT) @ (key @ self.uv[1].mT)
                    state = W.C.change(state, state.ssm + add)
                self.moves += 1
            if self.separate:
                self.extra = self.extra * self.factor
            y, state = original(x[:, u : u + 2], state)
            self.at += 1
            out.append(y)
        return torch.cat(out, 1), state


@torch.no_grad()
def check():
    net, cfg, meta = W.network(2)
    d, c, vis, rec, emb = W.collect(net, 10, 0, "poor", 231)
    a = Checked("tiny", d, 231)
    b = Checked("guarded", d, 231)

    def life(z, data):
        with z.install(net):
            v = TR.live(net, cfg, c, vis, emb, rec, None)
        return v[0]

    from native import TR

    original = life(a, d)
    inside = life(b, d)
    # Compact standalone test over the exact same data as this longer pipeline.
    v = attribution.standalone((a.keys, a.ids, a.signal, a.a, a.b), a.factor)[0, :231]
    gap = float((v - a.archive).abs().max())
    assert gap < 0.00001, gap
    report = dict(standalone=gap)
    # Independent implementation of calibrated lookup, including an issuance step before its observation.
    for m in (a, b):
        last = m.archive[None, 129::8]
        n = last.size(1)
        table = trust.trace(last, m.signal[:, :n], m.a[:, :n], m.b[:, :n])
        upper = []
        for t in [130, 148, 201, 202, 230]:
            h = m.archive[t]
            val = m.keys[0, :t] @ h.mT
            bundle = trust.features(table[0, (t - 130) // 8].expand(t, -1), val, h[None])
            wanted = val * trust.readout(bundle, m.stat)["selected"][:, None]
            upper.append(float((wanted - m.xyz[t + 8, 8 : t + 8, :2]).abs().max()))
        report["tiny_read" if m.separate else "active_read"] = max(upper)
        assert max(upper) < 0.0001
    for mode, base, ref in [("guarded", b, inside), ("tiny", a, original)]:
        later = copy.deepcopy(d)
        for key in ("correct", "correct_fields"):
            time_axis = 2 if key == "correct" else 1
            index = [slice(None)] * later[key].ndim
            index[time_axis] = TIMES >= 201
            later[key][tuple(index)] *= -1
        new = Checked(mode, later, 231)
        pred = life(new, later)
        assert torch.equal(base.xyz[:210], new.xyz[:210])
        assert torch.equal(pred[:, :202], ref[:, :202])
        assert float((base.xyz - new.xyz).abs().max()) > 1.0e-5
        report[mode + "_prefix"] = True
    print(report, flush=True)
    (HOME / "extra_check.json").write_text(json.dumps(report, indent=1) + "\n")


def run(tags, worker=-1):
    net, cfg, info = W.network(2)
    reader = W.rgb()
    sources = history()
    files = ["trust.py", "trust_fit.json", "world_extra.py", "attribution.json", "world_fast.py"]
    sources.update({k: W.N.sha(HOME / k) for k in files})
    sources.update(
        model=info["model"],
        reader=W.N.sha(W.HERE / "reader.pt"),
        kernel=W.N.sha(OUT / "segment.so"),
        time=W.N.sha(W.L.path("time", W.TAPE)),
        basis=W.N.sha(W.C.path("conditional", "delta", W.TAPE)),
    )
    signature = json.dumps(sources, sort_keys=True)
    tic = time.monotonic()
    for g, j in ORDER:
        if worker >= 0 and (g - 2) // 2 != worker:
            continue
        t, kinds = W.panel_pairs(g, j)
        for idx in tags:
            name = TAGS[idx]
            dest = W.HERE / f"frame-{g}-{j}-{name}.npz"
            if dest.exists():
                with np.load(dest) as z:
                    assert str(z["source"]) == signature
                continue
            sensor, mode = name.split("-")
            print("begin", name, g, j, flush=True)
            data = W.collect(net, g, j, sensor, 1001)
            with F.active(), patch.object(W, "Shift", Checked):
                out = W.evaluate(net, cfg, reader, data, mode, t)
            assert out["uses"] == 109
            with dest.with_suffix(".tmp").open("wb") as f:
                np.savez(
                    f,
                    **out,
                    source=signature,
                    arm=name,
                    g=g,
                    j=j,
                    t=t,
                    kind=kinds,
                    reward=data[1]["reward"][0, 1:].numpy(),
                )
            dest.with_suffix(".tmp").replace(dest)
            del data
            gc.collect()
            print("saved", name, g, j, round(time.monotonic() - tic, 1), flush=True)
        W.D.shard.cache_clear()


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        run(list(map(int, sys.argv[2:])) or [0, 1, 2], int(sys.argv[1]))
