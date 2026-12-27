"""Compare real Mamba's step and full-chunk positions while preserving all sampled observations."""

from pathlib import Path
from unittest.mock import patch
import sys
import torch
import json
import end_check as E
import chronology


def run(label, length, updates):
    net = {}
    rows = []
    old = E.Live.close
    original = chronology.Publication.positions

    def live(self, c):
        assert self.now == length
        # The acquisition and training may take different numbers of lanes in each call.
        net["live"] = tuple(torch.cat(s, 1).detach().cpu() for s in zip(*self.chart))
        net["sample"] = tuple((b.samples[5].cpu(), b.samples[3].cpu()) for b in self.span.blocks)
        net["step"] = self.span.blocks[-1].u.cpu()
        return old(self, c)

    def review(self, t):
        out = original(self, t)
        if hasattr(self.store, "source_rows"):
            lane = self.store.source_rows
            assert torch.equal(self.blocks[-1].u.cpu(), net["step"][lane])
            for b, pack in zip(self.blocks, net["sample"], strict=True):
                assert torch.equal(b.samples[5].cpu(), pack[0][lane])
                assert torch.equal(b.samples[3].cpu(), pack[1][lane])
            outrow = dict(step=len(rows) // (2 if length == 64 else 8), lane=int(lane.start))
            for name, x, y in zip(
                ("posterior", "spread", "prior", "prior_spread"),
                net["live"],
                (self.post, self.p, self.before, self.sigma),
                strict=True,
            ):
                a = x[lane]
                b = y.detach().cpu()
                e = (a - b).abs()
                outrow[name] = dict(
                    worst=e.max().item(),
                    rms=e.square().mean().sqrt().item(),
                    ratio=e.norm().item() / max(1.0e-10, b.norm().item()),
                )
                if b.ndim == 3:
                    d = (a[..., :2] - b[..., :2]).norm(dim=-1)
                    outrow[name].update(
                        distance=d.max().item(),
                        average=d.mean().item(),
                        heading=e[..., 2].rad2deg().max().item(),
                        cut=d[:, ::64].max().item(),
                    )
            rows.append(outrow)
        return out

    with patch.object(E.Live, "close", live), patch.object(chronology.Publication, "positions", review):
        E.run(label + "_updates", length, updates, 2, "rapid")
    summary = {
        k: {q: max(r[k][q] for r in rows) for q in rows[0][k]}
        for k in rows[0]
        if isinstance(rows[0][k], dict)
    }
    count = sum(8 if length == 64 else 2 for _ in rows) * length
    assert count == updates * 16 * length
    print(count, summary)
    Path(__file__).with_name(label + ".json").write_text(
        json.dumps(dict(summary=summary, count=count, rows=rows), indent=1, allow_nan=False) + "\n"
    )
    assert max(summary[k]["distance"] for k in ("prior", "posterior")) < 0.02


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
