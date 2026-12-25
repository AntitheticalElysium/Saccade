"""Post hoc FP32 validation audit. Measure logit margins only. No search for test settings."""

from reader import ROOT, RUN, SEEDS, Head
from cohorts import select, lane, inventory
import torch
import numpy as np
import json


@torch.no_grad()
def run():
    rows = []
    heads = []
    for seed in SEEDS:
        h = Head("refine")
        h.load_state_dict(torch.load(RUN / f"final{seed}.pt", weights_only=True, map_location="cpu")["refine"])
        heads.append(h.eval())
    for w in range(96, 120):
        z = lane(4, w - 96)
        d, k = inventory(z)
        q = select(z, d, k, 11032029 + w)["matched"]
        p = torch.tensor(np.load(RUN / "4_p.npy", mmap_mode="r")[w - 96, : z["n"]]).flatten(1).float()
        x = p.roll(1, 0)
        x[z["first"]] = 0
        for i, h in enumerate(heads):
            emb = torch.nn.functional.normalize(h.content(x) + h.act(torch.as_tensor(z["prev"] + 1)), dim=1)
            scale = float(h.strength.clamp(max=3.8).exp())
            for a, c, b, _ in q:
                ix = d["a"][a, c]
                events = d["src"][ix : ix + (d["a"] == ix).sum()]
                assert (d["id"].ravel()[events] == d["id"][a, c]).all()
                ts = events // 81
                labels = z["packed"][ts, events % 81]
                for t, other in [(a, b), (b, a)]:
                    sim = (emb[ts] @ emb[t]).numpy().astype(float)
                    self = sim[ts == t].item()
                    rivals = ts != t
                    scores = (sim - self) * scale
                    indices = scores[rivals]
                    target = z["packed"][t, c]

                    def ratio(factor, condition):
                        v = np.exp(scores * factor)
                        return float(v[condition].sum() / v.sum())

                    assert np.all(indices < 0)
                    rows.append(
                        dict(
                            world=w,
                            fit=i,
                            t=int(t),
                            source_count=len(ts),
                            scale=scale,
                            runner_gap=float(-indices.max()),
                            other_gap=float(-scores[ts == other].item()),
                            close_count=int((indices >= -1).sum()),
                            near_wrong=int(((scores >= -1) & (labels != target) & (labels < 32)).sum()),
                            own=ratio(1, ts == t),
                            own16=ratio(16, ts == t),
                            same_terrain=ratio(1, labels == target),
                            same_terrain16=ratio(16, labels == target),
                        )
                    )
    report = {
        k: dict(
            mean=float(np.mean([r[k] for r in rows])),
            quantiles=np.quantile([r[k] for r in rows], [0.1, 0.5, 0.9]).tolist(),
        )
        for k in rows[0]
        if k not in ("world", "fit", "t")
    }
    print(len(rows), report)
    (ROOT / "margins.json").write_text(
        json.dumps(dict(n=len(rows), report=report, rows=rows), indent=1) + "\n"
    )


if __name__ == "__main__":
    run()
