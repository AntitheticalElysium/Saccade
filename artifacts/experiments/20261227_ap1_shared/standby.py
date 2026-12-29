"""Question the previous and shadow policies at an age when neither was published.
Never alter the acting eye, the decisions of the controller, or the saved weights."""

from eye_route import sample, history, observe, make_eye
from forecast import R, D, REVIEW, setup
import json, sys, gc
import numpy as np


def measure(age, n):
    p, _ = setup("new", age)
    from paired import estimate

    torch = p.torch
    m, cfg = p.load()

    def read(k):
        return torch.load(
            p.snap.with_name(f"ckpt_{k:02d}.pt"), weights_only=False, map_location="cpu", mmap=True
        )["fixation_controller"]

    e = read(age)
    assert not e["served_version"]
    old = next(read(k) for k in range(age - 1, 0, -1) if read(k)["served_version"])
    for name, v in old["published"].items():
        assert torch.equal(v, e["published"][name])
    if age == 6:
        assert (old["served_version"], e["version"]) == (2896, 3521)
    who = [
        make_eye(p, m, dict(e, served_version=old["served_version"])),
        make_eye(p, m, dict(e, published=e["candidate"], served_version=e["version"])),
    ]
    md = dict(np.load(REVIEW / "craftax_metadata.npz"))
    batch = []
    with torch.no_grad():
        for i in np.linspace(0, 143, n, dtype=int):
            q = dict(np.load(R / f"route_{age}_{n}" / f"{i:03d}.npz"))
            np.testing.assert_array_equal(sample(md, i)[0], q["t"])
            np.testing.assert_allclose(q["prob"], 1.0 / 49, atol=1.0e-7)
            v = observe(p, m, cfg, int(i))
            arms = [history(p, m, cfg, v, off) for off in (False, True)]
            probs = np.stack(
                [
                    np.stack(
                        [
                            np.stack([eye(v, int(t), s, 1742 * int(i) + int(t)).numpy() for s in arms])
                            for eye in who
                        ]
                    )
                    for t in q["t"]
                ]
            )
            batch.append(dict(mask=q["mask"], value=q["score"].sum(-1), pol=probs, ids=np.full(len(probs), i)))
            del arms, v, q
            gc.collect()
            p.note("policies", int(i))
    reports = dict(
        checkpoint=age, prior=old["served_version"], candidate=e["version"], served=e["served_version"]
    )
    x = {k: np.concatenate([v[k] for v in batch]) for k in batch[0]}
    z = x["pol"].astype(float)
    z /= z.sum(-1, keepdims=True)
    full, empty = z[:, :, 0], z[:, :, 1]
    high, low = x["value"][:, 0, 0].astype(float), x["value"][:, 1, 0].astype(float)

    def pair(p, v):
        return (p * v[:, None]).sum(-1)

    effect = pair(full - 1.0 / 49, high)
    data = dict(
        gain=effect,
        acuity=pair(full - 1.0 / 49, high - low),
        through_eye=pair(full - empty, high),
        tv=np.abs(full - empty).sum(-1) / 2,
        change=(full.argmax(-1) != empty.argmax(-1)).astype(float),
    )
    for j, kind in enumerate(["uniform", "changed", "hit", "end"]):
        mask = x["mask"][:, j]
        ids = x["ids"][mask]
        metrics = reports[kind] = dict(n=len(ids), worlds=len(np.unique(ids)))
        for name, s in data.items():
            values = s[mask].T
            metrics[name] = dict(
                zip(
                    ("prior", "shadow", "difference"),
                    estimate([values[0], values[1], values[1] - values[0]], ids),
                )
            )
        print(kind, metrics["gain"], flush=True)
    (D / f"standby_{age}_{n}.json").write_text(
        json.dumps(reports, indent=1, allow_nan=False, default=lambda o: o.tolist()) + "\n"
    )
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    measure(*map(int, sys.argv[1:]))
