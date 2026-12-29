"""When adding the auxiliary spatial term, compare actual change in derivative with differentiation by itself."""

from unittest.mock import patch
from base30 import sha, save, HERE, torch, np, TR, replacement, GPU
import sys, json, gc
import teaching30 as P
import stable


def details(arm, key, space, world, total):
    if arm.interface in ("lesson", "together"):
        raise ValueError("requires both learning signals")
    a = space.float().flatten()
    b = (total - world).float().flatten()
    yy = a @ a
    zz = b @ b
    yz = a @ b
    n = (a != 0).sum().clamp_min(1)
    exact = ((b == 0) & (a != 0)).sum() / n
    return (
        torch.stack((yy, yz, zz, (b - a).norm(), exact)).detach().cpu().double().numpy()
    )


def read(config, arm):
    first = json.loads((HERE / f"pressure_{config}-{arm}.json").read_text())
    assert first["source"] == sha(P.__file__)
    extra = {}

    def track(arm, learn, other, got):
        for k, v in learn.items():
            extra.setdefault(k, []).append(details(arm, k, v, other[k], got[k]))

    new = replacement(
        P.group,
        [
            (
                "return dict(zip(out, result))",
                "track(arm,learn,other,got)\n    return dict(zip(out, result))",
            )
        ],
        track=track,
    )
    with patch.object(P, "group", new):
        again = P.one(config, arm)
    assert first["checkpoint"] == again["checkpoint"]
    rows = first["observations"]
    assert len(rows) == len(again["observations"]) == 36
    for r, s in zip(rows, again["observations"]):
        for name in ("walk", "mode", "step"):
            assert r[name] == s[name]
        for k, v in s["data"].items():
            assert np.array_equal(v, r["data"][k]), (
                k,
                r["walk"],
                r["step"],
                v,
                r["data"][k],
            )
    results = {}
    for k, data in extra.items():
        yy, yz, zz, err, ex = np.array(data).T

        def q(z):
            return (
                np.quantile(z[yy > 1.0e-24], [0.1, 0.5, 0.9]).tolist()
                if max(yy) > 1.0e-24
                else []
            )

        r = results[k] = dict(
            projection=q(yz / yy.clip(1.0e-24)),
            cosine=q(yz / (yy * zz).clip(1.0e-39) ** 0.5),
            actual_magnitude=q((zz / yy.clip(1.0e-24)) ** 0.5),
            zero=q(ex),
            positive=int((yz > 0).sum()),
            count=int((yy > 1.0e-24).sum()),
        )
        print(
            k,
            np.round(r["projection"], 3),
            np.round(r["cosine"], 3),
            r["positive"],
            flush=True,
        )
    save(
        "actual_gradient_" + config + "-" + arm,
        dict(
            source=sha(__file__),
            earlier=sha(HERE / f"pressure_{config}-{arm}.json"),
            derivative_repeated=True,
            statistics=results,
            measurements=extra,
        ),
    )


if __name__ == "__main__":
    assert GPU
    torch.use_deterministic_algorithms(True)
    TR.pin_kernels()
    with stable.use():
        for who in sys.argv[2:]:
            read(sys.argv[1], who)
            gc.collect()
