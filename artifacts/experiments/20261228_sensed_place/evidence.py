"""Gauge check plus re-extraction of independent movement and depth contrasts."""

import json
import numpy as np
import torch
import optics as O
import grade as G
import data_view as D


def check():
    g = torch.Generator().manual_seed(5)
    x = torch.rand(5, 27, 27, generator=g) * 4 + 1
    step = torch.randn(5, 3, generator=g) * 0.05
    altered = step.clone()
    altered[:, :2] *= 3.7
    u = O.grid(x, step)[0]
    v = O.grid(x * 3.7, altered)[0]
    # With rotation alone the unknown distance of each point is free independently.
    step[:, :2] = 0
    a = O.grid(x, step)[0]
    b = O.grid(torch.rand(x.shape, generator=g) * 30 + 0.5, step)[0]
    err = [float((u - v).abs().max()), float((a - b).abs().max())]
    assert max(err) < 2.0e-6
    for k in (9, 27):
        y = O.pixels(k, "cpu")
        torch.testing.assert_close(O.pixel_location(y, k), torch.arange(k).float())
    p = torch.zeros(3, 12, 3)
    p[:, 0] = 0.4
    speed = torch.randn(3, 12, 3, generator=g) * 0.1
    base = O.integrate(speed)
    for t in range(12):
        p[:, t] = O.compose(p[:, t - 1] if t else torch.zeros_like(p[:, 0]), speed[:, t])
    torch.testing.assert_close(p, base)
    return err


def estimates():
    names = [
        "action",
        "video",
        "both",
        "noisy",
        "instrument",
        "residual",
        "masked",
        "both_photo",
        "video_photo",
        "noisy_photo",
        "both_range",
        "video_range",
        "noisy_range",
    ]
    res = {}
    for name in names:
        path = name + "_2401_2400"
        meta = json.loads((D.HOME / ("dev_" + path + ".json")).read_text())
        score = meta["scores"]
        addr = json.loads((D.HOME / ("address_" + path + ".json")).read_text())
        y = addr["physical"]
        latest = addr.get("before", addr["observed"])["all"]
        res[name] = dict(
            calibration=meta["scale"],
            range=score["within"],
            raw=addr["unaligned_in25"],
            log_error=score["log_abs"],
            big=y["finite_factor2"],
            xy=score["step"],
            yaw=score["yaw"],
            position64=score["pos64"],
            heading64=score["yaw64"],
            open=y["motions"]["open"]["error"],
            first=y["motions"]["first"]["error"],
            held=y["motions"]["other"]["error"],
            nearest=latest["newest"],
            any=latest["any_available"],
            coverage=latest["any_all"],
            copy=y["copy_error"],
            fit=y["warp_error"],
        )
    return res


def compare():
    data = {}
    for name in ("action", "both", "video", "noisy", "residual", "masked", "instrument"):
        with np.load(D.OUT / f"raw-dev-{name}_2401_2400.npz") as v:
            data[name] = dict(v)
    z = {}
    for name, ref in [
        ("both", "action"),
        ("residual", "action"),
        ("masked", "residual"),
        ("noisy", "instrument"),
        ("video", "both"),
    ]:
        z[name + " minus " + ref] = {
            k: G.ci(data[name][k] - data[ref][k])
            for k in ("within", "absrel", "step", "yaw", "pos64", "yaw64")
        }
    return z


def memory():
    # Paired differences keep each maze as a unit.
    pairs = [
        ("inferred-inferred-1600", "inferred-inferred-wrong-1600"),
        ("inferred-inferred-1600", "inferred-inferred-recent-1600"),
        ("inferred-inferred-1600", "range-inferred-1600"),
        ("inferred-inferred-1600", "inferred-range-1600"),
        ("command-command-1600", "command-command-wrong-1600"),
        ("command-command-1600", "command-command-recent-1600"),
    ]
    from walk_self import cache, numbers

    archive = cache()
    raw = {}
    for u in set(k for pair in pairs for k in pair):
        raw[u] = numbers(dict(np.load(D.OUT / f"assay-{u}.npz")), "post", archive)
    return {
        f"{a} vs {b}": dict(
            metres_saved=G.ci(raw[b][:, 0] - raw[a][:, 0]), aligned_more=G.ci(raw[a][:, 1] - raw[b][:, 1])
        )
        for a, b in pairs
    }


if __name__ == "__main__":
    out = dict(gauge=check(), dev=estimates(), paired=compare(), correction=memory())
    (D.HOME / "evidence.json").write_text(
        json.dumps(out, allow_nan=False, indent=1, default=lambda z: z.item()) + "\n"
    )
    for name, v in out["dev"].items():
        print(
            name,
            *[
                round(v[k][0], 4)
                for k in ("range", "big", "xy", "yaw", "position64", "heading64", "nearest", "any")
            ],
        )
    print("correction", out["correction"])
