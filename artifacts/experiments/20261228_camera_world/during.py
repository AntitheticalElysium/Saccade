"""The same late-activation test, with motion uncertainty, low-motion control and signed travel correction."""

from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import json
import numpy as np
import torch
import sys
import after
import scale
import support
import one_view
import instrument
from expected import S, R, judge as J

HERE = Path(__file__).resolve().parent
CAL = HERE / "gain_896.json"


def estimate():
    import link, slope

    source, meta = after.verify()
    x = dict(np.load(after.LAB / "pre_896.npz"))
    c = json.loads(after.CAL.read_text())
    z = (x["x"].astype(np.float64) - c["mean"]) / c["std"]
    power = np.exp(np.clip(c["line"][0] + z @ np.array(c["line"][1:]), -5, 5))
    gain = np.zeros((96, 16))
    gain[x["indices"], x["start"] // 64 + 1] = power
    confidence = np.repeat(gain, 64, axis=1)[:, 1:1001]
    assert np.all(confidence[:, 63:] > 0) and np.all(confidence[:, :63] == 0)
    cfg = R.configuration()
    eps = R.D.load_split(cfg)["train"][400:496]
    assert np.array_equal(x["source"], np.array([[c.shard, c.slot] for c in eps]))
    raw = np.stack([R.D.episode_fields(e)["geometry"][:, -3:].numpy() for e in eps])
    measured = scale.disturb(raw, x["amplitude"], 403)
    net = scale.local.Range()
    prefix = "sensor.dnn."
    net.load_state_dict({k[len(prefix) :]: v for k, v in source["model"].items() if k.startswith(prefix)})
    net.eval()
    with torch.no_grad():
        net.requires_grad_(False)
    rows = []
    for i, e in enumerate(eps):
        frames = R.D.episode_fields(e)["observations"][..., :3]
        rgb = torch.cat([scale.local.retina(p) for p in frames.split(256)]).float() / 255
        d = torch.cat([net(y) for y in rgb.split(192)])
        steps = torch.from_numpy(measured[i, 1:])
        cue = torch.cat(
            [
                slope.local(rgb[j : j + 129], d[j : j + 129], steps[j : j + 128])
                for j in range(0, len(steps), 128)
            ]
        )
        rows.append(cue.numpy())
        if (i + 1) % 12 == 0:
            print(i + 1, flush=True)
    obs = dict(x=np.stack(rows), prior=confidence, rel=raw, measured=measured)
    terms = link.learn(obs, 1)
    print(terms, flush=True)
    CAL.write_text(
        json.dumps(
            dict(learner=meta["ancestor"], line=terms, n=len(eps)), indent=1, allow_nan=False, default=float
        )
        + "\n"
    )


def terms():
    row = json.loads(CAL.read_text())
    assert row["learner"] == after.ARCHIVE
    return row["line"]


@contextmanager
def activate(mode="cue"):
    assert mode == "cue"
    with (
        support.use(),
        patch.object(one_view, "solution", terms),
        one_view.use(),
        patch.object(scale, "CAL", after.CAL),
    ):
        yield


def branch():
    call = R.variants.replacement(
        after.develop,
        [
            ('assert name in ("later", "shadow")', 'assert name=="complete"'),
            ('served = name == "later"', "served=True"),
            ("with scale.use(mode),", "with activate(mode),"),
            (
                '                HERE / "lagged.py",',
                """                HERE / "lagged.py",
                HERE / "during.py",HERE / "refine.py",HERE / "one_view.py",
                HERE / "event.py",HERE / "support.py",HERE / "gain_896.json",""",
            ),
        ],
        activate=activate,
    )
    call("complete")


def replay(name, group):
    import cross
    from contextlib import nullcontext

    assert name in ("complete", "shadow")
    suffix = "72" if group == "second" else ""
    with (
        cross.extra() if suffix else nullcontext(),
        instrument.rename(name, ("lens" if name == "shadow" else "") + suffix),
    ):
        with activate():
            J.run(name, ["clean", "intact", "wrong"] if name == "complete" else ["clean", "intact"])
        if name == "complete":
            # Count must see neither the immediate optical revision nor
            # the landmark correction. The fitted parameters stay unchanged.
            with support.use(), patch.object(scale, "CAL", after.CAL):
                J.run(name, ["count", "clean_count"])


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "calibrate":
        estimate()
    elif mode == "train":
        branch()
    elif mode == "test":
        replay(sys.argv[2], sys.argv[3])
    elif mode == "check":
        import stream_check

        with activate(), patch.object(S.M.Movement, "verify_cue", True, create=True):
            stream_check.run("during_check")
    else:
        raise ValueError()
