"""Export only sampled, centered xy tracks and the exact per-walk summary for inspection."""

import json
from base64 import b64encode
import numpy as np
from sensors import LAB, ROOT, W
from cross import J, extra


def data():
    real = J.records()["pose"].numpy()
    truth = J.rebase(real, real[:, :1])[..., :2]
    n = len(real)
    assert n == 72
    tracks = [truth]
    summaries = []

    def source(root, tag, mode):
        with np.load(root / (tag + "-" + mode + ".npz")) as f:
            return f["post"][..., :2].astype(np.float64)

    # Each arm shares one scale. The conversion for the command model is
    # only for this view, not for the world or its position forecasts.
    measure = json.loads((W / "all_routes72.json").read_text())
    for name, prior, after, ref, keys, coefficient in [
        (
            "Drift · precise teacher",
            "pilotcue72",
            "pilotprotectedslope72",
            measure["results"]["intact"],
            ("count", "both"),
            1.0,
        ),
        (
            "Drift · odometer teacher",
            "odometer-physical72",
            "odometer-physical72",
            json.loads((ROOT / "odometer-external72.json").read_text())["drift"],
            ("count", "intact"),
            1.0,
        ),
        (
            "Moderate odometry",
            "odometer-native72",
            "odometer-native72",
            json.loads((ROOT / "odometer-native72.json").read_text())["native"],
            ("count", "intact"),
            1.0,
        ),
        (
            "No odometry · commands",
            "command-native72",
            "command-native72",
            json.loads((ROOT / "command-native72.json").read_text())["native"],
            ("count", "intact"),
            json.loads((ROOT / "command-native72.json").read_text())["conversion"],
        ),
        (
            "Mirrored commands",
            "command-native72-reflect",
            "command-native72-reflect",
            json.loads((ROOT / "heading72.json").read_text())["reflect"],
            ("count", "intact"),
            json.loads((ROOT / "command-native72.json").read_text())["conversion"],
        ),
        (
            "Commands + noisy turn",
            "command-native72-gyro",
            "command-native72-gyro",
            json.loads((ROOT / "heading72.json").read_text())["gyro"],
            ("count", "intact"),
            json.loads((ROOT / "command-native72.json").read_text())["conversion"],
        ),
        (
            "Accurate measurements",
            "pilotcue72",
            "pilotprotectedslope72",
            measure["results"]["clean"],
            ("count", "both"),
            1.0,
        ),
    ]:
        root = W / "run" if after.startswith("pilot") else LAB
        accurate = name == "Accurate measurements"
        a = source(root, prior, "clean_count" if accurate else "count") * coefficient
        b = source(root, after, "clean" if accurate else "intact") * coefficient
        tracks.extend((a, b))
        errors = np.stack([np.linalg.norm(v - truth, axis=2)[:, 200:].mean(1) for v in (a, b)], axis=1)
        np.testing.assert_allclose(
            errors.mean(0),
            [ref[k]["mae" if "mae" in ref[k] else "metres"][0] for k in keys],
            rtol=1e-5,
            atol=1e-7,
        )
        summaries.append(
            dict(
                name=name,
                walks=errors.round(4).tolist(),
                rate=errors.mean(0).round(4).tolist(),
                wins=int((errors[:, 1] < errors[:, 0]).sum()),
            )
        )
    diff = np.subtract(*np.array(summaries[0]["walks"]).T)
    example = int(np.argmin(np.abs(diff - np.median(diff))))
    shown = np.stack(tracks, axis=1)[:, :, ::5, :]
    assert shown.shape == (72, 15, 201, 2)
    assert np.max(np.abs(shown)) < 320
    pos = np.rint(shown * 100).astype("<i2")
    assert abs(pos / 100 - shown).max() <= 0.00500001
    # 12 bits per incremental coordinate. Each path begins at the origin.
    inc = np.diff(pos.astype("int32"), axis=2, prepend=np.int32(0)) + 2048
    assert inc.min() >= 0 and inc.max() <= 4095
    code = np.stack(
        [inc[..., 0] & 255, inc[..., 1] & 255, (inc[..., 0] >> 8) | ((inc[..., 1] >> 8) << 4)], axis=-1
    ).astype(np.uint8)
    wide = code.astype("int32")
    coords = np.stack(
        [wide[..., 0] + 256 * (wide[..., 2] & 15), wide[..., 1] + 256 * (wide[..., 2] >> 4)], axis=-1
    )
    assert np.array_equal(np.cumsum(coords - 2048, axis=2), pos)
    payload = dict(arms=summaries, example=example, xy=b64encode(code.tobytes()).decode())
    print("Default walk", example + 1, summaries[0]["walks"][example], "losses", np.flatnonzero(diff < 0) + 1)
    print("positions", shown.shape, [(a["name"], a["rate"], a["wins"]) for a in summaries])
    (LAB / "walks.json").write_text(
        json.dumps(payload, separators=(",", ":"), allow_nan=False, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    with extra():
        data()
