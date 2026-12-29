"""Falsify sensor chronology independently of the world model."""

import json
import time
import numpy as np
from pathlib import Path
import arm, maze_instrument_schedule as causal

HERE = Path(__file__).resolve().parent


def fake(moves, first):
    b, t = moves.shape[:2]
    return dict(
        frames=np.zeros((b, t + 8, 1, 1, 3), np.uint8),
        felt=np.pad(moves, ((0, 0), (8, 0), (0, 0))),
        first=np.pad(first, ((0, 0), (8, 0))),
    )


def measure():
    report = {}
    cfg = arm.recipe()
    noise = cfg["camera"]["strength"]
    with arm.stream_rgb.use():
        e = arm.D.load_split(cfg)["train"][:64]
        waves = arm.D.Streams(e, 16, 8, 1, None)
        for steps in [64, 256]:
            data = waves.next(steps)
            start = steps // 2
            changed = dict(data, felt=data["felt"].copy())
            changed["felt"][:, 8 + start :, :3] = 0
            alone = dict(data, felt=data["felt"].copy())
            alone["felt"][11, 8:, :3] *= 10
            reset = dict(data, felt=data["felt"].copy(), first=data["first"].copy())
            reset["first"][:, start + 8] = True
            reset["felt"][:, start + 8, :3] = 0
            other = dict(reset, felt=reset["felt"].copy())
            other["felt"][:, 8 : 8 + start, :3] = 0
            short = {k: v[:, : 8 + start] for k, v in data.items()}

            def look(fun, x, level=noise):
                c, u = fun(x, "cpu", level, 1254)
                assert np.array_equal(u.numpy(), x["felt"][:, 8:, :3])
                assert np.array_equal(c["felt"][..., 3:], x["felt"][..., 3:])
                return c["felt"][:, 8:, :3]

            def paired(fun):
                baseline = look(fun, data)
                a = look(fun, changed)
                early = np.abs(baseline[:, :start] - a[:, :start]).max(-1)
                others = np.arange(16) != 11
                clean = np.asarray(noise) == 0.0
                assert np.array_equal(baseline[clean], data["felt"][clean, 8:, :3])
                return dict(
                    future=float(early.max()),
                    events=int((early > 0).sum()),
                    future_effect=float(abs(baseline[:, start:] - a[:, start:]).max()),
                    another_lane=float(abs(baseline[others] - look(fun, alone)[others]).max()),
                    shorter=float(abs(look(fun, short) - baseline[:, :start]).max()),
                    before_reset=float(abs(look(fun, other)[:, start:] - look(fun, reset)[:, start:]).max()),
                    zero=float(abs(look(fun, data, 0) - data["felt"][:, 8:, :3]).max()),
                )

            old, new = [paired(k) for k in (arm.S.instrument, causal.instrument)]
            assert (
                old["events"] > 0
                and new["future_effect"] > 0
                and not any(v for k, v in new.items() if k != "future_effect")
            )
            sample = []
            for i in range(30):
                start_at = time.monotonic()
                look(causal.instrument, data)
                sample.append(time.monotonic() - start_at)
            report[steps] = dict(previous=old, now=new, median_seconds=float(np.median(sample)))
    moves = np.zeros((4096, 64, 3), np.float32)
    moves[..., 0] = 0.5
    xs = fake(moves, np.zeros(moves.shape[:2], bool))

    def report_law(s):
        corrected = causal.instrument(xs, "cpu", s, 1352)[0]["felt"][:, 8:, :3]
        diff = corrected - moves
        scaled = diff / np.asarray([s * 0.5 * np.sqrt(2), s * 0.5, np.deg2rad(s * 100) * np.sqrt(0.5 / 100)])
        corr = np.corrcoef(scaled[:, [0, 8, 50], 0].T)
        obs = dict(
            std=scaled.std((0, 1)).tolist(),
            mean=scaled.mean((0, 1)).tolist(),
            same_segment=float(corr[0, 1]),
            different_segment=float(corr[0, 2]),
        )
        assert max(abs(np.array(obs["std"]) - 1)) < 0.03 and max(abs(np.array(obs["mean"]))) < 0.04
        assert abs(corr[0, 1] - 0.5) < 0.04 and abs(corr[0, 2]) < 0.04
        return obs

    report["fixed_0.5m_steps"] = {str(s): report_law(s) for s in (0.015, 0.06)}
    print(report)
    (HERE / "chronological.json").write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    measure()
