"""Counterfactual intervention on the movement *teacher* while the instrument stays fixed.
Both are originally made from the same simulated steps. An image-only perturbation is
insufficient to test whether their uses were accidentally interchanged.
"""

import copy
from pathlib import Path
import sys
from unittest.mock import patch
import json
import torch
from expected import R, S
import exercise_time as A
import scale
from resume import fingerprint


def run(gpu):
    device = "cuda" if gpu else "cpu"
    length = 64 if gpu else 16
    if gpu:
        R.check()
        R.TR.pin_kernels()
        torch.cuda.set_per_process_memory_fraction(0.86)
    result = {}
    with scale.use("cue"), A.context(device):
        net, cfg, opt, book, streams = A.build(device, 2, 512)
        source = torch.load(
            Path(__file__).parent / "run" / "pilot.pt", weights_only=False, mmap=True, map_location="cpu"
        )
        net.load_state_dict(source["model"])
        net.eval()
        net.denoiser.place.fields.watching = False

        def feed(packets, i, b):
            with torch.no_grad():
                return A.step(net, cfg, None, b, packets, i, update=False, take=True, chronology=gpu)

        for i in range(2):
            feed(streams.next(length), i, book)
        packet = streams.next(256 if gpu else length)
        start = copy.deepcopy(net.state_dict())

        def replay(disturb):
            net.load_state_dict(start)
            state = copy.deepcopy(book)
            real = S.instrument

            def different(*args, **kw):
                observation, reference = real(*args, **kw)
                if disturb:
                    reference = reference.clone()
                    reference[..., :2] *= 1.6
                    reference[..., 2] *= 0.5
                    state["h"].measured.add_(2.0)
                return observation, reference

            with patch.object(S, "instrument", different):
                metrics, claims = feed(packet, 5, state)
            fields = {k: fingerprint(state[k]) for k in ("record", "carry", "cache")}
            h = state["h"]
            for k in ("center", "covariance", "ring", "previous", "fact"):
                if getattr(h, k, None) is not None:
                    fields[k] = fingerprint(getattr(h, k))
            store = state["store"]
            fields["memories"] = fingerprint({k: getattr(store, k) for k in (*store.ROWS, "value")})
            return metrics, claims, fields

        m, a, q = replay(False)
        n, b, r = replay(True)
        result = dict(
            backend=device,
            steps=256 if gpu else length,
            teacher={j: [m[j], n[j]] for j in ("position", "photo")},
            g1=[m["g1"], n["g1"]],
            predictions={k: A.gap(a[k], b[k]) for k in a},
            equality={k: q[k] == r[k] for k in q},
        )
        assert m["position"] != n["position"] and m["photo"] != n["photo"]
        assert (
            all(result["equality"].values())
            and max(result["predictions"].values()) == 0
            and m["g1"] == n["g1"]
        )
    print(result)
    Path(__file__).with_name("private_" + device + ".json").write_text(
        json.dumps(result, indent=1, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run(sys.argv[1] == "gpu")
