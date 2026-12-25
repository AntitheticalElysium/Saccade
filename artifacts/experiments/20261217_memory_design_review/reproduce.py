"""Invoke upstream code as written without modifying its artifacts."""

from .base import jax, P, save, ROOT, json
import time


def main():
    reference = json.loads((ROOT.parent / "20261217_persistent_world_laws/run/persistent.json").read_text())
    out = {}
    for i, eps in enumerate(P.EPS):
        tic = time.time()
        a, b, c = P.run(eps, jax.random.PRNGKey(P.SEED + i))
        v = P.summarize(a, b, c)
        ref = reference[f"eps_{eps}"]
        exact = all(v[k] == ref[k] for k in v)
        out[str(eps)] = dict(
            agrees=exact,
            old=ref["lives_per_world"],
            replay=v["lives_per_world"],
            first=v["frames_first_life"],
            seconds=time.time() - tic,
        )
        save("upstream", out)
        print(eps, out[str(eps)])


if __name__ == "__main__":
    main()
