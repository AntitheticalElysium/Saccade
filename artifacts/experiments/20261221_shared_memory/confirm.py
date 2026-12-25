"""Additional fits and comparison on disjoint map IDs. No new fitting on the transfer set."""

import study as S
import assess
from study import torch, P, DEV, np, setup, I, cache, sys
import gc

tags = ["percept", "percept+none", "percept+pooled", "percept+latent"]
seeds = [53782, 53783, 53784]
pairs = [("percept", x) for x in tags[1:]] + [
    ("percept+latent", "percept+none"),
    ("percept+pooled", "percept+none"),
]


@torch.no_grad()
def transfer():
    m = I.model("control", DEV)
    d = S.dataset(m, 9, 13)
    for k in tags:
        for seed in seeds:
            path = cache / f"alt_{k}_{seed}.npz"
            if path.exists():
                continue
            net = S.getnet(k).to(DEV).eval()
            net.load_state_dict(
                torch.load(S.path(k, seed).with_suffix(".pt"), map_location=DEV, weights_only=True)
            )
            out = {}
            for mode in ("intact", "cut"):
                raw, level = S.run_epoch(m, net, d, mode)
                out[mode] = raw
            print(k, seed, float(out["intact"].sum(2).mean()), flush=True)
            np.savez_compressed(path, **out)


def grade():
    assess.grade("repeat", tags, pairs, seeds)
    assess.grade("transfer", tags, pairs, seeds, "alt")


if __name__ == "__main__":
    if "grade" not in sys.argv:
        setup()
        if "transfer" not in sys.argv:
            import bridge

            bridge.fits([k + ":" + str(s) for s in seeds for k in tags])
            gc.collect()
            torch.cuda.empty_cache()
        transfer()
    grade()
