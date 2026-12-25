"""Test extraction sensitivity to different launches, using the unmodified archive exporter."""

import prepare as prep, tempfile, sys
from prepare import I, P, R, cache, np, torch, setup, DEV


def main():
    setup()
    m = I.model("control", DEV)
    with tempfile.TemporaryDirectory(dir="/tmp") as x:
        I.cache = prep.Path(x)
        saved = np.load(P / "20261221_ap1_decision/run/inside_all.npz")["intact"]
        net = I.Correction().to(DEV)
        net.load_state_dict(
            torch.load(P / "20261221_ap1_decision/run/inside_all.pt", map_location=DEV, weights_only=True)
        )
        for g in range(37, 41):
            I.extract(m, g)
            q = np.load(I.cache / f"lower{g}.npy")
            if g == 37:
                for v in (cache, cache / "retest", cache / "compare"):
                    a = np.load(v / f"lower{g}.npy")
                    print(v, (a != q).mean(), np.abs(q - a).mean(dtype=float), flush=True)
                again = I.cache / "again"
                again.mkdir()
                off = I.cache
                I.cache = again
                I.extract(m, g)
                I.cache = off
                same = np.load(again / f"lower{g}.npy")
                print("in process repeat", (q != same).mean(), flush=True)
        with torch.no_grad():
            score, _ = I.epoch(m, net, I.dataset(m, 37, 41), "all", "intact")
            print(
                "original full",
                abs(saved - score).mean(),
                abs(saved - score).max(),
                np.mean(score - saved),
                flush=True,
            )


if __name__ == "__main__":
    main()
