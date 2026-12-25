"""Which actions paid for the difference after real gaze histories?"""

from .common import Data, OUT, measure, dump, np
from .path_stats import load_parts


def main():
    d = Data()
    e = np.load(OUT / "engine.npz")
    val = e["reward"][:, 1:].mean(1)
    mask = np.ptp(val, 1) > 1e-6
    ep, t = e["choices"][:, :2].astype(int).T
    ix = d.starts[ep] + t
    fix = d.tape[ix]
    r = load_parts("history", 64)

    def mob(an):
        xy = d.l["s_" + an + "_p"][ix].astype(int) - d.l["s_pos"][ix, None].astype(int) + [3, 4]
        return ((np.abs(xy - fix[:, None]) <= 1).all(-1) & d.l["s_" + an + "_m"][ix]).any(1)

    visible = mob("zombies")
    seq = np.argsort(r["ix"])
    rows = np.arange(len(ep))
    pick = {k: r[k][seq].argmax(1) for k in ["ee", "uu", "eu", "ue"]}
    chosen = {k: val[rows, v] for k, v in pick.items()}
    good = {k: v >= val.max(1) - 1e-6 for k, v in chosen.items()}
    benefit = chosen["ee"] - chosen["uu"]
    signs = {}
    for which, sel in [("helped", benefit > 1e-6), ("hurt", benefit < -1e-6)]:
        signs[which] = [
            dict(
                ep=int(ep[i]),
                time=int(t[i]),
                zombie=bool(visible[i]),
                choices=[int(pick[k][i]) for k in pick],
                values=[float(chosen[k][i]) for k in pick],
                gain=float(benefit[i]),
                best=np.flatnonzero(val[i] >= val[i].max() - 1e-6),
            )
            for i in np.flatnonzero(sel)
        ]
        print(which, [(v["ep"], v["choices"], round(v["gain"], 3), v["zombie"]) for v in signs[which]])
    result = dict(arms=list(pick), actions=signs)
    for name, sel in [("all", mask), ("zombie", visible & mask), ("other", ~visible & mask)]:
        result[name] = dict(
            captured=measure(ep, good["ee"], sel, good["uu"]),
            gain=measure(ep, chosen["ee"], sel, chosen["uu"]),
        )
    dump("outcomes", result)


if __name__ == "__main__":
    main()
