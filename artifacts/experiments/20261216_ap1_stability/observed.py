"""Pair S1 controls on exactly the same interior, unambiguously observed, previous-frame occurrences."""

from .base import C, OUT, np, measure, write
from .creatures import decode, classifier


def main():
    n = 4096
    z = np.load(OUT / "matched.npz")
    x = np.load(OUT / "one.npz")
    ep = x["ep"][:n]
    real = z["true"][:n]
    before = z["old"][:n]
    initial = x["old"][:n]
    native = x["pred"][:n]
    s = np.load(C.W / "s1/results.samples.npz")
    reader = classifier()
    result = {}
    for alt in ("prior", "zero_record"):
        y = decode(reader, s[alt + "_p"], s[alt + "_v"]).argmax(-1)
        result[alt] = {}
        for j, name in enumerate(C.G.KINDS, 1):
            prior = initial == j
            off = C.Q.OFF[prior.argmax(1)] - x["delta"][:n]
            sel = (
                (prior.sum(1) == 1)
                & ((before == j).sum(1) == 1)
                & (prior & (before == j)).any(1)
                & (np.abs(off) <= [2, 3]).all(1)
            )
            close = np.abs(C.Q.OFF[None] - off[:, None]).sum(-1) <= 1

            def seen(a):
                return ((a == j) & close).any(1)

            r = dict(
                remove=measure(ep, seen(y), sel, seen(native)),
                real=measure(ep, seen(native), sel, seen(real)),
            )
            result[alt][name] = r
            u = r["remove"]
            print(alt, name, u["n"], np.round([u["mean"], u["reference"], *u["ci95"]], 3))
    write("observed", result)


if __name__ == "__main__":
    main()
