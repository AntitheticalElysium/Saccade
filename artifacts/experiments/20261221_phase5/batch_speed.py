from preflight import *


def main():
    setup()
    n = 4
    m, opt = load("joint", n)
    ids = [23, 0, 16, 20]
    groups = [[lane(28, j) for j in ids]]
    st = [newstate(m, [28 * 24 + j for j in ids])]
    times = []
    for k in range(10):
        times.append(bench(m, opt, st, groups, 64, k))
    vis = st[0].db
    states = [
        NS(
            db=vis.cut(i),
            cache=st[0].cache[i : i + 1],
            record=st[0].record[i : i + 1],
            carry=M.carry_rows(st[0].carry, [i]),
        )
        for i in range(n)
    ]
    groups = [[x] for x in groups[0]]
    m, opt, st, r = roundtrip(m, opt, states, groups, 10, "multi")
    times.append(bench(m, opt, st, groups, 256, 11))
    (ROOT / "batch_speed.json").write_text(json.dumps(dict(rows=times, transition=r), indent=1) + "\n")


if __name__ == "__main__":
    main()
