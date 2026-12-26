"""Check the contact-only relabeler against recorded awards. No learned measurements or FINAL panel."""

from paired import D, G, dump, np
from collections import Counter
from cue_design import Z, PICK


def main():
    out = {}
    detail = []
    visits = np.load(D / "observed_streams.npz")["visits"]
    for name, groups in (
        ("monitor", range(2)),
        ("dev", range(2, 6)),
        ("probe", range(132, 142)),
        ("train", range(10, 130)),
        ("turns", range(130, 132)),
    ):
        tab = Counter()
        for g in groups:
            with np.load(G.parent / f"20261223_maze_judge/raw/raw-{g:05d}.npz") as z:
                for j in range(24):
                    goal, reward, touched = [z[f"{j}_{k}"].astype(int) for k in ("goal", "reward", "touched")]
                    current = goal[:1000]
                    paid = (touched >> current) & 1
                    new = goal[1:] != current
                    size = int(z[f"{j}_size"])
                    mismatch = np.where(paid != reward)[0]
                    tab["games"] += 1
                    tab["rewards"] += int(reward.sum())
                    tab["contact_rewards"] += int(paid.sum())
                    tab["reward_transition_disagreements"] += int((new != reward).sum())
                    tab["mismatch"] += len(mismatch)
                    tab["mismatch_after_initial"] += int((mismatch > 0).sum())
                    tab["multiple"] += int(((touched & (touched - 1)) != 0).sum())
                    for t in mismatch:
                        where = z[f"{j}_cam"][t, :2]
                        obj = z[f"{j}_objects"][goal[t], :2]
                        included = (Z["g"][PICK] == g) & (Z["j"][PICK] == j)
                        tab["paired"] += int(included.any())
                        repeat = ((visits[:, 2] == g) & (visits[:, 3] == j)).sum()
                        tab[f"watch{size}"] += int(repeat)
                        detail.append(
                            dict(
                                split=name,
                                shard=g,
                                slot=j,
                                t=int(t),
                                size=size,
                                contact=int(touched[t]),
                                reward=int(reward[t]),
                                asked=int(current[t]),
                                next=int(goal[t + 1]),
                                seed=int(z[f"{j}_seed"]),
                                distance=float(np.linalg.norm(where - obj)),
                                paired=bool(included.any()),
                            )
                        )
        out[name] = dict(tab)
        print(name, dict(tab), flush=True)
    dump("first_contact", dict(counts=out, exceptions=detail))


if __name__ == "__main__":
    main()
