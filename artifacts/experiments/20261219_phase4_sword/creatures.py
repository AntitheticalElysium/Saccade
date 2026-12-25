"""Count all creatures on the same games and timesteps, including survival and motion controls."""

from judge import root, estimates, np, json


def run():
    z = {k: dict(np.load(root / f"roll_{k}.npz")) for k in ["start", "real", "sword"]}
    d = z["start"]
    common = d["realalive"][:, None] & np.logical_and.reduce([v["alive"] for v in z.values()])
    stationary = common & (
        np.maximum.reduce([np.maximum.accumulate(v["move_error"], axis=-1) for v in z.values()]) == 0
    )
    out = {}
    for pop, world in [("random", d["exo"]), ("policy", ~d["exo"])]:
        data = {}
        for condition, m in [("all", common), ("aligned", stationary)]:
            for k, types in enumerate(["total", "zombie", "cow", "skeleton", "arrow"]):

                def count(q):
                    return ((q == k) if k else (q != 0)).sum(-1)

                compare = {name: count(v["species"]) for name, v in z.items()}
                compare["truth"] = np.broadcast_to(count(d["actual"])[:, None], m.shape)
                avg = {name: (v * m).sum((1, 2)) / m.sum((1, 2)).clip(1) for name, v in compare.items()}
                for tag, v in {**avg, "delta": avg["sword"] - avg["real"]}.items():
                    data[f"{condition}_{types}_{tag}"] = v[world]
        for k in (1, 4, 8, 15, 32):
            alive = common[:, :, k - 1]
            fixed = np.maximum(1, alive.sum(1))
            y = {
                name: ((v["species"][:, :, k - 1] > 0).sum(-1) * alive).sum(1) / fixed for name, v in z.items()
            }
            data[f"step{k}_paired_diff"] = (y["sword"] - y["real"])[world]
        out[pop] = estimates(d["ids"][world], data)
        print(pop, out[pop]["all_total_delta"], out[pop]["aligned_total_delta"])
    if (root / "source.npz").exists():
        a = np.load(root / "source.npz")
        data = {}
        for j in range(-1, 8):
            eligible = (np.arange(128) >= 8)[None] & (
                (a["tau"] == j) if j != -1 else np.ones_like(a["tau"], bool)
            )
            actual = ((a["actual"] != 0).sum(-1) * eligible).sum(1) / eligible.sum(1).clip(1)
            cache = ((a["pred"] != 0).sum(-1) * eligible).sum(1) / eligible.sum(1).clip(1)
            data[str(j)] = estimates(a["ids"], dict(truth=actual, pred=cache, diff=cache - actual))
        print("source", data["-1"])
        out["source"] = data
    (root / "creatures.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    run()
