from common import *


@torch.no_grad()
def run():
    start()
    m = panel.getarm("joint")
    for kind, path, groups, L in [
        ("train", D, range(28, 37), 768),
        ("main", D, range(4), None),
        ("check0", RUN / "independent0", range(4), None),
        ("check1", RUN / "independent1", range(4), None),
    ]:
        tic = time.monotonic()
        for g in groups:
            for t in range(0, 24, 4):
                dest = cache / f"{kind}_{g}_{t}.npz"
                if dest.exists():
                    continue
                xs = [lane(g, i, path, L) for i in range(t, t + 4)]
                h = panel.history(m, xs)
                rows = h.db.rows
                n = rows["first"].shape[1]
                read = lambda key: rows[key].cpu().numpy()
                x = torch.stack([rows["percept"], rows["after_command"]], 2)
                assert torch.equal(x.bfloat16().float(), x)
                get = lambda key: np.stack([np.pad(x.z[key], (0, n - x.n), mode="edge") for x in xs])
                np.savez(
                    dest,
                    x=x.half().cpu().numpy(),
                    reset=read("first"),
                    live=read("life"),
                    dead=read("terminal"),
                    reward=get("reward"),
                    valid=h.valid.cpu().numpy(),
                    forecast=h.forecast.cpu().numpy(),
                )
                del h, rows, x
            print(kind, g, round(time.monotonic() - tic, 2), flush=True)


if __name__ == "__main__":
    run()
