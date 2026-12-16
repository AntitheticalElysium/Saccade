"""Matched 192-game replay using cached full-life starts. Assignment is fixed before reading DEV scores."""

from .common import C, R, OUT, save, log, guard, np, torch, dump
from .fit import SEEDS, location, rebuild
from .dreams import choice, forecasts, Driver
from .starts import roots, restore
import sys
import time


@torch.no_grad()
def run(smoke, extra=False, replica=False, lane=0, stride=1):
    fit_seed = SEEDS[int(replica)]
    extra = extra or replica
    stub = "rep" if replica else "change" if extra else "dream"
    guard()
    d = C.Data()
    m, cfg, c = C.make()
    E = C.eye(m, c, "published")
    E.context = cfg["edm"]["shortcut"]["context_signal"]
    old = C.prior()
    if extra:
        names = ["historical", "retina", "world"]
        if lane == 0:
            dump(
                "rep_selection" if replica else "mixed_selection",
                dict(arms=names, rollout_seed=fit_seed, exposure="half"),
            )
    elif smoke:
        names = ["historical", "perception", "world"]
    else:
        names, scores = choice()
        dump("selection", dict(arms=names, val_nll=scores, rollout_seed=fit_seed))
        log(names, scores)
    code = torch.load(location("motion", "perception", fit_seed), map_location="cpu", weights_only=True)[
        "code"
    ]
    h = Driver(code)
    order = old.index(code)
    if extra:
        from .sensory import net

        heads = {"retina": net(fit_seed), "world": rebuild("motion", "world", fit_seed)}
        for key, x in heads.items():
            x.load_state_dict(
                torch.load(OUT / f"mixed_{key}_{fit_seed}.pt", weights_only=True, map_location="cpu")
            )
            x.eval().requires_grad_(False)
    else:
        heads = {name: rebuild("motion", name, fit_seed) for name in names if name != "historical"}
    last = {}

    def world_hook(mod, inp, out):
        last["world"] = out[0][:, 0].clone()

    def belief_hook(mod, inp, out):
        last["b"] = out[0][:, -2].clone()

    m.denoiser.blocks[-1].register_forward_hook(world_hook)
    m.belief.register_forward_hook(belief_hook)
    table = roots(d)
    for s in range(lane, 48, stride):
        guard()
        if not smoke and all(
            (OUT / f"{stub}{i:03d}.npz").exists() for i in np.argsort(table[:, 1])[4 * s : 4 * s + 4]
        ):
            continue
        tic = time.monotonic()
        prefix = OUT / f"prefix{s:03d}.pt"
        while not prefix.exists():
            if time.monotonic() - tic > 3300:
                raise TimeoutError(prefix)
            time.sleep(8)
        tic = time.monotonic()
        st, take = restore(m, prefix)
        specs = table[take]
        n = len(specs)
        batch = d.gather([(int(e), int(t - 1)) for e, t in specs], 16)
        batch["first"][:, 0] = False
        torch.testing.assert_close(batch["position"][:, :1], st.pos, rtol=0, atol=0)
        assert (st.bank.uid == batch["episode"][:, 0]).all()
        obs = m.perception(batch["frames"][:, :1], batch["fixation"][:, :1])
        torch.testing.assert_close(st.p, obs.p[:, 0], atol=0.0001, rtol=0.0001)
        result = dict(
            ep=specs[:, 0],
            origin=specs[:, 1] - 1,
            before=st.p.half().numpy(),
            light=st.v.half().numpy(),
            code=code[None].expand(n, -1, -1).numpy(),
            truth=np.diff(batch["position"].numpy(), axis=1),
            action=batch["prev_action"][:, 1:].numpy(),
            reward=batch["reward"][:, 1:].numpy(),
        )

        def simulate(share, steps):
            frontier = [(st, names)] if share else [(st, [j]) for j in names]
            trajectories = {j: [] for j in names}
            calls = 0
            for step in range(steps):
                k = step + 1
                seed = 6081210 + 1000000 * int(replica) + 400 * s + 10 * step
                cmd = batch["prev_action"][:, k]
                u = torch.rand(n, generator=R.rng(seed), dtype=torch.float64)
                pending = []
                for parent, group in frontier:
                    q = forecasts(parent, cmd, heads, old, order)
                    partitions = {}
                    for method in group:
                        h.lp = q[method]
                        sampled = h.sample(parent.p, parent.v, cmd, u)[0]
                        partitions.setdefault(tuple(sampled.flatten().tolist()), []).append(method)
                    for motion, children in partitions.items():
                        z = R.branch(parent)
                        h.lp = q[children[0]]
                        o = R.advance(m, E, h, z, batch, k, seed, "sample", z.p, z.v)
                        assert tuple(o["step"].flatten().tolist()) == motion
                        calls += 1
                        z.b = last["b"]
                        z.world = last["world"]
                        assert z.world.shape == st.world.shape
                        row = {
                            **{f: o[f] for f in ("p", "v", "step", "mean", "death", "rew")},
                            "logs": torch.stack([q[v] for v in names], 1),
                        }
                        for method in children:
                            trajectories[method].append(row)
                        pending.append((z, children))
                frontier = pending
            return trajectories, calls

        if smoke:
            # Assert the shared-prefix short cut reproduces every bit of the independent runs.
            short, cost = simulate(True, 3)
            control, Ncalls = simulate(False, 3)
            for tag in names:
                for i in range(3):
                    for key in control[tag][i]:
                        torch.testing.assert_close(short[tag][i][key], control[tag][i][key], atol=0, rtol=0)
            log("identical", cost, Ncalls)
            return
        trajectories, calls = simulate(True, 15)
        for method in names:
            rows = trajectories[method]
            for f in rows[0]:
                result[method + "_" + f] = torch.stack([v[f] for v in rows], dim=1).numpy()
            for key in ("logs", "mean", "death", "rew"):
                np.testing.assert_array_equal(
                    result[method + "_" + key][:, 0], result["historical_" + key][:, 0]
                )
        if not smoke:
            for lane, i in enumerate(take):
                save(f"{stub}{i:03d}", **{k: v[lane : lane + 1] for k, v in result.items()})
        log(s, len(names), calls, round(time.monotonic() - tic, 1), take)
        if smoke:
            return


if __name__ == "__main__":
    part = sys.argv[sys.argv.index("--part") + 1].split("/") if "--part" in sys.argv else ("0", "1")
    run("--smoke" in sys.argv, "--extra" in sys.argv, "--replica" in sys.argv, *map(int, part))
