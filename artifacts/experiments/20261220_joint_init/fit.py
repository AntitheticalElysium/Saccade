"""Sequential, equal-exposure integrated continuation. Recovery at boundaries between independent worlds."""

from pilot import prepare, update, clock
from access import SEED, RUN, ROOT, Agent, Bank, torch, T, np, json, S, gpu_check
import time, sys, gc

B = 8
STEPS = 16
SCHEDULE = np.random.default_rng(922035).permutation(np.arange(504, 576)).reshape(-1, B)


def serialize(path, x):
    p = path.with_suffix(".tmp")
    p.write_text(json.dumps(x, indent=1, allow_nan=False) + "\n")
    p.replace(path)


def params(a):
    return {
        name: torch.cat([u.detach().flatten().float().cpu() for u in model.parameters()])
        for name, model in [
            ("write", a.family.write),
            ("physical", a.family.ask.physical),
            ("eye", a.family.ask.eye),
            ("belief", a.family.ask.belief),
            ("read_b", a.m.belief.read),
            ("read_eye", a.eye.read),
            ("place", a.h),
        ]
    }


def fit(name):
    prepare()
    agent = Agent(name)
    init = params(agent)
    resume = RUN / f"fit_{name}.pt"
    log = []
    first = 0
    if resume.exists():
        ck = torch.load(resume, weights_only=False, map_location="cuda")
        assert ck["arm"] == name
        agent.restore(ck)
        log = ck["log"]
        first = ck["next"]
        assert len(log) == first * STEPS
        del ck
    tic = clock()
    for group, ws in enumerate(SCHEDULE):
        if group < first:
            continue
        gpu_check()
        b = Bank(agent, list(map(int, ws)))
        for i in range(STEPS):
            step = group * STEPS + i
            d = update(b, i * S, step, SEED + step * 5000, 4)
            assert d["replay_max"] < 0.1
            log.append(d)
            if i % 4 == 3 or i == 0:
                print(
                    name,
                    group,
                    i,
                    round(clock() - tic, 1),
                    {
                        k: round(v, 5)
                        for k, v in d.items()
                        if k in ["seconds", "world", "eye", "peak", "g1", "older", "replay_max", "eye_loss"]
                    },
                    flush=True,
                )
        np.save(RUN / f"{name}_{group}_looks.npy", b.fix.detach().cpu().numpy())
        del b
        state = agent.snapshot()
        state.update(next=group + 1, log=log)
        T.atomic_checkpoint(state, resume)
        if group in (0, 3):
            T.atomic_checkpoint(state, RUN / f"{name}_{group}.pt")
        now = params(agent)
        dist = {k: float((v - init[k]).norm() / init[k].norm()) for k, v in now.items()}
        spec = {
            k: float(torch.nn.functional.cosine_similarity(now[k], now["write"], 0))
            for k in ["eye", "belief", "physical"]
        }
        serialize(
            ROOT / f"fit_{name}.json",
            dict(arm=name, order=SCHEDULE.tolist(), updates=log, drift=dist, overlap=spec),
        )
        del state
    print("done", name, len(log), flush=True)


if __name__ == "__main__":
    for k in sys.argv[1:]:
        fit(k)
        gc.collect()
        torch.cuda.empty_cache()
