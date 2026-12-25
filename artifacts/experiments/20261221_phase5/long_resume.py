"""Replay the actual fixed-profile arm from the pre-switch save to the last periodic checkpoint."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit import *
from importlib import import_module

locked = import_module("artifacts.experiments.20261221_phase5.replay")
from preflight import same


def main():
    setup()
    profile = locked.fix()
    base = RUN / "steady"
    assert json.loads((base / "tuning.json").read_text()) == profile
    m, opt, states, start = restore(base / "switch.pt", 4)
    assert start == 332 and len(states) == 1 and states[0].db.t == 512
    before_deaths = int(states[0].db.rows["terminal"].sum())
    end = torch.load(base / "progress.pt", map_location="cpu", weights_only=False, mmap=True)
    logs = [json.loads(v) for v in (base / "trace.jsonl").read_text().splitlines()]
    assert end["k"] == 384
    seq = plan()
    observed = 0
    tic = time.monotonic()
    for k in range(start, end["k"]):
        i, ids, t, l = seq[k]
        if k == start or t == 0:
            groups = [[lane(*divmod(j, 24), n=768)] for j in ids]
        if t == 0:
            states = [newstate(m, ids)]
        if len(states) == 1:
            states = partition(states[0])
        assert all(z.db.t == t for z in states) and l == 256
        schedule(opt, k, len(seq))
        for g in opt.param_groups:
            g["lr"] *= 0.25
        test = update(m, opt, states, groups, l, k, k % 10 == 0 or k == 332)
        for key in ["losses", "grad", "branches"]:
            same(test[key], logs[k][key], str(k + 1) + "/" + key)
        observed += sum(int(g[0].z["done"][t : t + l].sum()) for g in groups)
        if k % 5 == 0 or k == start:
            print("replay", k + 1, observed, round(time.monotonic() - tic, 2), flush=True)
    same(m.state_dict(), end["m"])
    same(opt.state_dict(), end["opt"])
    for a, b in zip(states, end["states"]):
        same(a.db.rows, b["rows"])
        same(a.db.ids, b["ids"])
        same(a.db.t, b["t"])
        same(a.carry, b["carry"])
        same(a.cache, b["cache"])
        same(a.record, b["record"])
    same(torch.get_rng_state(), end["cpu"])
    same(torch.cuda.get_rng_state(), end["cuda"])
    out = dict(
        updates=[start + 1, end["k"]],
        n=end["k"] - start,
        first_saved_deaths=before_deaths,
        replayed_deaths=observed,
        frames=(end["k"] - start) * 4 * 256,
        bitwise=True,
        end=locked.take(m, opt, states),
    )
    print(out)
    (ROOT / "long_resume.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
