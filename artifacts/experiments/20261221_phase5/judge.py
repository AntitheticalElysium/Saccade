"""Paired evaluation at final weights. The intervention label never enters a model input."""

from panels import *

sys.path.insert(0, str(ROOT))
from fit import plan, schedule
from preflight import same


def unchanged(m, prior=False):
    if prior:
        # Precisely bypass the association in the original unprivileged parent.
        nn.init.zeros_(m.assoc.read[-1].weight)
        nn.init.zeros_(m.assoc.read[-1].bias)
        ck = torch.load(
            ROOT.parent / "20261218_memory_in_belief/run/final_1800.pt",
            map_location="cpu",
            mmap=True,
            weights_only=False,
        )
        m.visual.load_state_dict(ck["world_reader"])
    return m


@torch.no_grad()
def view(m, arm, quick=False):
    read = judge.load_reader(judge.READER, encode.CK, dev)
    caseset = dict(np.load(ROOT / "cases.npz"))
    start = time.monotonic()
    dest = RUN / arm
    dest.mkdir(exist_ok=True)
    folders = dest / ("quick" if quick else "visual")
    folders.mkdir(exist_ok=True)
    for w in [273, 216] if quick else range(216, 312):
        path = folders / f"{w}.npz"
        if path.exists() and not quick:
            continue
        guard()
        j, l = divmod(w, 24)
        x = lane(j, l, HIST)
        begin = time.monotonic()
        o = history(m, [x], visual=arm != "belief", L=256)
        assert o.valid.sum() == 5000
        assert o.db.t == x.n and not bool(o.bp[0, gpu(x.z["first"])].abs().max())
        stamp = time.monotonic()
        present = (
            ["on", "deny", "wrong"]
            if arm in ("joint", "space", "steady")
            else ["on", "deny"]
            if arm != "belief"
            else ["deny"]
        )
        ans = sample(m, x, o, caseset, read, present)
        if arm == "belief":
            ans["on"] = ans["deny"]
        score = time.monotonic()
        ans["guard"] = safety(m, x, o, "deny" if arm == "belief" else "on")
        # A separate matched control for the cost of putting belief access before a visual prediction.
        if arm == "joint":
            z = history(m, [x], "deny", visual=False, L=256)
            original = o.bp
            o.bp = z.bp
            ans["guard_nomamba"] = safety(m, x, o, "on")
            o.bp = original
            del z, original
        assert all(np.isfinite(v).all() for v in ans.values())
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **ans)
        tmp.replace(path)
        del o, x, ans
        end = time.monotonic()
        if quick or w % 4 == 0:
            print(
                "visual",
                arm,
                w,
                *[
                    round(v, 2)
                    for v in (
                        stamp - begin,
                        score - stamp,
                        end - score,
                        end - start,
                        torch.cuda.max_memory_allocated() / 2**30,
                    )
                ],
                flush=True,
            )


def resume_test(arm="joint"):
    folder = RUN / arm
    m, opt, states, k = restore(folder / "switch.pt", 4)
    assert k == 332
    i, ids, t, L = plan()[k]
    assert L == 256 and t == 512
    states = __import__("fit").partition(states[0])
    lanes = [[lane(*divmod(j, 24), n=768)] for j in ids]
    schedule(opt, k, 411)
    a = update(m, opt, states, lanes, L, k, True)
    prev = [json.loads(s) for s in (folder / "trace.jsonl").read_text().splitlines()][k]
    diffs = {s: abs(a["losses"][s] - prev["losses"][s]) for s in a["losses"]}
    out = dict(
        update=k + 1,
        diff=diffs,
        grad=abs(prev["grad"] - a["grad"]),
        branches={n: abs(a["branches"][n] - v) for n, v in prev["branches"].items()},
    )
    print("new process", out, flush=True)
    (ROOT / "relaunch.json").write_text(json.dumps(out, indent=1) + "\n")
    assert max(diffs.values()) == 0 and out["grad"] == 0


def main():
    setup()
    if any(t.startswith("visual:") for t in sys.argv[1:]):
        from importlib import import_module

        import_module("artifacts.experiments.20261221_phase5.replay").fix()
    tasks = sys.argv[1:]
    for task in tasks:
        if task == "resume":
            resume_test()
            gc.collect()
            torch.cuda.empty_cache()
            continue
        mode, arm = task.split(":")
        m = unchanged(getarm(arm), arm == "parent")
        if mode in ("quick", "forecast"):
            forecast(m, arm, mode == "quick")
        if mode in ("quick", "visual"):
            view(m, arm, mode == "quick")
        del m
        gc.collect()
        torch.cuda.empty_cache()
    print("evaluation complete", flush=True)


if __name__ == "__main__":
    main()
