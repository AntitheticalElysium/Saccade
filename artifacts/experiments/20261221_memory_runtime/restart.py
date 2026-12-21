"""Cross-process 64→256 check including active eye and bounded projection storage. Test only."""

from bench import *
import optimize, memory_pages

R = import_module("artifacts.experiments.20261221_phase5.replay")
hashit = R.fingerprint
flags = "scan+pack+eye+all+nofill+norm+inject+poly+compact+mirror"
path = cache / "restart.pt"


def package(ctx, choice):
    torch.cuda.synchronize()

    def data(st):
        n = st.db.t
        slots = {k: (v[:, :, :n] if k == "sensory" else v[:, :n]).clone() for k, v in st.db.rows.items()}
        return dict(
            t=n,
            cap=st.db.cap,
            ids=st.db.ids,
            history=st.db.archive,
            slots=slots,
            totals=st.totals,
            cache=st.cache,
            record=st.record,
            carry=st.carry,
        )

    return dict(
        version=1,
        flags=flags,
        mamba=choice,
        model=ctx.model.state_dict(),
        opt=ctx.opt.state_dict(),
        parts=[data(st) for st in ctx.parts],
        fix=ctx.fix.copy(),
        eye=ctx.ctrl.state(),
        trace=ctx.ctrl.trace.read_bytes(),
        log=ctx.ctrl.log.read_bytes(),
        rng=(torch.get_rng_state(), torch.cuda.get_rng_state(), np.random.get_state(), random.getstate()),
    )


def reblock(ctx, parts):
    new = []
    for group in parts:
        b = len(group["ids"])
        for sl in [slice(i, i + 2) for i in range(0, b, 2)]:
            ids = group["ids"][sl]
            st = newstate(ctx.model, ids)
            st.rows = np.arange(len(new) * 2, (len(new) + 1) * 2)
            db = st.db
            db.cap = group["cap"]
            memory_pages.initial(db, None)
            db.t = n = group["t"]
            db.archive = [{k: x[sl].clone() for k, x in z.items()} for z in group["history"]]
            for k, v in group["slots"].items():
                if k == "sensory":
                    db.rows[k][:, :, :n].copy_(v[:, sl])
                else:
                    db.rows[k][:, :n].copy_(v[sl])
            st.totals = tuple(q[sl].to(dev).clone() for q in group["totals"])
            st.cache = group["cache"][sl].to(dev).clone()
            st.record = group["record"][sl].to(dev).clone()
            st.carry = tuple(
                M.Mamba3Carry(*(getattr(y, f.name)[sl].to(dev).clone() for f in fields(y)))
                for y in group["carry"]
            )
            new.append(st)
    ctx.parts = new


def fingerprint(ctx, profile):
    state = package(ctx, profile)

    def full(v):
        # repr(array) can omit middle elements. Include all bytes even for a long gaze tape.
        if isinstance(v, np.ndarray):
            assert not v.dtype.hasobject
            return v.dtype.str, v.shape, v.tobytes()
        if isinstance(v, dict):
            return {k: full(x) for k, x in v.items()}
        if isinstance(v, (tuple, list)):
            return tuple(full(x) for x in v)
        if hasattr(v, "__dataclass_fields__"):
            return full(vars(v))
        return v

    return {k: hashit(full(v)) for k, v in state.items()}


def run(test):
    choice = start()
    optimize.install(flags)
    with tempfile.TemporaryDirectory(dir=cache) as wd:
        ctx = make(Path(wd), 16, NS())
        ids = list(np.random.default_rng(781206).permutation(np.arange(28 * 24, 37 * 24))[:16])
        prepare(ctx, ids, 2, 768)
        if test == "save":
            for i in range(4):
                print("seed", i, train(ctx, 64, i, "ramp")["grad"], flush=True)
            st = package(ctx, choice)
            torch.save(st, path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
        else:
            st = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
            assert st["mamba"] == choice and st["flags"] == flags
            ctx.model.load_state_dict(st["model"])
            ctx.opt.load_state_dict(st["opt"])
            ctx.ctrl.log.write_bytes(st["log"])
            ctx.ctrl.trace.write_bytes(st["trace"])
            ctx.ctrl.load_state(st["eye"])
            ctx.fix = st["fix"].copy()
            cpu, cuda, npstate, py = st["rng"]
            torch.set_rng_state(cpu)
            torch.cuda.set_rng_state(cuda)
            np.random.set_state(npstate)
            random.setstate(py)
        reblock(ctx, st["parts"])
        del st
        torch.cuda.empty_cache()
        results = {
            "before": fingerprint(ctx, choice),
            "profile": choice,
            "observations": 8192,
            "history_deaths": sum(int(x.z["done"][:256].sum()) for x in ctx.xs),
            "later_deaths": sum(int(x.z["done"][256:768].sum()) for x in ctx.xs),
            "measurements": [],
        }
        for i in [4, 5]:
            rec = train(ctx, 256, i, "ramp")
            results["measurements"].append(
                {k: rec[k] for k in ["step", "labels", "grad", "quality", "fix_hash"]}
            )
            print("observed", i, rec["grad"], flush=True)
        results["after"] = fingerprint(ctx, choice)
        save("resume_" + test, results)
        if test == "replay":
            saved = json.load(open(here / "resume_save.json"))
            for stage in ("before", "after"):
                print(stage, [k for k in results[stage] if results[stage][k] != saved[stage][k]], flush=True)
            assert json.loads((here / "resume_replay.json").read_text()) == saved


if __name__ == "__main__":
    run(sys.argv[1])
