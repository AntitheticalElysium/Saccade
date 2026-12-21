"""Isolate the cross-process tuning effect on a TRAIN checkpoint. These updates are always discarded."""

from joint import *

sys.path.insert(0, str(ROOT))
from fit import partition, plan, schedule
from preflight import same
from importlib import import_module
from collections import OrderedDict
import hashlib
from triton.runtime.autotuner import Autotuner


def tuners():
    for key in ["angle_dt", "mamba3_siso_fwd", "mamba3_siso_bwd"]:
        mod = import_module("mamba_ssm.ops.triton.mamba3." + key)
        for k, obj in vars(mod).items():
            if isinstance(obj, Autotuner):
                yield k, obj


def fix(fwd=4, angle=4, backward=4):
    selected = {}
    for k, a in tuners():
        if not hasattr(a, "_p5_original"):
            a._p5_original = list(a.configs)
        w = angle if k == "angle_dt_fwd_kernel" else fwd if k == "mamba3_siso_fwd_kernel" else backward
        candidates = [
            c
            for c in a._p5_original
            if c.num_warps == w and c.num_stages == 2 and getattr(c, "maxnreg", None) is None
        ]
        cfg = candidates[0]
        a.configs = [cfg]
        a.cache.clear()
        selected[k] = cfg.all_kwargs()
    assert len(selected) == 7
    return selected


def fingerprint(t):
    h = hashlib.sha256()

    def add(v):
        if torch.is_tensor(v):
            h.update(v.detach().reshape(-1).contiguous().view(torch.uint8).cpu().numpy().tobytes())
        elif isinstance(v, dict):
            for k, x in v.items():
                h.update(str(k).encode())
                add(x)
        elif isinstance(v, (tuple, list)):
            for x in v:
                add(x)
        elif hasattr(v, "__dataclass_fields__"):
            add(vars(v))
        else:
            h.update(repr(v).encode())

    add(t)
    return h.hexdigest()


def take(m, opt, states):
    return dict(
        m=fingerprint(m.state_dict()),
        opt=fingerprint(opt.state_dict()),
        carry=fingerprint([st.carry for st in states]),
        record=fingerprint([st.record for st in states]),
        cache=fingerprint([st.cache for st in states]),
        store=fingerprint([st.db.rows for st in states]),
        rng=fingerprint((torch.cuda.get_rng_state(), torch.get_rng_state())),
    )


def next_step(m, opt, states, k):
    _, ids, t, L = plan()[k]
    lanes = [lane(*divmod(i, 24), n=768) for i in ids]
    if L == 256:
        if len(states) == 1:
            states = partition(states[0])
        rows = [[x] for x in lanes]
    else:
        rows = [lanes]
    schedule(opt, k, 411)
    u = update(m, opt, states, rows, L, k, True)
    return u, states


def run(mode):
    setup()
    conf = fix()
    path = RUN / "joint" / "switch.pt"
    target = RUN / "locked_switch.pt"
    k2 = 332
    folder = RUN / "joint"
    logged = [json.loads(x) for x in (folder / "trace.jsonl").read_text().splitlines()]
    if mode == "origin":
        # Rehearse the last eight short steps on their actual enrollment starting from the switch weights.
        # This exercise only measures serialization. No rehearsal is scored as a fitted arm.
        m, opt, _, _ = restore(path, 4)
        ids = plan()[k2][1]
        states = [newstate(m, ids)]
        for k in range(324, k2):
            row, states = next_step(m, opt, states, k)
        assert states[0].db.t == 512 and int(states[0].db.rows["terminal"].sum()) > 0
        save(target, m, opt, states, k2)
    elif mode == "restart":
        m, opt, states, k = restore(target, 4)
        assert k == k2
    elif mode in ("warps", "cross"):
        tests = []
        for fw, ang in (
            [(4, 4), (2, 4), (8, 4), (4, 2), (4, 8)] if mode == "warps" else [(2, 2), (2, 8), (8, 2), (8, 8)]
        ):
            fix(fw, ang)
            m, opt, states, k = restore(path, 4)
            start = take(m, opt, states)
            u, states = next_step(m, opt, states, k)
            end = take(m, opt, states)
            truth = logged[k]
            result = dict(
                fwd=fw,
                angle=ang,
                begin=start,
                end=end,
                grad=float(u["grad"]),
                loss=u["losses"],
                loss_max_error=max(abs(v - truth["losses"][key]) for key, v in u["losses"].items()),
                grad_error=abs(u["grad"] - truth["grad"]),
            )
            tests.append(result)
            print(mode, fw, ang, result["loss_max_error"], result["grad_error"], flush=True)
            del m, opt, states
            gc.collect()
        assert all(x["begin"] == tests[0]["begin"] for x in tests)
        (ROOT / ("kernels.json" if mode == "warps" else "crossed_kernels.json")).write_text(
            json.dumps(tests, indent=1) + "\n"
        )
        return
    else:
        raise ValueError(mode)
    before = take(m, opt, states)
    u, states = next_step(m, opt, states, k2)
    report = dict(choice=conf, stored=before, updated=take(m, opt, states), result=u)
    (ROOT / f"{mode}.json").write_text(json.dumps(report, indent=1) + "\n")
    if mode == "restart":
        one = json.loads((ROOT / "origin.json").read_text())
        two = json.loads((ROOT / "restart.json").read_text())
        same(one, two)
    print("passed", mode, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
