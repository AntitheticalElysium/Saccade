"""Paired end-to-end optimizer and fixed-weight score tests on common and policy-dependent sensor inputs."""

import inspect
from bench import *
from collections import defaultdict
from saccade import train as T


def build():
    code = inspect.getsource(train)
    code = code.replace("def train(", "def valstep(")
    i = code.index("    ctx.ctrl.prepare(")
    j = code.index("    eye_end =", i)
    section = code[i:j]
    code = code[:i] + "    if ctx.act:\n" + "".join("    " + s for s in section.splitlines(True)) + code[j:]
    code = code.replace("boot = T.bootstrap_rows(m.cfg, 1, step)", "boot=np.zeros(b,bool)")
    code = code.replace("gaze_credit=ctx.ctrl.capture(r)", "gaze_credit=None").replace(
        "        (loss / len(states)).backward()", "        terms.update(ctx.components)"
    )
    i = code.index("        metrics.append(")
    j = code.index("        del ", i)
    code = (
        code[:i]
        + """        metrics.append(torch.stack([terms[k].float() for k in ["g1","peripheral","fine","tsp","reward_forecast_1","cont_forecast","movement"]]))
"""
        + code[j:]
    )
    code = (
        code[: code.index("    if verify:")]
        + """    ctx.ctrl.pending=None
    return torch.stack(metrics).cpu().numpy()
"""
    )
    env = dict(vars(sys.modules["bench"]))
    exec(compile(code, "<held full learner>", "exec"), env)
    return env["valstep"]


def errors(ctx):
    def compute(
        den,
        x0,
        prev_action,
        memory,
        fix,
        episode,
        valid,
        sc,
        bootstrap,
        start,
        levels=None,
        noise=None,
        place=None,
        pos=None,
        hidden=None,
    ):
        assert not bootstrap.any()
        k = sc["k_max"]
        lv = [M.shortcut_levels(episode.shape, k, bootstrap, dev) for _ in range(2)]
        tau = M._parts(tuple(u[0].float() / k for u in lv))
        signal = tuple(
            (1 - M._bcast(t, u)) * torch.randn_like(u) + M._bcast(t, u) * u for t, u in zip(tau, x0)
        )
        code = tuple(M.shortcut_code(a, b, k) for a, b in lv)
        ramp = [0.9 * t + 0.1 for t in tau]
        place.scale = ramp[0]
        pred = den(signal, code, prev_action, memory, fix, episode, valid, place, pos=pos, hidden=hidden)
        if hidden is not None:
            hidden.append(ramp[0])
        vals = [(a.float() - z).square().flatten(2).mean(2) * w for a, z, w in zip(pred, x0, ramp)]
        ctx.components = {"peripheral": vals[0][:, P:].mean(), "fine": vals[1][:, P:].mean()}
        return sum(v * y[0, 0].numel() for v, y in zip(vals, x0)) / sum(y[0, 0].numel() for y in x0)

    return compute


@torch.no_grad()
def check(ctx, valstep):
    ctx.model.eval()
    slope = M.shortcut_loss
    M.shortcut_loss = errors(ctx)
    values = []
    choices = []
    path = RUN / "independent0"
    for act in (False, True):
        ctx.act = act
        partial = []
        looks = []
        for i in range(0, 24, 4):
            ids = [g * 24 + j for j in range(i, i + 4) for g in range(4)]
            prepare(ctx, ids, 4, 512)
            for k, w in enumerate(ids):
                g, j = divmod(w, 24)
                x = fixed_lane(g, j, path, 512)
                x.rgb = np.load(path / f"rgb{g}.npy", mmap_mode="r")[j, :512]
                ctx.xs[k] = x
                ctx.fix[k] = x.a_fix
            steps = []
            for u in range(8):
                torch.manual_seed(431315 + i * 100 + u)
                steps.append(valstep(ctx, 64, u, "ramp"))
            partial.append(np.stack(steps, 1))
            looks.append(ctx.fix.copy())
        values.append(np.concatenate(partial))
        choices.append(np.concatenate(looks))
        print("evaluation", act, np.mean(values[-1], (0, 1)), flush=True)
    M.shortcut_loss = slope
    ctx.model.train()
    return np.stack(values), np.stack(choices)


def run(flags, name):
    start()
    import optimize

    optimize.install(flags)
    ev = build()
    tic = time.monotonic()
    with tempfile.TemporaryDirectory(dir=cache) as d:
        ctx = make(Path(d), 16, NS())
        pre, fx = check(ctx, ev)
        ids = list(np.random.default_rng(443222).permutation(np.arange(28 * 24, 37 * 24))[:16])
        prepare(ctx, ids, 2, 1024)
        for k in range(16):
            torch.manual_seed(355633 + k)
            trial = train(ctx, 64, k, "ramp", False, k == 0)
            if k % 4 == 3:
                print(k, trial["quality"], round(time.monotonic() - tic, 2), flush=True)
        learn = ctx.fix.copy()
        after, gx = check(ctx, ev)
        np.savez_compressed(
            cache / f"{name}.npz", values=np.stack([pre, after]), fix=np.stack([fx, gx]), learn=learn
        )


def grade(a="qa_fused", b="qa_base"):
    x, y = [np.load(cache / f"{nm}.npz") for nm in [a, b]]
    result = {}
    arr = {}
    w = units(24)
    for i, stage in enumerate(["start", "after"]):
        for j, mode in enumerate(["fixed", "active"]):
            key = stage + "_" + mode
            c, d = [r["values"][i, j].mean(1, dtype=float) for r in [x, y]]
            arr[key] = np.stack([c, d])
            result[key] = {}
            for t, nm in enumerate(
                ["g1", "periphery", "glimpse", "tsp", "reward", "continuation", "movement", "joint"]
            ):
                u, v = [z[:, 4] + z[:, 5] if t == 7 else z[:, t] for z in (c, d)]
                if t == 7:
                    val = float((u - v).mean())
                    ci = np.percentile((w @ (u - v)) / 24, [2.5, 97.5])
                else:
                    val = float(u.mean() / v.mean() - 1)
                    ci = np.percentile((w @ u) / (w @ v) - 1, [2.5, 97.5])
                result[key][nm] = dict(candidate=u.mean(), ref=v.mean(), relative_except_joint=val, ci=ci)
            result[key]["changed"] = float((x["fix"][i, j] != y["fix"][i, j]).any(-1).mean())
            print(
                key,
                result[key]["changed"],
                *[
                    round(result[key][t]["relative_except_joint"], 6)
                    for t in ["g1", "periphery", "glimpse", "joint"]
                ],
            )
    result["training_different"] = float((x["learn"] != y["learn"]).any(-1).mean())
    save(a + "_comparisons", result)
    np.savez_compressed(here / f"{a}_comparison.npz", **arr)


if __name__ == "__main__":
    if sys.argv[1] == "grade":
        grade(*sys.argv[2:])
    else:
        run(*sys.argv[1:])
