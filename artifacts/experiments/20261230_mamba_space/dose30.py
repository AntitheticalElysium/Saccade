"""Single-pass control for the isolated six mixers. No image objective or oracle receives the comparison."""

from base30 import torch, np, B, M, T, C, TR, GPU, save, HERE, RUN, check, sha
import channel30 as A
import scan_review as S
import json, time, sys, gc


def cases():
    spec = json.loads((HERE / "restart.json").read_text())["spec"]
    rows = T.ordering(spec)
    given = json.loads((RUN / "restart-warm" / "recipe.json").read_text())["order"]
    assert json.loads(json.dumps(rows)) == given
    ids = [[(g, j, m) for g, j, m, _ in r] for r in rows]
    assert A.order(120) == ids
    return ids


def stream(model, obs, start, previous):
    net = model.stack
    length = obs["pose"].shape[0]
    inp = model.head.encode(obs, start)
    token = model.signal(obs, inp, "normal")
    if previous is None:
        held = [m.initial(length, C.DEV) for m in net.m]
        old = B.initial(length, C.DEV, 0)
    else:
        held, old = previous
    states = []
    with torch.autocast(token.device.type, dtype=torch.bfloat16, enabled=GPU):
        x = token.bfloat16() if GPU else token
        for layer, norm, c in zip(net.m, net.n, held):
            delta, carry = layer(norm(x), c, backend="contiguous" if GPU else None)
            states.append(
                M.Mamba3Carry(
                    *(v.detach() for v in (carry.angle, carry.ssm, carry.k, carry.v))
                )
            )
            x = x + delta
        hidden = net.last(x).float()
    estimate = model.head.predict(old, obs, inp, hidden)
    return estimate, (states, estimate.after())


def proof():
    ex, _ = A.collect(cases()[0][:2], 192)
    q = A.Candidate("pooled", 1381).to(C.DEV)
    torch.nn.init.normal_(q.head.express.weight, std=0.01)
    with torch.no_grad():
        ref = q(ex).prior()

        def steps(d):
            prev = None
            answers = []
            for k in range(0, 192, 64):
                ans, prev = stream(q, C.section(d, k, k + 64), k, prev)
                answers.append(ans.prior())
            return torch.cat(answers, 1)

        out = steps(ex)
        error = float((ref - out).norm() / ref.norm())
        inside = q.head.listen.weight.detach().clone()
        q.head.listen.weight.zero_()
        zero = steps(ex)
        q.head.listen.weight.copy_(inside)
        assert zero.abs().max() == 0
        control = {k: v.clone() for k, v in ex.items()}
        control["pairs"][:, 101:] = 0
        control["body"][:, 101:] = 0
        test = steps(control)
        assert (
            torch.equal(out[:, :102], test[:, :102])
            and float((out[:, 102:] - test[:, 102:]).abs().max()) > 0
        )
        assert error < 0.02
    item = dict(held_gap=error, source=sha(__file__), model=A.stamp(), stable=bool(GPU))
    print(item, flush=True)
    save("dose_check" + ("" if GPU else "_cpu"), item)


def fit(seed):
    p = json.loads((HERE / "dose_check.json").read_text())
    assert p["source"] == sha(__file__) and p["model"] == A.stamp() and p["stable"]
    spec = json.loads((HERE / "restart.json").read_text())
    cfg = A.D.read_ck()["cfg"]["optimizer"]
    agent = A.Candidate("pooled", seed).to(C.DEV)
    name = f"dose_full_{seed}"
    stack = list(agent.stack.parameters())
    regular = {
        id(m.weight)
        for m in agent.stack.modules()
        if isinstance(m, (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d))
    }
    groups = [
        dict(
            params=[p for p in stack if (id(p) in regular) == a],
            weight_decay=cfg["weight_decay"] if a else 0.0,
        )
        for a in (True, False)
    ]
    extra = [
        *agent.head.parameters(),
        *agent.value.parameters(),
        *agent.inject.parameters(),
    ]
    groups.append(dict(params=extra, lr=0.001, weight_decay=0.001))
    opt = torch.optim.AdamW(
        groups, lr=cfg["lr"], betas=tuple(cfg["betas"]), eps=cfg["eps"]
    )
    trial = 0
    rows = []
    tic = time.monotonic()
    for j, group in enumerate(cases()):
        old = None
        data, target = A.collect(group)
        for t in range(0, 960, 64):
            check()
            trial += 1
            for a in opt.param_groups[:2]:
                a["lr"] = cfg["lr"] * min(1.0, trial / spec["base"]["ramp"])
            u, old = stream(agent, C.section(data, t, t + 64), t, old)
            geo = B.movement(u, data["pose"][:, : t + 64], target[:, : t + 64])[0]
            (geo * spec["base"]["scale"]).backward()
            n = [
                torch.nn.utils.clip_grad_norm_(part, 1.0, error_if_nonfinite=True)
                for part in [extra, stack]
            ]
            opt.step()
            opt.zero_grad(set_to_none=True)
            rows.append(torch.stack([geo.detach(), *n]).cpu().tolist())
        if j % 20 == 19:
            print(
                seed,
                trial,
                round(time.monotonic() - tic, 1),
                np.array(rows[-300:]).mean(0),
                flush=True,
            )
    assert trial == 1800 and np.isfinite(rows).all()
    path = RUN / f"scan_{name}.pt"
    torch.save(dict(key=name, weights=agent.state_dict(), settings=spec), path)
    save(
        f"scan_train_{name}",
        dict(
            source=sha(A.__file__),
            dose=sha(__file__),
            seed=seed,
            updates=trial,
            settings=spec,
            receipt=sha(path),
            averages=[np.mean(rows[j : j + 300], 0) for j in range(0, 1800, 300)],
        ),
    )
    return agent.eval()


def read():
    output = {}
    for seed in A.SEEDS:
        d = json.loads((HERE / f"scan_train_dose_full_{seed}.json").read_text())
        assert d["dose"] == sha(__file__)
        p, r = {}, {}
        for m in A.SENSORS:
            p[m] = S.read("dose", "full", seed, m)
            with np.load(RUN / f"rule-original-{seed}-{m}.npz") as v:
                reference = v["lag256"]
                assert np.max(abs(p[m]["raw:err256"] - v["raw256"])) < 0.0001
            r[m] = {"full:err256": reference}
        out = output[str(seed)] = S.judgment(p, r)
        print(
            seed,
            [
                (m, out[m]["position"]["left"], out[m]["placement"]["left"])
                for m in A.SENSORS
            ],
            flush=True,
        )
    save("dose_results", output)


if __name__ == "__main__":
    if GPU:
        TR.pin_kernels()
    if sys.argv[1] == "test":
        proof()
    elif sys.argv[1] == "read":
        read()
    else:
        assert GPU
        torch.use_deterministic_algorithms(True)
        import stable

        for seed in A.SEEDS:
            with stable.use():
                model = fit(seed)
            A.testmodel(model, f"dose_full_{seed}")
            del model
            gc.collect()
        read()
