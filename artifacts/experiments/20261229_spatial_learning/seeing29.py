"""A replay from real, externally commanded images. The released eye follows its own state."""

from base29 import torch, np, M, TR, SP, live, CK, HERE, G, SHA, save, RUN, GPU, sha
from core29 import DEV, block, P, section, Arm
import core29 as C
from sharing29 import check
from pathlib import Path
import read29 as R
import evaluate29 as E
import sys, time, json, gc


def loaded(model):
    ck = torch.load(CK, map_location="cpu", mmap=True, weights_only=False)
    state = ck["fixation_controller"]
    assert state["served_version"] == 6021
    e = live.Eye(model, model.cfg, state)
    assert float(e.all.mixture) == 1.0
    return e


@torch.no_grad()
def look(net, head, data, eye, seed):
    x, obs, _ = data
    b, n = obs["pose"].shape[:2]
    injection = head.encode(obs, 0)[-1]

    def add(module, inputs, y):
        if inputs[-1] == 0:
            return torch.stack([y[:, ::2] + injection[:, t : t + 1].to(y.dtype), y[:, 1::2]], 2).flatten(1, 2)
        return y

    hook = net.belief.recollection.register_forward_hook(add)
    dev = injection.device
    noise = torch.Generator(device=dev).manual_seed(seed * 1000003)
    gaze = torch.Generator(device=dev).manual_seed(seed * 1000003 + 2)
    den = net.denoiser
    memory, hold, prior, rec, _ = C.zeros(b, n, net, dev)
    predicted = prior[:, -1:]
    tau = net.cfg["shortcut"]["context_signal"] / den.k_max
    chosen, uniform_draw, depart = [], [], []
    try:
        with TR.autocast(dev, net.cfg):
            for t in range(n):
                if t % 64 == 0:
                    check()
                t0 = t + P
                c = section(x, t0, t0 + 1)
                previous = c["prev_action"]
                origin = c["position"]
                came = net.outcome.surprise(predicted, c["reward"], c["terminated"])
                if t:
                    den.place.settle(memory, section(x, t0 - 1, t0 + 1), 1, came[:, 0])
                if t % 64 == 0:
                    hold = (*hold[:-1], net.belief.recollection.past(memory))
                frames = c["frames"]
                p, v = net.perception.periphery(frames)
                before, after = net.record.scan(p, c["first"], rec)
                z = M.context_noise(
                    (p.float(), torch.zeros((b, 1, M.G, den.inp[1].in_features), device=dev), v.float()),
                    tau,
                    noise,
                )
                u = torch.rand((b, 1), dtype=torch.float64, device=dev, generator=gaze)
                rand = eye.all.centres[(u * len(eye.all.centres)).long()]
                fix = (
                    rand
                    if t == 0
                    else eye(
                        z[0].to(p.dtype),
                        z[2].to(p.dtype),
                        before.to(p.dtype),
                        previous,
                        net.belief.memory(predicted),
                        u,
                        origin,
                    )
                )
                chosen.append(fix)
                uniform_draw.append(rand)
                depart.append(predicted)
                sharp = net.perception.sharp(M.crop(frames[:, 0], fix[:, 0]))[:, None]
                item = M.Percept(p, sharp, v, fix)
                inputs = net.belief.tokens(
                    net.belief.percept_embed(item, after),
                    *(c[name] for name in ("reward", "terminated", "action", "felt")),
                )
                y, hold = net.belief(inputs, hold, backend="contiguous" if GPU else None)
                state = y[:, :1].float()
                den.place.run(memory, item, {**c, "fixation": fix}, 0, state, came, reads=False)
                memory.t += 1
                rec = after[:, -1]
                predicted = y[:, 1:].float()
    finally:
        hook.remove()
    return torch.cat(chosen, 1), torch.cat(uniform_draw, 1), torch.cat(depart, 1)


@torch.no_grad()
def preflight():
    if GPU:
        TR.pin_kernels()
    net, cfg, ck = C.constants(37)
    del ck
    e = loaded(net)
    arm = Arm("joint")
    h = C.frame29.Estimate("active", 1.0).to(DEV).requires_grad_(False)

    def drive(tape):
        return look(net, h, tape, e, 912)

    n = 89
    source = block([(10, 0, "good", 28439)], total=n)
    y, _, z = drive(source)
    out = {}
    if not GPU:
        sys.path.insert(0, str(G))
        import terminal as T

        rec = T.History(net, cfg, e, n, 912)
        original = C.section(source[0], P, n + P)
        with T.S.active():
            other = []
            prior = []
            for t in range(n):
                prior.append(rec.foreseen)
                other.append(rec.advance(*T.get(original, t))[0])
        out["matched_previous"] = int((torch.stack(other, 1) == y).all(-1).sum())
        out["previous_gap"] = float((torch.cat(prior, 1) - z).abs().max())
        assert out["matched_previous"] == n and out["previous_gap"] < 1e-6, out
    torch.nn.init.normal_(h.listen.weight, std=0.015)
    active, _, before = drive(source)
    source[0]["fixation"][:, P:] = active
    real = R.replay(net, h, arm, source, torch.tensor([[65, 85]]))
    out["actual_vs_chunk"] = float((real[2]["prior"].float() - before).norm() / before.norm())
    assert out["actual_vs_chunk"] < (0.035 if GPU else 1e-4), out
    source[1]["pairs"][:, 53:] *= -7
    source[0]["frames"][:, P + 53 :] = 0
    early, _, next_case = drive(source)
    assert torch.equal(early[:, :53], active[:, :53]) and torch.equal(before[:, :54], next_case[:, :54])
    out["future_error"] = float((before[:, :54] - next_case[:, :54]).abs().max())
    out["later"] = float((before[:, 54:] - next_case[:, 54:]).abs().max())
    assert out["later"] > 0.001
    save("look_check_" + DEV.type, out)
    print(out)


@torch.no_grad()
def run(config, who, modes):
    if GPU:
        TR.pin_kernels()
    net, h, arm, digest = E.opened(config, who)
    e = loaded(net)
    output = RUN / f"eye-{Path(config).stem}-{who}"
    output.mkdir(exist_ok=True)
    pair = [[1, 5, 9], [13, 18, 22]]
    todo = [[(g, j) for j in row] for g in range(2, 6) for row in pair]
    for mode in modes:
        sig = json.dumps(
            dict(source=sha(__file__), state=digest, reader=E.source(), sensor=mode), sort_keys=True
        )
        start = time.monotonic()
        for batch in todo:
            check()
            paths = [output / f"{mode}-{g}-{j}.npz" for g, j in batch]
            if all(f.exists() for f in paths):
                for f in paths:
                    with np.load(f) as saved:
                        assert str(saved["source"]) == sig
                continue
            records = [(g, j, mode, 28439) for g, j in batch]
            tape = block(records)
            focus, uniform, prior = look(net, h, tape, e, 1024 + batch[0][0] * 24 + batch[0][1])
            tape[0]["fixation"][:, P:] = focus
            sites, labels, _ = map(np.stack, zip(*[E.panel(g, j) for g, j in batch]))
            history = R.replay(
                net,
                h,
                arm,
                tape,
                torch.tensor(sites),
                mode="file" if who == "parent" else "full",
                seed=61421 + batch[0][0],
            )
            delta = (history[2]["prior"].float() - prior).flatten(1).norm(dim=-1) / prior.flatten(1).norm(
                dim=-1
            )
            assert delta.max() < (0.05 if GPU else 1.0e-4), delta
            names = ["file", "off"] if who == "parent" else ["full", "weight", "file", "off"]
            variants = R.answers(h, arm, tape, history, names)
            pred = R.predict(net, arm, tape, history, variants, repeat=4, seed=61422 + batch[0][0], chunk=24)
            for k, path in enumerate(paths):
                with path.with_suffix(".part").open("wb") as f:
                    np.savez(
                        f,
                        source=sig,
                        order=names,
                        focus=focus[k].cpu().numpy(),
                        other=uniform[k].cpu().numpy(),
                        discrepancy=float(delta[k]),
                        times=sites[k],
                        labels=labels[k],
                        scores=torch.stack([pred[n][k] for n in names]).cpu().numpy(),
                    )
                path.with_suffix(".part").replace(path)
            del tape, history, variants
            gc.collect()
            print(who, mode, batch[0], round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        preflight()
    else:
        run(sys.argv[1], sys.argv[2], sys.argv[3].split(","))
