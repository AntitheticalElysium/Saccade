"""Where does the current instruction change the motor? See HANDOFF.md."""

import argparse, time, json
from context import M, MO, TR, HERE, REVIEW, torch, D, E, F, np, frozen
from course import Offers, autocast
from evaluate import networks
from stream import CONFIG
import labels as L
from choose import choose

dev = torch.device("cuda")


def soften(c):
    n = c.shape[-1]
    cells = c.view(-1, 3, 7, 3, 7, n).permute(0, 1, 3, 5, 2, 4).reshape(-1, n, 7, 7).float()
    down = F.adaptive_avg_pool2d(cells, 3).round()
    z = F.interpolate(down, size=(7, 7), mode="bilinear", align_corners=False)
    return z.view(-1, 3, 3, n, 7, 7).permute(0, 1, 4, 2, 5, 3).reshape_as(c).round().to(c.dtype)


def condition(m, cfg, env, scene, q, ep, mo, exchange=False):
    family, t, *goals = q
    obs, st, states, rec = env
    assert obs["goal"][t] == goals[0]
    facts = TR.WA.facts()[ep.key]
    cue = facts["colours"][goals].to(dev)
    teacher = facts["teach"][t, goals].to(dev)
    assert teacher.max() < 6 and teacher[0] != teacher[1]
    c = obs["c"]
    a = min(max(t - 13, 0), 937)
    j = t - a
    win = E.Window(m, cfg, obs, st, 0, a)
    x = win.seen
    off = Offers(mo, m.denoiser.place.fields, st, x, torch.Generator(dev).manual_seed(a))
    short = L.slice_seen(x, slice(0, j))
    item = L.slice_seen(x, slice(j, j + 1))
    _, _, src, carry = L.before(m, cfg, env, win, t, a)
    fix = M.CENTRES.to(dev).repeat(3 if exchange else 2, 1)
    n = len(fix)
    crops = M.crop(c["frames"][:, t].expand(49, -1, -1, -1), fix[:49])
    fine = m.perception.sharp(
        torch.cat([crops, crops.roll(-24, 0), crops.roll(24, 0)] if exchange else [crops, soften(crops)], 0)
    )
    p = obs["P"]
    pe = M.Percept(p.p[0, t].expand(n, -1, -1), fine, p.v[0, t].expand(n, -1), fix)
    e = m.belief.percept_embed(pe, rec[t].expand(n, -1, -1))
    layers = L.current_layers(m, item, fix, fine, src[1], j + 8)
    loc = c["fixation"][0, t]
    actual = int((loc[0] - 1) * 7 + loc[1] - 1)
    idx = torch.zeros(n, device=dev, dtype=torch.long)
    packets = []
    for goal in cue:
        felt = c["felt"][:, t : t + 1].clone()
        felt[:, :, -3:] = goal
        inp = m.belief.tokens(
            e[:, None],
            *(c[name][:, t : t + 1].expand(n, -1) for name in ("reward", "terminated", "action")),
            felt.expand(n, -1, -1),
        )
        y, _ = m.belief(inp, M.carry_rows(carry, idx))
        packet = MO.Seen(**MO.each(item.__dict__, lambda z: z.expand(n, *z.shape[1:])))
        packet.layers = layers
        packet.codes["told"] = goal.to(packet.codes["told"].dtype).expand(n, 1, -1)
        packet.after = y[:, :1].float()
        packets.append(packet)
    return packets, teacher, short, x, off, j, actual


def one(mo, f, case, fullcheck):
    live, teacher, short, x, off, j, chosen = case
    pair = off.for_motor(mo)
    # All original earlier instructions, actions, fixations, requests and scores.
    past = mo.decide(f, short, tuple(v[:j] for v in pair)).memory
    mem = tuple(v[j : j + 1].expand(98, *v.shape[1:]) for v in pair)
    history = {k: tuple(v.expand(98, *v.shape[1:]) for v in pair) for k, pair in past.items()}
    shape, skip = CONFIG[mo.kind]
    before = []
    for now in live:
        if shape == "late":
            before.append(None)
            continue
        first = mo.prepare(f, now, mem, history)
        assert torch.equal(first[0], first[0][:1].expand_as(first[0]))
        before.append(first)
    result = []
    for i, first in enumerate(before):
        ends = []
        for l, now in enumerate(live):
            if shape == "late":
                logit = mo.decide(f, now, mem, history).logits
            else:
                # always compute the post-minus-prior increment under the late cue
                use_origin = before[l][1]
                final, _ = mo.complete(f, now, mem, (first[0], use_origin, {}), history)
                state = first[0] if skip == "residual" else final
                logit = mo.out(mo.norm(state[:, :, 0] + mo.correct(final[:, :, 0]))).float()
            ends.append(logit[:, 0])
        result.append(torch.stack(ends))
    u = torch.stack(result)
    if shape == "early":
        assert torch.equal(u[:, 0], u[:, 1])
    if shape == "late":
        assert torch.equal(u[0], u[1])
    if fullcheck:
        ref = mo.decide(f, x, pair).logits[0, j]
        drift = (ref - u[0, 0, chosen]).abs().max()
        agree = (ref.argmax() == u[0, 0, chosen].argmax()).float()
    else:
        drift = agree = u.new_zeros(())
    return u, torch.stack([drift, agree])


@torch.no_grad()
def run(args):
    TR.pin_kernels()
    torch.cuda.set_per_process_memory_fraction(0.84)
    m, cfg, ck = frozen(dev)
    f = m.denoiser.place.fields
    nets = [entry for entry in networks(cfg, f, args.models) if entry[1].kind != "packed"]
    path = HERE / "run" / args.out
    path.mkdir(exist_ok=True)
    meta = path / "models.json"
    content = [[r, k, z] for r, n, k, z in nets]
    if meta.exists():
        assert json.loads(meta.read_text()) == content
    else:
        meta.write_text(json.dumps(content))
    seq = np.load(REVIEW / "maze_metadata.npz")
    t0 = time.monotonic()
    with autocast():
        for i, (g, j) in enumerate(zip(seq["g"], seq["j"])):
            if i >= args.maps:
                break
            ep = D.Episode("artifacts/maze_v2", int(g), int(j), 1000, f"maze-v2:{g}:{j}")
            events = choose(i)
            dest = path / f"{i}.npz"
            if dest.exists() or not events:
                continue
            env = L.observation(m, cfg, ep, i, events)
            cases = []
            labels = []
            tests = []
            where = []
            for scene, event in enumerate(events):
                case = condition(m, cfg, env, scene, event, ep, nets[0][1])
                labels.append(case[1].cpu().numpy())
                where.append(case[-1])
                ys, checks = zip(*(one(motor, f, case, True) for _, motor, _, _ in nets))
                cases.append(torch.stack(ys).cpu().numpy())
                tests.append(torch.stack(checks).cpu().numpy())
                del case, ys
            del env
            with dest.with_suffix(".partial").open("wb") as file:
                np.savez_compressed(
                    file,
                    events=events,
                    index=i,
                    accuracy=np.stack(tests),
                    y=np.stack(cases),
                    best=np.stack(labels),
                    observed=where,
                )
            dest.with_suffix(".partial").replace(dest)
            if i % 5 == 0:
                print(
                    i,
                    len(events),
                    round(time.monotonic() - t0, 1),
                    np.stack(tests).mean((0, 1)),
                    int(torch.cuda.max_memory_allocated() / 2**20),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--maps", type=int, default=120)
    run(p.parse_args())
