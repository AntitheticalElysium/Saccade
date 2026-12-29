"""Attribution of the final answer in the fitted pilot. See ROUTES.md."""

from context import HERE, TR, torch, np, MO, D, M, REVIEW, frozen
from course import autocast
from stream import Motor
from handoff import condition
from labels import observation
from choose import choose
import sys, time


def test(mo, f, case):
    z, best, short, x, off, j, a = case
    n = 147
    pair = off.for_motor(mo)
    archive = mo.decide(f, x, pair)
    old = mo.decide(f, short, tuple(v[:j] for v in pair)).memory
    candidates = tuple(v[j : j + 1].expand(n, *v.shape[1:]) for v in pair)
    memory = {k: tuple(v.expand(n, *v.shape[1:]) for v in bank) for k, bank in old.items()}
    results = []
    details = []
    for goal, s in enumerate(z):
        plan = mo.prepare(f, s, candidates, memory)[0]
        assert torch.equal(plan, plan[:1].expand_as(plan))
        vec = plan[:, 0, 0]
        identity = mo.out(mo.norm(vec)).float()
        double = mo.out(mo.norm(vec + mo.correct(vec))).float()
        nofine = []
        for k, v, ok in s.layers:
            q = s.window.new_ones(n, 1, k.size(3)) if ok is None else ok.clone()
            start = k.size(3) - s.tokens + M.N
            q[:, :, start : start + 9] = False
            nofine.append((k, v, q))

        def calculate(layers, after):
            packet = MO.Seen(**{**s.__dict__, "layers": layers, "after": after})
            y = mo.complete(f, packet, candidates, (plan, None, {}), memory)[0]
            reply = mo.correct(y[:, 0, 0]).float()
            return mo.out(mo.norm(vec + reply)).float(), reply

        a00, y00 = calculate(nofine, s.before)
        a10, y10 = calculate(nofine, s.after)
        a01, y01 = calculate(s.layers, s.before)
        final, y11 = calculate(s.layers, s.after)
        wrong, yother = calculate(s.layers, z[1 - goal].after)
        assert torch.equal(a00, a00[:1].expand_as(a00))
        if goal == 0:
            checks = torch.stack(
                [
                    (archive.logits[0, j] - final[a]).abs().max(),
                    (archive.early[0, j] - identity[0]).abs().max(),
                    (archive.logits[0, j].argmax() == final[a].argmax()).float(),
                ]
            )
        results.append(torch.stack([identity, double, a00, a10, a01, final, wrong]))
        details.append(torch.stack([y.norm(dim=-1) for y in [vec, y00, y10, y01, y11, yother]]))
    return dict(
        raw=torch.stack(results).cpu().numpy(),
        norms=torch.stack(details).cpu().numpy(),
        matched=checks.cpu().numpy(),
        labels=best.cpu().numpy(),
        location=a,
    )


@torch.no_grad()
def run(size):
    TR.pin_kernels()
    torch.cuda.set_per_process_memory_fraction(0.84)
    m, cfg, ck = frozen("cuda")
    f = m.denoiser.place.fields
    mo = Motor(cfg, sum(f.moments.values()), "parallel").cuda().eval().requires_grad_(False)
    mo.load_state_dict(ck["motor"]["motor"])
    mo.entries = 8192
    t = time.monotonic()
    seq = np.load(REVIEW / "maze_metadata.npz")
    folder = HERE / "run" / "pathways"
    folder.mkdir(exist_ok=True)
    with autocast():
        for i, (g, j) in enumerate(zip(seq["g"], seq["j"])):
            if i >= size:
                break
            events = choose(i)
            path = folder / f"{i}.npz"
            if not events or path.exists():
                continue
            ep = D.Episode("artifacts/maze_v2", int(g), int(j), 1000, f"maze-v2:{g}:{j}")
            env = observation(m, cfg, ep, i, events)
            vals = []
            for event in events:
                case = condition(m, cfg, env, 0, event, ep, mo, exchange=True)
                vals.append(test(mo, f, case))
                del case
            dat = {k: np.stack([row[k] for row in vals]) for k in vals[0]}
            dat.update(id=np.array([[i, *event] for event in events]))
            with path.with_suffix(".part").open("wb") as h:
                np.savez_compressed(h, **dat)
            path.with_suffix(".part").replace(path)
            del env
            if i < 3 or i % 10 == 0:
                print(
                    i,
                    len(events),
                    dat["matched"].mean(0),
                    round(time.monotonic() - t, 1),
                    round(torch.cuda.max_memory_allocated() / 2**30, 3),
                    flush=True,
                )


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 120)
