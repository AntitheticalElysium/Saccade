"""Event records only once the corresponding action has had an observed consequence."""

from .core import (
    np,
    torch,
    D,
    T,
    mod,
    LAST,
    DEV,
    save,
    load,
    exists,
    RUN,
    guard,
    time,
    world,
    log,
    peak,
    sys,
    cat,
    write,
)
from . import replay
from .associate import dataset

cap = mod(LAST + "capture")


def encode(m, d):
    b = m.belief
    n, L = d["action"].shape
    carry = b.initial(n, DEV)
    record = m.record.zero(n, DEV)
    seq = []
    for a in range(0, L, 48):
        j = slice(a, a + 48)
        ob = m.perception(d["frames"][:, j], d["fixation"][:, j])
        _, rs = m.record.scan(ob.p, d["first"][:, j], record)
        record = rs[:, -1].clone()
        tokens = b.tokens(b.percept_embed(ob, rs), *(d[k][:, j] for k in ("reward", "terminated", "action")))
        h, carry = b(tokens, carry)
        seq.append(h.view(n, -1, 2, 256))
    h = torch.cat(seq, 1)
    # [earlier command issued, observation after that command]
    event = torch.cat((h[:, :-1, 1], h[:, 1:, 0]), 2)
    return dict(
        x=event.half().cpu().numpy(),
        p=d["position"].int().cpu().numpy(),
        a=d["action"][:, :-1].short().cpu().numpy(),
        r=d["reward"][:, 1:].cpu().numpy(),
    ), h


@torch.no_grad()
def group(m, src, ids):
    eps, off, tape, *_ = src
    len(ids)
    length = 256
    recs = [
        [(e, i + 1, t, *tape[off[e] + t]) if t <= eps[e].T else None for t in range(length + 1)]
        for i, e in enumerate(ids)
    ]
    c = T.tensors(D.gather(eps, recs, sensor=m.cfg["memory"]["sensor"]), DEV)
    return encode(m, c)


@torch.no_grad()
def main(roles, smoke=False):
    torch.cuda.set_per_process_memory_fraction(0.3)
    m, cfg, s = world()
    tic = time.monotonic()
    for role in roles:
        if role in ("simple", "hidden"):
            for j in range(0, 1 if smoke else 256, 4):
                path = f"logged_{role}_{j:04d}"
                if exists(path) and not smoke:
                    continue
                v = load(("hidden_" if role == "hidden" else "") + f"game_{j:04d}")
                d = replay.tape(v)
                d["first"] = torch.zeros_like(d["action"], dtype=torch.bool)
                d["first"][:, 0] = True
                x, h = encode(m, d)
                if not smoke:
                    save(path, **x)
                if j % 64 == 0:
                    log(role, j, round(time.monotonic() - tic, 1), peak())
            continue
        src = cap.source(role, s)
        d = dataset.dataset(role, "actor")
        e = d["ep"].numpy()
        ts = d["t"].numpy()
        order = np.unique(e)
        for j in range(0, 1 if smoke else len(order), 12):
            name = f"logged_{role}_{j:04d}"
            if exists(name) and not smoke:
                continue
            guard()
            ids = order[j : j + 12]
            x, h = group(m, src, ids)
            a = np.where(np.isin(e, ids))[0]
            i = np.searchsorted(ids, e[a])
            np.testing.assert_array_equal(x["p"][i, ts[a]], d["pos"][a].numpy())
            np.testing.assert_array_equal(x["a"][i, ts[a]], d["act"][a, 0].numpy())
            np.testing.assert_allclose(x["r"][i, ts[a]], d["reward"][a, 0].numpy(), atol=1.0e-6)
            err = (h[i, ts[a], 0].cpu().float() - d["b"][a].float()).square().mean().sqrt().item()
            assert err < 0.015, err
            if not smoke:
                save(name, ep=ids, err=np.full(len(ids), err), **x)
            if j % 120 == 0:
                log(role, j, len(order), round(time.monotonic() - tic, 1), peak(), err)


def merge(role):
    a = cat([dict(np.load(f)) for f in sorted(RUN.glob(f"logged_{role}_????.npz"))])
    if "ep" in a:
        ep = dataset.arr(role, "actor", "ep")
        np.testing.assert_array_equal(np.unique(ep), a["ep"])
        write("audit_events_" + role, dict(n=len(a["ep"]), mean_rms=a["err"].mean(), max_rms=a["err"].max()))
    save("event_" + role, **a)
    log(role, a["x"].shape)


if __name__ == "__main__":
    roles = [s for s in sys.argv[1:] if not s.startswith("--")]
    if "--merge" in sys.argv:
        for r in roles:
            merge(r)
    else:
        main(roles, "--test" in sys.argv)
