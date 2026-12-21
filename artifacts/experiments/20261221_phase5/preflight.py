"""Compatibility, causality, actual gradients, memory, optimizer/stream resume and timing."""

from joint import *


def stamp():
    torch.cuda.synchronize()
    return time.monotonic()


def bench(m, opt, st, groups, L, k):
    for g in opt.param_groups:
        g["lr"] = 0.00012 if g.get("new") else g["lr_scale"] * 1.0e-5
    torch.cuda.reset_peak_memory_stats()
    start = st[0].db.t
    a = stamp()
    u = update(m, opt, st, groups, L, k, True)
    s = stamp() - a
    row = dict(
        at=start, seconds=s, peak=torch.cuda.max_memory_allocated() / 2**30, L=L, B=sum(map(len, groups)), **u
    )
    print(json.dumps(row), flush=True)
    for key in (
        "assoc.query",
        "assoc.value",
        "visual.key",
        "visual.clock",
        "visual.query",
        "visual.output",
        "belief.mixers.0",
        "belief.mixers.4",
        "denoiser.blocks.2",
        "denoiser.place.stores.0.phi_v",
    ):
        assert u["branches"].get(key, 0) > 0, key
    return row


def same(a, b, path=""):
    if torch.is_tensor(a):
        torch.testing.assert_close(a.cpu(), b.cpu(), atol=0, rtol=0, equal_nan=True, msg=path)
    elif isinstance(a, np.ndarray):
        assert np.array_equal(a, b), path
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            same(a[k], b[k], path + "/" + str(k))
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for i, (u, v) in enumerate(zip(a, b)):
            same(u, v, path + "/" + str(i))
    elif hasattr(a, "__dataclass_fields__"):
        same(vars(a), vars(b), path)
    else:
        assert a == b, path


def roundtrip(m, opt, states, groups, k, filename):
    path = RUN / (filename + ".pt")
    save(path, m, opt, states, k)
    info = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    same(m.state_dict(), info["m"])
    same(opt.state_dict(), info["opt"])
    a = bench(m, opt, states, groups, 256, k)
    exp = {key: value.detach().cpu().clone() for key, value in m.state_dict().items()}
    frozen = states[0].db.rows
    for key in frozen:
        same(info["states"][0]["rows"][key], frozen[key][:, : info["states"][0]["t"]])
    m.zero_grad(set_to_none=True)
    opt.state.clear()
    m2, o2, st2, j = restore(path, sum(map(len, groups)))
    same(m2.state_dict(), info["m"])
    same(o2.state_dict(), info["opt"])
    for st, copy in zip(st2, info["states"]):
        same(st.db.rows, copy["rows"])
        same(st.carry, copy["carry"])
        same(st.record, copy["record"])
        same(st.cache, copy["cache"])
    same(info["cpu"], torch.get_rng_state())
    same(info["cuda"], torch.cuda.get_rng_state())
    same(info["np"], np.random.get_state())
    same(info["py"], random.getstate())
    assert j == k
    b = bench(m2, o2, st2, groups, 256, j)
    err = {k: abs(v - b["losses"][k]) for k, v in a["losses"].items()}
    delta = max(
        float((v.float() - m2.state_dict()[key].cpu().float()).abs().max())
        for key, v in exp.items()
        if v.numel()
    )
    res = dict(before=a, after=b, loss_error=err, max_update_difference=delta, identical_restore=True)
    print("roundtrip", max(err.values()), delta, flush=True)
    assert max(err.values()) < 1.0e-4
    return m2, o2, st2, res


def main():
    setup()
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    m, opt = load("joint", n)
    ids = [23, 0, 16, 20][:n]
    groups = [[lane(28, j) for j in ids]]
    st = [newstate(m, [28 * 24 + j for j in ids])]
    rates = []
    for i in range(4):
        rates.append(bench(m, opt, st, groups, 64, i))
    dead = sum(int(x.z["done"][:256].sum()) for x in groups[0])
    assert dead > 0
    m, opt, st, checkpoint_report = roundtrip(m, opt, st, groups, 4, "transition")
    rates.append(bench(m, opt, st, groups, 256, 5))
    # Real later history carried to over 1k observations. Repeat both lengths.
    for i, L in enumerate((256, 64, 64, 256)):
        rates.append(bench(m, opt, st, groups, L, i + 6))
    (ROOT / "profile.json").write_text(
        json.dumps(dict(rows=rates, resume=checkpoint_report, deaths=dead), indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
