from .common import D, F, OUT, Prior, dump, import_module, make, np, prior, torch


def main():
    m, cfg, _ = make()
    collect = import_module("artifacts.experiments.20261212_shared_dream_motion.motion").collect
    split = D.load_split(cfg)
    rng = np.random.default_rng(72281)
    eps = [split["train"][i] for i in rng.choice(len(split["train"]), 288, False)]
    dev = [split["dev"][i] for i in rng.choice(len(split["dev"]), 64, False)]
    train, _ = collect(m.perception, cfg, eps[:256], 512, rng)
    val, _ = collect(m.perception, cfg, eps[256:], 384, rng)
    test, spans = collect(m.perception, cfg, dev, 384, rng)
    torch.manual_seed(521)
    h = Prior()

    def logp(data):
        return torch.cat([h(*[x[ix] for x in data[:3]]) for ix in torch.arange(len(data[0])).split(512)])

    @torch.no_grad()
    def nll(data):
        return F.nll_loss(logp(data), h.index(data[3])).item()

    values = [nll(val)]
    print("before", values)
    opt = torch.optim.AdamW(h.net.parameters(), lr=0.0005)
    for epoch in range(8):
        for ix in torch.randperm(len(train[0])).split(256):
            p, v, a, y = [x[ix] for x in train]
            loss = F.nll_loss(h(p, v, a), h.index(y))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(h.parameters(), 1.0)
            opt.step()
        s = nll(val)
        if len(values) == 1 or s < min(values[1:]):
            torch.save(h.state_dict(), OUT / "adapt.pt")
        values.append(s)
        print("epoch", epoch + 1, s, flush=True)
    h = prior()
    lp = logp(test)
    indices = h.index(test[3])
    cmd = (test[2] > 0) & (test[2] <= 4)
    moved = test[3].any(-1)
    prob = lp.exp()[torch.arange(len(lp)), indices]
    pose = []
    for draw in torch.multinomial(lp.exp(), 4, replacement=True).T:
        for err in (h.protos[draw] - test[3]).split(spans):
            path = torch.cat((torch.zeros(1, 2), err.cumsum(0)))
            pose.extend(((path[16:] - path[:-16]) == 0).all(1).tolist())
    result = dict(
        train=len(train[0]),
        validation=len(val[0]),
        dev=len(lp),
        val_loss=values,
        command=int(cmd.sum()),
        block=int((cmd & ~moved).sum()),
        real_inputs=dict(
            dev_nll=nll(test),
            all=prob.mean(),
            direction=prob[cmd].mean(),
            moved=prob[moved].mean(),
            blocked=prob[cmd & ~moved].mean(),
            pose16=np.mean(pose),
        ),
    )
    dump("prior", result)
    print(result)


if __name__ == "__main__":
    main()
