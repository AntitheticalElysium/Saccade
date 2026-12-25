from age import *


@torch.no_grad()
def main():
    start()
    m = panel.getarm("joint")
    src = data(m, "train")
    x = src.x[:4].to(dev).float()
    tr = [lane(28, i, n=768) for i in range(4)]
    a = panel.history(m, tr)
    r = a.db.rows
    h = m.assoc

    def err(k, x, y):
        u = (x - y).abs()
        print(k, u.max().item(), int((u > 0).sum()), flush=True)

    err("native across exports", a.forecast.sum(-1), src.original[:4].to(dev))
    err("H3", x, torch.stack([r["percept"], r["after_command"]], 2))
    prev = History(range(4))
    for t in range(0, 768, 128):
        sl = slice(t, t + 128)
        prev.append({k: a[:, sl] for k, a in r.items()})
        vk = h.write(x[:, sl, 0], x[:, sl, 1])
        err("k", vk[0], r["key"][:, sl])
        err("v", vk[1], r["value"][:, sl])
        y = h(x[:, sl, 0], prev)
        compare = prev.overlay()
        compare.rows["key"], compare.rows["value"] = [
            torch.cat(a, 1)
            for a in zip(*(h.write(z[:, :, 0], z[:, :, 1]) for z in x[:, : t + 128].split(128, 1)))
        ]
        err("res", y, h(x[:, sl, 0], compare))
        err("rounded", (x[:, sl, 0] + y).bfloat16(), (x[:, sl, 0] + h(x[:, sl, 0], compare)).bfloat16())


if __name__ == "__main__":
    main()
