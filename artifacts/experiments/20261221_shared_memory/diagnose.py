from study import *

setup()
m = I.model("control", DEV)
d = dataset(m, 37, 41)
I.cache = cache
other = I.dataset(m, 37, 41)
print(
    "fields",
    [
        float((a.float() - b.float()).abs().max())
        for a, b in zip(other, [d.h[:, :, :2], d.l, d.r, d.dead, d.y])
    ],
)
src = P / "20261221_ap1_decision/run"
net = Read("fact").to(DEV)
net.load_state_dict(torch.load(src / "inside_all.pt", weights_only=True, map_location=DEV))
with torch.no_grad():
    z, _ = run_epoch(m, net, d, "intact")
    z1, _ = I.epoch(m, net, other, "all", "intact")
    ref = np.load(src / "inside_all.npz")["intact"]
    for name, u, v in [("new-base", z, ref), ("old-replay", z1, ref), ("new-old", z, z1)]:
        print(
            name,
            np.mean(u, (0, 1)),
            np.mean(abs(u - v)),
            np.max(abs(u - v)),
            np.mean(abs(u - v), axis=(1, 2))[:6],
        )
    for i in [37, 38]:
        old = cache / f"lower{i}.npy"
        I.cache = cache / "retest"
        I.cache.mkdir(exist_ok=True)
        I.extract(m, i)
        h0 = np.load(old, mmap_mode="r")
        h1 = np.load(I.cache / f"lower{i}.npy", mmap_mode="r")
        print(i, np.mean(h0 != h1), np.abs(h0 - h1).max(), np.abs(h0 - h1).mean(dtype=float))
