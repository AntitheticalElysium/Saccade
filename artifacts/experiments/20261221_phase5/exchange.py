"""Re-key the same observations inside private evaluation histories, never changing the main store."""

from panels import *
from copy import deepcopy
from analyse import avg, w96


class Swap:
    def __init__(self, m):
        self.head = m.visual
        self.probe = judge.load_reader(judge.READER, encode.CK, dev)
        self.variants = {}
        for name, source, tag in [
            ("start", "20261218_request_context/run/final1812.pt", "no_belief"),
            ("parent", "20261218_memory_in_belief/run/final_1800.pt", "world_reader"),
        ]:
            module = deepcopy(m.visual)
            module.load_state_dict(
                torch.load(ROOT.parent / source, weights_only=False, map_location="cpu", mmap=True)[tag]
            )
            self.variants[name] = module
        self.folder = RUN / "exchange"
        self.folder.mkdir(exist_ok=True)

    def run(self, w, m, x, o, cases):
        dest = self.folder / f"{w}.npz"
        if dest.exists():
            return
        base = sample(m, x, o, cases, self.probe, ["on"])["on"]
        with np.load(RUN / "joint/visual" / f"{w}.npz") as old:
            np.testing.assert_array_equal(base, old["on"])
        out = {"joint": base}
        original = o.db
        try:
            for tag, vis in self.variants.items():
                m.visual = vis
                o.db = original.overlay()
                keys = []
                for i in range(0, x.n, 256):
                    c, per = data([x], i, min(256, x.n - i))
                    with T.autocast(dev, m.cfg):
                        keys.append(vis.key_at(per, c).half())
                o.db.rows["visual_key"] = torch.cat(keys, 1)
                out[tag] = sample(m, x, o, cases, self.probe, ["on"])["on"]
        finally:
            m.visual = self.head
            o.db = original
        np.savez_compressed(dest, **out)


def grade():
    data = [dict(np.load(RUN / "exchange" / f"{w}.npz")) for w in range(216, 312)]
    a = {k: np.concatenate([x[k] for x in data]).astype(float) for k in data[0]}
    ref = np.load(ROOT / "visual.npz")
    np.testing.assert_array_equal(a["joint"], ref["joint"])
    a["old"] = ref["parent"]
    c = np.load(ROOT / "cases.npz")
    tab = {}

    def grade1(v):
        y = {}
        for tag in ("change", "occluded", "stable", "sleep", "ordinary"):
            subset = c["kind"] == tag
            j = c["world"][subset] - 216
            b = np.bincount(j, minlength=96)
            d = v[subset, 2 if tag in ("sleep", "ordinary") else 0]
            y[tag] = avg(np.bincount(j, weights=d, minlength=96), b, w96)
        return y

    for tag, x in a.items():
        tab[tag] = grade1(x)
    for name, l, r in [
        ("adaptation", "joint", "start"),
        ("initialization", "start", "parent"),
        ("world", "parent", "old"),
        ("transplant", "parent", "joint"),
    ]:
        tab[name] = grade1(a[l] - a[r])
    for k, v in tab.items():
        print(k, v["change"], v["sleep"], flush=True)
    np.savez_compressed(ROOT / "exchange.npz", **a)
    (ROOT / "exchange.json").write_text(json.dumps(tab, indent=1) + "\n")
