from assess import meta, cache, H, np, json, summary, read


def grade():
    rng = np.random.default_rng(1121)
    w = rng.multinomial(96, np.full(96, 1 / 96), 10000)
    masks = meta()
    ref = read("percept+softmax", 53782)["intact"]
    out = {}
    rows = {}
    for name in ["gated", "gated+short"]:
        q = read(name, 53782)
        g = dict(np.load(cache / (name + "_terms.npz")))
        np.testing.assert_array_equal(q["intact"], g["on"])
        diffs = dict(against_plain=g["on"] - ref, against_cut=q["intact"] - q["cut"])
        for k in ("no_strength", "no_fade", "off"):
            diffs[k] = g["on"] - g[k]
        pct = lambda x: [float(p) for p in np.quantile(x, [0.05, 0.50, 0.95])]
        store = dict(
            strength=pct(np.exp(g["gate"][:, :, 0])),
            retention=pct(np.exp(g["gate"][:, :, 1])),
            log_remaining=pct(g["gate"][:, :, 1].sum(1)),
            mean_strength=float(np.exp(g["gate"][:, :, 0]).mean()),
        )
        for mode, d in diffs.items():
            store[mode] = {}
            for key in ("all", "eligible", "standard", "varied"):
                record, raw = summary(d.sum(2)[None], w, masks[key])
                store[mode][key] = record
                rows[name + "__" + mode + "__" + key] = raw
        out[name] = store
        print(name, store["strength"], store["log_remaining"], [store[k]["all"]["mean"] for k in diffs])
    (H / "gates.json").write_text(json.dumps(out, indent=1) + "\n")
    np.savez_compressed(H / "gates.npz", **rows)


if __name__ == "__main__":
    grade()
