"""Same windows and exact original future probe on the bootstrap scenes, independent probe as noise control."""

from .base import C, parts, OUT, torch, np, output, save, write
from .teacher import history, materialize, score
from .align import center, rms
from .monitor import check_card
import sys


def original_probes(sites, indices):
    loc = []
    prob = []
    for step in sites[::16, 0]:
        gen = np.random.default_rng(1_000_003 + 17 * int(step) + 438)
        loc.extend([gen.permutation(49) for _ in range(16)])
        prob.extend(gen.integers(49, size=16))
    return np.array(loc)[indices], np.array(prob)[indices]


def run():
    check_card()
    eps, groups, which, s = history()
    match = np.load(OUT / "anchor.npz")
    locs, probe = original_probes(s[:608], match["ix"])
    np.testing.assert_array_equal(np.take_along_axis(locs, match["col"], 1), match["loc"])
    for k in (6, 10):
        m, cfg, c = C.make(k)
        E = C.eye(m, c)
        m = m.cuda()
        E.rotary = tuple(z.cuda() for z in E.rotary)
        E.windows = E.windows.cuda()
        for j in range(0, 608, 16):
            name = f"dense{k}_{j:03d}"
            if (OUT / (name + ".npz")).exists():
                continue
            if j % 64 == 0:
                check_card()
            batch = {a: z.cuda() for a, z in materialize(eps, groups[6][j : j + 16]).items()}
            if k == 6:
                a = score(m, batch, E, 60000 + j, take_probe=probe[j : j + 16], dense=True)
            else:
                a = score(
                    m, batch, E, 60000 + j, take_probe=probe[j : j + 16], locations=match["loc"][j : j + 16]
                )
            save(name, **a)
            if j % 64 == 0:
                output(k, j + 16, torch.cuda.max_memory_allocated())
        del m, E, c


def compare():
    ctrl = C.ckpt(6)["fixation_controller"]
    a = np.load(OUT / "anchor.npz")
    inds = a["ix"]
    full = parts("dense6_", 38)
    late = parts("dense10_", 38)
    early = parts("labels6_", 38)
    sel = a["loc"]
    both = np.arange(len(sel))[:, None]
    short = full["y"][both, sel]
    base = a["y"]
    original = ctrl["anchor"][1].float().numpy()[inds]
    _, probe = original_probes(np.load(C.OUT / "sites.npz")["table"][:608], inds)
    np.testing.assert_array_equal(full["probe"], probe)
    np.testing.assert_array_equal(late["probe"], probe)
    np.testing.assert_array_equal(late["loc"], sel)
    np.testing.assert_array_equal(early["loc"], sel)
    reference = original[
        both, np.argsort(original_probes(np.load(C.OUT / "sites.npz")["table"][:608], inds)[0], axis=1)
    ]
    np.testing.assert_array_equal(reference[both, sel], base)

    def contrast(before, after):
        x, y = [center(torch.tensor(z)) for z in (before, after)]
        cor = (x * y).sum(1) / (x.norm(dim=1) * y.norm(dim=1)).clamp_min(1e-11)
        return dict(
            scale0=rms(x),
            scale1=rms(y),
            ratio=rms(y) / rms(x),
            cosine=cor.mean(0),
            top=(x.argmax(1) == y.argmax(1)).float().mean(0),
            chance=1 / x.shape[1],
        )

    record = dict(
        all_early_vs6=contrast(reference, full["y"]),
        early_vs6=contrast(base, short),
        control_noise_probe=contrast(short, early["y"]),
        early_vs10=contrast(base, late["y"]),
        six_vs10=contrast(short, late["y"]),
    )
    write("relabel", record)
    for k, v in record.items():
        print(k, v["ratio"], v["cosine"], v["top"])


if __name__ == "__main__":
    if "--report" not in sys.argv:
        run()
    compare()
