"""One packet contained a dominant visual residual. Hold the update tape fixed and quantify its influence.
This is a diagnostic edit only, not a training method."""

from .base import C, A, parts, OUT, torch, np, write
from .fit import train, anchors, tensor, distribution, SEEDS


def main():
    ctrl = C.ckpt(6)["fixation_controller"]
    x = tensor(np.load(C.OUT / "decision.npz")["x"]).half().float()
    x = (x - ctrl["mean"]) / ctrl["std"]
    y = tensor(A.load_parts("visual", 40)["with_store"][:128, :, 1])
    bank = anchors(ctrl)
    batches = {k: parts(f"labels{k}_", 40) for k in range(7, 11)}

    def erase(z, idx):
        v = z[idx, :, 1]
        v[:] = v.mean()

    def trial(rows, tag, seed):
        data = {k: {**v, "y": v["y"].copy()} for k, v in batches.items()}
        for ix in rows:
            erase(data[8]["y"], ix)
        net, stats, trajectory = train(ctrl, data, bank, x[256:384], y, seed, tag)
        old = np.load(OUT / f"eye_{tag}_{seed}.npz")
        with torch.no_grad():
            p = distribution(net, x).numpy()
        delta = (abs(trajectory.astype(float) - old["trajectory"].astype(float)).sum(-1) / 2).mean(1)
        assert delta[:6].max() == 0
        return dict(final=float((abs(p - old["probs"]).sum(-1) * 0.5).mean()), peak=delta.max(), series=delta)

    score = batches[8]["y"][:, :, 1].var(1)
    top = int(np.argmax(score))
    assert top == 187
    alt = 16 * (top // 16) + int(np.argsort(score[top // 16 * 16 : top // 16 * 16 + 16])[8])
    result = dict(site=top, index=batches[8]["ix"][top], contribution=score[top] / score.sum(), typical=alt)
    for name in ("fixed", "new", "scale"):
        result[name] = {}
        for root, which in [("extreme", top), ("ordinary", alt)]:
            v = [trial([which], name, seed) for seed in SEEDS]
            result[name][root] = v
            print(name, root, np.round([[r["final"], r["peak"]] for r in v], 3), flush=True)
    write("sensitivity", result)


if __name__ == "__main__":
    main()
