"""Challenge the rescaling intervention with a scalar loss change and a slower optimizer."""

from .base import C, A, OUT, parts, write, np, torch
from .fit import train, anchors, tensor, distribution, SEEDS


def main():
    ctrl = C.ckpt(6)["fixation_controller"]
    x = tensor(np.load(C.OUT / "decision.npz")["x"]).half().float()
    x = (x - ctrl["mean"]) / ctrl["std"]
    y = tensor(A.load_parts("visual", 40)["with_store"][:128, :, 1])
    bank = anchors(ctrl)
    batches = {k: parts(f"labels{k}_", 40) for k in range(7, 11)}
    report = {}
    for tag in ("scalar", "relative", "slow", "scale", "fixed"):
        runs = []
        for seed in SEEDS:
            if tag in ("scale", "fixed"):
                prev = np.load(OUT / f"eye_{tag}_{seed}.npz")
                probs = prev["probs"]
                traj = prev["trajectory"].astype(float)
            else:
                head, stats, traj = train(ctrl, batches, bank, x[256:384], y, seed, tag)
                if tag == "slow":
                    torch.save(head.state_dict(), OUT / f"{tag}_{seed}.pt")
                traj = traj.astype(float)
                with torch.no_grad():
                    probs = distribution(head, x).numpy()
            drift = np.abs(np.diff(traj, axis=0)).sum(2).mean() * 0.5
            score = ((probs[256:384] - 1 / 49) * y.numpy()).sum(1).mean()
            runs.append((probs, drift, score))
        report[tag] = dict(
            adjacent=np.mean([p[1] for p in runs]),
            seeds_tv=np.mean(
                [np.abs(a[0] - b[0]).sum(1).mean() * 0.5 for j, a in enumerate(runs) for b in runs[j + 1 :]]
            ),
            visual=np.mean([p[2] for p in runs]),
        )
        print(tag, report[tag], flush=True)
    write("scale_check", report)


if __name__ == "__main__":
    main()
