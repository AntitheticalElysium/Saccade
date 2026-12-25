"""Rerun the trained attention readers in FP32 on CPU. Distinguish rehearsal fit from generalization."""

from net import world, torch, make_eye, M, save, ROOT, RUN, P, OLD, np, count
from frozen import arr, raw, split, SEEDS
import hashlib, sys


@torch.no_grad()
def verify():
    torch.set_num_threads(2)
    scores = {}
    m, _ = world_cpu()
    for seed in SEEDS:
        sel = np.load(P / f"20261220_eye_decision/run/current{seed}.npz")
        order = sel["order"]
        croploc = sel["crops"].reshape(-1, 4)
        for tag in ("endpoint", "direct", "late"):
            res = {}
            ck = torch.load(RUN / f"frozen_{tag}{seed}.pt", weights_only=True, map_location="cpu")
            net = make_eye(tag).eval()
            net.load_state_dict(ck["head"])
            for role in ["dev", "train"]:
                x, kv, pa = map(lambda k: arr(role, k), ["x", "kv", "prev"])
                r = np.arange(len(x)) if role == "dev" else order
                y = torch.tensor(np.stack([raw(role, "multi")[:, :, 0], raw(role, "visual")], -1)).float()
                # All bootstrap scenes, final packets, and the same number of independent DEV games.
                groups = (
                    {"dev": np.where(np.load(OLD / "sites_dev.npz")["rows"][:, 2] & 1 != 0)[0]}
                    if role == "dev"
                    else {"dense": r[:608], "late": r[-608:]}
                )
                for k, ix in groups.items():
                    a = []
                    for s in range(0, len(ix), 64):
                        j = ix[s : s + 64]
                        c = m.denoiser.cond(torch.full_like(pa[j], M.shortcut_code(7, 3, 8)), pa[j])
                        a.append(net((x[j].float() - ck["mean"]) / ck["std"], split(kv[j].float()), c))
                    z = torch.cat(a)
                    t = y[ix] / ck["scale"]
                    fit = (z - z.mean(1, keepdim=True) - t + t.mean(1, keepdim=True)).square().mean((0, 1))
                    var = (t - t.mean(1, keepdim=True)).square().mean((0, 1))
                    e = dict(n=len(ix), nmse=(fit / var).tolist())
                    if k == "dev":
                        h = np.load(RUN / f"frozen_{tag}{seed}.npz")["active"][ix]
                        e["rms_cpu_gpu"] = float((z - torch.tensor(h)).square().mean().sqrt())
                        cpu = (z.sum(2) / 0.125).softmax(1)
                        gpu = (torch.tensor(h).sum(2) / 0.125).softmax(1)
                        e["tv"] = float(0.5 * (cpu - gpu).abs().sum(-1).mean())
                    res[k] = e
            scores[tag + str(seed)] = res
            print(
                tag,
                seed,
                {k: [round(u, 3) for u in e["nmse"]] for k, e in res.items()},
                res["dev"]["tv"],
                flush=True,
            )
    save("fit_check", scores)


def world_cpu():
    from net import ckpt

    ck = ckpt()
    m = M.M0(ck["cfg"])
    m.load_state_dict(ck["model"])
    return m.eval(), ck


if __name__ == "__main__":
    verify()
