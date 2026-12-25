"""How stale does an AP1 latent become over a typical return to its location in the training corpus?"""

from fresh import ROOT, P, RUN
import numpy as np, json, torch
from saccade import model as M
from grade import estimates


@torch.no_grad()
def run():
    cases = np.load(ROOT / "sites.npz")["sites"]
    rows = cases[np.isin(cases["tag"], ["4", "8", "32", "64", "128"])]
    rgb = []
    fix = []
    for g in range(13, 17):
        z = rows[rows["w"] // 24 == g]
        rgb.append(np.load(RUN / f"rgb{g}.npy", mmap_mode="r")[z["w"] % 24, z["s"]])
        fix.append(np.load(RUN / f"{g}_fix.npy", mmap_mode="r")[z["w"] % 24, z["s"]])
    x = torch.tensor(np.concatenate(rgb))
    f = torch.tensor(np.concatenate(fix)).long()
    prev = None
    out = {}
    for k in range(1, 11):
        ck = torch.load(
            P.parent / f"saccade_ap1/p1_world1/ckpt_{k:02d}.pt",
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )
        net = M.Perception(ck["cfg"]).eval()
        net.load_state_dict(
            {n[len("perception.") :]: v for n, v in ck["model"].items() if n.startswith("perception.")}
        )
        obs = net(x, f).parts()
        if prev:
            data = {}
            for j, p in enumerate(["coarse", "fine", "light"]):
                diff = (prev[j] - obs[j]).flatten(1).square().mean(1).numpy()
                scale = obs[j].flatten(1).square().mean(1).numpy()
                data[p] = diff
                data[p + "_energy"] = scale
            out[k] = estimates(rows["w"], data)
            print(k, *[round(out[k][p][0], 7) for p in ("coarse", "fine", "light")])
        prev = obs
    (ROOT / "drift.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    run()
