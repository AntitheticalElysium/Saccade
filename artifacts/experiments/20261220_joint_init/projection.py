"""Locate the accessible change signal before the memory mixers. CPU, frozen AP1, archive observations only."""

from extra import ROOT, RUN, get, np, torch, estimates, learn, standard, project, json, Path
from saccade import model as M

DATA = Path.home() / ".cache/saccade_runs/20261218_request_context/data"


@torch.no_grad()
def inputs(z):
    ck = torch.load(
        ROOT.parents[1] / "saccade_ap1/p1_world1/ckpt_10.pt", weights_only=False, map_location="cpu", mmap=True
    )
    net = M.M0(ck["cfg"])
    net.load_state_dict(ck["model"])
    net.eval()
    b = net.belief
    values = []
    for g in np.unique(z["world"] // 24):
        ix = np.where(z["world"] // 24 == g)[0]
        x = {k: np.load(DATA / f"{g}_{k}.npy", mmap_mode="r") for k in ["p", "g", "v", "fix"]}
        batch = []
        for ids in np.array_split(ix, len(ix) // 512 + 1):
            at = (z["world"][ids] % 24)[:, None], z["time"][ids, None] + np.arange(2)
            obs = M.Percept(
                *[torch.tensor(x[k][at]).float() for k in ("p", "g", "v")], torch.tensor(x["fix"][at]).long()
            )
            assert np.allclose(obs.p[:, 1].flatten(1).numpy(), z["response"][ids])
            cells = M.window(obs.fix)
            fine = b.spatial_fusion(obs, cells)
            canvas = fine.new_zeros(*fine.shape[:-2], 81, fine.shape[-1]).scatter(
                -2, cells[..., None].expand_as(fine), fine
            )
            mask = obs.g.new_zeros(*obs.g.shape[:-2], 81).scatter(-1, cells, 1.0)
            full = torch.cat((obs.p.flatten(-2), canvas.flatten(-2), mask, obs.v), -1)
            visual = b.percept_in(full)
            batch.append(visual)
        values.append(torch.cat(batch))
    sensor = torch.cat(values)
    p = torch.tensor(z["response"].astype("f") - z["initial"].astype("f"))
    err = torch.tensor(z["response"].astype("f") - z["forecast"].astype("f"))
    W = b.percept_in.weight[:, :1296]
    return dict(
        periphery_projected=p @ W.T,
        error_projected=err @ W.T,
        sensor_pair=sensor.flatten(1),
        sensor_delta=sensor[:, 1] - sensor[:, 0],
        sensor_after=sensor[:, 1],
        raw_pair=torch.cat([project(z[k].astype("f")) for k in ["initial", "response"]], 1),
    )


def main():
    torch.set_num_threads(2)
    z = get()[0]
    y = np.diff(z["truth"], axis=1)[:, 0]
    hold = z["world"] >= 216
    pred = {}
    for name, x in inputs(z).items():
        both = np.zeros((len(y), 2), int)
        for tag in ("cow", "plant", "drink"):
            filt = z["tag"] == tag
            tr = np.flatnonzero(~hold & filt)
            te = np.flatnonzero(hold & filt)
            X = standard(x.numpy(), hold | ~filt)
            for i in (0, 1):
                both[te, i] = learn(X, y, tr, te, 1812 + i)
        pred[name] = both[hold]
        print(name, (pred[name] == y[hold, None]).mean(), flush=True)
    result = estimates(z["world"][hold], {k: (v == y[hold, None]).mean(1) for k, v in pred.items()})
    (ROOT / "projection.json").write_text(json.dumps(result, indent=1) + "\n")
    np.savez_compressed(ROOT / "projection.npz", world=z["world"][hold], y=y[hold], **pred)


if __name__ == "__main__":
    main()
