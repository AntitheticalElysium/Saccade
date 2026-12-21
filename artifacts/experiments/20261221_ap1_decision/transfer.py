"""Same observations and commands, both encoders, frozen older policy. No policy gets updated."""

from importlib import import_module

study = import_module("artifacts.experiments.20261221_ap1_decision.frozen")
here, torch, np, p, A, old = study.here, study.torch, study.np, study.p, study.A, study.old
from saccade import data as D, model as M
import time


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    ck = torch.load(
        p.parent / "saccade_ap1/p1_world1/ckpt_10.pt", weights_only=False, map_location="cpu", mmap=True
    )
    new = torch.load(
        p / "20261220_aw1_campaign/run/motors/latest.pt", weights_only=False, map_location="cpu", mmap=True
    )
    z = A.gather("samples_motors")
    episodes = D.load_split(ck["cfg"])["dev"]
    actors = [old.rebuild("sight:goal", i, torch.device("cpu")) for i in [7731, 7732, 7733]]
    sight = old.rebuild("sight", 7731, torch.device("cpu"))
    M.FunctionalMamba3.forward = import_module(
        "artifacts.experiments.20261119_increment_localization.localize"
    ).mamba3_cpu
    mask = z["mask"][:, :, 0]
    scenes = z["rows"]
    models = []
    for src in (ck, new):
        m = M.M0(ck["cfg"])
        m.load_state_dict(src["model"])
        m.eval().requires_grad_(False)
        models.append(m)
    predictions = {}
    valid_labels = z["label"][:, :, 0]
    revise = z["score"][:, :, z["names"].tolist().index("revise")].astype(float)
    prior = z["score"][:, :, z["names"].tolist().index("prior")].astype(float)
    tic = time.monotonic()
    for j in range(0, 320, 8):
        g = slice(j, j + 8)
        f = z["conf"][g, :, 3].astype(int)
        q = D.gather(
            episodes,
            [
                [
                    (e, i + 1, t, int(f[i, t] // 7 + 1), int(f[i, t] % 7 + 1)) if t <= episodes[e].T else None
                    for t in range(256)
                ]
                for i, e in enumerate(scenes[g])
            ],
        )
        assert np.array_equal(q["action"][mask[g]], valid_labels[g][mask[g]])
        c = {k: torch.from_numpy(v) for k, v in q.items()}
        acts = torch.nn.functional.pad(c["action"], (8, 0), value=-1).unfold(1, 8, 1)[:, :256]
        assert torch.equal(acts[:, :, -1][mask[g]], c["prev_action"][mask[g]])
        for k, m in enumerate(models):
            ob = m.perception(c["frames"], c["fixation"])
            rec = m.record.scan(ob.p, c["first"], m.record.zero(8, torch.device("cpu")))[1]
            b = m.belief
            x = b.tokens(b.percept_embed(ob, rec), c["reward"], c["terminated"], c["action"])
            belief = b(x, b.initial(8, torch.device("cpu")))[0][:, ::2]
            inp = dict(p=ob.p, g=ob.g, v=ob.v, fix=ob.fix, b=belief, rec=b.record_in[0](rec), past=acts)
            d = {key: v.flatten(0, 1).half() for key, v in inp.items()}
            ix = torch.arange(2048)

            def use(net, obs):
                return (
                    torch.cat([net(obs, u)[0][:, 0].softmax(-1) for u in ix.split(256)])
                    .view(8, 256, 17)
                    .numpy()
                )

            stack = np.stack([use(actor, d) for actor in actors])
            est = {"first": stack[0], "average": stack.mean(0), "plain": use(sight, d)}
            for label, out in est.items():
                predictions.setdefault(("base_" if not k else "adapted_") + label, []).append(out)
        if not j % 32:
            print(j, round(time.monotonic() - tic, 1), flush=True)
    compare = {k: np.concatenate(v, 0) for k, v in predictions.items()}
    compare.update(revise=revise, prior=prior)
    np.savez_compressed(here / "run" / "policies.npz", **compare)
    tab = {}
    for name, y in compare.items():
        metrics = {}
        for key, which in [
            ("all", mask),
            ("craft", mask & (valid_labels >= 11)),
            ("early", mask & (np.arange(256) < 32)),
            ("late", mask & (np.arange(256) >= 128)),
            ("move", mask & (valid_labels >= 1) & (valid_labels <= 4)),
        ]:
            for tag, value in [
                ("acc", y.argmax(2) == valid_labels),
                (
                    "nll",
                    -np.log(
                        np.take_along_axis(y.astype(float), valid_labels[:, :, None], 2)[:, :, 0].clip(
                            min=1.0e-35
                        )
                    ),
                ),
            ]:
                metrics[tag + "_" + key] = np.c_[(value * which).sum(1), which.sum(1)]
        tab[name] = metrics
    pairs = [(k, "revise") for k in predictions] + [
        ("adapted_average", "base_average"),
        ("adapted_first", "base_first"),
    ]
    A.ROOT = here
    A.judge(tab, pairs, "same_tape", scenes)


if __name__ == "__main__":
    run()
