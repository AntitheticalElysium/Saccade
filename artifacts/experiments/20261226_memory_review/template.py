"""Field compatibility, covering exactly the same camera patches sampled in the goal study."""

import sys, math
import torch
import torch.nn.functional as F
from maze_cpu import D, R, M, DATA, MO, net, note
from cue_design import PICK, data, Z
from paired import estimate, np, dump


def picture(model, colours):
    f = torch.zeros(len(colours), 4, 63, 63, 4, dtype=torch.uint8)
    f[..., :3] = (colours * 255).round().clamp(0, 255).to(torch.uint8)[:, None, None, None]
    f[..., 3] = torch.tensor([90, 110, 130, 150], dtype=torch.uint8)[:, None, None]
    return model.perception.periphery(f)[0].float().mean((1, 2))


@torch.no_grad()
def main():
    k = int(sys.argv[1])
    model, cfg, agent = net(k)
    Fld = agent.fields
    combined = []
    for num in PICK:
        i = int(num)
        m, windows, labels, loc, c0 = data(i)
        clr = torch.tensor(c0).float()
        g, j = int(Z["g"][i]), int(Z["j"][i])
        ep = DATA.Episode("artifacts/maze_v2", g, j, 1000, f"maze-v2:{g}:{j}")
        f = DATA.episode_fields(ep)
        assert f["episode_id"] == ep.key and f["split"] == "probe"
        X = (
            torch.cat([model.perception.periphery(z)[0] for z in f["observations"][:1000].split(128)])
            .half()
            .float()
        )
        pos = M.SP.point(f["geometry"])[:1000]
        assert X.shape == (1000, 81, 16) and pos.shape == (1000, 81, 4)
        where = torch.tensor(loc).float()
        q = picture(model, clr)

        def cos(u):
            return F.normalize(Fld.standard("look", u), dim=-1)

        def learned(u):
            return Fld.part("look", u).to(torch.bfloat16).float()

        # Scores are evaluated per memory and object. Their order is then restricted separately at each time.
        stored = learned(X)
        raw = cos(X) @ cos(q).T
        now = stored @ learned(q).T / Fld.views
        prior = np.column_stack(
            [np.r_[0, np.cumsum(Z["reward"][i] * (Z["goal"][i] == l))][:-1] > 0 for l in range(6)]
        )
        for a in windows:
            a = int(a)
            r = torch.arange(a, a + 64)
            ii = torch.arange(64)
            draws = (torch.rand(64, 8192, generator=torch.Generator().manual_seed(a)) * (81 * r[:, None])).long()
            frame, cell = draws // 81, draws % 81
            assert (frame < r[:, None]).all()
            source = pos[frame, cell]
            ok = source[..., 3] < MO.FAR
            hits = torch.tensor(labels)[frame, cell]
            base = np.load(R / f"probe1_{i}_{a}.npz")
            schedule = R / f"legal1_{i}_{a}.npz"
            repeat = np.load(schedule)["strict"] if schedule.exists() else np.zeros(64, bool)
            qualified = base["choice"] & (np.arange(64) >= 8)
            for offset, goal in enumerate(("goal", "other")):
                obj = torch.tensor(m[goal][a : a + 64]).long()
                card = where[obj]
                dist = (source[:, :, :2] - card[:, None]).norm(dim=-1)
                pix = (hits == (obj + 1)[:, None]) & ok
                close = (dist < 0.62) & (source[..., 2] > 0.08) & ok
                np.testing.assert_array_equal(base["eligible_count"][:, 1 + offset], pix.sum(1).numpy())
                np.testing.assert_array_equal(base["eligible_count"][:, 3 + offset], close.sum(1).numpy())
                signal = now[frame, cell, obj[:, None]]
                rotated = now[frame, cell, (obj[:, None] + 1) % 6]
                standard = raw[frame, cell, obj[:, None]]
                goal_past = prior[r.numpy(), obj.numpy()]
                if not offset:
                    np.testing.assert_array_equal(goal_past, base["paid"] > 0)
                actual = Z["goal"][i]
                y = Z["reward"][i]
                arr = torch.as_tensor((actual[frame.numpy()] == obj.numpy()[:, None]) & (y[frame.numpy()] > 0))
                z = dict(
                    id=np.full(64, i),
                    t=r.numpy(),
                    goal=obj.numpy(),
                    offset=np.full(64, offset),
                    paid=goal_past,
                    legal=repeat,
                    unif_px=(pix.sum(1) / ok.sum(1)).numpy(),
                    unif_2=((ok & (dist <= 2)).sum(1) / ok.sum(1)).numpy(),
                )
                for key, s in (
                    ("learned", signal),
                    ("raw", standard),
                    ("wrong", rotated),
                    ("payment", arr.float()),
                ):
                    a0 = s.masked_fill(~ok, -torch.inf).argmax(1)
                    measures = dict(
                        pixels=pix[ii, a0],
                        surface=close[ii, a0],
                        near=dist[ii, a0] <= 2,
                        meters=dist[ii, a0],
                        wrong=(hits[ii, a0] > 0) & ~pix[ii, a0],
                    )
                    if key == "payment":
                        # location of observer at a paid moment, not a random cell
                        candidate = frame[ii, a0]
                        eye = M.SP.eye(f["geometry"])[candidate, :2]
                        hit = ((eye - card).norm(dim=-1) <= 2) & arr[ii, a0]
                        z["paid_near"] = hit.numpy()
                        continue
                    for label, v in measures.items():
                        z[key + "_" + label] = v.numpy()
                combined.append({key: x[qualified] for key, x in z.items()})
        DATA.shard.cache_clear()
        note("scored", i)
    items = {n: np.concatenate([w[n] for w in combined]) for n in combined[0]}
    np.savez_compressed(D / f"compatible_{k}.npz", **items)
    ids = items["id"]
    n = items["offset"] == 0
    on = items["paid"]
    assert len(ids) == 1810
    assert items["legal"].sum() == 772
    out = {}
    for mode, v in (
        ("both", ids >= 0),
        ("orig", n),
        ("alt", ~n),
        ("legal", items["legal"]),
        ("unpaid", ~on),
        ("paid", on),
    ):
        keys = list(items)[6:]
        m = estimate([items[j][v] for j in keys] + [(items["learned_near"] * 1.0 - items["raw_near"])[v]], ids[v])
        row = out[mode] = dict(
            n=int(v.sum()), worlds=len(np.unique(ids[v])), **dict(zip([*keys, "extra_over_raw"], m))
        )
        print(
            mode,
            row["n"],
            *[
                key + " %.3f [%.3f, %.3f]" % tuple(row[key])
                for key in ("learned_pixels", "learned_near", "wrong_near", "raw_near", "paid_near")
            ],
        )
    dump(f"compatible_{k}", out)
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    main()
