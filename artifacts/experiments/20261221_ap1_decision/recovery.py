"""Fixed-history attribution of AP1's mistakes after four generated observations."""

import sys, json
from pathlib import Path

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "20261219_phase4_sword"))
import stress as U
from pilot import M, T, torch, np, DEV, CK, gpu_check
from saccade.eval import gates as G
from rollout import creatures

modes = ("real", "corrupt", "temporal", "belief", "record", "place", "no_place")


@torch.no_grad()
def replay(m, obs, c, source, seed, reader):
    def pad(x, s=0):
        return torch.cat([torch.full_like(x[:, :8], s), x], 1)

    b, t = obs.p.shape[:2]
    assert t == 128
    den = m.denoiser
    j = torch.arange(t, device=DEV) % 8
    use = (j >= 2) & (j <= 5)
    target = j == 6
    mixed = obs.replace(
        *(
            torch.where(use.view(1, t, *([1] * (v.ndim - 2))), v.to(y.dtype), y)
            for v, y in zip(source, obs.parts())
        )
    )
    for orig, chg in zip(obs.parts(), mixed.parts()):
        assert torch.equal(orig[:, target], chg[:, target])
    history = [obs, mixed]
    features = []
    for x in history:
        early, late = m.record.scan(x.p, c["first"], m.record.zero(b, DEV))
        tt = m.belief.tokens(m.belief.percept_embed(x, late), c["reward"], c["terminated"], c["action"])
        h = m.belief(tt, m.belief.initial(b, DEV), backend="contiguous")[0]
        prior = torch.cat([torch.zeros_like(h[:, :1]), h[:, 1::2][:, :-1]], 1)
        features.append((pad(m.belief.memory(prior)), pad(early)))
    pos, ts, ep, valid = (pad(c[k]) for k in ("position", "ts", "episode", "valid"))
    fix = pad(obs.fix, 1)
    tau = (~target).float()[None, :].expand(b, -1) * 0.875
    label = pad(M.shortcut_code((tau * 8).long(), 3, 8))
    denoise = (label, label)
    rg = torch.Generator(device=DEV).manual_seed(seed)
    noise = tuple(torch.randn(z.shape, device=DEV, generator=rg) for z in obs.parts())

    def noisy(o):
        return tuple(pad(z * M._bcast(tau, z) + (1 - M._bcast(tau, z)) * n) for z, n in zip(o.parts(), noise))

    tape = list(map(noisy, history))
    for x, y in zip(*tape):
        assert torch.equal(x[:, 8:][:, target], y[:, 8:][:, target])
    saved = {}
    for k in (0, 1):
        p = den.place.run(den.place.empty(b, 8, DEV), pos, ts, fix, ep, valid, 8)
        p.scale = pad(0.9 * tau + 0.1)
        den(tape[k], denoise, pad(c["prev_action"], -1), features[k], fix, ep, valid, p, pos=pos)
        saved[k] = M.PlaceReads(den.place, p.reads)
    result = {}
    for name in modes:
        source_v = 0 if name in ("real", "temporal") else 1
        belief = 0 if name in ("real", "belief") else 1
        record = 0 if name in ("real", "record") else 1
        place = 0 if name in ("real", "place") else 1
        pri = features[belief][0], features[record][1]
        out = den(
            tape[source_v],
            denoise,
            pad(c["prev_action"], -1),
            pri,
            fix,
            ep,
            valid,
            None if name == "no_place" else saved[place],
            pos=pos,
        )
        pred = [o[:, 8:][:, target].float().clamp(-3.0, 3.0) for o in out]
        error = (pred[0] - obs.p[:, target]).square().mean(-1)
        result[name + "_p"] = error.cpu().numpy()
        result[name + "_labels"] = creatures(reader, pred[0], pred[2]).cpu().numpy().astype("u1")
    return result


def grade():
    with np.load(H / "run/recover.npz") as raw:
        z = dict(raw)
    ids = z["ids"]
    episodes = dict(np.load(U.S.LABELS / "s0_dev_labels.npz"))
    grids = G.episode_grids(episodes)
    gt = np.stack([grids[i]["grid"][:128].reshape(128, 63) for i in ids])
    where = np.arange(6, 128, 8)
    true = gt[:, where]
    valid = np.arange(63) != 31
    seen = (true > 0) & valid
    bg = (true == 0) & valid
    # Track the same simulator slot at the exact preceding frame. Also require the real-token reader to see both.
    positions = np.r_[0, (episodes["ep_T"] + 1).cumsum()[:-1]][ids, None] + where
    missed = np.zeros_like(seen)
    present = missed.copy()
    for label, key in enumerate(G.KINDS, 1):
        xy = episodes["s_" + key + "_p"]
        visible = episodes["s_" + key + "_m"].astype(bool)
        cur = xy[positions] - episodes["s_pos"][positions][:, :, None, :] + [3, 4]
        old = xy[positions - 1] - episodes["s_pos"][positions - 1][:, :, None, :] + [3, 4]
        both = visible[positions] & visible[positions - 1]
        for x in (cur, old):
            both &= (x >= 0).all(-1) & (x < [7, 9]).all(-1)
        m, n, sl = np.where(both)
        c = cur[m, n, sl, 0] * 9 + cur[m, n, sl, 1]
        o = old[m, n, sl, 0] * 9 + old[m, n, sl, 1]
        cover = (
            (gt[m, where[n] - 1, o] == label)
            & (true[m, n, c] == label)
            & (z["actual"][m, where[n] - 1, o] == label)
            & (z["actual"][m, where[n], c] == label)
            & (o != 31)
            & (c != 31)
        )
        present[m[cover], n[cover], c[cover]] = True
        lost = cover & (z["pred"][m, where[n] - 1, o] != label)
        missed[m[lost], n[lost], c[lost]] = True
    rg = np.random.default_rng(16693)
    boot = rg.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), 10000)
    table = {}
    rows = {}
    for metric, ok in [
        ("periphery", np.ones((*seen.shape[:2], 81), bool)),
        ("occupied", seen),
        ("hit", seen),
        ("persistent", present),
        ("cached_miss", missed),
        ("false", bg),
    ]:
        total = ok.sum((1, 2))
        assert total.sum()
        table[metric] = dict(n=int(total.sum()), games=int((total > 0).sum()))
        for name in modes:
            lab = z[name + "_labels"]
            v = (
                z[name + "_p"][:, :, : ok.shape[2]]
                if metric in ("periphery", "occupied")
                else ((lab != 0) if metric == "false" else (lab == true))
            )
            count = (ok * v).sum((1, 2), dtype=float)
            rows[metric + "__" + name] = np.c_[count, total]
            e = count.sum() / total.sum()
            base = rows.get(metric + "__corrupt")
            table[metric][name] = float(e)
        for name in modes:
            dif = rows[metric + "__" + name][:, 0] - rows[metric + "__corrupt"][:, 0]
            table[metric][name + "_delta"] = [
                float(dif.sum() / total.sum()),
                *np.quantile(boot @ dif / (boot @ total).clip(1), [0.025, 0.975]).tolist(),
            ]
    np.savez_compressed(H / "recovery.npz", episodes=ids, **rows)
    (H / "recovery.json").write_text(json.dumps(table, indent=1) + "\n")
    print("recovery", table["cached_miss"]["n"], table["periphery"]["real_delta"])


@torch.no_grad()
def main():
    U.configure()
    m = U.load()[0].eval()
    z = dict(np.load(U.S.LABELS / "s0_dev_labels.npz"))
    eps = U.S.episodes(z)
    arr = dict(np.load(U.ROOT / "source.npz"))
    ids = arr["ids"]
    tape = np.load(CK.parent / "s1/results.samples.npz")["gaze_history"]
    off = U.D.frame_offsets(eps)
    reader = U.S.load_reader(CK.parent / "s1/results.reader.pt", CK, DEV)
    x = []
    for i in range(0, len(ids), 4):
        if i % 16 == 0:
            gpu_check()
            print("recovery", i, flush=True)
        rows = [
            [(int(e), q + 1, t, *tape[off[e] + t]) for t in range(128)] for q, e in enumerate(ids[i : i + 4])
        ]
        c = T.tensors(U.D.gather(eps, rows, sensor=m.cfg["memory"]["sensor"]), DEV)
        with T.autocast(DEV, m.cfg):
            obs = m.perception(c["frames"], c["fixation"])
        _, source = U.sample(m, obs, c, 792041 + i)
        actual = creatures(reader, obs.p, obs.v).cpu().numpy()
        seen = creatures(reader, source[0], source[2]).cpu().numpy()
        np.testing.assert_array_equal(actual, arr["actual"][i : i + 4])
        np.testing.assert_array_equal(seen, arr["pred"][i : i + 4])
        with T.autocast(DEV, m.cfg):
            x.append(replay(m, obs, c, source, 48920 + i, reader))
    np.savez_compressed(H / "run/recover.npz", **arr, **{k: np.concatenate([r[k] for r in x]) for k in x[0]})
    grade()


if __name__ == "__main__":
    if "grade" in sys.argv:
        grade()
    else:
        main()
