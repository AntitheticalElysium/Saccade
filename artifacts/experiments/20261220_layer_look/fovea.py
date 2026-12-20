"""A second, causal stage. Compute nine real foveal keys/values alongside the frozen physical pass."""

from tape import D, M, F, torch, np, world, guard, sites, raw, load, RUN, Z, save
import time


def future(role, ep_list):
    z = np.load(Z / f"s0_{role}_labels.npz")
    rev = {(a, b): i for i, (a, b) in enumerate(zip(z["ep_shard"], z["ep_slot"]))}
    t = sites(role)
    ix = np.array([rev[(ep_list[e].shard, ep_list[e].slot)] for e in t[:, 0]])
    offsets = np.r_[0, np.cumsum(z["ep_T"].astype(int))[:-1]][ix]
    times = t[:, 1:2] + np.arange(8)
    valid = times < z["ep_T"][ix, None]
    j = offsets[:, None] + np.minimum(times, z["ep_T"][ix, None] - 1)
    act = z["t_action"][j].astype(int)
    mask = valid & ~z["t_exogenous"][j].astype(bool)
    assert np.array_equal(act[:, 0], t[:, 5]) and np.array_equal(mask[:, 0], t[:, 4])
    return torch.tensor(act), torch.tensor(mask)


def fine(den, phys, g, fix, pos, prev, checking=False):
    # g [b,n options,9,64]. Equal noise across alternatives, one token group per acquired crop.
    batch, n = g.shape[:2]
    cells = M.window(fix)
    inp = den.inp[1](g) + den.pos[cells] + den.kind[1]
    conf = den.cond(torch.full_like(prev, M.shortcut_code(7, 3, 8)), prev)
    ang = torch.cat([(cells % 9)[..., None] * den.f_space, (cells // 9)[..., None] * den.f_space], -1)
    when = den.time_angles(torch.tensor(0.0), pos[:, None].expand(-1, n, -1), fix, glimpse=True)
    keys = []
    for j, blk in enumerate(den.blocks):
        a, b, c, d, e, f = blk.mod(F.silu(conf))[:, None, None, :].chunk(6, -1)
        q, k, v = blk.attn.project(blk.n1(inp) * (1 + b) + a, when if blk.temporal else ang)
        keys.append(torch.stack((k, v), 2))
        if j == 7 and not checking:
            break
        # Physical K/V do not see this crop. Softmax over physical and nine foveal tokens.
        pk, pv = phys[:, j].float().unbind(1)

        def append(x, y):
            return torch.cat((x[:, None].expand(-1, n, -1, -1, -1), y), 3)

        inp = inp + c * blk.attn.attend(q, append(pk, k), append(pv, v))
        inp = inp + f * blk.mlp(blk.n2(inp) * (1 + e) + d)
    if checking:
        shift, ss = den.final_mod(F.silu(conf))[:, None, None, :].chunk(2, -1)
        y = den.out[1](den.final_norm(inp) * (1 + ss) + shift)
        assert n == 1
        kept = []
        for j, blk in enumerate(den.blocks):
            pair = []
            for v in phys[:, j].float().unbind(1):
                if blk.temporal:
                    v = torch.cat([v[:, :, :81], torch.zeros_like(v[:, :, :9]), v[:, :, 81:]], 2)
                pair.append(v[:, None])
            kept.append(tuple(pair))
        y0 = den.glimpse_step(
            g,
            torch.full_like(prev[:, None], M.shortcut_code(7, 3, 8)),
            prev[:, None],
            fix,
            den.new_cache(),
            kept,
            pos=pos[:, None],
        )
        assert (y - y0).abs().max() < 0.0001, (y - y0).abs().max()
        print("fine pass parity", float((y - y0).abs().max()), flush=True)
    return torch.stack(keys, 2)


def real(ep_list, t, indices):
    return torch.tensor(np.stack([D.frames_of(ep_list[e], a, a)[0] for e, a in t[indices, :2]]))


@torch.no_grad()
def train():
    torch.set_num_threads(1)
    m, _ = world()
    eps = D.load_split(m.cfg)["train"]
    role = "train"
    allrows = sites(role)
    act, valid = future(role, eps)
    n = len(allrows)
    fix = torch.from_numpy(raw(role, "fix")).long()
    prev = torch.from_numpy(load(role, "prev"))
    pos = torch.from_numpy(load(role, "pos"))
    p = load(role, "kv")
    d = np.lib.format.open_memmap(RUN / "train_fine.npy", mode="w+", dtype="f2", shape=(n, 8, 2, 4, 9, 64))
    gen = torch.Generator().manual_seed(87194)
    start = time.monotonic()
    for j in range(0, n, 64):
        if j % 1024 == 0:
            guard()
            print(j, time.monotonic() - start, flush=True)
        ix = slice(j, j + 64)
        rgb = real(eps, allrows, ix)
        g = m.perception.sharp(M.crop(rgb, fix[ix]))
        sharp = M.context_noise((g,), 0.875, gen)[0][:, None]
        kv = fine(m.denoiser, torch.from_numpy(p[ix]), sharp, fix[ix, None], pos[ix], prev[ix], j == 0)
        d[ix] = kv[:, 0].half().numpy()
    d.flush()
    np.savez(RUN / "train_motor.npz", act=act, valid=valid)
    save(
        "training_exposure",
        dict(n=n, expert_by_distance=valid.sum(0).tolist(), seconds=time.monotonic() - start),
    )


if __name__ == "__main__":
    train()
