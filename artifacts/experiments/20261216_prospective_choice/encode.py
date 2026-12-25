"""Frozen AP1 acquisition and prospective queries. All plans use the same factual prefix, with no virtual writes."""

from .lab import W, PAST, S, D, M, T, torch, np, OUT, save, write, data, make
from .panels import CTRL
from saccade.chooser import CENTRES
from dataclasses import replace
import time
import sys

DEV = torch.device("cuda")


def interface():
    d = torch.load(PAST / "effect16201.pt", map_location="cpu", weights_only=True)
    motion = d["emp"].long()
    address = d["att"].argmax(1)
    assert (motion[CTRL[:, :4]].abs().sum(-1) > 0).all()
    return motion, address


def aperture(place, emp, addr):
    """Map proposed displacements to the sensor with the frozen learned location code."""
    loc = place.location
    xy = emp[CTRL[:, :4]].cumsum(1)
    prev = torch.cat([torch.zeros_like(xy[:, :1]), xy], 1)
    cmd = torch.as_tensor(CTRL[:, [0, 1, 2, 3, 3]], device=DEV)
    query = loc.phase(prev) + loc.psi[addr[cmd]]
    basis = loc.sightings(loc.phase(torch.zeros(1, 2, device=DEV)))[0]
    sim = torch.cat((query.cos(), query.sin()), -1) @ basis.T / loc.W.shape[0]
    val, j = sim.max(-1)
    idx = loc.world.nonzero()[:, 0][j]
    return idx, val.double() > place.null


def virtual(mem, run, factors, which, poses, mask):
    n = poses.shape[0]
    grid = torch.arange(n, device=DEV)[:, None]
    ts = run.ts[grid, which]
    uid = run.uid[grid, which]
    exact, al = mem.route(run.seen, uid, ts, poses, mask)
    support = exact[..., None].expand(-1, -1, M.N).clone()
    if al is not None:
        support[al.lane, al.time, al.dst] = True
        lane = torch.cat(
            [torch.full((hi - lo,), lane_id, device=DEV, dtype=torch.long) for lane_id, lo, hi in al.bounds]
        )
        time = which[lane, al.g_time]
        al2 = replace(al, g_time=time)
    values = []
    phase = mem.location.phase(poses)
    for s, store in enumerate(mem.stores):
        f = factors[s]
        q = mem.feature(s, phase)
        prior = q @ store.W2_0.T
        direct = ((q @ f["up"]) * f["visible"][grid, which]) @ f["residual"]
        assert not f["use_carry"][grid, which].any()
        y = (prior + direct).unflatten(-1, (M.SLOTS, mem.c))
        y = torch.where(exact[..., None, None], y, prior.unflatten(-1, (M.SLOTS, mem.c)))
        if al is not None:
            y[al.lane, al.time, al.dst] = mem.read(s, f, al2)
        values.append(y[:, :, : M.N])
    return torch.cat(values, -1), support


@torch.no_grad()
def get(model, cfg, ep, indices, rows, asks, seed, tape, offset, check=False):
    n = len(indices)
    nq = max(map(len, asks))
    lens = np.array([rows[ids, 1].max() + 1 for ids in asks])
    length = int((lens.max() + 31) // 32) * 32
    recs = [
        [(int(e), j + 1, k, *map(int, tape[offset[e] + k])) if k < lens[j] else None for k in range(length)]
        for j, e in enumerate(indices)
    ]
    c = T.tensors(D.gather(ep, recs, sensor=cfg["memory"]["sensor"]), DEV)
    slots = torch.as_tensor(
        np.stack([np.pad(v, (0, nq - len(v)), constant_values=-1) for v in asks]), device=DEV
    )
    use = slots >= 0
    times = torch.as_tensor(rows[:, 1], device=DEV)[slots.clamp_min(0)] * use
    den = model.denoiser
    mem = den.place
    b = model.belief
    motion, address = [z.to(DEV) for z in interface()]
    acts = torch.as_tensor(CTRL[:, :4], device=DEV)
    delta = motion[acts].cumsum(1)
    poses = torch.cat([torch.zeros_like(delta[:1, 0]), delta[:, 2], delta[:, 3]], 0)
    index = torch.arange(n, device=DEV)[:, None]
    i, j = index.expand_as(times)[use], times[use]

    def run_world(c):
        obs = model.perception(c["frames"], c["fixation"])
        prior, rs = model.record.scan(obs.p, c["first"], model.record.zero(n, DEV))
        tokens = b.tokens(b.percept_embed(obs, rs), *(c[k] for k in ("reward", "terminated", "action")))
        y, _ = b(tokens, b.initial(n, DEV))
        bp = y[:, 1::2]
        bc = b.memory(torch.cat([torch.zeros_like(bp[:, :1]), bp[:, :-1]], 1))

        def pad(x):
            return torch.cat([x[:, :1].expand(-1, 8, *x.shape[2:]), x], 1)

        pos, ts, fix, uid, ok, cmd = [
            pad(c[k]) for k in ("position", "ts", "fixation", "episode", "valid", "prev_action")
        ]
        ok[:, :8] = False
        run = mem.run(mem.empty(n, 8, DEV), pos, ts, fix, uid, ok, 8)
        saved = {}
        orig = mem.solve

        def capture(s, *args, **kwargs):
            value = orig(s, *args, **kwargs)
            saved[s] = value[2]
            return value

        mem.solve = capture
        try:
            M.place_context(
                den,
                tuple(pad(x) for x in obs.parts()),
                cmd,
                (pad(bc), pad(prior)),
                fix,
                uid,
                ok,
                run,
                cfg,
                gen=torch.Generator(device=DEV).manual_seed(seed),
                pos=pos,
            )
        finally:
            mem.solve = orig
        position = c["position"][index, times]
        planned = (position[:, :, None] + poses).flatten(1, 2)
        time = (times + 8).repeat_interleave(len(poses), 1)
        map_, support = virtual(mem, run, saved, time, planned, use.repeat_interleave(len(poses), 1))
        map_ = map_.reshape(n, nq, len(poses), 81, -1)[use]
        support = support.reshape(n, nq, len(poses), 81)[use]
        actual = torch.cat([run.reads[k][i, j + 8, :81] for k in range(4)], -1)
        sites = mem.location.world
        err = (actual[:, sites] - map_[:, 0, sites]).abs()
        assert err.max() < 0.025, (float(err.max()), float(err.mean()))
        cmd = address[acts[:, -1]]
        a = torch.arange(8, device=DEV)
        target = torch.stack([map_[:, 1 + a, cmd], map_[:, 9 + a, cmd]], 2)
        match = torch.stack([support[:, 1 + a, cmd], support[:, 9 + a, cmd]], 2)
        value = torch.cat([map_[:, 9:, :, :], support[:, 9:, :, None].float()], -1)
        # Previous actual motion command in the history, excluding the current command.
        act = c["action"].long().clamp_min(0)
        walk = motion[act].any(-1)
        t = torch.arange(length, device=DEV).expand_as(walk)
        last = torch.cat([torch.zeros_like(t[:, :1]), (walk * (t + 1)).cummax(1).values[:, :-1]], 1)
        face = act.gather(1, (last - 1).clamp_min(0))
        # Local, immediate experience is supervised from transitions only. No action from the future enters a policy.
        sel = (act == 5) & (last > 0) & (t + 1 < torch.as_tensor(lens, device=DEV)[:, None])
        aa, bb = sel.nonzero(as_tuple=True)
        q = address[face[aa, bb]]
        ix_vis, vis = aperture(mem, motion, address)
        return dict(
            index=slots[use],
            b=y[i, 2 * j],
            p=obs.p[i, j],
            g=obs.g[i, j],
            v=obs.v[i, j],
            fix=obs.fix[i, j],
            pos=position[use],
            current=actual,
            record=den.record_read(prior[i, j]),
            target=target,
            match=match,
            field=value,
            route=obs.p[i, j][:, ix_vis] * vis[None, :, :, None],
            prev=c["prev_action"][i[:, None], j[:, None] + torch.arange(-7, 1, device=DEV)],
            local_idx=torch.stack([aa, bb], 1),
            local_b=y[aa, 2 * bb],
            local_p=obs.p[aa, bb, q],
            local_v=obs.v[aa, bb],
            local_all=obs.p[aa, bb],
            local_r=c["reward"][aa, bb + 1],
            local_face=face[aa, bb],
            err=err.max(),
        )

    out = run_world(c)
    if check:
        new = {k: x.clone() for k, x in c.items()}
        first = times[:, 0]
        after = torch.arange(length, device=DEV)[None, :] > first[:, None]
        new["frames"][after] = 0
        new["action"][torch.arange(n, device=DEV), first] = 0
        new["position"][after] += 31
        new["reward"][after] = 1
        trial = run_world(new)
        gap = {
            k: float((out[k][j == first[i]].float() - trial[k][j == first[i]].float()).abs().max())
            for k in ("b", "p", "target", "field", "current", "record", "match")
        }
        print("future", gap, flush=True)
        assert max(gap.values()) < 0.025
        write("encoder_check", dict(maximum=gap, now=out["err"].item()))
    return {k: (v.half() if v.is_floating_point() else v).cpu().numpy() for k, v in out.items()}


def run(roles, batch):
    model, cfg, splits = make()
    emp, addr = interface()
    sensor, present = aperture(model.denoiser.place, emp.to(DEV), addr.to(DEV))
    save(
        "geometry",
        emp=emp.numpy(),
        address=addr.numpy(),
        sensor=sensor.cpu().numpy(),
        visible=present.cpu().numpy(),
    )
    for role in roles:
        test = role == "check"
        ep = splits["dev" if role == "dev" else "train"]
        if role == "dev":
            L = np.load(S.LABELS / "s0_dev_labels.npz")
            offset = np.r_[0, (L["ep_T"].astype(int) + 1).cumsum()[:-1]]
            tape = np.load(W / "s1/results.samples.npz")["gaze_history"]
        else:
            rr = np.load(PAST / "tape.npz")
            offset = rr["offset"]
            tape = CENTRES.numpy()[rr["window"]]
            assert (offset >= 0).all()
        rows = data(("valid" if test else role) + "_panel")["rows"]
        ids = np.unique(rows[:, 0])
        locs = {e: np.flatnonzero(rows[:, 0] == e) for e in ids}
        order = sorted(ids, key=lambda e: rows[locs[e], 1].max())
        if test:
            order = order[-batch:]
        tic = time.monotonic()
        for lo in range(0, len(order), batch):
            key = f"cache_{role}_{lo:04}"
            if not test and (OUT / (key + ".npz")).exists():
                continue
            use = order[lo : lo + batch]
            z = get(model, cfg, ep, use, rows, [locs[e] for e in use], 6131016 + lo, tape, offset, check=test)
            if not test:
                save(key, **z)
            if lo % (16 * batch) == 0:
                print(
                    role,
                    lo,
                    len(order),
                    round(time.monotonic() - tic, 1),
                    torch.cuda.max_memory_allocated() / 2**30,
                    float(z["err"]),
                )


if __name__ == "__main__":
    run(sys.argv[2:], int(sys.argv[1]))
