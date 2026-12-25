"""Probe read versus use at matching times. Only the factual context advances the real four banks."""

from .core import T, D, S, Q, W, M, np, torch, OLD, sys, time, restore, save, log, RUN, cat
from saccade.eval import ap1, ap1_replay as replay
from .capture import timeline

DEV = torch.device("cuda")
ARMS = ["native", "latest", "first", "snapshot", "empty"]


def setup():
    L = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    f = np.load(W / "s1/results.samples.npz")
    e = f["episode"]
    t = f["time"]
    truth, m = Q.panels(L, e, t)
    changed = m["archive_after_seen_change"]
    assert changed[:4096].sum() == 310
    original = np.flatnonzero(changed[:4096].any(-1))
    rest = np.array([j for j in np.flatnonzero(changed.any(-1)) if e[j] not in set(e[original])])
    gen = np.random.default_rng(56215)
    new = np.array([gen.choice(rest[e[rest] == ep]) for ep in np.unique(e[rest])])
    if len(new) > 220:
        new = gen.choice(new, 220, replace=False)
    idx = np.r_[original, new]
    # The archive uses distinct real queries in the control set. Keep all matching rows in the reported numerator.
    a = np.stack([e[idx], t[idx], idx >= 4096, idx], 1)
    save(
        "reroute",
        rows=a,
        y=truth[idx],
        changed=changed[idx],
        stable=m["stable_archive"][idx] & ~changed[idx],
        unseen=m["unseen"][idx],
        recent=m["recent"][idx],
        clear=m["clear"][idx],
    )
    log(len(original), len(new), int(changed[idx].sum()))


@torch.no_grad()
def variants(m, bank, ix, position, pos, time, raw, ge, chosen=None):
    mem = m.denoiser.place
    b = len(ix)
    cells = ge["cells"]
    anchor = []
    last = []
    mask = []
    for row in ix.cpu().tolist():
        new, old, first, *_ = timeline(
            position[row, : time + 1],
            np.array([time]),
            dict(delta=ge["offset"], offset=ge["offset"], cells=cells),
            mem.window + 1,
        )
        good = (old[0] >= 0) & (time - new[0] // len(cells) > 8)
        last.append(old[0])
        anchor.append(first[0])
        mask.append(good)
    sel = np.stack(mask)
    r, k = np.where(sel)
    dst = torch.tensor(cells[k], device=DEV)
    a = torch.tensor(r, device=DEV)
    query = mem.location.phase(pos)[:, 0]
    baseline = torch.stack(
        [mem.feature(s, query) @ store.W2_0.T for s, store in enumerate(mem.stores)], 1
    ).reshape(b, 4, M.SLOTS, mem.c)
    z = torch.stack([v[ix, 0] for v in bank.values], 1).unflatten(-1, (M.SLOTS, mem.c))
    rows = {"native": z, "empty": z.clone()}
    rows["empty"][a, :, dst] = baseline[a, :, dst]
    donors = (("first", anchor), ("latest", last)) if chosen is None else (("learned", chosen),)
    for key, locations in donors:
        times, sl = np.divmod(np.stack(locations)[r, k], len(cells))
        assert (time - times > 8).all()
        src = torch.tensor(cells[sl], device=DEV)
        positions = position[ix.cpu().numpy()[r], times]
        phase = mem.location.phase(torch.tensor(positions, device=DEV))
        # Read the current weights. Editing a slot never updates a writer.
        result = z.clone()
        for lane in range(b):
            ind = np.flatnonzero(r == lane)
            if not len(ind):
                continue
            groups = []
            for s in range(4):
                v = mem.feature(s, phase[ind]) @ bank.W[ix[lane], s].T
                groups.append(v.unflatten(-1, (M.SLOTS, mem.c))[torch.arange(len(ind)), src[ind]])
            result[lane, :, dst[ind]] = torch.stack(groups, 0)
        rows[key] = result
        if key == "latest":
            snap = z.clone()
            snap[a, :, dst] = raw[times, ix.cpu().numpy()[r], :, cells[sl]].to(DEV)
            rows["snapshot"] = snap
    return rows, sel


@torch.no_grad()
def run(quick, continuous=False, final=False, broad=False):
    if broad:
        assert not continuous
        final = True
    torch.cuda.set_per_process_memory_fraction(0.29)
    m, cfg, _ = OLD.make()
    ck = torch.load(W / "ckpt_10.pt", mmap=True, weights_only=False, map_location="cpu")
    ev = ap1.Evaluation(ck, RUN / "unused", True, DEV)
    ev.eye = ev.rollout(m)
    r = S.load_reader(W / "s1/results.reader.pt", W / "ckpt_10.pt", "cuda")
    L = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    eps = S.episodes(L)
    starts = D.frame_offsets(eps)
    tape = np.load(W / "s1/results.samples.npz")["gaze_history"]
    table = restore("general" if broad else "reroute")["rows"]
    ids = {e: np.where(table[:, 0] == e)[0] for e in np.unique(table[:, 0])}
    H = {e: table[js, 1].max() + 1 for e, js in ids.items()}
    order = sorted(ids, key=H.get)
    ge = restore("camera")
    if continuous:
        from .feedback import Override

        controller = Override(ge)
    if final:
        learned = restore("general" if broad else "address")
        np.testing.assert_array_equal(learned["rows"], table)
    b = m.belief
    nlanes = 12
    tic = time.monotonic()
    if quick:
        order = order[:nlanes]
    for group in range(0, len(order), nlanes):
        path = (
            "broad" if broad else "rolling" if continuous else "tw" if final else "stale"
        ) + f"_{group:04d}"
        if (RUN / (path + ".npz")).exists() and not quick:
            continue
        games = order[group : group + nlanes]
        n = len(games)
        end = H[games[-1]]
        G = np.concatenate([ids[e] for e in games])
        if final and not broad and learned["same"][G].all():
            continue
        if continuous:
            controller.activate(games, m.denoiser.place, DEV)
        gt = table[G, 1]
        lane = np.repeat(np.arange(n), [len(ids[e]) for e in games])
        pre = b.initial(n, DEV)
        rec = m.record.zero(n, DEV)
        pred = torch.zeros(n, 1, 256, device=DEV)
        kv = m.denoiser.new_cache()
        uid = torch.arange(1, n + 1, device=DEV)[:, None]
        bank = M.PlaceStream(m.denoiser.place, n, DEV)
        # Host buffer holds only actually issued writes. Invalid padding has no future requests.
        raw = torch.empty(end, n, 4, M.SLOTS, m.denoiser.place.c)
        positions = np.zeros((n, end, 2), int)
        rows = []
        for left in range(0, end, 16):
            ticks = np.arange(left, min(left + 16, end))
            records = [
                [(int(e), i + 1, int(t), *tape[starts[e] + t]) if t < H[e] else None for t in ticks]
                for i, e in enumerate(games)
            ]
            c = T.tensors(D.gather(eps, records, sensor=cfg["memory"]["sensor"]), DEV)
            positions[:, ticks] = c["position"].cpu().numpy()
            ob = m.perception(c["frames"], c["fixation"])
            ri, after = m.record.scan(ob.p, c["first"], rec)
            rec = after[:, -1].clone()
            y, pre = b(b.tokens(b.percept_embed(ob, after), c["reward"], c["terminated"], c["action"]), pre)
            ctx = torch.cat([pred, y[:, 1::2]], 1)
            pred = ctx[:, -1:].clone()
            bm = b.memory(ctx[:, :-1])
            writes = []
            for j, t in enumerate(ticks):
                sl = slice(j, j + 1)
                pos = c["position"][:, sl]
                placeholder = torch.ones_like(pos)
                clock = torch.full_like(uid, int(t))
                bank.read(pos, clock, uid, placeholder)
                if continuous:
                    controller.update(bank, t)
                hit = np.where(gt == t)[0]
                if len(hit):
                    if writes:
                        raw[left:t] = torch.stack(writes).cpu()
                    ix = torch.tensor(lane[hit], device=DEV)
                    if continuous:
                        z = torch.stack([v[ix, 0] for v in bank.values], 1).unflatten(
                            -1, (M.SLOTS, m.denoiser.place.c)
                        )
                        alternatives = {"read": z}
                        sel = np.ones(len(ix), bool)
                    else:
                        alternatives, sel = variants(
                            m,
                            bank,
                            ix,
                            positions,
                            pos[ix],
                            int(t),
                            raw,
                            ge,
                            learned["selected"][G[hit]] if final else None,
                        )
                        if final:
                            del alternatives["empty"]
                    outs = dict(idx=G[hit], edit=sel)
                    if broad:
                        np.testing.assert_array_equal(sel, learned["selected"][G[hit]] >= 0)
                    for key, values in alternatives.items():
                        if broad and key == "learned" and not sel.any():
                            torch.testing.assert_close(values, alternatives["native"], rtol=0, atol=0)
                            for field in ["draw", "kind", "cost"]:
                                outs[key + "_" + field] = outs["native_" + field]
                            continue
                        kind = []
                        error = []
                        temp = replay.pick_bank(bank, ix, placeholder[ix])
                        temp.values = [values[:, s].flatten(-2)[:, None] for s in range(4)]
                        responses = []
                        for draw in range(2):
                            seed = int(1257000 + group * 10000 + t * 3 + draw)
                            o = replay.draw(
                                ev,
                                m,
                                replay.pick_cache(kv, ix),
                                temp,
                                c["prev_action"][ix, sl],
                                ctx[ix, sl],
                                ri[ix, sl],
                                seed,
                            )
                            x = torch.cat(
                                [o["p"][:, :63].float(), o["v"][:, None, :].float().expand(-1, 63, -1)], -1
                            )
                            categories = r(x.flatten(0, 1))
                            responses.append(categories["terr"].argmax(-1).view(len(ix), 63).cpu().numpy())
                            if broad:
                                kind.append(categories["kind"].argmax(-1).view(len(ix), 63).cpu().numpy())
                                error.append(
                                    (o["p"].float() - ob.p[ix, j].float())
                                    .square()
                                    .mean((-2, -1))
                                    .cpu()
                                    .numpy()
                                )
                        outs[key + "_draw"] = np.stack(responses, 1)
                        if broad:
                            outs[key + "_kind"] = np.stack(kind, 1)
                            outs[key + "_cost"] = np.stack(error, 1)
                            continue
                        outs[key + "_store"] = (
                            values[:, :, :63].transpose(1, 2).flatten(-2).half().cpu().numpy()
                        )
                    rows.append(outs)
                kv = M.context_pass(
                    m.denoiser,
                    tuple(z[:, sl] for z in ob.parts()),
                    c["prev_action"][:, sl],
                    (bm[:, sl], ri[:, sl]),
                    ob.fix[:, sl],
                    kv,
                    cfg,
                    ap1.generator(DEV, int(1700700 + group * 10000 + t)),
                    place=bank,
                    pos=pos,
                )
                w = bank.pending[-1][0]
                writes.append(
                    torch.stack([slot[1][:, 0] for slot in w], 1).unflatten(-1, (M.SLOTS, m.denoiser.place.c))
                )
            raw[left : left + len(ticks)] = torch.stack(writes).cpu()
        o = cat(rows)
        np.testing.assert_array_equal(np.sort(o["idx"]), np.sort(G))
        if not quick:
            save(path, **o)
        log(
            group,
            len(order),
            end,
            round(time.monotonic() - tic, 1),
            round(torch.cuda.max_memory_allocated() / 2**30, 2),
        )
        del raw, bank


if __name__ == "__main__":
    if "--select" in sys.argv:
        setup()
    else:
        run(
            "--smoke" in sys.argv, "--rolling" in sys.argv, "--temporal" in sys.argv, "--ordinary" in sys.argv
        )
