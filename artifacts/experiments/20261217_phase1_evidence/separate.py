"""Decompose each real supported read. No changes to past commands, context, belief or the rest of the field."""

from .common import torch, np, AM, cohort, info, npz, save, RUN, space, CK
from .capture import restore, state, tape
import time
import sys

CONDITIONS = [
    "F",
    "A",
    "B",
    "AB",
    "table",
    "table_A",
    "table_B",
    "table_AB",
    "clear",
    "latest_pose",
    "latest_table",
    "latest",
    "last_raw",
    "stale",
    "neutral",
    "fresh_ridge",
    "old_ridge",
    "strongest",
    "revision",
]


def parameters():
    ck = torch.load(CK, map_location="cpu", weights_only=False, mmap=True)
    vals = ck["model"]
    w0 = np.stack([vals[f"denoiser.place.stores.{s}.W2_0"].numpy() for s in range(4)]).reshape(4, 82, 16, -1)
    return w0, ck["cfg"]["memory"]["lambda"], vals["denoiser.place.location.W"].numpy()


def trace(grid, t, slot):
    x = grid["pos"][t] + AM.OFF[slot]
    rel = x - grid["pos"][: t + 1]
    indices = 31 + rel @ [9, 1]
    geom = (np.abs(rel) <= [3, 4]).all(1) & (indices != 31)
    j = np.where(geom)[0]
    clear = geom.copy()
    clear[j] = grid["grid"].reshape(-1, 63)[j, indices[j]] == 0
    a = np.where(clear)[0]
    cls = grid["view"].reshape(-1, 63)[a, indices[a]]
    assert a[-1] == t and len(a) > 1 and cls[-1] == cls[-2] and a[-1] - a[-2] > 8
    change = np.where(cls[1:] != cls[:-1])[0]
    return dict(
        times=a,
        types=cls,
        sources=indices,
        visible=geom,
        clean=clear,
        tau=int(a[change[-1] + 1]) if len(change) else -1,
        old=int(cls[change[-1]]) if len(change) else -1,
        previous=a[change[-1]] if len(change) else a[0],
        last=a[-2],
        truth=int(cls[-1]),
        pos=x,
    )


def project(grid, t, slot, boundary, snap, hist, params, seq, j, ctrl):
    w0, lam, basis = params
    z = trace(grid, t, slot)
    assert (z["old"] < 0) == ctrl
    x = z["pos"]
    src = z["sources"]
    end = t - 4
    pos = grid["pos"][:end]
    current = grid["pos"][t]
    visits, idx = np.unique(pos, axis=0, return_inverse=True)
    idx = idx.reshape(-1)
    key = hist["k"][:end].numpy().transpose(1, 0, 2).astype(float)
    amp = hist["w"][:end].numpy().T.astype(float)
    values = hist["v"][:end].view(end, 4, 82, 16).numpy()
    actual = snap["read"][:, slot].numpy()
    route = snap["route"]
    fact = {k: actual.copy() for k in CONDITIONS}

    def raw(tick):
        return values[tick, :, src[tick], :].copy()

    latest = z["last"]
    last_raw = np.where(z["visible"][:end])[0][-1]
    fact.update(latest=raw(latest), last_raw=raw(last_raw), stale=raw(z["previous"]))
    encoded = restore(RUN / f"encoded_{snap['e']:04d}.pt")
    data = dict(
        j=j,
        ctrl=int(ctrl),
        episode=snap["e"],
        i=snap["i"],
        t=t,
        slot=slot,
        truth=z["truth"],
        old=z["old"],
        boundary=boundary,
        last=latest,
        delay=t - latest,
        before=z["previous"],
        post_count=np.sum(z["clean"][boundary:end]),
        location=x,
        distinct=len(visits),
        same_camera=(pos[latest] == current).all(),
        moved=(current != pos[-1]).any(),
        prior=encoded["p"][z["previous"], src[z["previous"]]].numpy(),
        true_p=encoded["p"][t, slot].numpy(),
        true_v=encoded["v"][t].numpy(),
        prev_p=encoded["p"][latest, src[latest]].numpy(),
        prev_v=encoded["v"][latest].numpy(),
        before_v=encoded["v"][z["previous"]].numpy(),
        dark=0,
        old_raw=last_raw,
        latest_sharp=0,
        stable_control=int(seq),
        source=src[latest],
    )
    a = np.maximum(0, encoded["fix"][latest].numpy())
    data["latest_sharp"] = int((np.abs(np.divmod(src[latest], 9) - a) <= 1).all())
    data["dark"] = int(grid["night"][t])
    rows = np.flatnonzero(route["dst"].numpy() == slot) if route else np.zeros(0, int)
    aux = dict(
        n=len(rows),
        n_A=0,
        n_B=0,
        n_unclassified=0,
        covered=0,
        mismatch=0,
        A=0.0,
        B=0.0,
        A_mass=0.0,
        B_mass=0.0,
        old_total=0.0,
        neff=0.0,
        capture_error=0.0,
        alpha_error=0.0,
        decomp_rms=0.0,
        decomp_peak=0.0,
        inverse_error=0.0,
        xfer_abs=0.0,
        self_gain=0.0,
        post_mass=0.0,
        change_age=t - boundary,
        stale_same=0.0,
        other_abs=0.0,
        native_top_age=-1,
    )
    donorlog = []
    if len(rows):
        # The router's timestamp is recovered from the actual log-age feature.
        ages = np.rint(np.exp(route["feat"].numpy()[rows, 1])).astype(int)
        ticks = t - ages
        dest = route["src"].numpy()[rows]
        alpha = route["alpha"].numpy()[rows].astype(float)
        pts = pos[ticks]
        assert ticks.min() >= 0 and ticks.max() < end and len(np.unique(pts, axis=0)) == len(pts)
        assert np.all([np.max(np.flatnonzero(idx == idx[k])) == k for k in ticks])
        assert abs(alpha.sum() - 1) < 2e-5
        alpha /= alpha.sum()
        matches = z["visible"][ticks] & (src[ticks] == dest)
        aux["mismatch"] = np.sum(~matches)
        P = snap["P"].numpy()
        W = snap["W"].numpy().reshape(4, 82, 16, -1)
        query = key[:, ticks, :]
        # Recover each write's coefficient at each queried address in the exact carried precision.
        pq = P @ query.transpose(0, 2, 1)
        K = key @ pq
        mix = amp[:, :, None] * K
        # A check on each queried column of the precision inverse.
        residual = lam * pq + key.transpose(0, 2, 1) @ mix - query.transpose(0, 2, 1)
        aux["inverse_error"] = np.max(abs(residual))
        direct = np.einsum("svcd,svd->svc", W[:, dest], query)
        reconstruct = lam * np.einsum("svcd,sdv->svc", w0[:, dest], pq)
        # Sum writes at the donor's own SCREEN slot over all source poses. Never use the query image.
        for b, c in enumerate(dest):
            reconstruct[:, b] += np.einsum("st,tsc->sc", mix[:, :, b], values[:, :, c])
        delta = direct - reconstruct
        aux.update(
            capture_error=np.max(abs((direct * alpha[None, :, None]).sum(1) - actual)),
            decomp_rms=np.sqrt(np.mean(delta**2)),
            decomp_peak=np.max(abs(delta)),
            neff=1 / np.sum(alpha**2),
        )
        rawtable = np.zeros_like(direct)
        clean_table = np.zeros_like(direct)
        revise = direct.copy()
        mean_edited = np.zeros_like(direct)
        pre_only = []
        mixed = []
        fresh = []
        old = []
        for b, (k, c) in enumerate(zip(ticks, dest)):
            own = np.where(idx == idx[k])[0]
            pre = own[own < boundary]
            post = own[own >= boundary]
            cpre = pre[z["clean"][pre]]
            cpost = post[z["clean"][post]]
            obsolete = bool(matches[b] and len(cpre) and not len(post))
            dual = bool(matches[b] and len(cpre) and len(cpost))
            pre_only.append(obsolete)
            mixed.append(dual)
            fresh.append(bool(matches[b] and len(cpost)))
            old.append(len(cpre) > 0 and matches[b])

            def average(sub):
                weights = amp[:, sub]
                return np.einsum("st,tsc->sc", weights, values[sub, :, c]) / weights.sum(1, keepdims=True)

            vm = average(own)
            rawtable[:, b] = vm
            mean_edited[:, b] = vm
            clean_table[:, b] = average(cpost) if len(cpost) else vm
            er = amp[:, pre].sum(1) / amp[:, own].sum(1)
            if dual:
                target = average(cpost)
                shift = target - average(pre)
                # delta Wq = sum_i (v'_i-v_i) w_i k_i^T P q. All other slots and precisions retained.
                revise[:, b] += mix[:, pre, b].sum(1)[:, None] * shift
                mean_edited[:, b] += er[:, None] * shift
            same = mix[:, own, b].sum(1)
            other = np.abs(mix[:, :, b]).sum(1) - np.abs(mix[:, own, b]).sum(1)
            aux["self_gain"] += alpha[b] * same.mean()
            aux["other_abs"] += alpha[b] * other.mean()
            aux["xfer_abs"] += alpha[b] * abs(mix[:, pre, b]).sum(1).mean()
            if dual:
                aux["B_mass"] += alpha[b] * er.mean()
            if k == latest:
                aux["stale_same"] = er.mean()
            aux["old_total"] += alpha[b] * er.mean()
            donorlog.append(
                [
                    j,
                    int(ctrl),
                    k,
                    c,
                    alpha[b],
                    int(obsolete),
                    int(dual),
                    len(own),
                    len(cpre),
                    len(cpost),
                    er.mean(),
                    same.mean(),
                    other.mean(),
                    int(matches[b]),
                ]
            )
        aux.update(
            n_A=sum(pre_only),
            n_B=sum(mixed),
            covered=sum(fresh),
            A_mass=alpha[pre_only].sum(),
            post_mass=alpha[fresh].sum(),
            n_unclassified=len(ticks) - sum(pre_only) - sum(fresh),
            native_top_age=ages[alpha.argmax()],
        )
        aux["A"] = int(any(pre_only) and any(fresh))
        aux["B"] = int(any(mixed))
        aux["alpha_error"] = abs(alpha.sum() - 1)
        assert len(set(dest[matches])) == matches.sum()

        def weighted(h, ok):
            if not np.any(ok):
                return actual
            return np.einsum("v,svc->sc", alpha[ok] / alpha[ok].sum(), h[:, ok, :])

        allrows = np.ones(len(alpha), bool)
        keep = ~np.asarray(pre_only) if any(fresh) else allrows
        fact.update(
            A=weighted(direct, keep) if aux["A"] else actual,
            B=actual + weighted(revise - direct, allrows) if aux["B"] else actual,
            AB=weighted(revise, keep)
            if aux["A"]
            else (actual + weighted(revise - direct, allrows) if aux["B"] else actual),
            table=weighted(rawtable, allrows),
            table_A=weighted(rawtable, keep),
            table_B=weighted(mean_edited, allrows),
            table_AB=weighted(mean_edited, keep),
            clear=weighted(clean_table, fresh),
            latest_pose=direct[:, ticks.argmax()],
            latest_table=mean_edited[:, ticks.argmax()],
            fresh_ridge=weighted(direct, fresh),
            old_ridge=weighted(direct, old),
            strongest=direct[:, alpha.argmax()],
            revision=actual + weighted(revise - direct, keep) if aux["B"] else actual,
        )
    data.update(aux)
    return {**data, **{k: v.astype("f") for k, v in fact.items()}}, donorlog


def run(grids, meta, g, params, light, offset):
    group = meta["rows"][:, 5]
    dataset = []
    log = []
    tic = time.monotonic()
    for j in np.where(group == g)[0]:
        seq = meta["rows"][j]
        i, c, e, t, role, _, _, _, _, stable = seq
        grid = grids[e]
        grid["night"] = light[offset[e] : offset[e] + len(grid["pos"])] < 0.5
        bnd = trace(grid, t, c)["tau"]
        assert bnd >= 1
        s = restore(state(i))
        h = restore(tape(e))
        for cc, ctrl in [(c, False), (stable, True)]:
            if cc == -1:
                continue
            v, rows = project(grid, t, cc, bnd, s, h, params, stable, j, ctrl)
            v["second"] = role
            dataset.append(v)
            log.extend(rows)
    data = {key: np.stack([d[key] for d in dataset]) for key in dataset[0]}
    save(f"patch_{g:02}", **data)
    save(f"weights_{g:02}", rows=np.array(log))
    info(
        "group",
        g,
        len(dataset),
        "address mismatches",
        data["mismatch"].sum(),
        "rms",
        data["decomp_rms"].max(),
        "capture",
        data["capture_error"].max(),
        "P err",
        data["inverse_error"].max(),
        round(time.monotonic() - tic, 2),
    )


def main():
    labels = cohort()
    grids = AM.G.episode_grids(labels)
    params = parameters()
    meta = npz("panel")
    offset = np.r_[0, np.cumsum(labels["ep_T"].astype(int) + 1)]
    pending = sorted(set(meta["rows"][:, 5]), reverse=True)
    for g in pending:
        if (RUN / f"patch_{g:02}.npz").exists():
            continue
        while not (RUN / f"group_{g:02}.npz").exists():
            if "--wait" not in sys.argv:
                return
            time.sleep(6)
        space()
        run(grids, meta, g, params, labels["s_light"], offset)


if __name__ == "__main__":
    main()
