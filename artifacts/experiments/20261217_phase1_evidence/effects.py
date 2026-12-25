"""Repeated paired physical draws. The independent unit is a game, not a noise tape or a site."""

from .common import K, RUN, SEED, np, torch, npz, samples, info, reader, report, save
from .capture import restore, state
from .draw import MAIN, STABLE
from .separate import CONDITIONS
import sys


def merged(keys):
    return {k: np.concatenate([d[k] for d in keys]) for k in keys[0]}


def stats(e, mask, x, y=None, draws=4000):
    ids, idx = np.unique(e, return_inverse=True)
    den = np.bincount(idx, weights=mask)
    n = len(den)
    if not den.sum():
        return None

    def total(v):
        return np.bincount(idx, weights=np.where(mask, v, 0))

    a = total(x)
    b = 0 if y is None else total(y)
    result = dict(n=int(den.sum()), games=int((den > 0).sum()), mean=a.sum() / den.sum())
    if y is not None:
        result.update(reference=b.sum() / den.sum(), difference=(a - b).sum() / den.sum())
    u = a - b
    if (den > 0).sum() >= 2:
        rng = np.random.default_rng(SEED)
        pick = rng.integers(n, size=(draws, n))
        dose = den[pick].sum(1)
        v = u[pick].sum(1)[dose > 0] / dose[dose > 0]
        result["ci95"] = np.quantile(v, [0.025, 0.975])
    return result


class Cluster:
    def __init__(self, e, mask, reps=4000):
        ids, idx = np.unique(e, return_inverse=True)
        self.idx = idx
        self.mask = mask.astype(float)
        self.den = np.bincount(idx, weights=self.mask)
        self.n = int(self.den.sum())
        self.games = int((self.den > 0).sum())
        n = len(ids)
        if self.n:
            j = np.random.default_rng(SEED).integers(n, size=(reps, n))
            m = np.bincount((j + np.arange(reps)[:, None] * n).flatten(), minlength=reps * n).reshape(reps, n)
            r = m @ self.den
            self.coeff = m[r > 0, :] / r[r > 0, None]

    def calc(self, x, ref=None):
        if not self.n:
            return None

        def total(a):
            return np.bincount(self.idx, weights=self.mask * a)

        p = total(x)
        out = dict(n=self.n, games=self.games, mean=p.sum() / self.n)
        if ref is not None:
            other = total(ref)
            p = p - other
            out.update(reference=other.sum() / self.n, difference=p.sum() / self.n)
        if self.games > 1:
            boot = self.coeff @ p
            out.update(
                ci95=np.quantile(boot, [0.025, 0.975]), ci_family=np.quantile(boot, [0.05 / 6, 1 - 0.05 / 6])
            )
        return out


def combine(ctrl, partial=False):
    meta = npz("panel")
    nms = STABLE if ctrl else MAIN
    rows = []
    visits = []
    for g in sorted(set(meta["rows"][:, 5]), reverse=True):
        if partial and not (RUN / f"draw_{g:02d}.npz").exists():
            continue
        x = npz(f"patch_{g:02d}")
        keep = x["ctrl"] == int(ctrl)
        if keep.sum() == 0:
            continue
        arm = npz(f"draw_{g:02d}")[f"z{int(ctrl)}"]
        assert arm.shape == (keep.sum(), len(nms), K + 1, 49)
        rows.append({k: v[keep] for k, v in x.items()})
        visits.append(arm)
    d = merged(rows)
    allz = np.concatenate(visits)
    if not partial:
        assert (
            len(set(d["j"])) == len(allz) == (np.sum(meta["rows"][:, 9] != -1) if ctrl else len(meta["rows"]))
        )
    z = {k: allz[:, i] for i, k in enumerate(nms)}
    np.testing.assert_array_equal(d["truth"], meta["truth"][d["j"], d["slot"]])
    d["other"] = meta["masks"][d["j"]].sum(1) - 1
    return d, z


@torch.no_grad()
def values(d, z, r):
    y = d["truth"]
    prior = d["old"]
    res = {}
    for k, x in z.items():
        assert np.isfinite(x).all()
        p = x[:, :, :32].reshape(len(y), K + 1, 2, 16)
        v = x[:, :, 32:48].reshape(len(y), K + 1, 2, 8)
        features = torch.as_tensor(np.concatenate([p, v], 3)).half()
        logits = r(features)["terr"]
        prob = logits.softmax(-1).numpy()
        pred = logits.argmax(-1).numpy()
        good = pred == y[:, None, None]
        wrong = pred == prior[:, None, None]
        ref_prob = np.take_along_axis(prob, y[:, None, None, None], axis=3)[..., 0]
        err = np.square(p - d["true_p"][:, None, None, :]).mean(3)
        score = np.log(ref_prob.clip(1.0e-30))
        alt = x[:, :, 48] / d["other"][:, None]
        res[k] = dict(
            hit=good[:, :K, 1],
            old=wrong[:, :K, 1],
            truth_prob=ref_prob[:, :K, 1],
            mse=err[:, :K, 1],
            logp=score[:, :K, 1],
            first=good[:, :K, 0],
            first_mse=err[:, :K, 0],
            first_prob=ref_prob[:, :K, 0],
            other=alt[:, :K],
            same=good[:, -1, 1],
            hard=pred[:, :, 1],
            early=pred[:, :, 0],
        )
    return res


def measure(d, res, pop, ctrl):
    e = d["episode"]
    enabled = pop
    eids = e[enabled]

    def v(arm, metric):
        x = res[arm][metric][enabled].astype(float)
        return x.mean(1) if x.ndim == 2 else x

    cluster = Cluster(eids, np.ones(len(eids), bool), 10000)
    out = {}
    for field in (
        "hit",
        "old",
        "truth_prob",
        "mse",
        "logp",
        "first",
        "first_mse",
        "first_prob",
        "other",
        "same",
    ):
        y = {k: v(k, field) for k in res}
        a, b, c, f = [y[k] for k in ("A", "B", "AB", "F")]
        w = dict(
            A_marginal=cluster.calc((a + c) / 2, (f + b) / 2),
            B_marginal=cluster.calc((b + c) / 2, (f + a) / 2),
            interaction=cluster.calc(c - a, b - f),
            A_vs_B=cluster.calc(a, b),
        )
        w.update({k: cluster.calc(p, f) for k, p in y.items()})
        for lhs, rhs in [
            ("table_AB", "AB"),
            ("table_AB", "table"),
            ("clear", "table_AB"),
            ("latest", "clear"),
            ("latest", "stale"),
            ("latest", "latest_pose"),
            ("clear", "neutral"),
            ("clear_no_record", "clear"),
            ("clear_no_recent", "clear"),
            ("table_B", "table"),
            ("table_A", "table"),
            ("latest_pose", "strongest"),
        ]:
            if lhs in y and rhs in y:
                w[lhs + "_vs_" + rhs] = cluster.calc(y[lhs], y[rhs])
        if "table_B" in y:
            w["B_on_table"] = cluster.calc(
                (y["table_AB"] + y["table_B"]) / 2, (y["table"] + y["table_A"]) / 2
            )
            w["A_on_table"] = cluster.calc(
                (y["table_AB"] + y["table_A"]) / 2, (y["table"] + y["table_B"]) / 2
            )
        out[field] = w
    for tag in (
        "A",
        "B",
        "AB",
        "table",
        "table_AB",
        "clear",
        "latest",
        "stale",
        "neutral",
        "latest_pose",
        "whole_empty",
        "zero_record",
        "no_recent",
    ):
        if tag not in res:
            continue
        yes = res[tag]["hit"][enabled]
        ref = res["F"]["hit"][enabled]
        out.setdefault("switch", {})[tag] = dict(
            rescues=int((yes & ~ref).sum()),
            losses=int((~yes & ref).sum()),
            wins=int((yes.mean(1) > ref.mean(1)).sum()),
            worse=int((yes.mean(1) < ref.mean(1)).sum()),
            switches=int((res[tag]["hard"][enabled, :K] != res["F"]["hard"][enabled, :K]).sum()),
        )
    return out


def sanity(d, z, r):
    def probe(p, v):
        return r(torch.as_tensor(np.c_[p, v]).half())["terr"].argmax(1).numpy()

    y = d["truth"]
    i = d["i"]
    c = d["slot"]
    rec = {
        k: probe(d[a], d[b])
        for k, a, b in [
            ("actual", "true_p", "true_v"),
            ("last_sensor", "prev_p", "prev_v"),
            ("old_sensor", "prior", "before_v"),
        ]
    }
    x = samples()
    p, v = x["generated_p"][i, c], x["generated_v"][i]
    rec["original"] = probe(p, v)
    replayed = []
    lights = []
    for j, target_slot in zip(i, c):
        shot = restore(state(j))
        replayed.append(shot["pred"][target_slot].float().numpy())
        lights.append(shot["light"].float().numpy())
    rec["replay"] = probe(np.stack(replayed), np.stack(lights))
    rec["same"] = probe(z["F"][:, -1, 16:32], z["F"][:, -1, 40:48])
    rec["mismatch"] = np.mean(np.square(p - np.stack(replayed)), 1)
    rec["control"] = (
        np.array([np.max(abs(z["F"][k] - z["repeat"][k])) for k in range(len(y))])
        if "repeat" in z
        else np.zeros(len(y))
    )
    return rec


def readout(d, z, rec, mask):
    result = dict(n=int(mask.sum()), episodes=len(np.unique(d["episode"][mask])))
    for k, v in rec.items():
        if k in ("mismatch", "control"):
            continue
        result[k] = dict(
            hits=int((v[mask] == (d["old"][mask] if k == "old_sensor" else d["truth"][mask])).sum())
        )
    result.update(
        primary_disagree=int((rec["original"][mask] != rec["replay"][mask]).sum()),
        packed_disagree=int((rec["same"][mask] != rec["replay"][mask]).sum()),
        repeat_max=rec["control"][mask].max(),
        rms=np.sqrt(rec["mismatch"][mask].mean()),
    )
    for key in [
        "n",
        "A_mass",
        "B_mass",
        "old_total",
        "n_unclassified",
        "covered",
        "change_age",
        "delay",
        "distinct",
        "xfer_abs",
        "self_gain",
        "other_abs",
        "capture_error",
        "inverse_error",
        "decomp_rms",
        "decomp_peak",
    ]:
        vals = d[key][mask]
        result["donor_count" if key == "n" else key] = dict(
            mean=vals.mean(), median=np.median(vals), max=vals.max()
        )
    result.update(
        mismatch=int(d["mismatch"][mask].sum()),
        no_donor=int((d["n"][mask] == 0).sum()),
        no_fresh=int((d["covered"][mask] == 0).sum()),
        supports_A=int(((d["n_A"] > 0) & (d["covered"] > 0) & mask).sum()),
        supports_B=int(((d["n_B"] > 0) & mask).sum()),
        both_edits=int(((d["n_A"] > 0) & (d["n_B"] > 0) & mask).sum()),
    )
    return result


def run(partial):
    r = reader("cpu")
    out = {}
    quality = {}
    for ctrl in [False, True]:
        d, z = combine(ctrl, partial)
        d["stale_within_last_pose"] = d.pop("stale_same")
        rec = sanity(d, z, r)
        res = values(d, z, r)
        if "repeat" in res:
            np.testing.assert_array_equal(res["F"]["hard"], res["repeat"]["hard"])
        a = (d["n_A"] > 0) & (d["covered"] > 0)
        b = d["n_B"] > 0
        for k in ["A", "B", "AB"]:
            eligible = {"A": a, "B": b, "AB": a | b}[k]
            np.testing.assert_array_equal(res[k]["hard"][~eligible], res["F"]["hard"][~eligible])
        for j, key in enumerate(["primary", "separate"]):
            mask = d["second"] == j
            if not mask.any():
                continue
            label = ("stable_" if ctrl else "") + key
            row = measure(d, res, mask, ctrl)
            out[label] = row
            quality[label] = readout(d, z, rec, mask)
            info(
                label,
                mask.sum(),
                [
                    (k, round(row["hit"][k]["mean"], 4))
                    for k in ("F", "A", "B", "AB", "table", "table_AB", "latest", "stale")
                ],
            )
        if not partial:
            keep = {k: v for k, v in d.items() if k not in CONDITIONS}
            save(
                "raw" + ("_stable" if ctrl else ""),
                **keep,
                **{"probe_" + k: v for k, v in rec.items()},
                **{arm + "_" + k: v for arm, f in res.items() for k, v in f.items()},
            )
    if not partial:
        report("effects", out)
        report("quality", quality)
    else:
        info("partial quality", str(quality)[:425])


if __name__ == "__main__":
    run("--partial" in sys.argv)
