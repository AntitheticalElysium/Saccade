"""Are we reading a motion command shortcut? Score wall interactions and old addresses separately."""

import sys
import json

import torch
import numpy as np

import addresses as A
import data_view as D
import grade as G
import optics as O


def assess(step, d, actual, depth):
    log = (d / depth.clamp(min=0.01)).log()
    ok = depth < 25

    def rate(x, v):
        return G.ci(((x.float() * v).flatten(1).sum(1) / v.flatten(1).sum(1).clamp(min=1)).numpy())

    errors = {
        "finite_in25": rate(log.abs() < np.log(1.25), ok),
        "all_in25": rate(log.abs() < np.log(1.25), torch.ones_like(ok)),
        "finite_factor2": rate(log.abs() > np.log(2), ok),
        "finite_factor4": rate(log.abs() > np.log(4), ok),
        "log_abs": rate(log.abs(), ok),
    }
    # Frame prediction error from the estimated alignment. Every pixel counts,
    # including points outside the source footprint (use the unwarped pixel).
    one = []
    for group in D.SPLIT["dev"]:
        x = G.read(group, "rgb")
        for j in range(len(x)):
            k = (group - 2) * 24 + j
            frame = x[j, :, :, 1::3, 1::3].float() / 255.0
            yy, valid = O.warp(frame[:-1], d[k, 1:].view(-1, 9, 9), step[k, 1:])
            pred = torch.where(valid[:, None], yy, frame[:-1])

            def mae(a):
                return float((a - frame[1:]).abs().mean())

            one.append([mae(frame[:-1]), mae(pred), float(valid.float().mean())])
    for k, v in zip(["copy_error", "warp_error", "overlap"], np.asarray(one).T):
        errors[k] = G.ci(v)
    with np.load(A.panel) as f:
        mm, t, a = (f["move_" + n].astype(int) for n in ("maze", "t", "recorded"))
        ids = ((f["mazes"][:, 0].astype(int) - 2) * 24 + f["mazes"][:, 1].astype(int))[mm]
        k = np.arange(len(t))
        q, free = f["move_motion"][k, a], f["move_motion_no_walls"][k, a]
        pred = step[ids, t + 1].numpy()
        np.testing.assert_allclose(q, actual[ids, t + 1].numpy(), rtol=0, atol=1e-4)
        err = np.linalg.norm(pred[:, :2] - q[:, :2], axis=1)
        change = np.linalg.norm(q[:, :2] - free[:, :2], axis=1)
        moving = np.linalg.norm(free[:, :2], axis=1) > 0.1
        fresh = ~f["move_against"].astype(bool)
        rows = {}
        for name, mask in [
            ("open", fresh & moving & (change < 1.0e-6)),
            ("first", fresh & moving & (change > 0.05)),
            ("other", ~fresh & moving & (change > 0.05)),
            ("all", np.ones(len(err), dtype=bool)),
        ]:
            if not mask.any():
                continue
            on = ids[mask]

            def grouped(x):
                sums = np.bincount(on, x[mask], minlength=96)
                n = np.bincount(on, minlength=96)
                cuts = np.random.default_rng(1326).integers(96, size=(5000, 96))
                est = sums[cuts].sum(1) / n[cuts].sum(1).clip(1)
                return [float(sums.sum() / n.sum()), *np.quantile(est, [0.025, 0.975])]

            rows[name] = {
                "n": int(mask.sum()),
                "maps": len(np.unique(on)),
                "error": grouped(err),
                "true_held": grouped(change),
                "false_speed": grouped(
                    np.linalg.norm(pred[:, :2], axis=-1) - np.linalg.norm(q[:, :2], axis=-1)
                ),
            }
    errors["motions"] = rows
    return errors


def main(labels):
    u0, d0 = A.truth()
    ref = G.judge_data(0)[1]
    # A strong static baseline given true range statistics on different mazes.
    template = torch.quantile(ref.flatten(0, 1)[::4], 0.5, dim=0)

    def where(label, u, d, q=None):
        scores = A.use(label, u, d, q)
        return scores

    for label in labels:
        result = {}
        if label == "benchmark":
            result["exact"] = where("exact", u0, d0)
            result["fixed"] = where("fixed", u0, template.expand_as(d0))
            result["copy"] = where("copy", torch.zeros_like(u0), template.expand_as(d0))
            result["exact_physical"] = assess(u0, d0, u0, d0)
            result["fixed_physical"] = assess(u0, template.expand_as(d0), u0, d0)
        else:
            u, d = A.predictions(label)
            factor = json.loads((D.HOME / f"dev_{label}.json").read_text())["scale"]
            raw = (d / d0).log()
            yes = d0 < 25
            result["unaligned_in25"] = G.ci(
                (((raw.abs() < np.log(1.25)) & yes).sum((1, 2)) / yes.sum((1, 2))).numpy()
            )
            raw_error = (u[:, 1:, :2] - u0[:, 1:, :2]).norm(dim=-1).mean(1)
            result["unaligned_step"] = G.ci(raw_error.numpy())
            u[..., :2] *= factor
            d *= factor
            result["physical"] = assess(u, d, u0, d0)
            result["observed"] = where(label, u, d)
            result["only_depth"] = where(label + "-d", u0, d)
            result["only_motion"] = where(label + "-u", u, d0)
            result["wrong_depth"] = where(label + "-wrong", u0, d.roll(2, 0))
            if label.startswith(("masked", "residual")):
                from calibrate import alternatives

                net = G.fetch(label)
                before, blind = zip(*alternatives(net))

                def moved(v):
                    a = torch.cat([torch.zeros(len(v), 1, 3), torch.stack(list(v))], 1)
                    a[..., :2] *= factor
                    return a

                prior = moved(before)
                result["before"] = where(label + "-prior", u, d, prior)
                result["prior_only"] = where(label + "-command", prior, d)
                result["prior_physical"] = assess(prior, d, u0, d0)
                if label.startswith("masked"):
                    v = moved(blind)
                    extrapolated = v.roll(1, 1)
                    extrapolated[:, 0] = 0
                    result["hidden_commands"] = where(label + "-rgb", v, d, extrapolated)
                    result["blind_physical"] = assess(v, d, u0, d0)
                    result["blind64"] = G.score(v, d, (u0, d0, None, None))["pos64"].mean()
            if label.startswith(("both", "video")):
                # Maintain estimated posterior poses. Query before the next frame using
                # only what is available. For a camera by itself extrapolate momentum.
                if label.startswith("both"):
                    src = "action_2401_2400"
                    v, _ = A.predictions(src)
                    # Separate models use independent gauges. An empirical conversion
                    # based only on their output on the fitting stream, never test truth.
                    m = G.fetch(src)
                    n = G.fetch(label)
                    vas, _ = G.infer(m, 10, cache=src)
                    uas, _ = G.infer(n, 10, cache=label)
                    mult = float(
                        uas[..., :2].norm(dim=-1).mean() / vas[..., :2].norm(dim=-1).mean().clamp_min(1e-6)
                    )
                    v[..., :2] *= factor * mult
                    result["relative_scale"] = mult
                else:
                    v = u.roll(1, 1)
                    v[:, 0] = 0
                result["before"] = where(label + "-prior", u, d, v)
        (D.HOME / f"address_{label}.json").write_text(
            json.dumps(result, indent=1, allow_nan=False, default=lambda a: a.item()) + "\n"
        )


if __name__ == "__main__":
    main(sys.argv[1:])
