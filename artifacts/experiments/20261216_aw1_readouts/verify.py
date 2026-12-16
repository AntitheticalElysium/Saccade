"""Independent arithmetic and provenance checks. Emit a compact episode-paired receipt, no checkpoints."""

from .common import C, np, HERE, OUT, log, archive, dump
import hashlib


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def label(x, codes):
    a = (x[..., None, :] == codes).all(-1)
    assert a.any(-1).all()
    return a.argmax(-1)


def check(a, b):
    np.testing.assert_allclose(a, b, atol=2e-6, rtol=1e-5)


def reported(name):
    return C.read(HERE / (name + ".json"))


def main():
    files = [
        C.W / "ckpt_10.pt",
        C.W / "predictive_gaze.bin",
        C.W / "s1/results.samples.npz",
        C.W / "s1/results.reader.pt",
        C.OLD / "stochastic.npz",
        C.OUT / "engine.npz",
        C.OUT / "adapt.pt",
        C.S.LABELS / "s0_dev_labels.npz",
        C.S.LABELS / "s0_train_labels.npz",
    ]
    hashes = {str(p.relative_to(C.T.ROOT)): sha(p) for p in files}
    for key, value in C.read(C.HERE / "verified.json")["inputs_sha256"].items():
        for path, digest in hashes.items():
            if path.endswith(key):
                assert digest == value
    a = archive("natural_motion")
    b = archive("natural_motor")
    f = archive("fork_motion")
    g = dict(np.load(C.OUT / "engine.npz"))
    x = archive("exposure")
    z = archive("remote")
    r = archive("retina")
    codes = np.unique(np.load(OUT / "train_movement.npy").reshape(-1, 2), axis=0)
    data = dict(
        codes=codes, ep=a["e"], action=a["target"], step=a["movement"], expert=a["mask"], returned=a["old"]
    )
    for item in ["e", "mask", "target", "movement", "old"]:
        np.testing.assert_array_equal(a[item], b[item])
    train = np.load(OUT / "train_e.npy")
    val = np.load(OUT / "val_e.npy")
    assert len(set(np.r_[train, val, x["train"]])) == 240 + 48 + 24
    data.update(train=train, val=val, exposure_train=x["train"])
    assert len(set(a["e"]) & set(g["choices"][:, 0])) == 0
    assert len(set(z["query"][z["take"], 0]) & set(g["choices"][:, 0])) == 0
    y = label(a["movement"], codes)
    moves = (a["target"] >= 1) & (a["target"] <= 4)
    natural = reported("natural_motion")["results"]
    for name, info in natural.items():
        q = a[name].reshape(-1, *moves.shape, 5)
        data["motion_" + name] = np.take_along_axis(q, y[None, ..., None], -1)[..., 0]
        data["correct_" + name] = q.argmax(-1) == y[None]
        check(data["motion_" + name][:, moves].mean(), info["sample"]["directional"]["mean"])
        check(data["correct_" + name][:, moves].mean(), info["mode"]["directional"]["mean"])
    Y = a["target"].ravel()
    for name, info in reported("natural_motor")["results"].items():
        q = b[name][:, :, 0].astype(float)
        row = -np.log(q[:, np.arange(len(Y)), Y].clip(1e-25)).reshape(-1, *moves.shape)
        check(row[:, a["mask"]].mean(), info["nll"]["all"]["mean"])
        data["motor_" + name] = row.astype("f")
        data["choice_" + name] = (q.argmax(2) == Y).reshape(-1, *moves.shape)
        if name.startswith("world"):
            data["tv_" + name] = (
                (0.5 * abs(q - b["world"][:, :, 0]).sum(2)).reshape(-1, *moves.shape).astype("f")
            )
    del b
    truth = label(g["delta"][:, 1:5], codes)
    np.testing.assert_array_equal(x["y"], truth)
    frows = dict(
        fork_case=g["choices"],
        fork_truth=truth,
        fork_payoffs=g["reward"][:, 1:].mean(1),
        fork_light=x["light"],
    )
    for name, arr in f.items():
        frows["fork_" + name] = arr[:, :, 1:5].astype("f")
    frows["fork_retina"] = r["engine"].astype("f")
    for key, arr in x.items():
        if arr.ndim == 4:
            frows["exposure_" + key] = arr.astype("f")
    for name in ["retina", "world"]:
        check(frows["fork_" + name], frows["exposure_" + name + "_original"])
    for name, v in archive("fork_motor").items():
        frows["policy_" + name] = v.astype("f")
    data.update(frows)
    for seed in (16201, 16202):
        a1 = archive(f"audit_world_{seed}")
        data[f"audit_{seed}"] = a1["hits"]
        data[f"loc_{seed}"] = archive(f"localization_{seed}")["actions"].astype("b")
    data.update(labels=a1["labels"])
    for item in ["remote", "prospective", "prospective_effect", "suffix", "specific"]:
        record = archive(item)
        if item == "specific":
            mask = record["expert"]
            for key in ("move", "return"):
                use = mask & (record["n" + key] > 0)
                for mode in ["world", key, key + "control"]:
                    p = record[mode]
                    data[f"specific_{mode}"] = p[:, np.arange(len(mask)), record["label"]]
                info = reported("specific")[key]["nll"]
                check((-np.log(data[f"specific_{key}"][:, use])).mean(), info["mean"])
            for k in ("ep", "expert", "nmove", "nreturn"):
                data["specific_" + k] = record[k]
        elif item == "suffix":
            y = record["label"]
            for s in ("true", "blind", "swapped"):
                logit = record[s].astype(float)
                loss = (
                    np.log(np.exp(logit).sum(-1)) - np.take_along_axis(logit, y[None, ..., None], -1)[..., 0]
                )
                data["suffix_" + s] = loss.astype("f")
            for k in ("ok", "label"):
                data["suffix_" + k] = record[k]
            np.testing.assert_array_equal(record["query"], z["query"])
        elif item == "remote":
            for k, v in record.items():
                if not k.startswith("natural"):
                    data["remote_" + k] = v
            ref = archive("pair_games")
            np.testing.assert_array_equal(ref["rows"], record["query"][record["take"]])
            alive = (ref["stop"].cumsum(-1) - ref["stop"]) == 0
            reached = ((ref["steps"] * alive[..., None]).sum(-2) != 0).any(-1)
            needed = np.asarray([5, 5, 4, 4])[ref["rows"][:, 3:5]]
            moved = np.any(ref["steps"] != 0, -1) & alive
            assert reached.any()
            # A fifth move may be a retry of a failed fourth. Require the success in the assigned horizon.
            exact = (moved & (np.arange(5) < needed[:, :, None, None])).sum(-1) == needed[:, :, None]
            check(exact.mean(-1), record["reach"])
            data["held_keys_success"] = exact
        else:
            np.testing.assert_array_equal(record["ep"], z["query"][z["take"], 0])
            for k, v in record.items():
                data[item + "_" + k] = v
                if v.ndim == 3:
                    i = v.argmax(-1)
                    reached = z["reach"][np.arange(len(i[0])), i].mean()
                    check(reached, reported(item)["comparison"][k]["reached"]["mean"])
    additional = archive("later_motor")
    data.update({"later_motor_" + k: v for k, v in additional.items()})
    wide = archive("broad")
    games = archive("broad_games")
    np.testing.assert_array_equal(wide["ep"], games["rows"][:, 0])
    before_death = (games["stop"].cumsum(-1) - games["stop"]) == 0
    arrived = (games["steps"].any(-1) & before_death).all(-1)
    check(arrived.mean(-1), wide["success"])
    for k, score in wide.items():
        data["broad_" + k] = score
        if score.ndim == 4:
            paths = score.prod(-1)
            best = paths.argmax(-1)
            check(
                wide["success"][np.arange(len(wide["ep"])), best].mean(),
                reported("broad")["rows"][k]["all"]["success"]["mean"],
            )
    data["broad_success_tapes"] = arrived
    data["engine_end"] = np.load(C.OLD / "stochastic.npz")["end"]
    data["engine_motion"] = label(np.load(C.OLD / "stochastic.npz")["step"], codes).astype("b")
    data["engine_reward"] = np.load(C.OLD / "stochastic.npz")["reward"].astype("f")
    import sys

    if "--quick" in sys.argv:
        log("Intermediate checks passed")
        return
    histories = {}
    for tag in ("", "mixed_", "rep_"):
        z = archive(tag + "paths")
        h = reported(tag + "dreams")["historical"]
        histories[tag] = z
        for key, v in z.items():
            if key not in ("before", "light", "code"):
                data["dream_" + tag + key] = v
        for name, rec in h.items():
            before = z[name + "_death"].cumsum(-1) - z[name + "_death"] == 0
            first = (z[name + "_step"] != z["truth"]).any(-1) & before
            check(1 - first.any(-1).mean(), rec["all_alive"]["mean"])
            pose = (z[name + "_step"].sum(1) == z["truth"].sum(1)).all(-1)
            check(pose.mean(), rec["pose"]["mean"])
            check(z[name + "_return_error"].mean(), rec["return_error"]["mean"])
    original = histories[""]
    extra = histories["mixed_"]
    for k in (
        "ep",
        "truth",
        "action",
        "origin",
        "historical_step",
        "historical_death",
        "historical_rew",
        "historical_mean",
        "historical_ground",
        "historical_camera",
    ):
        np.testing.assert_array_equal(original[k], extra[k])
    assert len(set(original["ep"])) == 192
    independent = histories["rep_"]
    np.testing.assert_array_equal(extra["ep"], independent["ep"])
    for name in ["world", "retina", "historical"]:
        signal = reported("replication")[name]
        k = name + "_step"
        pooled = [(v[k].sum(1) == v["truth"].sum(1)).all(1).mean() for v in (extra, independent)]
        check(np.mean(pooled), signal["pose"]["mean"])
        for metric, reported_name in [("return_error", "error"), ("ground", "ground")]:
            check(
                np.mean([v[name + "_" + metric].mean() for v in (extra, independent)]),
                signal[reported_name]["mean"],
            )
    assert not np.array_equal(independent["historical_mean"], extra["historical_mean"])
    np.savez_compressed(HERE / "paired.npz", **data)
    checkfile = HERE / "paired.npz"
    with np.load(checkfile) as packed:
        for k, v in data.items():
            np.testing.assert_array_equal(v, packed[k])
    info = dict(
        inputs=hashes,
        paired_sha256=sha(checkfile),
        columns=len(data),
        separate_engine_episodes=len(set(g["choices"][:, 0])),
        matched_dreams=len(original["ep"]),
        matched_baseline=True,
        repeated_dream_fits=2,
        train_games=len(train),
        validation_games=len(val),
        later_games=len(x["train"]),
        ordinary_dev=len(a["e"]),
        expert_actions=int(a["mask"].sum()),
        ordinary_directions=int(moves.sum()),
        alignment=reported("parity"),
    )
    dump("verified", info)
    log("verified", info["columns"], info["matched_dreams"], checkfile.stat().st_size)


if __name__ == "__main__":
    main()
