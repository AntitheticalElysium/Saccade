"""The recorded alternative, cue agreement and coverage of genuine stochastic futures are different diagnostics."""

from .common import Data, OLD, OUT, Q, S, W, combine, dump, measure, np, read, torch


def same(a, b):
    return (a == b).all(-1)


def through(done):
    return (np.cumsum(done, -1) - done.astype(int)) == 0


def seq(v):
    return np.concatenate([v[:, :1] * 0, v], axis=1)


def load_parts(prefix, count):
    paths = sorted(OUT.glob(prefix + "[0-9][0-9][0-9].npz"))
    if count is not None:
        assert len(paths) == count, (prefix, len(paths))
    return combine([dict(np.load(p)) for p in paths])


@torch.no_grad()
def compute(partial=False):
    sample = load_parts("dream", None if partial else 24)
    data = Data()
    z = dict(np.load(OLD / "stochastic.npz"))
    ids = sample["ids"]
    n = len(ids)
    assert len(set(ids)) == n
    for j, item in enumerate(read(OLD / "extra_games.json")[:n]):
        assert data.idx[item["key"]] == ids[j] and item["offset"] == sample["offset"][j]
    np.testing.assert_array_equal(sample["action"], z["actions"][:n])
    np.testing.assert_array_equal(sample["r"], z["reward"][:n, 0])
    np.testing.assert_array_equal(sample["target"], z["step"][:n, 0])
    sim = z["step"][:n, 1:]
    deaths = z["end"][:n, 1:]
    targets = sample["target"]
    movement = (sample["action"] >= 1) & (sample["action"] <= 4)
    tpos = data.starts[ids, None] + sample["offset"][:, None] + 96 + np.arange(15)
    true_cells = data.l["s_view"][tpos].reshape(n, 15, 63)
    frames = data.l["s_pos"][tpos].astype(int)
    # World-cell entry test with only pre-branch real sightings and no recent sight.
    seen = np.zeros((n, 15, 63), bool)
    novel = seen.copy()
    for i in range(n):
        source = data.l["s_pos"][tpos[i, 0] - 96 : tpos[i, 0]].astype(int)
        memory = {tuple(coord): t for t, p in enumerate(source) for coord in (p + Q.OFF)}
        for j, p in enumerate(frames[i]):
            for k, coord in enumerate(p + Q.OFF):
                if k == 31 or (coord < 0).any() or (coord >= 64).any():
                    continue
                previous = memory.get(tuple(coord), -1)
                seen[i, j, k] = previous >= 0 and previous < 96 and 96 + j - previous > 8
                novel[i, j, k] = previous < 0
                memory[tuple(coord)] = 96 + j

    def videos(tag):
        p = sample[tag + "_p"] if tag else sample["factual"]
        v = sample[tag + "_v"] if tag else sample["v"]
        pp = np.concatenate((sample["before"][:, None], p), axis=1)
        vv = np.concatenate((sample["light"][:, None], v), axis=1)
        reader = S.load_reader(W / "s1/results.reader.pt", W / "ckpt_10.pt", "cpu")
        pred = []
        for a, b in zip(
            torch.from_numpy(pp).flatten(0, 1).split(128), torch.from_numpy(vv).flatten(0, 1).split(128)
        ):
            x = torch.cat([a[:, :63], b[:, None].expand(-1, 63, -1)], -1)
            pred.append(reader(x.flatten(0, 1))["terr"].softmax(-1).reshape(len(a), 63, -1))
        classes = torch.cat(pred).view(n, 16, 63, -1)
        q = torch.from_numpy(pp)
        t0 = Q.shift_scores(q[:, :-1], q[:, 1:])
        t1 = Q.shift_scores(classes[:, :-1], classes[:, 1:])

        def confident(score):
            s = np.sort(score, axis=-1)
            return (s[..., 1] > 0) & (s[..., 0] <= 0.8 * s[..., 1])

        a, b = Q.DELTA[t0.argmin(-1)], Q.DELTA[t1.argmin(-1)]
        return a, b, same(a, b) & confident(t0) & confident(t1), classes[:, 1:].argmax(-1).numpy()

    real = videos(None)
    result = {}
    values = {}
    for name in ["sample", "sensed", "prior"]:
        a, b, valid, kinds = videos(name)
        step = sample[name + "_step"]
        done = sample[name + "_death"]
        miss = ~same(step, targets)
        first = miss & through(miss)
        mismatch = ~same(a, step)
        either = mismatch | ~same(b, step)
        both = ~either
        correct = ~miss
        true_move = targets.any(-1)
        truth = sample["r"]
        true_sum = truth.sum(1)
        value = (sample[name + "_mean"] * through(done)).sum(1)
        sim_sum = (z["reward"][:n, 1:] * through(deaths)).sum(2).mean(1)
        diff = ~same(sim, targets[:, None])
        compete = through(diff) & through(deaths)
        any_alternative = (same(sim, step[:, None]) & compete).any(1)
        across = ((~same(sim, step[:, None])) & through(deaths) & through(done)[:, None]).any(2).mean(1)
        trials = {}

        def add(k, val, mask=None):
            trials[k] = (val, mask)

        add("first_shift", correct[:, 0], movement[:, 0])
        add("move_given_prefix", correct, movement & through(miss))
        add("open_given_prefix", correct, movement & true_move & through(miss))
        add("block_given_prefix", correct, movement & ~true_move & through(miss))
        add("move_at_any_depth", correct, movement)
        add("pose", same(step.sum(1), targets.sum(1)))
        add("real_inputs_pose", same(sample[name + "_real"].sum(1), targets.sum(1)))
        add("all_steps", correct.all(1))
        add("factual_camera", same(real[0], targets) & same(real[1], targets))
        add("display_motion", same(a, step))
        add("both_motion", both)
        add("both_endpoint", same(a.sum(1), step.sum(1)) & same(b.sum(1), step.sum(1)))
        add("apparent_conflict", valid & mismatch)
        add("any_confident_conflict", (valid & mismatch).any(1))
        add("terrain", kinds == true_cells)
        add("previously_seen_terrain", kinds == true_cells, seen)
        add("new_terrain", kinds == true_cells, novel)
        add("reward_abs", abs(value - true_sum))
        add("reward_bias", value - true_sum)
        add("value_abs_engine", abs(value - sim_sum))
        add("value_bias_engine", value - sim_sum)
        add("less_than_15", done[:, :-1].any(1))
        add("nll", sample[name + "_nll"])
        add("event_nll", sample[name + "_nll"], truth != 0)
        add("any_wrong_live", (first & through(done)).any(1))
        add("vs_fresh", across)
        for horizon in (1, 4, 8, 15):
            sl = slice(0, horizon)
            add("at_" + str(horizon), same(step[:, sl].sum(1), targets[:, sl].sum(1)))
            add("correct_display_" + str(horizon), same(a[:, sl].sum(1), step[:, sl].sum(1)))
        result[name] = dict(
            counts=dict(
                first=int(first.sum()),
                command=int((first & movement).sum()),
                same_camera=int((first & both).sum()),
                consensus=int((first & (~np.maximum.accumulate(either, 1))).sum()),
                correct_when_replaced=int((first & same(sample[name + "_real"], targets)).sum()),
                simulated_elsewhere=int((first & any_alternative).sum()),
                wrong_at_one=int(first[:, 0].sum()),
                blocked_in_game=int((first & movement & ~true_move).sum()),
                moved_in_game=int((first & movement & true_move).sum()),
                other=int((first & ~movement).sum()),
            )
        )
        values[name] = trials
    for arm in values:
        result[arm]["scores"] = {}
        for k, (a, mask) in values[arm].items():
            result[arm]["scores"][k] = measure(ids, a, mask)
    controls = {}
    for tag in ["sensed", "prior"]:
        controls[tag] = {}
        for k, (a, mask) in values["sample"].items():
            other, km = values[tag][k]
            if (mask is None and km is None) or np.array_equal(mask, km):
                controls[tag][k] = measure(ids, a, mask, other)
    ref = (~same(sim, targets[:, None]) & through(deaths)).any(2).mean(1)
    result["live_miss_vs_engine"] = measure(ids, values["sample"]["any_wrong_live"][0], y=ref)
    result["sample_minus_control"] = controls
    result["n"] = n
    for name in values:
        print(
            name,
            result[name]["counts"],
            {
                k: round(v["mean"], 4)
                for k, v in result[name]["scores"].items()
                if k
                in [
                    "move_given_prefix",
                    "pose",
                    "all_steps",
                    "both_endpoint",
                    "previously_seen_terrain",
                    "value_abs_engine",
                    "reward_abs",
                ]
                and v
            },
        )
    if not partial:
        dump("paths", result)


if __name__ == "__main__":
    import sys

    compute("--partial" in sys.argv)
