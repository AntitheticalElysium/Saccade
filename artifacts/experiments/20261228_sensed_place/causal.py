"""Leak, reset and state-restoration checks for the local stereo integration."""

import io
import copy
from unittest.mock import patch
import json
import torch

from exercise import chunk, main as fixture, initial, parameters, evaluate
from reference import slow, M
import bridge as J
import data_view as D


def maxgap(a, b):
    if isinstance(a, torch.Tensor):
        if a.dtype in (torch.int64, torch.bool, torch.uint8):
            return float((a != b).any())
        return float((a - b).abs().max())
    if isinstance(a, (float, int)):
        return abs(float(a) - float(b))
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        return max([maxgap(a[k], b[k]) for k in a] + [0.0])
    if isinstance(a, (tuple, list)):
        return max([maxgap(x, y) for x, y in zip(a, b)] + [0.0])
    if hasattr(a, "__dataclass_fields__"):
        return maxgap(vars(a), vars(b))
    assert a == b
    return 0.0


def snapshot(m, opt, state):
    item = {k: v for k, v in state.items() if k != "store"}
    item["store"] = state["store"].state(8)
    return dict(model=m.state_dict(), optimizer=opt.state_dict(), state=item, rng=torch.get_rng_state())


def fresh_state(m, s):
    new = initial(m)
    for k, v in s.items():
        if k == "store":
            new["store"].load(v)
        else:
            new[k] = copy.deepcopy(v)
    return new


def run():
    m, cfg, state, opt, episodes = fixture()
    save = snapshot(m, opt, state)
    memory = io.BytesIO()
    torch.save(save, memory)
    memory.seek(0)
    cp = torch.load(memory, map_location="cpu", weights_only=False)
    assert maxgap(save, cp) == 0.0
    out = {}
    c = chunk(episodes, 0, 32, 8)
    clone = dict(episodes[0])
    clone["observations"] = clone["observations"].clone()
    clone["observations"][..., 3].bitwise_not_()
    clone.pop("geometry")
    torch.testing.assert_close(c, chunk([clone], 0, 32, 8))
    out["without_geometry_or_fourth"] = True
    m.eval()

    def test(x, keep=True, sample=687, mask=False):
        a = fresh_state(m, cp["state"]) if keep else initial(m)
        with torch.no_grad():
            res, z = evaluate(m, cfg, a, x, mask=mask, seed=sample)
        return z

    def unobserved(shape, k, bootstrap, device, gen=None):
        return torch.zeros(shape, dtype=torch.long, device=device), torch.full(
            shape, k.bit_length() - 1, dtype=torch.long, device=device
        )

    with slow(), J.training(), patch.object(M, "shortcut_levels", unobserved):
        yes = test(c)
        j = 4
        changed = {k: v.clone() for k, v in c.items()}
        changed["frames"][:, 8 + j :] = 255 - changed["frames"][:, 8 + j :]
        changed["action"][:, 8 + j :] = (changed["action"][:, 8 + j :] + 1) % 6
        changed["prev_action"][:, 8 + j + 1 :] = changed["action"][:, 8 + j : -1]
        alt = test(changed)
        for key in ["prior", "prior_step", "coarse", "after", "step", "trust"]:
            stop = j + int(key in ("prior", "prior_step", "coarse"))
            out[key + "_early"] = maxgap(yes[key][:, :stop], alt[key][:, :stop])
            out[key + "_late"] = maxgap(yes[key][:, stop:], alt[key][:, stop:])
            assert out[key + "_early"] < 2.0e-5, (key, out)
        assert out["after_late"] > 1.0e-6 and out["coarse_late"] > 1.0e-7
        out["posterior_at_cue"] = maxgap(yes["after"][:, j], alt["after"][:, j])
        assert out["posterior_at_cue"] > 0
        denied = test(c, mask=True)
        out["old_sight_change"] = maxgap(yes["after"], denied["after"])
        out["empty_trust"] = float(denied["trust"].abs().max())
        assert out["old_sight_change"] > 0 and out["empty_trust"] == 0
        nxt = chunk(episodes, 1, 0, 8, tape_id=2)
        with_left = test(nxt)
        isolated = test(nxt, keep=False)
        out["reset_geometry"] = maxgap(with_left["after"], isolated["after"])
        out["reset_prior"] = maxgap(with_left["prior"], isolated["prior"])
        out["reset_coarse"] = maxgap(with_left["coarse"], isolated["coarse"])
        assert max(out["reset_geometry"], out["reset_prior"], out["reset_coarse"]) < 0.0001
        # Pack an actual final 4 observations of one walk and a fresh 4 of the next.
        # Changing every command of the preceding world must leave the new one intact.
        earlier = chunk(episodes, 0, 32, 4)
        seam = chunk(episodes, 1, 0, 4, tape_id=2)
        trial = {k: torch.cat([v, seam[k][:, 8:]], 1) for k, v in earlier.items()}
        rival = {k: v.clone() for k, v in trial.items()}
        rival["prev_action"][:, :12] = (rival["prev_action"][:, :12] + 1) % 6
        rival["action"][:, :12] = (rival["action"][:, :12] + 1) % 6
        left = test(trial)
        right = test(rival)
        for key in ["prior", "after", "coarse", "step"]:
            out["packed_reset_" + key] = maxgap(left[key][:, 4:], right[key][:, 4:])
            assert out["packed_reset_" + key] < 0.00002, out
        # The temperature/noise-level override isolates the first unobserved prediction.
        # The regular training test below restores the original levels.
    with slow(), J.training():
        m.train()
        s1, y = evaluate(m, cfg, state, c, opt, seed=213)
        one = snapshot(m, opt, state)
        m2, cfg2 = J.construct()
        m2.load_state_dict(cp["model"], strict=True)
        opt2 = parameters(m2)
        opt2.load_state_dict(cp["optimizer"])
        state2 = fresh_state(m2, cp["state"])
        torch.set_rng_state(cp["rng"])
        s2, y2 = evaluate(m2, cfg2, state2, c, opt2, seed=213)
        two = snapshot(m2, opt2, state2)
        out["replay_outputs"] = maxgap(y, y2)
        out["replay_loss"] = maxgap(s1["loss"], s2["loss"])
        out["replay_state"] = {k: maxgap(one[k], two[k]) for k in one}
        out["replay_gradient"] = maxgap(s1["grad"], s2["grad"])
        print("round trip", out, flush=True)
        assert (
            max(
                out["replay_outputs"],
                out["replay_loss"],
                out["replay_gradient"],
                *out["replay_state"].values(),
            )
            < 1e-6
        )
    (D.HOME / "causal.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    run()
