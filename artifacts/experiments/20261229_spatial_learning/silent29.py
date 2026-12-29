"""Retain AP1.6 exactly, changing only its interpretation of old spatial evidence throughout the history."""

from pathlib import Path
from unittest.mock import patch
import sys, json, hashlib
from base29 import TR, HERE, RUN, SHA, torch, np, GPU, sha, save
import core29 as C
import evaluate29 as E

open_original = E.opened
VARIANTS = ("integrated", "period1", "period2")


def location(key):
    if key == "integrated":
        return RUN / "study-local" / "latest.pt"
    return RUN / ("phase_period_" + {"period1": "1381", "period2": "2227"}[key] + ".pt")


def plan():
    doc = json.loads((HERE / "study.json").read_text())
    doc["label"] = "silent"
    doc["base"].update(mode="local")
    doc["arms"] = {"integrated": {}, "period1": {}, "period2": {"seed": 2227}}
    doc["evaluation"]["modes"] = {"main": ["full", "weight", "file", "off", "move", "earlier"]}
    doc["inputs"] = dict(
        parent=SHA,
        script=sha(__file__),
        attached={k: sha(location(k)) for k in VARIANTS},
        comparison={
            k: sha(HERE / k) for k in ("positive29.py", "metric29.py", "frame29.py", "core29.py")
        },
    )
    return doc


def adapt(key):
    doc, key_arm, _ = E.roots("silent.json", key)
    assert key in VARIANTS and doc == plan()
    contents = torch.load(location(key), map_location="cpu", weights_only=True, mmap=True)
    h = C.frame29.Estimate("local", 1.0)
    if key == "integrated":
        assert contents["signature"]["arm"]["mode"] == "local"
        assert contents["signature"]["parent"] == SHA
        assert contents["completed"] == doc["spec"]["groups"]
        h.load_state_dict(contents["head"])
    else:
        assert contents["alpha"].item() == 1.0 and torch.count_nonzero(contents["listen.weight"]) == 0
        contents["power"] = contents.pop("alpha")
        h.load_state_dict(contents)
    h.requires_grad_(False).eval()
    h.listen.weight.zero_()
    return h, key_arm


def opened(config, agent, step=None):
    assert step is None and config == "silent.json"
    model, _, _, _ = open_original("study.json", "parent")
    h, arm = adapt(agent)
    token = hashlib.sha256((SHA + sha(location(agent)) + sha(__file__)).encode()).hexdigest()
    return model, h.to(C.DEV), arm, token


@torch.no_grad()
def verify():
    assert not GPU
    import metric29 as M
    from core29 import section

    proof = {}
    tape = C.block([(20, 0, "good", 28439), (20, 7, "poor", 28439)], total=960)
    for key in VARIANTS:
        h, arm = adapt(key)
        if key == "integrated":
            older = C.frame29.Estimate("local", 1.0)
            older.load_state_dict(
                torch.load(location(key), weights_only=True, map_location="cpu", mmap=True)["head"]
            )
        else:
            older = M.build("period")("local")
            older.load_state_dict(
                torch.load(location(key), weights_only=True, map_location="cpu", mmap=True)
            )
            M.B.clock = M.ORG
        a = C.B.initial(2, "cpu", 8)
        b = C.B.initial(2, "cpu", 8)
        row = []
        for start in range(0, 960, 64):
            x = section(tape[1], start, start + 64)
            obs = h.encode(x, start)
            assert torch.count_nonzero(obs[-1]) == 0
            hidden = torch.randn(2, 64, 256)
            u = h.predict(a, x, obs, hidden)
            new, variance = u.query()
            # The original local fits used the weighted phase basis in the query itself.
            with patch.object(
                C.B, "clock", M.ORG if key == "integrated" else lambda i: M.ORG(i) * M.weight(older.alpha)
            ):
                v = older.predict(b, x, older.encode(x, start), torch.randn_like(hidden))
                prev, before = v.query()
            a, b = u.after(), v.after()
            row.append([float((new - prev).abs().max()), float((variance - before).abs().max())])
        error = np.max(row, 0)
        assert error[0] < 0.0001 and error[1] < 1.0e-6
        proof[key] = error
    print(proof, flush=True)
    save("silent_check", dict(source=sha(__file__), maximum=proof))


def trial(key, settings):
    if key == "test":
        torch.manual_seed(6343)
        save("silent", plan())
        verify()
    else:
        assert json.loads((HERE / "silent_check.json").read_text())["source"] == sha(__file__)
        doc = plan()
        with patch.object(E, "opened", opened):
            for mode in settings.split(","):
                E.work("silent.json", key, mode, doc["evaluation"]["modes"]["main"], batch=2, reps=4)
                for g, j in E.cases("dev"):
                    root = RUN / "evaluation-dev"
                    a = root / f"silent-{key}" / f"{mode}-{g}-{j}.npz"
                    b = root / "study-parent" / a.name
                    with np.load(a) as x, np.load(b) as y:
                        for field in ("pose", "reward", "likelihood", "eye", "t"):
                            assert np.array_equal(x[field], y[field]), (key, g, j, mode, field)
                print("reproduced every parent reward forecast exactly", key, mode, flush=True)


if __name__ == "__main__":
    trial(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
