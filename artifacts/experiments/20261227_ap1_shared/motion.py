"""Causal guard on the frozen 192-state, six-command motion panel.
Keep the archived AP1.5 gaze tape and teacher-free inputs. Each world
reconstructs its own prior through the last real frame. No next position
or resulting frame is scored until all six movements are predicted.
"""

import json, time, sys
import numpy as np
from unittest.mock import patch
from dataclasses import replace
from forecast import R, D, ROOT
from spatial_read import context

SOURCE = D.parent / "20261215_motion_diagnosis" / "run"
OLD = D.parent / "20261223_ap15_review"
PROOF = {
    "facts.npz": "b3a5a38e1fd854363a52fed2e73916ce5d0bf2a14ccdeceae0ae56a7a4ca39fd",
    "roots.json": "97413a1803603fb9f01f290d6efc8f4265e951b5e7fd173080763c762454bce2",
}


def inputs(data, TR, cfg):
    for name, h in PROOF.items():
        assert TR.file_sha256(SOURCE / name) == h
    v = ROOT / "artifacts/saccade_ap15/p1_world1"
    with np.load(v / "s1/results.samples.npz") as a:
        assert TR.file_sha256(v / "ckpt_10.pt") == a["checkpoint_sha256"].item()
        eyes = np.split(a["gaze_history"], a["history_lengths"].cumsum()[:-1])
        chosen = a["fork_index"]
    evidence = dict(np.load(OLD / "motion.npz"))
    np.testing.assert_array_equal(chosen, evidence["index"])
    labels = np.load(ROOT / "artifacts/eda/s0/s0_dev_labels.npz")
    roots = json.loads((SOURCE / "roots.json").read_text())["roots"]
    episodes = {(e.shard, e.slot): e for e in data.load_split(cfg)["dev"] if not e.world}
    whole = [episodes[a, b] for a, b in zip(labels["ep_shard"], labels["ep_slot"])]
    key = {ep.key: i for i, ep in enumerate(whole)}
    take = [(key[roots[i]["ep"]], int(roots[i]["t"]) + 1) for i in chosen]
    assert len(set(take)) == len(take) == 192
    sample = np.load(SOURCE / "facts.npz")
    commands = sample["actions"][chosen, :, 0]
    assert (commands == np.arange(6)).all()
    expected = sample["pos"][chosen, :, 0] - sample["initial"][chosen, None]
    np.testing.assert_array_equal(evidence["gold"], expected)
    return [(replace(whole[i], T=t - 1), eyes[i][:t]) for i, t in take], commands, expected, evidence


def grade(dev, role, k, tag=None):
    torch, data, TR, J, net, cfg = context(dev, role, k)
    if tag:
        assert role == "new" and k == 10 and dev == "cuda"
        path = D.parent / "20261227_aw1_refinement" / "run" / tag / "actors.pt"
        saved = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
        assert saved["cfg"] == cfg and saved["state"]["frames"] > 25600000
        net.load_state_dict(saved["model"])
    sets, actions, expected, archive = inputs(data, TR, cfg)
    if dev == "cpu":
        index = np.argsort([e.T for e, _ in sets])[[0, 5]]
    else:
        index = np.arange(len(sets))
    tic = time.monotonic()
    choices = []
    with torch.no_grad(), TR.autocast(J.DEV, cfg):
        orig = data.gather
        for j in index:
            ep, looks = sets[j]
            n = ep.T + 1
            assert len(looks) == n

            def observed(*args):
                c = orig(*args)
                assert c["frames"].shape[1] == n
                c["fixation"][0] = looks
                assert int(c["action"][0, -1]) == 0
                return c

            current = []

            def keep(m, x, y):
                current.clear()
                y["hidden"] = current
                return x, y

            watch = net.denoiser.register_forward_pre_hook(keep, with_kwargs=True)
            try:
                with patch.object(data, "gather", observed):
                    life, st = J.life(net, cfg, [ep], [0, ep.shard, ep.slot])
            finally:
                watch.remove()
            assert len(current) == 1
            predictions = net.movement(current[0][:, -1].expand(6, -1, -1), torch.arange(6, device=J.DEV))
            choices.append(predictions.float().softmax(-1).cpu().numpy())
            del life, st
            if dev == "cpu":
                data.shard.cache_clear()
    p = np.asarray(choices)
    codes = net.movement.codes.cpu().numpy()
    np.testing.assert_array_equal(codes, archive["codes"])
    gold = expected[index]
    act = actions[index]
    ok = (gold == codes[p.argmax(-1)]).all(-1)
    mass = (p * (codes == gold[..., None, :]).all(-1)).sum(-1)
    out = dict(
        role=role,
        age=k,
        tag=tag,
        seconds=time.monotonic() - tic,
        ref_max_mass_difference=float(np.abs(archive["probs"][index] - p).max()),
    )
    for name, which in dict(
        all=act >= 0,
        open=gold.any(-1),
        blocked=(act >= 1) & (act <= 4) & ~gold.any(-1),
        other=(act == 0) | (act == 5),
    ).items():
        if which.any():
            out[name] = dict(
                correct=int(ok[which].sum()),
                total=int(which.sum()),
                average=float(mass[which].mean()),
                lowest=float(mass[which].min()),
            )
    if role == "old" and dev == "cuda":
        assert ok.all() and abs(out["all"]["average"] - float(archive["probs"].max(-1).mean())) < 0.0001
    out["misses"] = [(int(index[j]), int(u)) for j, u in zip(*np.where(~ok))]
    filename = f"motion_{dev}_{tag or role}_{k}"
    print(out, flush=True)
    np.savez_compressed(R / (filename + ".npz"), p=p, index=index, gold=gold)
    (D / (filename + ".json")).write_text(json.dumps(out, indent=1) + "\n")
    if dev == "cpu":
        assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    grade(sys.argv[1], sys.argv[2], int(sys.argv[3]), *sys.argv[4:])
