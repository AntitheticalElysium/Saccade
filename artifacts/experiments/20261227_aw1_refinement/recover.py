"""Read a completed recovery point on CPU. No writes in the AP1 directory.

Verify every parent-to-actor transfer that does not need an accelerator.
The exact GPU test is separate. A transient private log has no connection
to the parent's gaze files. The only actual input is a complete snapshot.
"""

from context import torch, TR, M, D, B, np, BASE, save, configuration, MODE, fingerprint, to_device
import tempfile, gc, sys
from pathlib import Path
import stage, lessons


def safe(k):
    path = BASE / "latest.pt"
    numbered = BASE / f"ckpt_{k:02d}.pt"
    assert path.exists() and numbered.exists()
    assert not path.is_symlink()
    start = path.stat()
    ck = stage.checkpoint(path)
    assert ck["state"]["frames"] == 2560000 * k
    expected = 2500 * k if k <= 5 else 12500 + 625 * (k - 5)
    assert ck["state"]["update"] == expected
    assert ck["state"]["next_ckpt"] == k + 1
    assert not ck.get("evaluation_only")
    assert not set(ck).intersection(["motor", "aw1", "teach"])
    assert "motor" not in ck["model"]
    assert all(not t.startswith("motor.") for t in ck["model"])
    if k < 10:
        small = stage.checkpoint(numbered)
        assert small["evaluation_only"] and "place" not in small and "opt" not in small
        assert fingerprint(small["model"]) == fingerprint(ck["model"])
        assert small["state"] == ck["state"]
        del small
    else:
        assert numbered.samefile(path) and stage.parent() == numbered
    B.provenance()
    cfg = configuration(MODE)
    prov = TR.run_provenance(cfg)
    TR.validate_resume(ck, cfg, 1, prov)
    e = ck["fixation_controller"]
    assert e["trace_rows"] == k * 2560000
    assert (BASE / "predictive_gaze.bin").stat().st_size >= e["trace_rows"] * 17
    assert (BASE / "predictive_gaze.jsonl").stat().st_size >= e["log_bytes"]
    assert len(ck["provenance"]["kernels"]) >= 7
    net = M.M0(cfg)
    net.load_state_dict(ck["model"])
    w = cfg["optimizer"]
    opt = torch.optim.AdamW(net.param_groups(), lr=w["lr"], betas=tuple(w["betas"]), eps=w["eps"])
    opt.load_state_dict(ck["opt"])
    good = {}
    for key, info in [("model", net.state_dict()), ("opt", opt.state_dict())]:
        good[key] = fingerprint(info)
        assert good[key] == fingerprint(ck[key])
    with tempfile.TemporaryDirectory() as name:
        control = TR.Controller(net, cfg, Path(name), torch.device("cpu"), 1)
        source = dict(e, trace_rows=0, log_bytes=0)
        control.load_state(source)
        assert fingerprint(source) == fingerprint(control.state())
        good["gaze"] = fingerprint(control.state())
    for key in ("carry", "cache", "record", "rng"):
        restore = to_device(ck[key], "cpu")
        good[key] = fingerprint(restore)
        assert good[key] == fingerprint(ck[key])
    del opt
    good["place"] = fingerprint(ck["place"])
    eps = D.load_split(cfg)["train"]
    d = cfg["data"]
    p = d["context_prefix"]
    longest = max(sum(eps[i].T + 1 for i in world) for world in D.worlds(eps))
    bank = net.denoiser.place.store(d["streams"], longest + p + max(d["chunk_steps"]), "cpu", blank=p)
    bank.load(ck["place"])
    for key, t in ck["place"].items():
        val = getattr(bank, key)
        assert torch.equal(val[:, :, : bank.t] if key == "value" else val[:, : bank.t], t)
    stored = int(bank.t)
    del bank, net, control
    gc.collect()
    tape = lessons.build(eps, d["streams"], p, 1, cfg)
    tape.load_state(ck["streams"])
    good["streams"] = fingerprint(tape.state())
    assert good["streams"] == fingerprint(ck["streams"])
    original = tape.next(64)
    tape.load_state(ck["streams"])
    repeated, teach = lessons.lesson(tape, 64)
    for key in original:
        np.testing.assert_array_equal(original[key], repeated[key])
    assert "teach" not in original
    assert not torch.cuda.is_initialized()
    report = dict(
        checkpoint=k,
        proof=good,
        rows=stored,
        observed=e["trace_rows"],
        served=e["served_version"],
        candidate=e["version"],
        verified=True,
        sensor=fingerprint(original),
        labels=int((teach < 17).sum()),
        bytes=start.st_size,
        source=ck["provenance"]["git_commit"],
        kernels=len(ck["provenance"]["kernels"]),
    )
    end = path.stat()
    assert start.st_ino == end.st_ino and start.st_mtime_ns == end.st_mtime_ns
    save(f"parent_{k}", report)
    print("CPU restore OK", k, stored, report["bytes"], report["labels"], report["served"], flush=True)


if __name__ == "__main__":
    safe(int(sys.argv[1]))
