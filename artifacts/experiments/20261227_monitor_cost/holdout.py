"""Independent check of the sixth release and any final release fallback.
Only run on the GPU after all ten parent checkpoints are closed. One
original monitor replay and then one disjoint DEV replay, no retries
for a preferred decision. This cannot write to the original log.
"""

import sys, json, tempfile, time, gc
from pathlib import Path
from common import torch, M, D, TR, BASE, MODE, install, save, np


def flatten(y):
    if isinstance(y, dict):
        for k in sorted(y):
            yield from flatten(y[k])
    elif isinstance(y, (int, float)):
        yield float(y)


@torch.no_grad()
def main(age, dev="cuda"):
    assert age in (6, 10)
    if dev == "cuda":
        assert (BASE / "ckpt_10.pt").samefile(BASE / "latest.pt")
        TR.pin_kernels()
        torch.cuda.set_per_process_memory_fraction(0.852)
    path = BASE / "predictive_gaze.jsonl"
    anchor = [json.loads(line) for line in path.read_text().splitlines() if '"release_frames"' in line]
    ref = anchor[age - 1]
    load = lambda j: torch.load(BASE / f"ckpt_{j:02d}.pt", map_location="cpu", mmap=True, weights_only=False)
    ck = load(age)
    cfg = ck["cfg"]
    assert ck["state"]["frames"] == ref["release_frames"]
    old = load(age - 1)["fixation_controller"]
    current = ck["fixation_controller"]
    assert current["version"] == ref["version"]
    m = M.M0(cfg).to(dev).eval().requires_grad_(False)
    m.load_state_dict(ck["model"])
    split = D.load_split(cfg)
    train = split["train"]
    m.belief.recollection.room = max(sum(train[i].T + 1 for i in w) for w in D.worlds(train)) + 8 + 256
    mon = [e for e in split["monitor"] if not e.world]
    unseen = [e for e in split["dev"] if not e.world]
    assert not {e.key for e in mon} & {e.key for e in unseen}
    results = dict(version=ref["version"], prior=old["served_version"], monitor=len(mon), dev=len(unseen))
    for name, episodes in [("original", mon), ("heldout", unseen)]:
        with tempfile.TemporaryDirectory(prefix="eye-check-") as tmp:
            now = TR.Controller(m, cfg, Path(tmp), torch.device(dev), 1)
            s = {
                **current,
                "optimizer": now.opt.state_dict(),
                "anchor": None,
                "buffer": None,
                "log_bytes": 0,
                "trace_rows": 0,
                "published": old["published"],
                "served_version": old["served_version"],
            }
            now.load_state(s)
            assert now.initialized and now.served_version == old["served_version"]
            if dev == "cpu":
                assert not torch.cuda.is_initialized()
                print("restored", name, len(episodes), now.version, now.served_version, flush=True)
                continue
            t = time.monotonic()
            with install(MODE):
                now.release(m, episodes, ref["release_frames"])
            row = json.loads(now.log.read_text())
            row["seconds"] = time.monotonic() - t
            if name == "original":
                for key in ("status", "passed", "served_version", "version"):
                    assert row[key] == ref[key], (key, row[key], ref[key])
                x = np.array(list(flatten(row["readings"])))
                y = np.array(list(flatten(ref["readings"])))
                assert len(x) == len(y)
                err = float(np.max(abs(x - y)))
                row["replay_difference"] = err
                assert err < 1e-6, err
            results[name] = row
            save("heldout_" + str(age), results)
            del now
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
