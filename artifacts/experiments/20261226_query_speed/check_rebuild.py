"""A full 256-step motor over the very same 1,310,720 sampled rows as the reference.
Compare the layer-specific maps and the shared field projections separately.
"""

from base import WORLD, DIR, torch
from check_panels import test
import check_local as t
import json
from variants import replacement

if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.84)
    t.dev = torch.device("cuda")
    torch.manual_seed(20261226)
    w, mo, f, cfg, c = t.load()
    short = replacement(
        test, [("('pack','pack+panels','pack+panels+redo')", "('base','compact','compact+redo','pack+panels+redo')")]
    )
    # The test uses inspect to instantiate the same teacher block. Ensure
    # it remains in the original module's caller namespace.
    # The stock autograd operator exceeds this device's allocation at n=256.
    # Partition only the SDPA calls for its long derivative. See check_rows.py
    # for a direct unsplit forward on the unmodified 256-frame attention.
    long = replacement(
        test,
        [
            ("baseline=evaluate('base')", "baseline=evaluate('pack+panels+redo')"),
            ("('pack','pack+panels','pack+panels+redo')", "('pack+panels+redo','compact+redo')"),
        ],
    )
    results = {}
    for n, sz, draws in [(128, 64, 5120), (256, 64, 5120)]:
        run = short if n == 128 else long
        v = run(w, mo, f, cfg, c, n, sz, draws)
        results[str(n)] = v
        (DIR / f"rebuild_{WORLD}.json").write_text(json.dumps(results, allow_nan=False, indent=1) + "\n")

    assert all(vv["scores"]["changed"] == 0 and vv["state"]["changed"] == 0 for v in results.values() for vv in v.values())
