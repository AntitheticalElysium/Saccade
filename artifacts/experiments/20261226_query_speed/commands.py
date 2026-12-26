"""Do the current paths actually accept a missing command? CPU-only check of runtime behavior."""

from pathlib import Path
import torch, sys, json

D = Path(__file__).resolve().parent
if sys.argv[1] == "main":
    sys.path.insert(0, str(D.parents[2]))
    from saccade import train as TR, model as M

    who = "canonical"
else:
    from base import TR, M, WORLD

    who = WORLD
assert not torch.cuda.is_available()
torch.manual_seed(1)
cfg = TR.load_cfg()
m = M.M0(cfg).cpu()
x = torch.zeros(1, 2, cfg["belief"]["width"])
z = torch.zeros((1, 2))
args = (x, z, z.bool())
other = (torch.zeros(1, 2, 6),) if who == "maze" else ()
out = {}
for val in [0, -1]:
    cmd = torch.full((1, 2), val, dtype=torch.long)
    result = out[val] = {}
    for key, f in [
        ("denoiser", lambda: m.denoiser.cond(torch.ones_like(cmd), cmd)),
        ("belief", lambda: m.belief.tokens(*args, cmd, *other)),
    ]:
        try:
            result[key] = str(tuple(f().shape))
        except (IndexError, RuntimeError) as exc:
            result[key] = str(exc)
    print(who, val, result)
assert out[0]["belief"].startswith("(") and out[-1]["denoiser"].startswith("(")
(D / f"missing_{who}.json").write_text(json.dumps(out, indent=1) + "\n")
