"""Cancel the CPU reference's diagonal before addition. Same mathematical forward as timing.py.
Also check a no-change result under the exact numerical procedure before accepting it.
"""

import inspect
from maze_cpu import M, cpu
import timing

code = inspect.getsource(cpu)
expr = "(b + h)[:, :, None, :] - torch.diag_embed(h)"
assert code.count(expr) == 1
env = dict(cpu.__globals__)
exec(code.replace(expr, "b[:, :, None, :] + (h[:, :, None, :] - torch.diag_embed(h))"), env)
M.FunctionalMamba3.forward = env["cpu"]


def checked(name, obj):
    for a, v in obj.items():
        if a == "on":
            continue
        for b, read in v.items():
            for field in ("belief", "motor", "present", "denoised"):
                assert read[field]["worst"] < 2e-6, (name, a, b, field, read[field])
    save(name + "_precise", obj)


if __name__ == "__main__":
    save = timing.dump
    timing.dump = checked
    timing.main()
