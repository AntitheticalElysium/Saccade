"""Output path checks in the original 96 worlds, same noise and row order including ordinary frames.
The support intervention is diagnostic and uses the learned camera and observed history only.
"""

from pathlib import Path
import copy
import time
import types
from concurrent.futures import ThreadPoolExecutor
import evaluate as E
from evaluate import torch, np, S, DEV

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"


def model():
    m = E.base()
    read = S.load_reader(S.READER, S.CK, DEV)
    nets = E.nets_for(False)
    table = {}
    orig = S.controls
    kind = "request_context"

    def controls(f, aux, bind, names):
        results = orig(f, aux, bind, names + ["latest"])
        for i, h in enumerate(nets[kind]):
            results[f"fixed{str(i)}"] = torch.einsum(
                "cdj,dkj->cdk", results["latest"], h.output.float().sum(1)
            )
        return results

    S.controls = controls
    for i in range(2):
        table[f"latest_adapter{i}"] = (f"static:fixed{i}", None, "base")

    def gate(self, f, *args, **kw):
        self.original(f, *args, **kw)
        observed = f.x.d["gap"][f.rows][:, SLOT]
        # expand() replicates f.t, leaving f.rows as the unrepeated base.
        deny = torch.as_tensor(observed <= 8, device=DEV).flatten().repeat(f.b // len(f.rows))
        f.deny = deny[f.col]

    for old, arm in [(kind, "identity"), ("no_belief", "plain_identity"), (kind, "support")]:
        targets = copy.deepcopy(nets[old])
        for h in targets:
            if arm == "support":
                h.original = h.inputs
                h.inputs = types.MethodType(gate, h)
            else:
                h.output.copy_(torch.eye(16, device=DEV)[None, None] / h.H)
        nets[arm] = targets
        table[arm] = (arm, None, "base")
    return m, read, nets, table


SLOT = S.SLOT


@torch.no_grad()
def main():
    m, read, nets, table = model()
    todo = [w for w in range(216, 312) if not (RUN / f"controls{w}.npz").exists()]
    if not todo:
        return
    tic = time.monotonic()
    with ThreadPoolExecutor(1) as pool:
        task = pool.submit(E.data, todo[0])
        for j, w in enumerate(todo):
            x = E.device(task.result())
            if j + 1 < len(todo):
                task = pool.submit(E.data, todo[j + 1])
            x.model = m
            tab = table.copy()
            if w in (216, 239, 273):
                tab["request_context"] = E.PRESENT["request_context"]
            records = []
            for l0, part in enumerate(S.parts(x, S.candidates(x, False), False)):
                vals, arms = E.pack(m, read, nets, x, part, False, l0, tab)
                records.append(vals)
            fields = ["world", "t", "tag", "cls", "c", "mse", "allmse", "hard", "hits_all", "den_all"]
            out = {k: np.concatenate([rec[k] for rec in records]) for k in fields}
            with np.load(E.RH.RUN / f"test_{w}.npz") as old:
                for field in ("world", "t", "tag", "cls", "c", "den_all"):
                    assert np.array_equal(out[field], old["p_" + field])
                if "request_context" in tab:
                    for i in [0, 1]:
                        oldcol = list(old["p_arms"]).index(f"request_context{i}")
                        for name in ["hard", "mse", "allmse"]:
                            assert np.array_equal(out[name][:, -2 + i], old["p_" + name][:, oldcol]), (
                                w,
                                i,
                                name,
                            )
                    for f in ["mse", "allmse", "hard", "hits_all"]:
                        out[f] = out[f][:, :-2]
                    arms = arms[:-2]
            tmp = RUN / f"transfer{w}.tmp.npz"
            np.savez_compressed(tmp, arms=arms, **out)
            tmp.replace(RUN / f"controls{w}.npz")
            print(
                w,
                round(time.monotonic() - tic, 1),
                round(torch.cuda.max_memory_allocated() / 2**20),
                flush=True,
            )
            del x


if __name__ == "__main__":
    main()
