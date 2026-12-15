"""Bounded follow-up. Regenerate the original drivers and both new drivers, skipping redundant frozen followers."""

import inspect, sys
from . import matched
from .reproduce import configure
from .core import R, OUT, World
import torch, json


class Lesion(World):
    def __init__(self, seed):
        super().__init__(seed, "spatial", "anchor")
        support = json.load(open(OUT / "labels.json"))["by_command"]
        assert [item["cmd"] for item in support] == list(range(self.den.action.num_embeddings))
        self.varied = torch.tensor([item["modes"] > 1 for item in support], device="cuda")

        def remove(mod, inputs, delta):
            return delta * self.allowed

        self.adapter.net.register_forward_hook(remove)

    def generate(self, st, c, t, step, seed, **kwargs):
        self.allowed = self.varied[c["prev_action"][:, t : t + 1]][:, :, None, None]
        return super().generate(st, c, t, step, seed, **kwargs)


def protocol():
    source = inspect.getsource(R.rollout)
    prefix = 'base["correction"] = base["native"]'
    source = source.replace(
        prefix,
        prefix
        + '\n        base["learned"]=base["native"]\n        base["rope"]=base["spatial"]\n        base["lesion"]=base["spatial"]',
    )
    loop = "for name in [lead, *[k for k in ARMS if k != lead]]:"
    assert source.count(loop) == 1
    source = source.replace(
        loop,
        """def measure(prefix,suffix,value):
                    if prefix==lead:save("driver"+suffix,value)
                    if prefix in ("rope","learned","lesion"):save(prefix+suffix,value)
                for name in [lead,*[k for k in ('learned','rope','lesion') if k!=lead]]:""",
    )
    source = source.replace("save(name + ", "measure(name,")
    assert source.count("measure(name,") == 7
    path = OUT / "contrast"
    path.mkdir(exist_ok=True)
    env = dict(vars(R), OUT=path, ARMS=(*matched.ORDER, "lesion"))
    exec(compile(source, "<follow-up no repeated old followers>", "exec"), env)

    def call(ws, seed, panel):
        if "lesion" not in ws:
            ws["lesion"] = Lesion(seed)
        env["rollout"](ws, seed, panel)

    return call


if __name__ == "__main__":
    seed = int(sys.argv[1])
    if seed == 73034:
        configure(4, 2, 1, 1)
    else:
        configure(4, 4, 1, 1)
    matched.code = protocol
    matched.main(seed, "contrast", ("ordinary", "load", "replicate"))
