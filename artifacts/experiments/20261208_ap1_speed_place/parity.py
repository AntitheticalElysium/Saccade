"""CPU smoke on all eight attention blocks, four nonzero stores and two teachers."""
from collections import Counter
import json
from pathlib import Path

import torch
from saccade import model as M, train as T
from saccade.tests.test_place import episodes, P
from . import selective
from torch.utils._python_dispatch import TorchDispatchMode


class CountExecution(TorchDispatchMode):
    """Count kernels under the cache, avoiding profiler events from the cache itself."""
    def __init__(self):
        super().__init__()
        self.counts = Counter()

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        if "scaled_dot_product" in str(op):
            self.counts[str(op)] += 1
        return op(*args, **(kwargs or {}))


def trial(model, cfg, mode):
    torch.manual_seed(123)
    den = model.denoiser
    den.zero_grad(set_to_none=True)
    den.checkpoint = True
    uid, ts, pos, valid, fix, _ = episodes(1)
    shape = tuple(uid.shape)
    sample = tuple(torch.randn(*shape, *dims) for dims in ((81,16), (9,64), (8,)))
    action = torch.randint(0,17,shape)
    memory = torch.randn(*shape, 4, 256, requires_grad=True)
    state = den.place.empty(shape[0], P, "cpu")
    writable = den.place.run(state, pos, ts, fix, uid, valid, P)
    if mode != "baseline":
        selective.install(temporal_only=mode=="temporal")
    try:
        with CountExecution() as profiler:
            loss = M.shortcut_loss(den, sample, action, memory, fix, uid, valid,
                                   cfg["edm"]["shortcut"], torch.tensor([True,False]), True,
                                   place=writable)
            loss.sum().backward()
        stats = dict(profiler.counts)
        outputs = {"loss":loss.detach(), "belief_grad":memory.grad, **writable.next_state()}
        outputs.update({"grad_"+k:p.grad for k,p in den.named_parameters() if p.grad is not None})
        return outputs, stats
    finally:
        selective.restore()


def main():
    torch.set_num_threads(1)
    torch.manual_seed(3)
    cfg = T.load_cfg()
    model = M.M0(cfg).train()
    T.set_location(model,cfg)
    with torch.no_grad():
        for p in model.denoiser.parameters():
            p.add_(.025*torch.randn_like(p))
    baseline, ops = trial(model,cfg,"baseline")
    summary = {"baseline":ops}
    for mode in ("baseline","temporal","all"):
        outputs, ops = trial(model,cfg,mode)
        assert outputs.keys()==baseline.keys()
        errors = {k:float((v-baseline[k]).abs().max()) for k,v in outputs.items()
                  if v.is_floating_point() and not torch.equal(v,baseline[k])}
        for key,tensor in outputs.items():
            torch.testing.assert_close(tensor,baseline[key],rtol=0,atol=1e-7 if key.startswith("grad_") else 0)
        summary[mode] = {"matched":len(outputs)-len(errors),"total":len(outputs),
                         "max_abs":max(errors.values(),default=0.),"ops":ops}
        print(mode,json.dumps(summary[mode]),flush=True)
    path = Path(__file__).with_name("parity.json")
    path.write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
