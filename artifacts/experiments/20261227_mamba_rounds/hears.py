"""Does Mamba's question hear what it recalled before? Same inputs, two different pasts: are its questions the same? The maze agent (20261225_grown_together, at two fifths), on the processor, with the project's own Python: CUDA_VISIBLE_DEVICES= .venv/bin/python hears.py"""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "20261226_memory_review"))
import torch
from maze_cpu import net
model, cfg, _ = net(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
b, r = model.belief, model.belief.recollection
torch.manual_seed(0); torch.set_num_threads(4)
T, W, R = 64, cfg["belief"]["width"], 500
M = __import__("maze_cpu").M
x = torch.randn(1, 2 * T, W)
past = lambda s: (torch.manual_seed(s), M.Past(torch.nn.functional.normalize(torch.randn(1, R, r.question.D), dim=-1) * 4, torch.randn(1, R, r.view.out_features), torch.arange(R)[None], torch.tensor([R])))[1]
seen = {}
def run(p, silent_after=None):
    r.tally = []
    inner = []
    hooks = [n.register_forward_hook(lambda m, i, o: inner.append(i[0].detach().clone())) for n in b.norms]      # the stream before each layer
    with torch.no_grad():
        if silent_after is not None:                                     # answers at step 0 only
            ask = r.ask
            r.ask = lambda q, *a: ask(q, *a) * (torch.arange(q.shape[1])[None, :, None] < silent_after)
        y, _ = b(x, (*b.initial(1, "cpu")[:-1], p))
        if silent_after is not None: del r.ask
    [h.remove() for h in hooks]
    q = r.tally[0]; r.tally = None
    return y, q, inner
a, c = run(past(1)), run(past(2))
print("two different pasts: the belief changes by", float((a[0] - c[0]).norm() / a[0].norm()))
for n, u, v in zip(("contents", "weights of the parts", "recency", "nothing"), a[1][:4], c[1][:4]): print(f"  its question, {n}: largest difference {float((u - v).abs().max()):.1e}")
print("the stream before each layer, relative difference:", [round(float((u - v).norm() / u.norm()), 4) for u, v in zip(a[2], c[2])])
a, c = run(past(1), 1), run(past(2), 1)
d = [((u - v)[0, ::2].norm(dim=-1) / u[0, ::2].norm(dim=-1)) for u, v in zip(a[2], c[2])]
print("answers heard at step 0 only; difference in the stream at steps 1, 8 and 63, before layers 4, 5, 6:", [[round(float(q[t]), 4) for t in (1, 8, 63)] for q in d[3:]])
