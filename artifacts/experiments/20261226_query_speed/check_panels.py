"""Entire, unsplit temporal graph, split local attention. Compare forward, gradients, output state and draw."""

from base import DIR, WORLD, torch
import check_local as t
import os, sys, json, inspect


def test(w, mo, f, cfg, ck, n, part, entries):
    os.environ["QS_PANEL"] = str(part)
    # Use exactly the same weights, draws and generated test stream as the seam test.
    template = inspect.getsource(t.seam)
    body = template[: template.index("    rows = []")]
    body += """
    def evaluate(tag):
        with install(tag),mode():
            gen=torch.Generator(dev).manual_seed(295)
            y,_,kv=mo(f,st,seen,history,draw=gen)
            ce=F.cross_entropy(y.view(n,-1),labels.flatten(),ignore_index=skip)
            grads=torch.autograd.grad(ce,params,allow_unused=True)
            g=[z.flatten().detach().float() for z in grads if z is not None]
            return (y.detach(),torch.cat(g),torch.cat(g[-len(f.view):]),torch.cat([q.flatten().float() for k in kv for q in k]),gen.get_state())
    baseline=evaluate('base')
    out={}
    for tag in ('pack','pack+panels','pack+panels+redo'):
        got=evaluate(tag)
        assert torch.equal(got[-1],baseline[-1])
        out[tag]=dict(zip(('scores','grad','shared','state'),[rel(a,b) for a,b in zip(baseline[:-1],got[:-1])]))
        print(n,entries,tag,*[out[tag][k]['rel'] for k in out[tag]])
    return out
"""
    ctx = dict(vars(t))
    exec(compile(body, "<seam conditions>", "exec"), ctx)
    return ctx["seam"](w, mo, f, cfg, ck, n, part, entries)


if __name__ == "__main__":
    t.dev = torch.device("cuda" if sys.argv[1] == "gpu" else "cpu")
    torch.set_num_threads(1)
    torch.manual_seed(20261226)
    w, mo, f, cfg, c = t.load()
    t.stats(w)
    t.check_mamba(w, c)
    out = {}
    for n, k, e in [(41, 13, 128), (64, 32, 384)] + (
        [(64, 16, 5120), (256, 64, 320)] if t.dev.type == "cuda" else [(145, 64, 32)]
    ):
        out[str(n)] = test(w, mo, f, cfg, c, n, k, e)
    (DIR / ("panels_" + WORLD + "_" + t.dev.type + ".json")).write_text(json.dumps(out, allow_nan=False, indent=1) + "\n")
