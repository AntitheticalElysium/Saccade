"""Test sharing draws in matched arms even as the projection and history change."""

from context import M, TR, D, torch, WORLD, HERE
import inspect, sys, json
import course as C
import check_local as t
import check_stream as chk


def cpu_replay():
    sys.path.insert(0, str(HERE.parent / "20261223_writer_review"))
    sys.path.insert(0, str(HERE.parent / "20261226_memory_review"))
    from maze_cpu import cpu
    from cpu_monitor import literal

    M.AS.Recall.apply = staticmethod(literal)
    scope = vars(__import__("cpu")).copy()
    before = "(b + h)[:, :, None, :] - torch.diag_embed(h)"
    source = inspect.getsource(cpu)
    assert before in source
    exec(source.replace(before, "b[:, :, None, :] + (h[:, :, None, :] - torch.diag_embed(h))"), scope)
    M.FunctionalMamba3.forward = scope["cpu"]


def test(device):
    t.dev = dev = torch.device(device)
    if device == "cpu":
        cpu_replay()
    else:
        TR.pin_kernels()
    torch.manual_seed(279)
    m, old, f, cfg, ck = t.load()
    m.eval().requires_grad_(False)
    st, x, history = chk.fixture(m, old, f, cfg, ck)
    mo = C.Motor(cfg, sum(f.moments.values()), "carry").to(device)
    mo.entries = old.entries
    mo.load_state_dict(old.state_dict())
    if device == "cpu":
        for a in mo.asks.values():
            a.back.register_forward_pre_hook(lambda m, x: (x[0].float(),))
    out = {}
    with t.mode():
        source = C.Offers(old, f, st, x, torch.Generator(dev).manual_seed(17))
        with torch.no_grad():
            mo.whole.weight.add_(0.004 * torch.randn_like(mo.whole.weight))
        z = torch.randn(1, x.row.shape[1], cfg["data"]["actions"], device=dev)
        rows = []
        direct_grad = torch.randn_like(source.v)
        for step in range(8):
            ctx = source.for_motor(mo) if step % 2 else mo.remember(f, st, x, draw=torch.Generator(dev).manual_seed(17))
            # Same injected derivative, before the potentially nondeterministic attention backward.
            raw = torch.autograd.grad(ctx[1], mo.whole.weight, direct_grad, retain_graph=True)[0]
            ans = mo.decide(f, x, ctx, chk.joined(history))
            g = torch.autograd.grad(ans.logits, mo.whole.weight, z)
            rows.append([ans.logits.detach(), g[0], *ctx[:2], raw])
        for key, a, b in zip(["choice", "whole_grad", "key", "values", "injected_gradient"], rows[0], rows[1], strict=True):
            out[key] = t.rel(a.detach(), b.detach())
            if key == "whole_grad":
                # Calibrate the end-to-end gradient against repeated calls of
                # the identical SDPA graph. Keep its earlier failure visible.
                out["within"] = [
                    t.rel(rows[i][1], rows[j][1])["rel"] for i in range(8) for j in range(i + 1, 8) if i % 2 == j % 2
                ]
                out["across"] = [
                    t.rel(rows[i][1], rows[j][1])["rel"] for i in range(8) for j in range(i + 1, 8) if i % 2 != j % 2
                ]
                assert max(out["across"]) < max(1.0e-4, 2 * max(out["within"])) and a.norm() > 0.001, out
            elif key == "injected_gradient":
                assert out[key]["rel"] < 1e-4 and a.norm() > 0.001, out
            else:
                assert not out[key]["changed"], out
    print(out, flush=True)
    del source, ck, mo, old, st, x, rows
    eps = D.load_split(cfg)["train"]
    if device == "cpu":
        # Two 64-step real teacher blocks, enough to catch latent record and stream errors.
        src = (
            inspect.getsource(C.Stream)
            .replace("torch.device('cuda')", "torch.device('cpu')")
            .replace('torch.device("cuda")', 'torch.device("cpu")')
        )
        exec(src, vars(C))
        C.autocast = t.mode
    streams = 2
    e = C.Stream(m, cfg, eps, streams, 271)
    actual = []
    for j in range(2):
        seen, c = e.step()
        mask = seen.teach < cfg["data"]["actions"]
        assert not any(seen.there[k].any() for k in f.NEXT)
        assert (seen.row < e.st.t).all()
        actual.append(dict(labels=int(mask.sum()), cursor=int(e.st.t), first=int(c["first"][:, e.P :].sum())))
        print(actual[-1], flush=True)
    out["streams"] = actual
    (HERE / f"offers_{WORLD}_{device}.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    test(sys.argv[1])
