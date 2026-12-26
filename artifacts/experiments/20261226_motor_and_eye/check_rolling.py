"""Compare accumulated sampled offers at multiple ages with full recalculation."""

from context import torch, HERE
from types import SimpleNamespace
from rolling import Rolling
import check_local as t
import sys, json
from gpu_checks import interval


@torch.no_grad()
def run(device):
    t.dev = dev = torch.device(device)
    m, mo, f, cfg, ck = t.load()
    m.eval()
    mo.eval()
    b = 2 if device == "cpu" else 8
    st = t.take_ck(ck, m, list(range(b)))
    mo.entries = 8192
    assert not f.watching
    ref = st.t
    tab = Rolling(f, st)
    out = {}
    with t.mode():
        for a in [8, 9, 25, 63, 64, 128, 512, ref - 2, ref - 1]:
            if a >= ref or tab.stop >= a:
                continue
            st.t = a
            row = torch.full((b, 1), a, device=dev, dtype=torch.long)
            s = SimpleNamespace(row=row, start=torch.full_like(row, 8), pos=t.position(st, slice(a, a + 1)))
            dice, other = [torch.Generator(dev).manual_seed(3126) for _ in range(2)]

            def native():
                return mo.remember(f, st, s, draw=dice)

            def quick():
                tab.stop = a - 1
                return tab.bank(mo, f, st, s, other)

            u = native()
            z = tab.bank(mo, f, st, s, other)
            assert torch.equal(dice.get_state(), other.get_state())
            errors = [t.rel(x, y) for x, y in zip(u, z)]
            assert torch.equal(u[0][..., 244:], z[0][..., 244:])
            assert max(q["rel"] for q in errors) < 0.001, errors
            print(a, errors, flush=True)
            entry = out[a] = dict(errors=errors)
            if a in (64, 512, ref - 1) and device == "cuda":
                entry.update(native=interval(native, 15, 2), quick=interval(quick, 15, 2))
                print("clock", entry, flush=True)
    (HERE / f"rolling_{device}.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    run(sys.argv[1])
