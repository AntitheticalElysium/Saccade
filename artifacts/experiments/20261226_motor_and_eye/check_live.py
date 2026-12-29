"""Replay recorded sensory data online. Verify before-then-after against computing both in one call."""

from context import torch, D, M, TR, HERE, REVIEW, np
from stream import Motor
from online import Agent
import sys, inspect, json
from context import frozen

if sys.argv[1] == "cpu":
    sys.path.insert(0, str(REVIEW))
    from maze_cpu import cpu

    env = vars(__import__("cpu")).copy()
    exec(
        inspect.getsource(cpu).replace(
            "(b + h)[:, :, None, :] - torch.diag_embed(h)", "b[:, :, None, :] + (h[:, :, None, :] - torch.diag_embed(h))"
        ),
        env,
    )
    M.FunctionalMamba3.forward = env["cpu"]


@torch.no_grad()
def run(dev):
    if dev.type == "cuda":
        TR.pin_kernels()
    m, cfg, ck = frozen(dev)
    f = m.denoiser.place.fields
    mo = Motor(cfg, sum(f.moments.values()), "parallel").to(dev)
    mo.load_state_dict(ck["motor"]["motor"])
    mo.requires_grad_(False).eval()
    if dev.type == "cpu":
        for q in mo.asks.values():
            q.back.register_forward_pre_hook(lambda mod, args: (args[0].float(),))
    z = np.load(REVIEW / "maze_metadata.npz")
    i, j = int(z["g"][0]), int(z["j"][0])
    ep = D.Episode("artifacts/maze_v2", i, j, 1000, f"maze-v2:{i}:{j}")
    n = 71
    raw = TR.tensors(D.gather([ep], [[(0, 1, t, 2, 2) for t in range(n)]], None), dev)
    ctx = torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda")
    comparisons = {}
    with ctx:
        for tag in ("parallel", "split", "carry"):
            mo.kind = tag
            length = n if tag == "split" else 9
            agent = Agent(m, cfg, mo, 1, length, dev, 300, entries=256)
            diff = []
            output = []
            for t in range(length):
                c = {k: x[:, t : t + 1] for k, x in raw.items() if k not in ("action", "prev_action", "fixation", "ts")}
                chosen, logit, _ = agent.step(c, verify=True, forced=raw["action"][:, t : t + 1])
                assert torch.equal(chosen, raw["action"][:, t])
                output.append(logit)
                assert agent.st.t == t + 9
                if t == 64:
                    assert (agent.carry[-1].born >= 0).sum() == 64
            # The same trajectory and RNG, now deferring the two passes until after the look.
            other = Agent(m, cfg, mo, 1, length, dev, 300, entries=256)
            for t in range(length):
                c = {k: x[:, t : t + 1] for k, x in raw.items() if k not in ("action", "prev_action", "fixation", "ts")}
                chosen, y, _ = other.step(c, forced=raw["action"][:, t : t + 1])
                diff.append(float(abs(y - output[t]).max()))
            assert max(diff) < 0.001
            for key in ["codes", "world", "at", "look", "sharp", "value", "there"]:
                torch.testing.assert_close(getattr(other.st, key), getattr(agent.st, key), rtol=0, atol=0)
            comparisons[tag] = dict(steps=length, max_input_error=np.max(agent.drift, 0).tolist(), max_replay=max(diff))
            print(tag, comparisons[tag])
    (HERE / f"live_check_{dev.type}.json").write_text(json.dumps(comparisons, indent=2) + "\n")


if __name__ == "__main__":
    run(torch.device(sys.argv[1] if sys.argv[1] != "gpu" else "cuda"))
