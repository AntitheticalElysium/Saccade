"""A short joint experiment. Private optimizer, uniform tape. No framing as a full launch."""

import sys
import copy
import json
import contextlib
import numpy as np
import torch

import local
import session as S
from runtime import M, TR, FAST, install, optimized, check, configuration, D
import place_ref
from reference import slow

GROUP = "frame+panel+pair+batch+nograd+memo+cast+sight"


def build(dev, n, cap=520):
    torch.manual_seed(711)
    cfg = configuration()
    cfg["data"]["channels"] = 3
    split = D.load_split(cfg)
    m = M.M0(cfg)
    m.sensor = local.Camera()
    m.denoiser.checkpoint = dev == "cuda"
    m.to(dev)
    m.train()
    g = m.param_groups()
    assert {p for group in g for p in group["params"]} == set(m.parameters())
    opts = torch.optim.AdamW(g, lr=1.0e-4, betas=cfg["optimizer"]["betas"], eps=cfg["optimizer"]["eps"])
    m.denoiser.place.fields.join(25_600_000)
    m.denoiser.place.fields.watching = False
    cache = torch.zeros(n, 9, 256, device=dev)
    st = m.denoiser.place.store(n, cap, dev, blank=8)
    st.first_observation = 8
    st.ROWS = dict(st.ROWS, camera_var=0.0004)
    st.camera_var = torch.full((n, cap), 0.0004, device=dev)
    h = S.initial(n, dev)
    carry = m.belief.initial(n, dev)
    state = dict(h=h, cache=cache, store=st, carry=carry, record=m.record.zero(n, dev))
    streams = D.Streams(split["train"][:72], n, 8, seed=9, sensor=None)
    return m, cfg, opts, state, streams


@contextlib.contextmanager
def context(device, engine="fast"):
    if device == "cuda":
        with install(FAST), optimized(GROUP), S.routed(True, True), place_ref.choice(engine):
            yield
    else:
        with slow(), S.routed(False, False):
            yield


def scalar(net):
    return float(
        torch.sqrt(
            torch.stack([p.grad.norm().square() for p in net.parameters() if p.grad is not None]).sum()
        )
    )


def step(
    m,
    cfg,
    opt,
    state,
    raw,
    i,
    mode="fast",
    update=True,
    noise=0.05,
    exclude=False,
    rows=2048,
    cells=12,
    take=False,
    bootstrap=False,
    chronology=False,
):
    dev = state["cache"].device
    short, recorded = S.instrument(raw, dev, noise, 1254 + i)
    st, h = state["store"], state["h"]
    with torch.no_grad(), TR.autocast(dev, cfg):
        right = {
            k: torch.as_tensor(v[:, 7:9], device=dev)
            for k, v in short.items()
            if k in ("reward", "terminated", "first", "valid", "prev_action")
        }
        m.denoiser.place.settle(
            st,
            right,
            1,
            m.outcome.surprise(state["cache"][:, -1], right["reward"][:, 1], right["terminated"][:, 1]),
        )
    torch.manual_seed(14171 + i)
    if update:
        opt.zero_grad(set_to_none=True)
    if chronology:
        from chronology import Publication

        # The chronological history refresh only needs the sensory step
        # from this packet. It must not use a simulated depth or position.
        empty = np.zeros((*short["felt"].shape[:2], M.SP.SIZE), dtype=np.float32)
        empty[..., -3:] = short["felt"][..., :3]
        short["position"] = empty
        op = Publication(m, short, h, recorded, st, i + 83, mode == "fast", exclude, rows, cells)
    else:
        op = S.Segment(m, short, h, recorded, st, i + 83, mode == "fast", exclude, rows, cells)
    m.current_segment = op
    experiment = []

    def hook(mod, args, out):
        experiment.append(out[0].detach().clone())

    if take:
        signal = m.denoiser.register_forward_hook(hook)
    try:
        with op.active():
            terms, carry, cache, rst = TR.p1_losses(
                m,
                short,
                state["carry"],
                state["cache"],
                cfg,
                np.arange(len(recorded)) % 4 == i % 4 if bootstrap else np.zeros(len(recorded), bool),
                i + 6000 if bootstrap else i,
                state["record"],
                st,
            )
        loc, photo = op.supervision()
        base = m.harmoniser(TR.groups(terms)) + terms["noise"] + terms["movement"] + terms["distance"]
        loss = base + loc + photo
        if update:
            loss.backward()
            size = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
    finally:
        del m.current_segment
        if take:
            signal.remove()
    op.save()
    st.t += recorded.shape[1]
    M.carry_put(state["carry"], slice(None), carry)
    state.update(h=op.next, cache=cache.detach(), record=rst.detach())
    m.denoiser.place.fields.felt.clear()
    if not take:
        return loss.detach()
    result = {
        "loss": loss.item(),
        "position": loc.item(),
        "photo": photo.item(),
        "g1": terms["g1"].item(),
        "known": op.samples[3].sum(1).tolist(),
        "reads": len(op.recorded[0]),
    }
    if chronology:
        result["revisions"] = [float(v) for v in op.shifts]
        result["poses_by_span"] = [int(b.samples[3].sum()) for b in op.blocks]
    if update:
        grads = {"scene": scalar(m.denoiser), "belief": scalar(m.belief), "range": scalar(m.sensor.dnn)}
        grads.update({f"trust-{j}": scalar(m.sensor.trust[j]) for j in range(3)})
        grads.update({f"look-{j}": scalar(m.belief.recollection.question[j]) for j in range(3)})
        grads["focus"] = float(m.sensor.sharp.grad.norm())
        result.update(derivatives=grads, global_grad=float(size))
    test = {
        name: v.detach().cpu()
        for name, v in dict(
            pre=op.before, cov=op.sigma, x=op.post, variance=op.p, picture=experiment[0][:, 8:], after=cache
        ).items()
    }
    assert all(torch.isfinite(v).all() for v in test.values()) and np.isfinite(loss.item())
    return result, test


def gap(a, b):
    return float((a - b).abs().max())


def marks(path, dev="cpu"):
    if dev == "cuda":
        check()
        TR.pin_kernels()
        torch.cuda.set_per_process_memory_fraction(0.85)
    n, t = (2, 16) if dev == "cpu" else (2, 64)
    net, cfg, opt, state, streams = build(dev, n, 5 * t + 8)
    saved = {"device": dev, "n": n, "length": t, "samples": []}
    with context(dev):
        # No recorded camera state, no depth decoder trained on simulator geometry.
        for j in range(2):
            ans, _ = step(net, cfg, opt, state, streams.next(t), j, take=True)
            saved["samples"].append(ans)
        original = streams.next(t)
        keep = copy.deepcopy(state)
        saved_state = copy.deepcopy(net.state_dict())

        def test(data, exclude=False):
            net.load_state_dict(saved_state)
            with torch.no_grad():
                return step(
                    net, cfg, opt, copy.deepcopy(keep), data, 2, exclude=exclude, update=False, take=True
                )

        _, ok = test(original)
        changed = copy.deepcopy(original)
        changed["position"].fill(17)
        changed["frames"][..., 3] = 255 - changed["frames"][..., 3]
        _, forbidden = test(changed)
        saved["privileged"] = {k: gap(a, forbidden[k]) for k, a in ok.items()}
        at = t // 2
        other = copy.deepcopy(original)
        other["frames"][:, 8 + at, :, :, :3] = 255 - other["frames"][:, 8 + at, :, :, :3]
        _, new = test(other)
        saved["swapped"] = {
            k: dict(
                before=gap(a[:, :at], new[k][:, :at]),
                now=gap(a[:, at], new[k][:, at]),
                later=gap(a[:, at + 1 :], new[k][:, at + 1 :]),
            )
            for k, a in ok.items()
            if k != "after"
        }
        _, blind = test(original, True)
        saved["no_match"] = {k: gap(a, blind[k]) for k, a in ok.items()}
        # Compare the same post-reset block with a different earlier world.
        reset = copy.deepcopy(original)
        j0 = 8 + at
        reset["first"][:, j0] = True
        reset["prev_action"][:, j0] = -1
        reset["world"][:, j0:] += 100
        reset["episode"][:, j0:] += 100000
        reset["felt"][:, j0, :3] = 0.0
        _, known = test(reset)
        past = copy.deepcopy(reset)
        past["frames"][:, :j0, :, :, :3] = 255 - past["frames"][:, :j0, :, :, :3]
        _, unknown = test(past)
        saved["reset"] = {k: gap(x[:, at:], unknown[k][:, at:]) for k, x in known.items() if k != "after"}
    report = local.HERE / (path + ".json")
    report.write_text(json.dumps(saved, indent=1, allow_nan=False) + "\n")
    print(json.dumps(dict(saved, samples=None))[:1800], flush=True)


if __name__ == "__main__":
    marks(*sys.argv[1:])
