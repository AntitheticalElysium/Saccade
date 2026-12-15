"""CPU autocast and live-weight checks. CUDA graph timing is a separate test."""
import json
from importlib import import_module
from pathlib import Path
from types import MethodType
from time import perf_counter

import torch

from saccade import gaze_rollout as GR, model as M
from .fast import EyeWeights

TRAIN = import_module("artifacts.experiments.20261208_craftax_eye_only.train")
REF = import_module("artifacts.experiments.20261119_increment_localization.localize")
HERE = Path(__file__).resolve().parent


def cpu_reference(world):
    for layer in world.belief.mixers:
        layer.forward = MethodType(REF.mamba3_cpu, layer)


@torch.no_grad()
def scan(world, eye, frames, actions, first, uniform):
    n, t = first.shape
    den, belief = world.denoiser, world.belief
    trace = []
    carry = belief.initial(n, "cpu")
    pred = torch.zeros(n, 256)
    with torch.autocast("cpu", torch.bfloat16, cache_enabled=False):
        p, v = world.perception.periphery(frames)
        rin, rst = world.record.scan(world.record.input(p), first, world.record.zero(n))
        code = torch.full_like(actions, M.shortcut_code(7, 3, den.k_max))
        base = GR.physical_base(den, p, v, rin, code, actions)
        for i in range(t):
            q = slice(i, i+1)
            prior = belief.memory((pred*(~first[:, i])[:, None])[:, None])
            x = GR.current_tokens(den, tuple(z[:, q] for z in base), prior, eye.rotary)
            windows = GR.take_windows(x, eye.windows)
            with torch.autocast("cpu", enabled=False):
                prob = GR.probabilities(eye.head, windows, eye.mean, eye.std, eye.temperature, eye.mixture)
                prob = torch.where(first[:, q], torch.full_like(prob, 1/49), prob)
                index = torch.searchsorted(prob.double().cumsum(-1), uniform[:, q].contiguous()).clamp_max(48)
            fix = eye.centres[index]
            g = world.perception.sharp(M.crop(frames[:, i], fix[:, 0]))[:, None]
            emb = belief.percept_embed(M.Percept(p[:, q], g, v[:, q], fix), rst[:, q])
            tok = belief.tokens(emb, torch.zeros(n, 1), first[:, q], actions[:, q])
            y, carry = belief(tok, GR.reset_carry(carry, first[:, i]), backend="contiguous")
            pred = y[:, 1]
            trace.append((index, prob, pred, windows, emb, g))
    return (*tuple(torch.cat(a) for a in zip(*trace)), *(getattr(c, f) for c in carry for f in c.__dataclass_fields__))


def main():
    torch.set_num_threads(2)
    torch.manual_seed(281206)
    model = TRAIN.load_world(torch.device("cpu"))[1]
    mirror = EyeWeights(model)
    for world in (model, mirror.model):
        cpu_reference(world)
    state = TRAIN.load(TRAIN.HERE/"run/train/eye_5000.pt")["eye"]
    head = TRAIN.ARM.LookHead(512).eval()
    head.load_state_dict(state["candidate"])
    eye = GR.Rollout(model, head, state["mean"], state["std"], .125, .8, 32, True)
    frames = torch.randint(256,(4,9,63,63,3),dtype=torch.uint8)
    actions = torch.randint(17,(4,9))
    first = torch.zeros_like(actions,dtype=torch.bool)
    first[:,0] = True
    first[1,3] = True
    first[2,5] = True
    uniform = torch.rand(actions.shape,dtype=torch.float64)
    args = eye,frames,actions,first,uniform
    before = [p.data_ptr() for p in mirror.cached]
    batches = []
    previous = None
    for step in range(2):
        if step:
            with torch.no_grad():
                model.denoiser.blocks[2].attn.out.weight.add_(.01*torch.randn_like(model.denoiser.blocks[2].attn.out.weight))
                model.belief.percept_in.weight.mul_(.98)
                model.perception.fovea[0].bias.add_(.025)
        mirror.refresh()
        assert before == [p.data_ptr() for p in mirror.cached]
        assert all(torch.equal(q, p.bfloat16()) for p,q in zip(mirror.original, mirror.cached))
        a = perf_counter()
        expected=scan(model,*args)
        b = perf_counter()
        got=scan(mirror.model,*args)
        c = perf_counter()
        for lhs,rhs in zip(expected,got,strict=True):
            torch.testing.assert_close(lhs,rhs,atol=0,rtol=0)
        delta = None if previous is None else float((expected[1]-previous).abs().max())
        if step:
            assert delta > 0
        previous = expected[1]
        batches.append(dict(decisions=len(expected[0]), exact_tensors=len(expected),
                            live_probability_change=delta, cpu_seconds=[b-a,c-b]))
    report = dict(batches=batches, cache_tensors=len(mirror.cached),
                  cache_elements=sum(v.numel() for v in mirror.cached),
                  cache_bytes=sum(v.numel()*v.element_size() for v in mirror.cached))
    (HERE/"parity.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    main()
