"""Frozen Craftax world, with the exact Pac-Man look-token controller and exposure trace."""
import argparse
from collections import Counter
from hashlib import sha256
import importlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from saccade import data as D, gaze_credit as GC, model as M, predictive_eye as PE, train as T

ARM = importlib.import_module("artifacts.experiments.20261207_ap1p4_joint_look.train")
SCHEDULE = importlib.import_module("artifacts.experiments.20261207_ap1p4_joint_look.scheduled_continue")
HERE = Path(__file__).resolve().parent
CRAFT_CONFIG = HERE.parent / "20261116_p15/run/ckpt_10.pt"
CRAFT_WORLD = HERE.parent / "20261203_past_glimpse_route/run/route/chooser/model_3000.pt"
PAC_RECIPE = ARM.HERE / "run/look_scheduled/ckpt_35.pt"
SEED = ARM.FT.WORLD_SEED
STEPS = ARM.FT.STEPS
FRAMES = ARM.FT.FRAMES_PER_UPDATE
UPDATES = 5000


def load(path, device="cpu"):
    return torch.load(path, map_location=device, weights_only=False, mmap=True)


def load_world(device):
    base = load(CRAFT_CONFIG)["cfg"]
    route = load(CRAFT_WORLD)
    pac = load(PAC_RECIPE)
    assert base["data"]["corpus"] == "artifacts/craftax_support_v2"
    assert route["update"] == 3000
    assert pac["state"]["update"] == ARM.START + UPDATES
    assert pac["fixation_controller"]["credit_targets"] == GC.CREDIT_TARGETS
    cfg = PE.recipe(base)
    cfg["denoiser"]["past_glimpses"] = True
    cfg["fixation"]["predictive_eye"] = dict(pac["cfg"]["fixation"]["predictive_eye"])
    cfg["transfer"] = {"exposure_policy": pac["cfg"]["transfer"]["exposure_policy"]}
    assert cfg["fixation"]["predictive_eye"]["head"] == "look"
    assert cfg["transfer"]["exposure_policy"]["stages"] == [[1500, 1], [2500, 2], [3500, 3], [4500, 4]]
    assert cfg["data"]["streams"] * STEPS == FRAMES
    assert not cfg.get("memory") and "denoiser_noise" not in cfg["record"]
    model = M.M0(cfg)
    indices = [base["losses"]["groups"].index(k) for k in cfg["losses"]["groups"]]
    state = route["model"]
    keys = model.state_dict().keys()
    assert all(key.startswith(("gaze_forecast.", "denoiser.look.")) for key in state.keys() - keys)
    packed = {key: state[key] for key in keys}
    for key in ("harmoniser.log_sigma", "harmoniser.mu"):
        packed[key] = packed[key][indices]
    model.load_state_dict(packed)
    return cfg, model.to(device).eval().requires_grad_(False)


def fingerprint(model):
    digest = sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(str((name, value.shape, value.dtype)).encode())
        digest.update(value.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


@torch.no_grad()
def frozen_step(model, chunk, carry, cache, record, cfg, stage=None):
    """The native P1.5 state/capture path, with no unused losses or second Mamba gradient route."""
    prefix = cfg["data"]["context_prefix"]
    t = T.tensors(chunk, cache.device)
    first, fix = t["first"], t["fixation"]
    with T.autocast(cache.device, cfg):
        cur = model.perception(t["frames"][:, prefix:], fix[:, prefix:])
        hist = model.perception(t["frames"][:, :prefix], fix[:, :prefix])
        record_inputs = torch.cat([model.record.input(x.p, x.g, x.fix) for x in (hist, cur)], 1)
        before, after = model.record.scan(record_inputs, first, record)
        embedded = model.belief.percept_embed(cur, after[:, prefix:])
        tokens = model.belief.tokens(embedded, *(t[k][:, prefix:] for k in ("reward", "terminated", "action")))
        seq = first[:, prefix:].long().cumsum(1).repeat_interleave(2, 1)
        z, new_carry = model.belief(tokens, carry, seq)
        nxt = z[:, 1::2]
        pred = torch.cat([cache.to(nxt.dtype), nxt[:, :-1]], 1) * (~first)[..., None]
        new_cache = torch.cat([pred[:, -prefix:], nxt[:, -1:]], 1).float()
        if stage is not None:
            obs = tuple(torch.cat(pair, 1) for pair in zip(hist.parts(), cur.parts()))
            stage(obs, t["prev_action"], (model.belief.memory(pred), before), fix, None)
    return new_carry, new_cache, after[:, first.shape[1] - prefix - 1]


@torch.no_grad()
def check_native(model, chunk, carry, cache, record, cfg):
    def capture(out):
        return lambda obs, act, mem, fix, place: out.extend((*obs, act, *mem, fix))

    def flatten(state):
        return [getattr(layer, k) for layer in state for k in layer.__dataclass_fields__]

    reference, actual = [], []
    with torch.random.fork_rng(devices=[cache.device.index or 0]):
        expected = T.p1_losses(model, chunk, carry, cache, None, cfg,
                               np.zeros(len(cache), dtype=bool), ARM.START,
                               record=record, gaze_credit=capture(reference))
    c, b, r = frozen_step(model, chunk, carry, cache, record, cfg, capture(actual))
    assert len(reference) == len(actual) == 7
    for a, e in zip([*actual, *flatten(c), b, r],
                    [*reference, *flatten(expected[1]), *expected[2:]], strict=True):
        torch.testing.assert_close(a, e, rtol=0, atol=0)
    return {"capture_tensors": len(actual), "carry_tensors": len(flatten(c)), "exact": True}


def source_identity(cfg):
    identity = T.run_provenance(cfg)
    sources = (CRAFT_CONFIG, CRAFT_WORLD, PAC_RECIPE, Path(__file__), Path(ARM.__file__),
               Path(SCHEDULE.__file__), Path(ARM.JOINT.__file__), Path(ARM.FT.__file__),
               ARM.HERE / "look.py")
    identity["experiment_sha256"] = {str(p.resolve().relative_to(T.ROOT)): T.file_sha256(p) for p in sources}
    return identity


def run(out, stop, check=False):
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(SEED)
    cfg, model = load_world(device)
    start_hash = fingerprint(model)
    identity = source_identity(cfg)
    split = D.load_split(cfg)
    train = split["train"]
    prefix = cfg["data"]["context_prefix"]
    lanes = cfg["data"]["streams"]
    streams = D.Streams(train, lanes, prefix, seed=SEED, targets_offsets=D.frame_offsets(train))
    rows_all = np.array_split(np.arange(lanes), cfg["data"]["accumulate_at_64"])
    carry = model.belief.initial(lanes, device)
    cache = torch.zeros(lanes, prefix + 1, cfg["belief"]["width"], device=device)
    record = T.initial_record(model, lanes, prefix, device)
    PE.Head = ARM.LookHead
    PE.select_sites = ARM.JOINT.sites
    eye = SCHEDULE.ScheduledController(model, cfg, out, device, SEED)
    latest = out / "latest.pt"
    begin, exposure = 0, Counter()
    if latest.exists():
        if check:
            raise ValueError("--check requires a fresh run directory")
        ck = load(latest, device)
        if ck["cfg"] != cfg or ck["fingerprint"] != start_hash or ck["provenance"] != identity:
            raise ValueError("Eye-only experiment source changed on resume")
        streams.load_state(ck["streams"])
        begin, carry, cache, record = (ck[k] for k in ("update", "carry", "cache", "record"))
        exposure.update(ck["exposure"])
        eye.load_state(ck["eye"])
        assert eye.trace_rows == begin * FRAMES
        del ck
    starts = perf_counter()
    print(json.dumps(dict(start=begin, stop=stop, fingerprint=start_hash,
                          split={k: len(v) for k, v in split.items()}, sites=eye.settings)), flush=True)
    for update in range(begin + 1, stop + 1):
        chunk = streams.next(STEPS)
        assert int(chunk["valid"][:, prefix:].sum()) == FRAMES
        before = ARM.START_FRAMES + (update - 1) * FRAMES
        eye.prepare(chunk, streams, carry, cache, record, before, ARM.START + update - 1)
        for rows in rows_all:
            micro = D.select(chunk, rows)
            cin, bin, rin = M.carry_rows(carry, rows), cache[rows], record[rows]
            if check and update in (1, 3, 4):
                print("native parity", update, check_native(model, micro, cin, bin, rin, cfg), flush=True)
            c, b, r = frozen_step(model, micro, cin, bin, rin, cfg, eye.capture(rows))
            M.carry_put(carry, rows, c)
            cache[rows], record[rows] = b, r
        eye.learn(FRAMES)
        exposure[str(PE.RAMP[eye.rung])] += FRAMES
        if update % 100 == 0 or update == stop or (eye.initialized and eye.version == 1 and update <= 160):
            torch.cuda.synchronize()
            print(json.dumps(dict(update=update, labelled=eye.labelled, version=eye.version, fit_steps=eye.updates,
                                  rung=eye.rung, served_version=eye.served_version, frames=eye.trace_rows,
                                  seconds=perf_counter() - starts, peak_gib=torch.cuda.max_memory_allocated() / 2**30)),
                  flush=True)
        if update % 250 == 0 or update == stop:
            assert not any(p.requires_grad or p.grad is not None for p in model.parameters())
            assert fingerprint(model) == start_hash
            assert sum(exposure.values()) == eye.trace_rows == update * FRAMES
            checkpoint = dict(cfg=cfg, update=update, fingerprint=start_hash, provenance=identity,
                              carry=carry, cache=cache, record=record, streams=streams.state(),
                              eye=eye.state(), exposure=dict(exposure))
            T.atomic_checkpoint(checkpoint, latest)
            if update == stop or update in (1500, 2500, 3500, 4500, 5000):
                T.atomic_checkpoint(checkpoint, out / f"eye_{update:04d}.pt")
    print(json.dumps(dict(update=stop, exposure=exposure, world_frozen=True)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--updates", type=int, default=UPDATES)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.out, args.updates, args.check)
