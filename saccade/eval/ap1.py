"""AP1's published eye and causal, full-episode S1 replay. See design/AP1_S1.md."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from saccade import data as D, model as M, train as T, gaze_rollout as GR
from saccade.gaze_credit import CREDIT_TARGETS
from . import gates as G, calib


def generator(device, seed):
    return torch.Generator(device=device).manual_seed(int(seed))


def validate_eye(ck):
    eye = ck.get("fixation_controller")
    if not eye or eye.get("credit_targets") != CREDIT_TARGETS:
        raise ValueError("Missing AP1 eye or incompatible credit targets")
    if eye["settings"] != ck["cfg"]["fixation"]["predictive_eye"]:
        raise ValueError("Checkpoint eye settings disagree with the trained recipe")
    version = eye["served_version"]
    if not 0 <= version <= eye["version"] or (version and not eye["initialized"]):
        raise ValueError("Invalid publication version")
    if (
        not torch.isfinite(eye["mean"]).all()
        or not torch.isfinite(eye["std"]).all()
        or (eye["std"] <= 0).any()
    ):
        raise ValueError("Invalid gaze normalization")
    if eye["settings"]["temperature"] <= 0 or eye["settings"]["inference_share"] != 1.0:
        raise ValueError("Expected AP1 inference settings")
    return version


@torch.no_grad()
def forecasts(model, cfg, bp, c):
    """Before the target percept. Integrate continuation over reward for marginal death probability."""
    head = model.outcome
    with T.autocast(bp.device, cfg):
        h = head.features(bp, None)
        lp = head.bin_logp(h)
        r = c["reward"]
        cond = head.cont_logit(h, r).float()
        mass = lp.gather(-1, head.bin_of(r)[..., None]).squeeze(-1)
        # Bounded even for a 2500-step episode.
        probs = []
        for chunk in h[0].split(64):
            values = head.bin_value[None].expand(len(chunk), -1)
            logits = head.cont_logit(chunk[:, None].expand(-1, len(head.bin_value), -1), values)
            probs.append((-logits.float()).sigmoid())
    death = (torch.cat(probs) * lp[0].exp()).sum(-1)
    log_cont = F.logsigmoid(torch.where(c["terminated"], -cond, cond))
    return dict(forecast_reward=mass[0].cpu(), forecast_cont=log_cont[0].cpu(), forecast_death=death.cpu())


class Audit:
    def before(self, *args):
        pass

    def after(self, *args):
        pass


def groups(lengths, lanes=16, limit=4096):
    """Sort only for packing. Each lane is one episode from reset to termination, with right padding."""
    order = np.argsort(-np.asarray(lengths), kind="stable")
    left = 0
    while left < len(order):
        size = min(lanes, max(1, limit // int(lengths[order[left]])))
        yield order[left : left + size]
        left += size


def sample_fixation(rollout, pc, vc, command, memory, u, pos):
    den = rollout.model.denoiser
    tc = rollout.context
    code = torch.full_like(command, M.shortcut_code(tc, den.k_max.bit_length() - 1, den.k_max))
    base = GR.physical_base(den, pc, vc, memory[1], code, command)
    spatial = None
    if den.spatial:                                                      # the look pass's temporal rotations (spatial RoPE)
        a = den.time_angles(pos.new_zeros((), dtype=torch.float), pos).unsqueeze(-3)
        spatial = a.cos(), a.sin()
    features = GR.take_windows(GR.current_tokens(den, base, memory[0], rollout.rotary, spatial), rollout.windows)
    with torch.autocast(pc.device.type, enabled=False):
        probs = GR.probabilities(
            rollout.head, features, rollout.mean, rollout.std, rollout.temperature, rollout.mixture
        )
        ix = torch.searchsorted(probs.double().cumsum(-1), u.contiguous()).clamp_max(len(rollout.centres) - 1)
        return rollout.centres[ix]


class Evaluation:
    def __init__(self, ck, path, smoke, device):
        self.cfg = cfg = ck["cfg"]
        self.dev = device
        self.started = time.monotonic()
        self.path = Path(path)
        self.smoke = smoke
        self.version = validate_eye(ck)
        if cfg["data"]["corpus"] != "artifacts/craftax_support_v2" or cfg["data"]["context_prefix"] != 8:
            raise ValueError("This S1 panel requires Craftax support-v2 and the eight-frame context")
        e = ck["fixation_controller"]
        self.head = GR.LookHead(2 * cfg["denoiser"]["width"]).to(device)
        self.head.load_state_dict(e["published"])
        self.head.eval().requires_grad_(False)
        self.mean, self.std = [e[k].to(device) for k in ("mean", "std")]
        self.identity = dict(
            scope="smoke" if smoke else "full",
            recipe="AP1",
            temporal_positions=cfg["denoiser"]["positions"]["temporal"],
            eye=dict(
                policy="published" if self.version else "uniform_no_release",
                served_version=self.version,
                candidate_version=e["version"],
                inference_share=float(bool(self.version)),
                training_share=e["settings"]["learned_share"],
                first_frame="uniform",
            ),
            provenance=ck.get("provenance"),
            sources=evaluation_sources(),
        )
        if not smoke:
            T.validate_resume(ck, T.load_cfg(), ck["world_seed"], T.run_provenance(cfg))

    def rollout(self, model):
        r = self.cfg["fixation"]["predictive_eye"]

        def val(n):
            return torch.tensor(float(n), device=self.dev)

        eye = GR.Rollout(
            model,
            self.head,
            self.mean,
            self.std,
            val(r["temperature"]),
            val(bool(self.version)),
            r["record_tile"],
            self.cfg["p1"]["precision"] == "bf16_autocast",
        )
        eye.context = self.cfg["edm"]["shortcut"]["context_signal"]
        return eye

    @torch.no_grad()
    def acquire(self, model, L, seed):
        """Reuse the same causal rollout as training, with its publication frozen. No trace files opened."""
        from .s1 import episodes

        eps = episodes(L)
        tape = [None] * len(eps)
        lengths = L["ep_T"].astype(int) + 1
        size = None
        for j, ids in enumerate(groups(lengths)):
            group = [eps[i] for i in ids]
            width = int(max(lengths[ids]))
            b = len(ids)
            rows = [
                [(i, i + 1, t, 1, 1) if t <= ep.T else None for t in range(width)]
                for i, ep in enumerate(group)
            ]
            data = T.tensors(D.gather(group, rows, sensor=self.cfg["memory"]["sensor"]), self.dev)
            # Rebuilding the small recording graph when batch size changes keeps its state shapes exact.
            if b != size:
                eye = self.rollout(model)
                size = b
            key = seed + int(ids[0]) * 3
            uniform = torch.rand(
                (b, width), dtype=torch.float64, device=self.dev, generator=generator(self.dev, key)
            )
            carry = model.belief.initial(b, self.dev)
            initial = torch.zeros(b, 1, self.cfg["belief"]["width"], device=self.dev)
            rec = model.record.zero(b, self.dev)
            looks, _ = eye(data, 0, carry, initial, rec, uniform, eye.context, key + 1, Audit())
            centres = eye.centres[looks].cpu().numpy()
            for lane, i in enumerate(ids):
                tape[i] = centres[lane, : lengths[i]].copy()
            if j % 25 == 0:
                print("acquired", j, "batches", round(time.monotonic() - self.started, 1), flush=True)
        return tape

    def encode(self, model, tr, dv, untrained):
        from .s1 import encode

        self.eye = self.rollout(model)
        for name, L in [("train400", tr), ("dev", dv)]:
            ids = list(zip(L["ep_shard"], L["ep_slot"]))
            if len(ids) != len(set(ids)):
                raise ValueError("Duplicate physical episode")
            if name == "train400":
                train = set(ids)
            elif train.intersection(ids):
                raise ValueError("Train and DEV overlap")
        if not self.smoke and (len(tr["ep_T"]) != 400 or len(dv["ep_T"]) != 1009):
            raise ValueError("Expected the complete probe and DEV banks")
        if self.version:
            train_tape = self.acquire(model, tr, 4153901)
            dev_tape = self.acquire(model, dv, 4173901)
        else:
            train_tape = dev_tape = None

        def run(L, fix, reference):
            data = encode(model, L, self.cfg, reference, ap1=fix, retain=False)
            # Only the real acquired sequence is replayed during one-step generation.
            for r in data:
                r.pop("record_every", None)
                r.pop("reads", None)
            return data

        # The fixed uniform-history comparator sees exactly the same actions, targets and outcomes.
        baseline = None
        if self.version:
            baseline = forecast_rows(encode(model, dv, self.cfg, retain=False))
        a = run(tr, train_tape, untrained)
        b = run(dv, dev_tape, untrained)
        self.identity["eye"].update(eye_report(b, baseline))
        from .s1 import LABELS
        from .ap1_replay import FACTS

        self.identity["engine_panel"] = dict(FACTS)
        self.identity["evaluation_inputs"] = {
            str(p.relative_to(T.ROOT)): T.file_sha256(p)
            for p in [
                LABELS / "s0_train400_labels.npz",
                LABELS / "s0_dev_labels.npz",
                LABELS / "s0_calib.json",
                T.ROOT / "artifacts/eda/system_design_v1/acuity/acuity_precision.json",
            ]
        }
        self.identity.update(
            train_episodes=len(a), dev_episodes=len(b), encode_seconds=time.monotonic() - self.started
        )
        return a, b

    def replay(self, model, enc, L, reader, n, rng, res):
        from .ap1_replay import replay, CONTROLS
        from .ap1_metrics import readings, changed_returns, changed_report

        ep = rng.choice(len(enc), n, p=L["ep_T"] / float(L["ep_T"].sum()))
        ts = np.array([rng.integers(1, len(enc[e]["p"])) for e in ep])
        t0 = time.monotonic()
        # Append a separate census after the paired sample. Labels select evaluation rows only.
        # Exclude it from every random-panel estimate, the release decision and the classifier.
        rare = changed_returns(L)
        cut = min(CONTROLS, n)
        end = cut + len(rare)

        def include(x, j):
            return np.concatenate([x[:cut], rare[:, j], x[cut:]])

        gen, side, forks = replay(self, model, enc, L, include(ep, 0), include(ts, 1), control_count=end)

        def supplement(data):
            return {k: v[cut:end] for k, v in data.items()}

        rare_gen, rare_prior = supplement(gen), supplement(side["prior"])
        gen = {k: torch.cat([v[:cut], v[end:]]) for k, v in gen.items()}
        side = {arm: {k: v[:cut] for k, v in data.items()} for arm, data in side.items()}
        res["s1_ap1"] = readings(reader, enc, L, ep, ts, gen, side, forks, self.dev)
        res["s1_ap1"]["different_on_return_census"] = changed_report(
            reader, enc, rare, rare_gen, rare_prior, self.dev
        )
        res["s1_ap1"]["replay_seconds"] = time.monotonic() - t0
        res["s1_ap1"]["samples"] = save_samples(
            self.path, res, enc, L, ep, ts, gen, side, forks[0], (rare, rare_gen, rare_prior)
        )
        return ep, ts, gen

    def finish(self, res):
        import resource

        c = res["s1_3"]
        c["classifier_condition"] = "recent history, predicted belief, command, sensed displacement"
        c["classifier_outcome"] = (
            "sampled periphery, lighting, own gaze, crop, forecast reward and termination"
        )
        c["power_status"] = (
            "measured" if all(v["reject_chance"] for v in c["power"].values()) else "insufficient"
        )
        res["elapsed_seconds"] = time.monotonic() - self.started
        res["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
        res["peak_host_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if self.smoke:
            block = res["s3_perception_blocker"]
            block["smoke_reading"] = block["status"]
            block["status"] = "unmeasured"


def save_samples(path, res, enc, L, ep, ts, gen, side, forks, supplement=None):
    """Keep the actual evaluation samples. Re-inspection of reader errors should not require another replay."""
    arrays = dict(
        checkpoint_sha256=res["checkpoint_sha256"],
        episode=ep,
        time=ts,
        shard=L["ep_shard"][ep],
        slot=L["ep_slot"][ep],
        gaze_history=torch.cat([r["fix"] for r in enc]).byte().numpy(),
        history_lengths=np.array([len(r["fix"]) for r in enc]),
    )

    def add(prefix, key, tensor):
        # Percept storage follows the classifier protocol. Keep scalar rewards at the original precision.
        arrays[prefix + "_" + key] = (
            tensor.half() if key in {"p", "v", "g", "sensed", "previous"} else tensor
        ).numpy()

    for k, v in gen.items():
        add("generated", k, v)
    for arm, z in side.items():
        for k, v in z.items():
            add(arm, k, v)
    if forks:
        arrays["fork_index"] = np.array([r["index"] for r in forks])
        for k in ("p", "v", "sensed", "mean", "previous"):
            add("fork", k, torch.stack([r[k] for r in forks]))
    if supplement is not None:
        rows, generated, prior = supplement
        arrays["different_on_return"] = rows
        for key in ("p", "v"):
            add("different_intact", key, generated[key])
            add("different_prior", key, prior[key])
    dest = path.with_suffix(".samples.npz")
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as file:
        np.savez_compressed(file, **arrays)
    tmp.replace(dest)
    return dict(
        path=str(dest),
        sha256=T.file_sha256(dest),
        precision="fp16 percepts",
        control_rows="first paired_transitions",
    )


def evaluation_sources():
    files = (
        "s1.py",
        "ap1.py",
        "ap1_metrics.py",
        "ap1_replay.py",
        "gates.py",
        "calib.py",
        "probe.py",
        "after_p1.py",
    )
    return {name: T.file_sha256(Path(__file__).with_name(name)) for name in files}


def source_digest():
    return hashlib.sha256(json.dumps(evaluation_sources(), sort_keys=True).encode()).hexdigest()


def forecast_rows(enc):
    keys = ("forecast_reward", "forecast_cont", "forecast_death", "reward", "terminated", "common_tsp")
    return {k: np.concatenate([r[k][1:].numpy() for r in enc]) for k in keys}


def eye_report(enc, baseline):
    rows = forecast_rows(enc)
    ep = np.repeat(np.arange(len(enc)), [len(r["fix"]) - 1 for r in enc])
    fx = torch.cat([r["fix"][1:] for r in enc])
    counts = torch.bincount((fx[:, 0] - 1) * 7 + fx[:, 1] - 1, minlength=49).reshape(7, 7)
    death = rows["terminated"].astype(bool)
    p = rows["forecast_death"]
    result = dict(
        death=calib.score(np.where(death, p, 1 - p), p, death, ep),
        gaze_counts=counts.tolist(),
        tape_sha256=hashlib.sha256(fx.numpy().tobytes()).hexdigest(),
        outcome={},
        uniform_comparison="paired" if baseline is not None else "unmeasured",
    )
    for tag, key, mask in [
        ("reward", "forecast_reward", np.ones_like(death)),
        ("changed_reward", "forecast_reward", rows["reward"] != 0),
        ("continuation", "forecast_cont", ~death),
        ("termination", "forecast_cont", death),
        ("joint", "joint", np.ones_like(death)),
    ]:

        def nll(z):
            return -(z["forecast_reward"] + z["forecast_cont"] if key == "joint" else z[key])

        val = {"nll": G.estimate(nll(rows), mask, ep)}
        if baseline is not None:
            if not all(np.array_equal(baseline[k], rows[k]) for k in ("reward", "terminated")):
                raise ValueError("Unpaired gaze controls")
            val["uniform_nll"] = G.estimate(nll(baseline), mask, ep)
            val["delta_nll"] = G.estimate(nll(rows) - nll(baseline), mask, ep)
        result["outcome"][tag] = val
    if baseline is not None:
        probe = rows["common_tsp"]
        result["common_tsp_nats_per_rgb"] = dict(
            inference=G.estimate(probe, np.ones_like(death), ep),
            uniform=G.estimate(baseline["common_tsp"], np.ones_like(death), ep),
            delta_nll=G.estimate(probe - baseline["common_tsp"], np.ones_like(death), ep),
        )
    return result
