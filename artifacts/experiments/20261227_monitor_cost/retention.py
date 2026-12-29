"""Checkpoint less selectively during a private, paired continuation. See COMPUTE.md.

Do not call a trainer in the parent directory, change the parent configuration,
save to its log, or alter reference files. CPU mode verifies the choice of saved
activations on an already-trained denoiser. GPU mode requires the final model.
"""

import sys, tempfile, contextlib, json, gc
from pathlib import Path
from common import TR, M, BASE, MODE, torch, np, install, load, B, save, patch
from variants import replacement
from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts
from saccade.predictive_eye import TRACE


def trial(code):
    if code == "base":
        return contextlib.nullcontext()
    assert code in ("last", "two", "attention", "project", "wide", "temporal", "lastproject")
    keep = {"last": (7,), "lastproject": (7,), "two": (6, 7), "temporal": (3, 7)}.get(code, ())

    def select(ctx, op, *args, **kwargs):
        take = any(
            k in str(op)
            for k in (
                "_scaled_dot_product_flash_attention",
                "_scaled_dot_product_efficient_attention",
                "_scaled_dot_product_cudnn_attention",
            )
        )
        if op is torch.ops.aten.mm.default:
            a, w = args[:2]
            # Save a feed-forward down projection or a core attention
            # output only. A second query made inside the memory hook
            # cannot be part of the selection.
            take = (
                w.shape[1] == 256
                and a.shape[0] > 32
                and (
                    (code in ("project", "lastproject", "wide") and w.shape[0] > 256)
                    or (code == "wide" and w.shape[0] == 256)
                )
            )
        return CheckpointPolicy.MUST_SAVE if take else CheckpointPolicy.PREFER_RECOMPUTE

    def plans():
        return create_selective_checkpoint_contexts(select)

    ctx = ",context_fn=plans" if code in ("attention", "project", "wide", "lastproject") else ""
    before = """            if self.checkpoint and self.training:
                tok = checkpoint(lambda z, b=blk, a=a, h=hook: b(z, c, *a, place=h)[0], tok, use_reentrant=False)"""
    after = before.replace("self.training:", "self.training and i not in retained:").replace(
        "use_reentrant=False)", "use_reentrant=False" + ctx + ")"
    )
    op = replacement(M.Denoiser.forward, [(before, after)], plans=plans, retained=keep)
    return patch.object(M.Denoiser, "forward", op)


def flat_grad(net):
    return torch.cat(
        [
            p.grad.detach().float().reshape(-1).cpu()
            if p.grad is not None
            else torch.zeros(p.numel(), dtype=torch.float32)
            for p in net.parameters()
        ]
    )


def gap(ref, obs):
    ref, obs = ref.double(), obs.double()
    delta = ref - obs
    return dict(
        rel=float(delta.norm() / ref.norm().clamp_min(1.0e-12)),
        abs=float(delta.abs().max()),
        cosine=float(torch.nn.functional.cosine_similarity(ref, obs, dim=0)),
    )


def cpu(k):
    m, cfg, ck = load(k, "cpu")
    m.denoiser.train().requires_grad_(True)
    den = m.denoiser
    den.checkpoint = True
    torch.manual_seed(782)
    b, L = 2, 12
    fix = torch.randint(1, 8, (b, L, 2))
    values = tuple(
        torch.randn(b, L, n, branch.in_features) if n else torch.randn(b, L, branch.in_features)
        for n, branch in zip((81, 9, 0), den.inp)
    )
    prev = torch.randint(0, 17, (b, L))
    c = torch.full_like(prev, M.shortcut_code(7, 3, 8))
    life = torch.zeros_like(prev)
    life[1, 7:] = 1
    pos = torch.randint(-2, 3, (b, L, 2))
    known = torch.ones_like(prev, dtype=torch.bool)
    mem = m.belief.memory(torch.randn(b, L, cfg["belief"]["width"])).detach()
    rec = m.record.zero(b, "cpu")[:, None].expand(-1, L, -1, -1).clone()
    direct = {}
    grads = None
    for choice in ["base", "last", "two", "temporal", "attention", "project", "wide", "lastproject"]:
        with trial(choice):
            pe = tuple(z.clone().requires_grad_() for z in values)
            den.zero_grad(set_to_none=True)
            y = den(pe, c, prev, (mem, rec), fix, life, known, pos)
            score = sum((v - q).square().mean() for v, q in zip(y, values))
            score.backward()
            out = torch.cat([z.flatten() for z in y]).detach()
            grad = torch.cat([flat_grad(den), *[z.grad.flatten() for z in pe]])
            if grads is None:
                control = out.clone()
                grads = grad.clone()
            d = dict(outputs=gap(control, out), gradients=gap(grads, grad))
            assert d["outputs"]["abs"] == 0.0 and d["gradients"]["rel"] < 1.0e-5, d
            direct[choice] = d
            print(choice, d, flush=True)
    assert not torch.cuda.is_initialized()
    save("denoiser_cpu", direct)


def resumed(steps, updates, compile_only=False):
    assert steps in (64, 256)
    ckpt = BASE / "ckpt_10.pt"
    if not compile_only:
        assert ckpt.is_file() and ckpt.samefile(BASE / "latest.pt")
    sig = []
    initial = None if compile_only else ckpt.stat()

    def snapshot(m, st):
        if not sig:
            sig.append(flat_grad(m))

    # The controller's two offsets must point only at a new, empty child
    # trace. The trainer reads from the parent, never writes to it.
    trainer = replacement(
        TR.p1,
        [
            (
                "    if latest.exists():\n        ck = torch.load(latest, weights_only=False, map_location=dev)",
                "    assert not checkpoints and not any(out_dir.iterdir()) and out_dir.resolve()!=SOURCE.parent.resolve()\n"
                "    if SOURCE.exists():\n        ck = torch.load(SOURCE, weights_only=False, map_location=dev)",
            ),
            # There is no history in this disposable log to backfill. All
            # original monitors must already be complete on the real run.
            ('    for k in [k for k in range(1, st["next_ckpt"]) if k not in done]:', "    for k in ():"),
            ('longest + P + (steps or max(d["chunk_steps"]))', 'longest + P + max(d["chunk_steps"])'),
            (
                '        controller.load_state(ck["fixation_controller"])',
                '        controller.load_state(dict(ck["fixation_controller"],trace_rows=0,log_bytes=0))',
            ),
            (
                '    while st["frames"] < total and (updates is None or st["update"] < updates):',
                '    assert st["frames"]==total and st["update"]==15625 and updates is not None\n    while st["update"]<updates:',
            ),
            (
                '        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), o["grad_clip"], error_if_nonfinite=True))',
                '        first_gradient(model,st)\n        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), o["grad_clip"], error_if_nonfinite=True))',
            ),
        ],
        SOURCE=ckpt,
        first_gradient=snapshot,
    )
    if compile_only:
        return trainer
    records = [json.loads(line) for line in (BASE / "log.jsonl").read_text().splitlines()]
    assert [r["checkpoint"] for r in records if "monitor" in r] == list(range(1, 11))
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="stage-speed-") as name:
        folder = Path(name)
        trainer(
            B.configuration(MODE), 1, folder, updates=15625 + updates, steps=steps, checkpoints=False, log_every=1
        )
        timed = [json.loads(s) for s in (folder / "log.jsonl").read_text().splitlines()]
        eye = np.fromfile(folder / "predictive_gaze.bin", dtype=TRACE)
    assert len(timed) == updates and len(eye) == steps * 16 * updates
    assert ckpt.stat().st_ino == initial.st_ino and ckpt.stat().st_mtime_ns == initial.st_mtime_ns
    assert len(sig) == 1
    return timed, eye, sig[0]


def run(nm, steps, n, warm, settings):
    torch.cuda.set_per_process_memory_fraction(0.854)
    from branches import engage

    B.provenance()
    assert settings[0] == "base"
    names = ["g1", "reward", "cont", "tsp", "rec", "reward_forecast", "cont_forecast", "movement", "noise"]
    summary = []
    for j, key in enumerate(settings):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            coupled = key.endswith("_paired") or key == "paired"
            setting = key.removesuffix("_paired") if key != "paired" else "base"
            with install(MODE), trial(setting), engage() if coupled else contextlib.nullcontext():
                logs, eye, g = resumed(steps, n)
            if j == 0:
                old = logs
                got = eye
                ref = g
            first = steps * 16
            stats = dict(
                first={q: float(abs(logs[0][q] - old[0][q])) for q in names},
                gradient=gap(ref, g),
                first_changes=int((eye["window"][:first] != got["window"][:first]).sum()),
                draw_changes=int((eye["window"] != got["window"]).sum()),
                max_propensity=float(abs(eye["probability"][:first] - got["probability"][:first]).max()),
                epoch=n,
                skipped=warm,
                mean=float(np.mean([m["sec_per_update"] for m in logs[warm:]])),
                peak=max(m["peak_gib"] for m in logs),
                rows=logs,
            )
            assert np.array_equal(eye["episode"], got["episode"])
            assert np.array_equal(eye["time"], got["time"])
            print(
                "clock",
                key,
                steps,
                stats["mean"],
                stats["peak"],
                stats["gradient"],
                stats["first_changes"],
                flush=True,
            )
            del logs, eye, g
        except torch.cuda.OutOfMemoryError as e:
            if j == 0:
                raise
            stats = dict(oom=str(e)[:350])
            print(key, "does not fit", flush=True)
        summary.append(dict(implementation=key, **stats))
        save("clock_" + nm, summary)


if __name__ == "__main__":
    if sys.argv[1] == "cpu":
        cpu(int(sys.argv[2]))
    else:
        run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5:])
