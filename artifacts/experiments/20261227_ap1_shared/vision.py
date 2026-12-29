"""Recorded motion and active gaze. Re-evaluate any collected tape by ordinary block replay.

Use CUDA only after production is complete. Inference-only. The warm CPU
test exercises death, true memory refresh, forced and actual policy inputs.
"""

import types, sys, time, json, inspect, textwrap
from pathlib import Path
import numpy as np
from forecast import R, ROOT, D, REVIEW, setup


class Engine:
    def __init__(self, dev, role, age):
        self.dev = dev
        self.role = role
        self.age = age
        if dev == "cpu":
            p, _ = setup(role, age)
            self.m, self.cfg = p.load()
            self.dev = p.torch.device(dev)
            path = p.snap
        else:
            assert (ROOT / "artifacts/saccade_ap1_shared_craftax/p1_world1/ckpt_10.pt").is_file()
            site = ROOT if role == "old" else D / "arm/craftax"
            sys.path.insert(0, str(site))
            import torch
            from saccade import model as model, train as trainer

            assert Path(model.__file__).parent == site / "saccade"
            torch.cuda.set_per_process_memory_fraction(0.83)
            trainer.pin_kernels()
            where = "saccade_ap15" if role == "old" else "saccade_ap1_shared_craftax"
            path = ROOT / "artifacts" / where / "p1_world1" / f"ckpt_{age:02d}.pt"
            old = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
            self.cfg = old["cfg"]
            self.m = model.M0(self.cfg).eval().requires_grad_(False).cuda()
            self.m.load_state_dict(old["model"])
            self.dev = torch.device(dev)
        import torch
        from saccade import model as M, train as TR, data as data, gaze_rollout as G

        self.T, self.M, self.G, self.TR, self.data = torch, M, G, TR, data
        self.new = role == "new"
        assert self.new == hasattr(self.m.belief, "recollection")
        check = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
        self.eye = eye = check["fixation_controller"]
        recipe = eye["settings"]
        head = G.LookHead(len(eye["mean"]), recipe["hidden"]).to(dev).requires_grad_(False).eval()
        head.load_state_dict(eye["published"])
        self.share = recipe["inference_share"] if eye["served_version"] else 0.0
        self.look = G.Rollout(
            self.m,
            head,
            eye["mean"].to(dev),
            eye["std"].to(dev),
            torch.tensor(recipe["temperature"], device=dev),
            torch.tensor(self.share, device=dev),
            recipe["record_tile"],
            dev == "cuda",
        )
        assert self.cfg["shortcut"]["context_signal"] == 7
        if dev == "cuda":
            # Expose the previous percept token the graph already computes.
            # Only its values go to the ordinary store. Preserve the actual
            # eye computation, sampling rule and two-token Mamba pass.
            body = inspect.getsource(G.Rollout.step)
            original = "return look,prob,z[:,1],state,feature"
            assert body.count(original) == 1
            code = textwrap.dedent(body.replace(original, original + ",z[:,0]"))
            env = vars(G).copy()
            exec(code, env)
            self.look.step = types.MethodType(env["step"], self.look)
        eps = [e for e in data.load_split(self.cfg)["dev"] if e.world]
        self.worlds = [[eps[i] for i in world] for world in data.worlds(eps)]
        assert len(self.worlds) == 144
        self.reference = dict(np.load(REVIEW / "craftax_metadata.npz"))

    def gather(self, ids, upto=None):
        d = self.data
        episodes = []
        rows = []
        for j in ids:
            eps = self.worlds[int(j)]
            assert int(eps[0].world) == 2136 + int(j)
            rng = np.random.default_rng([0, eps[0].shard, eps[0].slot])
            row = [
                (len(episodes) + k, 1, t, *d.fixation_prior(rng, ()))
                for k, episode in enumerate(eps)
                for t in range(episode.T + 1)
            ]
            rows.append(row[:upto])
            episodes.extend(eps)
        n = max(map(len, rows))
        return d.gather(episodes, [r + [None] * (n - len(r)) for r in rows], self.cfg["memory"]["sensor"])

    def CPU_step(self, args, carry, base):
        t, M, G = self.T, self.M, self.G
        raw, p, v, rst, pred, first, fresh, valid, reward, done, action, u, pos = args
        r = self.look
        memory = self.m.belief.memory((pred * (~first)[:, None])[:, None])
        a = self.m.denoiser.time_angles(pos.new_zeros((), dtype=t.float), pos[:, None]).unsqueeze(-3)
        feature = G.take_windows(
            G.current_tokens(self.m.denoiser, base, memory, r.rotary, (a.cos(), a.sin())), r.windows
        )
        prob = G.probabilities(r.head, feature, r.mean, r.std, r.temperature, r.mixture)
        prob = t.where((valid & ~first)[:, None], prob, t.full_like(prob, 1.0 / 49))
        look = t.searchsorted(prob.double().cumsum(-1), u[:, None]).squeeze(-1).clamp_max(48)
        fix = r.centres[look, None]
        sharp = self.m.perception.sharp(M.crop(raw, fix[:, 0]))[:, None]
        embed = self.m.belief.percept_embed(M.Percept(p, sharp, v, fix), rst)
        tok = self.m.belief.tokens(embed, reward, done, action)
        z, new = self.m.belief(tok, G.reset_carry(carry, first, fresh))
        return look, prob, z[:, 1], new, feature, z[:, 0]

    def play(self, ids, upto=None, force=False):
        tape = self.gather(ids, upto)
        t, M, G = self.T, self.M, self.G
        cfg, dev = self.cfg, self.dev
        w = self.m
        b, L = tape["valid"].shape
        c = {k: t.as_tensor(v, device=dev) for k, v in tape.items() if k != "frames"}
        chosen = (c["fixation"][..., 0] - 1) * 7 + c["fixation"][..., 1] - 1
        quant = t.as_tensor(np.stack([np.random.default_rng([3127, int(i)]).random(L) for i in ids]), device=dev)
        explicit = c["first"] | (not bool(self.share) or force)
        u = (chosen + t.where(explicit, 0.5, quant)) / 49.0
        before = w.record.zero(b, dev)
        carry = w.belief.initial(b, dev)
        pred = t.zeros(b, cfg["belief"]["width"], device=dev)
        store = Moments(self, b, 8 + L) if self.new else None
        code = t.full_like(c["prev_action"], M.shortcut_code(7, 3, 8))
        gen = t.Generator(dev).manual_seed(22631 + int(ids[0]))
        collect = []
        ys = []
        self.look.mixture.fill_(0.0 if force else self.share)
        step = self.look.step if dev.type == "cuda" else self.CPU_step
        for a in range(0, L, 64):
            end = min(a + 64, L)
            cut = slice(a, end)
            if self.new:
                if a:
                    last = {
                        k: c[k][:, a - 1 : a + 1] for k in ("reward", "terminated", "first", "valid", "prev_action")
                    }
                    surprise = w.outcome.surprise(pred, last["reward"][:, 1], last["terminated"][:, 1])
                    w.denoiser.place.settle(store, last, 1, surprise)
                carry = (*carry[:-1], w.belief.recollection.past(store, store.capacity))
            raw = t.as_tensor(tape["frames"][:, cut], device=dev)
            p, v = w.perception.periphery(raw)
            ri, rs = w.record.scan(p, c["first"][:, cut], before)
            before = rs[:, -1].clone()
            noisy = lambda z: z * 0.875 + 0.125 * t.randn(z.shape, device=dev, generator=gen)
            base = G.physical_base(w.denoiser, noisy(p), noisy(v), ri, code[:, cut], c["prev_action"][:, cut])
            base = tuple(z.transpose(0, 1).contiguous().unsqueeze(2) for z in base)
            b0 = pred[:, None].clone()
            snaps = []
            pre = []
            for j in range(end - a):
                k = a + j
                sl = lambda x: x[:, j : j + 1].contiguous()
                column = lambda name: c[name][:, k].contiguous()
                args = (
                    raw[:, j].contiguous(),
                    sl(p),
                    sl(v),
                    sl(rs),
                    pred,
                    column("first"),
                    t.full((b,), k == 0, dtype=t.bool, device=dev),
                    column("valid"),
                    *(column(n)[:, None] for n in ("reward", "terminated", "action")),
                    u[:, k].contiguous(),
                    column("position"),
                )
                ix, p_score, pred, carry, _, after = step(args, carry, tuple(z[j] for z in base))
                collect.append(ix.clone())
                pre.append(pred.clone())
                snaps.append(after.clone())
            nexts = t.stack(pre, 1)
            ys.append(nexts)
            if self.new:
                # Only earlier rows of this world's history are exposed to
                # Mamba. The spatial reader is not part of this forecast.
                prior = t.cat((b0.to(nexts.dtype), nexts[:, :-1]), 1) * (~c["first"][:, cut])[..., None]
                surprise = w.outcome.surprise(prior, c["reward"][:, cut], c["terminated"][:, cut])
                j = t.arange(a - 1, end, device=dev).clamp(min=0)
                cc = {k: z[:, j] for k, z in c.items()}
                organs, present = w.denoiser.place.organs(
                    M.Percept(p, None, v, None), cc, 1, t.stack(snaps, 1), surprise
                )
                store.write(organs, present, cc["world"][:, 1:])
        fix = t.stack(collect, 1)
        if force:
            t.testing.assert_close(fix, chosen, rtol=0, atol=0)
        assert t.equal(fix[c["first"]], chosen[c["first"]])
        scores = t.cat(ys, 1).float()
        packet = []
        for j, i in enumerate(ids):
            l = int(tape["valid"][j].sum())
            marks = t.nonzero(~c["first"][j, :l]).flatten()
            target = self.evaluate(scores[j, marks - 1], c["reward"][j, marks], c["terminated"][j, marks])
            packet.append(
                dict(
                    fix=fix[j, :l].byte().cpu().numpy(),
                    scores=target,
                    clock=marks.cpu().numpy() - 1,
                    served=int(self.eye["served_version"]),
                    uid=int(i),
                    share=self.share,
                )
            )
        return packet

    def evaluate(self, b, r, y):
        t = self.T
        layer = self.m.outcome
        with t.autocast(self.dev.type, enabled=False):
            h = layer.features(b.float(), None)
            rw = layer.reward_logp(h, r)
            end = t.nn.functional.logsigmoid(t.where(y, -1.0, 1.0) * layer.cont_logit(h, r).float())
            ll = layer.bin_logp(h).double()
            cut = int(layer.bin_of(r.new_zeros(())))
            pneg = ll[:, :cut].logsumexp(-1).exp()
            change = 1.0 - ll[:, cut].exp()
            ans = t.stack([rw, end, change, pneg], -1)
            assert t.isfinite(ans).all()
            return ans.cpu().numpy()

    def judge(self, i, ix=None, upto=None):
        d = self.gather([i], upto)
        if ix is not None:
            assert d["fixation"].shape[1] == len(ix)
            d["fixation"][0] = self.M.CENTRES.numpy()[ix.astype(int)]
        t = self.T
        m = self.m
        c = self.TR.tensors(d, self.dev)
        pe, embed = [], []
        record = m.record.zero(1, self.dev)
        L = c["first"].shape[1]
        for j in range(0, L, 256):
            s = slice(j, j + 256)
            q = m.perception(c["frames"][:, s], c["fixation"][:, s])
            _, state = m.record.scan(q.p, c["first"][:, s], record)
            pe.append(q.parts())
            embed.append(m.belief.percept_embed(q, state))
            record = state[:, -1].clone()
        emb = t.cat(embed, 1)
        if self.new:
            per = self.M.Percept(*(t.cat(v, 1) for v in zip(*pe)), c["fixation"])
            result = self.TR.live(m, self.cfg, c, per, emb, None, None)[0]
        else:
            seq = c["first"].long().cumsum(1).repeat_interleave(2, 1)
            x = m.belief.tokens(emb, c["reward"], c["terminated"], c["action"])
            h, _ = m.belief(x, m.belief.initial(1, self.dev), seq, fresh=t.arange(L, device=self.dev)[None] == 0)
            result = t.cat([t.zeros_like(h[:, :1]), h[:, 1::2][:, :-1]], 1) * (~c["first"])[..., None]
        marks = ~c["first"][0]
        return self.evaluate(result[0, marks], c["reward"][0, marks], c["terminated"][0, marks])


class Moments:
    # The eye is computed from physical, record and belief features, and
    # the belief reader asks the whole-moment fields. Keep precisely those
    # and omit spatial activations unused by either computation.
    def __init__(self, eng, b, k):
        p = eng.m.denoiser.place
        t = eng.T
        self.t = 8
        self.capacity = k
        self.world = t.full((b, k), -1, device=eng.dev, dtype=t.long)
        self.codes = t.zeros(b, k, sum(p.fields.moments.values()), device=eng.dev, dtype=t.float16)
        self.there = t.zeros(b, k, len(p.fields.moments), device=eng.dev, dtype=t.bool)
        self.torch = t

    def split(self, f, s):
        parts = self.codes[:, s].split(list(f.moments.values()), -1)
        return dict(zip(f.moments, parts)), {name: self.there[:, s, j] for j, name in enumerate(f.moments)}

    def write(self, organs, valid, world):
        end = self.t + world.shape[1]
        s = slice(self.t, end)
        self.codes[:, s] = self.torch.cat(list(organs.values()), -1).half()
        self.there[:, s] = self.torch.stack(list(valid.values()), -1)
        self.world[:, s] = world
        self.t = end


def suite(what, dev, role, age, n=144, w=16):
    engine = Engine(dev, role, age)
    assert role in ("new", "old")
    t0 = time.monotonic()
    t = engine.T
    root = R / f"vision_{dev}_{age}_{n}"
    root.mkdir(exist_ok=True)
    marks = np.linspace(0, 143, n, dtype=int)
    with t.no_grad(), engine.TR.autocast(engine.dev, engine.cfg):
        if what == "test":
            # Three different worlds, including a life ending at a block boundary.
            ids = np.array([1, 22, 66])
            short = 164
            report = {}
            for forced in (True, False):
                info = []
                data = engine.play(ids, short, forced)
                for i, r in zip(ids, data):
                    np.testing.assert_array_equal(r["clock"], engine.reference["clock"][i, : len(r["clock"])])
                    score = engine.judge(int(i), r["fix"], short)
                    gap = abs(score - r["scores"])
                    assert gap.mean() < (0.005 if dev == "cuda" else 0.001), (i, gap.mean(), gap.max())
                    info.append(
                        dict(i=int(i), resets=short - len(r["clock"]), mean=float(gap.mean()), max=float(gap.max()))
                    )
                assert sum(z["resets"] for z in info) > len(ids)
                report["forced" if forced else "learned"] = info
                print(what, dev, role, age, forced, info, round(time.monotonic() - t0, 2), flush=True)
            (D / f"check_vision_{role}_{age}_{dev}.json").write_text(json.dumps(report, indent=1) + "\n")
        elif what == "active":
            assert n % w == 0
            for ix in range(0, n, w):
                ids = marks[ix : ix + w]
                if all((root / f"{role}_{i}.npz").exists() for i in ids):
                    continue
                data = engine.play(ids)
                for i, r in zip(ids, data):
                    assert np.array_equal(engine.reference["clock"][i], r["clock"])
                    dest = root / f"{role}_{i}.npz"
                    with dest.with_suffix(".partial").open("wb") as f:
                        np.savez_compressed(f, **r)
                    dest.with_suffix(".partial").replace(dest)
                print(what, role, age, ix + w, round(time.monotonic() - t0, 1), flush=True)
        elif what == "replay":
            for idx, i in enumerate(marks):
                dest = root / f"score_{role}_{i}.npz"
                if dest.exists():
                    continue
                other = "new" if role == "old" else "old"
                own = dict(np.load(root / f"{role}_{i}.npz"))
                alternative = dict(np.load(root / f"{other}_{i}.npz"))
                for z in (own, alternative):
                    np.testing.assert_array_equal(z["clock"], engine.reference["clock"][i])
                score = np.stack([engine.judge(i, fix) for fix in (None, own["fix"], alternative["fix"])])
                gap = np.abs(score[1] - own["scores"])
                assert np.isfinite(score).all() and gap.mean() < 0.01, (i, gap.mean(), gap.max())
                with dest.with_suffix(".pending").open("wb") as f:
                    np.savez_compressed(f, score=score, both=np.array([gap.mean(), gap.max()]))
                dest.with_suffix(".pending").replace(dest)
                if idx % 6 == 0:
                    print(what, role, age, idx, round(time.monotonic() - t0, 1), float(gap.mean()), flush=True)
        else:
            raise ValueError(what)
    if dev == "cpu":
        assert not t.cuda.is_initialized()


if __name__ == "__main__":
    suite(*sys.argv[1:4], *map(int, sys.argv[4:]))
