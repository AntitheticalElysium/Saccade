"""Matched active continuations on recorded commands, choosing real crops and teaching off current snapshots."""

from net import torch, np, DEV, ROOT, RUN, guard, gen, save, M, C, tensor, setup, targets, cast
from continue_world import Continuation, tagged, D, T, PE, move, run, line
from agent import Actor, Selector, Execution, randomness, retire
from coach import merge, teach, random_teacher, credit_loss
import sys, time, math, json, gc


def fresh(a):
    d = a.cfg["data"]
    eps = a.split["train"]
    a.streams = D.Streams(
        eps, a.bs, a.P, seed=841903, targets_offsets=D.frame_offsets(eps), sensor=a.cfg["memory"]["sensor"]
    )
    a.cache.zero_()
    a.record.zero_()
    a.carry = a.m.belief.initial(a.bs, DEV)
    a.place = a.m.denoiser.place.empty(a.bs, a.P, DEV)


class Active:
    def __init__(self, a, tag, graph=True):
        torch.manual_seed(46611)
        self.tag = tag
        self.head = Selector(tag, dict(fixation_controller=a.base_eye), DEV)
        self.actor = Actor(a.m, a.bodies, self.head, DEV)
        self.actor.capture = True
        self.exec = Execution(self.actor, a.bs, graph)
        if self.head.factor:
            base = list(self.head.raw.parameters())
            extra = [p for p in self.head.parameters() if all(p is not u for u in base)]
            self.opt = torch.optim.AdamW(
                [dict(params=base, lr=1.0e-5), dict(params=extra, lr=1.5e-4)], weight_decay=0.05, fused=True
            )
        else:
            self.opt = torch.optim.AdamW(self.head.parameters(), lr=2.0e-5, weight_decay=0.05, fused=True)
        self.pending = None
        self.count = 0
        if a.restore:
            self.head.load_state_dict(a.restore["head"])
            self.opt.load_state_dict(a.restore["eye_opt"])
            self.exec.restore(move(a.restore["engine"]))
            self.count = a.restore["count"]
            a.restore = None
        else:
            fresh(a)

    def state(self):
        assert self.pending is None
        return dict(
            name=self.tag,
            head=self.head.state_dict(),
            eye_opt=self.opt.state_dict(),
            engine=self.exec.state_dict(),
            count=self.count,
        )

    def capture(self, rows):
        return None

    @torch.no_grad()
    def prepare(self, a, chunk, u):
        # All intervened controls follow the same command trajectory but see their own observations.
        seed = u * 4021 + 95301
        selected = PE.select_sites(chunk, a.m, a.P, 32, np.random.default_rng(seed))
        snapshots = []
        futures = []
        fwd = []
        expert = []
        B, L = chunk["ts"].shape
        data = T.tensors(chunk, DEV)
        did = targets(chunk, a.ann, a.P)[1]
        obs = []
        hist = []
        sampled = []
        keys = [
            "frames",
            "reward",
            "terminated",
            "action",
            "first",
            "episode",
            "position",
            "prev_action",
            "ts",
        ]
        for t in range(a.P, L):
            pick = lambda k: data[k][:, t].contiguous()
            here = [pick(q) for q in keys]
            rows = selected[selected[:, 1] == t, 0]
            done = selected[selected[:, 1] == t - 1, 0]
            rd = tensor(rows) if len(rows) else None
            with cast():
                action, ix, p, z, b, snapshot, values = self.exec.advance(
                    *here, randomness(B, seed + 500 + t, DEV), save_rows=rd
                )
            if len(done):
                follow = tensor(done)
                futures.append(tuple(q[follow].clone() for q in (here[0], here[1], here[2], here[6], values)))
            if len(rows):
                snapshots.append(snapshot)
                fwd.append(z[rd].clone())
                expert.append(did[rd, t - a.P, 0])
            obs.append(ix.clone())
            hist.append(p.max(-1).values.clone())
            sampled.append(p.gather(1, ix[:, None]).squeeze(1).clone())
        retire(self.exec.bank)
        chosen = torch.stack(obs, 1).cpu().numpy()
        xy = C.CENTRES.numpy()[chosen]
        chunk["fixation"][:, a.P :] = xy
        for i, h in enumerate(a.streams.hist):
            a.streams.hist[i] = [(*row[:3], int(fix[0]), int(fix[1])) for row, fix in zip(h, xy[i, -len(h) :])]
        assert len(futures) == len(snapshots) > 0
        args = merge(snapshots)
        future = merge(futures)
        labels = torch.cat(expert)
        assert len(labels) == len(selected)
        self.pending = (args, future, torch.cat(fwd), labels, seed)
        self.pmax = float(torch.stack(hist).mean())
        self.chosen = float(torch.stack(sampled).mean())

    def learn(self, a, chunk):
        args, fut, expected, expert, seed = self.pending
        self.pending = None
        n = len(expert)
        windows, probe, eps = random_teacher(n, 8, seed + 10000, DEV)
        y, z = teach(self.actor, args, fut, windows, probe, eps)
        assert y.isfinite().all()
        err = float((z.z - expected).abs().max())
        if err > 0.05:
            raise ValueError(f"online gaze mismatch {err}")
        report = dict(nsites=n, look_replay=err, peakprob=self.pmax, drawprob=self.chosen)
        if self.head.factor:
            mode = y[:, :, 2]
            delta = mode - mode.mean(1, keepdim=True)
            raw = (
                delta[expert].square().mean().sqrt().clamp_min(0.00001)
                if bool(expert.any())
                else self.head.norm_motor
            )
            mass = min(1.0, float(expert.sum()) / max(1, min(self.count + int(expert.sum()), 512)))
            self.head.norm_motor.copy_(((1 - mass) * self.head.norm_motor.square() + mass * raw.square()).sqrt())
            self.count += int(expert.sum())
            self.head.share.fill_(min(1.0, (a.step + 1) / 32.0))
            report.update(effect_rms=float(raw), motor_sites=self.count)
        # Four head steps per packet. No gradient into the motor for its labels or into the world.
        for _ in range(4):
            self.opt.zero_grad(set_to_none=True)
            loss, diag = credit_loss(self.head, y, z, windows, expert)
            loss.backward()
            g = torch.nn.utils.clip_grad_norm_(self.head.parameters(), 1.0, error_if_nonfinite=True)
            self.opt.step()
        report.update(diag, eye_gradient=float(g), eye_loss=float(loss.detach()))
        return report


def build(tag, pilot=False, graph=True):
    # Frozen eye arm starts from world 1. The factorial starts with the already competent shared world.
    body = tag in ["00", "01", "10", "11"]
    base = RUN / "motors/latest.pt" if body else ROOT.parents[1] / "saccade_ap1/p1_world1/ckpt_10.pt"
    if body and not pilot:
        ck = torch.load(base, map_location="cpu", weights_only=False, mmap=True)
        assert ck["step"] == 625 and ck["state"]["frames"] == 28160000
    a = Continuation(("pilot2_" if pilot else "live_") + tag, ["revise"] if body else [], base=base)
    a.eye = Active(a, tag, graph)
    return a


def main():
    setup()
    trial = sys.argv[1]
    name = sys.argv[2]
    sz = int(sys.argv[3])
    micro = int(sys.argv[4])
    n = int(sys.argv[5])
    a = build(name, trial != "fit")
    if trial == "fit":
        run(a, n, sz, micro, 25)
        return
    if trial == "pilot":
        assert not a.step
        line(a.run_update(sz, n, micro, True))
        a.checkpoint()
    else:
        assert a.step == 1
    note = a.run_update(sz, n, micro, True)
    line(note)
    print("sensitivity", note["look_replay"], note["eye_gradient"], note["peak"], note["seconds"])
    if trial == "pilot":
        save(a.tag + "_repeat", note)
    else:
        old = json.loads((ROOT / (a.tag + "_repeat.json")).read_text())
        delta = float(np.mean(np.any(np.asarray(old["fix"]) != np.asarray(note["fix"]), axis=-1)))
        print("resume", delta, old["g1"], note["g1"], flush=True)
        assert delta < 0.002 and abs(old["g1"] - note["g1"]) < 0.00003
        save(
            a.tag + "_restart",
            dict(look_delta=delta, g1_delta=note["g1"] - old["g1"], logit_max=note["look_replay"]),
        )


if __name__ == "__main__":
    main()
