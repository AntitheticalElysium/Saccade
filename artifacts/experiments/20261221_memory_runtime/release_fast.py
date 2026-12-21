"""The release's reciprocal tapes run on identical physical observation prefixes.
Keep the original branches, warm-ups, outcomes, motion, episode and noise samples. Avoid
rerunning the large gaze network to produce a known uniform distribution."""

from common import *
import torch, inspect, textwrap, copy, tempfile
from saccade import gaze_rollout as GR, predictive_eye as PE, data
import optimize


def uniform():
    s = textwrap.dedent(inspect.getsource(GR.Rollout.step))
    start = s.index("                memory=model.belief.memory")
    end = s.index("                    look=torch.searchsorted", start)
    s = (
        s[:start]
        + """                feature=p
                with torch.autocast("cuda",enabled=False):
                    prob=torch.full((len(p),len(self.centres)),1/len(self.centres),dtype=torch.float32,device=p.device)
"""
        + s[end:]
    )
    env = vars(GR).copy()
    exec(s, env)
    return env["step"]


class Replay:
    def __init__(self, r):
        self.r = r
        self.zero = copy.copy(r)
        self.zero.step = MethodType(uniform(), self.zero)
        self.seed = None
        self.uniform = False
        self.count = [0, 0]

    def __getattr__(self, k):
        return getattr(self.r, k)

    @torch.no_grad()
    def __call__(self, d, pre, carry, belief, record, tape, context, seed, audit):
        # Applies exclusively to the no-gradient, store-free qualification procedure.
        if self.seed != seed:
            self.seed = seed
            self.items = []

            def keep(args, carry, base):
                self.items.append((args[:4], args[5:10], args[11], base))
                return self.zero.step(args, carry, ())

            orig = self.r.step
            self.r.step = keep
            assert self.uniform
            try:
                out = self.r(d, pre, carry, belief, record, tape, context, seed, audit)
            finally:
                self.r.step = orig
            self.count[0] += 1
            return out
        selected = []
        ps = []
        pred = belief[:, pre]
        self.count[1] += 1
        for i, (before, body, where, base) in enumerate(self.items):
            audit.before(pre + i, carry, pred)
            args = (*before, pred, *body, tape[:, i].contiguous(), where)
            look, pr, pred, carry, feat = (
                self.zero.step(args, carry, ()) if self.uniform else self.r.step(args, carry, base)
            )
            selected.append(look.clone())
            ps.append(pr.gather(1, look[:, None]).squeeze(1))
        return torch.stack(selected, 1), torch.stack(ps, 1)


def main():
    start()
    optimize.install("scan+eye+nofill+norm+inject+mirror+all")
    x = torch.load(encode.CK, map_location="cpu", mmap=True, weights_only=False)
    model = M.M0(x["cfg"]).to(dev).eval()
    model.load_state_dict(x["model"])
    episodes = data.load_split(x["cfg"])["monitor"]
    with tempfile.TemporaryDirectory(dir=cache) as wd:
        ctrl = PE.Controller(model, x["cfg"], Path(wd), dev, 1)
        ctrl.load_state(dict(x["fixation_controller"], trace_rows=0, log_bytes=0))
        ctrl.rollout = Replay(ctrl.rollout)
        stage = inspect.getsource(PE.qualify)
        s = stage.replace(
            "eye.mixture.fill_(share_)", "eye.mixture.fill_(share_);eye.rollout.uniform=(share_==0)"
        )
        assert s != stage
        env = vars(PE).copy()
        exec(s, env)
        PE.qualify = env["qualify"]
        torch.cuda.synchronize()
        tic = time.monotonic()
        with torch.no_grad():
            ctrl.release(model, episodes, 25600000)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - tic
        result = json.loads(ctrl.log.read_text().splitlines()[-1])
        old = json.load(open(here / "release.json"))["now"]
        assert old.keys() == result.keys()
        print("same summary", old == result, elapsed, ctrl.rollout.count, flush=True)
        save(
            "release_reused",
            dict(seconds=elapsed, identical=old == result, readings=result, passes=ctrl.rollout.count),
        )


if __name__ == "__main__":
    main()
