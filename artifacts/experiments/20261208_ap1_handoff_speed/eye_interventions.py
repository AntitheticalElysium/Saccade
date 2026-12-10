"""Cross the last selected crop and the preceding Mamba state at identical recorded observations."""
import argparse
import numpy as np
import torch
from saccade import gaze_rollout as GR
from . import evaluate as V
from .fork import E, OUT, BASE

# Values above one identify forced-tape arms to the common V.score harness.
# These paths bypass mixture sampling and feed exact stored indices to the graph.
YOKED = 2.
UNIFORM_HISTORY_FOR_80 = 3.
UNIFORM_HISTORY_FOR_PURE = 4.

class Intervention(V.Paired):
    def __init__(self, *args):
        super().__init__(*args)
        self.counter = GR.Rollout(*args)
        self.counter.mixture = torch.zeros_like(self.mixture)

    def __call__(self, data, *args):
        self.index = 0
        self.own, self.crossed = [], []
        selected, probability = super().__call__(data, *args)
        self.tapes[self.share] = selected.clone()
        reward = data["reward"][:, V.W+1:]
        def read(predictions):
            with V.T.autocast(self.device, self.cfg):
                b = torch.stack(predictions[:-1], 1)
                logp = self.model.outcome.bin_logp(self.model.outcome.features(b, None))
                target = self.model.outcome.bin_of(reward)
                factual = logp.gather(-1, target[..., None]).squeeze(-1)
                p = logp.exp()
                brier = 1 + p.square().sum(-1) - 2*factual.exp()
                entropy = -(p*logp).sum(-1)
            return torch.stack((factual, entropy, brier), -1).cpu().numpy()
        self.extras[self.share] = read(self.own)
        if self.crossed:
            self.cross[self.share] = read(self.crossed)
        return selected, probability

    def step(self, args, carry, base):
        i, s = self.index, self.share
        self.index += 1
        uniform = args[-1][:, 0]
        force = lambda window: (window.double()+.5)/49
        if s in (.8, 1.):
            alternative = uniform
        elif s in (UNIFORM_HISTORY_FOR_80, UNIFORM_HISTORY_FOR_PURE):
            alternative = force(self.tapes[.8 if s==UNIFORM_HISTORY_FOR_80 else 1.][:, i])
        else:
            alternative = None
        if alternative is not None:
            # A second graph has independent output/carry storage. It sees the actual
            # entering state, substitutes just this crop and discards its next state.
            alt = self.counter.step((*args[:-1], alternative), carry, base)
            self.crossed.append(alt[2].clone())
        if s >= YOKED:
            self.mixture.zero_()
            # Permute entire gaze sequences across episodes while keeping their
            # fixation distribution, timing and within-sequence repetitions.
            choice = force(self.tapes[1.][:, i].roll(1)) if s==YOKED else uniform
            out = GR.Rollout.step(self, (*args[:-1], choice), carry, base)
        else:
            out = super().step(args, carry, base)
        self.own.append(out[2].clone())
        return out


@torch.no_grad()
def main(draws):
    torch.set_num_threads(2)
    cfg, model = E.load_world(V.DEVICE)
    episodes = V.D.load_split(cfg)["dev"]
    sites = V.banks(episodes)
    state = E.load(OUT/"fixed80"/"final.pt")
    head = E.ARM.LookHead(2*model.denoiser.W).cuda().eval()
    rollout = Intervention(model,head,state["mean"].cuda(),state["std"].cuda(),
                           torch.tensor(.125,device="cuda"),torch.zeros(16,1,device="cuda"),32,True)
    rollout.cfg = cfg
    for group, col in (("ending",2),("natural",1)):
        for draw in range(draws):
            arms = {"uniform":0., "fixed40":.4,"fixed80":.8,"learned":1.,"yoked":YOKED,
                    "uniformH80":UNIFORM_HISTORY_FOR_80,"uniformH100":UNIFORM_HISTORY_FOR_PURE}
            result = OUT/f"eye_interventions_{group}_{draw}.npz"
            if result.exists():
                continue
            states = {key:(state["candidate"],share) for key,share in arms.items()}
            rows = []
            for start in range(0,len(sites),16):
                rollout.tapes, rollout.extras, rollout.cross = {}, {}, {}
                row = V.score(rollout,model,cfg,states,episodes,sites[start:start+16][:,[0,col]],
                              892005+col*10000+start+700000*draw)
                for name, share in arms.items():
                    np.testing.assert_array_equal(row[name][:,:32],rollout.extras[share][:,:,0])
                    row[f"metrics_{name}"] = rollout.extras[share]
                    if share in rollout.cross:
                        row[f"cross_{name}"] = rollout.cross[share]
                for name in ("uniformH80","uniformH100"):
                    np.testing.assert_array_equal(row["uniform"],row[name])
                rows.append(row)
            np.savez_compressed(result,names=list(arms),**{k:np.concatenate([r[k] for r in rows]) for k in rows[0]})
            print(group,draw,len(sites),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws",type=int,default=2)
    main(parser.parse_args().draws)
