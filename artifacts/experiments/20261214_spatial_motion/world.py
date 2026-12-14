"""Three frozen evaluation paths. Refit the terrain judge for each continued encoder."""

from importlib import import_module
from types import MethodType
from unittest.mock import patch
import torch
from saccade import train as T, model as M, gaze_rollout as GR
from .common import PRIOR_PKG, OUT, load, origin, folder, motion_head
from .spatial import installed

prev = import_module(PRIOR_PKG + "common")
live = import_module(PRIOR_PKG + "live")
probe = import_module("artifacts.experiments.20261211_orthogonal_place.probe")
ARMS = ("native", "spatial", "correction")


def apply_rotations(den):
    # Pin the changed methods to this instance only so the two other worlds are unmodified.
    with installed():
        for name in ("forward", "step", "glimpse_step"):
            setattr(den, name, MethodType(getattr(M.Denoiser, name), den))
        for blk in den.blocks:
            if blk.temporal:
                blk.dense_time = MethodType(M.Block.dense_time, blk)


class World(live.World):
    def __init__(self, seed, arm, iteration=280):
        self.writer = "ridge"
        self.seed = seed
        self.arm = arm
        self.kind = "visual" if arm == "correction" else "none"
        base = "native" if arm == "correction" else arm
        self.cfg = T.load_cfg()
        self.device = torch.device("cuda")
        root = folder(seed, base)
        self.m = M.M0(self.cfg)
        self.m.load_state_dict(
            load(root / f"world_{iteration}.pt" if iteration else origin(seed) / "world.pt")
        )
        self.m = self.m.cuda().eval().requires_grad_(False)
        self.den = self.m.denoiser
        self.cue = None
        if arm == "spatial":
            apply_rotations(self.den)
        if arm == "correction":
            assert iteration == 280
            self.cue = prev.Cue(self.den, "visual")
            params = load(root / f"calibrated_ridge_{seed}.pt")
            self.cue.precision = params["precision"].cuda()
            self.cue.prior_strength = params["strength"].cuda()
        with patch.object(probe, "OUT", OUT):
            self.reader = probe.fit(self.m, self.cfg, f"{base}_{seed}_{iteration}")
        self.motion = motion_head(seed).cuda().eval()
        if iteration:
            self.motion.load_state_dict(load(root / f"prior_{iteration}.pt"))
        eye = load(origin(seed) / "eye.pt")
        head = GR.LookHead(2 * self.den.W).cuda().eval()
        head.load_state_dict(eye["candidate"])
        self.eye = GR.Rollout(
            self.m,
            head,
            eye["mean"].cuda(),
            eye["std"].cuda(),
            torch.tensor(eye["settings"]["temperature"], device="cuda"),
            torch.ones((), device="cuda"),
            1,
            True,
        )
        self.atoms = self.motion.protos.long().cpu().tolist()
        self.shape = [
            (81, self.den.inp[0].in_features),
            (9, self.den.inp[1].in_features),
            (self.den.inp[2].in_features,),
        ]

    def generate(self, st, c, t, step, seed, *, scene=None, **kw):
        if self.arm == "spatial" and scene is not None:
            # Diagnostic decoupling in counterfactual single-step tests only.
            assert not kw["advance"]
            st.bank.pos = st.xy + scene
        return super().generate(st, c, t, step, seed, scene=scene, **kw)


def worlds(seed, iteration=280):
    return {name: World(seed, name, iteration) for name in ARMS if iteration == 280 or name != "correction"}
