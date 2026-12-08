"""A display-only association stage for the Pac-Man position readers."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import torch

from .temporal import mapped


@dataclass(frozen=True)
class Observation:
    xy: np.ndarray
    probability: np.ndarray

    def select(self, anchor, radius, minimum):
        q = self.probability.copy()
        q[distance(anchor, self.xy) > radius] = 0.
        i = q.argmax()
        return (tuple(self.xy[i]), float(q[i])) if q[i] >= minimum else (None, 0.)


def distance(a, b):
    """Distances in observation pixels, wrapping only around the measured tunnel row."""
    a, b = np.asarray(a), np.asarray(b)
    delta = b - a
    # The level-one tunnel is at y=140 in the original unscaled observation.
    tunnel = (np.abs(a[..., 1] - 140) <= 6) & (np.abs(b[..., 1] - 140) <= 6)
    # Map.teleport wraps at the ends of two extra offscreen tiles on either side.
    delta[..., 0] = np.where(tunnel, (delta[..., 0]+128) % 256 - 128, delta[..., 0])
    return np.linalg.norm(delta, axis=-1)


def observations(logits, offset):
    cell = torch.arange(81)
    center = torch.stack((cell % 9, cell // 9), -1)
    xy = (32*(center + offset)).float().numpy()
    probabilities = logits.float().softmax(-1)[..., :81].numpy()
    return [Observation(x, p) for x, p in zip(xy, probabilities, strict=True)]


@torch.inference_mode()
def projected(reader, tokens):
    z = mapped(reader, torch.as_tensor(tokens).float())
    return [value for p in z.split(128) for value in observations(*reader.player(p))]


@torch.inference_mode()
def hidden(supplement, features):
    z = torch.as_tensor(features).float()
    results = []
    for p in z.split(128):
        logits, offset = supplement.head(p)
        results.extend(observations(logits[:,0], offset[:,0]))
    return results


@torch.inference_mode()
def actor_choices(reader, tokens, supplement=None, physical=None):
    """Keep each reader's evidence across all cells for each of the five named actors."""
    z = mapped(reader, torch.as_tensor(tokens).float())
    result = []
    for p in z.split(24):
        pl, po = reader.player(p)
        gl, go, _, _ = reader.ghosts(p)
        probs = torch.cat((pl[:,None],gl),1)
        where = torch.cat((po[:,None],go),1)
        flat = observations(probs.flatten(0,1),where.flatten(0,1))
        result.extend([[(x, ) for x in flat[i:i+5]] for i in range(0,len(flat),5)])
    if supplement is None or physical is None:
        return result
    for i,p in enumerate(torch.as_tensor(physical).float().split(64)):
        logit, offset = supplement.head(p)
        flat = observations(logit.flatten(0,1), offset.flatten(0,1))
        for j in range(len(p)):
            row = i*64+j
            for k in range(5):
                result[row][k] += flat[j*5+k],
    return result


class PlayerTrack:
    """Associate observed position candidates and decline unsupported active-play jumps."""

    def __init__(self, radius=14., minimum=.04, hold=True, local=True, confirm=2, motion_bound=True):
        self.radius, self.minimum, self.hold, self.local = radius, minimum, hold, local
        self.confirm, self.motion_bound = confirm, motion_bound
        self.reset()

    def reset(self):
        self.point = self.pending = None
        self.missing = self.inactive = 0
        self.pending_count = 0
        self.status = "initial"

    def accept(self, point, status):
        self.point, self.pending, self.missing, self.pending_count = point, None, 0, 0
        self.status = status
        return point

    def step(self, choice, phase, candidates):
        if phase != 0:
            self.inactive += 1
            if self.inactive >= 2:
                self.reset()
                self.inactive = 2
            self.status = "phase"
            return choice
        self.inactive = 0
        if self.point is None:
            return self.accept(choice, "initial")

        hidden_frames = max(0, self.missing - int(self.hold))
        radius = self.radius + 7.*min(hidden_frames, 2)
        if choice is not None and distance(self.point, choice) <= radius:
            return self.accept(choice, "direct")
        if self.local:
            options = [c.select(self.point, radius, self.minimum) for c in candidates()]
            if options:
                point, q = max(options, key=lambda x:x[1])
                if point is not None:
                    return self.accept(point, "alternate")

        if self.pending is not None and choice is not None and distance(self.pending, choice) <= self.radius:
            self.pending_count += 1
        else:
            self.pending_count = int(choice is not None)
        reachable = not self.motion_bound or (choice is not None and distance(self.point,choice) <= self.radius + 8.*self.missing)
        if hidden_frames and self.pending_count >= self.confirm and reachable:
            return self.accept(choice, "reacquired")
        self.pending = choice
        self.missing += 1
        self.status = "held" if self.hold and self.missing == 1 else "missing"
        return self.point if self.status == "held" else None


class ActorTracks:
    def __init__(self, swap=True, confirm=2, minimum=.06):
        self.tracks = [PlayerTrack(confirm=confirm)]+[PlayerTrack(minimum=minimum,confirm=confirm) for _ in range(4)]
        self.swap = swap
        self.swaps = 0

    def reset(self):
        self.swaps = 0
        for track in self.tracks:
            track.reset()

    def step(self, read, get_evidence):
        phase = read["phase"]
        ghosts = list(read["ghosts"])
        if self.swap and phase == 0 and not read["frightened"]:
            taken = set()
            for i,j in combinations(range(4),2):
                a,b=self.tracks[i+1],self.tracks[j+1]
                x,y=ghosts[i],ghosts[j]
                if ({i,j}&taken or a.missing or b.missing or a.inactive or b.inactive
                        or a.point is None or b.point is None or x is None or y is None):
                    continue
                # Reassign only a paired exchange, where both raw identities violate their own motion.
                if (distance(a.point,x)>a.radius and distance(b.point,y)>b.radius
                        and distance(a.point,y)<=a.radius and distance(b.point,x)<=b.radius):
                    ghosts[i],ghosts[j] = y,x
                    self.swaps += 1
                    taken.update((i,j))
        evidence = None

        def get(i):
            nonlocal evidence
            if evidence is None:
                evidence = get_evidence()
            return evidence[i]

        outputs = []
        for i,(track, pos) in enumerate(zip(self.tracks,[read["pac"], *ghosts],strict=True)):
            # Preserve the separate frightened-ghost predictions and make no new named tracks from them.
            p = phase if i==0 or not read["frightened"] else -1
            outputs.append(track.step(pos,p,lambda: get(i)))
        return {**read,"pac":outputs[0],"ghosts":outputs[1:]}
