"""Attribute large Pac-Man jumps and score display association on frozen tapes."""
from collections import Counter
import json

import numpy as np
import torch

from saccade import data as D
from artifacts.pacman_display.state import Scene

from .actor_bridge import ActorBridge
from .actor_evidence import Supplement
from .long_probe import make_cases, gap
from .play import load_reader
from .player_track import PlayerTrack, distance, hidden, projected
from .sampling_stability import FULL_READER, OUT, REFIT, STOP


def xy(values):
    return np.array([v if v is not None else (np.nan, np.nan) for v in values], dtype=float)


def measure(values, true, active):
    values = xy(values)
    has = np.isfinite(values[:,0])
    want = np.isfinite(true[:,0])
    actual = distance(values, true)
    step = distance(values[:-1], values[1:])
    available = has[:-1] & has[1:] & active[:-1] & active[1:]
    last = None
    recent = distant = 0
    for i, value in enumerate(values):
        if not active[i]:
            last = None
        elif has[i]:
            if last is not None and 1 < i-last <= 5:
                recent += 1
                distant += int(distance(values[last], value) > 8*(i-last)+6)
            last = i
    return {"frames":len(values), "active_pairs":int(available.sum()), "jump16":int(((step>16)&available).sum()),
            "jump32":int(((step>32)&available).sum()), "visible":int(has.sum()),
            "within8":int((actual<=8).sum()), "missing":int((want&~has).sum()),
            "false":int((~want&has).sum()), "reacquire":recent, "far_reacquire":distant,
            "gap":gap(has[:,None], want[:,None])}


def read_tape(reader, supplement, p, physical, true, factual_phase):
    # The same spatial logits are reused by all readouts and the motion-gated oracle.
    heads = projected(reader,p)
    extra = hidden(supplement, physical) if physical is not None else [None]*len(p)
    state = []
    for part in torch.as_tensor(p).float().split(24):
        state.extend(reader.read(part))
    bridge = ActorBridge(1)
    rendered = Scene(1,0)
    track = {"gate":PlayerTrack(local=False), "association":PlayerTrack(),
             "strict":PlayerTrack(minimum=.10), "loose":PlayerTrack(minimum=.02),
             "abstain":PlayerTrack(hold=False)}
    variants = {k: [] for k in ("raw", "supplement", "current", *track)}
    provenance, biggest = [], []
    tags = Counter()
    phase = np.array([r["phase"] for r in state])
    life = np.array([r["lives"] for r in state])
    # Use the same set of nominally active frame pairs across all display variants.
    active = phase == 0
    for i, (cur, main, more) in enumerate(zip(state, heads, extra, strict=True)):
        read = supplement.step(cur, torch.as_tensor(physical[i])) if physical is not None else cur
        final = bridge.step(read)
        native = cur["pac"]
        out = final["pac"]
        origin = "raw" if native is not None else "hidden" if read["pac"] is not None else "bridge" if out else "absent"
        variants["raw"].append(native)
        variants["supplement"].append(read["pac"])
        variants["current"].append(out)
        provenance.append(origin)
        draw = rendered.step(final)
        if out is not None:
            assert draw["pac"] == [round(out[0]-32), round(out[1])]
        for name, candidate in track.items():
            prediction = candidate.step(out, cur["phase"], lambda:[main] + ([more] if more is not None else []))
            variants[name].append(prediction)
            if name == "association":
                tags[candidate.status] += 1
        prev = variants["current"][i-1] if i else None
        if not i or not active[i-1] or not active[i] or prev is None or out is None:
            continue
        how_far = float(distance(prev,out))
        if how_far < 16:
            continue
        a = main.xy[np.argmax(main.probability)]
        b = more.xy[np.argmax(more.probability)] if more is not None else None
        agree = b is not None and distance(a,b)<=12 and distance(out,a)<=12
        likely = [(c.select(prev, 14, .04)) for c in (main,more) if c is not None]
        near = [(xy,q) for xy,q in likely if xy is not None]
        row = dict(frame=i, size=how_far, origin=f"{provenance[-2]} → {origin}", prior=prev, shown=out,
                   raw_top=a.tolist(), hidden_top=None if b is None else b.tolist(),
                   raw_confidence=float(main.probability.max()), hidden_confidence=None if more is None else float(more.probability.max()),
                   nearby=bool(near), high_agreement=bool(agree), life_changed=bool(life[i-1]!=life[i]),
                   recorded_phase_changed=bool(factual_phase[i-1]!=factual_phase[i]))
        biggest.append(row)
    result = {k:measure(v,true,active) for k,v in variants.items()}
    return result, biggest, tags


def combine(rows):
    return {k:{s:(max if s=="gap" else sum)(r[k][s] for r in rows) for s in v} for k,v in rows[0].items()}


def real_slices(who,supplement,count=32):
    results, truth = [], []
    with np.load(FULL_READER.with_name("tokens_dev.npz")) as data:
        zs, pos, offsets = data["P"], data["pos"], data["offsets"]
        rng = np.random.default_rng(27019)
        for i in rng.permutation(len(offsets)-1):
            a,b=offsets[i:i+2]
            if b-a < 130:
                continue
            win = int(rng.integers(a,b-96))
            if len(results)%2 == 0:
                visible = np.isfinite(pos[a:b,0])
                events = np.flatnonzero(visible[1:] & ~visible[:-1]) + a + 1
                if len(events):
                    win = int(np.clip(rng.choice(events)-32,a,b-96))
            p, q=zs[win:win+96], pos[win:win+96]
            m,_,_ = read_tape(who,supplement,p,None,q,np.zeros(96))
            results.append(m)
            truth.extend(distance(q[:-1],q[1:]).tolist())
            if len(results)==count:
                break
    t=np.asarray(truth); t=t[np.isfinite(t)]
    return combine(results), {"samples":len(t),"p99":float(np.quantile(t,.99)),"p999":float(np.quantile(t,.999)),
                              "above16":int((t>16).sum()),"above32":int((t>32).sum())}


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    chk=torch.load(STOP,weights_only=False,map_location="cpu",mmap=True)
    eps=D.load_split(chk["cfg"])["dev"]
    who=load_reader(FULL_READER)
    sup=Supplement(who,OUT/"hidden-reader.pt")
    result,picks = {}, {}
    for mode in ("stable","focused","burst","eye20"):
        scores, examples, tags=[],[],Counter()
        for name,i,t,_ in make_cases(eps):
            with np.load(OUT/f"long-{mode}-{name}.npz") as data:
                z=data["periphery"]
                raw = data["physical"] if "physical" in data.files else None
                starting = data["initial"][None]
            e=eps[i]
            rgb=D.frames_of(e,t-1,t+len(z)-1)
            p=D.episode_fields(e)["game_state"][t-1:t+len(z)].numpy()
            q = xy([REFIT.P.pixels(frame)[0] for frame in rgb])
            # Match the live warm start for the main answer. The saved stream does not have a hidden feature at t=0.
            if raw is not None:
                raw=np.concatenate((np.zeros_like(raw[:1]),raw))
            s,b,c=read_tape(who,sup,np.concatenate((starting,z)),raw,q,p)
            scores.append(s); tags.update(c)
            examples.extend({**r,"case":name} for r in b)
        totals = combine(scores)
        totals["attribution"]={"source":dict(Counter(r["origin"] for r in examples)),"nearby":sum(r["nearby"] for r in examples),
                               "agree":sum(r["high_agreement"] for r in examples),"jumps":len(examples),
                               "life_changed":sum(r["life_changed"] for r in examples),"track_status":dict(tags)}
        result[mode]=totals; picks[mode]=sorted(examples,key=lambda r:-r["size"])
        print(mode,totals,flush=True)
    result["real"],result["real_motion"]=real_slices(who,sup)
    (OUT/"teleports.json").write_text(json.dumps(result,indent=2)+"\n")
    (OUT/"teleport-cases.json").write_text(json.dumps(picks,indent=2)+"\n")
    print("real",result["real"],result["real_motion"],flush=True)


if __name__ == "__main__":
    main()
