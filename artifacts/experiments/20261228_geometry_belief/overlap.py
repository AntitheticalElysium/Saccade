"""Does asking with similar cues cause active locations to collide?
Same fits, same evidence, change only the rule for binding simultaneous observations.
"""

from collections import defaultdict
from pathlib import Path
import sys, json, time
import torch, numpy as np
import binding as B, carrier as C, assay as A
from binding import E, Context, ROOT, network
from carrier_eval import shifted, joined


def update(field, uv, st, cue, old, info, dual):
    u, v = uv
    goal = old / 1.7 if field.mode == "direct" else torch.zeros_like(old)
    target = field.input(torch.cat((goal, info / 0.5), -1)) * field.level
    body = field.population(st.ssm, uv)
    innovation = target[:, None] - cue[:, None] @ body.mT
    return (u @ innovation.mT) @ (dual[:, None] @ v.mT)


@torch.no_grad()
def compare(deck, net, d, idx, seed, src):
    data = A.only(d, idx)
    measured = 0 if src == "correct" else 1
    arms = {k: C.fetch(k, "delta", seed)[0] for k in ("conditional", "direct")}
    results = defaultdict(list)
    for take in torch.arange(len(data["g"])).split(40):
        x, st = B.batch(data, take, deck, 8)
        cue, old, info = B.choose(data, take, measured)
        # Batch least-squares change to a matrix under the same two constraints.
        dual = torch.linalg.solve(cue @ cue.mT + 0.01 * torch.eye(2), cue)
        refs = C.transport(net, x, st, [8], True)
        for key, field in arms.items():
            uv = field.basis()
            delta = update(field, uv, st, cue, old, info, dual)
            active = C.change(st, st.ssm + delta)
            state, output = C.transport(net, x, active, [8], True)
            p = shifted(field, field.read(state[0], cue, uv), old)
            change = A.diff(output[:, -1], refs[1][:, -1])
            neutral = update(field, uv, st, cue, old, info, cue)
            assert (neutral - field.increment(st.ssm, cue, old, info, uv)).abs().max() < 1e-5
            results[key].append(torch.cat([p.flatten(1), change[:, None]], -1).numpy())
    return {k: np.concatenate(v) for k, v in results.items()}


def run():
    net, _, _ = network(2)
    deck = Context(net.belief.mixers[-1], E.DEV)
    scores = {}
    for src in ["correct", "estimated"]:
        result = {}
        for seed in E.SEEDS:
            data = B.assemble(E.DEV, "independent", seed)
            idx = data["kind"] == 0
            value = compare(deck, net, data, idx, seed, src)
            for tag, v in value.items():
                result.setdefault(tag, []).append(v)
        d = A.only(data, idx)
        cos = (d["cue"][:, 0] * d["cue"][:, 1]).sum(-1).abs().numpy()
        maze = d["id"].numpy()
        scores[src] = {}
        for tag, y in result.items():
            raw = joined(tag + "-delta", "independent", E.SEEDS)[src + "_delay8"]
            z = np.stack(y)
            err = d["error"].numpy()
            p = z[:, :, :4].reshape(raw.shape)
            ans = E.metrics(d, p)
            ans["public_change"] = E.interval(z[:, :, -1].mean(0), maze)
            effect = (np.linalg.norm(raw + err, axis=-1) - np.linalg.norm(p + err, axis=-1)).mean((0, 2))
            ans["gain_over_regular"] = E.interval(effect, maze)
            ans["by_cue"] = {
                k: dict(n=int(sel.sum()), improvement=E.interval(effect[sel], maze[sel]))
                for k, sel in [("similar", cos > 0.3), ("different", cos < 0.1)]
            }
            scores[src][tag] = ans
            print(
                src,
                tag,
                ans["mean"],
                ans["gain_over_regular"],
                ans["distance_gain"],
                ans["public_change"],
                flush=True,
            )
    (ROOT / "overlap.json").write_text(json.dumps(scores, indent=1) + "\n")


if __name__ == "__main__":
    run()
