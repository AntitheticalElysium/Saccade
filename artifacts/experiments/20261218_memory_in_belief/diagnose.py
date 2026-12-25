"""Post-hoc readings of the trained read (after the evaluation, descriptive, not in PLAN.md).
1. Where each head puts its weight, by the entry's age, in the normal read (worlds 216, 240, 264, 288).
2. The force switch on world 216: the weight each head gives the forced source, the residual added there, and how far
   the belief at the predicted frame moves.

    PYTHONPATH=. python artifacts/experiments/20261218_memory_in_belief/diagnose.py run/final_1800.pt
"""

import json
import sys
import numpy as np
import torch
import torch.nn.functional as F
import evaluate as E
from evaluate import MM, R, DEV, HERE

BINS = [(5, 5), (6, 8), (9, 32), (33, 256), (257, 10 ** 9)]
COLUMNS = ["age 5", "age 6-8", "age 9-32", "age 33-256", "age >256", "earlier lives", "empty"]
HEADS = ["softmax 1", "softmax 2", "stick 1", "stick 2"]


def weights(self, h, x0, s):
    """Read.forward's per-head weights [B, H, S, E] and raw logits."""
    q = self.q(torch.cat([h[:, ::2], x0[:, ::2]], -1)).float().unflatten(-1, (self.H, self.dk))
    z = torch.einsum("bshd,behd->bhse", q, self.k(s.key_in).float().unflatten(-1, (self.H, self.dk))) / self.dk ** 0.5
    raw = z
    if s.force is not None:
        z = z.masked_fill(s.force[:, None], 30.0)
    ok = s.mask[:, None]
    empty = self.null(q.flatten(-2)).float().permute(0, 2, 1)[..., None]
    soft = torch.cat([z[:, : self.soft].masked_fill(~ok, -torch.inf), empty], -1).softmax(-1)[..., :-1]
    sp = F.softplus(z[:, self.soft:].double()).masked_fill(~ok, 0.0)
    stick = (F.logsigmoid(z[:, self.soft:].double()) - (sp.flip(-1).cumsum(-1).flip(-1) - sp)).exp().masked_fill(~ok, 0.0)
    return torch.cat([soft, stick.float()], 1), raw, empty[..., 0]


def main(path):
    m, _, _, _, tuned, _ = E.models(path)
    m.belief.load_state_dict(tuned)
    ages, forced, now = np.zeros((4, len(COLUMNS))), [], {"count": True}
    forward, store = MM.Read.forward, MM.store_context

    def read(self, h, x0, s):
        out = forward(self, h, x0, s)
        w, raw, empty = weights(self, h, x0, s)
        if s.force is None and now["count"]:              # the four-world pass only (Codex: no recount later)
            t = now["t"]
            age = t[:, None] - torch.arange(1, w.shape[-1] + 1, device=DEV)[None]
            prior = s.earlier[0]
            cols = [((age >= a) & (age <= b) & (prior == 0)).float() for a, b in BINS] + [prior]
            ages[:, :-1] += np.stack([(w[0] * c).sum((-1, -2)).cpu().numpy() for c in cols], 1)
            ages[:, -1] += (1 - w[0].sum(-1)).sum(-1).cpu().numpy()
            now["n"] = now.get("n", 0) + w.shape[2]
        elif s.force is not None and s.force.any():
            b, t = torch.nonzero(s.force.any(-1), as_tuple=True)
            e = s.force[b, t].float().argmax(-1)
            forced.extend({"weight_on_source": w[b[i], :, t[i], e[i]].tolist(), "raw_logit": raw[b[i], :, t[i], e[i]].tolist(),
                           "empty_logit": empty[b[i], :, t[i]].tolist(),
                           "residual": float(s.stats["residual"][b[i], 0, t[i]])} for i in range(len(b)))
        return out

    def context(belief, exps, qt, qvalid, *a, **kw):
        now["t"] = qt[0]
        return store(belief, exps, qt, qvalid, *a, **kw)

    MM.Read.forward, E.MM.store_context = read, context
    for w in (216, 240, 264, 288):
        x = R.data(w)
        R.device(x)
        E.beliefs(m, x, MM.Experience(x, x.z))
    now["count"] = False
    x = R.data(216)
    R.device(x)
    exp = MM.Experience(x, x.z)
    cs = [c for c in E.cases(216) if c["t"] + 1 - 8 >= x.d["first"][c["t"] + 1]]
    def force(s, t, j):                                                  # evaluate.py's force switch, groups of 4
        t0 = torch.tensor([cs[i]["t"] for i in j], device=DEV)
        src = torch.tensor([cs[i]["source"] for i in j], device=DEV)
        q = t[None] == t0[:, None]
        if q.any():
            only = (torch.arange(s.mask.shape[-1], device=DEV)[None, None] == src[:, None, None]) & q[..., None]
            s.mask = torch.where(q[..., None], s.mask & only, s.mask)
            s.force = only

    groups = np.array_split(np.arange(len(cs)), (len(cs) + 3) // 4)
    fb = torch.cat([E.beliefs(m, x, exp, len(j), edit=lambda s, t, j=j: force(s, t, j)) for j in groups])
    on = E.beliefs(m, x, exp)[0]
    move = [float((fb[i, c["t"] + 1] - on[c["t"] + 1]).norm() / on[c["t"] + 1].norm()) for i, c in enumerate(cs)]
    out = {"ages": {"columns": COLUMNS, "queries": now["n"],
                    **{h: (ages[i] / now["n"]).round(4).tolist() for i, h in enumerate(HEADS)}},
           "force_world216": {"heads": HEADS, "cases": len(cs), "belief_move_relative": move, "per_case": forced}}
    (HERE / "diagnose.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    o = main(sys.argv[1])
    print(json.dumps(o["ages"], indent=1))
    f = o["force_world216"]
    print("force: weight on source", np.round([c["weight_on_source"] for c in f["per_case"]], 3).tolist())
    print("force: belief move", np.round(f["belief_move_relative"], 4).tolist())
