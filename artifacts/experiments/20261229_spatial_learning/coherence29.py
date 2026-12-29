"""Directional agreement from one actual training graph. Return only detached scalars."""

import torch


def probe(bridge, terms, total, thin=False):
    head = bridge.head
    assert bridge.arm.teach and bridge.arm.visual
    variables = dict(active=bridge.update.h, risk=bridge.update.risk)
    if not thin:
        variables.update(
            write=(head.express.weight if head.mode == "direct" else head.change[-1].weight),
            confidence=head.mass[-1].weight,
            recurrent=bridge.model.belief.mixers[-1].core.in_proj.weight,
        )

    def ask(loss):
        return torch.autograd.grad(loss, tuple(variables.values()), retain_graph=True, allow_unused=True)

    w = bridge.model.harmoniser
    left = ask(terms["g1"] / w.log_sigma[w.groups.index("G1")].exp())
    right = ask(bridge.arm.scale * terms["space"])
    report = {}
    for tag, x, y in zip(variables, left, right):
        if x is None or y is None:
            report[tag] = None
        else:
            x = x.float().flatten()
            y = y.float().flatten()
            n, m = x.norm(), y.norm()
            dot = x @ y
            report[tag] = torch.stack([n, m, dot, dot / (n * m).clamp_min(1e-30)]).detach().cpu().tolist()
    return report
