"""One in-order AP1.6 sequence, with RGB, the observed command and outcomes only."""

import time
import json
import numpy as np
import torch
import data_view as D
import bridge as J
from reference import TR, slow


def chunk(corpus, index, start, length, tape_id=1):
    # Deliberate whitelist: no geometry, motion or depth array access.
    row = corpus[index]
    P = J.P
    ages = torch.arange(start - P, start + length)
    good = ages >= 0
    a = ages.clamp(min=0)
    prev = (a - 1).clamp(min=0)
    frames = row["observations"][a, ..., :3].contiguous()
    command = row["actions_taken"].long()
    g = torch.Generator().manual_seed(9000 + tape_id + index)
    looks = torch.randint(1, 8, (1001, 2), generator=g)[a]
    felt = torch.cat([torch.zeros(len(a), 3), row["asked"][a].float()], -1)
    item = dict(
        frames=frames,
        action=command[a],
        prev_action=torch.where(ages > 0, command[prev], -1),
        first=ages == 0,
        valid=good,
        fixation=looks,
        ts=a,
        world=torch.where(good, tape_id, -1),
        episode=torch.where(good, tape_id * 4096, 0),
        felt=felt,
        terminated=torch.zeros_like(good),
        reward=torch.where(ages > 0, row["rewards"][prev].float(), 0.0),
    )
    for k in ["frames", "action", "ts", "felt"]:
        item[k][~good] = 0
    item["fixation"][~good] = 1
    return {k: v[None] for k, v in item.items()}


def initial(m, capacity=148):
    return dict(
        store=m.denoiser.place.store(1, J.P + capacity, "cpu", blank=J.P),
        carry=m.belief.initial(1, "cpu"),
        cache=torch.zeros(1, J.P + 1, 256),
        record=m.record.zero(1, "cpu"),
        pose=m.sensor.blank(1, "cpu"),
    )


def parameters(m):
    return torch.optim.AdamW(m.param_groups(), lr=1.0e-4)


def begin(m, s, c):
    with torch.no_grad():
        q = {k: c[k][:, J.P - 1 : J.P + 1] for k in ("reward", "terminated", "first", "valid", "prev_action")}
        m.denoiser.place.settle(
            s["store"], q, 1, m.outcome.surprise(s["cache"][:, -1], q["reward"][:, 1], q["terminated"][:, 1])
        )


def evaluate(m, cfg, s, c, op=None, mask=False, seed=0):
    start = time.monotonic()
    torch.manual_seed(seed)
    begin(m, s, c)
    f = m.denoiser.place.fields
    f.watching = op is not None
    x = []

    def take(mod, inp, out):
        x.append(out[0].detach().clone())

    h = m.denoiser.register_forward_hook(take)
    if op:
        op.zero_grad(set_to_none=True)
    terms, new, now, record, j = J.compute(m, c, cfg, **s, mask=mask, seed=seed)
    h.remove()
    cost = (
        m.harmoniser(TR.groups(terms))
        + terms["noise"]
        + terms["movement"]
        + terms["distance"]
        + j.frame.local_loss
    )
    losses = {k: v.detach().item() for k, v in terms.items()}
    losses.update(local=j.frame.local_loss.item(), sum=cost.item())
    assert np.isfinite(list(losses.values())).all()
    gradients = {}
    if op:
        cost.backward()

        def norm(n):
            v = [p.grad.detach().float().norm().square() for p in n.parameters() if p.grad is not None]
            return float(torch.stack(v).sum().sqrt()) if v else 0.0

        recollection = m.belief.recollection
        for k in ("local", "where"):
            gradients[k] = norm(getattr(m.sensor, k))
        gradients["depth"] = norm(m.sensor.local.distance)
        gradients["command"] = norm(m.sensor.local.prior_step)
        gradients["observed"] = norm(m.sensor.local.step)
        gradients["denoiser"] = norm(m.denoiser)
        gradients["belief"] = norm(m.belief)
        for k in range(3):
            gradients[f"question{k}"] = norm(recollection.question[k])
            gradients[f"match{k}"] = norm(m.sensor.where.decide[k])
            gradients[f"update{k}"] = norm(m.sensor.where.update[k])
            gradients[f"value{k}"] = float(recollection.view.weight.grad.chunk(3, dim=0)[k].norm())
        gradients["all"] = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True))
        f.publish()
        op.step()
    s.update(
        carry=tuple(type(a)(*(v.detach().clone() for v in vars(a).values())) for a in new),
        record=record.detach().clone(),
        cache=now.detach().clone(),
        pose=j.next,
    )
    s["store"].t += c["valid"].shape[1] - J.P
    obs = dict(
        prior=j.before,
        after=j.after,
        coarse=x[0][:, J.P :],
        step=j.frame.steps,
        prior_step=j.frame.prior_steps,
        geometry=j.packed,
        trust=torch.cat([z[1] for z in j.results[0]], -1),
    )
    obs = {k: v.detach() for k, v in obs.items()}
    return dict(
        loss=losses,
        grad=gradients,
        trust=obs["trust"].mean((0, 1)).tolist(),
        shape=list(obs["coarse"].shape),
        sec=time.monotonic() - start,
    ), obs


def main():
    torch.manual_seed(7)
    corpus = torch.load(
        D.ROOT / "artifacts/maze_v2/shard-000010.pt", map_location="cpu", mmap=True, weights_only=False
    )["episodes"]
    m, cfg = J.construct()
    opt = parameters(m)
    m.train()
    assert not hasattr(m, "motor")
    state = initial(m)
    results = []
    with slow(), J.training():
        for i in range(4):
            c = chunk(corpus, 0, i * 8, 8)
            stat, _ = evaluate(m, cfg, state, c, opt, seed=i + 3)
            results.append(stat)
            print("update", i, stat["loss"]["g1"], stat["grad"], stat["sec"], flush=True)
        (D.HOME / "fixture.json").write_text(json.dumps(results, indent=1, allow_nan=False) + "\n")
    return m, cfg, state, opt, corpus


if __name__ == "__main__":
    main()
