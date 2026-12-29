"""Require a blind prior, a literal rerendering of the support and a later-information placebo."""

from base29 import M, torch, TR, world, save, GPU
import core29 as C
import read29 as U
import belief29 as B
import spatial29 as R
import numpy as np
from functools import partial


def gap(x, y):
    return float((x.float() - y.float()).abs().max())


@torch.no_grad()
def test():
    if GPU:
        torch.cuda.set_per_process_memory_fraction(.18)
        TR.pin_kernels()
    device = C.DEV
    m, cfg, ck = world(device)
    del ck
    torch.manual_seed(2179)
    arm = C.Arm("joint", border=0.2)
    head = C.frame29.Estimate(arm.mode, arm.power).to(device).requires_grad_(False).eval()
    for layer in (head.listen, head.mass[-1], head.change[-1]):
        torch.nn.init.normal_(layer.weight, std=0.02)
    subjects = [(10, i, "good" if i == 0 else "poor", 28439) for i in range(2)]
    tape = C.block(subjects, total=88)
    times = torch.tensor([[18, 64, 73], [20, 64, 75]])

    interventions = ("now", "no_chunks", "no_moments", "other_chunks", "fresh")

    def drive(data):
        z = U.replay(m, head, arm, data, times, interventions=interventions)
        a = U.answers(
            head, arm, data, z, ("full", "weight", "off", "file", "deny", "other", "mismatch", *interventions)
        )
        y = U.predict(m, arm, data, z, a, reveal=True, repeat=1, chunk=12)
        return z, a, y

    life, chosen, forecast = drive(tape)
    only = U.replay(m, head, arm, tape, times)
    original = U.predict(
        m, arm, tape, only, U.answers(head, arm, tape, only, ("full",)), reveal=True, repeat=1, chunk=12
    )["full"]
    same = gap(original, forecast["full"])
    assert same < 1e-5, same
    for name in ("other_chunks", "no_chunks", "no_moments"):
        assert torch.equal(life[2]["posterior"][:, :64], life[2]["post_" + name][:, :64])
        assert gap(life[2]["posterior"][:, 64:], life[2]["post_" + name][:, 64:]) > 0.0
    for name in ("now", "fresh"):
        assert gap(life[2]["posterior"][:, 1:64], life[2]["post_" + name][:, 1:64]) > 0.0
    pred1 = U.predict(m, arm, tape, life, chosen, reveal=True, repeat=1, chunk=12, safety=True)
    unavailable = {k: gap(pred1[k], v) for k, v in forecast.items()}
    assert max(unavailable.values()) < 1e-5, unavailable
    mem = life[1]
    z = life[2]
    independent = U.recovered(head, arm, tape, z, "full")
    restart = [gap(x, y) for x, y in zip(independent, chosen["full"])]
    assert max(restart) < 1e-5
    altered = tuple(
        {n: v.clone() for n, v in row.items()} if isinstance(row, dict) else row.clone() for row in tape
    )
    a, b, y = altered
    for k in ("frames", "fixation", "action", "reward"):
        a[k][:, C.P + 64 :] = a[k].flip(0)[:, C.P + 64 :]
    a["reward"][:, C.P + 64 :] = 1.0 - a["reward"][:, C.P + 64 :]
    a["felt"][:, C.P + 64 :, 3:] = 1.0 - a["felt"][:, C.P + 64 :, 3:]
    a["position"][:, C.P + 64 :, 12:336] = 3.0
    for k in ("pairs", "body"):
        b[k][:, 64:] = b[k].flip(0)[:, 64:]
    # Future teacher is not an input, even during the unmodified part of the episode.
    y.mul_(-15)
    changed, _, fore_alt = drive(altered)
    prefix = {k: gap(z[k][:, :65], changed[2][k][:, :65]) for k in ("prior", "field", "record")}
    ban = {k: gap(fore_alt[k][:, :2], v[:, :2]) for k, v in forecast.items()}
    later = gap(fore_alt["full"][:, 2], forecast["full"][:, 2])
    assert max(prefix.values()) < 1e-5 and max(ban.values()) < 0.0001 and later > 0.001, (prefix, ban, later)
    # The last 64 real memories remained the same before the incoming observation.
    truth = C.P + 64
    rows = {k: gap(getattr(mem, k)[:, : truth - 1], getattr(changed[1], k)[:, : truth - 1]) for k in mem.ROWS}
    assert max(rows.values()) < 1e-5, rows
    sanity = {k: gap(forecast["full"], v) for k, v in forecast.items()}
    assert min(v for k, v in sanity.items() if k != "full") > 0, sanity
    logs = dict(
        hidden=unavailable,
        prior=prefix,
        unchanged=ban,
        later=later,
        sensitivity=sanity,
        archived=rows,
        reconstructed=restart,
    )
    # Bypass the geometry-only path and check a routine factual history against AP1.6 live().
    if not GPU:
        similar = C.Arm("reference", border=0.0)
        head.listen.weight.zero_()
        data = C.block([subjects[0]], total=88)
        single = U.replay(m, head, similar, data, times[:1], mode="file")
        c = C.section(data[0], C.P, 88 + C.P)
        v = m.perception(c["frames"], c["fixation"])
        rin, rst = m.record.scan(v.p, c["first"], m.record.zero(1, device))
        emb = m.belief.percept_embed(v, rst)
        pre, post, st = TR.live(m, cfg, c, v, emb, rin)
        ref = dict(
            prior=gap(pre, single[2]["prior"]),
            post=gap(post, single[2]["posterior"]),
            record=gap(rin, single[2]["record"]),
        )
        assert max(ref.values()) < 1e-4, ref
        logs["native"] = ref
    logs["unaffected_by_ablations"] = same
    print(logs, flush=True)
    save("replay_extended_" + device.type, logs)


if __name__ == "__main__":
    test()
